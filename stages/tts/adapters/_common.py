"""TTS adapter の共通部分: 文ごとの生成、往復チェック、再生成、途中からの再開。"""

from __future__ import annotations

import hashlib
import json
from abc import abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from dub_core.schemas import Qc, Ref, Refs, Translation, TtsSegment, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.cer import missing_numbers, reading_cer
from dub_core.stagelib.jatext import kanji_numbers, split_sentences

COMMON_DEFAULTS = {
    "max_chars": 80,
    "min_chars": 12,
    "cer_threshold": 0.15,
    "cer_target": 0.05,  # これ以下なら、作り直しても良くならないとみなす
    "max_retries": 2,
    "kanji_numbers": True,  # 算用数字を漢数字にしてから読ませる
    "judge": "large-v3",  # 判定用 ASR。全候補の評価で同じものを使い続ける
    "seed": 0,
}


@dataclass
class Job:
    utt_id: str
    index: int
    text: str
    ref: Ref


def trim_silence(x: np.ndarray, sr: int, pad: float = 0.03) -> np.ndarray:
    """前後の無音を落とす。間の長さは assemble が決めるため。"""
    n = int(sr * 0.01)
    if len(x) < n * 3:
        return x
    e = np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1))
    on = np.flatnonzero(e > max(e.max() * 0.01, 1e-4))
    if not len(on):
        return x
    p = int(pad * sr)
    return x[max(0, on[0] * n - p) : min(len(x), (on[-1] + 1) * n + p)]


def max_seconds(text: str) -> float:
    """1文の音声の長さの上限。終わりの合図を出さずに生成し続けるモデルを止める。

    自然な日本語は1秒に 4 字以上なので、2.5 字まで遅くても収まるようにする。
    """
    return 4.0 + len(text) / 2.5


class Judge:
    """固定の判定用日本語 ASR。"""

    def __init__(self, model: str):
        from faster_whisper import WhisperModel

        self.name = f"faster-whisper {model}"
        self.model = WhisperModel(model, device="cuda", compute_type="int8_float16")

    def hear(self, x: np.ndarray, sr: int) -> str:
        audio = soxr.resample(x, sr, 16000).astype(np.float32)
        segs, _ = self.model.transcribe(
            audio, language="ja", beam_size=5, condition_on_previous_text=False
        )
        return "".join(s.text for s in segs).strip()


class TtsAdapter(Adapter):
    @abstractmethod
    def load(self, ctx: StageContext) -> str:
        """モデルを読み込み、モデル名を返す。"""

    @abstractmethod
    def synthesize(self, job: Job, ref_wav: Path, seed: int) -> tuple[np.ndarray, int]:
        """1文を読み上げる。(モノラル波形, サンプルレート)"""

    def run(self, ctx: StageContext) -> None:
        self.ctx = ctx
        speaker = {t.id: t.speaker for t in Turns.load(ctx.path("turns.json")).turns}
        refs = {r.speaker: r for r in Refs.load(ctx.path("refs.json")).refs}
        jobs = [
            Job(it.id, i, text, refs[speaker[it.id]])
            for it in Translation.load(ctx.path("translation.json")).items
            if not it.skip
            for i, text in enumerate(
                split_sentences(it.ja, self.p["max_chars"], self.p["min_chars"])
            )
        ]
        ctx.path("tts").mkdir(exist_ok=True)
        cache_path = ctx.path("tts", "_cache.json")
        cache = json.loads(cache_path.read_text("utf-8")) if cache_path.exists() else {}
        name = self.load(ctx)
        judge = Judge(self.p["judge"])
        out: list[TtsSegment] = []
        for n, job in enumerate(jobs, 1):
            rel = f"tts/{job.utt_id}_{job.index:02d}.wav"
            key = self._key(name, job)
            hit = cache.get(rel)
            if hit and hit["key"] == key and ctx.path(rel).exists():
                seg = TtsSegment.model_validate(hit["segment"])
            else:
                seg = self._make(job, rel, judge)
                cache[rel] = {"key": key, "segment": seg.model_dump()}
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")
            out.append(seg)
            if n % 10 == 0 or n == len(jobs):
                ctx.log(f"{n}/{len(jobs)} 文")
        keep = {s.path for s in out} | {"tts/_cache.json"}
        for f in ctx.path("tts").iterdir():  # 前回の訳で作った、もう使わない音声を消す
            if f"tts/{f.name}" not in keep:
                f.unlink()
        cache = {k: v for k, v in cache.items() if k in keep}
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")

        Qc(model=name, judge=judge.name, threshold=self.p["cer_threshold"], segments=out).save(
            ctx.path("qc.json")
        )
        bad = [s for s in out if s.status == "failed"]
        for s in bad:
            ctx.log(f"往復チェック不合格 {s.path} CER={s.cer}")
        ctx.result.models = [name, judge.name]
        ctx.result.fallbacks = sum(s.status == "fallback" for s in out)
        ctx.result.metrics = {
            "segments": len(out),
            "failed": len(bad),
            "retried": sum(s.attempts > 1 for s in out),
            "mean_cer": round(sum(s.cer or 0 for s in out) / max(len(out), 1), 4),
            "duration": round(sum(s.duration for s in out), 1),
        }

    def _key(self, name: str, job: Job) -> str:
        ref = self.ctx.path(job.ref.path).read_bytes() if job.ref.path else b""
        raw = json.dumps([name, job.text, job.ref.text, self.p], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode() + ref).hexdigest()

    def _make(self, job: Job, rel: str, judge: Judge) -> TtsSegment:
        if not job.ref.path:
            raise RuntimeError(f"{job.ref.speaker} の手本音声がありません(標準音声は未実装)")
        dst, tmp = self.ctx.path(rel), self.ctx.path("tts", "_try.wav")
        spoken = replace(job, text=kanji_numbers(job.text)) if self.p["kanji_numbers"] else job
        best: TtsSegment | None = None
        for n in range(self.p["max_retries"] + 1):
            x, sr = self.synthesize(spoken, self.ctx.path(job.ref.path), self.p["seed"] + n)
            x = trim_silence(x, sr)
            sf.write(tmp, x, sr)
            heard = judge.hear(x, sr)
            c = reading_cer(job.text, heard)
            if numbers := missing_numbers(job.text, heard):
                c += 1.0  # 数字の読み違いは、字数が少なくても意味が変わるので不合格にする
                self.ctx.log(f"{rel}: 数字 {numbers} が聞き取れない")
            if best is None or c < best.cer:
                tmp.replace(dst)
                best = TtsSegment(
                    utt_id=job.utt_id,
                    index=job.index,
                    text=job.text,
                    path=rel,
                    duration=len(x) / sr,
                    cer=c,
                    heard=heard,
                )
            best.attempts = n + 1
            if best.cer <= self.p["cer_target"]:
                break
        tmp.unlink(missing_ok=True)
        best.status = "ok" if best.cer <= self.p["cer_threshold"] else "failed"
        return best
