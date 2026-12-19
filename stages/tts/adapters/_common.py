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
from dub_core.stagelib.tempo import medians, rate, tempo

COMMON_DEFAULTS = {
    "max_chars": 80,
    "min_chars": 12,
    "cer_threshold": 0.15,
    "cer_target": 0.05,  # これ以下なら、作り直しても良くならないとみなす
    "max_retries": 2,
    "kanji_numbers": True,  # 算用数字を漢数字にしてから読ませる
    "judge": "large-v3",  # 判定用 ASR。全候補の評価で同じものを使い続ける
    "seed": 0,
    "rate_retry": 0.35,  # 話者の普段の速さからこの割合より外れた文は作り直す。0 なら見ない
    "rate_band": 0.13,  # 残ったムラは、この割合に収まるように伸び縮みさせる。0 ならしない
    # 話者の名前か記号(S1 など)→ 声の指定。書いていない話者は、元の音声から選んだ手本を使う。
    #   ref: 手本にする音声ファイル(5〜20 秒)、text: その書き起こし、
    #   design: 声の説明(ref の代わり)、style: 話し方の指示
    "voices": {},
}
VOICE_KEYS = {"ref", "text", "design", "style"}


# 声の説明から作る手本に読ませる文
DESIGN_TEXT = (
    "皆さん、こんにちは。今日は、最近気になったニュースについて、"
    "ゆっくりお話ししていきたいと思います。"
)


@dataclass
class Job:
    utt_id: str
    index: int
    text: str
    ref: Ref
    style: str = ""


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
    STYLE = False  # 話し方の指示を文で受け取れるか

    @abstractmethod
    def load(self, ctx: StageContext) -> str:
        """モデルを読み込み、モデル名を返す。"""

    @abstractmethod
    def synthesize(self, job: Job, ref_wav: Path, seed: int) -> tuple[np.ndarray, int]:
        """1文を読み上げる。(モノラル波形, サンプルレート)"""

    def design(self, description: str) -> tuple[np.ndarray, int]:
        """声の説明から手本の音声を作る。対応するモデルだけが実装する。"""
        raise ValueError(f"{type(self).__module__} は、声の説明 (design) に対応していません")

    def _voices(self, speakers: list[str], names: dict[str, str]) -> dict[str, dict]:
        """設定の声の指定を、話者の記号ごとにまとめる。"""
        out, used = {}, set()
        for spk in speakers:
            for k in (spk, names.get(spk, "")):
                if k and k in self.p["voices"]:
                    out[spk] = self.p["voices"][k] or {}
                    used.add(k)
                    break
        for k in self.p["voices"].keys() - used:
            self.ctx.log(f"声の指定 {k} に合う話者がいません(話者: {names or speakers})")
        for k, v in out.items():
            if bad := v.keys() - VOICE_KEYS:
                raise ValueError(f"{k} の声の指定に未知のキーがあります: {sorted(bad)}")
            if v.get("ref") and v.get("design"):
                raise ValueError(f"{k} の声の指定で、ref と design は同時に使えません")
            if v.get("style") and not self.STYLE:
                raise ValueError(
                    f"{type(self).__module__} は、話し方の指示 (style) に対応していません"
                )
        return out

    def _voice_ref(self, spk: str, v: dict) -> Ref:
        """指定された声の手本を番組のフォルダに置く。同じ指定なら、次の回も同じ声になる。"""
        if v.get("ref"):
            src = Path(v["ref"]).expanduser()
            if not src.is_absolute():
                raise ValueError(f"手本の音声は絶対パスで指定してください: {src}")
            x, sr = sf.read(src, dtype="float32", always_2d=True)
            x, tag = x.mean(1), hashlib.sha256(src.read_bytes()).hexdigest()[:12]
            if not 5 <= len(x) / sr <= 20:
                self.ctx.log(f"手本の音声は 5〜20 秒が目安です({src.name}: {len(x) / sr:.1f} 秒)")
            text = v.get("text", "")
        else:
            x, text = None, DESIGN_TEXT
            raw = json.dumps([self.name, v["design"], DESIGN_TEXT], ensure_ascii=False)
            tag = hashlib.sha256(raw.encode()).hexdigest()[:12]
        dst = self.ctx.show_dir / "voices" / f"{tag}.wav"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if x is None:
                x, sr = self.design(v["design"])
                x = trim_silence(x, sr)
            sf.write(dst, x / max(float(np.abs(x).max()), 1e-6) * 0.9, sr)
        return Ref(speaker=spk, path=str(dst), text=text, duration=sf.info(dst).duration)

    def run(self, ctx: StageContext) -> None:
        self.ctx = ctx
        speaker = {t.id: t.speaker for t in Turns.load(ctx.path("turns.json")).turns}
        refs = {r.speaker: r for r in Refs.load(ctx.path("refs.json")).refs}
        tr = Translation.load(ctx.path("translation.json"))
        voices = self._voices(sorted(refs), {s.speaker: s.name for s in tr.speakers if s.name})
        self.name = name = self.load(ctx)
        for spk, v in voices.items():
            if v.get("ref") or v.get("design"):
                refs[spk] = self._voice_ref(spk, v)
        jobs = [
            Job(
                it.id,
                i,
                text,
                refs[speaker[it.id]],
                voices.get(speaker[it.id], {}).get("style", ""),
            )
            for it in tr.items
            if not it.skip
            for i, text in enumerate(
                split_sentences(it.ja, self.p["max_chars"], self.p["min_chars"])
            )
        ]
        ctx.path("tts").mkdir(exist_ok=True)
        cache_path = ctx.path("tts", "_cache.json")
        cache = json.loads(cache_path.read_text("utf-8")) if cache_path.exists() else {}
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
        self._even_out(jobs, out, judge, cache)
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
            "stretched": sum(s.tempo != 1.0 for s in out),
            "mean_cer": round(sum(s.cer or 0 for s in out) / max(len(out), 1), 4),
            "duration": round(sum(s.duration for s in out), 1),
        }

    def _key(self, name: str, job: Job) -> str:
        ref = self.ctx.path(job.ref.path).read_bytes() if job.ref.path else b""
        p = {k: v for k, v in self.p.items() if k not in ("voices", "rate_retry", "rate_band")}
        raw = json.dumps([name, job.text, job.ref.text, p], sort_keys=True, ensure_ascii=False)
        raw += job.style
        return hashlib.sha256(raw.encode() + ref).hexdigest()

    def _even_out(self, jobs, out: list[TtsSegment], judge: Judge, cache: dict) -> None:
        """極端に速い・遅い文を作り直し、残るムラの伸び縮みの倍率を決める。"""
        speaker = [j.ref.speaker for j in jobs]
        usual = medians([(s, rate(x.text, x.duration)) for s, x in zip(speaker, out, strict=True)])

        def off(spk: str, seg: TtsSegment) -> float:
            r = rate(seg.text, seg.duration)
            return abs(r / usual[spk] - 1) if r and spk in usual else 0.0

        for i, job in enumerate(jobs):
            hit = cache[out[i].path]
            if not self.p["rate_retry"] or off(speaker[i], out[i]) <= self.p["rate_retry"]:
                continue
            if hit.get("rate_checked"):  # 前回も作り直して、これが一番良かった
                continue
            dst = self.ctx.path(out[i].path)
            before, best = off(speaker[i], out[i]), out[i]
            for n in range(1, 3):
                old = dst.read_bytes()
                seg = self._make(job, out[i].path, judge, seed=self.p["seed"] + 100 * n)
                better = off(speaker[i], seg) < off(speaker[i], best)
                if better and (seg.status == "ok" or best.status != "ok"):
                    best = seg
                else:
                    dst.write_bytes(old)
                if off(speaker[i], best) <= self.p["rate_band"]:
                    break
            out[i] = best
            hit["segment"], hit["rate_checked"] = best.model_dump(), True
            self.ctx.log(f"{best.path}: 速さのずれ {before:.0%} → {off(speaker[i], best):.0%}")
        for i, seg in enumerate(out):
            r = rate(seg.text, seg.duration)
            seg.tempo = tempo(r, usual.get(speaker[i]), self.p["rate_band"])

    def _make(self, job: Job, rel: str, judge: Judge, seed: int | None = None) -> TtsSegment:
        seed = self.p["seed"] if seed is None else seed
        if not job.ref.path:
            raise RuntimeError(f"{job.ref.speaker} の手本音声がありません(標準音声は未実装)")
        dst, tmp = self.ctx.path(rel), self.ctx.path("tts", "_try.wav")
        spoken = replace(job, text=kanji_numbers(job.text)) if self.p["kanji_numbers"] else job
        best: TtsSegment | None = None
        for n in range(self.p["max_retries"] + 1):
            x, sr = self.synthesize(spoken, self.ctx.path(job.ref.path), seed + n)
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
