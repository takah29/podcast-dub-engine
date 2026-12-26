"""TTS adapter の共通部分: 文ごとの生成、往復チェック、再生成、途中からの再開。"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import time
from abc import abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import yaml
from dub_core.fsutil import replace_durably, write_atomic
from dub_core.schemas import Qc, Ref, Refs, Translation, TtsSegment, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.cer import reading_cer
from dub_core.stagelib.jatext import (
    split_sentences,
)
from dub_core.stagelib.pitch import median_pitch, octaves
from dub_core.stagelib.tempo import medians, moras, rate, tempo

COMMON_DEFAULTS = {
    "max_chars": 80,
    "min_chars": 12,
    "cer_threshold": 0.15,
    "cer_target": 0.05,  # これ以下なら、作り直しても良くならないとみなす
    "max_retries": 2,
    "short_retries": 6,  # ごく短い文(12 拍以下)の作り直しの上限。発音がぶれやすく、作るのは速い
    "failed_retries": 8,  # 不合格が続くときの作り直しの上限
    "judge": "large-v3",  # 判定用 ASR。全候補の評価で同じものを使い続ける
    "seed": 0,
    # 話す速さのムラを、この割合に収まるように再生速度で伸び縮みさせる。0 ならしない。
    # 手本の複製と前の文に続けて読む方式で、ばらつきは元の英語の話者(13〜14%)より小さい 8〜10% になった。
    # 伸び縮みは自然な緩急も削り、ゆっくり区切った文を速めると早口に聞こえるので、既定ではしない
    "rate_band": 0.0,
    # 話者の名前か記号(S1 など)→ 声の指定。書いていない話者は、元の音声から選んだ手本を使う。
    #   preset: 同梱の声の名前(stages/tts/voices/)
    #   ref: 手本にする音声ファイル(5〜20 秒)、text: その書き起こし
    #   design: 声の説明、style: 話し方の指示(preset / ref / design と併用できる)
    "voices": {},
    # 指定のない話者の声。preset = 同梱の声から、元の声と高さの近いものを割り当てる。
    # clone = 元の話者の声を複製する。本人の音声がまったく無い話者だけ、同梱の声で代える
    "default_voice": "clone",
}
VOICE_KEYS = {"preset", "ref", "text", "design", "style"}
# 音声そのものは変えない設定。文ごとの使い回しの判定には含めない
NOT_IN_KEY = {
    "voices",
    "default_voice",
    "rate_band",
    "chain",
}
VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"
HIGH_SPEAKER, HIGH_PRESET = 158, 200  # これ以上の高さ(Hz)を、高い声の話者 / 高い声の手本とみなす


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
    # 続きとして読ませる、同じ発話の前の文(音声, 文, その文の使い回しの鍵)
    prev: tuple[str, str, str] | None = None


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


def free_gpu_memory() -> None:
    """PyTorch が次のために取っておいている、使っていない GPU メモリを返させる。"""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def with_memory(fn, *args):
    """GPU のメモリが足りなければ、空けてやり直す。画面表示など、ほかのソフトと分け合っているため。"""
    for wait in (0, 20, None):
        try:
            return fn(*args)
        except RuntimeError as e:
            if wait is None or "out of memory" not in str(e):
                raise
        # except の中では、失敗した処理のデータがまだ残っている
        free_gpu_memory()
        time.sleep(wait)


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


def load_presets() -> tuple[str, dict[str, dict]]:
    """同梱の声。(読んでいる文, 名前 → 高さなど)"""
    d = yaml.safe_load((VOICES_DIR / "voices.yaml").read_text("utf-8"))
    return d["text"], d["voices"]


def assign_presets(
    pitches: dict[str, float | None],
    weight: dict[str, float],
    presets: dict[str, float],
    prefer: frozenset[str] = frozenset(),
    taken: dict[str, float] | None = None,
) -> dict[str, str]:
    """話者に同梱の声を割り当てる。よく話す人から順に、高さの近い、まだ使っていない声を選ぶ。

    低い声(男性に多い)と高い声(女性に多い)は分けて扱う。高さの近さだけで選ぶと、
    境目のあたりの女性に男性の声が当たる。prefer の声は、空いていれば高さによらず先に使う。
    taken は、ほかの話者がすでに使っている声と、その話す量。高い声(低い声)が空いていなければ、
    高さの違う声は当てずに、最も話さない人の声を使い回す。
    """
    out: dict[str, str] = {}
    used = dict.fromkeys(presets, 0.0) | (taken or {})
    for spk in sorted(pitches, key=lambda s: -weight.get(s, 0)):
        p = pitches[spk]
        same = [v for v in presets if p and (p >= HIGH_SPEAKER) == (presets[v] >= HIGH_PRESET)]
        same = same or list(presets)
        few = min(used[v] for v in same)
        free = [v for v in same if used[v] == few]
        free = [v for v in free if v in prefer and p and few == 0] or free
        out[spk] = min(free, key=lambda v: octaves(pitches[spk], presets[v]))
        used[out[spk]] += weight.get(spk, 0) + 1
    return out


class TtsAdapter(Adapter):
    STYLE = False  # 話し方の指示を文で受け取れるか

    def __init__(self, params: dict):
        super().__init__(params)

    def fetch(self, log) -> None:
        from faster_whisper import download_model

        download_model(self.p["judge"])

    @abstractmethod
    def load(self, ctx: StageContext) -> str:
        """モデルを読み込み、モデル名を返す。"""

    @abstractmethod
    def synthesize(self, job: Job, ref_wav: Path, seed: int) -> tuple[np.ndarray, int]:
        """1文を読み上げる。(モノラル波形, サンプルレート)"""

    def design(self, description: str) -> tuple[np.ndarray, int]:
        """声の説明から手本の音声を作る。対応するモデルだけが実装する。"""
        raise ValueError(f"{type(self).__module__} は、声の説明 (design) に対応していません")

    def clone_refs(self, refs: dict[str, Ref]) -> dict[str, Ref]:
        """声を複製する話者の手本を、モデルに合うものに替える。モデルを読み込む前に呼ばれる。"""
        return refs

    def voice_fault(self, job: Job, x: np.ndarray, sr: int) -> tuple[float, str] | None:
        """声の外れ方の減点と理由。本文では見ない(手本を作るときだけ、_ja_ref.py が見る)。"""
        return None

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
            if sum(bool(v.get(x)) for x in ("preset", "ref", "design")) > 1:
                raise ValueError(f"{k} の声は、preset / ref / design のどれか1つで指定してください")
            if v.get("preset") and v["preset"] not in load_presets()[1]:
                names = ", ".join(load_presets()[1])
                raise ValueError(f"同梱の声に {v['preset']} はありません({names})")
            if v.get("style") and not self.STYLE:
                raise ValueError(
                    f"{type(self).__module__} は、話し方の指示 (style) に対応していません"
                )
        return out

    def _voice_ref(self, spk: str, v: dict) -> Ref:
        """指定された声の手本を番組のフォルダに置く。同じ指定なら、次の回も同じ声になる。"""
        if v.get("preset"):
            src = VOICES_DIR / f"{v['preset']}.flac"
            return Ref(
                speaker=spk, path=str(src), text=load_presets()[0], duration=sf.info(src).duration
            )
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
            buf = io.BytesIO()
            sf.write(buf, x / max(float(np.abs(x).max()), 1e-6) * 0.9, sr, format="WAV")
            write_atomic(dst, buf.getvalue())  # 途中で止まった音声を、次の回から使わない
        return Ref(speaker=spk, path=str(dst), text=text, duration=sf.info(dst).duration)

    def _fill_presets(self, voices: dict, refs: dict[str, Ref], names: dict, weight: dict) -> None:
        """声の指定がない話者に、同梱の声を割り当てる。名前の分かる話者は、次の回も同じ声にする。"""
        bundled = load_presets()[1]
        presets = {k: v["pitch"] for k, v in bundled.items()}
        prefer = frozenset(k for k, v in bundled.items() if v.get("prefer"))
        path = self.ctx.show_dir / "voices.yaml"
        saved = (yaml.safe_load(path.read_text("utf-8")) if path.exists() else None) or {}
        rest = []
        # 覚えている声が2人で重なったら、先に覚えた人(たいてい司会)を残し、もう1人は選び直す
        order = {name: i for i, name in enumerate(saved)}
        given = {v.get("preset") for v in voices.values()}
        for spk in sorted(refs, key=lambda s: order.get(names.get(s), len(order))):
            v = voices.setdefault(spk, {})
            if v.get("preset") or v.get("ref") or v.get("design"):
                continue
            mine = saved.get(names.get(spk))
            if mine in presets and mine not in given:
                v["preset"] = mine
                given.add(mine)
            else:
                rest.append(spk)
        taken: dict[str, float] = {}
        for spk, v in voices.items():
            if name := v.get("preset"):
                taken[name] = taken.get(name, 0) + weight.get(spk, 0) + 1
        pitches = {spk: self._ref_pitch(refs[spk]) for spk in rest}
        for spk, name in assign_presets(pitches, weight, presets, prefer, taken).items():
            voices[spk]["preset"] = name
            if names.get(spk):
                saved[names[spk]] = name
        if rest:
            text = yaml.safe_dump(saved, allow_unicode=True, sort_keys=False)
            write_atomic(path, "# 話者ごとの声。書き換えると、次の回からその声になる\n" + text)
        for spk in refs:
            if v := voices[spk].get("preset"):
                self.ctx.log(f"{names.get(spk) or spk} の声: {v}")

    def _ref_pitch(self, ref: Ref) -> float | None:
        if not ref.path:
            return None
        x, sr = sf.read(self.ctx.path(ref.path), dtype="float32", always_2d=True)
        return median_pitch(x.mean(1), sr)

    def _standard(self, refs: dict[str, Ref], voices: dict, weight: dict) -> dict[str, Ref]:
        """声を複製する話者ごとの、手本がまったく無いときに使う標準音声(高さの近い、同梱の声)。"""
        clones = {
            k: r
            for k, r in refs.items()
            if not any(voices.get(k, {}).get(x) for x in ("preset", "ref", "design"))
        }
        if not clones:
            return {}
        bundled = load_presets()[1]
        got = assign_presets(
            {k: self._ref_pitch(r) for k, r in clones.items()},
            weight,
            {k: v["pitch"] for k, v in bundled.items()},
        )
        return {k: self._voice_ref(k, {"preset": v}) for k, v in got.items()}

    def run(self, ctx: StageContext) -> None:
        self.ctx = ctx
        speaker = {t.id: t.speaker for t in Turns.load(ctx.path("turns.json")).turns}
        refs = {r.speaker: r for r in Refs.load(ctx.path("refs.json")).refs}
        tr = Translation.load(ctx.path("translation.json"))
        names = {s.speaker: s.name for s in tr.speakers if s.name}
        weight: dict[str, float] = {}
        for it in tr.items:
            if not it.skip:
                weight[speaker[it.id]] = weight.get(speaker[it.id], 0) + len(it.ja)
        refs = {k: r for k, r in refs.items() if k in weight}
        voices = self._voices(sorted(refs), names)
        if self.p["default_voice"] == "preset":
            self._fill_presets(voices, refs, names, weight)
        self.standard = self._standard(refs, voices, weight)
        for spk, ref in self.standard.items():
            if not refs[spk].path:
                ctx.log(f"{names.get(spk) or spk}: 手本が無いので、標準音声で読みます")
                refs[spk] = ref
        clones = {k: refs[k] for k, std in self.standard.items() if refs[k] is not std}
        if clones:
            refs |= self.clone_refs(clones)
        self.name = name = self.load(ctx)
        for spk, v in voices.items():
            if v.get("preset") or v.get("ref") or v.get("design"):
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
        cache = self._load_cache()
        judge = Judge(self.p["judge"])
        out: list[TtsSegment] = []
        head: TtsSegment | None = None  # 今の発話で最初に合格した文
        for n, job in enumerate(jobs, 1):
            last = out[-1] if out else None
            if not last or last.utt_id != job.utt_id:
                head = None
            src = head if self.p.get("chain") == "first" else last
            if self.p.get("chain") and src and src.utt_id == job.utt_id and src.status == "ok":
                # 前の文の音声に続けて読ませ、勢いや声の張りを引き継ぐ
                prev = (src.path, src.text, cache[src.path]["key"])
                job = jobs[n - 1] = replace(job, prev=prev)
            rel = f"tts/{job.utt_id}_{job.index:02d}.wav"
            key = self._key(name, job)
            hit = cache.get(rel)
            if hit and hit["key"] == key and ctx.path(rel).exists():
                seg = TtsSegment.model_validate(hit["segment"])
            else:
                # 記録は、wav と一致するものだけを残す。作り直しの途中で止まれば、次もこの文を作り直す
                if cache.pop(rel, None) is not None:
                    self._save_cache(cache)
                seg = self._make(job, rel, judge)
                cache[rel] = {"key": key, "segment": seg.model_dump()}
                self._save_cache(cache)
            out.append(seg)
            if head is None and seg.status == "ok":
                head = seg
            if n % 10 == 0 or n == len(jobs):
                ctx.log(f"{n}/{len(jobs)} 文")
        self._even_out(jobs, out)
        keep = {s.path for s in out} | {"tts/_cache.json"}
        for f in ctx.path("tts").iterdir():  # 前回の訳で作った、もう使わない音声を消す
            if f"tts/{f.name}" not in keep:
                f.unlink()
        self._save_cache({k: v for k, v in cache.items() if k in keep})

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

    def _load_cache(self) -> dict:
        """文ごとの記録(鍵と結果)。記録のある文は、wav がその結果と一致している。"""
        path = self.ctx.path("tts", "_cache.json")
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text("utf-8"))
        except ValueError:  # 書き込みを一時ファイル経由にする前に壊れたもの
            self.ctx.log("文ごとの記録が壊れているので、すべての文を作り直します")
            return {}

    def _save_cache(self, cache: dict) -> None:
        write_atomic(self.ctx.path("tts", "_cache.json"), json.dumps(cache, ensure_ascii=False))

    def _key(self, name: str, job: Job) -> str:
        ref = self.ctx.path(job.ref.path).read_bytes() if job.ref.path else b""
        p = {k: v for k, v in self.p.items() if k not in NOT_IN_KEY}
        raw = json.dumps([name, job.text, job.ref.text, p], sort_keys=True, ensure_ascii=False)
        raw += job.style
        if job.prev:
            # 前の文の音声ではなく鍵を使う。速さをならすために前の文だけ作り直しても、この文は使い回す
            raw += job.prev[1] + job.prev[2]
        return hashlib.sha256(raw.encode() + ref).hexdigest()

    def _even_out(self, jobs: list[Job], out: list[TtsSegment]) -> None:
        """話す速さのムラを抑える、伸び縮みの倍率を決める。"""
        speaker = [j.ref.speaker for j in jobs]
        rates = [rate(x.text, x.duration) for x in out]
        usual = medians(list(zip(speaker, rates, strict=True)))
        for who, r, seg in zip(speaker, rates, out, strict=True):
            seg.tempo = tempo(r, usual.get(who), self.p["rate_band"])

    def _make(self, job: Job, rel: str, judge: Judge) -> TtsSegment:
        """1文を読み上げ、音声を rel に置く。

        不合格のままでも、いちばん良かったものを使う。同梱の声で読み直すと、急に別人の声になり、
        多少の読み違いより気になるため。
        """
        seg = self._try(job, rel, judge)
        # 手本が無くて、最初から最後まで標準音声で読む話者
        if seg.status == "ok" and job.ref is self.standard.get(job.ref.speaker):
            seg.status = "fallback"
        return seg

    def _try(self, job: Job, rel: str, judge: Judge) -> TtsSegment:
        tmp = self.ctx.path("tts", "_try.wav")
        ref_path = self.ctx.path(job.ref.path)
        best: TtsSegment | None = None
        score = float("inf")
        size = moras(job.text)
        usual = self.p["short_retries"] if size <= 12 else self.p["max_retries"]
        for n in range(max(usual, self.p["failed_retries"]) + 1):
            if n > usual and best.cer <= self.p["cer_threshold"]:
                break  # 合格なら、いつもの回数でやめる。不合格のままなら、もう少し粘る
            x, sr = with_memory(self.synthesize, job, ref_path, self.p["seed"] + n)
            x = trim_silence(x, sr)
            sf.write(tmp, x, sr)
            heard = with_memory(judge.hear, x, sr)
            c = reading_cer(job.text, heard)
            why = [f"読みの違い {c:.0%}"]
            if len(x) / sr > 0.8 + 0.25 * size:
                c += 0.5  # 文の長さに対して長すぎる。息やうなり声が付いている
                why.append("長すぎる")
            if fault := self.voice_fault(job, x, sr):
                c += fault[0]
                why.append(fault[1])
            if c < score:
                score, reason = c, "、".join(why)
                replace_durably(tmp, self.ctx.path(rel))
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
            if score <= self.p["cer_target"]:
                break
        tmp.unlink(missing_ok=True)
        best.status = "ok" if best.cer <= self.p["cer_threshold"] else "failed"
        if best.status == "failed":
            self.ctx.log(f"{rel}: {best.attempts} 回作っても不合格({reason})「{best.heard}」")
        return best
