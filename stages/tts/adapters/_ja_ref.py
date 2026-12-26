"""英語の話者の声で日本語を読ませ、声を複製するときの手本にする。

手本の話し方まで真似るモデルは、英語の手本を渡すと、語尾の伸びや英語の抑揚まで引き継ぐ。
手本の話し方が移りにくい VoxCPM2 で日本語の手本を作り、それを渡す。
VoxCPM2 は別の環境にあるので、`japanese_refs` が、このファイルの AdapterImpl をその環境で動かす。
"""

import hashlib
import io
from pathlib import Path

import numpy as np
import soundfile as sf
from dub_core.envs import resolve_env
from dub_core.fsutil import write_atomic
from dub_core.schemas import Ref
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.pitch import median_pitch, octaves

from ._common import Job, spawn, too_long, trim_silence
from ._gpu import with_memory

MAKER = "voxcpm2"
# 話の内容によらない、会話らしい文。合わせて 20 秒ほどになる
TEXTS = [
    "へえ、そうなんですか。いや、それは知らなかったですね。でも、言われてみると、確かにそうかもしれません。",
    "この前も、ちょうど友達と、そんな話をしていたんですよ。結局、答えは出なかったんですけどね。",
    "もちろん、いろいろな考え方がありますから、一つずつ、順番に見ていくのがいいと思います。",
]
GAP = 0.3  # 文と文の間(秒)
PITCH_LIMIT = 0.3  # 元の声との高さの隔たり(オクターブ)。これを超えたら、声が崩れたとみなす


def fault(text: str, x: np.ndarray, sr: int, pitch: float | None) -> tuple[float, str]:
    """手本としての悪さと、その理由。手本が崩れると、その人の文すべてに響く。

    読みの違いは見ない。声と話し方の手本なので、台本と少し違っていてもかまわない。
    """
    drift = octaves(median_pitch(x, sr), pitch)
    score, why = 0.0, []
    if too_long(text, len(x) / sr):
        score, why = 0.5, ["長すぎる"]
    if drift > PITCH_LIMIT:
        score += min(drift, 1.0) / 2
        why.append(f"声の高さのずれ {drift:.2f} オクターブ")
    return score, "、".join(why)


def japanese_refs(ctx: StageContext, refs: dict[str, Ref]) -> dict[str, Ref]:
    """話者ごとの日本語の手本。"""
    own = Path(__file__).read_bytes()
    dst = {
        k: f"refs_ja/{k}_{hashlib.sha256(own + ctx.path(r.path).read_bytes()).hexdigest()[:12]}.wav"
        for k, r in refs.items()
    }
    todo = {k: r for k, r in refs.items() if not ctx.path(dst[k]).exists()}
    if todo:
        ctx.log(f"日本語の手本を作ります({len(todo)} 人)")
        jobs = [{"ref": r.model_dump(), "dst": dst[k]} for k, r in todo.items()]
        spawn(ctx, resolve_env("tts", MAKER), Path(__file__).stem, {"jobs": jobs})
    return {
        k: Ref(speaker=k, path=p, text="".join(TEXTS), duration=sf.info(ctx.path(p)).duration)
        for k, p in dst.items()
    }


class AdapterImpl(Adapter):
    """VoxCPM2 の環境で動き、手本を作る。"""

    DEFAULTS = {"jobs": []}

    def run(self, ctx: StageContext) -> None:
        from .voxcpm2 import AdapterImpl as Maker

        self.tts = tts = Maker({})
        tts.ctx = ctx
        tts.load(ctx)
        for j in self.p["jobs"]:
            ref, clips = Ref.model_validate(j["ref"]), []
            pitch = tts._ref_pitch(ref)
            for i, text in enumerate(TEXTS):
                x, sr = self._read(Job(ref.speaker, i, text, ref), pitch)
                clips += [x, np.zeros(int(GAP * sr), dtype=np.float32)]
            buf = io.BytesIO()
            sf.write(buf, np.concatenate(clips[:-1]), sr, format="WAV")
            ctx.path(j["dst"]).parent.mkdir(exist_ok=True)
            write_atomic(ctx.path(j["dst"]), buf.getvalue())

    def _read(self, job: Job, pitch: float | None) -> tuple[np.ndarray, int]:
        """1文を読む。声が崩れていれば読み直し、一番良いものを使う。"""
        tts, best = self.tts, None
        for n in range(tts.p["max_retries"] + 1):
            x, sr = with_memory(tts.synthesize, job, tts.ctx.path(job.ref.path), tts.p["seed"] + n)
            x = trim_silence(x, sr)
            score, why = fault(job.text, x, sr, pitch)
            if best is None or score < best[0]:
                best = (score, x, sr)
            if not score:
                break
            tts.ctx.log(f"手本の声が崩れました: {job.utt_id} {job.index + 1}文目({why})")
        return best[1], best[2]
