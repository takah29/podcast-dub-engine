"""英語の話者の声で日本語を読ませ、声を複製するときの手本にする。

手本の話し方まで真似るモデルは、英語の手本を渡すと、語尾の伸びや英語の抑揚まで引き継ぐ。
手本の話し方が移りにくい VoxCPM2 で日本語の手本を作り、それを渡す。
VoxCPM2 は別の環境にあるので、`japanese_refs` が、このファイルの AdapterImpl をその環境で動かす。
"""

import hashlib
import io
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from dub_core.envs import resolve_env
from dub_core.fsutil import write_atomic
from dub_core.schemas import Ref
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.pitch import median_pitch, octaves

from ._common import Job, spawn

MAKER = "voxcpm2"
# 話の内容によらない、会話らしい文。合わせて 20 秒ほどになる
TEXTS = [
    "へえ、そうなんですか。いや、それは知らなかったですね。でも、言われてみると、確かにそうかもしれません。",
    "この前も、ちょうど友達と、そんな話をしていたんですよ。結局、答えは出なかったんですけどね。",
    "もちろん、いろいろな考え方がありますから、一つずつ、順番に見ていくのがいいと思います。",
]
GAP = 0.3  # 文と文の間(秒)
PITCH_LIMIT = 0.3  # 元の声との高さの隔たり(オクターブ)。これを超えたら、声が崩れたとみなす


def off_pitch(job: Job, x: np.ndarray, sr: int, ref: float | None) -> tuple[float, str] | None:
    """手本の声が外れると、その人の文すべてに響くので、元の声から離れたら作り直す。"""
    drift = octaves(median_pitch(x, sr), ref)
    if drift <= PITCH_LIMIT:
        return None
    return min(drift, 1.0) / 2, f"声の高さのずれ {drift:.2f} オクターブ"


def japanese_refs(ctx: StageContext, refs: dict[str, Ref]) -> dict[str, Ref]:
    """話者ごとの日本語の手本。作れなかった話者は、元の手本のままにする。"""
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
    out = {}
    for k, r in refs.items():
        path = ctx.path(dst[k])
        if path.exists():
            out[k] = Ref(
                speaker=k, path=dst[k], text="".join(TEXTS), duration=sf.info(path).duration
            )
        else:
            ctx.log(f"{k}: 日本語の手本を作れなかったので、元の手本を使います")
            out[k] = r
    return out


class AdapterImpl(Adapter):
    """VoxCPM2 の環境で動き、手本を作る。本文と同じ検査に加えて、声の高さも見る。"""

    DEFAULTS = {"jobs": []}

    def run(self, ctx: StageContext) -> None:
        from .voxcpm2 import AdapterImpl as Maker

        tts = Maker({})
        tts.out_dir = "refs_ja/_work"  # 本文の音声と混ぜない
        tts.ctx, tts.standard = ctx, {}
        tts.name = tts.load(ctx)
        refs = [Ref.model_validate(j["ref"]) for j in self.p["jobs"]]
        own = {r.speaker: tts._ref_pitch(r) for r in refs}
        tts.voice_fault = lambda job, x, sr: off_pitch(job, x, sr, own[job.ref.speaker])
        jobs = [Job(f"_ref_{r.speaker}", i, t, r) for r in refs for i, t in enumerate(TEXTS)]
        rels = [f"{tts.out_dir}/{j.utt_id}_{j.index}.wav" for j in jobs]
        segs = tts.read(jobs, rels)
        for j, ref in zip(self.p["jobs"], refs, strict=True):
            clips = []
            for seg in segs:
                if seg.utt_id == f"_ref_{ref.speaker}" and seg.status == "ok":
                    x, sr = sf.read(ctx.path(seg.path), dtype="float32")
                    clips += [x, np.zeros(int(GAP * sr), dtype=np.float32)]
            if clips:
                buf = io.BytesIO()
                sf.write(buf, np.concatenate(clips[:-1]), sr, format="WAV")
                ctx.path(j["dst"]).parent.mkdir(exist_ok=True)
                write_atomic(ctx.path(j["dst"]), buf.getvalue())
        shutil.rmtree(ctx.path(tts.out_dir))
