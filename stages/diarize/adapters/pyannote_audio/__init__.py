"""pyannote.audio のパイプライン。HF で利用規約に同意し、HF_TOKEN を設定しておくこと。"""

import os

os.environ["PYANNOTE_METRICS_ENABLED"] = "0"  # 利用状況を外部へ送らない

import soundfile as sf
import torch
from dub_core.schemas import DiarSegment
from dub_core.stage_api import StageContext
from pyannote.audio import Pipeline

from .._common import TURN_DEFAULTS, DiarizeAdapter


class AdapterImpl(DiarizeAdapter):
    DEFAULTS = {
        **TURN_DEFAULTS,
        "model": "pyannote/speaker-diarization-community-1",
        "exclusive": False,  # True なら、声の重なりを1人に割り当てた結果を使う
    }

    def diarize(self, ctx: StageContext) -> tuple[str, list[DiarSegment]]:
        pipe = Pipeline.from_pretrained(self.p["model"]).to(torch.device("cuda"))
        x, sr = sf.read(ctx.path("audio_16k.wav"), dtype="float32", always_2d=True)
        out = pipe({"waveform": torch.from_numpy(x.T.copy()), "sample_rate": sr})
        ann = out.exclusive_speaker_diarization if self.p["exclusive"] else out.speaker_diarization
        segs = [
            DiarSegment(start=t.start, end=t.end, speaker=str(spk))
            for t, _, spk in ann.itertracks(yield_label=True)
        ]
        return self.p["model"], segs
