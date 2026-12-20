"""NVIDIA Sortformer 系(Streaming Sortformer は最大4話者、Nemotron 3 Diarization は8話者)。"""

import torch
from dub_core.schemas import DiarSegment
from dub_core.stage_api import StageContext
from huggingface_hub import hf_hub_download
from nemo.collections.asr.models import SortformerEncLabelModel

from ._common import COMMON_DEFAULTS, TURN_DEFAULTS, DiarizeAdapter


class AdapterImpl(DiarizeAdapter):
    DEFAULTS = {
        **TURN_DEFAULTS,
        **COMMON_DEFAULTS,
        "model": "nvidia/diar_streaming_sortformer_4spk-v2.1",
        # 一括処理なので、遅延は大きいが最も正確な設定(モデルカードの値)
        "chunk_len": 340,
        "right_context": 40,
        "fifo_len": 40,
        "update_period": 300,
        "cache_len": None,  # None ならモデルの既定値
    }

    def fetch(self, log) -> None:
        repo = self.p["model"]
        for r in filter(None, (repo, self.p["voice_model"])):
            hf_hub_download(r, f"{r.split('/')[-1]}.nemo")

    def diarize(self, ctx: StageContext) -> tuple[str, list[DiarSegment]]:
        model = SortformerEncLabelModel.from_pretrained(self.p["model"]).eval().cuda()
        sm = model.sortformer_modules
        sm.chunk_len = self.p["chunk_len"]
        sm.chunk_right_context = self.p["right_context"]
        sm.fifo_len = self.p["fifo_len"]
        sm.spkcache_update_period = self.p["update_period"]
        if self.p["cache_len"]:
            sm.spkcache_len = self.p["cache_len"]
        with torch.inference_mode():
            out = model.diarize(audio=[str(ctx.path("audio_16k.wav"))], batch_size=1)[0]
        segs = []
        for line in out:  # "開始 終了 speaker_N"
            start, end, spk = line.split()[:3]
            segs.append(DiarSegment(start=float(start), end=float(end), speaker=spk))
        return self.p["model"], segs
