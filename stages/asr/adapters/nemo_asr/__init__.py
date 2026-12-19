"""NVIDIA NeMo の ASR(Parakeet TDT、Nemotron など)。"""

import nemo.collections.asr as nemo_asr
import numpy as np
import torch
from dub_core.schemas import Word
from dub_core.stage_api import StageContext

from .._common import ChunkedAsr


class AdapterImpl(ChunkedAsr):
    DEFAULTS = {"model": "nvidia/parakeet-tdt-0.6b-v3", "target_lang": None}

    def load(self, ctx: StageContext) -> str:
        self.model = nemo_asr.models.ASRModel.from_pretrained(self.p["model"]).eval().cuda()
        return self.p["model"]

    def transcribe(self, audio: np.ndarray) -> list[Word]:
        kw = {"target_lang": self.p["target_lang"]} if self.p["target_lang"] else {}
        with torch.inference_mode():
            hyp = self.model.transcribe([audio], timestamps=True, verbose=False, **kw)[0]
        return [Word(text=w["word"], start=w["start"], end=w["end"]) for w in hyp.timestamp["word"]]
