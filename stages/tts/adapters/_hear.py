"""読み上げた音声を書き取る。Cohere Transcribe 2 の環境(asr)で動く。"""

import numpy as np
import soundfile as sf
import torch
from dub_core.stage_api import Adapter, StageContext
from librosa import resample
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from ._gpu import with_memory

SR = 16000


class AdapterImpl(Adapter):
    DEFAULTS = {"model": "", "paths": []}

    def run(self, ctx: StageContext) -> None:
        self.proc = AutoProcessor.from_pretrained(self.p["model"])
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.p["model"], device_map="cuda:0"
        ).eval()
        paths, heard = self.p["paths"], []
        for n, path in enumerate(paths, 1):
            x, sr = sf.read(ctx.path(path), dtype="float32")
            heard.append(with_memory(self._hear, resample(x, orig_sr=sr, target_sr=SR)))
            if n % 50 == 0 or n == len(paths):
                ctx.log(f"検査 {n}/{len(paths)} 文")
        ctx.result.metrics = {"heard": heard}

    def _hear(self, x: np.ndarray) -> str:
        inp = self.proc.apply_transcription_request(x, language="ja", sampling_rate=SR)
        inp = inp.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=200)
        text = self.proc.decode(getattr(out, "sequences", out), skip_special_tokens=True)
        return (text if isinstance(text, str) else " ".join(text)).strip()
