"""Cohere Transcribe 2(単語の時刻付き)。"""

import numpy as np
import torch
from dub_core.schemas import Word
from dub_core.stage_api import StageContext
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .._common import SR, ChunkedAsr


class AdapterImpl(ChunkedAsr):
    DEFAULTS = {"model": "CohereLabs/cohere-transcribe-2.0"}

    def fetch(self, log) -> None:
        snapshot_download(self.p["model"])

    def load(self, ctx: StageContext) -> str:
        self.proc = AutoProcessor.from_pretrained(self.p["model"])
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.p["model"], device_map="cuda:0"
        ).eval()
        return self.p["model"]

    def transcribe(self, audio: np.ndarray) -> list[Word]:
        inp = self.proc.apply_transcription_request(audio, language="en", sampling_rate=SR)
        idx = inp["audio_chunk_index"]
        inp = inp.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inp, return_alignment_logits=True, max_new_tokens=1024)
        texts = self.proc.decode(out.sequences, skip_special_tokens=True)
        chunks = self.proc.align_word_timestamps(
            texts,
            out.alignment_logits,
            inp["attention_mask"],
            language="en",
            audio_chunk_index=idx,
        )[0]["chunks"]
        return [
            Word(text=c["text"], start=c["timestamp"][0], end=c["timestamp"][1]) for c in chunks
        ]
