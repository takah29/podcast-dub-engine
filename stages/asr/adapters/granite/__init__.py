"""IBM Granite Speech。単語の時刻は出さないので、区間の中で等間隔に割り当てる(評価用)。"""

import numpy as np
import torch
from dub_core.schemas import Word
from dub_core.stage_api import StageContext
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .._common import SR, ChunkedAsr, attach_times

PROMPT = "<|audio|>transcribe the speech with proper punctuation and capitalization."


class AdapterImpl(ChunkedAsr):
    DEFAULTS = {"model": "ibm-granite/granite-speech-5.0-2b"}

    def load(self, ctx: StageContext) -> str:
        self.proc = AutoProcessor.from_pretrained(self.p["model"])
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.p["model"], device_map="cuda:0", dtype=torch.bfloat16
        ).eval()
        self.prompt = self.proc.tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True
        )
        return self.p["model"]

    def transcribe(self, audio: np.ndarray) -> list[Word]:
        wav = torch.from_numpy(audio)[None]
        inp = self.proc(self.prompt, wav, device="cuda", return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=1024, do_sample=False)
        new = out[0, inp["input_ids"].shape[-1] :]
        text = self.proc.tokenizer.decode(new, skip_special_tokens=True)
        return attach_times(text, [], len(audio) / SR)
