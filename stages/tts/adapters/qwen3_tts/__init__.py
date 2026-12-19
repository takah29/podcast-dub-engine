"""Qwen3-TTS Base。手本の音声とその書き起こしから声質を複製する。"""

from pathlib import Path

import numpy as np
import torch
from dub_core.stage_api import StageContext
from qwen_tts import Qwen3TTSModel

from .._common import COMMON_DEFAULTS, Job, TtsAdapter, max_seconds


class AdapterImpl(TtsAdapter):
    DEFAULTS = {
        **COMMON_DEFAULTS,
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        # True: 声の特徴だけを使う。英語の手本の抑揚や訛りが日本語に移りにくい
        "x_vector_only": False,
    }

    def load(self, ctx: StageContext) -> str:
        self.model = Qwen3TTSModel.from_pretrained(
            self.p["model"], device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.prompts = {}
        return self.p["model"]

    def synthesize(self, job: Job, ref_wav: Path, seed: int) -> tuple[np.ndarray, int]:
        if job.ref.speaker not in self.prompts:
            self.prompts[job.ref.speaker] = self.model.create_voice_clone_prompt(
                ref_audio=str(ref_wav),
                ref_text=job.ref.text,
                x_vector_only_mode=self.p["x_vector_only"],
            )
        torch.manual_seed(seed)
        wavs, sr = self.model.generate_voice_clone(
            text=job.text,
            language="Japanese",
            voice_clone_prompt=self.prompts[job.ref.speaker],
            max_new_tokens=int(max_seconds(job.text) * 12.5),  # 1秒 = 12.5 トークン
        )
        return np.asarray(wavs[0], dtype=np.float32), sr
