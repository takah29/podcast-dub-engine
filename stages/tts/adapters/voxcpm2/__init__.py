"""VoxCPM2。手本の音声から声質を複製する。話し方の指示も付けられる。"""

from pathlib import Path

import numpy as np
import torch
from dub_core.stage_api import StageContext
from voxcpm import VoxCPM

from .._common import COMMON_DEFAULTS, Job, TtsAdapter


class AdapterImpl(TtsAdapter):
    DEFAULTS = {
        **COMMON_DEFAULTS,
        "model": "openbmb/VoxCPM2",
        # True: 手本の続きとして読ませる。声は最も似るが、英語の手本の発音が移りやすい
        "continuation": False,
        "style": "",  # 話し方の指示(例: "relaxed, conversational tone")
        "cfg_value": 2.0,
        "timesteps": 10,
    }

    def load(self, ctx: StageContext) -> str:
        self.model = VoxCPM.from_pretrained(self.p["model"], load_denoiser=False)
        return self.p["model"]

    def synthesize(self, job: Job, ref_wav: Path, seed: int) -> tuple[np.ndarray, int]:
        torch.manual_seed(seed)  # 2.0.3 の generate には seed が無い
        kw = {}
        if self.p["continuation"]:
            kw = {"prompt_wav_path": str(ref_wav), "prompt_text": job.ref.text}
        x = self.model.generate(
            text=f"({self.p['style']}){job.text}" if self.p["style"] else job.text,
            reference_wav_path=str(ref_wav),
            cfg_value=self.p["cfg_value"],
            inference_timesteps=self.p["timesteps"],
            **kw,
        )
        return np.asarray(x, dtype=np.float32).reshape(-1), self.model.tts_model.sample_rate
