from pathlib import Path

import numpy as np
import torch
from dub_core.stage_api import StageContext
from huggingface_hub import snapshot_download
from voxcpm import VoxCPM

from .._audio import max_seconds
from .._common import TtsAdapter
from .._model import COMMON_DEFAULTS, Job
from .._voices import DESIGN_TEXT


class AdapterImpl(TtsAdapter):
    """VoxCPM2 で読み上げる"""

    STYLE = True
    DEFAULTS = {
        **COMMON_DEFAULTS,
        "model": "openbmb/VoxCPM2",
        # True: 手本の続きとして読ませる
        "continuation": False,
        # True: 同じ発話の前の文に続けて読ませる。False: 文ごとに読む
        "chain": True,  # "first": 発話の最初の文に続けて読ませる
        "style": "",  # 話し方の指示(例: "relaxed, conversational tone")
        "cfg_value": 2.0,
        "timesteps": 10,
    }

    def fetch(self, log) -> None:
        super().fetch(log)
        snapshot_download(self.p["model"])

    def load(self, ctx: StageContext) -> str:
        self.model = VoxCPM.from_pretrained(self.p["model"], load_denoiser=False)
        tts = self.model.tts_model
        self.tokens_per_second = tts.sample_rate / (tts.patch_size * tts._decode_chunk_size)
        return self.p["model"]

    def design(self, description: str) -> tuple[np.ndarray, int]:
        torch.manual_seed(self.p["seed"])
        x = self.model.generate(
            text=f"({description}){DESIGN_TEXT}",
            cfg_value=self.p["cfg_value"],
            inference_timesteps=self.p["timesteps"],
        )
        return np.asarray(x, dtype=np.float32).reshape(-1), self.model.tts_model.sample_rate

    def synthesize(
        self, job: Job, ref_wav: Path, seed: int, prev: tuple[str, str] | None = None
    ) -> tuple[np.ndarray, int]:
        torch.manual_seed(seed)  # generate には seed が無い
        kw = {}
        if prev:
            kw = {"prompt_wav_path": str(self.ctx.path(prev[0])), "prompt_text": prev[1]}
        elif self.p["continuation"] and job.ref.text:
            kw = {"prompt_wav_path": str(ref_wav), "prompt_text": job.ref.text}
        style = job.style or self.p["style"]
        x = self.model.generate(
            text=f"({style}){job.text}" if style else job.text,
            reference_wav_path=str(ref_wav),
            # 声が止まらなくなったときの上限
            max_len=int(max_seconds(job.text) * self.tokens_per_second),
            cfg_value=self.p["cfg_value"],
            inference_timesteps=self.p["timesteps"],
            **kw,
        )
        return np.asarray(x, dtype=np.float32).reshape(-1), self.model.tts_model.sample_rate
