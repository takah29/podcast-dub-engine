"""Irodori-TTS v5。日本語専用。手本の音声から声質を複製する。話し方の指示も付けられる。"""

from pathlib import Path

import numpy as np
from dub_core.stage_api import StageContext
from irodori_tts.checkpoint import download_hf_checkpoint
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
from irodori_tts.request import SamplingRequest

from .._common import COMMON_DEFAULTS, DESIGN_TEXT, Job, TtsAdapter


class AdapterImpl(TtsAdapter):
    STYLE = True
    DEFAULTS = {
        **COMMON_DEFAULTS,
        # -MF を付けると、4段で作る蒸留版(約5倍速い。声の説明 design は使えない)
        "model": "Aratako/Irodori-TTS-v5-Small",
        "steps": None,  # None ならモデルの既定(40、-MF は 4)
        "chain": True,  # 同じ発話の前の文の音声に続けて読ませる
        "style": "",  # 話し方の説明(日本語か英語)
        # 各文の先頭に付ける話し方の札(英語)。札の無い文は平板になりやすい。空なら付けない
        "tag": "[relaxed, conversational]",
        # 手本の効き方。下げると、手本の話し方(語尾の伸び、英語の抑揚)が移りにくくなるが、
        # 声も似なくなる。3 くらいまでが目安。-MF では効かない
        "speaker_scale": 5.0,
    }

    def fetch(self, log) -> None:
        super().fetch(log)
        download_hf_checkpoint(self.p["model"])

    def load(self, ctx: StageContext) -> str:
        self.model = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=download_hf_checkpoint(self.p["model"]),
                model_device="cuda",
                codec_device="cuda",
            )
        )
        return self.p["model"]

    def _generate(self, **kw) -> tuple[np.ndarray, int]:
        r = self.model.synthesize(SamplingRequest(num_steps=self.p["steps"], **kw))
        return r.audio.float().cpu().numpy().reshape(-1), r.sample_rate

    def design(self, description: str) -> tuple[np.ndarray, int]:
        if self.model.is_meanflow:
            raise ValueError(f"{self.p['model']} は、声の説明 (design) に対応していません")
        return self._generate(text=DESIGN_TEXT, voice_caption=description, seed=self.p["seed"])

    def synthesize(self, job: Job, ref_wav: Path, seed: int) -> tuple[np.ndarray, int]:
        kw = {}
        if job.prev:
            kw = {
                "continuation_wav": str(self.ctx.path(job.prev[0])),
                "original_text": self.p["tag"] + job.prev[1],
            }
        return self._generate(
            text=self.p["tag"] + job.text,
            ref_wav=str(ref_wav),
            style_caption=job.style or self.p["style"] or None,
            cfg_scale_speaker=self.p["speaker_scale"],
            seed=seed,
            **kw,
        )
