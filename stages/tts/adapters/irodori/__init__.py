"""Irodori-TTS v5。日本語専用。手本の音声から声質を複製する。話し方の指示も付けられる。"""

from pathlib import Path

import numpy as np
from dub_core.schemas import Ref
from dub_core.stage_api import StageContext
from irodori_tts.checkpoint import download_hf_checkpoint
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
from irodori_tts.request import SamplingRequest

from .._common import COMMON_DEFAULTS, DESIGN_TEXT, Job, TtsAdapter
from .._ja_ref import japanese_refs


class AdapterImpl(TtsAdapter):
    STYLE = True
    ja_refs: frozenset[str] = frozenset()  # 日本語の手本のパス
    DEFAULTS = {
        **COMMON_DEFAULTS,
        # -MF を付けると、4段で作る蒸留版(約5倍速い。声の説明 design は使えない)
        "model": "Aratako/Irodori-TTS-v5-Small",
        "spell_out": False,  # AI、14A、2028年 を、そのまま正しく読める
        "steps": None,  # None ならモデルの既定(40、-MF は 4)
        "chain": True,  # 同じ発話の前の文の音声に続けて読ませる
        "style": "",  # 話し方の説明(日本語か英語)
        # 各文の先頭に付ける話し方の札(英語)。札の無い文は平板になりやすい。空なら付けない
        "tag": "[relaxed, conversational]",
        # 声を複製するとき、元の英語の音声から日本語の手本を作り、それを使う。英語の手本では、
        # 語尾の伸びや英語の抑揚まで移るため。False なら英語の手本をそのまま使う
        "ja_ref": True,
        # 日本語の手本で読むときの、話し方の説明(style の指定があれば、そちらを使う)
        "clone_style": "自然な日本語の話し方。標準語の抑揚で、語尾を伸ばさず、歯切れよく話す。",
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

    def clone_refs(self, refs: dict[str, Ref]) -> dict[str, Ref]:
        if not self.p["ja_ref"]:
            return refs
        out = japanese_refs(self.ctx, refs)
        self.ja_refs = frozenset(out[k].path for k in refs if out[k].path != refs[k].path)
        return out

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
        style = job.style or self.p["style"]
        if not style and job.ref.path in self.ja_refs:
            style = self.p["clone_style"]
        return self._generate(
            text=self.p["tag"] + job.text,
            ref_wav=str(ref_wav),
            style_caption=style or None,
            seed=seed,
            **kw,
        )
