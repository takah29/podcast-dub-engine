"""Qwen3-ASR。単語の時刻は Qwen3-ForcedAligner で付ける。"""

import numpy as np
import torch
from dub_core.schemas import Word
from dub_core.stage_api import StageContext
from qwen_asr import Qwen3ASRModel

from .._common import SR, ChunkedAsr, attach_times


class AdapterImpl(ChunkedAsr):
    DEFAULTS = {
        "model": "Qwen/Qwen3-ASR-1.7B",
        "aligner": "Qwen/Qwen3-ForcedAligner-0.6B",
        # 番組情報を文脈として渡す。発話の無い所で、渡した文を復唱することがある(評価で確認)
        "use_context": False,
    }

    def load(self, ctx: StageContext) -> str:
        kw = {"dtype": torch.bfloat16, "device_map": "cuda:0"}
        self.model = Qwen3ASRModel.from_pretrained(
            self.p["model"],
            max_new_tokens=1024,
            forced_aligner=self.p["aligner"],
            forced_aligner_kwargs=dict(kw),
            **kw,
        )
        m = ctx.meta
        self.context = (
            " ".join(x for x in (m.show, m.title, (m.show_notes or "")[:600]) if x)
            if self.p["use_context"]
            else ""
        )
        return f"{self.p['model']} + {self.p['aligner']}"

    def transcribe(self, audio: np.ndarray) -> list[Word]:
        r = self.model.transcribe(
            audio=(audio, SR), language="English", context=self.context, return_time_stamps=True
        )[0]
        times = [(t.text, t.start_time, t.end_time) for t in r.time_stamps or []]
        # 整列の結果は句読点が落ちているので、元の表記に時刻を移す
        return attach_times(r.text, times, len(audio) / SR)
