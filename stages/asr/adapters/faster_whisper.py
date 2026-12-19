"""Whisper (faster-whisper)。比較の基準。"""

import ctypes
import importlib.util
from pathlib import Path

import numpy as np
from dub_core.schemas import Word
from dub_core.stage_api import StageContext

from ._common import ChunkedAsr


def _preload_cuda() -> None:
    """pip で入れた cuBLAS / cuDNN を、ctranslate2 が見つけられるように先に読み込む。"""
    for pkg, pattern in (("nvidia.cublas", "libcublas*.so.12"), ("nvidia.cudnn", "libcudnn*.so.9")):
        for base in importlib.util.find_spec(pkg).submodule_search_locations:
            # 依存される側(Lt)から読む
            for so in sorted(Path(base, "lib").glob(pattern), key=lambda p: "Lt" not in p.name):
                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)


class AdapterImpl(ChunkedAsr):
    DEFAULTS = {
        "model": "large-v3",
        "compute_type": "float16",
        "beam_size": 5,
        "use_context": False,
    }

    def load(self, ctx: StageContext) -> str:
        _preload_cuda()
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            self.p["model"], device="cuda", compute_type=self.p["compute_type"]
        )
        m = ctx.meta
        # 番組情報を渡すと、数十語をまとめて落とすことが増える(評価で確認)。既定では渡さない
        self.prompt = (
            " ".join(x for x in (m.show, m.title, (m.show_notes or "")[:400]) if x) or None
            if self.p["use_context"]
            else None
        )
        return f"faster-whisper {self.p['model']}"

    def transcribe(self, audio: np.ndarray) -> list[Word]:
        segs, _ = self.model.transcribe(
            audio,
            language="en",
            beam_size=self.p["beam_size"],
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=self.prompt,
        )
        return [Word(text=w.word, start=w.start, end=w.end) for s in segs for w in s.words]
