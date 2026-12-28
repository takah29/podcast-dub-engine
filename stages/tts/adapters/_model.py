from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dub_core.schemas import Ref
from dub_core.stage_api import Adapter, StageContext

from ._gpu import free_gpu_memory

COMMON_DEFAULTS = {
    "max_chars": 80,
    "min_chars": 12,
    "cer_threshold": 0.15,
    "cer_target": 0.05,  # これ以下なら、作り直さない
    "max_retries": 2,  # 作り直しの上限
    "judge": "CohereLabs/cohere-transcribe-2.0",  # 読み上げの検査に使う ASR
    "seed": 0,
    # 話者の名前か記号(S1 など)→ 声の指定
    #   preset: 同梱の声の名前(stages/tts/voices/)
    #   ref: 手本にする音声ファイル(5〜20 秒)、text: その書き起こし
    #   design: 声の説明、style: 話し方の指示(ほかと併用できる)
    "voices": {},
    # 指定のない話者の声。preset = 同梱の声、original = 元の音声を参照した声
    "default_voice": "preset",
}


@dataclass
class Job:
    """読み上げる1文"""

    utt_id: str
    index: int
    text: str
    ref: Ref
    style: str = ""
    prev: int | None = None  # 続きとして読ませる、同じ発話の前の文の番号


class TtsModel(Adapter):
    """読み上げのモデル。各 adapter が実装する"""

    STYLE = False  # 話し方の指示を文で受け取れるか
    name = ""  # モデル名

    def fetch(self, log) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(self.p["judge"])

    @abstractmethod
    def load(self, ctx: StageContext) -> str:
        """モデルを読み込み、モデル名を返す"""

    @abstractmethod
    def synthesize(
        self, job: Job, ref_wav: Path, seed: int, prev: tuple[str, str] | None = None
    ) -> tuple[np.ndarray, int]:
        """1文を読み上げる。prev は続きとして読ませる前の文(音声, 文)。(モノラル波形, サンプルレート)"""

    def design(self, description: str) -> tuple[np.ndarray, int]:
        """声の説明から手本の音声を作る"""
        raise ValueError(f"{type(self).__module__} は、声の説明 (design) に対応していません")

    def original_refs(self, refs: dict[str, Ref]) -> dict[str, Ref]:
        """元の音声から取った手本を、モデルに合うものに替える。モデルを読み込む前に呼ばれる"""
        return refs

    def unload(self) -> None:
        """モデルを降ろして GPU を空ける"""
        self.model = None
        free_gpu_memory()
