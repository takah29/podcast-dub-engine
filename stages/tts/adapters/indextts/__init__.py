"""IndexTTS 2.5。手本の音声から声質を複製する。感情と話す速さを別に指定できる。"""

import os
from pathlib import Path

import numpy as np
import torch
from dub_core.paths import data_home
from dub_core.stage_api import StageContext
from huggingface_hub import snapshot_download

from .._common import COMMON_DEFAULTS, Job, TtsAdapter

_cache = os.environ.get("HF_HUB_CACHE")
from indextts.infer_v2_5 import IndexTTS2

# indextts は読み込み時に HF_HUB_CACHE を作業フォルダの中へ書き換える。判定用 ASR に響くので戻す
if _cache is None:
    os.environ.pop("HF_HUB_CACHE", None)
else:
    os.environ["HF_HUB_CACHE"] = _cache


class AdapterImpl(TtsAdapter):
    DEFAULTS = {
        **COMMON_DEFAULTS,
        "model": "IndexTeam/IndexTTS-2.5",
        "duration_factor": 1.0,  # 1 より大きいと遅く、小さいと速く読む
    }

    def load(self, ctx: StageContext) -> str:
        # 補助モデルが同じフォルダに追加されるので、共有のキャッシュには置かない
        root = data_home() / "models" / self.p["model"].replace("/", "--")
        snapshot_download(self.p["model"], local_dir=root)
        self.model = IndexTTS2(
            cfg_path=str(root / "config.yaml"),
            model_dir=str(root),
            use_bf16=True,
            use_cuda_kernel=False,
        )
        self.model.low_vram = False  # 40 字ごとの自動分割を止める(文の分割は共通部分で行う)
        return self.p["model"]

    def synthesize(self, job: Job, ref_wav: Path, seed: int) -> tuple[np.ndarray, int]:
        torch.manual_seed(seed)
        sr, x = self.model.infer(
            spk_audio_prompt=str(ref_wav),
            text=job.text,
            output_path=None,
            lang="JA",
            duration_factor=self.p["duration_factor"],
        )
        x = np.asarray(x).reshape(-1)
        return (x.astype(np.float32) / 32768 if x.dtype == np.int16 else x.astype(np.float32)), sr
