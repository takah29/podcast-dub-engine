# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.8.*", "torchaudio==2.8.*", "speechbrain>=1.0", "soundfile", "requests", "huggingface_hub<1"]
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch" }
# torchaudio = { index = "pytorch" }
# ///
"""話者類似度: ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb) の埋め込みのコサイン類似度。"""

import json
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from speechbrain.inference.speaker import EncoderClassifier

items = json.load(open(sys.argv[1], encoding="utf-8"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = EncoderClassifier.from_hparams(
    "speechbrain/spkrec-ecapa-voxceleb",
    savedir=str(Path.home() / ".cache" / "speechbrain" / "ecapa"),
    run_opts={"device": dev},
)
cache = {}


def emb(path):
    if path not in cache:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = AF.resample(torch.from_numpy(x.mean(1)), sr, 16000)
        cache[path] = torch.nn.functional.normalize(model.encode_batch(x[None])[0, 0], dim=0)
    return cache[path]


json.dump([float(emb(i["a"]) @ emb(i["b"])) for i in items], open(sys.argv[2], "w"))
