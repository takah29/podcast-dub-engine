# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["unbabel-comet>=2.2.6", "torch==2.8.*", "setuptools<81"]
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch" }
# ///
"""CometKiwi (Unbabel/wmt22-cometkiwi-da)。HF で利用規約に同意し、HF_TOKEN を設定しておくこと。"""

import json
import sys

from comet import download_model, load_from_checkpoint

items = json.load(open(sys.argv[1], encoding="utf-8"))
model = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
json.dump(
    [float(s) for s in model.predict(items, batch_size=8, gpus=1).scores], open(sys.argv[2], "w")
)
