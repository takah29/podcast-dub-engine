# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.8.*", "torchaudio==2.8.*", "torchvision==0.23.*", "utmosv2 @ git+https://github.com/sarulab-speech/UTMOSv2.git"]
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch" }
# torchaudio = { index = "pytorch" }
# torchvision = { index = "pytorch" }
# ///
"""UTMOSv2 による自然性の MOS 予測(1〜5、大きいほど良い)。"""

import json
import sys

import utmosv2

items = json.load(open(sys.argv[1], encoding="utf-8"))
model = utmosv2.create_model(pretrained=True)
out = [float(model.predict(input_path=i["path"], verbose=False)) for i in items]
json.dump(out, open(sys.argv[2], "w"))
