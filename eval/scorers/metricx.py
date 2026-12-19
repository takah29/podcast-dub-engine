# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.8.*", "transformers>=4.46,<5", "sentencepiece", "protobuf", "accelerate"]
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch" }
# ///
"""MetricX-24 hybrid large(参照なしの品質推定)。0〜25 で小さいほど良い。

google-research/metricx の MT5ForRegression と同じ計算: デコーダに開始トークンを1つ与え、
その位置の logits のうち <extra_id_10> を回帰値として読み、0〜25 に切り詰める。
"""

import json
import sys

import torch
from transformers import AutoTokenizer, MT5ForConditionalGeneration

items = json.load(open(sys.argv[1], encoding="utf-8"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("google/mt5-large", legacy=False, use_fast=False)
model = MT5ForConditionalGeneration.from_pretrained(
    "google/metricx-24-hybrid-large-v2p6-bfloat16", torch_dtype=torch.bfloat16
)
model.to(dev).eval()
out = []
for i in items:
    ids = tok(
        f"source: {i['src']} candidate: {i['mt']}", truncation=True, max_length=1536
    ).input_ids
    ids = torch.tensor([ids[:-1]], device=dev)  # 学習時と同じく EOS を除く
    with torch.inference_mode():
        logits = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            decoder_input_ids=torch.zeros((1, 1), dtype=torch.long, device=dev),
        ).logits
    out.append(float(logits[0, 0, 250089].float().clamp(0, 25)))
json.dump(out, open(sys.argv[2], "w"))
