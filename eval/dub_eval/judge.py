"""LLM による翻訳の採点。候補名を伏せ、発話ごとに提示順をランダム化する。"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from statistics import mean

CRITERIA = ("completeness", "accuracy", "spoken", "names")
PROMPT = """英語ポッドキャストを日本語音声に吹き替えるための訳文を採点してください。
候補はそれぞれ独立に、次の4項目を1(悪い)〜5(良い)の整数で評価します。提示順に意味はありません。

- completeness: 内容の脱落や、原文にない付け足しがないか
- accuracy: 誤訳がないか(原文の音声認識の誤りを文脈から正しく直した訳は減点しない)
- spoken: 耳で聞いて自然な、日本語の会話の話し言葉になっているか(翻訳調・書き言葉は減点)
- names: 固有名詞・数字・略語が正しく、読み上げられる表記になっているか

直前の文脈:
{context}

原文:
{source}

{candidates}

JSON だけを出力してください。形式: {{"A": {{"completeness": 5, "accuracy": 5, "spoken": 5, "names": 5}}, ...}}"""


def judge_item(
    source: str,
    context: str,
    outputs: dict[str, str],
    ask: Callable[[str], str],
    rng: random.Random,
) -> dict[str, dict[str, int]]:
    """1発話分。`outputs` は {候補名: 訳文}。返り値も候補名で引ける。"""
    names = list(outputs)
    rng.shuffle(names)
    labels = {chr(ord("A") + i): n for i, n in enumerate(names)}
    cands = "\n\n".join(f"候補{k}:\n{outputs[n] or '(訳なし)'}" for k, n in labels.items())
    prompt = PROMPT.format(context=context or "(なし)", source=source, candidates=cands)
    for _ in range(3):
        m = re.search(r"\{.*\}", ask(prompt), re.DOTALL)
        try:
            raw = json.loads(m.group()) if m else {}
            scores = {n: {c: int(raw[k][c]) for c in CRITERIA} for k, n in labels.items()}
        except (ValueError, KeyError, TypeError):
            continue
        if all(1 <= v <= 5 for s in scores.values() for v in s.values()):
            return scores
    raise ValueError("判定 LLM の出力を3回とも解釈できませんでした")


def summarize(items: list[dict[str, dict[str, int]]]) -> dict[str, dict[str, float]]:
    names = {n for it in items for n in it}
    out = {}
    for n in sorted(names):
        rows = [it[n] for it in items if n in it]
        out[n] = {c: mean(r[c] for r in rows) for c in CRITERIA}
        out[n]["mean"] = mean(out[n].values())
    return out
