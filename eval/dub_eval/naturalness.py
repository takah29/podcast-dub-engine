"""会話としての自然さの一対比較。

1発話ずつの採点では、掛け合いのつながり、口調の一貫性、会話の調子を測れない。そこで
連続する数ターンを台本としてまとめて読ませ、どちらが本物の日本語の会話に聞こえるかを選ばせる。
提示順の偏りを打ち消すため、必ず順序を入れ替えて2回聞き、判定が割れたら引き分けとする。
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from itertools import combinations

PROMPT = """2つの台本は、同じ英語ポッドキャストの同じ場面を日本語に吹き替えるためのものです。
声に出して読んだとき、日本人どうしが実際に話しているように聞こえるのはどちらかを選んでください。

見る点:
- 日本語で最初から話したような言い回しか(直訳の語順、「それは〜です」「あなた」「彼ら」の多用は不自然)
- 掛け合いがつながっているか(前の人の発言を受けた返し、相づち、終助詞)
- 一文の長さと情報の出し方が、耳で聞いて追えるか
- 同じ話者の口調(敬体・常体、一人称)が一貫しているか
- くだけすぎ、芝居がかりすぎになっていないか

長さや丁寧さそのものでは優劣をつけません。ただし、原文の内容を変えたり落としたりして
自然に見せている台本は負けとします。

原文:
{source}

台本1:
{one}

台本2:
{two}

JSON だけを出力してください。形式: {{"reason": "決め手を1文で", "winner": 1 または 2 または 0(差がない)}}"""


def script(lines: list[tuple[str, str]]) -> str:
    return "\n".join(f"{spk}: {text}" for spk, text in lines if text)


def _ask_once(source: str, one: str, two: str, ask: Callable[[str], str]) -> tuple[int, str]:
    prompt = PROMPT.format(source=source, one=one, two=two)
    for _ in range(3):
        m = re.search(r"\{.*\}", ask(prompt), re.DOTALL)
        try:
            d = json.loads(m.group()) if m else {}
            if d["winner"] in (0, 1, 2):
                return d["winner"], str(d.get("reason", ""))
        except (ValueError, KeyError, TypeError):
            continue
    raise ValueError("判定 LLM の出力を3回とも解釈できませんでした")


def compare(source: str, a: str, b: str, ask: Callable[[str], str]) -> tuple[float, list[str]]:
    """a の得点(勝ち 1、引き分け 0.5、負け 0)と理由。"""
    w1, r1 = _ask_once(source, a, b, ask)
    w2, r2 = _ask_once(source, b, a, ask)
    votes = {1: 1, 2: -1, 0: 0}[w1] + {1: -1, 2: 1, 0: 0}[w2]
    return (1.0 if votes > 0 else 0.0 if votes < 0 else 0.5), [r1, r2]


def tournament(
    windows: list[dict],
    ask: Callable[[str], str],
    rng: random.Random | None = None,
) -> dict[str, dict]:
    """総当たり。windows は {"source": 原文の台本, "outputs": {候補名: 訳の台本}} の列。"""
    rng = rng or random.Random(0)
    score: dict[str, list[float]] = {}
    reasons: dict[str, list[str]] = {}
    for w in windows:
        pairs = list(combinations(sorted(w["outputs"]), 2))
        rng.shuffle(pairs)
        for a, b in pairs:
            s, why = compare(w["source"], w["outputs"][a], w["outputs"][b], ask)
            score.setdefault(a, []).append(s)
            score.setdefault(b, []).append(1 - s)
            reasons.setdefault(f"{a} vs {b}", []).extend(why)
    rate = {n: sum(v) / len(v) for n, v in score.items()}
    return {
        "win_rate": dict(sorted(rate.items(), key=lambda kv: -kv[1])),
        "games": {n: len(v) for n, v in score.items()},
        "reasons": reasons,
    }
