"""話す速さ。文ごとのムラを見つけ、目立つ分だけをならす。"""

from __future__ import annotations

import re
from statistics import median

from .cer import reading

PAUSE = 0.25  # 文中の読点1つあたりの間(秒)。発音している時間だけで比べるために除く
MIN_MORAS = 12  # これより短い文は、速さを測っても当てにならない


def moras(text: str) -> int:
    return len(re.sub("[ァィゥェォャュョヮ]", "", reading(text)))


def rate(text: str, seconds: float) -> float | None:
    """1秒あたりの拍数。短い文は None。"""
    n = moras(text)
    pauses = len(re.findall("[、。？！…]", text.rstrip("、。？！…")))
    return n / max(seconds - PAUSE * pauses, 0.1) if n >= MIN_MORAS else None


def medians(rates: list[tuple[str, float | None]]) -> dict[str, float]:
    """話者ごとの普段の速さ。測れる文が少ない話者は、全員の値で代用する。"""
    by: dict[str, list[float]] = {}
    for spk, r in rates:
        by.setdefault(spk, [])
        if r:
            by[spk].append(r)
    every = [r for v in by.values() for r in v]
    if not every:
        return {}
    return {spk: median(v if len(v) >= 5 else every) for spk, v in by.items()}


def tempo(r: float | None, usual: float | None, band: float, limit: float = 1.4) -> float:
    """再生を速める倍率。普段の速さの ±band に収まる最小限だけ変え、自然な緩急は残す。"""
    if not r or not usual or not band:
        return 1.0
    goal = min(max(r, usual * (1 - band)), usual * (1 + band))
    return round(min(max(goal / r, 1 / limit), limit), 3)
