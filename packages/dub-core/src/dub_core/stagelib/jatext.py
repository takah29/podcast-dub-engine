"""日本語の訳文を、読み上げ単位に分ける。"""

from __future__ import annotations

import re

_SENT = re.compile(r".+?(?:[。!?!?…]+[」』)]*|$)", re.DOTALL)


def _split_at(text: str, max_chars: int) -> list[str]:
    """長い文を読点の位置で、なるべく均等に分ける。読点が無ければ上限で切る。"""
    if len(text) <= max_chars:
        return [text]
    cuts = [m.end() for m in re.finditer(r"、", text) if 0 < m.end() < len(text)]
    if not cuts:
        cuts = [max_chars]
    # 上限に収まる切れ目のうち、中央に最も近いもの。無ければ中央に最も近い読点
    mid = len(text) / 2
    ok = [c for c in cuts if c <= max_chars and len(text) - c <= max_chars]
    c = min(ok or cuts, key=lambda c: abs(c - mid))
    return _split_at(text[:c], max_chars) + _split_at(text[c:], max_chars)


def split_sentences(text: str, max_chars: int = 80, min_chars: int = 12) -> list[str]:
    """訳文を文に分ける。

    `max_chars` を超える文は読点で分ける。`min_chars` 未満の短い文(「ええ。」など)は、
    単独で読ませると不安定になるので、隣の文とまとめて読ませる。
    """
    text = re.sub(r"\s*\n\s*", "", text).strip()
    parts: list[str] = []
    for m in _SENT.finditer(text):
        s = m.group().strip()
        if re.search(r"\w", s):
            parts += _split_at(s, max_chars)
        elif s and parts:
            parts[-1] += s
    out: list[str] = []
    for s in parts:
        if out and min(len(out[-1]), len(s)) < min_chars and len(out[-1]) + len(s) <= max_chars:
            out[-1] += s
        else:
            out.append(s)
    return out
