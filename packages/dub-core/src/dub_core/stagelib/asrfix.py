"""LLM による認識誤りの修正を、認識誤りらしい置き換えだけに絞る。

LLM は、指示しても言い換えや「事実の訂正」をしてしまう。認識誤りなら、元の語と音が似ているか、
別の ASR が同じ語を聞き取っているはずなので、どちらでもない箇所は元に戻す。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_NUMBER = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty "
    "ninety hundred thousand million billion trillion half first second third".split()
)
_MIN_SIMILAR = 0.6


def _key(words: list[str]) -> str:
    return re.sub(r"[^a-z0-9]", "", " ".join(words).lower())


def _numbers(words: list[str]) -> list[str]:
    tokens = [re.sub(r"[^a-z0-9.]", "", w.lower()).strip(".") for w in words]
    return [t for t in tokens if t in _NUMBER or any(c.isdigit() for c in t)]


def plausible_fix(old: str, new: str, other: str = "") -> str:
    """`new` の変更箇所のうち、認めるものだけを `old` に適用した文。other は別の認識結果。"""
    a, b = old.split(), new.split()
    heard = f" {' '.join(_key([w]) for w in other.split())} "
    out: list[str] = []
    for op, i1, i2, j1, j2 in SequenceMatcher(
        a=[_key([w]) or w for w in a], b=[_key([w]) or w for w in b], autojunk=False
    ).get_opcodes():
        was, now = a[i1:i2], b[j1:j2]
        if op == "equal":
            out += was
            continue
        phrase = " ".join(_key([w]) for w in now)
        ok = bool(phrase.strip()) and f" {phrase} " in heard
        if not ok and op == "replace" and _numbers(was) == _numbers(now):
            ratio = SequenceMatcher(a=_key(was), b=_key(now), autojunk=False).ratio()
            ok = ratio >= _MIN_SIMILAR
        out += now if ok else was
    return " ".join(out)
