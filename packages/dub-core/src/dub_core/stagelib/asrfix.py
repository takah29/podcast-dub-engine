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
_SAME_NAME = 0.75  # 辞書の名前と、綴りがこれ以上似ている名前は、同じ人の聞き間違いとみなす
_HEARD_NAME = 0.5  # LLM が聞き間違いだと挙げたものは、もう少し離れていても認める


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


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(a=_key([a]), b=_key([b]), autojunk=False).ratio()


def name_fixes(text: str, names: list[str], heard: dict[str, str]) -> dict[str, str]:
    """聞き間違えた名前の綴り → 正しい綴り。

    names: 正しい綴り(番組の辞書など)、heard: LLM が挙げた「台本での綴り → 正しい綴り」。
    """
    heard = {re.sub(r"['’]s$", "", was): now for was, now in heard.items()}
    out = {
        was: now
        for was, now in heard.items()
        if _key([was]) != _key([now])
        and len(was.split()) == len(now.split())
        and re.search(rf"\b{re.escape(was)}\b", text)
        and not _numbers(was.split())
        and _similar(was, now) >= _HEARD_NAME
    }
    # 人名や作品名のような、大文字で始まる2〜3語の並びを、辞書の名前と比べる
    known = {_key([n]) for n in names}
    full = [n for n in names if re.fullmatch(r"[A-Z][\w'’-]+(?: [A-Z][\w'’-]+){1,2}", n)]
    for n in (2, 3):
        # 1語ずつずらして、重なりも含めてすべての並びを見る
        for m in re.finditer(rf"(?=\b((?:[A-Z][\w'’-]+ ){{{n - 1}}}[A-Z][\w'’-]+)\b)", text):
            was = re.sub(r"['’]s$", "", m.group(1))
            if was in out or _key([was]) in known:
                continue
            same = [
                x
                for x in full
                if len(x.split()) == n
                and all(
                    _similar(a, b) >= _HEARD_NAME
                    for a, b in zip(was.split(), x.split(), strict=True)
                )
            ]
            best = max(same, key=lambda x: _similar(was, x), default=None)
            if best and _similar(was, best) >= _SAME_NAME:
                out[was] = best
    return out


def fix_names(text: str, fixes: dict[str, str]) -> str:
    for was in sorted(fixes, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(was)}\b", fixes[was], text)
    return text


# 政権の期を番号で呼ぶ言い方。during Tramble won のように、動詞として聞き取られると意味が変わる
_TERM = re.compile(r"\b(during|in|under) (Tramble) (won|one|two)\b(?! point)", re.IGNORECASE)


def spell_out_terms(text: str) -> str:
    """during Tramble won(= Tramble one)→ during Tramble's first term。"""
    nth = {"two": "second"}
    return _TERM.sub(lambda m: f"{m[1]} {m[2]}'s {nth.get(m[3].lower(), 'first')} term", text)
