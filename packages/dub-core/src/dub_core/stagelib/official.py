"""公式文字起こしの読み込みと、認識結果への当てはめ。

公式の本文は固有名詞や数字が正確だが、時刻がないか粗く、言いよどみを省いていたり、広告や音声
クリップが抜けていたりする。そこで、認識結果の時刻に公式の語を移し、公式にない長い区間は
認識結果を残す。
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from ..schemas import Word

_STAGE = re.compile(r"\[[^\]]*\]|\((?:[A-Z][A-Z ,.'’-]+)\)")  # [MUSIC PLAYING] (LAUGHTER)
_LABEL = re.compile(
    r"^(?:[A-Z][A-Z'’.\- ]+|[A-Z][\w'’.-]+(?: [A-Z][\w'’.-]+){0,2})(?:, [^:]{2,40})?:\s"
)
_NAME = re.compile(r"[A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*){0,2}")
_INLINE = re.compile(r"\b[A-Z][A-Z'’-]{2,}:\s")  # 行の途中に残った SMITH: など
_TIME = re.compile(r"\d+:\d\d(?::\d\d)?[.,]\d+\s*-->")
MAX_DROP = 3  # 公式にない語がこれより長く続いたら、広告やクリップとみなして認識結果を残す
MIN_SIMILAR = 0.4  # 長い食い違いは、綴りがこれより似ていなければ認識結果を残す
MAX_RATE = 6.0  # 1秒あたりの語数。これより速くなる公式の語は、音声にない(見出しなど)とみなす


def _cues(text: str) -> str:
    """VTT / SRT の本文。"""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = block.strip().splitlines()
        at = next((i for i, x in enumerate(lines) if _TIME.search(x)), None)
        if at is not None:
            body = html.unescape(re.sub(r"<[^>]*>", "", " ".join(lines[at + 1 :])))
            if not out or out[-1] != body:  # 自動字幕は、同じ行を続けて表示することがある
                out.append(body)
    return "\n".join(out)


def _json(d) -> str:
    segs = d.get("segments", []) if isinstance(d, dict) else d
    return "\n".join(str(s.get("body") or s.get("text") or "") for s in segs)


def read_transcript(path: Path) -> str:
    """VTT / SRT / JSON(Podcasting 2.0)/ TXT から、話された言葉だけを取り出す。"""
    raw = path.read_text("utf-8-sig")
    if path.suffix.lower() == ".json":
        raw = _json(json.loads(raw))
    elif _TIME.search(raw):
        raw = _cues(raw)
    lines = [x for x in (_STAGE.sub(" ", x).strip() for x in raw.splitlines()) if x]
    # 話者の名前だけの行(何度も出てくる、句点のない短い行)
    names = {x for x, n in Counter(lines).items() if n >= 3 and _NAME.fullmatch(x)}
    body = " ".join(_LABEL.sub("", x) for x in lines if x not in names)
    return " ".join(_INLINE.sub("", body).replace("--", " ").split())


def _key(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _spread(texts: list[str], start: float, end: float) -> list[Word]:
    step = max(end - start, 0.0) / max(len(texts), 1)
    return [
        Word(text=t, start=start + step * i, end=start + step * (i + 1))
        for i, t in enumerate(texts)
    ]


def apply_transcript(words: list[Word], text: str) -> tuple[list[Word], float]:
    """認識結果 `words` の本文を公式の `text` に置き換える。(新しい語の列, 一致の割合)"""
    toks = [t for t in text.split() if _key(t)]
    sm = SequenceMatcher(a=[_key(w.text) for w in words], b=[_key(t) for t in toks], autojunk=False)
    ops = sm.get_opcodes()
    # 広告が認識結果だけに、見出しなどが公式だけにあっても下がらないよう、短い方で割る
    same = sum(a2 - a1 for op, a1, a2, _, _ in ops if op == "equal")
    match = same / max(min(len(words), len(toks)), 1)
    out: list[Word] = []
    for op, a1, a2, b1, b2 in ops:
        heard, said = words[a1:a2], toks[b1:b2]
        if op == "equal":
            out += [w.model_copy(update={"text": t}) for w, t in zip(heard, said, strict=True)]
            continue
        start = heard[0].start if heard else (words[a1 - 1].end if a1 else 0.0)
        end = heard[-1].end if heard else (words[a1].start if a1 < len(words) else start)
        fits = len(said) <= (end - start) * MAX_RATE + 1
        if min(len(heard), len(said)) > MAX_DROP:  # 別の文どうしが向かい合っていないか
            a, b = ("".join(map(_key, x)) for x in ([w.text for w in heard], said))
            fits = fits and SequenceMatcher(a=a, b=b, autojunk=False).ratio() >= MIN_SIMILAR
        if said and fits and len(heard) <= len(said) * 2 + MAX_DROP:
            out += _spread(said, start, end)
        elif len(heard) > MAX_DROP or (said and heard):
            out += heard
    return out, match
