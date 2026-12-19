"""公式文字起こし(ブラウザで保存した本文)を、評価用の正解(話者と発言の列)にする。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


@dataclass
class Line:
    speaker: str
    text: str


_NPR = re.compile(r"^([A-Z][A-Z'’.\- ]+?)(?:, [^:]{2,40})?: ?(.*)$")
_STAGE = re.compile(r"\[[^\]]*\]|\((?:SOUNDBITE|LAUGHTER|CROSSTALK|MUSIC|APPLAUSE)[^)]*\)")


_BBC_END = re.compile(
    r"(?i)^(next|latest|what do you think of the new|downloads?|more 6 minute|find (us|an|more)|(try|practise|learn) .*your .*"
    r"(level|skills)|related|subscribe)\b"
)


def _clean(text: str) -> str:
    return " ".join(_STAGE.sub(" ", text).split())


def parse_npr(text: str) -> list[Line]:
    """`SMITH: …` の形。初出だけフルネームなので、以降の姓に揃える。"""
    out: list[Line] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := _NPR.match(line):
            name, body = m.group(1), m.group(2)
            speaker = name if name in ("ANNOUNCER", "ALL", "BOTH") else name.split()[-1]
            out.append(Line(speaker, body))
        elif out:
            out[-1].text += " " + line
    out = [Line(x.speaker, _clean(x.text)) for x in out]
    return [x for x in out if x.text]


def parse_bbc(text: str) -> list[Line]:
    """`TRANSCRIPT` の後に、話者名だけの行と発言の行が続く形。"""
    lines = text.split("\nTRANSCRIPT\n", 1)[-1].splitlines()
    lines = [x.strip() for x in lines if x.strip() and not x.startswith("Note:")]
    out: list[Line] = []
    known: dict[str, int] = {}
    for x in lines:
        # 末尾が句点の短い発言("I'm Ann.")を人名と取り違えない
        if re.fullmatch(r"(?:(?:Dr|Prof|Mr|Ms|Mrs)\.? )?[A-Z][\w'’-]+(?: [A-Z][\w'’-]+){0,2}", x):
            known[x] = known.get(x, 0) + 1
    hosts = {k for k, n in known.items() if n >= 3}
    for i, x in enumerate(lines):
        is_name = x in known and i + 1 < len(lines) and lines[i + 1] not in known
        if x in hosts or (is_name and out and len(x.split()) >= 2):
            out.append(Line(x, ""))
        elif _BBC_END.match(x):
            break  # 本文の後ろの案内
        elif out:
            out[-1].text += " " + x
    merged: list[Line] = []
    for x in out:
        if not x.text.strip():
            continue
        if merged and merged[-1].speaker == x.speaker:
            merged[-1].text += x.text
        else:
            merged.append(x)
    return [Line(x.speaker, _clean(x.text)) for x in merged]


def load_reference(episode: Path) -> list[Line] | None:
    raw = episode / "transcript_raw.txt"
    if not raw.exists():
        return None
    text = raw.read_text("utf-8")
    return parse_bbc(text) if "\nTRANSCRIPT\n" in text else parse_npr(text)


def spans_for_turns(turns: list[str], reference: str) -> list[str]:
    """認識結果の各発話に対応する、公式文字起こしの部分を返す。

    訳は、認識結果ではなく実際に話された内容を基準に採点する。そうすれば、認識の誤りを
    訳で取り戻せたかどうかが点数に出る。公式の本文は、漏れも重なりもなく発話に割り当てる。
    """

    def norm(w: str) -> str:
        return re.sub(r"[^a-z0-9]", "", w.lower())

    ref = reference.split()
    hyp = [(norm(w), i) for i, t in enumerate(turns) for w in t.split()]
    sm = SequenceMatcher(a=[h[0] for h in hyp], b=[norm(w) for w in ref], autojunk=False)
    owner: list[int | None] = [None] * len(ref)
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op in ("equal", "replace"):
            for b in range(b1, b2):
                # 置き換わった区間は、長さの比で対応させる
                owner[b] = hyp[a1 + (b - b1) * (a2 - a1) // (b2 - b1)][1]
    last = next((o for o in owner if o is not None), 0)
    out: list[list[str]] = [[] for _ in turns]
    for w, o in zip(ref, owner, strict=True):
        last = last if o is None else o  # 認識が落とした語は、直前の発話に付ける
        out[last].append(w)
    return [" ".join(x) for x in out]
