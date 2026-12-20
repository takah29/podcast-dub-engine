"""単語への話者の割り当てと、発話(話者交代の単位)の組み立て。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise

from ..schemas import DiarSegment, Turn, Word

BACKCHANNELS = frozenset(
    [
        *"yeah yep yes yup right okay ok uh-huh mhm mm-hmm mm hmm hm huh wow oh ah uh um".split(),
        *"sure exactly totally really nice great cool absolutely definitely gotcha true".split(),
        *"interesting".split(),
        *["of course", "i see", "got it", "oh wow", "oh yeah", "yeah yeah", "yeah right"],
        *["right right", "that's right", "makes sense", "no way", "oh my god", "oh my gosh"],
        *["oh really", "for sure"],
    ]
)


@dataclass
class TurnParams:
    max_backchannel_words: int = 3  # これ以下の語数で、かつ短ければ相づち
    max_backchannel_sec: float = 1.0
    max_gap_sec: float = 2.0  # 同じ話者でもこれ以上黙ったら別の発話にする
    max_turn_sec: float = 45.0  # 長い独演を、文末でいくつかの発話に分ける長さ
    backchannels: frozenset[str] = field(default=BACKCHANNELS)


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s'-]", " ", text.lower()).split())


def assign_speakers(words: list[Word], diar: list[DiarSegment]) -> list[Word]:
    """単語ごとに、重なりが最も長い話者を割り当てる。重ならなければ最も近い区間の話者。"""
    segs = sorted(diar, key=lambda s: s.start)
    if not segs:
        return [w.model_copy(update={"speaker": "S0"}) for w in words]
    out = []
    lo = 0
    longest = max(s.duration for s in segs)
    for w in sorted(words, key=lambda w: w.start):
        while lo < len(segs) and segs[lo].start < w.start - longest - 1:
            lo += 1
        overlap: dict[str, float] = {}
        for s in segs[lo:]:
            if s.start >= w.end:
                break
            d = min(s.end, w.end) - max(s.start, w.start)
            if d > 0:
                overlap[s.speaker] = overlap.get(s.speaker, 0) + d
        if overlap:
            prev = out[-1].speaker if out else None
            spk = max(overlap, key=overlap.get)
            # 声が重なっている所では、話し続けている人の言葉とみなす(割り込みは短い相づちが多い)
            if overlap.get(prev, 0) >= 0.5 * (w.end - w.start):
                spk = prev
        else:
            mid = (w.start + w.end) / 2
            spk = min(segs, key=lambda s: max(s.start - mid, mid - s.end)).speaker
        # 話者分離がほとんど拾えなかった "Huh." などの反応は、次に話し始める人のものとみなす
        if (
            sum(overlap.values()) < 0.2 * (w.end - w.start)
            and w.text[-1:] in ".?!"
            and normalize(w.text) in BACKCHANNELS
            and (not out or out[-1].text[-1:] in ".?!")
            and (nxt := next((s for s in segs if s.start >= w.end), None))
            and nxt.start - w.end < 2.5
        ):
            spk = nxt.speaker
        out.append(w.model_copy(update={"speaker": spk}))
    return out


def _smooth(words: list[Word]) -> list[Word]:
    """話者分離の境界のずれを、単語のつながり方から直す。"""
    ws = list(words)
    # 文の途中の数語だけ話者が変わり、前後と途切れずつながるなら、話し続けている人の言葉とみなす
    # (相手の相づちが重なった所で起きやすい)。相づちの語や、文として終わっているものは残す
    i = 1
    while i < len(ws):
        j = i
        while j < len(ws) and ws[j].speaker == ws[i].speaker:
            j += 1
        a, run = ws[i - 1], ws[i:j]
        if (
            j < len(ws)
            and a.speaker == ws[j].speaker != run[0].speaker
            and len(run) <= 3
            and run[-1].end - run[0].start <= 1.0
            and run[0].start - a.end < 0.15
            and ws[j].start - run[-1].end < 0.15
            and run[-1].text[-1:] not in ".?!"
            and normalize(" ".join(w.text for w in run)) not in BACKCHANNELS
        ):
            ws[i:j] = [w.model_copy(update={"speaker": a.speaker}) for w in run]
        i = j
    # 文頭・文末の1語が隣の話者に付いているずれを直す
    for i in range(1, len(ws) - 1):
        a, w, b = ws[i - 1], ws[i], ws[i + 1]
        if (
            a.speaker == w.speaker != b.speaker
            and a.text[-1:] in ".?!"
            and w.text[-1:] not in ".?!"
            and b.start - w.end < 0.15
            and normalize(b.text) not in BACKCHANNELS
        ):
            ws[i] = w.model_copy(update={"speaker": b.speaker})
        elif (
            a.speaker != w.speaker == b.speaker
            and w.text[-1:] in ".?!"
            and a.text[-1:] not in ".?!,"
            and w.start - a.end < 0.15
            and normalize(w.text) not in BACKCHANNELS
        ):
            ws[i] = w.model_copy(update={"speaker": a.speaker})
    return ws


def _make(words: list[Word], kind: str = "speech") -> Turn:
    return Turn(
        id="",
        speaker=words[0].speaker or "S0",
        start=words[0].start,
        end=max(w.end for w in words),
        text=" ".join(w.text.strip() for w in words),
        words=words,
        kind=kind,
    )


def is_backchannel(t: Turn, p: TurnParams) -> bool:
    if normalize(t.text) in p.backchannels:
        return True
    short = len(t.words) <= p.max_backchannel_words and t.duration <= p.max_backchannel_sec
    return short and t.text.rstrip()[-1:] != "?"  # 短い問い返しは会話の一部として残す


def _split_long(t: Turn, max_sec: float) -> list[Turn]:
    out, cur = [], []
    for w in t.words:
        cur.append(w)
        if w.text.rstrip()[-1:] in ".?!" and w.end - cur[0].start >= max_sec:
            out.append(_make(cur))
            cur = []
    if cur:
        # 端切れは前にくっつける
        if out and cur[-1].end - cur[0].start < max_sec / 4:
            out[-1] = _make(out[-1].words + cur)
        else:
            out.append(_make(cur))
    return out


def build_turns(words: list[Word], p: TurnParams | None = None) -> list[Turn]:
    """話者付きの単語列を発話にまとめる。

    ほかの話者の発言の途中に入った短い相づちには backchannel の印を付け、その前後が同じ
    話者なら1つの発話につなげる。相づちは発話の直後に並べる(時刻は元のまま)。
    """
    p = p or TurnParams()
    runs: list[Turn] = []
    for w in _smooth(words):
        if runs and runs[-1].speaker == w.speaker and w.start - runs[-1].end <= p.max_gap_sec:
            runs[-1] = _make(runs[-1].words + [w])
        else:
            runs.append(_make([w]))

    main: list[Turn] = []
    back: dict[int, list[Turn]] = {}  # main の添字 → その途中の相づち
    i = 0
    while i < len(runs):
        # 相づちが続く範囲を読み飛ばして、前と同じ話者に戻るかを見る
        j = i
        while main and j < len(runs) and runs[j].speaker != main[-1].speaker:
            if not is_backchannel(runs[j], p):
                break
            j += 1
        resumed = (
            j > i
            and j < len(runs)
            and runs[j].speaker == main[-1].speaker
            and runs[j].start - main[-1].end <= p.max_gap_sec
        )
        # 相手が質問した直後の "Yeah." は答えなので、相づちにしない
        if resumed and main[-1].text.rstrip()[-1:] != "?":
            back.setdefault(len(main) - 1, []).extend(
                r.model_copy(update={"kind": "backchannel"}) for r in runs[i:j]
            )
            main[-1] = _make(main[-1].words + runs[j].words)
            i = j + 1
        else:
            main.append(runs[i])
            i += 1

    out: list[Turn] = []
    for k, t in enumerate(main):
        parts = _split_long(t, p.max_turn_sec)
        out += parts + back.get(k, [])
    return [t.model_copy(update={"id": f"u{n:04d}"}) for n, t in enumerate(out, 1)]


def settle_fragments(turns: list[Turn], max_words: int = 2) -> None:
    """言い終えた文の後に残った、1〜2語の言いかけを片付ける(「… something else. I,」の I)。

    次の発話が小文字で始まるなら、その文の頭なので次へ移す。そうでなければ落とす。
    """
    for k, t in enumerate(turns):
        m = re.search(r"^(.*[.?!]\"?)\s+([^.?!]+)$", t.text.strip(), re.DOTALL)
        if not m or len(m.group(2).split()) > max_words:
            continue
        t.text = m.group(1)
        if k + 1 < len(turns) and turns[k + 1].text[:1].islower():
            turns[k + 1].text = f"{m.group(2).strip()} {turns[k + 1].text}"


def join_split_ends(turns: list[Turn], max_words: int = 2, max_gap: float = 1.0) -> set[str]:
    """話者の判定の揺れで、文の最後の1〜2語だけが次の発話に分かれたものを、前の発話に戻す。

    句読点なしで途切れた発話の直後に、ごく短い発話が続く場合だけを対象にする。空にした発話の id を返す。
    """
    moved: set[str] = set()
    for a, b in pairwise(turns):
        if (
            a.text
            and a.text.rstrip()[-1:].isalnum()
            and 0 < len(b.text.split()) <= max_words
            and b.start - a.end <= max_gap
        ):
            a.text, b.text = f"{a.text.rstrip()} {b.text.strip()}", ""
            moved.add(b.id)
    return moved


def other_hearing(text: str, start: float, end: float, words: list[Word]) -> str | None:
    """同じ区間を別の ASR がどう聞き取ったか。元の発話と(大文字や句読点を除いて)同じなら None。

    区間の端では、隣の発話の語が時刻のずれで混じる。元の発話の端の語と揃う所まで削る。
    """
    near = [w for w in words if start - 0.4 <= (w.start + w.end) / 2 <= end + 0.4]
    if not near:
        return None
    inside = [start <= (w.start + w.end) / 2 <= end for w in near]
    a = [normalize(w) for w in text.split()]
    b = [normalize(w.text) for w in near]
    blocks = [m for m in SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks() if m.size]
    if not blocks:
        kept = [w.text for w, ok in zip(near, inside, strict=True) if ok]
        return " ".join(kept) or None
    first, last = blocks[0], blocks[-1]
    lo, hi = first.b, last.b + last.size
    # 端の語どうしが揃っていなければ、区間の中にある語までは含める
    if first.a > 0:
        lo = min(lo, inside.index(True) if True in inside else lo)
    if last.a + last.size < len(a):
        hi = max(hi, len(inside) - inside[::-1].index(True) if True in inside else hi)
    if [x for x in a if x] == [x for x in b[lo:hi] if x]:
        return None
    return " ".join(w.text for w in near[lo:hi])


def move_speakers(
    moved: list[tuple[float, float, str]], segs: list[DiarSegment], words: list[Word]
) -> tuple[list[DiarSegment], list[Word]]:
    """(開始, 終了, 話者) の範囲にある区間と単語の話者を付け替える。"""

    def fix(items: list) -> list:
        out = []
        for x in items:
            mid = (x.start + x.end) / 2
            to = next((s for a, b, s in moved if a <= mid <= b), x.speaker)
            out.append(x.model_copy(update={"speaker": to}))
        return out

    return fix(segs), fix(words)


_SPONSOR = re.compile(
    r"\b(?:sponsor\w*|promo code|brought to you by|support comes from)\b", re.IGNORECASE
)


def answers_in_ads(sents: list[tuple[str, str]], cut: set[int]) -> set[int]:
    """広告とされた文のうち、直前の質問に出演者が答えているもの(広告ではない)。

    寄付の話などは宣伝に見えるが、省くと、聞かれたことに誰も答えないまま話が進んでしまう。
    sents: (話者, 文)、cut: 広告とされた文の番号。
    """
    cast = {who for i, (who, _) in enumerate(sents) if i not in cut}
    keep: set[int] = set()
    for a in sorted(cut):
        if a == 0 or a - 1 in cut:
            continue
        b = a
        while b + 1 in cut:
            b += 1
        span = sents[a : b + 1]
        asker, question = sents[a - 1]
        if (
            question.strip().endswith("?")
            and span[0][0] != asker
            and all(who in cast for who, _ in span)
            and not any(_SPONSOR.search(s) for _, s in span)
        ):
            keep |= set(range(a, b + 1))
    return keep
