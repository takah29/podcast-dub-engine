from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal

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
# 相づちと、文をつなぐだけの語句
FILLERS = BACKCHANNELS | {"so", "and", "but", "well", "like", "or", "because", "then", "all right"}


@dataclass
class TurnParams:
    """発話の区切り方の基準"""

    max_backchannel_words: int = 3  # これ以下の語数で、かつ短ければ相づち
    max_backchannel_sec: float = 1.0
    max_gap_sec: float = 2.0  # 同じ話者でもこれ以上黙ったら別の発話にする
    max_turn_sec: float = 45.0  # 長い独演を、文末でいくつかの発話に分ける長さ
    keep_all_speech: bool = False  # 短い発話も、相づちやつなぎの語句だけでなければ残す
    backchannels: frozenset[str] = field(default=BACKCHANNELS)


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s'-]", " ", text.lower()).split())


def is_filler(text: str) -> bool:
    """相づちやつなぎの語句だけでできているか"""
    words = [w for x in normalize(text).split() if (w := x.strip("-'"))]
    ends = {0}  # 語句の組み合わせで、先頭から読み終えられる位置
    for i in range(1, len(words) + 1):
        if any(i - n in ends and " ".join(words[i - n : i]) in FILLERS for n in (1, 2, 3)):
            ends.add(i)
    return len(words) in ends


def assign_speakers(words: list[Word], diar: list[DiarSegment]) -> list[Word]:
    """単語ごとに、重なりが最も長い話者を割り当てる。重ならなければ最も近い区間の話者"""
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
            spk = max(overlap, key=lambda s: overlap[s])
            # 声が重なっている所では、話し続けている人の言葉とみなす
            if overlap.get(prev, 0) >= 0.5 * (w.end - w.start):
                spk = prev
        else:
            mid = (w.start + w.end) / 2
            spk = min(segs, key=lambda s: max(s.start - mid, mid - s.end)).speaker
        # 区間の外の反応は、次に話し始める人のものとみなす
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
    """話者の境界のずれを、単語のつながり方から直す"""
    ws = list(words)
    # 文の途中の数語だけ話者が変わり、前後と途切れずつながるなら、話し続けている人の言葉とみなす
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


def _make(words: list[Word], kind: Literal["speech", "backchannel"] = "speech") -> Turn:
    """単語をまとめて発話にする"""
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
    """相づちか"""
    if normalize(t.text) in p.backchannels:
        return True
    short = len(t.words) <= p.max_backchannel_words and t.duration <= p.max_backchannel_sec
    if p.keep_all_speech and not is_filler(t.text):
        return False
    return short and t.text.rstrip()[-1:] != "?"  # 短い問い返しは残す


def _is_piece(main: Turn, t: Turn, after: Turn, p: TurnParams) -> bool:
    """t が、main の文の途中で別の話者とされた、文の切れ端か"""
    whole = t.text[:1].isupper() and t.text.rstrip()[-1:] in ".?!"
    return (
        t.speaker != main.speaker == after.speaker
        and main.text.rstrip()[-1:] not in ".?!"
        and after.start - main.end <= p.max_gap_sec
        and len(t.words) <= p.max_backchannel_words
        and t.duration <= p.max_backchannel_sec
        and not whole
        and not is_filler(t.text)
    )


def _split_long(t: Turn, max_sec: float) -> list[Turn]:
    """長すぎる発話を、文の切れ目で分ける"""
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
    """単語を発話にまとめる。ほかの話者の発言の途中に入った短い相づちには、backchannel の印を付ける"""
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
        t, after = runs[i], runs[i + 1] if i + 1 < len(runs) else None
        if p.keep_all_speech and main and after and _is_piece(main[-1], t, after, p):
            main[-1] = _make(main[-1].words + t.words + after.words)
            i += 2
            continue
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
        # 質問の直後の "Yeah." は答えなので、相づちにしない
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


def settle_fragments(turns: list[Turn], keep: bool = False, max_words: int = 2) -> None:
    """言い終えた文の後に残った1〜2語を片付ける。次の発話が小文字で始まれば移し、そうでなければ落とす。
    keep なら、落とすのは相づちやつなぎの語句だけ。ほかは同じ話者の次の発話へ移すか、そのまま残す
    """
    for k, t in enumerate(turns):
        m = re.search(r"^(.*[.?!]\"?)\s+([^.?!]+)$", t.text.strip(), re.DOTALL)
        if not m or len(m.group(2).split()) > max_words:
            continue
        rest, after = m.group(2).strip(), turns[k + 1] if k + 1 < len(turns) else None
        move = after and after.text[:1].islower()
        if keep and not is_filler(rest):
            move = move or (after and after.text and after.speaker == t.speaker)
            if not move:
                continue
        t.text = m.group(1)
        if after and move:
            after.text = f"{rest} {after.text}"


def join_split_ends(turns: list[Turn], max_words: int = 2, max_gap: float = 1.0) -> set[str]:
    """文の最後の1〜2語だけが次の発話に分かれたものを、前の発話に戻す。空にした発話の id を返す"""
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


def move_speakers(
    moved: list[tuple[float, float, str]], segs: list[DiarSegment], words: list[Word]
) -> tuple[list[DiarSegment], list[Word]]:
    """(開始, 終了, 話者) の範囲にある区間と単語の話者を付け替える"""

    def fix(items: list) -> list:
        out = []
        for x in items:
            mid = (x.start + x.end) / 2
            to = next((s for a, b, s in moved if a <= mid <= b), x.speaker)
            out.append(x.model_copy(update={"speaker": to}))
        return out

    return fix(segs), fix(words)
