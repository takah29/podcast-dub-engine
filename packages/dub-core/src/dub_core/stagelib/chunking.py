"""長い音声を、VAD が見つけた無音の位置だけで区切る。"""

from __future__ import annotations

from ..schemas import Span


def speech_chunks(segments: list[Span], max_len: float, pad: float = 0.2) -> list[Span]:
    """発話区間を `max_len` 秒以下のまとまりにする。切れ目は必ず区間と区間の間(無音)。

    1つの発話区間だけで `max_len` を超えるときは、その区間をそのまま1つにする
    (単語の途中では切らない)。前後の余白 `pad` は、隣の区間との中点を越えない。
    """
    segs = sorted((s for s in segments if s.end > s.start), key=lambda s: s.start)
    groups: list[tuple[int, int]] = []
    for i, s in enumerate(segs):
        if groups and s.end - segs[groups[-1][0]].start <= max_len:
            groups[-1] = (groups[-1][0], i)
        else:
            groups.append((i, i))
    out = []
    for a, b in groups:
        lo = (segs[a - 1].end + segs[a].start) / 2 if a else 0.0
        hi = (segs[b].end + segs[b + 1].start) / 2 if b + 1 < len(segs) else float("inf")
        out.append(Span(start=max(lo, segs[a].start - pad), end=min(hi, segs[b].end + pad)))
    return out
