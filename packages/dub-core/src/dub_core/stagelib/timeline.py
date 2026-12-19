"""読み上げた文を、どの時刻に置くかの計算(音声データには触らない)。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Clip:
    """1文の音声。"""

    utt_id: str
    speaker: str
    path: str
    duration: float


@dataclass(frozen=True)
class Gaps:
    speaker_change: float = 0.30
    same_speaker: float = 0.15
    sentence: float = 0.15


@dataclass(frozen=True)
class Placed:
    clip: Clip
    start: float

    @property
    def end(self) -> float:
        return self.start + self.clip.duration


def gap_between(a: Clip, b: Clip, g: Gaps) -> float:
    if a.utt_id == b.utt_id:
        return g.sentence
    return g.same_speaker if a.speaker == b.speaker else g.speaker_change


def layout(clips: list[Clip], gaps: Gaps, offset: float = 0.0) -> list[Placed]:
    """発話順に並んだ文を、間を空けて一列に置く。"""
    out: list[Placed] = []
    for c in clips:
        start = out[-1].end + gap_between(out[-1].clip, c, gaps) if out else offset
        out.append(Placed(c, start))
    return out


def utterance_spans(placed: list[Placed]) -> dict[str, tuple[float, float]]:
    """発話ごとの、日本語音声での開始・終了時刻。"""
    spans: dict[str, tuple[float, float]] = {}
    for p in placed:
        s, _ = spans.get(p.clip.utt_id, (p.start, 0.0))
        spans[p.clip.utt_id] = (s, p.end)
    return spans
