from __future__ import annotations

from dataclasses import dataclass

LONG_SKIP = 5.0  # これより長く省いた所は、話題の切れ目とみなす


@dataclass(frozen=True)
class Clip:
    utt_id: str
    speaker: str
    path: str
    duration: float


@dataclass(frozen=True)
class Gaps:
    speaker_change: float = 0.30
    same_speaker: float = 0.35
    sentence: float = 0.35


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


# 元の会話での、直前の発話からの間(発話の id → 秒)。spans は (id, 開始, 終了) の時刻順
def natural_pauses(
    spans: list[tuple[str, float, float]], spoken: set[str], shortest: float, longest: float
) -> dict[str, float]:
    out: dict[str, float] = {}
    prev, skipped = None, False
    for uid, start, end in spans:
        if uid not in spoken:
            skipped = skipped or end - start >= LONG_SKIP
            continue
        if prev is not None:
            out[uid] = longest if skipped else min(max(start - prev, shortest), longest)
        prev, skipped = end, False
    return out


# 文を、間を空けて一列に置く。pauses は、発話ごとの直前の間
def layout(
    clips: list[Clip],
    gaps: Gaps,
    offset: float = 0.0,
    pauses: dict[str, float] | None = None,
) -> list[Placed]:
    out: list[Placed] = []
    for c in clips:
        start = offset
        if out:
            a = out[-1].clip
            gap = gap_between(a, c, gaps)
            if pauses and a.utt_id != c.utt_id:
                gap = pauses.get(c.utt_id, gap)
                if a.speaker == c.speaker:  # 話し続けている所は、文の間より詰めない
                    gap = max(gap, gaps.sentence)
            start = out[-1].end + gap
        out.append(Placed(c, start))
    return out


# 発話ごとの、日本語音声での開始・終了時刻
def utterance_spans(placed: list[Placed]) -> dict[str, tuple[float, float]]:
    spans: dict[str, tuple[float, float]] = {}
    for p in placed:
        s, _ = spans.get(p.clip.utt_id, (p.start, 0.0))
        spans[p.clip.utt_id] = (s, p.end)
    return spans
