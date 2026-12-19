"""DER(collar 0.25 秒)と話者数の誤り。"""

from __future__ import annotations

from dub_core.schemas import DiarSegment
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate


def _annotation(segs: list[DiarSegment]) -> Annotation:
    a = Annotation()
    for i, s in enumerate(segs):
        a[Segment(s.start, s.end), i] = s.speaker
    return a


def der(
    ref: list[DiarSegment],
    hyp: list[DiarSegment],
    collar: float = 0.25,
    skip_overlap: bool = False,
    duration: float | None = None,
) -> dict[str, float]:
    """`collar` は境界の片側の秒数(NIST の定義)。pyannote は両側の合計で受け取るので 2 倍する。"""
    m = DiarizationErrorRate(collar=2 * collar, skip_overlap=skip_overlap)
    end = duration or max([s.end for s in ref + hyp], default=0.0)
    d = m(
        _annotation(ref),
        _annotation(hyp),
        uem=Timeline([Segment(0, end)]),
        detailed=True,
    )
    total = d["total"] or 1.0
    n_ref, n_hyp = len({s.speaker for s in ref}), len({s.speaker for s in hyp})
    return {
        "der": d["diarization error rate"],
        "miss": d["missed detection"] / total,
        "false_alarm": d["false alarm"] / total,
        "confusion": d["confusion"] / total,
        "speaker_count_error": n_hyp - n_ref,
    }
