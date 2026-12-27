from __future__ import annotations

from difflib import SequenceMatcher

from dub_core.schemas import DiarSegment, Word
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from scipy.optimize import linear_sum_assignment

from .reference import Line


def _annotation(segs: list[DiarSegment]) -> Annotation:
    """話者ラベル付きの区間を、pyannote の形にする"""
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
    regions: list[tuple[float, float]] | None = None,
) -> dict[str, float]:
    """collar は境界の片側の秒数。regions があれば、その範囲だけを採点する"""
    m = DiarizationErrorRate(collar=2 * collar, skip_overlap=skip_overlap)
    end = duration or max([s.end for s in ref + hyp], default=0.0)
    d = m(
        _annotation(ref),
        _annotation(hyp),
        uem=Timeline([Segment(*r) for r in regions or [(0, end)]]),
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


def label_words(words: list[Word], ref: list[Line]) -> list[Word]:
    """文字起こしと一致した単語に、正しい話者を付けて返す"""

    def norm(s: str) -> str:
        return "".join(c for c in s.lower() if c.isalnum())

    toks = [(norm(w), x.speaker) for x in ref for w in x.text.split()]
    sm = SequenceMatcher(a=[t[0] for t in toks], b=[norm(w.text) for w in words], autojunk=False)
    out = []
    for m in sm.get_matching_blocks():
        for k in range(m.size):
            spk = toks[m.a + k][1]
            if spk not in ("BOTH", "ALL"):
                out.append(words[m.b + k].model_copy(update={"speaker": spk}))
    return out


def reference_segments(
    truth: list[Word], join: float = 0.6, region_gap: float = 3.0
) -> tuple[list[DiarSegment], list[tuple[float, float]]]:
    """単語の話者から、DER 用の正解の区間と、採点する範囲を作る"""
    segs: list[DiarSegment] = []
    regions: list[tuple[float, float]] = []
    for w in truth:
        if segs and segs[-1].speaker == w.speaker and w.start - segs[-1].end < join:
            segs[-1] = segs[-1].model_copy(update={"end": max(segs[-1].end, w.end)})
        else:
            segs.append(DiarSegment(start=w.start, end=w.end, speaker=w.speaker))
        if regions and w.start - regions[-1][1] < region_gap:
            regions[-1] = (regions[-1][0], max(regions[-1][1], w.end))
        else:
            regions.append((w.start, w.end))
    return segs, regions


def word_speaker_errors(truth: list[Word], got: list[Word]) -> tuple[float, list[tuple]]:
    """話者を取り違えた単語の割合と、取り違えの一覧 (時刻, 語, 正解, 判定)"""
    by_time = {(round(w.start, 3), w.text.strip()): w.speaker for w in got}
    pairs = [(w, by_time.get((round(w.start, 3), w.text.strip()))) for w in truth]
    names = sorted({w.speaker for w, _ in pairs})
    labels = sorted({s for _, s in pairs if s})
    hits = [[sum(w.speaker == n and s == lb for w, s in pairs) for lb in labels] for n in names]
    r, c = linear_sum_assignment(hits, maximize=True)
    to = {labels[j]: names[i] for i, j in zip(r, c, strict=True)}
    bad = [
        (round(w.start, 2), w.text.strip(), w.speaker, to.get(s, s))
        for w, s in pairs
        if to.get(s) != w.speaker
    ]
    return len(bad) / max(len(pairs), 1), bad
