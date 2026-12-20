"""声の特徴による、話者の割り当ての見直し。"""

import numpy as np
from dub_core.stagelib.speakers import recheck_speakers

A, B = np.eye(64)[:2]


def voice(v, n):
    x = v + 0.08 * np.random.default_rng(n).normal(size=64)
    return x / np.linalg.norm(x)


def test_misassigned_utterances_move_back():
    truth = ["S1", "S2", "S1", "S2", "S1", "S2", "S1", "S2"]
    got = ["S1", "S2", "S1", "S1", "S1", "S2", "S1", "S2"]
    vs = [voice(A if t == "S1" else B, i) for i, t in enumerate(truth)]
    assert recheck_speakers(got, vs, [5.0] * 8) == truth


def test_single_short_or_unknown_voices_stay():
    vs = [voice(A, 1), voice(A, 2), voice(B, 3), None]
    got = ["S1", "S1", "S2", "S3"]
    assert recheck_speakers(got, vs, [5, 5, 5, 0.3]) == got


def test_split_speaker_is_merged():
    vs = [voice(A, 1) for _ in range(4)] + [voice(B, 2)]
    got = recheck_speakers(["S1", "S1", "S3", "S3", "S2"], vs, [9, 9, 5, 5, 5], margin=1)
    assert got == ["S1", "S1", "S1", "S1", "S2"]
