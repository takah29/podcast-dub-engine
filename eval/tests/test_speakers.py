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


def test_strangers_in_one_speaker_are_split():
    c, d = np.eye(64)[2:4]  # S2 に、別の2人(うち1人は2回話す)がまとめられている
    vs = [voice(v, i) for i, v in enumerate([A, B, A, B, B, c, A, d, c])]
    got = recheck_speakers(["S1", "S2", "S1", "S2", "S2", "S2", "S1", "S2", "S2"], vs, [8.0] * 9)
    assert got[:5] == ["S1", "S2", "S1", "S2", "S2"] and got[6] == "S1"
    assert got[5] == got[8] != got[7]
    assert {got[5], got[7]} == {"S3", "S4"}
