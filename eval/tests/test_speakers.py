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


def test_two_talkative_people_in_one_speaker_are_split():
    # どちらもたくさん話すので、話者の平均は2人の中間になり、発話ごとの比較では気づけない
    truth = [A] * 6 + [B] * 6
    vs = [voice(v, i) for i, v in enumerate(truth)]
    c = np.eye(64)[2]
    vs, sec = [*vs, None, voice(c, 20)], [8.0] * 12 + [0.3, 8.0]
    got = recheck_speakers(["S1"] * 13 + ["S2"], vs, sec)
    assert got == ["S1"] * 6 + ["S3"] * 7 + ["S2"]  # 短い発話は、時間の近い方に付く


def test_one_person_with_varied_voice_is_not_split():
    # 同じ人でも、広告の読み上げなどでは声が少し離れる
    ad = 0.8 * A + 0.6 * B
    vs = [voice(A, i) for i in range(6)] + [voice(ad, i) for i in range(6, 12)]
    assert recheck_speakers(["S1"] * 12, vs, [8.0] * 12) == ["S1"] * 12
