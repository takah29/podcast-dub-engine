"""つなぎ目の処理の検査。assemble の環境と同じ numpy / soundfile / soxr で動く。"""

import importlib.util
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parents[2] / "stages/assemble/adapters/concat.py"
spec = importlib.util.spec_from_file_location("concat", FILE)
concat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(concat)
SR = 44100


def tone(sec, level=0.3):
    return level * np.sin(2 * np.pi * 200 * np.arange(int(SR * sec)) / SR).astype(np.float32)


def silence(sec):
    return np.zeros(int(SR * sec), dtype=np.float32)


def test_edges_reach_silence():
    x = concat.smooth_edges(tone(1) + 0.1, SR)
    assert abs(x[0]) < 1e-6 and abs(x[-1]) < 1e-6
    mid = slice(SR // 4, SR // 2)
    assert np.array_equal(x[mid], (tone(1) + 0.1)[mid])


def test_only_isolated_faint_ticks_are_removed():
    def build(tick, after):
        return np.concatenate([tone(1), silence(0.15), tick, silence(after), tone(1)])

    at = slice(int(SR * 1.1), int(SR * 1.2))
    faint = tone(0.01, 0.003)
    assert abs(concat.remove_ticks(build(faint, 0.15), SR)[at]).max() < 1e-6
    for keep in (build(faint, 0.02), build(tone(0.01, 0.1), 0.15), build(tone(0.1, 0.003), 0.15)):
        assert np.array_equal(concat.remove_ticks(keep, SR), keep)  # 子音・大きい音・長い音


def test_crackle_is_removed_only_from_pauses():
    rng = np.random.default_rng(0)
    pause = rng.normal(0, 1e-4, int(SR * 0.6)).astype(np.float32)
    clicks = np.arange(4000, len(pause) - 4000, 2500)
    pause[clicks] += 0.02
    x = np.concatenate([tone(1), pause, tone(1)])
    y = concat.clean_pauses(x, SR)
    assert abs(y[SR + clicks]).max() < 0.004
    assert np.array_equal(y[: SR - 500], x[: SR - 500])
