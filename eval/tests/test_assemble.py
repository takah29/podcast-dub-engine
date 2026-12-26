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


def test_edges_reach_silence():
    x = concat.smooth_edges(tone(1) + 0.1, SR)
    assert abs(x[0]) < 1e-6 and abs(x[-1]) < 1e-6
    mid = slice(SR // 4, SR // 2)
    assert np.array_equal(x[mid], (tone(1) + 0.1)[mid])
