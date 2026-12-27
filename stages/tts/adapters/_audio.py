from __future__ import annotations

import numpy as np
from dub_core.stagelib.cer import moras

# 最後の 20 ミリ秒が、文全体の大きさ + これ(dB)より大きければ、途切れとみなす
CUT_LEVEL = -8.0


def trim_silence(x: np.ndarray, sr: int, pad: float = 0.03) -> np.ndarray:
    """前後の無音を落とす"""
    n = int(sr * 0.01)
    if len(x) < n * 3:
        return x
    e = np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1))
    on = np.flatnonzero(e > max(e.max() * 0.01, 1e-4))
    if not len(on):
        return x
    p = int(pad * sr)
    return x[max(0, on[0] * n - p) : min(len(x), (on[-1] + 1) * n + p)]


def end_level(x: np.ndarray, sr: int) -> float:
    """最後の 20 ミリ秒の大きさ。文全体との差(dB)"""
    tail = x[-max(int(sr * 0.02), 1) :]
    rms = [float(np.sqrt((v**2).mean())) if len(v) else 0.0 for v in (tail, x)]
    return 20 * float(np.log10(max(rms[0], 1e-6) / max(rms[1], 1e-6)))


def max_seconds(text: str) -> float:
    """1文の音声の長さの上限"""
    return 4.0 + len(text) / 2.5


def too_long(text: str, seconds: float) -> bool:
    """文の長さに対して、音声が長すぎるか"""
    return seconds > 0.8 + 0.25 * moras(text)
