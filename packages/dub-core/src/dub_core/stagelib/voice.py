from __future__ import annotations

import numpy as np

from .pitch import median_pitch

RATE = 10000  # 響きを測るときのサンプリング周波数
FRAME, HOP, ORDER = 300, 150, 10
# 英語の朗読 80 人(男女 40 人ずつ)で求めた、高さと第1〜4フォルマントの重み
WEIGHTS, BIAS = (5.7968, 1.6834, -1.2216, 1.9467, 13.6565), -229.208


def is_female(clips: list[np.ndarray], sr: int) -> bool | None:
    """声の高さと響きの、発話ごとの中央値から、女性の声かを決める。測れなければ None"""
    rows = [v for x in clips if (v := traits(x, sr))]
    if not rows:
        return None
    return float(np.dot(WEIGHTS, np.log2(np.median(rows, axis=0))) + BIAS) > 0


def traits(x: np.ndarray, sr: int) -> tuple[float, ...] | None:
    """声の高さと、響き(第1〜4フォルマント)。どれも Hz"""
    pitch, formants = median_pitch(x, sr), _formants(x, sr)
    if pitch is None or formants is None:
        return None
    return pitch, *map(float, formants)


def _formants(x: np.ndarray, sr: int) -> np.ndarray | None:
    """声が出ている所の、第1〜4フォルマント(Hz)の中央値"""
    y = _resample(x, sr)
    if len(y) < FRAME * 4:
        return None
    y = np.append(y[0], y[1:] - 0.9 * y[:-1])
    f = np.lib.stride_tricks.sliding_window_view(y, FRAME)[::HOP] * np.hamming(FRAME)
    power = (f**2).sum(1)
    f = f[power > np.percentile(power, 95) * 0.05]
    ac = np.fft.irfft(np.abs(np.fft.rfft(f, 1024)) ** 2)[:, : FRAME // 2]
    # 高さ 70〜300Hz の繰り返しがはっきりしている所
    ac = ac[ac[:, RATE // 300 : RATE // 70].max(1) > 0.35 * ac[:, 0]][:400]
    found = []
    for r in ac:
        lags = np.abs(np.subtract.outer(np.arange(ORDER), np.arange(ORDER)))
        a = np.linalg.solve(r[lags] + 1e-6 * r[0] * np.eye(ORDER), r[1 : ORDER + 1])
        z = np.roots(np.append(1.0, -a))
        z = z[z.imag > 0]
        hz, width = np.angle(z) * RATE / 2 / np.pi, -np.log(np.abs(z)) * RATE / np.pi
        hz = np.sort(hz[(hz > 200) & (hz < 4800) & (width < 500)])
        if len(hz) >= 4:
            found.append(hz[:4])
    return np.median(found, axis=0) if len(found) > 10 else None


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    """RATE に下げる"""
    n = int(len(x) * RATE / sr)
    return np.fft.irfft(np.fft.rfft(x)[: n // 2 + 1], n) * (n / len(x))
