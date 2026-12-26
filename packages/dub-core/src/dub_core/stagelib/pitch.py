"""声の高さ。声の割り当てと、手本の選び方に使う。"""

from __future__ import annotations

import numpy as np

LOW, HIGH = 65.0, 400.0
HOP = 0.02


def median_pitch(x: np.ndarray, sr: int) -> float | None:
    """声の高さの中央値(Hz)。はっきり声が出ている所が少なければ None。"""
    f0 = pitch_track(x, sr)
    return float(np.median(f0)) if len(f0) >= 5 else None


def pitch_track(x: np.ndarray, sr: int) -> np.ndarray:
    """はっきり声が出ている 20ms ごとの高さ(Hz)。"""
    f0, _ = _frames(x, sr)
    return f0[f0 > 0]


def _frames(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """20ms ごとの高さ(Hz。はっきり声が出ていなければ 0)と、音の強さ。"""
    step = max(1, sr // 8000)
    x = np.asarray(x, dtype=np.float32)
    x = x[: len(x) // step * step].reshape(-1, step).mean(1)  # 粗い間引き。高さを測るには足りる
    sr = sr // step
    n, hop = int(sr * 0.05), int(sr * HOP)
    if len(x) < n * 4:
        return np.zeros(0), np.zeros(0)
    f = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    f = f - f.mean(1, keepdims=True)
    power = (f**2).sum(1)
    loud = power > power.max() * 0.02
    f = f[loud] * np.hanning(n)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(f, size)) ** 2)[:, :n]
    win = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(n), size)) ** 2)[:n]
    a, b = int(sr / HIGH), min(int(sr / LOW), n - 1)
    r = ac[:, a : b + 1] / ac[:, :1] / (win[a : b + 1] / win[0])
    peak = r.max(1)
    # 倍の周期にも同じ高さの山が出る。最も高い山に近い、一番短い周期を採る
    lag = a + np.argmax(r >= peak[:, None] * 0.9, axis=1)
    k = lag - a
    for _ in range(sr // 400):  # 採った所から、山の頂上まで登る
        up = np.minimum(k + 1, r.shape[1] - 1)
        k = np.where(r[np.arange(len(r)), up] > r[np.arange(len(r)), k], up, k)
    f0 = np.zeros(len(power))
    f0[loud] = np.where(peak > 0.6, sr / (a + k), 0.0)
    return f0, power


def octaves(a: float | None, b: float | None) -> float:
    """2つの高さの隔たり(オクターブ)。測れなければ 0。"""
    return abs(float(np.log2(a / b))) if a and b else 0.0
