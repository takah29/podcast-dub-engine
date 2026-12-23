"""声の高さ。声の割り当てと、合成した声が急に高くなる・低くなる失敗の検査に使う。"""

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


def held_vowel(x: np.ndarray, sr: int, window: float = 0.9) -> float:
    """文の終わりで、同じ大きさと高さのまま伸びている声の長さ(秒)。「されまーす」を見つける。

    普通の語尾は、音が移り変わるか、小さく低くなっていくので、長くても 0.3 秒ほど。
    """
    f0, power = _frames(x, sr)
    if not len(f0):
        return 0.0
    db = 10 * np.log10(power + 1e-12)
    top = np.percentile(db, 90)
    n = int(window / HOP)
    f0, db = f0[-n:], db[-n:]
    best = 0
    for i in range(len(f0)):
        j = i
        while j < len(f0) and f0[j] > 0 and db[j] > top - 12:
            f, d = f0[i : j + 1], db[i : j + 1]
            if f.max() / f.min() > 1.10 or d.max() - d.min() > 4:
                break
            j += 1
        best = max(best, j - i)
    return best * HOP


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


def part_drift(f0: np.ndarray, ref: float | None, parts: int = 3) -> float:
    """文を parts 個に分けたとき、手本の高さから最も離れた部分の隔たり(オクターブ)。

    文全体の中央値は普通でも、出だしだけ甲高い文がある。測れる所が少なければ 0。
    """
    if not ref or len(f0) < 5 * parts:
        return 0.0
    n = len(f0)
    return max(
        abs(float(np.log2(np.median(f0[i * n // parts : (i + 1) * n // parts]) / ref)))
        for i in range(parts)
    )


def octaves(a: float | None, b: float | None) -> float:
    """2つの高さの隔たり(オクターブ)。測れなければ 0。"""
    return abs(float(np.log2(a / b))) if a and b else 0.0
