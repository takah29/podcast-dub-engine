"""ごく短い文を、前に言葉を付けて読ませてから切り出す。

「デューン?」のような数拍の文は、それだけで読ませると発音が崩れやすい。前置きの文
(「そうですね。」など)に続けて読ませ、文と文の間の無音で切る。
"""

from __future__ import annotations

import numpy as np


def quiet_runs(x: np.ndarray, sr: int, depth: float = 35.0, min_sec: float = 0.08):
    """最大音量から depth dB 以上小さい区間のうち、min_sec 以上続くもの。両端の無音は除く。

    返り値は (開始, 終了) の組で、単位は 10 ミリ秒のフレーム。
    """
    n = int(sr * 0.01)
    frames = len(x) // n
    if frames < 3:
        return [], frames
    e = 20 * np.log10(np.sqrt((x[: frames * n].reshape(-1, n) ** 2).mean(1)) + 1e-9)
    quiet = np.r_[False, e < e.max() - depth, False]
    edges = np.flatnonzero(np.diff(quiet.astype(int))).reshape(-1, 2)
    runs = [(int(a), int(b)) for a, b in edges if b - a >= min_sec * 100 and a > 0 and b < frames]
    return runs, frames


def cut_after_carrier(x: np.ndarray, sr: int, share: float) -> np.ndarray | None:
    """前置きの後の無音から先を返す。share は前置きが全体に占める拍の割合。

    全体の 25〜97% の位置にある無音のうち、最も長いもの(文と文の間は、読点の間より長い)の
    まん中で切る。同じ長さなら、前置きの終わりの見込み位置に近い方。無音が無ければ None。
    """
    runs, frames = quiet_runs(x, sr)
    runs = [r for r in runs if 0.25 * frames <= (r[0] + r[1]) / 2 <= 0.97 * frames]
    if not runs:
        return None
    expect = frames * share
    a, b = max(runs, key=lambda r: (r[1] - r[0], -abs((r[0] + r[1]) / 2 - expect)))
    return x[(a + b) // 2 * int(sr * 0.01) :]
