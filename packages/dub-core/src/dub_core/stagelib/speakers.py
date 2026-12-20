"""声の特徴ベクトルによる、話者の割り当ての見直し。"""

from __future__ import annotations

import numpy as np

MAX_WEIGHT = 20.0  # 話者の平均をとるときの、1発話の重みの上限(秒)


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


def recheck_speakers(
    speakers: list[str],
    vectors: list[np.ndarray | None],
    seconds: list[float],
    min_sec: float = 1.0,
    min_similar: float = 0.35,
    margin: float = 0.04,
    merge: float = 0.75,
) -> list[str]:
    """発話ごとの話者を返す。

    自分の話者のほかの発話より、別の話者の声に近い発話を、差の大きいものから1つずつ移す
    (移すたびに話者の平均を計算し直す)。最後に、声がほとんど同じ話者どうしを1人にまとめる。
    """
    spk = list(speakers)
    ok = [i for i, v in enumerate(vectors) if v is not None and seconds[i] >= min_sec]
    weight = [min(s, MAX_WEIGHT) for s in seconds]

    def mean(who: str, without: int | None = None) -> np.ndarray | None:
        vs = [vectors[i] * weight[i] for i in ok if spk[i] == who and i != without]
        return _unit(np.sum(vs, axis=0)) if vs else None

    for _ in range(len(ok)):
        means = {s: m for s in set(spk) if (m := mean(s)) is not None}
        best: tuple[float, int, str] | None = None
        for i in ok:
            own = mean(spk[i], without=i)
            if own is None:
                continue
            here = float(vectors[i] @ own)
            for s, m in means.items():
                there = float(vectors[i] @ m)
                gain = there - here
                if (
                    s != spk[i]
                    and there >= min_similar
                    and gain >= margin
                    and (best is None or gain > best[0])
                ):
                    best = (gain, i, s)
        if best is None:
            break
        spk[best[1]] = best[2]

    while True:
        means = {s: m for s in sorted(set(spk)) if (m := mean(s)) is not None}
        near = [(float(means[a] @ means[b]), a, b) for a in means for b in means if a < b]
        if not near or max(near)[0] < merge:
            return spk
        _, a, b = max(near)
        size = {s: sum(sec for t, sec in zip(spk, seconds, strict=True) if t == s) for s in (a, b)}
        keep, drop = (a, b) if size[a] >= size[b] else (b, a)
        spk = [keep if s == drop else s for s in spk]
