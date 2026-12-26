"""声の特徴ベクトルによる、話者の割り当ての見直し。"""

from __future__ import annotations

import numpy as np

MAX_WEIGHT = 20.0  # 話者の平均をとるときの、1発話の重みの上限(秒)


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


def voice_groups(vectors: np.ndarray, similar: float) -> list[int]:
    """声の近いものどうしを順にまとめ、近さの平均が similar を下回ったら止める。まとまりの番号を返す。"""
    sim = vectors @ vectors.T
    np.fill_diagonal(sim, -np.inf)
    label, size = np.arange(len(vectors)), np.ones(len(vectors))
    for _ in range(len(vectors) - 1):
        a, b = sorted(np.unravel_index(np.argmax(sim), sim.shape))
        if sim[a, b] < similar:
            break
        sim[a] = sim[:, a] = (sim[a] * size[a] + sim[b] * size[b]) / (size[a] + size[b])
        sim[b] = sim[:, b] = sim[a, a] = -np.inf
        size[a] += size[b]
        label[label == b] = a
    return label.tolist()


def recheck_speakers(
    speakers: list[str],
    vectors: list[np.ndarray | None],
    seconds: list[float],
    min_sec: float = 1.0,
    min_similar: float = 0.35,
    margin: float = 0.04,
    merge: float = 0.75,
    split: float = 0.35,
    split_sec: float = 4.0,
    group: float = 0.40,
    group_sec: float = 20.0,
) -> list[str]:
    """発話ごとの話者を返す。

    自分の話者のほかの発話より、別の話者の声に近い発話を、差の大きいものから1つずつ移す
    (移すたびに話者の平均を計算し直す)。声がほとんど同じ話者どうしは1人にまとめる。

    話者分離が扱える人数には上限があり、投稿者の声などが多い回では、別人が1人にまとめられる。
    1人の中に、声の近さが `group` を下回るまとまりが2つ以上あり、それぞれ `group_sec` 以上話していれば、
    別の話者に分ける。どちらもたくさん話すと、話者の平均が中間の声になり、発話ごとの比較では気づけない。
    また、`split_sec` 以上の発話が、どの話者とも `split` より離れていれば、新しい話者として分ける。
    """
    spk = list(speakers)
    ok = [i for i, v in enumerate(vectors) if v is not None and seconds[i] >= min_sec]
    weight = [min(s, MAX_WEIGHT) for s in seconds]

    def mean(who: str, without: int | None = None) -> np.ndarray | None:
        vs = [vectors[i] * weight[i] for i in ok if spk[i] == who and i != without]
        return _unit(np.sum(vs, axis=0)) if vs else None

    def settle() -> None:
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

    def new_name() -> str:
        used = {int(s[1:]) for s in [*speakers, *spk] if s[1:].isdigit()}
        return f"S{max(used, default=0) + 1}"

    def split_groups(who: str) -> None:
        long = [i for i in ok if spk[i] == who and seconds[i] >= split_sec]
        if len(long) < 2:
            return
        groups: dict[int, list[int]] = {}
        for i, g in zip(
            long, voice_groups(np.array([vectors[i] for i in long]), group), strict=True
        ):
            groups.setdefault(g, []).append(i)
        people = [g for g in groups.values() if sum(seconds[i] for i in g) >= group_sec]
        if len(people) < 2:
            return
        people.sort(key=lambda g: -sum(seconds[i] for i in g))
        centers = [_unit(np.sum([vectors[i] * weight[i] for i in g], axis=0)) for g in people]
        home = {i: n for n, g in enumerate(people) for i in g}
        names = [who]
        for _ in people[1:]:
            names.append(new_name())
            spk[people[len(names) - 1][0]] = names[-1]
        for i in [i for i, s in enumerate(spk) if s in names]:
            if i in home:
                n = home[i]
            elif i in ok:
                n = int(np.argmax([vectors[i] @ c for c in centers]))
            else:  # 短くて声を比べられない発話は、時間の近い発話に合わせる
                n = home[min(home, key=lambda j: abs(j - i))]
            spk[i] = names[n]

    settle()
    for who in sorted(set(spk)):
        split_groups(who)
    settle()
    for _ in range(len(ok)):
        means = {s: m for s in set(spk) if (m := mean(s)) is not None}
        far = []
        for i in ok:
            own = mean(spk[i], without=i)
            if own is None or seconds[i] < split_sec:
                continue
            near = [float(vectors[i] @ m) for s, m in means.items() if s != spk[i]]
            far.append((max([float(vectors[i] @ own), *near]), i))
        if not far or min(far)[0] >= split:
            break
        spk[min(far)[1]] = new_name()
        settle()

    while True:
        means = {s: m for s in sorted(set(spk)) if (m := mean(s)) is not None}
        near = [(float(means[a] @ means[b]), a, b) for a in means for b in means if a < b]
        if not near or max(near)[0] < merge:
            return spk
        _, a, b = max(near)
        size = {s: sum(sec for t, sec in zip(spk, seconds, strict=True) if t == s) for s in (a, b)}
        keep, drop = (a, b) if size[a] >= size[b] else (b, a)
        spk = [keep if s == drop else s for s in spk]
