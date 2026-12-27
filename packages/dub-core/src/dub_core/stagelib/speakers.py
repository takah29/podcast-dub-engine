from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_WEIGHT = 20.0  # 話者の平均をとるときの、1発話の重みの上限(秒)


def _unit(v: np.ndarray) -> np.ndarray | None:
    """長さを1にする"""
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


def voice_groups(vectors: np.ndarray, similar: float) -> list[int]:
    """近い声を順にまとめ、近さの平均が similar を下回ったら止める。まとまりの番号を返す"""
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


@dataclass(frozen=True)
class Limits:
    """見直しの基準。sec は秒、ほかは声の近さ"""

    min_sec: float = 1.0
    min_similar: float = 0.35
    margin: float = 0.04
    merge: float = 0.75
    split: float = 0.35
    split_sec: float = 4.0
    group: float = 0.40
    group_sec: float = 20.0


def recheck_speakers(
    speakers: list[str],
    vectors: list[np.ndarray | None],
    seconds: list[float],
    limits: Limits | None = None,
) -> list[str]:
    """発話ごとの話者を、声の近さで見直す。
    - 1人の中に、近さが group を下回り、group_sec 以上話すまとまりがあれば、別の話者に分ける
    - 別の話者の声に近い発話を、差の大きいものから1つずつ移す
    - split_sec 以上の発話が、どの話者とも split より離れていれば、新しい話者にする
    - 近さが merge 以上の話者は、1人にまとめる
    """
    r = _Recheck(speakers, vectors, seconds, limits or Limits())
    r.move_closer()
    for who in sorted(set(r.spk)):
        r.split_groups(who)
    r.move_closer()
    r.split_strangers()
    r.merge_same()
    return r.spk


class _Recheck:
    """話者の見直しの途中の状態"""

    def __init__(
        self,
        speakers: list[str],
        vectors: list[np.ndarray | None],
        seconds: list[float],
        limits: Limits,
    ):
        self.spk, self.seconds, self.lim = list(speakers), seconds, limits
        self.given = list(speakers)
        # 声を比べられる発話
        self.vectors = {
            i: v for i, v in enumerate(vectors) if v is not None and seconds[i] >= limits.min_sec
        }
        self.ok = list(self.vectors)

    def center(self, idx: list[int]) -> np.ndarray | None:
        """発話の声の、長さで重みを付けた平均"""
        vs = [self.vectors[i] * min(self.seconds[i], MAX_WEIGHT) for i in idx]
        return _unit(np.sum(vs, axis=0)) if vs else None

    def mean(self, who: str, without: int | None = None) -> np.ndarray | None:
        """話者の声の平均。without の発話は除く"""
        return self.center([i for i in self.ok if self.spk[i] == who and i != without])

    def means(self) -> dict[str, np.ndarray]:
        """話者 → 声の平均"""
        return {s: m for s in sorted(set(self.spk)) if (m := self.mean(s)) is not None}

    def total(self, idx: list[int]) -> float:
        return sum(self.seconds[i] for i in idx)

    def new_name(self) -> str:
        """まだ使っていない話者の記号"""
        used = (int(s[1:]) for s in [*self.given, *self.spk] if s[1:].isdigit())
        return f"S{max(used, default=0) + 1}"

    def move_closer(self) -> None:
        """別の話者の声に近い発話を、差の大きいものから移す"""
        for _ in self.ok:
            best = self._best_move()
            if best is None:
                break
            i, who = best
            self.spk[i] = who

    def _best_move(self) -> tuple[int, str] | None:
        """移すと一番近くなる (発話, 移す先)"""
        means, top, best = self.means(), 0.0, None
        for i in self.ok:
            own = self.mean(self.spk[i], without=i)
            if own is None:
                continue
            here = float(self.vectors[i] @ own)
            for s, m in means.items():
                there = float(self.vectors[i] @ m)
                gain = there - here
                if s == self.spk[i] or there < self.lim.min_similar or gain < self.lim.margin:
                    continue
                if best is None or gain > top:
                    top, best = gain, (i, s)
        return best

    def split_groups(self, who: str) -> None:
        """1人にまとめられた、よく話す複数の人を分ける"""
        people = self._people(who)
        if len(people) < 2:
            return
        centers = [self.center(g) for g in people]
        home = {i: n for n, g in enumerate(people) for i in g}
        names = [who]
        for g in people[1:]:
            names.append(self.new_name())
            self.spk[g[0]] = names[-1]
        for i in [i for i, s in enumerate(self.spk) if s in names]:
            if i in home:
                n = home[i]
            elif i in self.ok:
                n = int(np.argmax([self.vectors[i] @ c for c in centers]))
            else:  # 短くて比べられない発話は、時間の近い発話に合わせる
                n = home[min(home, key=lambda j: abs(j - i))]
            self.spk[i] = names[n]

    def _people(self, who: str) -> list[list[int]]:
        """1人の発話を声でまとめ、group_sec 以上話すまとまりを、長い順に返す"""
        long = [i for i in self.ok if self.spk[i] == who and self.seconds[i] >= self.lim.split_sec]
        if len(long) < 2:
            return []
        groups: dict[int, list[int]] = {}
        labels = voice_groups(np.array([self.vectors[i] for i in long]), self.lim.group)
        for i, g in zip(long, labels, strict=True):
            groups.setdefault(g, []).append(i)
        people = [g for g in groups.values() if self.total(g) >= self.lim.group_sec]
        return sorted(people, key=lambda g: -self.total(g))

    def split_strangers(self) -> None:
        """どの話者とも離れた発話を、新しい話者にする"""
        for _ in self.ok:
            means, far = self.means(), []
            for i in self.ok:
                own = self.mean(self.spk[i], without=i)
                if own is None or self.seconds[i] < self.lim.split_sec:
                    continue
                others = [m for s, m in means.items() if s != self.spk[i]]
                far.append((max(float(self.vectors[i] @ m) for m in [own, *others]), i))
            if not far or min(far)[0] >= self.lim.split:
                break
            self.spk[min(far)[1]] = self.new_name()
            self.move_closer()

    def merge_same(self) -> None:
        """声の近い話者を、長く話す方にまとめる"""
        while True:
            means = self.means()
            near = [(float(means[a] @ means[b]), a, b) for a in means for b in means if a < b]
            if not near or max(near)[0] < self.lim.merge:
                return
            _, a, b = max(near)
            size = {s: self.total([i for i, t in enumerate(self.spk) if t == s]) for s in (a, b)}
            keep, drop = (a, b) if size[a] >= size[b] else (b, a)
            self.spk = [keep if s == drop else s for s in self.spk]
