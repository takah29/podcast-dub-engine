"""WER(正規化前・後)、無音区間での挿入数、固有名詞の再現率。"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import yaml
from dub_core.schemas import Span, Word
from whisper_normalizer.english import EnglishTextNormalizer

_whisper = EnglishTextNormalizer()
_RULES = Path(__file__).resolve().parent.parent / "wer_rules.yaml"


@dataclass(frozen=True)
class Rules:
    fillers: frozenset[str] = frozenset()
    optional: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path = _RULES) -> Rules:
        d = yaml.safe_load(path.read_text("utf-8"))
        return cls(frozenset(d["fillers"]), tuple(d["optional"]))


def raw_tokens(text: str) -> list[str]:
    """正規化前の WER 用。大文字小文字と句読点だけを無視する。"""
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def normalize(text: str, rules: Rules) -> list[str]:
    """正解と認識結果の両方に同じようにかける正規化。複数語の optional は1トークンにまとめる。"""
    toks = [t for t in _whisper(text).split() if t not in rules.fillers]
    toks = [t for i, t in enumerate(toks) if i == 0 or t != toks[i - 1]]
    s = " ".join(toks)
    for phrase in sorted(rules.optional, key=len, reverse=True):
        if " " in phrase:
            s = re.sub(rf"\b{re.escape(phrase)}\b", phrase.replace(" ", "_"), s)
    return s.split()


@dataclass
class WerResult:
    ref_words: int
    sub: int = 0
    dele: int = 0
    ins: int = 0
    errors: Counter = field(default_factory=Counter)

    @property
    def wer(self) -> float:
        return (self.sub + self.dele + self.ins) / max(self.ref_words, 1)


def align(ref: list[str], hyp: list[str], optional: frozenset[str] = frozenset()) -> WerResult:
    """編集距離で対応付ける。`optional` の語の脱落・挿入は誤りに数えない。

    誤り数が最小の対応付けが複数あるときは、置換が最も少ないもの(一致が最も多いもの)を選ぶ。
    """
    import numpy as np

    indel, sub = 1000, 1001

    n, m = len(ref), len(hyp)
    dc = [0 if w in optional else indel for w in ref]
    ic = np.array([0 if w in optional else indel for w in hyp], dtype=np.int32)
    ids: dict[str, int] = {}
    r = [ids.setdefault(w, len(ids)) for w in ref]
    h = np.array([ids.setdefault(w, len(ids)) for w in hyp], dtype=np.int32)
    cum = np.concatenate([[0], np.cumsum(ic)]).astype(np.int32)
    cost = np.zeros((n + 1, m + 1), dtype=np.int32)
    cost[0] = cum
    for i in range(1, n + 1):
        best = cost[i - 1] + dc[i - 1]
        if m:
            best[1:] = np.minimum(best[1:], cost[i - 1, :-1] + sub * (h != r[i - 1]))
        # 挿入の連鎖: min_k(best[k] + cum[j] - cum[k])
        cost[i] = np.minimum.accumulate(best - cum) + cum
    res = WerResult(ref_words=sum(w not in optional for w in ref))
    i, j = n, m
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + sub * int(h[j - 1] != r[i - 1]):
            if h[j - 1] != r[i - 1]:
                res.sub += 1
                res.errors[f"{ref[i - 1]} → {hyp[j - 1]}"] += 1
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + dc[i - 1]:
            if dc[i - 1]:
                res.dele += 1
                res.errors[f"{ref[i - 1]} → (脱落)"] += 1
            i -= 1
        else:
            if ic[j - 1]:
                res.ins += 1
                res.errors[f"(挿入) → {hyp[j - 1]}"] += 1
            j -= 1
    return res


def wer(ref: str, hyp: str, rules: Rules | None = None) -> WerResult:
    """rules を渡すと正規化後、渡さなければ正規化前の WER。"""
    if rules is None:
        return align(raw_tokens(ref), raw_tokens(hyp))
    opt = frozenset(p.replace(" ", "_") for p in rules.optional)
    return align(normalize(ref, rules), normalize(hyp, rules), opt)


def _extra_runs(a: list[str], b: list[str], min_run: int) -> list[tuple[int, int, int]]:
    """b にだけある、min_run 語以上の続き。(a での位置, b での開始, 終了)"""
    ops = SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    return [
        (a1, b1, b2)
        for op, a1, a2, b1, b2 in ops
        if op in ("insert", "replace") and (b2 - b1) - 2 * (a2 - a1) >= min_run
    ]


def drop_untranscribed(
    ref: list[str], hyps: dict[str, list[str]], min_run: int = 5
) -> tuple[dict[str, list[str]], list[str]]:
    """音声にはあるのに公式の文字起こしに載っていない部分を、認識結果から除く。

    番組の案内などは文字起こしで省かれることがある。半数を超える候補が同じ位置で似た語の続きを
    出したときだけ、実際に話されているとみなす。1つの候補だけの長い挿入は、作文として誤りに残す。
    返り値は、除いた後の認識結果と、除いた部分の文面(確認用)。
    """
    runs = [(n, *r) for n, h in hyps.items() for r in _extra_runs(ref, h, min_run)]
    cut: dict[str, set[int]] = {n: set() for n in hyps}
    texts: dict[int, str] = {}
    for n, at, s, e in runs:
        mine = hyps[n][s:e]
        votes = {
            m
            for m, at2, s2, e2 in runs
            if abs(at2 - at) <= 3
            and SequenceMatcher(a=mine, b=hyps[m][s2:e2], autojunk=False).ratio() >= 0.5
        }
        if len(votes) > len(hyps) / 2:
            cut[n].update(range(s, e))
            texts.setdefault(at, " ".join(mine))
    kept = {n: [w for i, w in enumerate(h) if i not in cut[n]] for n, h in hyps.items()}
    return kept, [texts[k] for k in sorted(texts)]


def silence_insertions(words: list[Word], speech: list[Span], margin: float = 0.2) -> int:
    """発話区間(余白 margin 秒)にまったくかからない時刻の単語数 = hallucination の目安。"""
    return sum(
        not any(w.end > s.start - margin and w.start < s.end + margin for s in speech)
        for w in words
    )


def term_recall(terms: list[str], hyp: str, rules: Rules) -> tuple[float, list[str]]:
    """固有名詞のうち、認識結果に1回以上正しく出たものの割合と、落とした語。"""
    text = f" {' '.join(normalize(hyp, rules))} "
    missed = [t for t in terms if f" {' '.join(normalize(t, rules))} " not in text]
    return 1 - len(missed) / max(len(terms), 1), missed
