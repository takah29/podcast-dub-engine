from __future__ import annotations

import re
from itertools import groupby

from dub_core.schemas import Turn

from . import _prompts as P
from ._llm import LlmAdapter, split_script

# 広告に入ることを伝えるだけの文
AD_BREAK = re.compile(
    r"\b(?:after|following) (?:the|this|a)(?: (?:short|quick|brief))? break\W*$"
    r"|^\W*(?:and )?(?:we'll|we will) be (?:right )?back\b[^,]{0,30}$",
    re.IGNORECASE,
)


def cut_ads(llm: LlmAdapter, turns: list[Turn]) -> tuple[list[str], dict[str, list[str]]]:
    """広告の文を turns の text から取り除く。(何の広告か, 発話ごとの省いた原文)"""
    sents: list[tuple[Turn, str]] = []
    for t in turns:
        sents += [(t, s) for s in re.findall(r".+?(?:[.?!](?=\s|$)|$)\s*", t.text)]
    cut: set[int] = set()
    what: list[str] = []
    lines = [f"{i} {t.speaker}: {s.strip()}" for i, (t, s) in enumerate(sents)]
    found: list[tuple[int, int, str]] = []
    for part in split_script(lines, llm.p["script_chars"]):
        for a in _find_ads(llm, sents[part.start : part.stop]):
            found.append((part.start + a["first"], part.start + a["last"], a["what"]))
    for (first, last, label), ad in zip(found, _check_ads(llm, sents, found), strict=True):
        size = f"{label} ({first}〜{last}、{last - first + 1} 文)"
        llm.ctx.log(f"広告を省略: {size}" if ad else f"本編と判断して残す: {size}")
        if ad:
            cut |= set(range(first, last + 1))
            what.append(label)
    cut |= {i for i, (_, s) in enumerate(sents) if AD_BREAK.search(s.strip())}
    for t in {id(t): t for i, (t, _) in enumerate(sents) if i in cut}.values():
        t.text = "".join(s for i, (u, s) in enumerate(sents) if u is t and i not in cut).strip()
    cuts: dict[str, list[str]] = {}
    for (gone, k), run in groupby(enumerate(sents), lambda x: (x[0] in cut, x[1][0].id)):
        if gone:
            cuts.setdefault(k, []).append("".join(s for _, (_, s) in run).strip())
    return what, cuts


def _find_ads(llm: LlmAdapter, sents: list[tuple[Turn, str]]) -> list[dict]:
    """広告らしい範囲(文の番号)と、何の広告か"""
    n = len(sents)
    script = "\n".join(f"{i} {t.speaker}: {s.strip()}" for i, (t, s) in enumerate(sents))

    def check(d: dict) -> str | None:
        if any(not 0 <= a["first"] <= a["last"] < n for a in d["ads"]):
            return f"番号は 0 から {n - 1} の範囲で、first <= last にしてください"
        if sum(a["last"] - a["first"] + 1 for a in d["ads"]) > n * 0.4:
            return "範囲が広すぎます。本編を含めないでください"
        return None

    user = P.ADS_USER.format(info=llm.info(notes=False), script=script)
    return llm.ask_json(P.ADS_SYSTEM, user, P.ADS_SCHEMA, check)["ads"]


def _check_ads(
    llm: LlmAdapter, sents: list[tuple[Turn, str]], found: list[tuple[int, int, str]]
) -> list[bool]:
    """範囲ごとに前後の文と合わせて読ませ、本当に広告かを確かめる"""
    k, votes = llm.p["ad_context"], llm.p["ad_checks"]

    def text(a: int, b: int) -> str:
        rows = (f"{t.speaker}: {s.strip()}" for t, s in sents[max(0, a) : b])
        return "\n".join(rows) or "(なし)"

    def ask(job: tuple[int, int, int]) -> bool:
        first, last, n = job
        user = P.AD_CHECK_USER.format(
            info=llm.info(notes=False),
            before=text(first - k, first),
            body=text(first, last + 1),
            after=text(last + 1, last + 1 + k),
        )
        d = llm.ask_json(P.AD_CHECK_SYSTEM, user, P.AD_CHECK_SCHEMA, lambda _: None, n * 10)
        return d["kind"] == "ad"

    yes = llm.map(ask, [(a, b, n) for a, b, _ in found for n in range(votes)])
    return [sum(yes[i * votes : (i + 1) * votes]) * 2 > votes for i in range(len(found))]
