from __future__ import annotations

import json
import re

from dub_core.schemas import Turn
from dub_core.stagelib.jatext import changes, english_left, lost_names, new_doubling, small_fixes

from . import _prompts as P
from ._brief import Brief
from ._llm import LlmAdapter
from ._polish import Done, windows

Plans = dict[str, tuple[str, str]]  # 発話の id → (問題, 直した案)


def review(llm: LlmAdapter, turns: list[Turn], done: Done, brief: Brief) -> int:
    """訳を原文と突き合わせ、意味のずれた発話を直す。審査で元の訳より良いとされた案だけを採り、その数を返す"""
    text = brief.text(llm.ctx.meta)
    tries = [_find_fixes(llm, turns, done, brief, n) for n in range(llm.p["review_passes"])]
    fixed: set[str] = set()
    seen: set[tuple[str, str]] = set()
    for found in tries:
        # 直し終えた発話と、前の回と同じ案は、審査しない
        plans = {k: v for k, v in found.items() if k not in fixed and (k, v[1]) not in seen}
        seen |= {(k, ja) for k, (_, ja) in found.items()}
        good = _judge(llm, turns, done, plans, text)
        for k, (problem, ja) in plans.items():
            llm.ctx.log(f"訳を{'修正' if k in good else '直す案を見送り'}: {k} {problem}")
            if k in good:
                done[k] = done[k].model_copy(update={"ja": ja})
        fixed |= good
    return len(fixed)


def _find_fixes(llm: LlmAdapter, turns: list[Turn], done: Done, brief: Brief, seed: int) -> Plans:
    """校閲で見つけた問題と、直した案"""
    text = brief.text(llm.ctx.meta)

    def lines(ts: list[Turn]) -> str:
        return "\n".join(
            f"[{t.id}] {t.speaker}\n  原文: {t.text}\n  訳: {done[t.id].ja or '(省略)'}" for t in ts
        )

    def check(d: dict) -> str | None:
        d["fixes"] = [i for i in d["fixes"] if i["ja"].strip()]  # 直し方を示さない指摘
        for i in d["fixes"]:
            i["ja"] = brief.tidy(i["ja"])
            if word := english_left(i["ja"]):
                return f"{i['id']} に英単語「{word}」が残っています。読みをカタカナで書いてください"
        return None

    def one(window: list[Turn]) -> list[dict]:
        read = [t for t in window if not done[t.id].skip]
        if not read:
            return []
        ids = [t.id for t in read]
        a = turns.index(window[0])
        after = turns[a + len(window) :][: llm.p["lookahead_turns"]]
        user = P.REVIEW_USER.format(
            brief=text,
            context=lines(turns[max(0, a - 3) : a]) or "(ここが冒頭)",
            lookahead=lines(after) or "(ここで終わり)",
            targets=lines(read),
        )
        try:
            schema = P.review_schema(ids)
            return llm.ask_json(P.REVIEW_SYSTEM, user, schema, check, seed * 10)["fixes"]
        except RuntimeError as e:  # 元の訳のまま進む
            llm.ctx.log(f"見直しを省略: {ids[0]}〜{ids[-1]} {e}")
            return []

    step = f"見直し(全体、{seed + 1}回目)"
    found = [i for fixes in llm.map(one, windows(llm, turns), step) for i in fixes]
    return {i["id"]: (i["problem"], i["ja"]) for i in found if i["ja"] != done[i["id"]].ja}


def _broken(old: str, new: str) -> bool:
    """数字や人名の抜けた案など、審査するまでもなく悪いもの"""
    numbers = set(re.findall(r"\d+", old)) - set(re.findall(r"\d+", new))
    several = "\n" in new  # 前後の発話まで書いた案
    return bool(numbers or several or new_doubling(old, new) or lost_names(old, new))


def _judge(llm: LlmAdapter, turns: list[Turn], done: Done, plans: Plans, brief: str) -> set[str]:
    """並べる順を入れ替えて2回比べ、どちらでも案が選ばれた発話の id を返す"""
    pos = {t.id: i for i, t in enumerate(turns)}

    def better(k: str) -> bool:
        i = pos[k]
        near = [("直前", t) for t in turns[max(0, i - 2) : i]]
        near += [("直後", t) for t in turns[i + 1 : i + 2]]
        head = "".join(
            f"({where}) {t.speaker}: {t.text}\n  訳: {done[t.id].ja or '(省略)'}\n"
            for where, t in near
        )
        head += f"[{k}] {turns[i].speaker}\n  原文: {turns[i].text}\n"
        old, plan = done[k].ja, plans[k][1]
        for new, a, b in (("A", plan, old), ("B", old, plan)):
            user = P.JUDGE_USER.format(brief=brief, targets=f"{head}  A: {a}\n  B: {b}")
            raw = llm.ask(P.JUDGE_SYSTEM, user, P.judge_schema([k]), 0, steady=True)
            try:
                won = any(i["better"] == new for i in json.loads(raw)["items"])
            except (ValueError, KeyError):
                won = False  # 答えが壊れていれば、元の訳を残す
            if not won:
                return False
        return True

    todo = sorted(k for k, (_, ja) in plans.items() if not _broken(done[k].ja, ja))
    return {k for k, ok in zip(todo, llm.map(better, todo, "直した案の審査"), strict=True) if ok}


def proofread(llm: LlmAdapter, done: Done) -> None:
    """日本語として壊れた所(助詞の誤り、余分な字)を直す"""

    def one(k: str) -> str:
        old = done[k].ja
        user = P.PROOF_USER.format(ja=old)
        try:
            raw = llm.ask(P.PROOF_SYSTEM, user, P.proof_schema(), 0, steady=True)
            new = json.loads(raw)["text"]
        except (ValueError, KeyError):
            return old
        return small_fixes(old, new.strip())

    todo = [k for k, i in done.items() if not i.skip]
    for k, ja in zip(todo, llm.map(one, todo, "校正"), strict=True):
        if ja != done[k].ja:
            llm.ctx.log(f"字句を校正: {k} {changes(done[k].ja, ja)}")
            done[k] = done[k].model_copy(update={"ja": ja})
