from __future__ import annotations

from dub_core.schemas import TranslationItem, Turn
from dub_core.stagelib.idioms import idiom_notes
from dub_core.stagelib.jatext import english_left
from dub_core.stagelib.turns import is_filler

from . import _prompts as P
from ._brief import Brief
from ._llm import BadAnswerError, LlmAdapter

Done = dict[str, TranslationItem]


def translate_turns(
    llm: LlmAdapter, turns: list[Turn], brief: Brief, drafts: dict[str, str] | None = None
) -> Done:
    """drafts があれば、下訳として話し言葉に整える"""
    done: Done = {}
    for window in windows(llm, turns):
        _translate(llm, window, turns, done, brief, drafts or {})
        llm.ctx.log(f"{'仕上げ' if drafts else '訳'} {len(done)}/{len(turns)} 発話")
    return done


def windows(llm: LlmAdapter, turns: list[Turn]) -> list[list[Turn]]:
    """発話を、一度に訳す分ずつに分ける"""
    out: list[list[Turn]] = []
    for t in turns:
        size = sum(len(x.text) for x in out[-1]) if out else 0
        if (
            out
            and len(out[-1]) < llm.p["window_turns"]
            and size + len(t.text) <= llm.p["window_chars"]
        ):
            out[-1].append(t)
        else:
            out.append([t])
    return out


def _translate(
    llm: LlmAdapter,
    window: list[Turn],
    turns: list[Turn],
    done: Done,
    brief: Brief,
    drafts: dict[str, str],
) -> None:
    """window の発話を訳して done に入れる。答えの形が合わなければ1発話ずつ聞き、それでもだめなら下訳を使う"""
    try:
        _ask_window(llm, window, turns, done, brief, drafts)
    except BadAnswerError as e:
        if len(window) > 1:
            llm.ctx.log(f"1発話ずつ聞き直します: {window[0].id}〜{window[-1].id}")
            for t in window:
                _translate(llm, [t], turns, done, brief, drafts)
            return
        k = window[0].id
        draft = brief.tidy(drafts.get(k, ""), brief.terms)
        if not draft:
            raise
        llm.ctx.log(f"仕上げができないので、下訳のまま使います: {k} {e}")
        llm.unpolished += 1
        done[k] = TranslationItem(id=k, ja=draft)


def _ask_window(
    llm: LlmAdapter,
    window: list[Turn],
    turns: list[Turn],
    done: Done,
    brief: Brief,
    drafts: dict[str, str],
) -> None:
    """一度に訳す分を LLM に渡し、訳を受け取る"""
    a = turns.index(window[0])
    before = turns[max(0, a - llm.p["context_turns"]) : a]
    after = turns[a + len(window) :][: llm.p["lookahead_turns"]]
    ctx_lines = [
        f"{t.speaker}: {t.text}\n  → {done[t.id].ja or '(省略)'}" for t in before if t.id in done
    ]
    ids = [t.id for t in window]
    fillers = {t.id for t in window if is_filler(t.text)}
    user = P.TRANSLATE_USER.format(
        brief=brief.text(llm.ctx.meta),
        context="\n".join(ctx_lines) or "(ここが冒頭)",
        lookahead="\n".join(f"{t.speaker}: {t.text}" for t in after) or "(ここで終わり)",
        targets="\n".join(
            f"[{t.id}] {t.speaker}: {t.text}"
            + _idiom_note(t)
            + (f"\n  下訳: {drafts[t.id]}" if t.id in drafts else "")
            for t in window
        ),
        draft_rule=P.DRAFT_RULE if drafts else "",
    )

    def check(d: dict) -> str | None:
        got = [i["id"] for i in d["items"]]
        for i in d["items"]:
            i["ja"] = brief.tidy(i["ja"])
        if sorted(got) != sorted(ids):
            return f"id が合いません。{ids} を1つずつ出力してください"
        for i in d["items"]:
            if i["skip"] and i["reason"] != "ad" and i["id"] not in fillers:
                return f"{i['id']} は内容のある発話です。省かずに訳してください"
            if not i["skip"] and not i["ja"].strip():
                return f"{i['id']} の訳が空です"
            if not i["skip"] and (word := english_left(i["ja"])):
                return f"{i['id']} に英単語「{word}」が残っています。読みをカタカナで書いてください"
        return None

    ads = llm.p["skip_ads"]
    schema = P.translate_schema(ids, ads)
    d = llm.ask_json(P.translate_system(ads), user, schema, check, steady=True)
    for i in d["items"]:
        done[i["id"]] = TranslationItem(
            id=i["id"],
            ja="" if i["skip"] else i["ja"].strip(),
            skip=i["skip"],
            reason=(i["reason"] or "filler") if i["skip"] else None,
        )


def _idiom_note(t: Turn) -> str:
    """言い回しの注を、質問に添える形にする"""
    notes = idiom_notes(t.text)
    return f"\n  言い回しの注: {'。'.join(notes)}" if notes else ""
