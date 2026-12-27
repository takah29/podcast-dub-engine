from __future__ import annotations

import re

from dub_core.schemas import Chapter, Point, SpeakerStyle, Turn

from . import _prompts as P
from ._llm import LlmAdapter, split_script
from ._polish import Done


def make_outline(
    llm: LlmAdapter, turns: list[Turn], done: Done, speakers: list[SpeakerStyle]
) -> tuple[list[Point], list[Chapter]]:
    """訳した台本から、要点と目次を作る"""
    names = {s.speaker: s.name for s in speakers}
    said = [t for t in turns if not done[t.id].skip]
    lines = [
        f"[{i}] {names.get(t.speaker) or t.speaker}: {done[t.id].ja}" for i, t in enumerate(said)
    ]
    parts = split_script(lines, llm.p["outline_chars"])
    try:
        got = [_outline_part(llm, said, lines, part, len(parts) == 1) for part in parts]
        points = [x for d in got for x in d["points"]]
        if len(parts) > 1:
            points = _pick_points(llm, points)
    except Exception as e:  # noqa: BLE001
        llm.ctx.log(f"要点と目次を省略: {e}")
        return [], []
    chapters = [x for d in got for x in d["chapters"]]
    llm.ctx.log(f"要点 {len(points)} 個、目次 {len(chapters)} 個")
    return (
        [Point(text=x["text"], ids=[said[n].id for n in x["lines"]]) for x in points],
        [Chapter(id=said[x["line"]].id, title=x["title"]) for x in chapters],
    )


def _outline_part(
    llm: LlmAdapter, said: list[Turn], lines: list[str], part: range, whole: bool
) -> dict:
    """台本の一部から、要点と目次を作る"""

    def check(d: dict) -> str | None:
        for x in d["points"]:  # 文の終わりに書かれた、行の番号
            x["text"] = re.sub(r"\s*\[[\d,、 〜~-]+\]", "", x["text"]).strip()
            x["lines"] = sorted(set(x["lines"]))
        # 同じ行から始まる項目は、先のものだけを残す
        first = {x["line"]: x for x in reversed(d["chapters"])}
        d["chapters"] = [first[n] for n in sorted(first)]
        used = [n for x in d["points"] for n in x["lines"]] + [*first]
        if any(n not in part for n in used):
            return f"行の番号は {part[0]} から {part[-1]} の範囲にしてください"
        if not d["chapters"] or not d["points"] or not all(x["lines"] for x in d["points"]):
            return "要点と、その根拠の行、目次を、どれも空にしないでください"
        return None

    minutes = (said[part[-1]].end - said[part[0]].start) / 60
    user = P.OUTLINE_USER.format(
        title=llm.ctx.meta.title or "(題名なし)",
        part="" if whole else "次は、長い台本の一部です。",
        script="\n".join(lines[part.start : part.stop]),
        unit="回" if whole else "部分",
        points="5〜7" if whole else "4〜5",
        chapters=max(3, round(minutes / 6)),
    )
    d = llm.ask_json(P.OUTLINE_SYSTEM, user, P.OUTLINE_SCHEMA, check, steady=True)
    d["points"] = d["points"][: llm.p["points"]]
    return d


def _pick_points(llm: LlmAdapter, points: list[dict]) -> list[dict]:
    """分けて作った要点から、回全体の要点を選ぶ"""
    n = llm.p["points"]
    if len(points) <= n:
        return points

    def check(d: dict) -> str | None:
        d["pick"] = sorted({i for i in d["pick"] if 0 <= i < len(points)}) or None
        return None if d["pick"] else f"番号は 0 から {len(points) - 1} の範囲で選んでください"

    user = P.PICK_USER.format(
        title=llm.ctx.meta.title or "(題名なし)",
        points="\n".join(f"[{i}] {x['text']}" for i, x in enumerate(points)),
        n=n,
    )
    picked = llm.ask_json(P.OUTLINE_SYSTEM, user, P.PICK_SCHEMA, check, steady=True)["pick"]
    return [points[i] for i in picked[:n]]
