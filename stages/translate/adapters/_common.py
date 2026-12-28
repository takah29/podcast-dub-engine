from __future__ import annotations

from dub_core.schemas import Translation, TranslationItem, Turn, Turns
from dub_core.stage_api import StageContext
from dub_core.stagelib.turns import join_split_ends, settle_fragments

from ._ads import cut_ads
from ._brief import Brief, make_brief
from ._llm import LlmAdapter
from ._outline import make_outline
from ._polish import Done, translate_turns
from ._review import proofread, review

COMMON_DEFAULTS = {
    "window_turns": 2,  # 一度に訳す発話の数
    "window_chars": 2500,
    "context_turns": 8,  # 文脈として渡す、訳済みの発話の数
    "lookahead_turns": 2,
    "retries": 2,
    # 広告探しと下調べで、一度に読ませる台本の字数
    "script_chars": 90_000,
    "skip_ads": True,  # 広告を省く
    "ad_checks": 3,  # 広告かを聞く回数。過半数で省く
    "ad_context": 5,  # そのときに見せる、前後の文の数
    "review_passes": 2,  # 見直しで問題を探す回数
    # 要点と目次で、一度に読ませる台本の字数
    "outline_chars": 40_000,
    "points": 7,  # 要点の数の上限
    "review": True,  # 訳を原文と突き合わせて直す
}


class TranslateAdapter(LlmAdapter):
    """訳して、要点と目次を付ける。設定に応じて広告を省く"""

    def run(self, ctx: StageContext) -> None:
        self.ctx = ctx
        doc = Turns.load(ctx.path("turns.json"))
        turns = doc.turns
        todo = [t for t in turns if t.kind == "speech"]
        fixed = 0
        model = self.start(ctx)
        try:
            joined = join_split_ends(todo)
            settle_fragments(todo, doc.keep_all_speech)
            todo = [t for t in todo if t.text]
            ads, cuts = cut_ads(self, todo) if self.p["skip_ads"] else ([], {})
            todo = [t for t in todo if t.text]
            brief = make_brief(self, todo)
            done = self.translate_all(todo, brief)
            if self.p["review"]:
                fixed = review(self, todo, done, brief)
                proofread(self, done)
            points, chapters = make_outline(self, todo, done, brief.speakers)
        finally:
            self.stop()

        def skipped(t: Turn) -> TranslationItem:
            if t.kind == "backchannel":
                return TranslationItem(id=t.id, skip=True, reason="backchannel")
            return TranslationItem(id=t.id, skip=True, reason="filler" if t.id in joined else "ad")

        for k, item in done.items():
            item.cut = cuts.get(k, [])
        items = [done.get(t.id) or skipped(t) for t in turns]
        model = self.model_name(model)
        Translation(
            model=model, speakers=brief.speakers, items=items, points=points, chapters=chapters
        ).save(ctx.path("translation.json"))
        reasons = [i.reason for i in items]
        ctx.result.models = [model]
        ctx.result.metrics = {
            "translated": sum(not i.skip for i in items),
            "skipped": {r: reasons.count(r) for r in ("backchannel", "filler", "ad")},
            "ads": ads,
            "repairs": self.repairs,
            "unpolished": self.unpolished,
            "review_fixes": fixed,
            "points": len(points),
            "chapters": len(chapters),
        }

    def model_name(self, started: str) -> str:
        return started

    def translate_all(self, turns: list[Turn], brief: Brief) -> Done:
        """全発話を訳す"""
        return translate_turns(self, turns, brief)
