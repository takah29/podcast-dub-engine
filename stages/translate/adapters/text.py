"""番組名や紹介文などの短い文章を PLaMo で訳す(`dub translate-text`)。

会話の訳とは違い、広告の検出や LLM での仕上げは行わない。
"""

import re

from dub_core.schemas import Texts
from huggingface_hub import hf_hub_download

from .llama_cpp import LlamaServer, install
from .plamo import AdapterImpl as Plamo
from .plamo import build_prompt

_WORD = re.compile(r"[A-Za-z]{2}")
_URL = re.compile(r"(https?://|www\.)\S+|\S+@\S+")


def needs_translation(line: str) -> bool:
    """URL や記号だけの行は、そのまま残す。"""
    return bool(_WORD.search(_URL.sub("", line)))


class AdapterImpl(Plamo):
    def fetch(self, log) -> None:
        install(log)
        hf_hub_download(self.p["plamo_repo"], self.p["plamo_file"])

    def run(self, ctx) -> None:
        self.ctx = ctx
        p = self.p
        doc = Texts.load(ctx.source)
        seen: dict[tuple[str, str], str] = {}  # どの回にも付く決まり文句は、一度だけ訳す
        server = LlamaServer(ctx, p["plamo_repo"], p["plamo_file"], p["plamo_ctx"], p["plamo_args"])
        try:
            for n, item in enumerate(doc.items, 1):
                history: list[tuple[str, str]] = []
                item.texts = [
                    "\n".join(
                        self._line(server.url, x, item.context, history, seen)
                        for x in text.split("\n")
                    )
                    for text in item.texts
                ]
                # 途中で止められても、訳し終えた分を使えるように
                Texts(items=doc.items[:n]).save(ctx.path("texts.json"))
                ctx.log(f"{n}/{len(doc.items)} 件")
        finally:
            server.stop()
        doc.save(ctx.path("texts.json"))
        ctx.result.models = [server.name]

    def _line(self, url, line, context, history, seen) -> str:
        if not needs_translation(line):
            return line
        key = (context, line)
        if key not in seen:
            past = history[-self.p["context_turns"] :]
            prompt = build_prompt(line, past, context, {}, self.p["form"])
            seen[key] = self._complete(url, prompt) or line
        history.append((line, seen[key]))
        return seen[key]
