"""PLaMo 翻訳モデル(翻訳専用)で訳す。

広告の検出、話者・用語の下調べ、要点と目次は、指示に従える LLM(repo / file)が受け持つ。
`polish: true` なら、PLaMo の訳を下訳にして、その LLM が話し言葉に整える。
VRAM に同時には載らないので、2つのモデルを順番に動かす。
"""

import json
import re
import urllib.request

from dub_core.schemas import SpeakerStyle, TranslationItem, Turn
from dub_core.stagelib.jatext import finish, spoken_form
from huggingface_hub import hf_hub_download

from .llama_cpp import AdapterImpl as LlamaCpp
from .llama_cpp import LlamaServer


def _tag(name: str, body: str = "", **attrs: str) -> str:
    keys = "".join(f"<|plamo:key|>{k}<|plamo:val|>{v}" for k, v in attrs.items())
    return f"<|plamo:tag|>{name}{keys}<|plamo:msg|>{body}"


def build_prompt(
    text: str, history: list[tuple[str, str]], context: str, glossary: dict[str, str], form: str
) -> str:
    """PFML3 形式。順番は dataset, context, 訳済みの対, glossary, input, output と決まっている。"""
    out = _tag("dataset", "translation")
    if context:
        out += _tag("context", context)
    for en, ja in history:
        out += _tag("input", en, lang="en") + _tag("output", ja, lang="ja")
    if glossary:
        pairs = (f"<|plamo:index|>{k}<|plamo:item|>{v}" for k, v in glossary.items())
        out += "<|plamo:tag|>glossary" + "".join(pairs)
    attrs = {"form": form} if form else {}
    return out + _tag("input", text, lang="en") + _tag("output", lang="ja", **attrs)


def name_parts(names: dict[str, str]) -> dict[str, str]:
    """「Orlun Teskra → オルーン・テスクラ」から、名と姓だけの表記も作る。"""
    out: dict[str, str] = {}
    for en, ja in names.items():
        words, kana = en.split(), ja.split("・")
        if len(words) == len(kana) > 1:
            out = dict(zip(words, kana, strict=True)) | out  # 同じ名の人がいれば、先の人に合わせる
    return out


class AdapterImpl(LlamaCpp):
    DEFAULTS = {
        **LlamaCpp.DEFAULTS,
        "plamo_repo": "pfnet/plamo-3-translate-8b-GGUF",
        "plamo_file": "plamo-3-translate-8b-Q4_K_M.gguf",
        "plamo_ctx": 16384,
        "plamo_args": [],
        "form": "polite",  # polite / plain / 空(モデルに任せる)
        "polish": False,
    }

    def fetch(self, log) -> None:
        super().fetch(log)
        hf_hub_download(self.p["plamo_repo"], self.p["plamo_file"])

    def model_name(self, started: str) -> str:
        how = "下調べと仕上げ" if self.p["polish"] else "下調べ"
        return f"{self.p['plamo_repo']}/{self.p['plamo_file']} + {started}({how})"

    def translate_all(
        self,
        todo: list[Turn],
        speakers: list[SpeakerStyle],
        terms: dict[str, str],
        drafts: dict[str, str] | None = None,
    ) -> dict[str, TranslationItem]:
        self.stop()
        p = self.p
        server = LlamaServer(
            self.ctx, p["plamo_repo"], p["plamo_file"], p["plamo_ctx"], p["plamo_args"]
        )
        try:
            self._rename(speakers, terms, self._katakana(server.url))
            drafts = self._drafts(server.url, todo, speakers, terms)
        finally:
            server.stop()
        self.start(self.ctx)
        if p["polish"]:
            return super().translate_all(todo, speakers, terms, drafts)
        return {
            k: TranslationItem(id=k, ja=finish(spoken_form(v, terms)), skip=False)
            for k, v in drafts.items()
        }

    def _katakana(self, url) -> dict[str, str]:
        """人名のカタカナ。名前だけを訳させるので、同じ綴りなら、どの回でも同じ表記になる。

        下調べの LLM は、同じ名前でも回によって違う表記にする。文の中で訳させても、文によって変わる。
        """
        names = dict.fromkeys([*self.english.values(), *self.persons])
        got = {
            en: self._complete(url, build_prompt(en, [], "", {}, self.p["form"]))
            for en in names
            if " " in en
        }
        # 英字のまま、または漢字で返ったときは、下調べの表記を使う
        got = {en: ja for en, ja in got.items() if re.fullmatch(r"[ァ-ヶー]+(?:・[ァ-ヶー]+)*", ja)}
        # 1語だけでは誰のことか分からず、外しやすい(Halsen → ハルセン)。姓名の表記から取る
        parts = name_parts(got)
        got |= {en: parts[en] for en in names if en in parts}
        self.ctx.log("人名の表記: " + "、".join(f"{en} → {ja}" for en, ja in got.items()))
        return got

    def _drafts(self, url, todo, speakers, terms) -> dict[str, str]:
        m = self.ctx.meta
        who = "、".join(f"{s.name}({s.role})" if s.role else s.name for s in speakers if s.name)
        context = "ポッドキャストの会話。" + " ".join(x for x in (m.show, m.title) if x)
        context += f" 出演: {who}" if who else ""
        out: dict[str, str] = {}
        for i, t in enumerate(todo):
            past = todo[max(0, i - self.p["context_turns"]) : i]
            glossary = {k: v for k, v in terms.items() if k.lower() in t.text.lower()}
            prompt = build_prompt(
                t.text, [(x.text, out[x.id]) for x in past], context, glossary, self.p["form"]
            )
            out[t.id] = self._complete(url, prompt)
            if not out[t.id]:
                raise RuntimeError(f"PLaMo の訳が空です: {t.id}")
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                self.ctx.log(f"下訳 {i + 1}/{len(todo)} 発話")
        return out

    def _complete(self, url: str, prompt: str) -> str:
        body = {
            "prompt": prompt,
            "temperature": 0,
            "n_predict": 4096,
            "stop": ["<|plamo:tag|>", "<|plamo:bos|>"],
            "cache_prompt": True,
        }
        req = urllib.request.Request(
            f"{url}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.p["timeout"]) as r:
            return json.load(r)["content"].strip()
