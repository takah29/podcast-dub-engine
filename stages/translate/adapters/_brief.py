from __future__ import annotations

from dataclasses import dataclass, field

import yaml
from dub_core.schemas import Meta, SpeakerStyle, Turn
from dub_core.stagelib.asrfix import fix_names, name_fixes
from dub_core.stagelib.jatext import finish, short_term, spoken_form, unify_names

from . import _prompts as P
from ._llm import LlmAdapter, split_script


@dataclass
class Brief:
    """話者と用語。訳の中でそろえる表記を持つ"""

    speakers: list[SpeakerStyle] = field(default_factory=list)
    terms: dict[str, str] = field(default_factory=dict)  # 用語 → 表記
    english: dict[str, str] = field(default_factory=dict)  # 話者のID → 名前の英語の綴り
    persons: list[str] = field(default_factory=list)  # 用語のうち、人の名前(英語の綴り)

    def tidy(self, ja: str, terms: dict[str, str] | None = None) -> str:
        """訳を読み上げ用の表記にし、名前をそろえる"""
        people = [s.name for s in self.speakers]
        ja = finish(spoken_form(ja.strip(), terms))
        return unify_names(ja, [*people, *self.terms.values()], people)

    def rename(self, ja: dict[str, str]) -> None:
        """人名の表記を ja(英語の綴り → カタカナ)に替える"""
        for s in self.speakers:
            s.name = ja.get(self.english.get(s.speaker, ""), s.name)
        # 話者の名前も、用語としてそろえる
        self.terms |= {en: ja[en] for en in [*self.english.values(), *self.terms] if en in ja}

    def text(self, meta: Meta) -> str:
        title = f"{meta.show or ''} {meta.title or ''}".strip()
        lines = ["# 番組", title or "(情報なし)", "", "# 話者"]
        for s in self.speakers:
            who = "、".join(x for x in (s.name, s.role) if x) or "不明"
            lines.append(f"- {s.speaker}: {who}。一人称は「{s.first_person}」。{s.tone}")
        terms = (f"- {k} → {v}" for k, v in self.terms.items())
        return "\n".join([*lines, "", "# 用語(この表記で読み上げる)", *terms])


def merge_briefs(a: dict, b: dict) -> dict:
    """分けて読ませた下調べをまとめる。食い違えば、先の部分(a)に合わせる"""
    speakers = {s["speaker"]: s for s in a["speakers"]}
    for s in b["speakers"]:
        if not speakers.get(s["speaker"], {}).get("name"):
            speakers[s["speaker"]] = s
    terms = {t["en"]: t for t in a["terms"]}
    for t in b["terms"]:
        old = terms.get(t["en"])
        terms[t["en"]] = {**old, "heard": [*old["heard"], *t["heard"]]} if old else t
    return {"speakers": list(speakers.values()), "terms": list(terms.values())}


def _known(d: dict, glossary: dict[str, str], people: list[str]) -> str:
    """前の部分で分かった話者と用語を、質問に添える形にする"""
    out = ""
    if terms := {**{t["en"]: t["ja"] for t in d["terms"]}, **glossary}:
        rows = "".join(f"- {k} → {v}\n" for k, v in terms.items())
        out += f"\n決まっている用語(正しい表記と訳):\n{rows}"
    if people:
        out += f"\nこれまでの回の話者(同じ人なら、必ずこの表記にする): {'、'.join(people)}\n"
    if d["speakers"]:
        out += "\nこの回の、ここまでの話者:\n" + "".join(
            f"- {s['speaker']}: {s['name'] or '名前は不明'}、{s['role']}\n" for s in d["speakers"]
        )
    return out


def make_brief(llm: LlmAdapter, turns: list[Turn]) -> Brief:
    """台本から、話者の名前と用語の訳を調べる"""
    glossary = llm.ctx.meta.glossary
    lines = [f"{t.speaker}: {t.text}" for t in turns]
    # 同梱の声は、話者の名前で覚えている
    voices = llm.ctx.show_dir / "voices.yaml"
    people = list(yaml.safe_load(voices.read_text("utf-8")) or {}) if voices.exists() else []
    d: dict = {"speakers": [], "terms": []}
    for part in split_script(lines, llm.p["script_chars"]):
        # 前の部分で決めた用語と話者を伝える
        user = P.BRIEF_USER.format(
            info=llm.info(),
            known=_known(d, glossary, people),
            script="\n".join(lines[part.start : part.stop]),
        )
        got = llm.ask_json(P.BRIEF_SYSTEM, user, P.BRIEF_SCHEMA, lambda _: None)
        for s in got["speakers"]:
            if not s["en"].strip():  # 役割だけのもの(司会者など)
                s["name"] = ""
        d = merge_briefs(d, got)

    english = {s["speaker"]: s.pop("en").strip() for s in d["speakers"]}
    styles = {s["speaker"]: SpeakerStyle(**s) for s in d["speakers"]}
    ids = dict.fromkeys(t.speaker for t in turns)
    speakers = [styles.get(i) or SpeakerStyle(speaker=i) for i in ids]
    for s in speakers:
        s.name = unify_names(s.name, people)

    terms = {t["en"]: t["ja"] for t in d["terms"] if t["en"] and t["ja"]}
    heard = {h.strip(): t["en"] for t in d["terms"] for h in t["heard"] if h.strip()}
    fixes = name_fixes("\n".join(lines), [*glossary, *terms], heard)
    for t in turns:
        t.text = fix_names(t.text, fixes)
    for was, now in fixes.items():
        llm.ctx.log(f"名前の綴りを修正: {was} → {now}")
    return Brief(
        speakers=speakers,
        terms={**{en: short_term(en, ja) for en, ja in terms.items()}, **glossary},
        english={k: fix_names(en, fixes) for k, en in english.items() if en},
        persons=[t["en"] for t in d["terms"] if t["person"] and t["en"] in terms],
    )
