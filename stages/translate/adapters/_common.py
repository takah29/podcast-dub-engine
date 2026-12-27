from __future__ import annotations

import json
import math
import re
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby

import yaml
from dub_core.schemas import (
    Chapter,
    Point,
    SpeakerStyle,
    Translation,
    TranslationItem,
    Turn,
    Turns,
)
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.asrfix import fix_names, name_fixes
from dub_core.stagelib.idioms import idiom_notes
from dub_core.stagelib.jatext import (
    changes,
    english_left,
    finish,
    lost_names,
    new_doubling,
    short_term,
    small_fixes,
    spoken_form,
    unify_names,
)
from dub_core.stagelib.turns import join_split_ends, settle_fragments

from . import _prompts as P

COMMON_DEFAULTS = {
    "window_turns": 2,  # 一度に訳す発話の数
    "window_chars": 2500,
    "context_turns": 8,  # 文脈として渡す、訳済みの発話の数
    "lookahead_turns": 2,
    "retries": 2,
    # 広告探しと下調べで、一度に読ませる台本の字数
    "script_chars": 90_000,
    "ad_checks": 3,  # 広告かを聞く回数。過半数で省く
    "ad_context": 5,  # そのときに見せる、前後の文の数
    "review_passes": 2,  # 見直しで問題を探す回数
    # 要点と目次で、一度に読ませる台本の字数
    "outline_chars": 40_000,
    "points": 7,  # 要点の数の上限
    "review": True,  # 訳を原文と突き合わせて直す
}


MAX_LOGGED = 2000  # 使えなかった答えをログに残す字数

# 広告に入ることを伝えるだけの文
AD_BREAK = re.compile(
    r"\b(?:after|following) (?:the|this|a)(?: (?:short|quick|brief))? break\W*$"
    r"|^\W*(?:and )?(?:we'll|we will) be (?:right )?back\b[^,]{0,30}$",
    re.IGNORECASE,
)


# 台本の行を、およそ limit 字までの、同じくらいの長さに分ける(行の番号の範囲)
def split_script(lines: list[str], limit: int) -> list[range]:
    total = sum(len(x) + 1 for x in lines)
    each = total / max(1, math.ceil(total / limit))
    out, start, size = [], 0, 0
    for i, x in enumerate(lines):
        if i > start and size + (len(x) + 1) / 2 > each:
            out.append(range(start, i))
            start, size = i, 0
        size += len(x) + 1
    return [*out, range(start, len(lines))] if lines else []


# 分けて読ませた下調べをまとめる。食い違えば、先の部分(a)に合わせる
def merge_briefs(a: dict, b: dict) -> dict:
    speakers = {s["speaker"]: s for s in a["speakers"]}
    for s in b["speakers"]:
        if not speakers.get(s["speaker"], {}).get("name"):
            speakers[s["speaker"]] = s
    terms = {t["en"]: t for t in a["terms"]}
    for t in b["terms"]:
        old = terms.get(t["en"])
        terms[t["en"]] = {**old, "heard": [*old["heard"], *t["heard"]]} if old else t
    return {"speakers": list(speakers.values()), "terms": list(terms.values())}


# 聞き直しても、LLM が使える形で答えなかった
class BadAnswerError(RuntimeError):
    pass


class TranslateAdapter(Adapter):
    terms: dict[str, str] = {}  # 用語の表記
    names: list[str] = []  # 表記をそろえる名前
    people: list[str] = []  # 話者の名前
    english: dict[str, str] = {}  # 話者のID → 名前の英語の綴り
    persons: list[str] = []  # 用語のうち、人の名前(英語の綴り)
    workers = 1  # 同時に問い合わせる数

    # 準備をして、モデル名を返す
    @abstractmethod
    def start(self, ctx: StageContext) -> str:
        pass

    def stop(self) -> None:
        pass

    # schema に沿った JSON の文字列を返す。steady なら、乱数を使わない
    @abstractmethod
    def ask(
        self,
        system: str,
        user: str,
        schema: dict,
        seed: int,
        steady: bool = False,
    ) -> str:
        pass

    # 問い合わせを並列に流す。結果は items の順。step を渡せば、進み具合をログに出す
    def _map(self, fn, items: list, step: str = "") -> list:
        out: list = []
        if step and items:
            self.ctx.log(f"{step} 0/{len(items)} 件")
        with ThreadPoolExecutor(self.workers) as ex:
            for r in ex.map(fn, items):
                out.append(r)
                if step and (len(out) % 10 == 0 or len(out) == len(items)):
                    self.ctx.log(f"{step} {len(out)}/{len(items)} 件")
        return out

    def run(self, ctx: StageContext) -> None:
        self.ctx = ctx
        self.repairs = self.reviewed = self.unpolished = 0
        turns = Turns.load(ctx.path("turns.json")).turns
        todo = [t for t in turns if t.kind == "speech"]
        model = self.start(ctx)
        try:
            joined = join_split_ends(todo)
            settle_fragments(todo)
            todo = [t for t in todo if t.text]
            ads, cuts = self._cut_ads(todo)
            todo = [t for t in todo if t.text]
            speakers, terms = self._brief(todo)
            self._settle(speakers, terms)
            done = self.translate_all(todo, speakers, terms)
            if self.p["review"]:
                self._review(todo, done, self._brief_text(speakers, terms))
                self._proofread(done)
            points, chapters = self._outline(todo, done, speakers)
        finally:
            self.stop()
        for k, item in done.items():
            item.cut = cuts.get(k, [])
        items = [
            done.get(t.id)
            or TranslationItem(
                id=t.id,
                skip=True,
                reason="backchannel"
                if t.kind != "speech"
                else "filler"
                if t.id in joined
                else "ad",
            )
            for t in turns
        ]
        model = self.model_name(model)
        Translation(
            model=model, speakers=speakers, items=items, points=points, chapters=chapters
        ).save(ctx.path("translation.json"))
        ctx.result.models = [model]
        ctx.result.metrics = {
            "translated": sum(not i.skip for i in items),
            "skipped": {
                r: sum(i.reason == r for i in items) for r in ("backchannel", "filler", "ad")
            },
            "ads": ads,
            "repairs": self.repairs,
            "unpolished": self.unpolished,
            "review_fixes": self.reviewed,
            "points": len(points),
            "chapters": len(chapters),
        }

    def model_name(self, started: str) -> str:
        return started

    # drafts があれば、下訳として話し言葉に整える
    def translate_all(
        self,
        todo: list[Turn],
        speakers: list[SpeakerStyle],
        terms: dict[str, str],
        drafts: dict[str, str] | None = None,
    ) -> dict[str, TranslationItem]:
        brief = self._brief_text(speakers, terms)
        done: dict[str, TranslationItem] = {}
        for window in self._windows(todo):
            self._translate(window, todo, done, brief, drafts or {})
            self.ctx.log(f"{'仕上げ' if drafts else '訳'} {len(done)}/{len(todo)} 発話")
        return done

    def _info(self, notes: bool = True) -> str:
        m = self.ctx.meta
        rows = (("番組", m.show), ("回", m.title), ("紹介文", m.show_notes if notes else ""))
        return "\n".join(f"{k}: {v}" for k, v in rows if v) or "(番組情報なし)"

    # 広告の文を turns の text から取り除く。(何の広告か, 発話ごとの省いた原文)
    def _cut_ads(self, turns: list[Turn]) -> tuple[list[str], dict[str, list[str]]]:
        sents: list[tuple[Turn, str]] = []
        for t in turns:
            sents += [(t, s) for s in re.findall(r".+?(?:[.?!](?=\s|$)|$)\s*", t.text)]
        cut: set[int] = set()
        what: list[str] = []
        lines = [f"{i} {t.speaker}: {s.strip()}" for i, (t, s) in enumerate(sents)]
        found: list[tuple[int, int, str]] = []
        for part in split_script(lines, self.p["script_chars"]):
            for a in self._find_ads(sents[part.start : part.stop]):
                found.append((part.start + a["first"], part.start + a["last"], a["what"]))
        for (first, last, label), ad in zip(found, self._check_ads(sents, found), strict=True):
            size = f"{label} ({first}〜{last}、{last - first + 1} 文)"
            self.ctx.log(f"広告を省略: {size}" if ad else f"本編と判断して残す: {size}")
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

    # 広告らしい範囲(文の番号)と、何の広告か
    def _find_ads(self, sents: list[tuple[Turn, str]]) -> list[dict]:
        n = len(sents)
        script = "\n".join(f"{i} {t.speaker}: {s.strip()}" for i, (t, s) in enumerate(sents))

        def check(d: dict) -> str | None:
            if any(not 0 <= a["first"] <= a["last"] < n for a in d["ads"]):
                return f"番号は 0 から {n - 1} の範囲で、first <= last にしてください"
            if sum(a["last"] - a["first"] + 1 for a in d["ads"]) > n * 0.4:
                return "範囲が広すぎます。本編を含めないでください"
            return None

        user = P.ADS_USER.format(info=self._info(notes=False), script=script)
        return self._json(P.ADS_SYSTEM, user, P.ADS_SCHEMA, check)["ads"]

    # 範囲ごとに前後の文と合わせて読ませ、本当に広告かを確かめる
    def _check_ads(
        self, sents: list[tuple[Turn, str]], found: list[tuple[int, int, str]]
    ) -> list[bool]:
        k, votes = self.p["ad_context"], self.p["ad_checks"]

        def text(a: int, b: int) -> str:
            rows = (f"{t.speaker}: {s.strip()}" for t, s in sents[max(0, a) : b])
            return "\n".join(rows) or "(なし)"

        def ask(job: tuple[int, int, int]) -> bool:
            first, last, n = job
            user = P.AD_CHECK_USER.format(
                info=self._info(notes=False),
                before=text(first - k, first),
                body=text(first, last + 1),
                after=text(last + 1, last + 1 + k),
            )
            d = self._json(P.AD_CHECK_SYSTEM, user, P.AD_CHECK_SCHEMA, lambda _: None, n * 10)
            return d["kind"] == "ad"

        yes = self._map(ask, [(a, b, n) for a, b, _ in found for n in range(votes)])
        return [sum(yes[i * votes : (i + 1) * votes]) * 2 > votes for i in range(len(found))]

    def _brief(self, turns: list[Turn]) -> tuple[list[SpeakerStyle], dict[str, str]]:
        m = self.ctx.meta
        lines = [f"{t.speaker}: {t.text}" for t in turns]
        script = "\n".join(lines)
        # 同梱の声は、話者の名前で覚えている
        voices = self.ctx.show_dir / "voices.yaml"
        people = list(yaml.safe_load(voices.read_text("utf-8")) or {}) if voices.exists() else []
        d: dict = {"speakers": [], "terms": []}
        for part in split_script(lines, self.p["script_chars"]):
            # 前の部分で決めた用語と話者を伝える
            terms = {**{t["en"]: t["ja"] for t in d["terms"]}, **m.glossary}
            known = "".join(f"- {k} → {v}\n" for k, v in terms.items())
            known = f"\n決まっている用語(正しい表記と訳):\n{known}" if known else ""
            if people:
                known += (
                    f"\nこれまでの回の話者(同じ人なら、必ずこの表記にする): {'、'.join(people)}\n"
                )
            if d["speakers"]:
                known += "\nこの回の、ここまでの話者:\n" + "".join(
                    f"- {s['speaker']}: {s['name'] or '名前は不明'}、{s['role']}\n"
                    for s in d["speakers"]
                )
            text = "\n".join(lines[part.start : part.stop])
            user = P.BRIEF_USER.format(info=self._info(), known=known, script=text)
            got = self._json(P.BRIEF_SYSTEM, user, P.BRIEF_SCHEMA, lambda d: None)
            for s in got["speakers"]:
                if not s["en"].strip():  # 役割だけのもの(司会者など)
                    s["name"] = ""
            d = merge_briefs(d, got)
        ids = list(dict.fromkeys(t.speaker for t in turns))
        english = {s["speaker"]: s.pop("en").strip() for s in d["speakers"]}
        got = {s["speaker"]: SpeakerStyle(**s) for s in d["speakers"]}
        speakers = [got.get(i) or SpeakerStyle(speaker=i) for i in ids]
        for s in speakers:
            s.name = unify_names(s.name, people)
        new = {t["en"]: t["ja"] for t in d["terms"] if t["en"] and t["ja"]}
        heard = {h.strip(): t["en"] for t in d["terms"] for h in t["heard"] if h.strip()}
        fixes = name_fixes(script, [*m.glossary, *new], heard)
        for t in turns:
            t.text = fix_names(t.text, fixes)
        for was, now in fixes.items():
            self.ctx.log(f"名前の綴りを修正: {was} → {now}")
        self.english = {k: fix_names(en, fixes) for k, en in english.items() if en}
        self.persons = [t["en"] for t in d["terms"] if t["person"] and t["en"] in new]
        return speakers, {**{en: short_term(en, ja) for en, ja in new.items()}, **m.glossary}

    # 訳の中でそろえる表記を決める
    def _settle(self, speakers: list[SpeakerStyle], terms: dict[str, str]) -> None:
        self.terms = terms
        self.people = [s.name for s in speakers]
        self.names = [*self.people, *terms.values()]

    # 人名の表記を ja(英語の綴り → カタカナ)に替える。利用者の指定が優先
    def _rename(
        self, speakers: list[SpeakerStyle], terms: dict[str, str], ja: dict[str, str]
    ) -> None:
        ja = {**ja, **self.ctx.meta.glossary}
        for s in speakers:
            s.name = ja.get(self.english.get(s.speaker, ""), s.name)
        # 話者の名前も、用語としてそろえる
        terms |= {en: ja[en] for en in [*self.english.values(), *terms] if en in ja}
        self._settle(speakers, terms)

    def _brief_text(self, speakers: list[SpeakerStyle], terms: dict[str, str]) -> str:
        m = self.ctx.meta
        lines = ["# 番組", f"{m.show or ''} {m.title or ''}".strip() or "(情報なし)", "", "# 話者"]
        for s in speakers:
            who = "、".join(x for x in (s.name, s.role) if x) or "不明"
            lines.append(f"- {s.speaker}: {who}。一人称は「{s.first_person}」。{s.tone}")
        lines += ["", "# 用語(この表記で読み上げる)", *(f"- {k} → {v}" for k, v in terms.items())]
        return "\n".join(lines)

    @staticmethod
    def _idiom_note(t: Turn) -> str:
        notes = idiom_notes(t.text)
        return f"\n  言い回しの注: {'。'.join(notes)}" if notes else ""

    def _windows(self, turns: list[Turn]) -> list[list[Turn]]:
        out: list[list[Turn]] = []
        for t in turns:
            size = sum(len(x.text) for x in out[-1]) if out else 0
            if (
                out
                and len(out[-1]) < self.p["window_turns"]
                and size + len(t.text) <= self.p["window_chars"]
            ):
                out[-1].append(t)
            else:
                out.append([t])
        return out

    # window の発話を訳して done に入れる。答えの形が合わなければ1発話ずつ聞き、それでもだめなら下訳を使う
    def _translate(self, window, turns, done, brief, drafts) -> None:
        try:
            self._ask_window(window, turns, done, brief, drafts)
        except BadAnswerError as e:
            if len(window) > 1:
                self.ctx.log(f"1発話ずつ聞き直します: {window[0].id}〜{window[-1].id}")
                for t in window:
                    self._translate([t], turns, done, brief, drafts)
                return
            k = window[0].id
            draft = finish(spoken_form(drafts.get(k, "").strip(), self.terms))
            if not draft:
                raise
            self.ctx.log(f"仕上げができないので、下訳のまま使います: {k} {e}")
            self.unpolished += 1
            done[k] = TranslationItem(id=k, ja=unify_names(draft, self.names, self.people))

    def _ask_window(self, window, turns, done, brief, drafts) -> None:
        a = turns.index(window[0])
        before = turns[max(0, a - self.p["context_turns"]) : a]
        after = turns[a + len(window) :][: self.p["lookahead_turns"]]
        ctx_lines = [
            f"{t.speaker}: {t.text}\n  → {done[t.id].ja or '(省略)'}"
            for t in before
            if t.id in done
        ]
        ids = [t.id for t in window]
        user = P.TRANSLATE_USER.format(
            brief=brief,
            context="\n".join(ctx_lines) or "(ここが冒頭)",
            lookahead="\n".join(f"{t.speaker}: {t.text}" for t in after) or "(ここで終わり)",
            targets="\n".join(
                f"[{t.id}] {t.speaker}: {t.text}"
                + self._idiom_note(t)
                + (f"\n  下訳: {drafts[t.id]}" if t.id in drafts else "")
                for t in window
            ),
            draft_rule=P.DRAFT_RULE if drafts else "",
        )

        def check(d: dict) -> str | None:
            got = [i["id"] for i in d["items"]]
            for i in d["items"]:
                i["ja"] = unify_names(finish(spoken_form(i["ja"].strip())), self.names, self.people)
            if sorted(got) != sorted(ids):
                return f"id が合いません。{ids} を1つずつ出力してください"
            for i in d["items"]:
                if not i["skip"] and not i["ja"].strip():
                    return f"{i['id']} の訳が空です"
                if not i["skip"] and (word := english_left(i["ja"])):
                    return f"{i['id']} に英単語「{word}」が残っています。読みをカタカナで書いてください"
            return None

        d = self._json(P.TRANSLATE_SYSTEM, user, P.translate_schema(ids), check, steady=True)
        for i in d["items"]:
            done[i["id"]] = TranslationItem(
                id=i["id"],
                ja="" if i["skip"] else i["ja"].strip(),
                skip=i["skip"],
                reason=(i["reason"] or "filler") if i["skip"] else None,
            )

    # 訳を原文と突き合わせ、意味のずれた発話を直す。審査で元の訳より良いとされた案だけを採る
    def _review(self, turns: list[Turn], done: dict[str, TranslationItem], brief: str) -> None:
        tries = [self._find_fixes(turns, done, brief, n) for n in range(self.p["review_passes"])]
        fixed: set[str] = set()

        def settle(plans: dict[str, tuple[str, str]]) -> None:
            good = self._judge(turns, done, plans, brief)
            for k, (problem, ja) in plans.items():
                self.ctx.log(f"訳を{'修正' if k in good else '直す案を見送り'}: {k} {problem}")
                if k in good:
                    done[k] = done[k].model_copy(update={"ja": ja})
            fixed.update(good)

        for i, plans in enumerate(tries):
            old = [p.items() for p in tries[:i]]
            # 直し終えた発話と、前の回と同じ案は、審査しない
            settle(
                {
                    k: v
                    for k, v in plans.items()
                    if k not in fixed
                    and not any(k == a and v[1] == b[1] for o in old for a, b in o)
                }
            )
        self.reviewed = len(fixed)

    # 日本語として壊れた所(助詞の誤り、余分な字)を直す
    def _proofread(self, done: dict[str, TranslationItem]) -> None:

        def one(k: str) -> str:
            old = done[k].ja
            user = P.PROOF_USER.format(ja=old)
            try:
                raw = self.ask(P.PROOF_SYSTEM, user, P.proof_schema(), 0, steady=True)
                new = json.loads(raw)["text"]
            except (ValueError, KeyError):
                return old
            return small_fixes(old, new.strip())

        todo = [k for k, i in done.items() if not i.skip]
        for k, ja in zip(todo, self._map(one, todo, "校正"), strict=True):
            if ja != done[k].ja:
                self.ctx.log(f"字句を校正: {k} {changes(done[k].ja, ja)}")
                done[k] = done[k].model_copy(update={"ja": ja})

    # 並べる順を入れ替えて2回比べ、どちらでも案が選ばれた発話の id を返す
    def _judge(self, turns, done, plans: dict[str, tuple[str, str]], brief: str) -> set[str]:
        numbers = {k: set(re.findall(r"\d+", done[k].ja)) for k in plans}
        good = {
            k
            for k, (_, ja) in plans.items()
            if numbers[k] <= set(re.findall(r"\d+", ja))
            and "\n" not in ja  # 前後の発話まで書いた案
            and not new_doubling(done[k].ja, ja)
            and not lost_names(done[k].ja, ja)
        }
        pos = {t.id: i for i, t in enumerate(turns)}

        def better(k: str) -> bool:
            i = pos[k]
            head = "".join(
                f"({where}) {t.speaker}: {t.text}\n  訳: {done[t.id].ja or '(省略)'}\n"
                for where, ts in (
                    ("直前", turns[max(0, i - 2) : i]),
                    ("直後", turns[i + 1 : i + 2]),
                )
                for t in ts
            )
            head += f"[{k}] {turns[i].speaker}\n  原文: {turns[i].text}\n"
            for new in ("A", "B"):
                a, b = (plans[k][1], done[k].ja) if new == "A" else (done[k].ja, plans[k][1])
                user = P.JUDGE_USER.format(brief=brief, targets=f"{head}  A: {a}\n  B: {b}")
                raw = self.ask(P.JUDGE_SYSTEM, user, P.judge_schema([k]), 0, steady=True)
                try:
                    won = any(i["better"] == new for i in json.loads(raw)["items"])
                except (ValueError, KeyError):
                    won = False  # 答えが壊れていれば、元の訳を残す
                if not won:
                    return False
            return True

        todo = sorted(good)
        return {
            k for k, ok in zip(todo, self._map(better, todo, "直した案の審査"), strict=True) if ok
        }

    # 校閲で見つけた問題と、直した案
    def _find_fixes(self, turns, done, brief, seed: int = 0) -> dict[str, tuple[str, str]]:

        def one(window: list[Turn]) -> list[dict]:
            a = turns.index(window[0])
            ids = [t.id for t in window if not done[t.id].skip]
            if not ids:
                return []

            def lines(ts: list[Turn]) -> str:
                return "\n".join(
                    f"[{t.id}] {t.speaker}\n  原文: {t.text}\n  訳: {done[t.id].ja or '(省略)'}"
                    for t in ts
                )

            def check(d: dict) -> str | None:
                d["fixes"] = [i for i in d["fixes"] if i["ja"].strip()]  # 直し方を示さない指摘
                for i in d["fixes"]:
                    i["ja"] = unify_names(
                        finish(spoken_form(i["ja"].strip())), self.names, self.people
                    )
                    if word := english_left(i["ja"]):
                        return f"{i['id']} に英単語「{word}」が残っています。読みをカタカナで書いてください"
                return None

            user = P.REVIEW_USER.format(
                brief=brief,
                context=lines(turns[max(0, a - 3) : a]) or "(ここが冒頭)",
                lookahead=lines(turns[a + len(window) :][: self.p["lookahead_turns"]])
                or "(ここで終わり)",
                targets=lines([t for t in window if t.id in ids]),
            )
            try:
                schema = P.review_schema(ids)
                return self._json(P.REVIEW_SYSTEM, user, schema, check, seed * 10)["fixes"]
            except RuntimeError as e:  # 元の訳のまま進む
                self.ctx.log(f"見直しを省略: {ids[0]}〜{ids[-1]} {e}")
                return []

        step = f"見直し(全体、{seed + 1}回目)"
        found = [i for fixes in self._map(one, self._windows(turns), step) for i in fixes]
        return {i["id"]: (i["problem"], i["ja"]) for i in found if i["ja"] != done[i["id"]].ja}

    # 訳した台本から、要点と目次を作る
    def _outline(
        self, turns: list[Turn], done: dict[str, TranslationItem], speakers: list[SpeakerStyle]
    ) -> tuple[list[Point], list[Chapter]]:
        names = {s.speaker: s.name for s in speakers}
        said = [t for t in turns if not done[t.id].skip]
        lines = [
            f"[{i}] {names.get(t.speaker) or t.speaker}: {done[t.id].ja}"
            for i, t in enumerate(said)
        ]
        parts = split_script(lines, self.p["outline_chars"])
        try:
            got = [self._outline_part(said, lines, part, len(parts) == 1) for part in parts]
            points = [x for d in got for x in d["points"]]
            if len(parts) > 1:
                points = self._pick_points(points)
        except Exception as e:  # noqa: BLE001
            self.ctx.log(f"要点と目次を省略: {e}")
            return [], []
        chapters = [x for d in got for x in d["chapters"]]
        self.ctx.log(f"要点 {len(points)} 個、目次 {len(chapters)} 個")
        return (
            [Point(text=x["text"], ids=[said[n].id for n in x["lines"]]) for x in points],
            [Chapter(id=said[x["line"]].id, title=x["title"]) for x in chapters],
        )

    def _outline_part(self, said: list[Turn], lines: list[str], part: range, whole: bool) -> dict:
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
            title=self.ctx.meta.title or "(題名なし)",
            part="" if whole else "次は、長い台本の一部です。",
            script="\n".join(lines[part.start : part.stop]),
            unit="回" if whole else "部分",
            points="5〜7" if whole else "4〜5",
            chapters=max(3, round(minutes / 6)),
        )
        d = self._json(P.OUTLINE_SYSTEM, user, P.OUTLINE_SCHEMA, check, steady=True)
        d["points"] = d["points"][: self.p["points"]]
        return d

    # 分けて作った要点から、回全体の要点を選ぶ
    def _pick_points(self, points: list[dict]) -> list[dict]:
        n = self.p["points"]
        if len(points) <= n:
            return points

        def check(d: dict) -> str | None:
            d["pick"] = sorted({i for i in d["pick"] if 0 <= i < len(points)}) or None
            return None if d["pick"] else f"番号は 0 から {len(points) - 1} の範囲で選んでください"

        user = P.PICK_USER.format(
            title=self.ctx.meta.title or "(題名なし)",
            points="\n".join(f"[{i}] {x['text']}" for i, x in enumerate(points)),
            n=n,
        )
        picked = self._json(P.OUTLINE_SYSTEM, user, P.PICK_SCHEMA, check, steady=True)["pick"]
        return [points[i] for i in picked[:n]]

    # 形と内容を確かめ、だめなら指摘を添えて聞き直す。steady なら、最初の1回は乱数を使わない
    def _json(
        self, system: str, user: str, schema: dict, check, seed: int = 0, steady: bool = False
    ) -> dict:
        note, last, before = "", None, None
        answers: list[str] = []
        for n in range(self.p["retries"] + 1):
            raw = self.ask(system, user + note, schema, seed + n, steady=steady and n == 0)
            try:
                d = json.loads(raw)
                missing = set(schema["required"]) - set(d)
                problem = f"キーが足りません: {missing}" if missing else check(d)
                last = d if not missing else last
            except ValueError as e:
                problem = f"JSON として読めません: {e}"
            if not problem:
                return d
            answers.append(raw)
            self.repairs += 1
            self.ctx.log(f"聞き直し: {problem}")
            note = f"\n\n前回の出力の問題: {problem}"
            # 同じ英単語の指摘が続いたら、そのまま使う
            minor = last is not None and "英単語" in problem
            if minor and (problem == before or n == self.p["retries"]):
                return last
            before = problem
        for n, raw in enumerate(answers, 1):
            self.ctx.log(f"使えなかった答え {n}: {' '.join(raw.split())[:MAX_LOGGED]}")
        raise BadAnswerError(f"翻訳 LLM の出力を直せませんでした: {problem}")
