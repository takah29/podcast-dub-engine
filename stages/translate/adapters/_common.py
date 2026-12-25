"""翻訳 adapter の共通部分。LLM への問い合わせ方だけを各 adapter が実装する。"""

from __future__ import annotations

import json
import math
import re
from abc import abstractmethod
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from dub_core.fsutil import write_atomic
from dub_core.schemas import SpeakerStyle, Translation, TranslationItem, Turn, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.asrfix import fix_names, name_fixes, spell_out_terms
from dub_core.stagelib.cer import normalize_reading
from dub_core.stagelib.idioms import idiom_notes
from dub_core.stagelib.jatext import (
    changes,
    finish,
    kanji_words,
    long_kana_title,
    lost_names,
    lost_numbers,
    new_doubling,
    small_fixes,
    spoken_form,
    unify_names,
)
from dub_core.stagelib.turns import answers_in_ads, join_split_ends, settle_fragments

from . import _prompts as P

COMMON_DEFAULTS = {
    "window_turns": 2,  # 一度に訳す発話の数(6 と比べ、話し言葉の点が少し上がった)
    "window_chars": 2500,
    "context_turns": 8,  # 文脈として渡す、訳済みの発話の数
    "lookahead_turns": 2,
    "retries": 2,
    # 広告探しと下調べは台本を通して読ませる。これより長い台本(字数。1時間半ほど)は、分けて読ませる。
    # 目安は英語 3 字で 1 トークン。LLM の文脈の長さ(ctx_size)に、答えと合わせて収まるようにする
    "script_chars": 90_000,
    "short_words": 7,  # 見直しで、この語数以下の発話は、前後の会話と合っているかを1つずつ確かめる
    "ad_votes": 3,  # 広告を探す回数。半分を超えて挙がった文だけを省く(本編を省く間違いを防ぐ)
    "review_passes": 2,  # 見直しで問題を探す回数。1回では見逃しがあるので、乱数を変えて繰り返す
    "review": True,  # 訳し終えてから原文と突き合わせ、意味のずれた訳だけを直す
    # 訳文の漢字の語の、辞書の読みを LLM に確かめさせる。誤っていた語は、読み上げでかなにする
    "readings": True,
}


MAX_LOGGED = 2000  # 使えなかった LLM の答えをログに残すときの、1回分の長さの上限(字)

# 広告に入ることを伝えるだけの文。広告を省くと意味をなさないので、LLM の判断によらず省く
AD_BREAK = re.compile(
    r"\b(?:after|following) (?:the|this|a)(?: (?:short|quick|brief))? break\W*$"
    r"|^\W*(?:and )?(?:we'll|we will) be (?:right )?back\b[^,]{0,30}$",
    re.IGNORECASE,
)


def split_script(lines: list[str], limit: int) -> list[range]:
    """台本の行を、どれもおよそ limit 字までの、同じくらいの長さに分ける(行の番号の範囲)。"""
    total = sum(len(x) + 1 for x in lines)
    each = total / max(1, math.ceil(total / limit))
    out, start, size = [], 0, 0
    for i, x in enumerate(lines):
        if i > start and size + (len(x) + 1) / 2 > each:
            out.append(range(start, i))
            start, size = i, 0
        size += len(x) + 1
    return [*out, range(start, len(lines))] if lines else []


def merge_briefs(a: dict, b: dict) -> dict:
    """台本を分けて読ませた下調べを、1つにまとめる。食い違えば、先の部分(a)に合わせる。"""
    speakers = {s["speaker"]: s for s in a["speakers"]}
    for s in b["speakers"]:
        # 名前は、後の部分で初めて分かることがある
        if not speakers.get(s["speaker"], {}).get("name"):
            speakers[s["speaker"]] = s
    terms = {t["en"]: t for t in a["terms"]}
    for t in b["terms"]:
        old = terms.get(t["en"])
        terms[t["en"]] = {**old, "heard": [*old["heard"], *t["heard"]]} if old else t
    return {"speakers": list(speakers.values()), "terms": list(terms.values())}


class BadAnswerError(RuntimeError):
    """聞き直しても、LLM が使える形で答えなかった。"""


class TranslateAdapter(Adapter):
    terms: dict[str, str] = {}  # 用語と、決めた表記
    names: list[str] = []  # 表記をそろえる名前
    people: list[str] = []  # 話者の名前
    workers = 1  # 同時に問い合わせる数

    @abstractmethod
    def start(self, ctx: StageContext) -> str:
        """準備をして、モデル名を返す。"""

    def stop(self) -> None:
        """後始末。"""

    @abstractmethod
    def ask(
        self,
        system: str,
        user: str,
        schema: dict,
        seed: int,
        think: bool = False,
        steady: bool = False,
    ) -> str:
        """schema に沿った JSON の文字列を返す。think なら、考えてから答えさせる(対応するモデルだけ)。"""

    def _map(self, fn, items: list, step: str = "") -> list:
        """互いに独立した問い合わせを、同時に流す。結果は items の順。step を渡せば、進み具合を出す。"""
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
            for t in todo:
                t.text = spell_out_terms(t.text)
            todo = [t for t in todo if t.text]
            ads = self._cut_ads(todo)
            todo = [t for t in todo if t.text]
            speakers, terms = self._brief(todo)
            self.terms = terms
            self.people = [s.name for s in speakers]
            self.names = [*self.people, *terms.values()]
            done = self.translate_all(todo, speakers, terms)
            if self.p["review"]:
                self._review(todo, done, self._brief_text(speakers, terms))
                self._proofread(done)
            readings = self._readings(done) if self.p["readings"] else {}
        finally:
            self.stop()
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
        Translation(model=model, speakers=speakers, items=items, readings=readings).save(
            ctx.path("translation.json")
        )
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
            "readings": len(readings),
        }

    def model_name(self, started: str) -> str:
        return started

    def translate_all(
        self,
        todo: list[Turn],
        speakers: list[SpeakerStyle],
        terms: dict[str, str],
        drafts: dict[str, str] | None = None,
    ) -> dict[str, TranslationItem]:
        """全発話を訳す。`drafts` があれば、それを下訳として話し言葉に整える。"""
        brief = self._brief_text(speakers, terms)
        done: dict[str, TranslationItem] = {}
        for window in self._windows(todo):
            self._translate(window, todo, done, brief, drafts or {})
            self.ctx.log(f"{'仕上げ' if drafts else '訳'} {len(done)}/{len(todo)} 発話")
        return done

    def _info(self) -> str:
        m = self.ctx.meta
        rows = (("番組", m.show), ("回", m.title), ("紹介文", m.show_notes))
        return "\n".join(f"{k}: {v}" for k, v in rows if v) or "(番組情報なし)"

    # ---- 広告 ----

    def _cut_ads(self, turns: list[Turn]) -> list[str]:
        """広告の文を turns の text から取り除く。発話の一部だけが広告でも、残りは訳せる。"""
        sents: list[tuple[Turn, str]] = []
        for t in turns:
            sents += [(t, s) for s in re.findall(r".+?(?:[.?!](?=\s|$)|$)\s*", t.text)]
        cut: set[int] = set()
        what: list[str] = []
        lines = [f"{i} {t.speaker}: {s.strip()}" for i, (t, s) in enumerate(sents)]
        for part in split_script(lines, self.p["script_chars"]):
            c, w = self._find_ads(sents[part.start : part.stop])
            cut |= {part.start + i for i in c}
            what += w
        cut |= {i for i, (_, s) in enumerate(sents) if AD_BREAK.search(s.strip())}
        for t in {id(t): t for i, (t, _) in enumerate(sents) if i in cut}.values():
            t.text = "".join(s for i, (u, s) in enumerate(sents) if u is t and i not in cut).strip()
        return what

    def _find_ads(self, sents: list[tuple[Turn, str]]) -> tuple[set[int], list[str]]:
        """広告の文の番号と、何の広告か。"""
        n = len(sents)
        script = "\n".join(f"{i} {t.speaker}: {s.strip()}" for i, (t, s) in enumerate(sents))

        def check(d: dict) -> str | None:
            if any(not 0 <= a["first"] <= a["last"] < n for a in d["ads"]):
                return f"番号は 0 から {n - 1} の範囲で、first <= last にしてください"
            if sum(a["last"] - a["first"] + 1 for a in d["ads"]) > n * 0.4:
                return "範囲が広すぎます。本編を含めないでください"
            return None

        user = P.ADS_USER.format(info=self._info(), script=script)

        def find(n: int) -> list[dict]:
            return self._json(P.ADS_SYSTEM, user, P.ADS_SCHEMA, check, n * 10)["ads"]

        votes = self._map(find, list(range(self.p["ad_votes"])))
        count = Counter(
            i for v in votes for i in {i for a in v for i in range(a["first"], a["last"] + 1)}
        )
        cut = {i for i, c in count.items() if c * 2 > len(votes)}
        cut -= answers_in_ads([(t.speaker, s) for t, s in sents], cut)
        found = [a for a in max(votes, key=len) if cut & set(range(a["first"], a["last"] + 1))]
        for a in found:
            self.ctx.log(f"広告を省略: {a['what']} ({a['last'] - a['first'] + 1} 文)")
        return cut, [a["what"] for a in found]

    # ---- 下調べ ----

    def _brief(self, turns: list[Turn]) -> tuple[list[SpeakerStyle], dict[str, str]]:
        m = self.ctx.meta
        lines = [f"{t.speaker}: {t.text}" for t in turns]
        script = "\n".join(lines)
        path = self.ctx.show_dir / "dict.yaml"
        saved = self._load_dict(path)
        # 話者ごとの声は、名前で覚えている。表記が揺れると、同じ人が回によって別の声になる
        people = list(self._load_dict(self.ctx.show_dir / "voices.yaml"))
        d: dict = {"speakers": [], "terms": []}
        for part in split_script(lines, self.p["script_chars"]):
            # 分けて読ませるときは、前の部分で決めた用語と話者を伝えて、表記をそろえる
            terms = {**{t["en"]: t["ja"] for t in d["terms"]}, **saved, **m.glossary}
            known = "".join(f"- {k} → {v}\n" for k, v in terms.items())
            known = f"\n番組の辞書(正しい表記と読み):\n{known}" if known else ""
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
            d = merge_briefs(d, got)
        ids = list(dict.fromkeys(t.speaker for t in turns))
        got = {s["speaker"]: SpeakerStyle(**s) for s in d["speakers"]}
        speakers = [got.get(i) or SpeakerStyle(speaker=i) for i in ids]
        for s in speakers:
            s.name = unify_names(s.name, people)
        # 優先順: 呼び出し側の指定 > 番組の辞書(人が直したもの)> 今回 LLM が挙げたもの
        new = {
            t["en"]: t["ja"]
            for t in d["terms"]
            if t["en"] and t["ja"] and not long_kana_title(f"『{t['ja']}』")
        }
        heard = {h.strip(): t["en"] for t in d["terms"] for h in t["heard"] if h.strip()}
        fixes = name_fixes(script, [*saved, *m.glossary, *new], heard)
        for t in turns:
            t.text = fix_names(t.text, fixes)
        for was, now in fixes.items():
            self.ctx.log(f"名前の綴りを修正: {was} → {now}")
        added = {k: v for k, v in new.items() if k not in saved}
        if added:
            text = yaml.safe_dump({**saved, **added}, allow_unicode=True, sort_keys=False)
            write_atomic(path, "# 読み方辞書(英語: 読み)。手で直した内容は上書きしない\n" + text)
        return speakers, {**new, **saved, **m.glossary}

    @staticmethod
    def _load_dict(path: Path) -> dict[str, str]:
        d = yaml.safe_load(path.read_text("utf-8")) if path.exists() else None
        return {str(k): str(v) for k, v in (d or {}).items()}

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

    # ---- 翻訳 ----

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

    def _translate(self, window, turns, done, brief, drafts) -> None:
        """window の発話を訳して done に入れる。

        答えの形が合わないままなら、1発話ずつ聞き直す。それでもだめなら、その発話は下訳のまま使う。
        1か所のために、回の全体を失敗させない。
        """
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
            for i in d["items"]:  # 機械的に直せる略語・記号・句点は、聞き直さずに直す
                i["ja"] = unify_names(finish(spoken_form(i["ja"].strip())), self.names, self.people)
            if sorted(got) != sorted(ids):
                return f"id が合いません。{ids} を1つずつ出力してください"
            for i in d["items"]:
                if not i["skip"] and not i["ja"].strip():
                    return f"{i['id']} の訳が空です"
                if not i["skip"] and (m := re.search(r"[A-Za-z]{2,}", i["ja"])):
                    return f"{i['id']} に英字「{m.group()}」が残っています。読みをカタカナで書いてください"
            for i in d["items"]:
                if not i["skip"] and long_kana_title(i["ja"]):
                    return f"{i['id']} の題名が長い英字の音写です。副題は、意味を日本語に訳してください"
            for i in d["items"]:
                if not i["skip"] and (lost := lost_numbers(english[i["id"]], i["ja"])):
                    return f"{i['id']} の訳に、原文の数字 {'、'.join(lost)} がありません"
            return None

        english = {t.id: t.text for t in window}
        # 乱数を使うと、たまに外れた訳や崩れた字句が出る
        d = self._json(P.TRANSLATE_SYSTEM, user, P.translate_schema(ids), check, steady=True)
        for i in d["items"]:
            done[i["id"]] = TranslationItem(
                id=i["id"],
                ja="" if i["skip"] else i["ja"].strip(),
                skip=i["skip"],
                reason=(i["reason"] or "filler") if i["skip"] else None,
            )

    def _review(self, turns: list[Turn], done: dict[str, TranslationItem], brief: str) -> None:
        """訳を原文と突き合わせ、意味のずれた発話だけを直す。

        校閲は、正しい訳を間違いに変えることもある。直した案を元の訳と並べて別に審査させ、
        並べる順を入れ替えても案の方が良いと判断されたものだけを採用する。
        """
        tries = [self._short_fixes(turns, done, brief), self._pair_fixes(turns, done, brief)]
        tries += [self._find_fixes(turns, done, brief, n) for n in range(self.p["review_passes"])]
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
        # 直前の訳が間違っていると、短い返事の間違いも見逃される。直した所のすぐ後を、もう一度見る
        ids = [t.id for t in turns]
        near = {
            k for n, k in enumerate(ids) if k not in fixed and fixed & set(ids[max(0, n - 2) : n])
        }
        settle(self._short_fixes(turns, done, brief, near))
        self.reviewed = len(fixed)

    def _proofread(self, done: dict[str, TranslationItem]) -> None:
        """日本語として壊れた所(助詞の誤り、余分な字)を直す。内容は変えない。"""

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

    def _readings(self, done: dict[str, TranslationItem], batch: int = 40) -> dict[str, str]:
        """辞書の読みが誤っている語を LLM に挙げさせ、どちらの順に並べても選ばれた読みだけを採る。"""
        seen: dict[str, tuple[str, str]] = {}  # 語 → (辞書の読み, 使われている文)
        for i in done.values():
            if not i.skip:
                for word, read in kanji_words(i.ja):
                    seen.setdefault(word, (read, i.ja))
        words = list(seen)

        def ask(part: list[str]) -> list[dict]:
            lines = "\n".join(f"{w}\t{seen[w][0]}\t{seen[w][1]}" for w in part)

            def check(d: dict) -> str | None:
                bad = [f["word"] for f in d["fixes"] if f["word"] not in part]
                bad += [
                    f["reading"] for f in d["fixes"] if not re.fullmatch("[ァ-ヶー]+", f["reading"])
                ]
                return f"一覧に無い語か、カタカナでない読みがあります: {bad[:3]}" if bad else None

            try:
                return self._json(
                    P.READ_SYSTEM,
                    P.READ_USER.format(lines=lines),
                    P.read_schema(),
                    check,
                    steady=True,
                )["fixes"]
            except RuntimeError:
                return []

        parts = [words[n : n + batch] for n in range(0, len(words), batch)]
        plans = {
            f["word"]: f["reading"]
            for fixes in self._map(ask, parts, "読みの確認")
            for f in fixes
            if normalize_reading(f["reading"]) != normalize_reading(seen[f["word"]][0])
        }

        def agreed(word: str) -> bool:
            old, new, sentence = seen[word][0], plans[word], seen[word][1]
            for a, b, want in ((old, new, "B"), (new, old, "A")):
                user = P.READ_PICK_USER.format(word=word, sentence=sentence, a=a, b=b)
                try:
                    raw = self.ask(P.READ_SYSTEM, user, P.pick_schema(), 0, steady=True)
                    if json.loads(raw)["answer"] != want:
                        return False
                except (ValueError, KeyError):
                    return False
            return True

        todo = sorted(plans)
        out = {w: plans[w] for w, ok in zip(todo, self._map(agreed, todo), strict=True) if ok}
        for w in todo:
            mark = "読みを修正" if w in out else "読みの修正案を見送り"
            self.ctx.log(f"{mark}: {w} {seen[w][0]} → {plans[w]}")
        return out

    def _short_fixes(
        self, turns, done, brief, only: set[str] | None = None
    ) -> dict[str, tuple[str, str]]:
        """ごく短い発話(Gonna try. など)の取り違えを、前後の会話から見つけて直した案。

        まとめて見直すと、短い発話の間違いは見落とされる。1つずつ確かめ、怪しいものだけを考えさせて直す。
        """
        shown = [t for t in turns if not done[t.id].skip]

        def one(i: int) -> tuple[str, str] | None:
            t = shown[i]
            talk = "\n".join(
                f"{'→ ' if x is t else ''}{x.speaker}\n  原文: {x.text}\n  訳: {done[x.id].ja}"
                for x in shown[max(0, i - 4) : i + 3]
            )
            user = P.SHORT_USER.format(brief=brief, talk=talk)
            old = done[t.id].ja
            quick = [self._ask_short(user, old, seed) for seed in (0, 1)]
            if not any(quick):
                return None
            ja = self._ask_short(user, old, 0, think=True)
            if ja is None:  # 考えがまとまらなかった。考える前の案を審査に回す
                ja = quick[0] or quick[1]
            return (f"{t.text} → {ja}", ja) if ja else None

        todo = [
            i
            for i, t in enumerate(shown)
            if len(t.text.split()) <= self.p["short_words"] and (only is None or t.id in only)
        ]
        got = self._map(one, todo, "見直し(短い発話)")
        return {shown[i].id: plan for i, plan in zip(todo, got, strict=True) if plan}

    def _pair_fixes(self, turns, done, brief) -> dict[str, tuple[str, str]]:
        """原文の語句と訳を1つずつ対応させて見つけた、意味の違いを直した案。

        長い発話をまとめて見直すと、並べて挙げた物の組み違いや、論理の逆転が見落とされる。
        """
        shown = [t for t in turns if not done[t.id].skip]

        def one(i: int) -> tuple[str, str] | None:
            t = shown[i]
            before = shown[max(0, i - 2) : i]
            user = P.PAIR_USER.format(
                brief=brief,
                context="\n".join(f"{x.speaker}: {done[x.id].ja}" for x in before)
                or "(ここが冒頭)",
                speaker=t.speaker,
                en=t.text + self._idiom_note(t),
                ja=done[t.id].ja,
            )
            try:
                r = json.loads(self.ask(P.PAIR_SYSTEM, user, P.pair_schema(), seed=0))
                diffs = [f"{p['en']} → {p['diff']}" for p in r["pairs"] if p["diff"].strip()]
                ja = unify_names(finish(spoken_form(r["fixed"].strip())), self.names, self.people)
            except (ValueError, KeyError):
                return None
            if diffs and ja and ja != done[t.id].ja and not re.search(r"[A-Za-z]{2,}", ja):
                return " / ".join(diffs), ja
            return None

        todo = [i for i, t in enumerate(shown) if len(t.text.split()) > self.p["short_words"]]
        got = self._map(one, todo, "見直し(語句)")
        return {shown[i].id: plan for i, plan in zip(todo, got, strict=True) if plan}

    def _ask_short(self, user: str, old: str, seed: int, think: bool = False) -> str | None:
        """短い発話を直した案。今の訳で良ければ空、答えが壊れていれば None。"""
        try:
            r = json.loads(self.ask(P.SHORT_SYSTEM, user, P.short_schema(), seed, think))
            ja = re.sub(r"[(（][^)）]*[)）]", "", r["ja"]).strip()
        except (ValueError, KeyError):
            return None
        if "\n" in ja:  # 前後の人の発話まで書いている
            return None
        ja = unify_names(finish(spoken_form(ja)), self.names, self.people)
        return "" if r["ok"] or ja == old or re.search(r"[A-Za-z]{2,}", ja) else ja

    def _judge(self, turns, done, plans: dict[str, tuple[str, str]], brief: str) -> set[str]:
        """元の訳と直した案を比べ、どちらの順に並べても案が選ばれた発話の id を返す。"""
        numbers = {k: set(re.findall(r"\d+", done[k].ja)) for k in plans}
        good = {
            k
            for k, (_, ja) in plans.items()
            if numbers[k] <= set(re.findall(r"\d+", ja))
            and "\n" not in ja  # 訳は1行。前後の発話まで書いた案は使わない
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
                # 考えさせても正しさは変わらず、時間が8倍かかる
                raw = self.ask(P.JUDGE_SYSTEM, user, P.judge_schema([k]), 0, steady=True)
                try:
                    won = any(i["better"] == new for i in json.loads(raw)["items"])
                except (ValueError, KeyError):
                    won = False  # 答えが壊れている。迷うなら元の訳を残す
                if not won:
                    return False
            return True

        todo = sorted(good)
        return {
            k for k, ok in zip(todo, self._map(better, todo, "直した案の審査"), strict=True) if ok
        }

    def _find_fixes(self, turns, done, brief, seed: int = 0) -> dict[str, tuple[str, str]]:
        """校閲で見つけた問題と、直した案。"""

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
                    if m := re.search(r"[A-Za-z]{2,}", i["ja"]):
                        return f"{i['id']} に英字「{m.group()}」が残っています。読みをカタカナで書いてください"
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
            except RuntimeError as e:  # 見直しは補助なので、できなければ元の訳のまま進む
                self.ctx.log(f"見直しを省略: {ids[0]}〜{ids[-1]} {e}")
                return []

        step = f"見直し(全体、{seed + 1}回目)"
        found = [i for fixes in self._map(one, self._windows(turns), step) for i in fixes]
        return {i["id"]: (i["problem"], i["ja"]) for i in found if i["ja"] != done[i["id"]].ja}

    def _json(
        self, system: str, user: str, schema: dict, check, seed: int = 0, steady: bool = False
    ) -> dict:
        """形と内容を確かめ、だめなら指摘を添えて聞き直す。steady なら、最初の1回は乱数を使わない。"""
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
            # 英字や数字の指摘は、意図した言い換えのこともある。同じ指摘が続いたら先へ進む
            minor = last is not None and ("英字" in problem or "原文の数字" in problem)
            if minor and (problem == before or n == self.p["retries"]):
                return last
            before = problem
        for n, raw in enumerate(answers, 1):  # 後で原因を調べられるように残す
            self.ctx.log(f"使えなかった答え {n}: {' '.join(raw.split())[:MAX_LOGGED]}")
        raise BadAnswerError(f"翻訳 LLM の出力を直せませんでした: {problem}")
