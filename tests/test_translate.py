import importlib
import json
import re
import sys
from types import SimpleNamespace

import pytest
from dub_core.schemas import Meta, SpeakerStyle, TranslationItem, Turn


@pytest.fixture
def tr(monkeypatch):
    """翻訳ステージの部品。環境に無いパッケージは、空のものに置き換える"""
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=None))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=None))
    parts = ("ads", "brief", "common", "llm", "outline", "polish", "prompts", "review")
    mods = {x: importlib.import_module(f"translate_adapters._{x}") for x in parts}
    return SimpleNamespace(**mods, plamo=importlib.import_module("translate_adapters.plamo"))


class Ctx:
    def __init__(self):
        self.lines = []
        self.meta = Meta()

    def log(self, msg):
        self.lines.append(msg)


def answer(*pairs):
    items = [{"id": i, "ja": ja, "skip": False, "reason": ""} for i, ja in pairs]
    return json.dumps({"items": items}, ensure_ascii=False)


def run(tr, reply, drafts, n=3):
    """reply(渡された発話の id) が答えを決める。(訳, adapter, 渡した id の履歴)"""
    asked = []

    class Fake(tr.common.TranslateAdapter):
        DEFAULTS = tr.common.COMMON_DEFAULTS

        def start(self, ctx):
            return "fake"

        def ask(self, system, user, schema, seed, steady=False):
            ids = schema["properties"]["items"]["items"]["properties"]["id"]["enum"]
            asked.append(ids)
            return reply(ids)

    a = Fake({})
    a.ctx = Ctx()
    turns = [
        Turn(id=f"u{i}", speaker="S1", start=i, end=i + 1, text=f"Line {'abc'[i]}.", words=[])
        for i in range(n)
    ]
    brief = tr.brief.Brief(terms={"HBM": "エイチビーエム"})
    return tr.polish.translate_turns(a, turns, brief, drafts), a, asked


def test_good_answers_are_asked_once(tr):
    done, a, asked = run(tr, lambda ids: answer(*[(i, "はい。") for i in ids]), {})
    assert asked == [["u0", "u1"], ["u2"]]
    assert list(done) == ["u0", "u1", "u2"] and a.unpolished == a.repairs == 0


def test_mismatched_ids_are_asked_one_by_one(tr):

    def reply(ids):
        if len(ids) == 2:
            return answer(("u0", "まとめた訳。"))
        return answer((ids[0], f"{ids[0][1]}番の訳"))

    done, a, asked = run(tr, reply, {"u0": "下訳0", "u1": "下訳1", "u2": "下訳2"})
    assert asked == [["u0", "u1"]] * 3 + [["u0"], ["u1"], ["u2"]]
    assert [done[k].ja for k in ("u0", "u1", "u2")] == ["0番の訳。", "1番の訳。", "2番の訳。"]
    assert a.unpolished == 0
    assert sum("使えなかった答え" in x and "まとめた訳" in x for x in a.ctx.lines) == 3


def test_draft_is_used_when_one_utterance_still_fails(tr):
    def reply(ids):
        if "u1" in ids:
            return answer(("u1", "前半"), ("u1", "後半"))
        return answer((ids[0], "訳。"))

    done, a, _ = run(tr, reply, {"u0": "x", "u1": "HBM の話", "u2": "x"})
    assert done["u0"].ja == done["u2"].ja == "訳。"
    assert re.fullmatch(r"エイチビーエム ?の話。", done["u1"].ja)  # 用語の表記と句点は整える
    assert not done["u1"].skip and a.unpolished == 1


def test_no_draft_still_fails(tr):
    with pytest.raises(tr.llm.BadAnswerError, match="id が合いません"):
        run(tr, lambda ids: answer(), {})


def test_logged_answers_are_capped(tr):
    long = "あ" * 9000
    _, a, _ = run(tr, lambda ids: answer(("u9", long)), {f"u{i}": "下訳" for i in range(3)})
    assert max(map(len, a.ctx.lines)) < tr.llm.MAX_LOGGED + 100


def outline(tr, replies, texts, **params):
    """replies は、LLM の答えの順。(要点, 目次, adapter, 渡した文章)"""
    asked = []

    class Fake(tr.common.TranslateAdapter):
        DEFAULTS = tr.common.COMMON_DEFAULTS

        def start(self, ctx):
            return "fake"

        def ask(self, system, user, schema, seed, steady=False):
            asked.append(user)
            return json.dumps(replies[len(asked) - 1], ensure_ascii=False)

    a = Fake(params)
    a.ctx = Ctx()
    turns = [
        Turn(id=f"u{i}", speaker="S1", start=i * 60, end=i * 60 + 60, text="x", words=[])
        for i in range(len(texts))
    ]
    done = {
        t.id: TranslationItem(id=t.id, ja=x, skip=not x) for t, x in zip(turns, texts, strict=True)
    }
    points, chapters = tr.outline.make_outline(
        a, turns, done, [SpeakerStyle(speaker="S1", name="ヴァオ")]
    )
    return points, chapters, a, asked


def part(points, chapters):
    return {
        "points": [{"text": t, "lines": n} for t, n in points],
        "chapters": [{"line": n, "title": t} for n, t in chapters],
    }


def test_outline_points_to_turns_that_are_read(tr):
    reply = part(
        [("素数の話。 [1, 0]", [1, 0]), ("ヴァオの考え。[0-1]", [1])],
        [(1, "後半"), (0, "前半"), (1, "重なり")],
    )
    points, chapters, _, asked = outline(tr, [reply], ["あ", "", "い"])
    assert "[0] ヴァオ: あ\n[1] ヴァオ: い\n" in asked[0]
    assert [(p.text, p.ids) for p in points] == [
        ("素数の話。", ["u0", "u2"]),
        ("ヴァオの考え。", ["u2"]),
    ]
    assert [(c.id, c.title) for c in chapters] == [("u0", "前半"), ("u2", "後半")]


def test_outline_of_a_long_script_is_made_in_parts(tr):
    replies = [
        part([("A", [0]), ("B", [1])], [(0, "一")]),
        part([("C", [2]), ("D", [3])], [(2, "二")]),
        {"pick": [3, 0, 9]},
    ]
    points, chapters, _, asked = outline(tr, replies, ["あ" * 40] * 4, outline_chars=100, points=2)
    assert len(asked) == 3 and "[2]" not in asked[0]
    assert [p.text for p in points] == ["A", "D"]
    assert [c.id for c in chapters] == ["u0", "u2"]


def test_outline_failure_does_not_stop_the_episode(tr):
    bad = part([("A", [5])], [(0, "一")])  # 台本に無い行
    points, chapters, a, asked = outline(tr, [bad] * 3, ["あ"])
    assert points == chapters == [] and len(asked) == 3
    assert any("要点と目次を省略" in x for x in a.ctx.lines)


def test_names_are_read_from_the_spelling_alone(tr):
    kana = {
        "Orlun Teskra": "オルーン・テスクラ",
        "Orlun": "オルン",
        "Halsen": "ハルセン",
        "Jane Qwyx": "Jane Qwyx",
        "Torence Vao": "トレンス・ヴァオ",
    }
    a = tr.plamo.AdapterImpl({})
    a.ctx = Ctx()
    a._complete = lambda url, prompt: next(ja for en, ja in kana.items() if f">{en}<" in prompt)
    brief = tr.brief.Brief(
        english={"S1": "Orlun Teskra", "S2": "Jane Qwyx"},
        persons=["Orlun", "Halsen", "Torence Vao"],
    )
    # 名だけのものは、姓名の表記から取る。姓名が無ければ決めない
    assert a._katakana("", brief) == {
        "Orlun Teskra": "オルーン・テスクラ",
        "Orlun": "オルーン",
        "Torence Vao": "トレンス・ヴァオ",
    }


def test_rename_changes_speakers_and_terms(tr):
    brief = tr.brief.Brief(
        speakers=[
            SpeakerStyle(speaker="S1", name="オルアン・テスクラ"),
            SpeakerStyle(speaker="S2", name="クウィックス"),
        ],
        terms={"Orlun": "オルアン", "Teskra's theorem": "定理"},
        english={"S1": "Orlun Teskra", "S2": "Jane Qwyx"},
    )
    brief.rename({"Orlun Teskra": "オルーン・テスクラ", "Orlun": "オルーン", "AI": "x"})
    assert [s.name for s in brief.speakers] == ["オルーン・テスクラ", "クウィックス"]
    assert brief.terms == {
        "Orlun": "オルーン",
        "Teskra's theorem": "定理",
        "Orlun Teskra": "オルーン・テスクラ",
    }


def test_brief_tidies_names_and_symbols(tr):
    brief = tr.brief.Brief(
        speakers=[
            SpeakerStyle(speaker="S1", name="メガン・ハッカーティ", role="司会", tone="丁寧に。")
        ],
        terms={"HBM": "エイチビーエム"},
    )
    assert brief.tidy(" メーガン・ハッカーティです ") == "メガン・ハッカーティです。"
    assert brief.tidy("") == ""
    text = brief.text(Meta(show="番組", title="回"))
    assert "番組 回" in text and "- S1: メガン・ハッカーティ、司会。" in text
    assert text.endswith("- HBM → エイチビーエム")


def test_a_role_is_not_a_name(tr, tmp_path):
    a = type("Fake", (tr.common.TranslateAdapter,), {"start": None, "ask": None})({})
    a.ctx = Ctx()
    a.ctx.show_dir = tmp_path
    a.p = {"script_chars": 1000}
    who = {"role": "司会", "tone": ""}
    a.ask_json = lambda *_: {
        "speakers": [
            {"speaker": "S1", "name": "司会者", "en": "", **who},
            {"speaker": "S2", "name": "サラ・ヴオ", "en": "Sarah Vuo", **who},
        ],
        "terms": [{"en": "Sarah Vuo", "ja": "サラ・ヴオ", "person": True, "heard": []}],
    }
    turns = [
        Turn(id=f"u{i}", speaker=f"S{i}", start=i, end=i + 1, text="Hi.", words=[]) for i in (1, 2)
    ]
    brief = tr.brief.make_brief(a, turns)
    assert [s.name for s in brief.speakers] == ["", "サラ・ヴオ"]
    assert brief.english == {"S2": "Sarah Vuo"} and brief.persons == ["Sarah Vuo"]


def reviewed(tr, texts, passes, wins):
    """passes: 見直しの回ごとの案(発話の id → 訳)。wins に入れた案だけが、審査で選ばれる"""
    judged = []

    class Fake(tr.common.TranslateAdapter):
        DEFAULTS = tr.common.COMMON_DEFAULTS

        def start(self, ctx):
            return "fake"

        def ask(self, system, user, schema, seed, steady=False):
            if system == tr.prompts.JUDGE_SYSTEM:
                a, b = re.search(r"  A: (.*)\n  B: (.*)", user).groups()
                k = schema["properties"]["items"]["items"]["properties"]["id"]["enum"][0]
                judged.append((k, a, b))
                better = "A" if a in wins else "B" if b in wins else "same"
                return json.dumps({"items": [{"id": k, "why": "", "better": better}]})
            ids = schema["properties"]["fixes"]["items"]["properties"]["id"]["enum"]
            fixes = passes[seed // 10]
            return json.dumps(
                {"fixes": [{"id": k, "problem": "p", "ja": fixes[k]} for k in ids if k in fixes]}
            )

    a = Fake({"review_passes": len(passes)})
    a.ctx = Ctx()
    turns = [
        Turn(id=k, speaker="S1", start=i, end=i + 1, text="x", words=[])
        for i, k in enumerate(texts)
    ]
    done = {k: TranslationItem(id=k, ja=ja) for k, ja in texts.items()}
    n = tr.review.review(a, turns, done, tr.brief.Brief())
    return n, {k: i.ja for k, i in done.items()}, judged


def test_review_takes_only_plans_that_win_in_both_orders(tr):
    texts = {"u0": "赤い。", "u1": "青い。"}
    passes = [{"u0": "赤だ。", "u1": "青だ。"}]
    n, done, judged = reviewed(tr, texts, passes, {"赤だ。"})
    assert n == 1 and done == {"u0": "赤だ。", "u1": "青い。"}
    assert judged == [
        ("u0", "赤だ。", "赤い。"),
        ("u0", "赤い。", "赤だ。"),
        ("u1", "青だ。", "青い。"),
    ]


def test_review_does_not_judge_the_same_plan_twice(tr):
    texts = {"u0": "赤い。", "u1": "青い。"}
    passes = [{"u0": "赤だ。", "u1": "青だ。"}, {"u0": "朱だ。", "u1": "青だ。"}]
    n, done, judged = reviewed(tr, texts, passes, {"赤だ。", "朱だ。"})
    assert n == 1 and done["u0"] == "赤だ。"
    assert [k for k, *_ in judged] == ["u0", "u0", "u1"]


@pytest.mark.parametrize("plan", ["人になった。", "3人。ケンが来た。", "3人、ケン・リーがが来た。"])
def test_broken_plans_are_not_judged(tr, plan):
    n, _, judged = reviewed(tr, {"u0": "3人、ケン・リーが来た。"}, [{"u0": plan}], {plan})
    assert n == 0 and not judged


def test_proofread_keeps_the_text_when_the_answer_is_broken(tr):
    class Fake(tr.common.TranslateAdapter):
        DEFAULTS = tr.common.COMMON_DEFAULTS

        def start(self, ctx):
            return "fake"

        def ask(self, system, user, schema, seed, steady=False):
            return '{"text": "はるかに安く済みます。"}' if "はるかに" in user else "{"

    a = Fake({})
    a.ctx = Ctx()
    texts = {"u0": "はるかに安くを済みます。", "u1": "そのまま。"}
    done = {k: TranslationItem(id=k, ja=ja) for k, ja in texts.items()}
    done["u2"] = TranslationItem(id="u2", skip=True)
    tr.review.proofread(a, done)
    assert done["u0"].ja == "はるかに安く済みます。"
    assert done["u1"].ja == "そのまま。" and done["u2"].skip


def test_long_script_is_read_in_parts(tr, tmp_path):
    base = tr.common.TranslateAdapter
    cls = type("T", (base,), {k: lambda *a, **k: None for k in base.__abstractmethods__})
    a = cls.__new__(cls)
    a.p, a.ctx = {**tr.common.COMMON_DEFAULTS, "script_chars": 1000}, Ctx()
    a.ctx.show_dir = tmp_path
    turns = [
        Turn(
            id=f"u{i}",
            speaker=f"S{i % 2 + 1}",
            start=i,
            end=i + 1,
            text=f"Line {i}. Same.",
            words=[],
        )
        for i in range(120)
    ]
    turns[60].text = "I bought a mattress. It was nice."
    turns[100].text = "Buy a mattress. Now back to us."
    asked: list[str] = []

    def answer(system, user, schema, check, seed=0, **_k):
        asked.append(user)
        if schema is tr.prompts.ADS_SCHEMA:
            rows = [r for r in user.splitlines() if "mattress" in r]
            ads = [{"first": int(r.split()[0]), "last": int(r.split()[0])} for r in rows]
            d = {"ads": [{**x, "what": "寝具"} for x in ads]}
            assert check(d) is None
            return d
        if schema is tr.prompts.AD_CHECK_SCHEMA:
            body = user.split("調べる部分:")[1].split("直後:")[0]
            return {"why": "", "kind": "main" if "I bought" in body else "ad"}
        last = "Line 119" in user  # S2 の名前は、最後の部分で初めて分かる
        return {
            "speakers": [
                {
                    "speaker": "S1",
                    "name": "後の名" if last else "先の名",
                    "en": "A",
                    "role": "司会",
                },
                {
                    "speaker": "S2",
                    "name": "ゲスト" if last else "",
                    "en": "B" if last else "",
                    "role": "",
                },
            ],
            "terms": [{"en": "AI", "ja": "エーアイ", "person": False, "heard": []}],
        }

    a.ask_json = answer
    assert tr.ads.cut_ads(a, turns) == (["寝具"], {"u100": ["Buy a mattress."]})
    assert turns[100].text == "Now back to us." and turns[99].text == "Line 99. Same."
    assert turns[60].text == "I bought a mattress. It was nice."  # 確かめで本編と分かり、残る
    ads = len(asked)
    checks = [x for x in asked if "調べる部分:" in x]
    assert len(checks) == 2 * a.p["ad_checks"] and ads - len(checks) > 1
    assert "Line 99." in checks[-1] and "Line 101." in checks[-1]
    brief = tr.brief.make_brief(a, turns)
    briefs = asked[ads:]
    assert len(briefs) > 1 and brief.terms == {"AI": "AI"}
    assert [s.name for s in brief.speakers] == ["先の名", "ゲスト"]
    assert "ここまでの話者" not in briefs[0] and "S1: 先の名" in briefs[1]
    body = "\n".join(briefs)
    assert all(body.count(f"Line {i}. ") == 1 for i in range(120) if i not in (60, 100))


def test_split_script_covers_every_line(tr):
    split = tr.llm.split_script
    assert split([], 100) == [] and split(["a" * 50], 100) == [range(1)]
    for sizes in ([10] * 95, [300, 5, 5, 5], [5, 5, 300], list(range(1, 60))):
        parts = split(["a" * n for n in sizes], 100)
        assert [i for p in parts for i in p] == list(range(len(sizes)))
        assert all(len(p) for p in parts)


def test_ads_are_translated_when_not_skipped(tr):
    asked = {}
    for skip in (True, False):
        schema = tr.prompts.translate_schema(["u0"], skip)
        reasons = schema["properties"]["items"]["items"]["properties"]["reason"]["enum"]
        asked[skip] = ("広告" in tr.prompts.translate_system(skip), "ad" in reasons)
    assert asked == {True: (True, True), False: (False, False)}


def test_only_fillers_can_be_skipped(tr):
    def reply(ids):
        d = json.loads(answer(*[(i, "訳。") for i in ids]))
        if len(asked) == 0:
            d["items"][0] |= {"ja": "", "skip": True, "reason": "filler"}
        asked.append(ids)
        return json.dumps(d)

    asked = []
    done, a, _ = run(tr, reply, {})
    assert not done["u0"].skip and a.repairs == 1
