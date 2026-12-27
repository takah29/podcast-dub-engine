"""翻訳ステージで、LLM が使える形で答えないときの動き。LLM は、決めた答えを返す偽物に替える。"""

import importlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from dub_core.schemas import Meta, SpeakerStyle, Turn

STAGE = Path(__file__).resolve().parent.parent / "stages" / "translate"


@pytest.fixture
def common(monkeypatch):
    monkeypatch.syspath_prepend(str(STAGE))
    yield importlib.import_module("adapters._common")
    for name in [m for m in sys.modules if m.split(".")[0] == "adapters"]:
        del sys.modules[name]


class Ctx:
    def __init__(self):
        self.lines = []
        self.meta = Meta()

    def log(self, msg):
        self.lines.append(msg)


def answer(*pairs):
    items = [{"id": i, "ja": ja, "skip": False, "reason": ""} for i, ja in pairs]
    return json.dumps({"items": items}, ensure_ascii=False)


def run(common, reply, drafts, n=3):
    """reply(渡された発話の id) が答えを決める。(訳, adapter, 渡した id の履歴)"""
    asked = []

    class Fake(common.TranslateAdapter):
        DEFAULTS = common.COMMON_DEFAULTS

        def start(self, ctx):
            return "fake"

        def ask(self, system, user, schema, seed, steady=False):
            ids = schema["properties"]["items"]["items"]["properties"]["id"]["enum"]
            asked.append(ids)
            return reply(ids)

    a = Fake({})
    a.ctx, a.repairs, a.unpolished = Ctx(), 0, 0
    a.terms = {"HBM": "エイチビーエム"}
    turns = [
        Turn(id=f"u{i}", speaker="S1", start=i, end=i + 1, text=f"Line {'abc'[i]}.", words=[])
        for i in range(n)
    ]
    return a.translate_all(turns, [], {}, drafts), a, asked


def test_good_answers_are_asked_once(common):
    done, a, asked = run(common, lambda ids: answer(*[(i, "はい。") for i in ids]), {})
    assert asked == [["u0", "u1"], ["u2"]]
    assert list(done) == ["u0", "u1", "u2"] and a.unpolished == a.repairs == 0


def test_mismatched_ids_are_asked_one_by_one(common):
    """2発話をまとめて渡すと番号が合わないときは、1つずつ聞く。発話の数と番号は変わらない。"""

    def reply(ids):
        if len(ids) == 2:
            return answer(("u0", "まとめた訳。"))
        return answer((ids[0], f"{ids[0][1]}番の訳"))

    done, a, asked = run(common, reply, {"u0": "下訳0", "u1": "下訳1", "u2": "下訳2"})
    assert asked == [["u0", "u1"]] * 3 + [["u0"], ["u1"], ["u2"]]
    assert [done[k].ja for k in ("u0", "u1", "u2")] == ["0番の訳。", "1番の訳。", "2番の訳。"]
    assert a.unpolished == 0
    assert sum("使えなかった答え" in x and "まとめた訳" in x for x in a.ctx.lines) == 3


def test_draft_is_used_when_one_utterance_still_fails(common):
    def reply(ids):
        if "u1" in ids:
            return answer(("u1", "前半"), ("u1", "後半"))
        return answer((ids[0], "訳。"))

    done, a, _ = run(common, reply, {"u0": "x", "u1": "HBM の話", "u2": "x"})
    assert done["u0"].ja == done["u2"].ja == "訳。"
    assert re.fullmatch(r"エイチビーエム ?の話。", done["u1"].ja)  # 用語の表記と句点は整える
    assert not done["u1"].skip and a.unpolished == 1


def test_no_draft_still_fails(common):
    """下訳を作らない adapter では、訳の抜けた回を作らずに失敗させる。"""
    with pytest.raises(common.BadAnswerError, match="id が合いません"):
        run(common, lambda ids: answer(), {})


def test_logged_answers_are_capped(common):
    long = "あ" * 9000
    _, a, _ = run(common, lambda ids: answer(("u9", long)), {f"u{i}": "下訳" for i in range(3)})
    assert max(map(len, a.ctx.lines)) < common.MAX_LOGGED + 100


def outline(common, replies, texts, **params):
    """訳 texts の要点と目次を作る。replies は、LLM の答えの順。(要点, 目次, adapter, 渡した文章)"""
    asked = []

    class Fake(common.TranslateAdapter):
        DEFAULTS = common.COMMON_DEFAULTS

        def start(self, ctx):
            return "fake"

        def ask(self, system, user, schema, seed, steady=False):
            asked.append(user)
            return json.dumps(replies[len(asked) - 1], ensure_ascii=False)

    a = Fake(params)
    a.ctx, a.repairs = Ctx(), 0
    turns = [
        Turn(id=f"u{i}", speaker="S1", start=i * 60, end=i * 60 + 60, text="x", words=[])
        for i in range(len(texts))
    ]
    done = {
        t.id: common.TranslationItem(id=t.id, ja=x, skip=not x)
        for t, x in zip(turns, texts, strict=True)
    }
    points, chapters = a._outline(turns, done, [common.SpeakerStyle(speaker="S1", name="ヴァオ")])
    return points, chapters, a, asked


def part(points, chapters):
    return {
        "points": [{"text": t, "lines": n} for t, n in points],
        "chapters": [{"line": n, "title": t} for n, t in chapters],
    }


def test_outline_points_to_turns_that_are_read(common):
    """読み上げない発話は渡さない。答えの行の番号は、発話の ID に直す。"""
    reply = part(
        [("素数の話。 [1, 0]", [1, 0]), ("ヴァオの考え。[0-1]", [1])],
        [(1, "後半"), (0, "前半"), (1, "重なり")],
    )
    points, chapters, _, asked = outline(common, [reply], ["あ", "", "い"])
    assert "[0] ヴァオ: あ\n[1] ヴァオ: い\n" in asked[0]
    assert [(p.text, p.ids) for p in points] == [
        ("素数の話。", ["u0", "u2"]),
        ("ヴァオの考え。", ["u2"]),
    ]
    assert [(c.id, c.title) for c in chapters] == [("u0", "前半"), ("u2", "後半")]


def test_outline_of_a_long_script_is_made_in_parts(common):
    replies = [
        part([("A", [0]), ("B", [1])], [(0, "一")]),
        part([("C", [2]), ("D", [3])], [(2, "二")]),
        {"pick": [3, 0, 9]},
    ]
    points, chapters, _, asked = outline(
        common, replies, ["あ" * 40] * 4, outline_chars=100, points=2
    )
    assert len(asked) == 3 and "[2]" not in asked[0]
    assert [p.text for p in points] == ["A", "D"]
    assert [c.id for c in chapters] == ["u0", "u2"]


def test_outline_failure_does_not_stop_the_episode(common):
    bad = part([("A", [5])], [(0, "一")])  # 台本に無い行
    points, chapters, a, asked = outline(common, [bad] * 3, ["あ"])
    assert points == chapters == [] and len(asked) == 3
    assert any("要点と目次を省略" in x for x in a.ctx.lines)


def test_names_are_read_from_the_spelling_alone(common, monkeypatch):
    """人名は、名前だけを PLaMo に渡して決める。カタカナで返らないものは、下調べの表記のまま。"""
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=None))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=None))
    plamo = importlib.import_module("adapters.plamo")
    kana = {
        "Orlun Teskra": "オルーン・テスクラ",
        "Orlun": "オルン",
        "Halsen": "ハルセン",
        "Jane Qwyx": "Jane Qwyx",
        "Torence Vao": "トレンス・ヴァオ",
    }
    a = plamo.AdapterImpl({})
    a.ctx = Ctx()
    a.ctx.meta = Meta(glossary={"Torence Vao": "トレンス・ヴァウ"})
    a._complete = lambda url, prompt: next(ja for en, ja in kana.items() if f">{en}<" in prompt)
    speakers = [
        SpeakerStyle(speaker=s, name=n)
        for s, n in (("S1", "オルアン・テスクラ"), ("S2", "クウィックス"), ("S3", "司会"))
    ]
    terms = {
        "Orlun": "オルアン",
        "Halsen": "ハルスン",
        "Torence Vao": "トレンス・ヴァウ",
        "Teskra's theorem": "定理",
    }
    a.english = {"S1": "Orlun Teskra", "S2": "Jane Qwyx"}
    a.persons = ["Orlun", "Halsen", "Torence Vao"]
    a._rename(speakers, terms, a._katakana(""))
    assert [s.name for s in speakers] == ["オルーン・テスクラ", "クウィックス", "司会"]
    # 名だけのときは、姓名の表記から取る。姓名が分からなければ替えない。利用者の指定も替えない
    assert terms == {
        "Orlun": "オルーン",
        "Halsen": "ハルスン",
        "Orlun Teskra": "オルーン・テスクラ",
        "Torence Vao": "トレンス・ヴァウ",
        "Teskra's theorem": "定理",
    }
    assert a.people == [s.name for s in speakers] and "オルーン" in a.names


def test_a_role_is_not_a_name(common, tmp_path):
    """名前の分からない話者に「司会者」と付けても、名前にしない。"""
    a = type("Fake", (common.TranslateAdapter,), {"start": None, "ask": None})({})
    a.ctx = Ctx()
    a.ctx.show_dir = tmp_path
    a.p = {"script_chars": 1000}
    who = {"role": "司会", "tone": ""}
    a._json = lambda *_: {
        "speakers": [
            {"speaker": "S1", "name": "司会者", "en": "", **who},
            {"speaker": "S2", "name": "サラ・ヴオ", "en": "Sarah Vuo", **who},
        ],
        "terms": [{"en": "Sarah Vuo", "ja": "サラ・ヴオ", "person": True, "heard": []}],
    }
    turns = [
        Turn(id=f"u{i}", speaker=f"S{i}", start=i, end=i + 1, text="Hi.", words=[]) for i in (1, 2)
    ]
    speakers, _ = a._brief(turns)
    assert [s.name for s in speakers] == ["", "サラ・ヴオ"]
    assert a.english == {"S2": "Sarah Vuo"} and a.persons == ["Sarah Vuo"]
