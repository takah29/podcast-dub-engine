"""翻訳ステージで、LLM が使える形で答えないときの動き。LLM は、決めた答えを返す偽物に替える。"""

import importlib
import json
import re
import sys
from pathlib import Path

import pytest
from dub_core.schemas import Meta, Turn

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

        def ask(self, system, user, schema, seed, think=False, steady=False):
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
