import json

from dub_eval.naturalness import compare, script, tournament


def prefer(good):
    """台本に good を含む方を選ぶ判定者。"""

    def ask(prompt):
        one, two = prompt.split("台本1:")[1].split("台本2:")
        two = two.split("JSON だけ")[0]
        w = (1 if good in one else 0) + (2 if good in two else 0)
        return json.dumps({"reason": "", "winner": w % 3})

    return ask


def test_consistent_winner_and_tie():
    assert compare("s", "だよね", "である", prefer("だよね"))[0] == 1
    assert compare("s", "である", "だよね", prefer("だよね"))[0] == 0
    assert compare("s", "である", "である", prefer("だよね"))[0] == 0.5


def test_position_biased_judge_yields_ties():
    """いつも先に出た方を選ぶ判定者は、優劣の情報を持たないので全部引き分けになる。"""
    r = tournament(
        [{"source": "s", "outputs": {"x": "1", "y": "2", "z": "3"}}] * 3,
        lambda _: '{"winner": 1}',
    )
    assert set(r["win_rate"].values()) == {0.5}


def test_tournament_ranks_best_first():
    w = {"source": "s", "outputs": {"m1": "である", "m2": "だよね", "m3": "です"}}
    r = tournament([w, w], prefer("だよね"))
    assert next(iter(r["win_rate"])) == "m2" and r["win_rate"]["m2"] == 1
    assert r["games"]["m2"] == 4


def test_script_skips_untranslated():
    assert script([("A", "やあ"), ("B", ""), ("A", "うん")]) == "A: やあ\nA: うん"
