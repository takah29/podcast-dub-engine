from dub_eval.reference import parse_bbc, parse_npr, spans_for_turns


def test_npr_names_and_stage_directions():
    t = """ANNOUNCER: NPR.

[COIN SPINNING]

JANE DOE: Hi, I'm Jane. [LAUGHS] And this is a test.

JOHN O'NARL, BYLINE: Hello.
Second paragraph.

DOE: (SOUNDBITE OF MUSIC) At 5:30: we leave.

[MUSIC PLAYING]
"""
    got = [(x.speaker, x.text) for x in parse_npr(t)]
    assert got == [
        ("ANNOUNCER", "NPR."),
        ("DOE", "Hi, I'm Jane. And this is a test."),
        ("O'NARL", "Hello. Second paragraph."),
        ("DOE", "At 5:30: we leave."),
    ]


def test_bbc_name_lines():
    body = "Ann\nHello. I'm Ann.\nBob\nAnd I'm Bob.\n" * 3
    t = f"menu\nTRANSCRIPT\nNote: This is not a word-for-word transcript.\n{body}Mary Major\nA clip.\nAnn\nBye.\nLatest 6 Minute English\nOther\n"
    got = parse_bbc(t)
    assert [x.speaker for x in got] == ["Ann", "Bob"] * 3 + ["Mary Major", "Ann"]
    assert got[-1].text == "Bye."


def test_spans_for_turns():
    ref = "He moved to Sun Valley. Really? Yes, um, in May of last year."
    got = spans_for_turns(["he moved to some valley", "Really?", "yes in May of last year"], ref)
    assert got == ["He moved to Sun Valley.", "Really?", "Yes, um, in May of last year."]
    # 丸ごと聞き落とした発話も、公式の本文からは消えない
    assert " ".join(spans_for_turns(["he moved", "in May"], ref)) == ref
