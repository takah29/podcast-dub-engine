from itertools import pairwise

import pytest
from dub_core.schemas import DiarSegment, Span, Turn, Word
from dub_core.stagelib.asrfix import fix_names, name_fixes, plausible_fix, spell_out_terms
from dub_core.stagelib.cer import cer, cer_with_wildcards, edit_distance, normalize_reading
from dub_core.stagelib.chunking import speech_chunks
from dub_core.stagelib.idioms import idiom_notes
from dub_core.stagelib.jatext import (
    finish,
    fix_misread,
    kanji_numbers,
    long_kana_title,
    lost_names,
    lost_numbers,
    new_doubling,
    small_fixes,
    split_sentences,
    spoken_form,
    unify_names,
)
from dub_core.stagelib.official import apply_transcript, read_transcript
from dub_core.stagelib.tempo import medians, tempo
from dub_core.stagelib.timeline import Clip, Gaps, layout, natural_pauses, utterance_spans
from dub_core.stagelib.turns import (
    TurnParams,
    answers_in_ads,
    assign_speakers,
    build_turns,
    join_split_ends,
    other_hearing,
    settle_fragments,
)


def words(script, dur=0.3, gap=0.05):
    """[("A", "Hello there."), ("B", "Yeah.")] → 話者付きの単語列。"""
    t, out = 0.0, []
    for spk, text in script:
        for w in text.split():
            out.append(Word(text=w, start=t, end=t + dur, speaker=spk))
            t += dur + gap
    return out


def test_backchannel_is_marked_and_turn_is_joined():
    ts = build_turns(words([("A", "So the thing is"), ("B", "Yeah."), ("A", "it never worked.")]))
    assert [(t.speaker, t.kind) for t in ts] == [("A", "speech"), ("B", "backchannel")]
    assert ts[0].text == "So the thing is it never worked."
    assert [t.id for t in ts] == ["u0001", "u0002"]


def test_answer_to_question_is_not_backchannel():
    ts = build_turns(words([("A", "Did it work?"), ("B", "Yeah."), ("A", "That is great news.")]))
    assert [(t.speaker, t.kind) for t in ts] == [("A", "speech"), ("B", "speech"), ("A", "speech")]


def test_short_question_is_kept():
    ts = build_turns(
        words([("A", "We lost a million"), ("B", "A million?"), ("A", "Yes a million.")])
    )
    assert all(t.kind == "speech" for t in ts) and len(ts) == 3


def test_single_word_speaker_flip_is_smoothed():
    ts = build_turns(words([("A", "I went to"), ("B", "the"), ("A", "store today.")]))
    assert len(ts) == 1 and ts[0].speaker == "A"


def test_continuing_words_under_a_backchannel_are_recovered():
    ts = build_turns(words([("A", "It's the rent."), ("B", "But then"), ("A", "I asked them.")]))
    assert [(t.speaker, t.text) for t in ts] == [("A", "It's the rent. But then I asked them.")]


def test_long_monologue_splits_at_sentence_end():
    ts = build_turns(words([("A", "one two three four. " * 20)]), TurnParams(max_turn_sec=8))
    assert len(ts) > 1 and all(t.text.endswith("four.") for t in ts)
    assert sum(len(t.words) for t in ts) == 80


def test_assign_speakers_by_overlap_then_nearest():
    diar = [DiarSegment(start=0, end=1, speaker="A"), DiarSegment(start=0.9, end=3, speaker="B")]
    ws = [
        Word(text=t, start=s, end=e) for t, s, e in [("a", 0.2, 0.5), ("b", 0.8, 1.4), ("c", 5, 6)]
    ]
    assert [w.speaker for w in assign_speakers(ws, diar)] == ["A", "B", "B"]


def test_overlapped_words_stay_with_the_continuing_speaker():
    diar = [DiarSegment(start=0, end=3, speaker="A"), DiarSegment(start=1, end=1.8, speaker="B")]
    ws = [Word(text="w", start=s, end=s + 0.35) for s in (0.5, 1.05, 1.4, 2.0)]
    assert [w.speaker for w in assign_speakers(ws, diar)] == ["A"] * 4


def test_first_word_of_reply_moves_to_the_next_speaker():
    script = [
        ("It", 0.0, 0.2, "A"),
        ("closed.", 0.2, 0.6, "A"),
        ("Oh,", 1.2, 1.4, "A"),
        ("that's", 1.42, 1.6, "B"),
        ("terrible.", 1.6, 2.0, "B"),
    ]
    ts = build_turns([Word(text=t, start=a, end=b, speaker=s) for t, a, b, s in script])
    assert [t.text for t in ts] == ["It closed.", "Oh, that's terrible."]


def test_chunks_cut_only_in_silence():
    segs = [
        Span(start=0, end=10),
        Span(start=11, end=20),
        Span(start=20.1, end=28),
        Span(start=40, end=90),
    ]
    ch = speech_chunks(segs, max_len=30)
    assert [(round(c.start, 2), round(c.end, 2)) for c in ch] == [(0, 28.2), (39.8, 90.2)]
    for c in speech_chunks(segs, max_len=12):
        assert not any(s.start < c.start < s.end or s.start < c.end < s.end for s in segs)


def test_split_sentences():
    assert split_sentences("今日は経済の話をします。よろしくお願いしますね!") == [
        "今日は経済の話をします。",
        "よろしくお願いしますね!",
    ]
    assert split_sentences("ええ。そうなんですよ、本当に。") == ["ええ。そうなんですよ、本当に。"]
    long = "物価が上がって、給料は上がらなくて、それでも家賃は払わないといけなくて、みんな困っているんです。"
    parts = split_sentences(long, max_chars=30)
    assert "".join(parts) == long and all(len(p) <= 30 for p in parts)
    assert all(p[-1] in "、。" for p in parts)
    assert all(len(p) <= 10 for p in split_sentences("あ" * 35, max_chars=10))
    assert split_sentences("") == [] and split_sentences("…") == []


def test_cer_known_values():
    assert edit_distance("kitten", "sitting") == 3
    assert cer("あいうえお", "あいうえ") == pytest.approx(0.2)
    assert cer("", "") == 0 and cer("", "あ") == 1


def test_cer_accepts_names_heard_as_english():
    # 「インディケーターです」→ "Indicator です" は正しい。余分な語や読み違いは数える
    assert cer_with_wildcards("インディケータデス", ["", "デス"], [9]) == 0
    assert cer_with_wildcards("インディケータデス", ["", "マス"], [9]) == pytest.approx(1 / 9)
    assert cer_with_wildcards("デス", ["", "デス"], [9]) > 0.5


def test_tempo_changes_only_outliers():
    usual = medians([("A", r) for r in (7, 8, 8, 8, 9)] + [("B", None)])
    assert usual == {"A": 8, "B": 8}
    assert tempo(8.8, 8, 0.13) == 1.0 and tempo(None, 8, 0.13) == 1.0
    assert tempo(16, 8, 0.13) == pytest.approx(1 / 1.4, abs=0.001)
    assert 6 * tempo(6, 8, 0.13) == pytest.approx(8 * 0.87, abs=0.01)


def test_reading_normalization_absorbs_long_vowels():
    assert normalize_reading("ケイザイ") == normalize_reading("けーざい")
    assert normalize_reading("オウサマ、") == normalize_reading("オーサマ")
    assert normalize_reading("カイ") != normalize_reading("カー")
    assert normalize_reading("マルヴィー") == normalize_reading("マルビー")


def test_layout_gaps():
    g = Gaps(speaker_change=0.3, same_speaker=0.15, sentence=0.1)
    cs = [
        Clip("u1", "A", "", 1.0),
        Clip("u1", "A", "", 2.0),
        Clip("u2", "B", "", 1.0),
        Clip("u3", "B", "", 1.0),
    ]
    placed = layout(cs, g, offset=5)
    assert [p.start for p in placed] == pytest.approx([5.0, 6.1, 8.4, 9.55])
    assert utterance_spans(placed)["u1"] == pytest.approx((5.0, 8.1))
    assert layout([], g) == []


def test_spoken_form():
    terms = {"OpenAI": "オープンエーアイ", "Open": "オープン"}
    assert spoken_form("OpenAIのCEOは", terms) == "オープンエーアイのシーイーオーは"
    assert spoken_form("$500万、約20%増") == "500万ドル、約20パーセント増"
    assert spoken_form("$1,200と£3.5") == "1,200ドルと3.5ポンド"
    assert spoken_form("国内総生産(GDP)が") == "国内総生産が"


def test_laughter_is_dropped():
    assert spoken_form("あはは、確かに。ふふっ。そうですね。") == "確かに。そうですね。"
    for keep in (
        "ははの日です。",
        "ふふくそうでした。",
        "母は、元気です。",
        "へえ、そうなんですか?",
    ):
        assert spoken_form(keep) == keep


def test_kanji_numbers():
    cases = {
        "14パーセント": "十四パーセント",
        "5年、200個": "五年、二百個",
        "1株79ドル、11株": "ひとかぶ七十九ドル、十一株",
        "3,000ドルと1万5000円": "三千ドルと一万五千円",
        "2026年": "二千二十六年",
        "10000と10005": "一万と一万五",
        "10000000": "一千万",
        "2.5倍、0.5": "二点五倍、零点五",
        "007": "〇〇七",
        "１５人": "十五人",
        "1111": "千百十一",
    }
    for src, want in cases.items():
        assert kanji_numbers(src) == want


def test_other_hearing():
    alt = words([("A", "Right."), ("B", "He moved to Sun Valley in May."), ("A", "Nice one.")])
    b = [w for w in alt if w.speaker == "B"]
    at = (b[0].start, b[-1].end)
    # 大文字・句読点だけの違いは、食い違いに数えない
    assert other_hearing("he moved to Sun Valley in May", *at, alt) is None
    # 時刻が少しずれても、隣の発話の語を巻き込まない
    off = (at[0] - 0.2, at[1] + 0.1)
    assert other_hearing("He moved to some valley in May.", *off, alt) == (
        "He moved to Sun Valley in May."
    )
    assert other_hearing("Hello.", 100.0, 101.0, alt) is None


def test_unheard_reaction_goes_to_the_next_speaker():
    ws = words([(None, "It is gone. Huh. So it is.")])
    diar = [
        DiarSegment(start=0, end=ws[2].end + 0.02, speaker="A"),
        DiarSegment(start=ws[4].start, end=ws[-1].end, speaker="B"),
    ]
    got = assign_speakers(ws, diar)
    assert [w.speaker for w in got] == ["A"] * 3 + ["B"] * 4


def test_first_word_of_a_sentence_follows_the_rest():
    ts = build_turns(words([("A", "Thanks, Nora. Thanks,"), ("B", "David. See you.")]))
    assert [(t.speaker, t.text) for t in ts] == [
        ("A", "Thanks, Nora."),
        ("B", "Thanks, David. See you."),
    ]


def test_finish():
    assert [finish(s) for s in ("そうです", "本当?", "「はい」", "それで、", "")] == [
        "そうです。",
        "本当?",
        "「はい」",
        "それで。",
        "",
    ]


def test_full_width_marks():
    q, ex = "\uff1f", "\uff01"
    text = (
        f"今週末は映画を見に行くんですか{q}私は家で過ごすつもりなんです{ex}楽しみですね、本当に。"
    )
    assert split_sentences(text, 80, 5) == [
        f"今週末は映画を見に行くんですか{q}",
        f"私は家で過ごすつもりなんです{ex}",
        "楽しみですね、本当に。",
    ]
    assert finish(f"そうですか{q}") == f"そうですか{q}"
    assert spoken_form("約20\uff05\uff08補足\uff09です") == "約20パーセントです"


def test_plausible_fix():
    assert plausible_fix("Going, Dorelen, to the movies?", "Going, Dorelon, to the movies?") == (
        "Going, Dorelon, to the movies?"
    )
    assert plausible_fix("our N P R colleagues", "our NPR colleagues") == "our NPR colleagues"
    # 言い換え、数字や題名の「訂正」、語の付け足しは認めない
    for old, new in [
        ("I saw Dune Part 3 today.", "I saw Dune Part Two today."),
        ("You are going to be a part of it.", "You are talking about it."),
        ("It is brutal.", "Ouch. It is brutal."),
        ("about 9 percent", "about 90 percent"),
    ]:
        assert plausible_fix(old, new) == old
    # 別の ASR が同じ語を聞いていれば認める
    assert plausible_fix("That is brutal.", "Ouch. That is brutal.", "ouch that is brutal") == (
        "Ouch. That is brutal."
    )
    # 1文に良い修正と悪い修正が混ざっていれば、良い方だけを採る
    assert plausible_fix("Dorelen likes Part 3.", "Dorelon likes Part Two.") == "Dorelon likes Part 3."


def test_first_person_is_neutral():
    assert (
        spoken_form("俺たちには必要ない。僕の公僕としての仕事")
        == "私たちには必要ない。私の公僕としての仕事"
    )


def test_spell_out_terms():
    assert (
        spell_out_terms("NAFTA talks during Tramble won, um")
        == "NAFTA talks during Tramble's first term, um"
    )
    assert spell_out_terms("tariffs under Tramble two") == "tariffs under Tramble's second term"
    for keep in ("after Tramble won in 2016", "under Tramble to cut taxes"):
        assert spell_out_terms(keep) == keep


def test_small_fixes():
    for old, new, want in [
        ("すり替えることには、すべきではない。", "すり替えることは、すべきではない。", 1),
        ("これら企業が署名した。", "これらの企業が署名した。", 1),
        ("それが個人の個人的な選択です。", "それが個人の選択です。", 1),
        ("トークンが必要になりました。", "トークンが必要になります。", 0),  # 時制
        ("一つ選んでいただけます。", "一つ選んでいただけますか。", 0),  # 問いかけ
        ("扱ってきた話題です。", "扱っていく話題です。", 0),
        ("ソーニー首相は、エーアイを見た。", "ソーニー氏は、AIを見た。", 0),
    ]:
        assert small_fixes(old, new) == (new if want else old)


def test_spoken_form_common_words():
    assert (
        spoken_form("YouTubeとChatGPT、ToDo")
        == "ユーチューブとチャットジーピーティー、トゥードゥー"
    )
    assert spoken_form("\uff33\uff2e\uff2cは\uff13年") == "エスエヌエルは3年"
    assert spoken_form("ハルセン・ブアンCEOは") == "ハルセン・ブアン・シーイーオーは"
    assert spoken_form("これほど嬉しいことはないわ!") == "これほど嬉しいことはない!"
    assert spoken_form("ええ、こわ!") == "ええ、こわ!"
    org = "エヌピーアール・ドット・オーアールジーまで"
    for said in ("オー・ジー", "オー・アール", "オー・アール・ジー", "オーアールジー"):
        assert spoken_form(f"エヌピーアール・ドット・{said}まで") == org
    assert spoken_form("メタのCEOは") == "メタのシーイーオーは"


def test_fix_misread():
    assert (
        fix_misread("映画を観たり、観客と初動の興行収入を")
        == "映画を見たり、観客と初動のこうぎょう収入を"
    )
    assert fix_misread("映画観に行って、価値観まで") == "映画見に行って、価値観まで"


def test_long_kana_title():
    title = "アンリライアブル・ボーイフレンド、カオティック・スーパーパワー、プルートクラッツ"
    assert long_kana_title(f"『{title}』という本")
    assert not long_kana_title("『マーケットプレイス・テック・バイツ、ウィーク・イン・レビュー』")
    assert not long_kana_title(f"{title}の各社")  # 会社名などを並べただけ


def test_spoken_form_symbols():
    dash, colon, amp = "\u2015" * 2, "\uff1a", "\uff06"
    assert spoken_form(f"タフェットの{dash}あ、バートじゃなくて{dash}話") == (
        "タフェットの、あ、バートじゃなくて、話"
    )
    assert spoken_form(f"アベンジャーズ{colon}エンドゲーム") == "アベンジャーズ、エンドゲーム"
    assert spoken_form(f"そうです{dash}。") == "そうです。"
    assert spoken_form(f"バーンズ{amp}ノーブル") == "バーンズアンドノーブル"
    assert spoken_form("終わりです)。3:30に") == "終わりです。3:30に"


def test_settle_fragments():
    def settle(*texts):
        ts = [
            Turn(id=f"u{i}", speaker="S1", text=t, words=[], start=i, end=i + 1)
            for i, t in enumerate(texts)
        ]
        settle_fragments(ts)
        return [t.text for t in ts]

    assert settle("Something else. I, ", "I said so.") == ["Something else.", "I said so."]
    assert settle("Many movies. Yeah, and", "they built it up.") == [
        "Many movies.",
        "Yeah, and they built it up.",
    ]
    keep = ["Week", "It costs 3.5 dollars", "Right? Yes.", "Well. So the other thing is"]
    assert settle(*keep) == keep


def test_join_split_ends():
    def turns(*texts):
        return [
            Turn(id=f"u{i}", speaker=f"S{i}", text=t, words=[], start=i, end=i + 0.9)
            for i, t in enumerate(texts)
        ]

    ts = turns("You are listening to Indicators of the", "Week.", "Hello.")
    assert join_split_ends(ts) == {"u1"}
    assert [t.text for t in ts] == ["You are listening to Indicators of the Week.", "", "Hello."]
    assert not join_split_ends(turns("I thought you said fusion. I,", "Right."))
    assert not join_split_ends(turns("So this is the", "That is one theory."))


def test_lost_numbers():
    en = "Dune Part 3, 4.2 on Letterboxd. $300 million, 135-million, about 9% in 2019, $1,011."
    assert not lost_numbers(en, "デューンのパート3は4.2。3億ドル、9パーセント、2019年、1,011ドル。")
    assert lost_numbers(en, "デューンは4.2。9パーセント、2019年、1011ドル。") == ["3"]
    assert not lost_numbers("F150s and COVID-19", "トラックとコロナ")
    en = "250 grand for 30 Rock at 11:30"
    assert not lost_numbers(en, "11時半に、『サーティー・ロック』に25万ドル")
    en = "Almost 70% in the 1960s, on 6 Minute English"
    assert not lost_numbers(en, "60年代には7割近く。シックス・ミニット・イングリッシュで")


def test_okonatte_is_not_itte():
    assert spoken_form("分析を行ったのは彼女で、編集はケンが行っています") == (
        "分析をおこなったのは彼女で、編集はケンがおこなっています"
    )
    for same in ("映画を観に行ったり", "彼も行った", "外へ出て行っても"):
        assert spoken_form(same) == same


def test_unify_names():
    names = [
        "メガン・ハッカーティ・ソリノ",
        "ケー・シェイプト・エコノミー",
        "グランド・セフト・オート 6",
    ]
    assert unify_names("私はメーガン・ハッカーティ・ソリノです", names) == (
        "私はメガン・ハッカーティ・ソリノです"
    )
    for same in (
        "シー・シェイプト・エコノミー",
        "グランド・セフト・オート 6",
        "ロバート・ヴァスク",
    ):
        assert unify_names(same, names) == same


def test_unify_speaker_names():
    people = ["ドゥレリン・ヴァスク", "リー・ヴァスク"]
    assert unify_names("ダレリン・ヴァスクです", [], people) == "ドゥレリン・ヴァスクです"
    assert unify_names("ドゥレロン、どう?ドゥレロン・ヴァスクさん", [], people) == (
        "ドゥレリン、どう?ドゥレリン・ヴァスクさん"
    )
    assert unify_names("ドゥレロンは", [], [*people, "ドゥレロン・ジョーンズ"]) == "ドゥレロンは"
    for same in ("ロバート・ヴァスク", "ダレリン・ター", "ジー・ヴァスク", "メイリー・ヴァスク"):
        assert unify_names(same, [], people) == same


def test_new_doubling():
    assert new_doubling("これがうまくいくんです", "これがうまくくいったんです") == "くく"
    assert not new_doubling("話を締めくくる", "お話を締めくくる")
    assert not new_doubling("はい", "ええ、そのままここに")


def test_lost_names():
    old = "編集はカーラ・トンヴァネルです"
    assert lost_names(old, "編集はキンキン・トンヴァネルです") == {"カーラ・トンヴァネル"}
    assert not lost_names(old, "エディターはカーラ・トンヴァネルでした")


def _words(text: str) -> list[Word]:
    return [Word(text=t, start=i * 0.4, end=i * 0.4 + 0.3) for i, t in enumerate(text.split())]


def test_transcript_fixes_names_and_keeps_ads():
    heard = _words(
        "This episode is brought to you by Acme. I'm, uh, Dorelon Vask. Edited by Kinkin Vannel."
    )
    said = "I'm Dorelin Vask. Edited by Kara Tonvannel."
    out, match = apply_transcript(heard, said)
    text = " ".join(w.text for w in out)
    assert text == "This episode is brought to you by Acme. " + said
    assert match > 0.5
    assert out[-1].end == heard[-1].end
    assert all(a.start <= b.start for a, b in pairwise(out))


def test_transcript_ignores_text_that_was_not_spoken():
    heard = _words("Hello and welcome to the show.")
    menu = "Home Latest Podcasts Search Level Easy Medium Hard Topics "
    out, _ = apply_transcript(heard, menu + "Hello and welcome to the show.")
    assert " ".join(w.text for w in out) == "Hello and welcome to the show."


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("a.txt", "ORIN TA: Hi there.\n[MUSIC PLAYING]\nVASK: Good day--\nTA: Bye. VASK: Yes."),
        ("a.vtt", "WEBVTT\n\n00:01.000 --> 00:02.000\n<v Orin>Hi there.\n\n"
         "00:02.000 --> 00:03.000\nGood day\n\n00:03.000 --> 00:04.000\nBye. Yes.\n"),
        ("a.srt", "1\n00:00:01,000 --> 00:00:02,000\nTA: Hi there.\n\n"
         "2\n00:00:02,000 --> 00:00:03,000\nGood day Bye. Yes.\n"),
        ("a.json", '{"segments":[{"speaker":"TA","body":"Hi there."},{"body":"Good day Bye. Yes."}]}'),
    ],
)  # fmt: skip
def test_read_transcript_formats(tmp_path, name, body):
    (tmp_path / name).write_text(body, "utf-8")
    assert read_transcript(tmp_path / name) == "Hi there. Good day Bye. Yes."


def test_misheard_names_are_fixed():
    text = (
        "I'm Dorelon Vask. TV legend Mike Shorn said so. Kicking Vannel edits. Mike Shelden agrees."
    )
    names = ["Dorelin Vask", "Mike Schorn", "Kara Tonvannel", "World Bank"]
    fixes = name_fixes(text, names, {"Kicking Vannel": "Kara Tonvannel", "Mike": "Dorelin"})
    assert fix_names(text, fixes) == (
        "I'm Dorelin Vask. TV legend Mike Schorn said so. Kara Tonvannel edits. Mike Shelden agrees."
    )


def test_different_people_are_not_merged():
    names = ["Jane Smith", "James Smith"]
    assert name_fixes("Jane Smith met James Smith and Joan Belez.", names, {}) == {}
    assert name_fixes("I'm Orin. And Tuffet?", ["Orin Ta", "Harlan Tuffet"], {}) == {}
    assert (
        name_fixes(
            "Agentic Cyber Shopping Week",
            [],
            {"Agentic Cyber Shopping Week": "Agentic Cyber Monday"},
        )
        == {}
    )
    heard = {"Krista Fennholt's": "Chrystia Fennholt"}
    assert (
        fix_names("Krista Fennholt's book", name_fixes("Krista Fennholt's book", [], heard))
        == "Chrystia Fennholt's book"
    )
    assert name_fixes("The Grand Theft Auto 6 day", names, {"Auto 6": "Auto 5"}) == {}


def test_pauses_follow_the_original():
    spans = [("a", 0, 2), ("b", 2.4, 5), ("c", 4.9, 6), ("ad", 6, 30), ("d", 30, 31), ("e", 40, 41)]
    got = natural_pauses(spans, {"a", "b", "c", "d", "e"}, 0.15, 0.9)
    assert got == pytest.approx({"b": 0.4, "c": 0.15, "d": 0.9, "e": 0.9})
    clips = [Clip("a", "S1", "1", 1), Clip("a", "S1", "2", 1), Clip("b", "S2", "3", 1)]
    placed = layout(clips, Gaps(), pauses=got)
    assert [p.start for p in placed] == pytest.approx([0, 1.15, 2.55])


def test_idiom_notes():
    assert "大ウケ" in idiom_notes("They all get on the show and they destroy. And")[0]
    assert "別れた" in idiom_notes("my wife and I at the time weren't married yet")[0]
    assert "超える" in idiom_notes("It cost north of $5 million")[0]
    assert "むしろ" in idiom_notes("If anything, it's worse")[0]
    assert "足りない" in idiom_notes("I can't stress this enough.")[0]
    for plain in (
        "Storms destroy houses.",
        "north of Boston",
        "all but one",
        "I like my lines",
        "Call me if anything happens.",
        "We couldn't raise enough money.",
        "You can't do anything but wait.",
        "for good, honest people",
    ):
        assert idiom_notes(plain) == []


def test_answers_in_ads():
    sents = [
        ("A", "Hooper, what's the better question?"),
        ("B", "How can I give to NPR?"),
        ("A", "Consider donating shares."),
        ("B", "Thanks."),
        ("A", "Is it worth it?"),
        ("X", "This message comes from Wise."),
        ("B", "Yes."),
    ]
    assert answers_in_ads(sents, {1, 2, 5}) == {1, 2}
    assert (
        answers_in_ads([("A", "Why?"), ("B", "Our sponsor is Wise."), ("B", "So.")], {1}) == set()
    )


def test_subtitles():
    from dub_core.schemas import Transcript, TranscriptItem
    from dub_core.stagelib.subtitles import bilingual_text, sentence_cues, srt_time, to_srt

    assert srt_time(3725.0456) == "01:02:05,046"
    cues = sentence_cues(
        [
            ("u1", "ボブ", 0.0, 1.5, "こんにちは。"),
            ("u1", "ボブ", 1.65, 3.0, "元気?"),
            ("u2", "アン", 3.3, 4.0, "元気。"),
            ("u3", "アン", 4.2, 5.0, "あなたは?"),  # 同じ人が続けるなら名前は付けない
        ]
    )
    assert [c.text for c in cues] == ["(ボブ)こんにちは。", "元気?", "(アン)元気。", "あなたは?"]
    assert to_srt(cues[:2]) == (
        "1\n00:00:00,000 --> 00:00:01,500\n(ボブ)こんにちは。\n\n"
        "2\n00:00:01,650 --> 00:00:03,000\n元気?\n"
    )

    def item(i, **kw):
        base = {"id": i, "speaker": "S1", "start": 0, "end": 1, "en": "Hi.", "ja": ""}
        return TranscriptItem(**{**base, **kw})

    tr = Transcript(
        engine_version="0",
        title="Ep",
        duration=70,
        items=[
            item("u1", speaker_name="ボブ", ja="やあ。", ja_start=65.2),
            item("u2", en="Mm-hmm.", skip=True, reason="backchannel"),
            item("u3", speaker="S2", en="Buy socks.", skip=True, reason="ad"),
        ],
    )
    assert bilingual_text(tr) == (
        "Ep\n\n[01:05] ボブ\nやあ。\nHi.\n\n[--:--] S2(広告のため読み上げていません)\nBuy socks.\n"
    )
