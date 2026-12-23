import json
import random

import pytest
from dub_core.schemas import DiarSegment, Span, Word
from dub_core.stagelib.cer import missing_numbers, reading, reading_cer
from dub_core.stagelib.jatext import apply_readings, kanji_words, missed_nouns
from dub_eval import judge
from dub_eval.diar import der
from dub_eval.scorer import rtf
from dub_eval.wer import Rules, drop_untranscribed, normalize, silence_insertions, term_recall, wer

R = Rules.load()


def seg(a, b, s):
    return DiarSegment(start=a, end=b, speaker=s)


def test_raw_wer_known_pair():
    r = wer("the cat sat on the mat", "the cat sit on mat today")
    assert (r.sub, r.dele, r.ins, r.ref_words) == (1, 1, 1, 6) and r.wer == pytest.approx(0.5)
    assert wer("", "").wer == 0 and wer("a b", "").dele == 2 and wer("", "a b").ins == 2


def test_normalized_wer_ignores_verbatim_differences():
    ref = "I think it's twenty percent of the economy."
    hyp = "Um, I I think, er, you know, it is 20% of, like, the economy"
    assert wer(ref, hyp).wer > 0.5
    assert wer(ref, hyp, R).wer == 0
    # 逆向き(正解だけにフィラーがある)でも同じ
    assert wer(hyp, ref, R).wer == 0


def test_normalized_wer_still_counts_real_errors():
    r = wer("the Fed raised rates", "the Fed braised rates, you know", R)
    assert (r.sub, r.dele, r.ins) == (1, 0, 0)
    assert r.errors.most_common(1) == [("raised → braised", 1)]


def test_repeats_collapse():
    assert normalize("the the the bank", R) == ["the", "bank"]


def test_silence_insertions():
    ws = [Word(text=t, start=s, end=s + 0.3) for t, s in [("a", 1.0), ("b", 5.0), ("c", 2.1)]]
    assert silence_insertions(ws, [Span(start=0.5, end=2.0)]) == 1


def test_term_recall():
    r, missed = term_recall(["Gerald Towell", "Nvidia", "Waymo"], "gerald towell met NVIDIA.", R)
    assert r == pytest.approx(2 / 3) and missed == ["Waymo"]


def test_der_known_values():
    ref = [seg(0, 10, "A"), seg(10, 20, "B")]
    assert der(ref, [seg(0, 10, "x"), seg(10, 20, "y")])["der"] == 0
    one = der(ref, [seg(0, 20, "x")], collar=0)
    assert one["der"] == pytest.approx(0.5) and one["confusion"] == pytest.approx(0.5)
    assert one["speaker_count_error"] == -1
    assert der(ref, [seg(0, 10, "x")], collar=0)["miss"] == pytest.approx(0.5)


def test_der_collar_is_per_side():
    ref = [seg(0, 10, "A"), seg(10, 20, "B")]
    assert der(ref, [seg(0, 10.24, "x"), seg(10.24, 20, "y")], collar=0.25)["der"] == 0
    assert der(ref, [seg(0, 10.5, "x"), seg(10.5, 20, "y")], collar=0.25)["der"] > 0


def test_cer_compares_readings():
    assert reading("経済") == reading("けいざい")
    assert reading_cer("今日は三人です", "きょうはさんにんです") == 0
    assert reading_cer("今日は三人です", "今日は四人です") > 0
    assert reading_cer("エフエックスの『アダルト』", "FXのアダルト") == 0
    assert reading_cer("パークス・アンド・ナイン-ナイン", "パークス&99") == 0
    assert reading_cer("エイチビーオー・マックスから", "HBO MAXから") == 0


def test_missing_numbers():
    assert missing_numbers("30日間の無料トライアル", "3ユニット間の無料トライアル") == ["30"]
    assert missing_numbers("5年も前から", "バイネンも前から") == ["5"]
    assert missing_numbers("14パーセントの差", "124%の差") == ["14"]
    assert missing_numbers("3,000ドルと2.5倍", "3000ドルと2.5倍") == []
    assert missing_numbers("今日は3人です", "今日は三人です") == []


@pytest.mark.parametrize(
    "ref, hyp",
    [
        ("手口は1001通りもある", "手口は千一通りもある"),
        ("2兆6000億ドルもの時価総額", "2兆6千億ドルもの時価総額"),
        ("2004年のこと", "二〇〇四年のこと"),
        ("2000人", "二千人"),
        ("6万5000人", "6万5千人"),
        ("6万5000人", "六万五千人"),
        ("1万人", "一万人"),
        ("13.5パーセント", "十三点五パーセント"),
        ("3人で千葉へ", "三人で千葉へ"),  # 数字でない「千」があっても、読みで探す
    ],
)
def test_numbers_heard_in_kanji(ref, hyp):
    assert missing_numbers(ref, hyp) == []


@pytest.mark.parametrize(
    "ref, hyp, missing",
    [
        ("手口は1001通りもある", "手口は千二通りもある", ["1001"]),
        ("2兆6000億ドル", "2兆6百億ドル", ["6000"]),
        ("6万5000人", "六万人", ["65000"]),
    ],
)
def test_wrong_numbers_heard_in_kanji(ref, hyp, missing):
    assert missing_numbers(ref, hyp) == missing


def test_drop_untranscribed():
    ref = "hello i am neil let us start the show".split()
    promo = "you can find our new video version online".split()
    spoken = ref[:4] + promo + ref[4:]
    # 1つの候補だけの長い挿入は、作文なので残す
    made_up = spoken + "thank you for watching please subscribe now".split()
    kept, cut = drop_untranscribed(ref, {"a": spoken, "b": made_up, "c": ref})
    assert kept["a"] == ref and kept["c"] == ref
    assert kept["b"] == ref + made_up[len(spoken) :]
    assert cut == [" ".join(promo)]


def test_rtf():
    assert rtf(30, 600) == pytest.approx(0.05)


def test_judge_is_blind_and_maps_back():
    """候補名がプロンプトに出ず、順序を変えても点数が正しい候補に戻る。"""
    seen = set()

    def ask(prompt):
        assert "modelX" not in prompt and "modelY" not in prompt
        a_is_good = prompt.index("よい訳") < prompt.index("わるい訳")
        seen.add(a_is_good)
        g, b = dict.fromkeys(judge.CRITERIA, 5), dict.fromkeys(judge.CRITERIA, 1)
        return "```json\n" + json.dumps({"A": g if a_is_good else b, "B": b if a_is_good else g})

    rng = random.Random(0)
    outs = {"modelX": "よい訳", "modelY": "わるい訳"}
    items = [judge.judge_item("src", "", outs, ask, rng) for _ in range(20)]
    s = judge.summarize(items)
    assert seen == {True, False}
    assert s["modelX"]["mean"] == 5 and s["modelY"]["spoken"] == 1


def test_judge_rejects_broken_output():
    with pytest.raises(ValueError):
        judge.judge_item("s", "", {"m": "x"}, lambda _: "すみません", random.Random(0))


def test_missed_nouns():
    text = "彼らの仕事を奪うなんて、不公平ですからね。"
    assert missed_nouns(text, "彼らの仕事を奪うなんて公平ですからね。") == ["不公平"]
    assert missed_nouns(text, "彼らの仕事をうばうなんて不公平ですからね") == []
    # 前の語の終わりと同じ母音で始まる語は、文の読みでは頭が長音にまとまる
    for same in (
        "生態学についても同じです。",
        "これが標準的なあり方でした。",
        "配分の多くが失われた。",
    ):
        assert missed_nouns(same, same) == []


def test_kanji_words_join_unknown_compounds():
    # 辞書に無い語は1字ずつに分かれて読まれる。つなげて1語として確かめに回す
    words = dict(kanji_words("『人新世のマルタス』の著者です。"))
    assert words["人新世"] == "ヒトシンヨ"
    assert "著者" in words and "マルタス" not in words
    assert "脱成長共産主義" in dict(kanji_words("脱成長共産主義というアイデア"))
    assert kanji_words("3人で行った") == []  # 数は含めない


def test_readings_fix_check_and_speech():
    readings = {"人新世": "ヒトシンセイ"}
    said = apply_readings("人新世のマルタス", readings)
    assert said == "ひとしんせいのマルタス"
    # 書き取りに漢字で出ても、確かめた読みで比べれば合う。誤った読みは合わない
    assert reading_cer(said, apply_readings("人新世のマルタス", readings)) == 0
    assert reading_cer(said, apply_readings("ひとしんよのマルタス", readings)) > 0
