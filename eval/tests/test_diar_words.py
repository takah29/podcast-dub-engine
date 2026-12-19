from dub_core.schemas import Word
from dub_eval.diar import label_words, reference_segments, word_speaker_errors
from dub_eval.reference import Line


def _words(text, spk=None):
    return [
        Word(text=w, start=i * 0.4, end=i * 0.4 + 0.3, speaker=spk)
        for i, w in enumerate(text.split())
    ]


def test_word_speaker_errors():
    ws = _words("Hi there buy now folks I agree fully")
    truth = label_words(ws, [Line("ANN", "Hi there, folks."), Line("BOB", "I agree fully.")])
    assert [w.text for w in truth] == ["Hi", "there", "folks", "I", "agree", "fully"]
    got = [w.model_copy(update={"speaker": "S1" if i < 6 else "S2"}) for i, w in enumerate(ws)]
    rate, bad = word_speaker_errors(truth, got)
    assert rate == 1 / 6
    assert [b[1:] for b in bad] == [("I", "BOB", "ANN")]


def test_reference_segments_skip_untranscribed_part():
    a = _words("one two three", "A")
    b = [w.model_copy(update={"start": w.start + 20, "end": w.end + 20}) for w in a]
    segs, regions = reference_segments(a + b)
    assert len(segs) == 2 and len(regions) == 2
