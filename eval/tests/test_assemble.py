import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from dub_core.schemas import (
    Meta,
    Qc,
    SpeakerStyle,
    StageResult,
    Transcript,
    Translation,
    TranslationItem,
    TtsSegment,
    Turn,
    Turns,
)

FILE = Path(__file__).resolve().parents[2] / "stages/assemble/adapters/concat.py"
spec = importlib.util.spec_from_file_location("concat", FILE)
concat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(concat)
SR = 44100


def tone(sec, level=0.3):
    return level * np.sin(2 * np.pi * 200 * np.arange(int(SR * sec)) / SR).astype(np.float32)


def test_edges_reach_silence():
    x = concat.smooth_edges(tone(1) + 0.1, SR)
    assert abs(x[0]) < 1e-6 and abs(x[-1]) < 1e-6
    mid = slice(SR // 4, SR // 2)
    assert np.array_equal(x[mid], (tone(1) + 0.1)[mid])


def turn(i, spk, start, end, kind="speech"):
    return Turn(id=i, speaker=spk, start=start, end=end, text=f"text {i}", words=[], kind=kind)


def test_transcript_items():
    turns = [turn("u1", "S1", 0, 1), turn("u2", "S2", 1, 2, "backchannel"), turn("u3", "S2", 2, 3)]
    tr = Translation(
        model="x",
        speakers=[SpeakerStyle(speaker="S1", name="ボブ")],
        items=[
            TranslationItem(id="u1", ja="やあ。", cut=["Buy it."]),
            TranslationItem(id="u3", ja="", skip=True, reason="ad"),
        ],
    )
    a, b, c = concat.transcript_items(turns, tr, {"u1": (0.5, 1.5)})
    assert (a.speaker_name, a.ja, a.ja_start, a.ja_end, a.cut) == (
        *("ボブ", "やあ。", 0.5, 1.5),
        ["Buy it."],
    )
    assert (b.skip, b.reason, b.ja_start) == (True, "backchannel", None)
    assert (c.speaker_name, c.skip, c.reason) == ("", True, "ad")


@pytest.fixture
def episode(tmp_path):
    turns = [turn("u1", "S1", 1, 2), turn("u2", "S2", 2.4, 4)]
    Turns(turns=turns).save(tmp_path / "turns.json")
    items = [TranslationItem(id=t.id, ja="文。") for t in turns]
    Translation(model="x", items=items).save(tmp_path / "translation.json")
    # S2 は小さい声。サンプルレートも違う
    sf.write(tmp_path / "a.wav", tone(1.0, 0.4), SR)
    sf.write(tmp_path / "b.wav", tone(1.0, 0.02)[::2], SR // 2)
    sf.write(tmp_path / "audio_orig.wav", tone(5.0, 0.1), SR)
    segs = [
        TtsSegment(utt_id=u, index=0, text="文。", path=p, duration=1.0, attempts=1, status="ok")
        for u, p in (("u1", "a.wav"), ("u2", "b.wav"))
    ]
    Qc(model="x", judge="x", threshold=0.1, segments=segs).save(tmp_path / "qc.json")
    return SimpleNamespace(
        path=lambda *p: tmp_path.joinpath(*p),
        log=lambda m: None,
        meta=Meta(title="Ep"),
        req=SimpleNamespace(engine_version="0"),
        result=StageResult(),
    )


def test_speakers_are_equally_loud_and_placed_in_order(episode):
    concat.AdapterImpl({}).run(episode)
    tr = Transcript.load(episode.path("transcript.json"))
    a, b = tr.items
    assert (a.ja_start, a.ja_end) == pytest.approx((0, 1))
    assert b.ja_start == pytest.approx(1.4, abs=0.01)  # 元の会話と同じ間(0.4 秒)
    assert tr.duration == episode.result.metrics["duration"] == pytest.approx(2.9, abs=0.01)
    x, sr = sf.read(episode.path("ja.mp3"))
    level = [np.sqrt((x[int(s * sr) : int((s + 0.6) * sr)] ** 2).mean()) for s in (0.2, 1.6)]
    assert level[0] == pytest.approx(level[1], rel=0.1)
    assert episode.path("ja.srt").exists() and episode.path("bilingual.txt").exists()
    assert not episode.path("_mix.wav").exists()


def test_jingles_are_kept_when_asked(episode):
    concat.AdapterImpl({"keep_jingles": True}).run(episode)
    tr = Transcript.load(episode.path("transcript.json"))
    assert tr.items[0].ja_start == pytest.approx(1.0, abs=0.01)  # 冒頭の元音声 1 秒のあと
    assert tr.duration == pytest.approx(4.9, abs=0.02)  # 末尾の元音声も 1 秒


def test_speed_shortens_the_audio(episode):
    concat.AdapterImpl({"speed": 1.25}).run(episode)
    a = Transcript.load(episode.path("transcript.json")).items[0]
    assert a.ja_end - a.ja_start == pytest.approx(0.8, abs=0.03)
