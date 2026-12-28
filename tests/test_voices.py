import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from dub_core.schemas import Ref
from dub_core.stagelib.pitch import median_pitch, octaves
from dub_core.stagelib.voice import is_female
from tts_adapters import _reader
from tts_adapters._common import TtsAdapter
from tts_adapters._model import COMMON_DEFAULTS, Job
from tts_adapters._voices import (
    VOICES_DIR,
    assign_presets,
    fill_presets,
    given_voices,
    load_presets,
    standard_refs,
    voice_ref,
)

NAMES = {"S1": "Alex Host", "S2": ""}


class Fake(TtsAdapter):
    DEFAULTS = COMMON_DEFAULTS
    name = "fake"

    def load(self, ctx):
        return self.name

    def synthesize(self, job, ref_wav, seed, prev=None):
        raise NotImplementedError


class FakeDesign(Fake):
    STYLE = True
    made = 0

    def design(self, description):
        self.made += 1
        return np.full(16000 * 6, 0.1, dtype=np.float32), 16000


def make(cls, tmp_path, voices):
    a = cls({"voices": voices})
    a.logs = []
    a.ctx = SimpleNamespace(show_dir=tmp_path / "show", log=a.logs.append)
    return a


def test_voice_matches_by_name_or_label(tmp_path):
    a = make(
        FakeDesign, tmp_path, {"Alex Host": {"style": "calm"}, "S2": {"design": "x"}, "誰": {}}
    )
    assert given_voices(a, ["S1", "S2"], NAMES) == {"S1": {"style": "calm"}, "S2": {"design": "x"}}
    assert len(a.logs) == 1 and "誰" in a.logs[0]


@pytest.mark.parametrize("v", [{"reff": "x"}, {"ref": "/a", "design": "b"}, {"style": "calm"}])
def test_bad_voice_is_rejected(tmp_path, v):
    with pytest.raises(ValueError):
        given_voices(make(Fake, tmp_path, {"S1": v}), ["S1"], {})


def test_own_reference_is_copied_to_show_dir(tmp_path):
    src = tmp_path / "me.flac"
    sf.write(src, np.full((8000 * 6, 2), 0.2), 8000)
    r = voice_ref(make(Fake, tmp_path, {}), "S1", {"ref": str(src), "text": "こんにちは。"})
    assert Path(r.path).parent == tmp_path / "show" / "voices"
    assert r.duration == pytest.approx(6) and r.text == "こんにちは。"
    with pytest.raises(ValueError):
        voice_ref(make(Fake, tmp_path, {}), "S1", {"ref": "me.flac"})


def test_designed_voice_is_reused(tmp_path):
    a = make(FakeDesign, tmp_path, {})
    first, again = (voice_ref(a, s, {"design": "落ち着いた低めの声"}) for s in ("S1", "S2"))
    assert first.path == again.path and a.made == 1
    with pytest.raises(ValueError):
        voice_ref(make(Fake, tmp_path / "b", {}), "S1", {"design": "x"})


def test_bundled_voices_are_complete():
    voices = load_presets()
    assert {f.stem for f in VOICES_DIR.glob("*.flac")} == set(voices)
    for name, v in voices.items():
        x, sr = sf.read(VOICES_DIR / f"{name}.flac")
        assert 5 <= len(x) / sr <= 30
        assert octaves(median_pitch(x, sr), v["pitch"]) < 0.05


def test_unknown_default_voice_is_rejected(tmp_path):
    a = make(Fake, tmp_path, {})
    a.p["default_voice"] = "orignal"
    with pytest.raises(ValueError, match="default_voice"):
        a._prepare({}, {}, {})


def test_female_voice_is_told_from_male():
    for name in ("male-1", "male-2", "female-1", "female-2"):
        x, sr = sf.read(VOICES_DIR / f"{name}.flac", dtype="float32")
        assert is_female([x], sr) == name.startswith("female"), name
    assert is_female([np.zeros(48000, dtype=np.float32)], 48000) is None


def test_bundled_voices_are_equally_loud():
    for name in load_presets():
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(VOICES_DIR / f"{name}.flac")]
        cmd += ["-af", "loudnorm=print_format=json", "-f", "null", "-"]
        err = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
        got = json.loads(err[err.rindex("{") : err.rindex("}") + 1])
        assert float(got["input_i"]) == pytest.approx(-23, abs=0.5), name


def test_presets_go_to_main_speakers_first():
    presets = {"low": 120, "mid": 160, "high": 210}
    got = assign_presets(
        {"A": 125, "B": 122, "C": 210},
        {"A": False, "B": False, "C": True},
        {"A": 10, "B": 90, "C": 50},
        presets,
    )
    assert got == {"B": "low", "C": "high", "A": "mid"}
    pair = {"man": 182, "woman": 235}
    assert assign_presets({"F": 145}, {"F": True}, {}, pair) == {"F": "woman"}
    assert assign_presets({"M": 210}, {"M": False}, {}, pair) == {"M": "man"}
    assert assign_presets({"X": 175}, {"X": None}, {}, pair) == {"X": "man"}
    women = {"man": 120, "host": 210, "guest": 240}
    assert assign_presets({"F": 175}, {"F": True}, {}, women, taken={"host": 90, "guest": 5}) == {
        "F": "guest"
    }
    many = assign_presets(dict.fromkeys("ABCDE"), {}, {}, presets)
    assert sorted(list(many.values()).count(p) for p in presets) == [1, 2, 2]


def test_named_speaker_keeps_voice_next_time(tmp_path):
    refs = {"S1": Ref(speaker="S1"), "S2": Ref(speaker="S2")}
    (tmp_path / "show").mkdir()
    first: dict = {}
    fill_presets(make(Fake, tmp_path, {}), first, refs, NAMES, {"S1": 5, "S2": 1})
    again: dict = {}
    swapped = {"S2": "Alex Host"}
    fill_presets(make(Fake, tmp_path, {}), again, refs, swapped, {"S1": 5, "S2": 1})
    assert again["S2"]["preset"] == first["S1"]["preset"] != again["S1"]["preset"]


@pytest.mark.parametrize("hz", [90, 130, 200, 320])
def test_median_pitch_of_voice_like_sound(hz):
    t = np.arange(48000 * 2) / 48000
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 12))
    assert octaves(median_pitch(x, 48000), hz) < 0.05
    assert median_pitch(np.random.default_rng(0).normal(size=48000), 48000) is None


def test_preferred_voice_goes_to_main_speaker():
    presets = {"low": 120, "near": 222, "liked": 235, "high": 286}
    pitches = {"host": 215, "guest": 218, "man": 118}
    female = {"host": True, "guest": True, "man": False}
    weight = {"host": 9, "guest": 5, "man": 1}
    got = assign_presets(pitches, female, weight, presets, frozenset({"liked"}))
    assert got == {"host": "liked", "guest": "near", "man": "low"}


def test_remembered_voices_do_not_collide(tmp_path):
    (tmp_path / "show").mkdir()
    path = tmp_path / "show" / "voices.yaml"
    path.write_text("Host: female-1\nGuest: female-1\n", "utf-8")
    refs = {"S1": Ref(speaker="S1"), "S2": Ref(speaker="S2")}
    voices: dict = {}
    names = {"S1": "Guest", "S2": "Host"}
    fill_presets(make(Fake, tmp_path, {}), voices, refs, names, {"S1": 9, "S2": 1})
    assert voices["S2"]["preset"] == "female-1" != voices["S1"]["preset"]


TONE = 0.3 * np.sign(np.sin(2 * np.pi * 120 * np.arange(48000 * 2) / 48000)).astype(np.float32)


class OnlyBundledWorks(Fake):
    """同梱の声を手本にしたときだけ、正しく読めるモデル"""

    def synthesize(self, job, ref_wav, seed, prev=None):
        self.good = Path(ref_wav).suffix == ".flac"
        return TONE, 48000


def fallback_case(tmp_path, monkeypatch, ref):
    a = make(OnlyBundledWorks, tmp_path, {})
    (tmp_path / "tts").mkdir(exist_ok=True)
    a.ctx.path = lambda *p: tmp_path.joinpath(*p)
    refs = {"S1": ref}
    a.standard = standard_refs(a, refs, {}, {"S1": 1})
    a.name = "fake"
    a.unload = lambda: None
    monkeypatch.setattr(
        _reader, "hear", lambda *_: ["こんにちは、皆さん。" if a.good else "まったく違う文"]
    )
    job = Job("u0001", 0, "こんにちは、皆さん。", ref)
    return a, job


def test_failed_sentence_keeps_the_speakers_voice(tmp_path, monkeypatch):
    sf.write(tmp_path / "s1.wav", TONE, 48000)
    a, job = fallback_case(tmp_path, monkeypatch, Ref(speaker="S1", path="s1.wav", duration=9))
    logs: list[str] = []
    a.ctx.log = logs.append
    seg = _reader.Reader(a, [job], a.standard).read()[0]
    assert (seg.status, seg.heard) == ("failed", "まったく違う文")
    assert (tmp_path / seg.path).exists()
    assert "読みの違い" in logs[-1]


def test_speaker_without_reference_uses_standard_voice(tmp_path, monkeypatch):
    a, job = fallback_case(tmp_path, monkeypatch, Ref(speaker="S1", origin="none"))
    seg = _reader.Reader(a, [replace(job, ref=a.standard["S1"])], a.standard).read()[0]
    assert seg.status == "fallback"


def test_chosen_voice_has_no_fallback(tmp_path):
    a = make(Fake, tmp_path, {})
    assert standard_refs(a, {"S1": Ref(speaker="S1")}, {"S1": {"preset": "male-1"}}, {}) == {}


def test_reference_far_from_the_original_voice_is_rejected():
    from tts_adapters._ja_ref import fault

    sr = 16000
    x = np.sin(2 * np.pi * 150 * np.arange(sr * 3) / sr).astype(np.float32)
    text = "あいうえおかきくけこ。"
    assert fault(text, x, sr, 140.0) == fault(text, x, sr, None) == (0, "")
    assert fault(text, x, sr, 100.0)[0] == pytest.approx(0.29, abs=0.02)
    assert fault("はい。", x, sr, 140.0) == (0.5, "長すぎる")
