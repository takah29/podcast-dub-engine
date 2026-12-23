"""話者ごとの声の指定(TTS の共通部分)。"""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stages" / "tts"))
from adapters._common import (
    COMMON_DEFAULTS,
    VOICES_DIR,
    Job,
    TtsAdapter,
    assign_presets,
    load_presets,
)
from dub_core.schemas import Ref
from dub_core.stagelib.pitch import held_vowel, median_pitch, octaves, part_drift, pitch_track

NAMES = {"S1": "Alex Host", "S2": ""}


class Fake(TtsAdapter):
    DEFAULTS = COMMON_DEFAULTS
    name = "fake"

    def load(self, ctx):
        return self.name

    def synthesize(self, job, ref_wav, seed):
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
    assert a._voices(["S1", "S2"], NAMES) == {"S1": {"style": "calm"}, "S2": {"design": "x"}}
    assert len(a.logs) == 1 and "誰" in a.logs[0]


@pytest.mark.parametrize("v", [{"reff": "x"}, {"ref": "/a", "design": "b"}, {"style": "calm"}])
def test_bad_voice_is_rejected(tmp_path, v):
    with pytest.raises(ValueError):
        make(Fake, tmp_path, {"S1": v})._voices(["S1"], {})


def test_own_reference_is_copied_to_show_dir(tmp_path):
    src = tmp_path / "me.flac"
    sf.write(src, np.full((8000 * 6, 2), 0.2), 8000)
    r = make(Fake, tmp_path, {})._voice_ref("S1", {"ref": str(src), "text": "こんにちは。"})
    assert Path(r.path).parent == tmp_path / "show" / "voices"
    assert r.duration == pytest.approx(6) and r.text == "こんにちは。"
    with pytest.raises(ValueError):
        make(Fake, tmp_path, {})._voice_ref("S1", {"ref": "me.flac"})


def test_designed_voice_is_reused(tmp_path):
    a = make(FakeDesign, tmp_path, {})
    first, again = (a._voice_ref(s, {"design": "落ち着いた低めの声"}) for s in ("S1", "S2"))
    assert first.path == again.path and a.made == 1
    with pytest.raises(ValueError):
        make(Fake, tmp_path / "b", {})._voice_ref("S1", {"design": "x"})


def test_bundled_voices_are_complete():
    text, voices = load_presets()
    assert text and voices
    for name, v in voices.items():
        assert 5 <= sf.info(VOICES_DIR / f"{name}.flac").duration <= 20
        assert v["pitch"] > 0


def test_bundled_voices_are_equally_loud():
    """手本の音量は合成音声に引き継がれるので、声を足すときも -23 LUFS にそろえる。"""
    for name in load_presets()[1]:
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(VOICES_DIR / f"{name}.flac")]
        cmd += ["-af", "loudnorm=print_format=json", "-f", "null", "-"]
        err = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
        got = json.loads(err[err.rindex("{") : err.rindex("}") + 1])
        assert float(got["input_i"]) == pytest.approx(-23, abs=0.5), name


def test_presets_go_to_main_speakers_first():
    presets = {"low": 120, "mid": 160, "high": 210}
    got = assign_presets({"A": 125, "B": 122, "C": 210}, {"A": 10, "B": 90, "C": 50}, presets)
    assert got == {"B": "low", "C": "high", "A": "mid"}
    # 女性の声が1つしか無くても、境目の女性に男性の声は当てない
    assert assign_presets({"F": 175}, {}, {"man": 182, "woman": 235}) == {"F": "woman"}
    # 女性の声が使われていても同じ。最も話さない人の声を使い回す
    women = {"man": 120, "host": 210, "guest": 240}
    assert assign_presets({"F": 175}, {}, women, taken={"host": 90, "guest": 5}) == {"F": "guest"}
    many = assign_presets(dict.fromkeys("ABCDE"), {}, presets)
    assert sorted(list(many.values()).count(p) for p in presets) == [1, 2, 2]


def test_named_speaker_keeps_voice_next_time(tmp_path):
    refs = {"S1": Ref(speaker="S1"), "S2": Ref(speaker="S2")}
    (tmp_path / "show").mkdir()
    first: dict = {}
    make(Fake, tmp_path, {})._fill_presets(first, refs, NAMES, {"S1": 5, "S2": 1})
    again: dict = {}
    swapped = {"S2": "Alex Host"}
    make(Fake, tmp_path, {})._fill_presets(again, refs, swapped, {"S1": 5, "S2": 1})
    assert again["S2"]["preset"] == first["S1"]["preset"] != again["S1"]["preset"]


@pytest.mark.parametrize("hz", [90, 130, 200, 320])
def test_median_pitch_of_voice_like_sound(hz):
    t = np.arange(48000 * 2) / 48000
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 12))
    assert octaves(median_pitch(x, 48000), hz) < 0.05
    assert median_pitch(np.random.default_rng(0).normal(size=48000), 48000) is None


def test_rare_kanji_become_kana():
    from dub_core.stagelib.jatext import rare_kanji_to_kana

    assert rare_kanji_to_kana("かなり怪訝な目で見る") == "かなりけげんな目で見る"
    assert rare_kanji_to_kana("普通の漢字です") == "普通の漢字です"


def test_preferred_voice_goes_to_main_speaker():
    presets = {"low": 120, "near": 222, "liked": 235, "high": 286}
    pitches = {"host": 215, "guest": 218, "man": 118}
    got = assign_presets(pitches, {"host": 9, "guest": 5, "man": 1}, presets, frozenset({"liked"}))
    assert got == {"host": "liked", "guest": "near", "man": "low"}


def test_remembered_voices_do_not_collide(tmp_path):
    (tmp_path / "show").mkdir()
    path = tmp_path / "show" / "voices.yaml"
    path.write_text("Host: soft-female-1\nGuest: soft-female-1\n", "utf-8")
    refs = {"S1": Ref(speaker="S1"), "S2": Ref(speaker="S2")}
    voices: dict = {}
    names = {"S1": "Guest", "S2": "Host"}
    make(Fake, tmp_path, {})._fill_presets(voices, refs, names, {"S1": 9, "S2": 1})
    assert voices["S2"]["preset"] == "soft-female-1" != voices["S1"]["preset"]


def test_missed_words_become_kana():
    from dub_core.stagelib.cer import missing_numbers
    from dub_core.stagelib.jatext import kana_for_missed

    assert kana_for_missed("今、核融合って言いました?", "今、書くようかって言いました") == (
        "今、かくゆうごうって言いました?"
    )
    assert (
        kana_for_missed("映画の初動興行収入が", "映画の初動協業収入が")
        == "映画の初動こうぎょう収入が"
    )
    assert kana_for_missed("三億ドルの投資", "3億ドルの投資") == "三億ドルの投資"
    assert not missing_numbers("1万8,000時間", "18,000時間")
    assert missing_numbers("1万8,000時間", "8,000時間")


def test_ordinal_number_heard_in_kanji():
    from dub_core.stagelib.cer import missing_numbers

    assert not missing_numbers("今日はその第1回を", "今日はその第一回を")
    assert missing_numbers("今日はその第1回を", "今日はその第二回を") == ["1"]


TONE = 0.3 * np.sign(np.sin(2 * np.pi * 120 * np.arange(48000 * 2) / 48000)).astype(np.float32)


class OnlyBundledWorks(Fake):
    """同梱の声を手本にしたときだけ、正しく読めるモデル。"""

    def synthesize(self, job, ref_wav, seed):
        self.good = Path(ref_wav).suffix == ".flac"
        return TONE, 48000


def fallback_case(tmp_path, ref):
    a = make(OnlyBundledWorks, tmp_path, {})
    (tmp_path / "tts").mkdir(exist_ok=True)
    a.ctx.path = lambda *p: tmp_path.joinpath(*p)
    refs = {"S1": ref}
    a.standard = a._standard(refs, {}, {"S1": 1})
    judge = SimpleNamespace(
        hear=lambda x, sr: "こんにちは、皆さん。" if a.good else "まったく違う文"
    )
    job = Job("u0001", 0, "こんにちは、皆さん。", ref)
    return a, judge, job


def test_failed_sentence_keeps_the_speakers_voice(tmp_path):
    sf.write(tmp_path / "s1.wav", TONE, 48000)
    a, judge, job = fallback_case(tmp_path, Ref(speaker="S1", path="s1.wav", duration=9))
    logs: list[str] = []
    a.ctx.log = logs.append
    seg = a._make(job, "tts/u0001_00.wav", judge)
    assert (seg.status, seg.heard) == ("failed", "まったく違う文")
    assert (tmp_path / seg.path).exists()
    assert "読みの違い" in logs[-1]


def test_speaker_without_reference_uses_standard_voice(tmp_path):
    a, judge, job = fallback_case(tmp_path, Ref(speaker="S1", origin="none"))
    seg = a._make(replace(job, ref=a.standard["S1"]), "tts/u0001_00.wav", judge)
    assert seg.status == "fallback"


def test_chosen_voice_has_no_fallback(tmp_path):
    a = make(Fake, tmp_path, {})
    assert a._standard({"S1": Ref(speaker="S1")}, {"S1": {"preset": "soft-male-1"}}, {}) == {}


def tone(sec, sr=16000):
    return 0.3 * np.sin(np.arange(int(sr * sec)) * 0.2).astype(np.float32)


def gap(sec, sr=16000):
    return np.zeros(int(sr * sec), dtype=np.float32)


def test_cut_after_carrier():
    from dub_core.stagelib.carrier import cut_after_carrier

    # 前置き(読点の短い間を含む)、文の間、短い文(読点の短い間を含む)
    x = np.concatenate(
        [gap(0.1), tone(0.3), gap(0.1), tone(0.5), gap(0.3), tone(0.2), gap(0.1), tone(0.3)]
    )
    for share in (0.3, 0.65, 0.9):  # 見込みがずれても、長い方の間で切る
        y = cut_after_carrier(x, 16000, share)
        assert y is not None and 0.7 < len(y) / 16000 < 0.8
    assert cut_after_carrier(tone(1.0), 16000, 0.5) is None  # 間が無ければ切らない


class SaysCarrier(Fake):
    """前置きと文の間に無音を挟んで読むモデル。読ませた文を覚えておく。"""

    def synthesize(self, job, ref_wav, seed):
        self.texts.append(job.text)
        if job.text.startswith(self.p["carrier"]):
            return np.concatenate([tone(0.9), gap(0.3), tone(0.3)]), 16000
        return tone(0.3), 16000


@pytest.mark.parametrize(
    ("size", "attempt", "with_carrier"), [(4, 0, True), (4, 1, False), (20, 0, False)]
)
def test_short_sentence_is_read_after_carrier(tmp_path, size, attempt, with_carrier):
    a = make(SaysCarrier, tmp_path, {})
    a.texts = []
    job = Job("u1", 0, "デューン？", Ref(speaker="S1"))
    x, _ = a._say(job, "デューン？", tmp_path / "r", 0, size, attempt)
    assert a.texts == [a.p["carrier"] + "デューン？" if with_carrier else "デューン？"]
    assert len(x) / 16000 < 0.5  # 前置きは切り落とされる


def test_part_drift_finds_a_shrill_start():
    sr = 16000

    def tone(hz, sec):
        return np.sin(2 * np.pi * hz * np.arange(int(sr * sec)) / sr).astype(np.float32)

    steady = pitch_track(np.r_[tone(130, 3)], sr)
    shrill = pitch_track(np.r_[tone(225, 1), tone(130, 2)], sr)  # 出だしだけ 0.8 オクターブ高い
    assert part_drift(steady, 130) < 0.05
    assert part_drift(shrill, 130) > 0.7
    assert octaves(float(np.median(shrill)), 130) < 0.3  # 文全体の中央値では見つからない
    assert part_drift(steady[:5], 130) == 0.0 and part_drift(steady, None) == 0.0


def test_held_vowel_finds_a_stretched_ending():
    sr = 16000

    def tone(hz, sec, to=1.0):
        n = int(sr * sec)
        x = np.sin(2 * np.pi * hz * np.arange(n) / sr) * np.linspace(1, to, n)
        return x.astype(np.float32)

    # 音の移り変わりの代わりに、高さの違う短い声を並べる
    speech = np.concatenate([tone(hz, 0.12) for hz in (120, 150, 125, 160, 130, 110) * 2])
    assert held_vowel(np.r_[speech, tone(150, 0.5)], sr) > 0.36
    assert held_vowel(speech, sr) < 0.3
    assert held_vowel(np.r_[speech, tone(150, 0.5, to=0.05)], sr) < 0.36  # 消えていく語尾
    assert held_vowel(np.r_[tone(150, 0.6), speech], sr) < 0.3  # 終わりでなければ見ない
    assert held_vowel(np.zeros(100, dtype=np.float32), sr) == 0.0


def test_usual_pitch_follows_the_spoken_sentences(tmp_path):
    a, ref = make(Fake, tmp_path, {}), tmp_path / "r.wav"
    a.pitch[ref] = 100.0
    assert a._usual_pitch(ref) == 100.0
    a.spoken_pitch[ref] = [115.0] * 4
    assert a._usual_pitch(ref) == 100.0  # 文が少ないうちは手本と比べる
    a.spoken_pitch[ref] = [115.0] * 5
    assert a._usual_pitch(ref) == 115.0
    a.spoken_pitch[ref] = [200.0] * 5  # 手本から離れすぎない
    assert octaves(a._usual_pitch(ref), 100.0) == pytest.approx(0.25)
