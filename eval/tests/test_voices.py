"""話者ごとの声の指定(TTS の共通部分)。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stages" / "tts"))
from adapters._common import COMMON_DEFAULTS, TtsAdapter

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
