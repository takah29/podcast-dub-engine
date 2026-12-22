"""手本の区間選び。"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from dub_core.schemas import Diar, DiarSegment, Refs, Turn, Turns, Word

_path = Path(__file__).resolve().parents[2] / "stages" / "refs" / "adapters" / "select.py"
_spec = importlib.util.spec_from_file_location("refs_select", _path)
select = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(select)


def test_snr_of_too_short_clip_is_zero():
    # 公式文字起こしの語は長さ 0 のことがあり、20ms に満たない区間が来る
    assert select.snr_db(np.zeros(100, dtype=np.float32), 16000) == 0.0
    x = np.r_[np.zeros(1600), np.sin(np.arange(16000) * 0.2)].astype(np.float32)
    assert select.snr_db(x, 16000) > 30


def _tone(hz: float, sr: int = 16000, sec: float = 1.0) -> np.ndarray:
    return np.sin(2 * np.pi * hz * np.arange(int(sr * sec)) / sr).astype(np.float32)


def test_soften_lowers_only_the_highs():
    sr = 16000

    def level(x):
        return 20 * np.log10(np.sqrt((x**2).mean()))

    for hz, drop in ((500, 0.0), (7000, 5.0)):
        x = _tone(hz, sr)
        assert abs(level(x) - level(select.soften(x, sr, 5.0)) - drop) < 0.3
    assert select.soften(_tone(7000), sr, 0) is not None


def test_calmness_sees_a_wider_pitch_range():
    sr = 16000
    t = np.arange(sr * 3) / sr
    flat = np.sin(2 * np.pi * 120 * t).astype(np.float32)
    # 120Hz を中心に、高さが 1 オクターブほど上下する声
    swing = np.sin(2 * np.pi * np.cumsum(120 * 2 ** (0.5 * np.sin(2 * np.pi * t))) / sr)
    calm, lively = select.calmness(flat, sr, 9), select.calmness(swing.astype(np.float32), sr, 9)
    assert calm[0] < 1 < lively[0]
    assert abs(calm[2] - 120) < 5


def test_speaker_without_calm_candidates_uses_the_cleanest(tmp_path):
    # 発話が1つだけの話者は、落ち着いた区間を比べて選べない。最もきれいな区間を使う
    sr = 16000
    sf.write(tmp_path / "audio_orig.wav", _tone(150, sr, 6.0) * 0.5, sr)
    words = [Word(text=f"w{i}", start=0.5 + i, end=1.4 + i) for i in range(4)]
    words[-1].text = "end."
    span = {"start": 0.5, "end": 4.4, "speaker": "S1"}
    turn = Turn(id="u0000", text="w0 w1 w2 end.", words=words, **span)
    Turns(turns=[turn]).save(tmp_path / "turns.json")
    Diar(model="x", segments=[DiarSegment(**span)]).save(tmp_path / "diar.json")
    ctx = SimpleNamespace(
        path=lambda *p: tmp_path.joinpath(*p), log=lambda m: None, result=SimpleNamespace()
    )
    select.AdapterImpl({}).run(ctx)
    (ref,) = Refs.load(tmp_path / "refs.json").refs
    assert ref.text == "w0 w1 w2 end." and (tmp_path / ref.path).exists()
