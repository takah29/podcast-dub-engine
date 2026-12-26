"""声を複製するときの、日本語の手本。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stages" / "tts"))
from adapters import _ja_ref
from adapters._common import COMMON_DEFAULTS, TtsAdapter
from dub_core.schemas import Ref
from dub_core.stagelib.pitch import median_pitch


def test_japanese_refs_are_reused(tmp_path, monkeypatch):
    (tmp_path / "refs").mkdir()
    refs = {}
    for i, k in enumerate(("S1", "S2")):
        sf.write(tmp_path / f"refs/{k}.wav", np.full(16000, 0.1 + i / 10), 16000)
        refs[k] = Ref(speaker=k, path=f"refs/{k}.wav", duration=1.0)
    ctx = SimpleNamespace(path=lambda *p: tmp_path.joinpath(*p), log=lambda m: None)
    asked = []

    def spawn(ctx, env, adapter, params):
        asked.append([j["ref"]["speaker"] for j in params["jobs"]])
        for j in params["jobs"]:
            (tmp_path / "refs_ja").mkdir(exist_ok=True)
            sf.write(tmp_path / j["dst"], np.full(32000, 0.1), 16000)

    monkeypatch.setattr(_ja_ref, "spawn", spawn)
    out = _ja_ref.japanese_refs(ctx, refs)
    assert out["S1"].path.startswith("refs_ja/S1_") and out["S1"].duration == 2.0
    _ja_ref.japanese_refs(ctx, refs)
    assert asked == [["S1", "S2"]]  # できている手本は作り直さない
    # 元の手本が変われば、別の手本を作る
    sf.write(tmp_path / "refs/S1.wav", np.full(16000, 0.3), 16000)
    assert _ja_ref.japanese_refs(ctx, refs)["S1"].path != out["S1"].path


def test_maker_uses_the_best_voice(tmp_path, monkeypatch):
    """手本を作る処理は、読みは検査せず、声が崩れたときだけ読み直す。"""
    sr = 16000

    def voice(hz):
        return (0.3 * np.sin(2 * np.pi * hz * np.arange(sr * 3) / sr)).astype(np.float32)

    class Maker(TtsAdapter):
        DEFAULTS = COMMON_DEFAULTS

        def load(self, ctx):
            return "fake"

        def synthesize(self, job, ref_wav, seed, prev=None):
            said.append((job.index, seed))
            # 1文目は2回目で直り、2文目は3回とも崩れる。3文目は崩れない
            return voice([[200, 121], [240, 180, 230], [122]][job.index][seed]), sr

    said: list[tuple[int, int]] = []
    monkeypatch.setitem(sys.modules, "adapters.voxcpm2", SimpleNamespace(AdapterImpl=Maker))
    sf.write(tmp_path / "s1.wav", voice(120), sr)
    ctx = SimpleNamespace(path=lambda *p: tmp_path.joinpath(*p), log=lambda m: None)
    ref = Ref(speaker="S1", path="s1.wav", duration=3.0)
    job = {"ref": ref.model_dump(), "dst": "refs_ja/S1.wav"}
    _ja_ref.AdapterImpl({"jobs": [job]}).run(ctx)
    assert said == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 0)]
    x, _ = sf.read(tmp_path / "refs_ja/S1.wav")
    n = int(3.3 * sr)
    got = [median_pitch(x[i * n : i * n + 3 * sr].astype(np.float32), sr) for i in range(3)]
    assert got == pytest.approx([121, 180, 122], rel=0.03)
