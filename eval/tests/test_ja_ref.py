"""声を複製するときの、日本語の手本。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stages" / "tts"))
from adapters import _ja_ref
from dub_core.schemas import Ref


def test_japanese_refs_are_reused_and_fall_back(tmp_path, monkeypatch):
    (tmp_path / "refs").mkdir()
    refs = {}
    for i, k in enumerate(("S1", "S2")):
        sf.write(tmp_path / f"refs/{k}.wav", np.full(16000, 0.1 + i / 10), 16000)
        refs[k] = Ref(speaker=k, path=f"refs/{k}.wav", duration=1.0)
    ctx = SimpleNamespace(path=lambda *p: tmp_path.joinpath(*p), log=lambda m: None)
    asked = []

    def spawn(ctx, params):
        """S2 の手本は作れなかったことにする。"""
        asked.append([j["ref"]["speaker"] for j in params["jobs"]])
        for j in params["jobs"]:
            if j["ref"]["speaker"] == "S1":
                (tmp_path / "refs_ja").mkdir(exist_ok=True)
                sf.write(tmp_path / j["dst"], np.full(32000, 0.1), 16000)

    monkeypatch.setattr(_ja_ref, "_spawn", spawn)
    out = _ja_ref.japanese_refs(ctx, refs)
    assert out["S1"].path.startswith("refs_ja/S1_") and out["S1"].duration == 2.0
    assert out["S2"] == refs["S2"]
    _ja_ref.japanese_refs(ctx, refs)
    assert asked == [["S1", "S2"], ["S2"]]  # できている手本は作り直さない
    # 元の手本が変われば、別の手本を作る
    sf.write(tmp_path / "refs/S1.wav", np.full(16000, 0.3), 16000)
    assert _ja_ref.japanese_refs(ctx, refs)["S1"].path != out["S1"].path
