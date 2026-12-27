from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from dub_core.envs import clean_environ

SCORERS = Path(__file__).resolve().parent.parent / "scorers"


def run_scorer(name: str, items: list[dict]) -> list[float]:
    """items を JSON で渡し、同じ順のスコアを受け取る"""
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "in.json", Path(t) / "out.json"
        src.write_text(json.dumps(items, ensure_ascii=False), "utf-8")
        env = clean_environ()
        subprocess.run(
            ["uv", "run", "--script", str(SCORERS / f"{name}.py"), str(src), str(dst)],
            check=True,
            env=env,
        )
        out = json.loads(dst.read_text("utf-8"))
    if len(out) != len(items):
        raise RuntimeError(f"{name}: スコアの数が合いません")
    return out


def speaker_similarity(pairs: list[tuple[str, str]]) -> list[float]:
    """話者の声の近さを採点する"""
    return run_scorer("speaker_sim", [{"a": a, "b": b} for a, b in pairs])


def utmos(paths: list[str]) -> list[float]:
    """音声の自然さ(UTMOS)を採点する"""
    return run_scorer("utmos", [{"path": p} for p in paths])


def metricx_qe(pairs: list[tuple[str, str]]) -> list[float]:
    """0〜25 で、小さいほど良い"""
    return run_scorer("metricx", [{"src": s, "mt": m} for s, m in pairs])


def rtf(seconds: float, audio_seconds: float) -> float:
    """処理時間 ÷ 音声の長さ"""
    return seconds / audio_seconds
