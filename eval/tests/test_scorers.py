"""モデルを使う指標: 答えの大小関係が分かっている入力で確かめる(pytest -m slow)。"""

import os
import subprocess

import pytest
from dub_eval import scorer

pytestmark = pytest.mark.slow
SRC = "The central bank raised interest rates by half a percent last week."
GOOD = "中央銀行は先週、金利を0.5パーセント引き上げました。"
BAD = "猫は昨日、公園で魚を食べました。"


@pytest.fixture(scope="session")
def voices(tmp_path_factory):
    """LibriSpeech (CC BY 4.0) の実音声: 話者1を2本、話者2を1本、話者1に強い雑音を足したもの。"""
    d = tmp_path_factory.mktemp("v")
    base = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/"
    out = {}
    for k, f in {"a": "1.flac", "b": "2.flac", "c": "3.flac", "d": "4.flac"}.items():
        subprocess.run(["curl", "-sfLo", d / f, base + f], check=True)
        out[k] = str(d / f)
    noisy = str(d / "noisy.wav")
    mix = "anoisesrc=r=16000:a=0.2[n];[0:a][n]amix=duration=first:normalize=0"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", out["a"], "-filter_complex", mix, noisy], check=True
    )
    return {**out, "noisy": noisy}


def test_speaker_similarity(voices):
    v = voices
    same_file, cross = scorer.speaker_similarity([(v["a"], v["a"]), (v["a"], v["noisy"])])
    assert same_file == pytest.approx(1, abs=1e-3) and cross < same_file


def test_utmos_prefers_clean(voices):
    clean, noisy = scorer.utmos([voices["a"], voices["noisy"]])
    assert clean > noisy


def test_metricx_prefers_correct_translation():
    good, bad = scorer.metricx_qe([(SRC, GOOD), (SRC, BAD)])
    assert good < bad


@pytest.mark.skipif(not os.environ.get("HF_TOKEN"), reason="CometKiwi は gated。HF_TOKEN が必要")
def test_cometkiwi_prefers_correct_translation():
    good, bad = scorer.comet_kiwi([(SRC, GOOD), (SRC, BAD)])
    assert good > bad
