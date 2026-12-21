"""途中で止まっても記録が壊れず、再実行で続きから同じ結果になること。

モデルと GPU は使わない。読み上げは文と乱数の種で長さの決まる音、聞き取りは読ませた文をそのまま返す。
"""

import importlib
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stages" / "tts"))
from adapters import _common as tts
from dub_core.schemas import (
    Meta,
    Qc,
    Ref,
    Refs,
    SpeakerStyle,
    StageResult,
    Translation,
    TranslationItem,
    Turn,
    Turns,
)

SR = 16000
# 遅く読まれる2文。乱数の種(作り直しは +100, +200)ごとの、普段の長さに対する倍率
X = "かきくけこさしすせそたちつてと。"
Y = "まみむめもやゆよらりるれろわを。"
SLOW = {X: {0: 1.6, 100: 1.4, 200: 1.0}, Y: {0: 1.6, 100: 1.9, 200: 1.1}}
ITEMS = [
    ("u0001", "あいうえおかきくけこさしすせそ。たちつてとなにぬねのはひふへほ。"),
    ("u0002", X + "あいうえおなにぬねのまみむめも。"),
    ("u0003", "はひふへほまみむめもやゆよわを。"),
    ("u0004", "さしすせそたちつてとなにぬねの。"),
    ("u0005", Y),
    ("u0006", "らりるれろあいうえおかきくけこ。"),
]


class Stop(BaseException):
    """止められたことにする。プロセスを止めたときと同じく、except Exception では捕まらない。"""


def tone(sec: float, hz: float = 130.0, gain: float = 0.3) -> np.ndarray:
    t = np.arange(int(SR * sec)) / SR
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 8))
    return (gain * x / np.abs(x).max()).astype(np.float32)


class Said:
    text = ""
    calls: list[tuple[str, int]] = []
    stop_at: tuple[str, int] | None = None


class FakeJudge:
    def __init__(self, model: str):
        self.name = "fake judge"

    def hear(self, x, sr) -> str:
        return Said.text


class FakeTts(tts.TtsAdapter):
    DEFAULTS = {**tts.COMMON_DEFAULTS, "chain": True}

    def load(self, ctx) -> str:
        return "fake tts"

    def synthesize(self, job, ref_wav, seed):
        Said.calls.append((job.text, seed))
        if Said.stop_at == (job.text, seed):
            raise Stop
        Said.text = job.text
        size = len(job.text.rstrip("。"))
        factor = SLOW.get(job.text, {}).get(seed, 1.0)
        return tone(0.1 * size * factor, gain=0.3 + 0.001 * (seed % 97)), SR


class Ctx:
    def __init__(self, workdir: Path, show_dir: Path):
        self.workdir, self.show_dir = workdir, show_dir
        self.meta, self.result = Meta(), StageResult()

    def path(self, *parts: str) -> Path:
        return self.workdir.joinpath(*parts)

    def log(self, msg: str) -> None:
        print(f"[tts] {msg}")


def make_workdir(root: Path, items=ITEMS) -> Ctx:
    wd, show = root / "work", root / "show"
    (wd / "refs").mkdir(parents=True)
    show.mkdir()
    sf.write(wd / "refs" / "S1.wav", tone(4.0), SR)
    Refs(refs=[Ref(speaker="S1", path="refs/S1.wav", text="hello", duration=4.0)]).save(
        wd / "refs.json"
    )
    turns = [
        Turn(id=i, speaker="S1", start=n, end=n + 1, text="x", words=[])
        for n, (i, _) in enumerate(items)
    ]
    Turns(turns=turns).save(wd / "turns.json")
    set_items(wd, items)
    return Ctx(wd, show)


def set_items(wd: Path, items) -> None:
    Translation(
        model="fake",
        speakers=[SpeakerStyle(speaker="S1")],
        items=[TranslationItem(id=i, ja=ja) for i, ja in items],
    ).save(wd / "translation.json")


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    monkeypatch.setattr(tts, "Judge", FakeJudge)
    Said.calls, Said.stop_at, Said.text = [], None, ""


def run(ctx: Ctx) -> None:
    FakeTts({}).run(ctx)


def records(wd: Path) -> dict:
    return json.loads((wd / "tts" / "_cache.json").read_text("utf-8"))


def assert_consistent(wd: Path) -> None:
    """記録のある文は、wav がそこにあり、長さが記録と一致する。"""
    for rel, hit in records(wd).items():
        f = wd / rel
        assert f.exists(), rel
        info = sf.info(f)
        assert info.frames / info.samplerate == pytest.approx(hit["segment"]["duration"]), rel


def wavs(wd: Path) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in sorted((wd / "tts").glob("u*.wav"))}


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    """止めずに最後まで読み上げた結果。"""
    mp = pytest.MonkeyPatch()
    mp.setattr(tts, "Judge", FakeJudge)
    Said.calls, Said.stop_at = [], None
    ctx = make_workdir(tmp_path_factory.mktemp("baseline"))
    run(ctx)
    mp.undo()
    retried = {t for t, s in Said.calls if s >= 100}
    assert retried == {X, Y}  # 遅い2文だけが作り直される
    qc = Qc.load(ctx.path("qc.json")).model_dump()
    return qc, wavs(ctx.workdir)


def half_then_fail(monkeypatch, name: str) -> None:
    """name で始まるファイルへの書き込みを、半分書いたところで失敗させる。"""
    text, data = Path.write_text, Path.write_bytes

    def write_text(self, s, *a, **k):
        if self.name.startswith(name):
            text(self, s[: len(s) // 2], *a, **k)
            raise OSError("書き込みの途中で止まった")
        return text(self, s, *a, **k)

    def write_bytes(self, b):
        if self.name.startswith(name):
            data(self, b[: len(b) // 2])
            raise OSError("書き込みの途中で止まった")
        return data(self, b)

    monkeypatch.setattr(Path, "write_text", write_text)
    monkeypatch.setattr(Path, "write_bytes", write_bytes)


# ---- 1. _cache.json -------------------------------------------------------------------


def test_cache_survives_a_failed_write(tmp_path, monkeypatch):
    ctx = make_workdir(tmp_path)
    run(ctx)
    before = (ctx.workdir / "tts" / "_cache.json").read_bytes()
    set_items(ctx.workdir, [(ITEMS[0][0], "わをんあいうえおかきくけこさし。"), *ITEMS[1:]])
    with monkeypatch.context() as m:
        half_then_fail(m, "_cache.json")
        with pytest.raises(OSError):
            run(ctx)
    assert (ctx.workdir / "tts" / "_cache.json").read_bytes() == before
    run(ctx)  # 続きから最後まで
    assert_consistent(ctx.workdir)


# ---- 2. 番組ごとに蓄積するファイル ------------------------------------------------------


def test_voices_yaml_survives_a_failed_write(tmp_path, monkeypatch):
    ctx = make_workdir(tmp_path)
    path = ctx.show_dir / "voices.yaml"
    path.write_text("# 手で直した\n山田: soft-male-1\n", "utf-8")
    before = path.read_bytes()
    a = FakeTts({})
    a.ctx = ctx
    ref = Ref(speaker="S1", path="refs/S1.wav", text="", duration=4.0)
    with monkeypatch.context() as m:
        half_then_fail(m, "voices.yaml")
        with pytest.raises(OSError):
            a._fill_presets({}, {"S1": ref}, {"S1": "佐藤"}, {"S1": 10.0})
    assert path.read_bytes() == before


def load_translate():
    """読み上げと同じ `adapters` という名前なので、別名の包みとして読み込む。"""
    if "tr_adapters" not in sys.modules:
        spec = importlib.machinery.ModuleSpec("tr_adapters", None, is_package=True)
        pkg = importlib.util.module_from_spec(spec)
        pkg.__path__ = [str(ROOT / "stages" / "translate" / "adapters")]
        sys.modules["tr_adapters"] = pkg
    return importlib.import_module("tr_adapters._common")


def test_dict_yaml_survives_a_failed_write(tmp_path, monkeypatch):
    mod = load_translate()
    base = mod.TranslateAdapter
    cls = type("T", (base,), {k: lambda *a, **k: None for k in base.__abstractmethods__})
    a = cls.__new__(cls)
    a.p, a.ctx = dict(mod.COMMON_DEFAULTS), Ctx(tmp_path, tmp_path)
    a._json = lambda *_a, **_k: {
        "speakers": [{"speaker": "S1", "name": "Mark Hobel"}],
        "terms": [{"en": "Anthropocene", "ja": "人新世", "heard": []}],
    }
    path = tmp_path / "dict.yaml"
    path.write_text("# 手で直した\nKenta Saito: 斎藤健太\n", "utf-8")
    before = path.read_bytes()
    turns = [Turn(id="u1", speaker="S1", start=0, end=1, text="the Anthropocene", words=[])]
    with monkeypatch.context() as m:
        half_then_fail(m, "dict.yaml")
        with pytest.raises(OSError):
            a._brief(turns)
    assert path.read_bytes() == before


# ---- 3. 速さの作り直し(_even_out) -----------------------------------------------------


class Watch:
    """X の作り直しで、元の wav を置き換える直前・直後と、その後の記録の保存の直前に止める。"""

    def __init__(self, monkeypatch, wd: Path, where: str):
        self.target = (wd / "tts" / "u0002_00.wav").resolve()
        self.where, self.replaced = where, False
        real_replace, text = os.replace, Path.write_text

        def replace(src, dst, *a, **k):
            # 作り直しの候補(種 100 以上)で、X の wav を置き換えるとき
            if Path(dst).resolve() == self.target and any(
                t == X and s >= 100 for t, s in Said.calls
            ):
                if self.where == "before_replace":
                    raise Stop
                real_replace(src, dst, *a, **k)
                self.replaced = True
                if self.where == "after_replace":
                    raise Stop
                return None
            return real_replace(src, dst, *a, **k)

        def write_text(path, s, *a, **k):
            if self.where == "before_record" and self.replaced and path.name.startswith("_cache"):
                raise Stop
            return text(path, s, *a, **k)

        monkeypatch.setattr(os, "replace", replace)
        monkeypatch.setattr(Path, "write_text", write_text)


@pytest.mark.parametrize("where", ["candidate", "before_replace", "after_replace", "before_record"])
def test_even_out_resumes_from_any_point(tmp_path, monkeypatch, baseline, where):
    ctx = make_workdir(tmp_path)
    with monkeypatch.context() as m:
        if where == "candidate":
            Said.stop_at = (X, 200)  # 2つ目の候補を作っている途中
        else:
            Watch(m, ctx.workdir, where)
        with pytest.raises(Stop):
            run(ctx)
    Said.stop_at = None
    assert_consistent(ctx.workdir)  # 止まった時点でも、記録のある文は wav と一致する
    run(ctx)
    assert_consistent(ctx.workdir)
    qc, files = baseline
    assert Qc.load(ctx.path("qc.json")).model_dump() == qc
    assert wavs(ctx.workdir) == files


def test_finished_retries_are_not_repeated(tmp_path, baseline):
    ctx = make_workdir(tmp_path)
    Said.stop_at = (Y, 100)  # X の作り直しが済み、Y の作り直しの途中
    with pytest.raises(Stop):
        run(ctx)
    assert records(ctx.workdir)["tts/u0002_00.wav"].get("rate_checked")
    Said.stop_at, Said.calls = None, []
    run(ctx)
    assert not [c for c in Said.calls if c[0] == X]  # X は作り直さない
    qc, files = baseline
    assert Qc.load(ctx.path("qc.json")).model_dump() == qc
    assert wavs(ctx.workdir) == files
