import importlib
import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stages" / "tts"))
from adapters import _gpu, _reader
from adapters._audio import CUT_LEVEL, end_level
from adapters._common import TtsAdapter
from adapters._model import COMMON_DEFAULTS
from adapters._voices import fill_presets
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
from dub_core.stagelib.jatext import split_sentences

SR = 16000
X = "かきくけこさしすせそたちつてと。"
Y = "まみむめもやゆよらりるれろわを。"
ITEMS = [
    ("u0001", "あいうえおかきくけこさしすせそ。たちつてとなにぬねのはひふへほ。"),
    ("u0002", X + "あいうえおなにぬねのまみむめも。"),
    ("u0003", "はひふへほまみむめもやゆよわを。"),
    ("u0004", "さしすせそたちつてとなにぬねの。"),
    ("u0005", Y),
    ("u0006", "らりるれろあいうえおかきくけこ。"),
]


# except Exception では捕まらない停止
class Stop(BaseException):
    pass


def tone(sec: float, hz: float = 130.0, gain: float = 0.3) -> np.ndarray:
    t = np.arange(int(SR * sec)) / SR
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 8))
    return (gain * x / np.abs(x).max()).astype(np.float32)


class Said:
    events: list[str] = []
    wrong: dict[tuple[str, int], str] = {}
    calls: list[tuple[str, int]] = []
    prev: dict = {}
    slow: tuple[str, int] | None = None
    cut: set[tuple[str, int]] = set()
    stop_at: tuple[str, int] | str | None = None


# 読ませた文をそのまま返す。wrong にある (文, 読んだ回) だけは、違う文を返す
def fake_hear(ctx, model, paths) -> list[str]:
    Said.events.append(f"検査 {len(paths)}")
    if Said.stop_at == "検査":
        raise Stop
    items = {i.id: i.ja for i in Translation.load(ctx.path("translation.json")).items}
    out = []
    for p in paths:
        assert ctx.path(p).exists()
        name, n = Path(p).stem.split(".")
        utt, index = name.split("_")
        text = split_sentences(items[utt], 80, 12)[int(index)]
        out.append(Said.wrong.get((text, int(n)), text))
    return out


class FakeTts(TtsAdapter):
    DEFAULTS = {**COMMON_DEFAULTS, "chain": True}

    def load(self, ctx) -> str:
        Said.events.append("読み込む")
        return "fake tts"

    def unload(self) -> None:
        Said.events.append("降ろす")

    def synthesize(self, job, ref_wav, seed, prev=None):
        Said.prev[job.text, seed] = prev
        Said.calls.append((job.text, seed))
        if Said.stop_at == (job.text, seed):
            raise Stop
        size = len(job.text.rstrip("。"))
        slow = 9 if (job.text, seed) == Said.slow else 1
        x = tone(0.1 * size * slow, gain=0.3 + 0.001 * (seed % 97))
        # 文末まで読めた音声の後ろには、無音が付く
        return (x if (job.text, seed) in Said.cut else np.append(x, np.zeros(800, np.float32))), SR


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


def reset() -> None:
    Said.calls, Said.events, Said.wrong, Said.prev = [], [], {}, {}
    Said.stop_at = Said.slow = None
    Said.cut = set()


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    monkeypatch.setattr(_reader, "hear", fake_hear)
    reset()


def run(ctx: Ctx) -> None:
    FakeTts({}).run(ctx)


def records(wd: Path) -> dict:
    return json.loads((wd / "tts" / "_cache.json").read_text("utf-8"))


# 記録のある文は、wav があり、長さが記録と一致する
def assert_consistent(wd: Path) -> None:
    for rel, hit in records(wd).items():
        if not hit["segment"]:
            assert all((wd / p).exists() for p in _reader.files(rel, hit))
            continue
        f = wd / rel
        assert f.exists(), rel
        info = sf.info(f)
        assert info.frames / info.samplerate == pytest.approx(hit["segment"]["duration"]), rel


def wavs(wd: Path) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in sorted((wd / "tts").glob("u*.wav"))}


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(_reader, "hear", fake_hear)
    reset()
    ctx = make_workdir(tmp_path_factory.mktemp("baseline"))
    run(ctx)
    mp.undo()
    qc = Qc.load(ctx.path("qc.json")).model_dump()
    return qc, wavs(ctx.workdir)


# name で始まるファイルへの書き込みを、途中で失敗させる
def half_then_fail(monkeypatch, name: str) -> None:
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
            fill_presets(a, {}, {"S1": ref}, {"S1": "佐藤"}, {"S1": 10.0})
    assert path.read_bytes() == before


# tts の `adapters` と名前が重なるので、別名で読み込む
def load_translate():
    if "tr_adapters" not in sys.modules:
        spec = importlib.machinery.ModuleSpec("tr_adapters", None, is_package=True)
        pkg = importlib.util.module_from_spec(spec)
        pkg.__path__ = [str(ROOT / "stages" / "translate" / "adapters")]
        sys.modules["tr_adapters"] = pkg
    return SimpleNamespace(
        **{
            x: importlib.import_module(f"tr_adapters._{x}")
            for x in ("ads", "brief", "common", "llm")
        }
    )


def test_terms_are_not_kept_for_later_episodes(tmp_path, monkeypatch):
    mod = load_translate()
    base = mod.common.TranslateAdapter
    cls = type("T", (base,), {k: lambda *a, **k: None for k in base.__abstractmethods__})
    a = cls.__new__(cls)
    a.p, a.ctx = dict(mod.common.COMMON_DEFAULTS), Ctx(tmp_path, tmp_path)
    a.ask_json = lambda *_a, **_k: {
        "speakers": [{"speaker": "S1", "name": "Mark Hobel", "en": "Mark Hobel"}],
        "terms": [{"en": "Anthropocene", "ja": "人新世", "person": False, "heard": []}],
    }
    (tmp_path / "dict.yaml").write_text("Anthropocene: アントロポセン\n", "utf-8")
    turns = [Turn(id="u1", speaker="S1", start=0, end=1, text="the Anthropocene", words=[])]
    assert mod.brief.make_brief(a, turns).terms == {"Anthropocene": "人新世"}
    assert [p.name for p in tmp_path.iterdir()] == ["dict.yaml"]


def test_long_script_is_read_in_parts(tmp_path):
    mod = load_translate()
    base = mod.common.TranslateAdapter
    cls = type("T", (base,), {k: lambda *a, **k: None for k in base.__abstractmethods__})
    a = cls.__new__(cls)
    a.p, a.ctx = {**mod.common.COMMON_DEFAULTS, "script_chars": 1000}, Ctx(tmp_path, tmp_path)
    turns = [
        Turn(
            id=f"u{i}",
            speaker=f"S{i % 2 + 1}",
            start=i,
            end=i + 1,
            text=f"Line {i}. Same.",
            words=[],
        )
        for i in range(120)
    ]
    a.ctx.meta.show_notes = "スポンサーの目次"
    turns[60].text = "I bought a mattress. It was nice."
    turns[100].text = "Buy a mattress. Now back to us."
    asked: list[str] = []

    def answer(system, user, schema, check, seed=0, **_k):
        asked.append(user)
        if schema is mod.ads.P.ADS_SCHEMA:
            rows = [r for r in user.splitlines() if "mattress" in r]
            ads = [{"first": int(r.split()[0]), "last": int(r.split()[0])} for r in rows]
            d = {"ads": [{**x, "what": "寝具"} for x in ads]}
            assert check(d) is None
            return d
        if schema is mod.ads.P.AD_CHECK_SCHEMA:
            body = user.split("調べる部分:")[1].split("直後:")[0]
            return {"why": "", "kind": "main" if "I bought" in body else "ad"}
        last = "Line 119" in user  # S2 の名前は、最後の部分で初めて分かる
        return {
            "speakers": [
                {
                    "speaker": "S1",
                    "name": "後の名" if last else "先の名",
                    "en": "A",
                    "role": "司会",
                },
                {
                    "speaker": "S2",
                    "name": "ゲスト" if last else "",
                    "en": "B" if last else "",
                    "role": "",
                },
            ],
            "terms": [{"en": "AI", "ja": "エーアイ", "person": False, "heard": []}],
        }

    a.ask_json = answer
    assert mod.ads.cut_ads(a, turns) == (["寝具"], {"u100": ["Buy a mattress."]})
    assert turns[100].text == "Now back to us." and turns[99].text == "Line 99. Same."
    assert turns[60].text == "I bought a mattress. It was nice."  # 確かめで本編と分かり、残る
    ads = len(asked)
    checks = [x for x in asked if "調べる部分:" in x]
    assert len(checks) == 2 * a.p["ad_checks"] and ads - len(checks) > 1
    assert "Line 99." in checks[-1] and "Line 101." in checks[-1]
    assert "スポンサーの目次" not in "".join(asked)  # 番組の紹介文は渡さない
    brief = mod.brief.make_brief(a, turns)
    briefs = asked[ads:]
    assert len(briefs) > 1 and brief.terms == {"AI": "AI"}
    assert [s.name for s in brief.speakers] == ["先の名", "ゲスト"]
    assert "ここまでの話者" not in briefs[0] and "S1: 先の名" in briefs[1]
    body = "\n".join(briefs)
    assert all(body.count(f"Line {i}. ") == 1 for i in range(120) if i not in (60, 100))


def test_out_of_memory_is_retried(monkeypatch):
    freed: list[int] = []
    monkeypatch.setattr(_gpu, "free_gpu_memory", lambda: freed.append(1))
    monkeypatch.setattr(_gpu.time, "sleep", lambda s: None)
    errors = [RuntimeError("CUDA failed with error out of memory")] * 2

    def work(x):
        if errors:
            raise errors.pop()
        return x

    assert _gpu.with_memory(work, 7) == 7 and len(freed) == 2
    errors += [RuntimeError("CUDA out of memory")] * 9
    with pytest.raises(RuntimeError, match="out of memory"):
        _gpu.with_memory(work, 7)
    errors[:] = [RuntimeError("別の失敗")]
    freed.clear()
    with pytest.raises(RuntimeError, match="別の失敗"):
        _gpu.with_memory(work, 7)
    assert not freed


def test_split_script_covers_every_line():
    split = load_translate().llm.split_script
    assert split([], 100) == [] and split(["a" * 50], 100) == [range(1)]
    for sizes in ([10] * 95, [300, 5, 5, 5], [5, 5, 300], list(range(1, 60))):
        parts = split(["a" * n for n in sizes], 100)
        assert [i for p in parts for i in p] == list(range(len(sizes)))
        assert all(len(p) for p in parts)


# ---- 3. 読み上げの途中で止める ---------------------------------------------------------


def test_reading_resumes_where_it_stopped(tmp_path, baseline):
    ctx = make_workdir(tmp_path)
    Said.stop_at = (Y, 0)
    with pytest.raises(Stop):
        run(ctx)
    assert_consistent(ctx.workdir)
    Said.stop_at, Said.calls = None, []
    run(ctx)
    assert not [c for c in Said.calls if c[0] == X]  # 済んだ文は読み直さない
    qc, files = baseline
    assert Qc.load(ctx.path("qc.json")).model_dump() == qc
    assert wavs(ctx.workdir) == files


def test_reading_resumes_after_stopping_in_the_check(tmp_path, baseline):
    ctx = make_workdir(tmp_path)
    Said.stop_at = "検査"
    with pytest.raises(Stop):
        run(ctx)
    assert_consistent(ctx.workdir)
    reset()
    run(ctx)
    assert not Said.calls  # 読んだ音声は、検査だけをする
    qc, files = baseline
    assert Qc.load(ctx.path("qc.json")).model_dump() == qc
    assert wavs(ctx.workdir) == files


# ---- 4. まとめての検査と読み直し -------------------------------------------------------


def test_only_misread_sentences_are_read_again(tmp_path):
    ctx = make_workdir(tmp_path)
    Said.wrong = {
        (X, 0): "さしすせそたちつてと。",
        **{(Y, n): y for n, y in enumerate(("まみむ。", "まみむめもやゆよらりる。", "ま。"))},
    }
    run(ctx)
    assert [c for c in Said.calls if c[1]] == [(X, 1), (Y, 1), (Y, 2)]
    # 読み上げのモデルを降ろしてから検査する
    assert Said.events == [
        *("読み込む", "降ろす", "検査 8"),
        *("読み込む", "降ろす", "検査 2"),
        *("読み込む", "降ろす", "検査 1"),
    ]
    segs = {s.text: s for s in Qc.load(ctx.path("qc.json")).segments}
    assert segs[X].status == "ok" and segs[X].attempts == 2
    # 合格しなければ、一番良かったものを使う
    assert segs[Y].status == "failed" and segs[Y].heard == "まみむめもやゆよらりる。"
    assert [t.heard for t in segs[Y].tries] == [Said.wrong[Y, n] for n in range(3)]
    assert_consistent(ctx.workdir)
    assert len(list((ctx.workdir / "tts").iterdir())) == len(segs) + 1  # 使わない音声は残さない


def test_too_long_audio_is_not_continued(tmp_path):
    ctx = make_workdir(tmp_path)
    after = "あいうえおなにぬねのまみむめも。"
    run(ctx)
    assert Said.prev[after, 0] == ("tts/u0002_00.0.wav", X)
    reset()
    Said.slow = (X, 0)
    (ctx.workdir / "tts" / "_cache.json").unlink()
    run(ctx)
    assert Said.prev[after, 0] is None and (X, 1) in Said.calls


def test_cut_off_sentences_are_read_again_before_the_check(tmp_path):
    ctx = make_workdir(tmp_path)
    Said.cut = {(X, 0), (Y, 0), (Y, 3), (Y, 6)}
    run(ctx)
    # 長さや検査の結果にかかわらず、乱数だけを変えて、2回まで読み直す
    assert [c for c in Said.calls if c[1]] == [(X, 3), (Y, 3), (Y, 6)]
    assert Said.events == ["読み込む", "降ろす", "検査 8"]  # モデルを載せ替えない
    segs = {s.text: s for s in Qc.load(ctx.path("qc.json")).segments}
    assert [segs[t].tries[0].cuts for t in (X, Y)] == [1, 3]
    assert segs[X].attempts == segs[Y].attempts == 1 and segs[Y].status == "ok"
    x, sr = sf.read(ctx.path(segs[X].path), dtype="float32")
    assert end_level(x, sr) < CUT_LEVEL
