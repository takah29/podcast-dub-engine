import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml
from dub_core import cli, config, envs, runner
from dub_core.schemas import Manifest, Meta, Transcript, TranslationItem
from pydantic import ValidationError

ADAPTER = """
from dub_core.stage_api import Adapter

class AdapterImpl(Adapter):
    DEFAULTS = {"text": "x", "fail": False, "fallbacks": 0, "keep_jingles": False}

    def run(self, ctx):
        ctx.log("hello")
        if self.p["fail"]:
            raise RuntimeError("boom")
        for o in %r:
            p = ctx.path(o)
            if o.endswith("/"):
                p.mkdir(exist_ok=True)
                (p / "f.txt").write_text(self.p["text"])
            else:
                p.write_text(self.p["text"])
        ctx.result.models = ["dummy"]
        ctx.result.fallbacks = self.p["fallbacks"]
"""


@pytest.fixture
def dummy(tmp_path, monkeypatch):
    """全ステージをダミーにしたエンジン。環境は、今の python への symlink で代用する"""
    root = tmp_path / "bundle"
    for s in runner.STAGES:
        d = root / "stages" / s.name
        (d / "adapters").mkdir(parents=True)
        (d / "adapters" / "dummy.py").write_text(textwrap.dedent(ADAPTER) % (s.outputs,))
        (d / "pyproject.toml").write_text("[project]\nname='x'\nversion='0'\n")
        (d / "uv.lock").write_text("")
    (root / "configs").mkdir()
    conf = {"stages": {s.name: {"adapter": "dummy"} for s in runner.STAGES}}
    (root / "configs" / "default.yaml").write_text(yaml.safe_dump(conf))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for m in (config, envs):
        monkeypatch.setattr(m, "bundle_root", lambda: root)
    for s in runner.STAGES:
        env = envs.resolve_env(s.name, "dummy")
        env.python.parent.mkdir(parents=True)
        env.python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        env.python.chmod(0o755)
        (env.path / envs.STAMP).write_text(env.lock_digest())
    audio = tmp_path / "in.mp3"
    audio.write_bytes(b"audio")
    return tmp_path, audio, root


def conf(tmp, **stages):
    p = tmp / "c.yaml"
    p.write_text(yaml.safe_dump({"stages": stages}))
    return str(p)


def started(work):
    m = json.loads((work / "manifest.json").read_text())
    return m, {k: v["started_at"] + str(v["seconds"]) for k, v in m["stages"].items()}


def test_run_then_skip_then_partial_rerun(dummy, capsys):
    tmp, audio, _ = dummy
    work = tmp / "w"
    assert cli.run(["run", str(audio), "--workdir", str(work)]) == 0
    m, _ = started(work)
    assert m["status"] == "done" and m["schema_version"] == 1 and len(m["stages"]) == 7
    assert m["stages"]["asr"]["models"] == ["dummy"]
    capsys.readouterr()

    assert cli.run(["run", str(audio), "--workdir", str(work)]) == 0
    assert capsys.readouterr().out.count("スキップ") == 7

    # 訳だけ変えると、translate 以降だけが動く
    c = conf(tmp, translate={"params": {"text": "y"}})
    assert cli.run(["run", str(audio), "--workdir", str(work), "--config", c]) == 0
    assert capsys.readouterr().out.count("スキップ") == 4


def test_setup_fetches_models_unless_told_not_to(dummy, capfd):
    _, _, root = dummy
    f = root / "stages/tts/adapters/dummy.py"
    f.write_text(
        f.read_text() + "\n    def fetch(self, log):\n        log('got ' + self.p['text'])\n"
    )
    assert cli.run(["setup", "--no-models"]) == 0 and "got x" not in capfd.readouterr().out
    assert cli.run(["setup"]) == 0 and "got x" in capfd.readouterr().out
    f.write_text(f.read_text().replace("log('got '", "raise OSError('net'"))
    assert cli.run(["setup"]) == 1


def test_setup_selects_the_adapter_for_later_runs(dummy, capfd):
    tmp, audio, root = dummy
    f = root / "stages/tts/adapters/dummy.py"
    text = f.read_text() + "\n    def fetch(self, log):\n        log('extra ' + self.p['text'])\n"
    extra = f.parent / "extra.py"
    extra.write_text(text.replace("log('extra '", "raise OSError('net'"))
    assert cli.run(["setup", "extra"]) == 1
    assert config.load_config().stages["tts"].adapter == "dummy"  # 揃わなければ切り替えない

    extra.write_text(text)
    assert cli.run(["setup", "extra"]) == 0
    out = capfd.readouterr().out
    assert "extra x" in out and "asr" in out  # ほかのステージも揃い、すぐ変換できる
    work = tmp / "w"
    assert cli.run(["run", str(audio), "--workdir", str(work)]) == 0
    assert json.loads((work / "manifest.json").read_text())["stages"]["tts"]["adapter"] == "extra"
    assert "extra を使います" in capfd.readouterr().out
    assert cli.run(["setup"]) == 0  # 選び直さなければ、そのまま
    assert config.load_config().stages["tts"].adapter == "extra"
    # --config の指定が優先
    c = conf(tmp, tts={"adapter": "dummy"})
    assert config.load_config(c).stages["tts"].adapter == "dummy"
    config.save_selected({"tts": "dummy"})
    assert config.load_selected() == {}

    (root / "stages/tts/adapters/other.py").write_text(text)
    for bad in (["nope"], ["extra", "other"]):
        with pytest.raises(SystemExit) as e:
            cli.run(["setup", *bad])
        assert e.value.code == cli.EXIT_USAGE


def test_failure_then_resume(dummy, capsys):
    tmp, audio, _ = dummy
    work = tmp / "w"
    c = conf(tmp, tts={"params": {"fail": True}})
    assert cli.run(["run", str(audio), "--workdir", str(work), "--config", c]) == 1
    m, _ = started(work)
    assert m["status"] == "failed" and m["stages"]["tts"]["status"] == "failed"
    assert "boom" in (work / "logs" / "tts.log").read_text()
    capsys.readouterr()
    assert cli.run(["run", str(audio), "--workdir", str(work)]) == 0
    assert capsys.readouterr().out.count("スキップ") == 5


GPU_LOST = "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"


def fail_once(root, stage, message, times=1):
    """はじめの times 回だけ失敗する adapter にする"""
    p = root / "stages" / stage / "adapters" / "dummy.py"
    p.write_text(
        p.read_text().replace(
            '    if self.p["fail"]:',
            """    n = len(list(ctx.path(".").glob("try*")))
        ctx.path(f"try{n}").touch()
        if n < TIMES:
            raise RuntimeError(MESSAGE)
        if self.p["fail"]:""".replace("MESSAGE", repr(message)).replace("TIMES", str(times)),
        )
    )


def test_tts_resumes_once_after_a_gpu_error(dummy, capsys):
    tmp, audio, root = dummy
    work = tmp / "w"
    fail_once(root, "tts", GPU_LOST)
    assert cli.run(["run", str(audio), "--workdir", str(work)]) == 0
    m, _ = started(work)
    assert m["stages"]["tts"]["metrics"]["gpu_restarts"] == 1
    assert "続きからやり直します" in capsys.readouterr().out
    assert GPU_LOST in (work / "logs" / "tts.1.log").read_text()


@pytest.mark.parametrize(
    ("stage", "message", "times", "tries"),
    [
        ("tts", GPU_LOST, 9, 2),  # 2回続けば止める
        ("tts", "boom", 9, 1),
        ("tts", "CUDA out of memory", 9, 1),
        ("asr", GPU_LOST, 9, 1),  # 途中から続けられない
    ],
)
def test_other_failures_are_not_repeated(dummy, stage, message, times, tries):
    tmp, audio, root = dummy
    fail_once(root, stage, message, times)
    assert cli.run(["run", str(audio), "--workdir", str(tmp / "w")]) == 1
    assert len(list((tmp / "w").glob("try*"))) == tries


def test_fallback_exit_code(dummy):
    tmp, audio, _ = dummy
    c = conf(tmp, tts={"params": {"fallbacks": 2}})
    assert cli.run(["run", str(audio), "--workdir", str(tmp / "w"), "--config", c]) == 2


def test_adapter_edit_invalidates_only_that_stage(dummy, capsys):
    tmp, audio, root = dummy
    args = ["run", str(audio), "--workdir", str(tmp / "w")]
    cli.run(args)
    with (root / "stages/assemble/adapters/dummy.py").open("a") as f:
        f.write("# changed\n")
    (root / "stages/asr/adapters/other.py").write_text("# 使わない adapter\n")
    capsys.readouterr()
    cli.run(args)
    assert capsys.readouterr().out.count("スキップ") == 6


def test_lock_excludes_other_process(dummy):
    tmp, audio, _ = dummy
    hold = (
        "from dub_core.runner import run_lock\nimport sys\n"
        "with run_lock():\n print('held', flush=True); sys.stdin.read()\n"
    )
    p = subprocess.Popen(
        [sys.executable, "-c", hold], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert p.stdout.readline().strip() == "held"
    args = ["run", str(audio), "--workdir", str(tmp / "w")]
    assert cli.run(args) == cli.EXIT_BUSY
    p.communicate("")
    assert cli.run(args) == 0


def test_waiting_for_lock_is_shown(dummy):
    code = (
        "from dub_core.runner import run_lock\nwith run_lock(wait=True):\n print('got', flush=True)"
    )
    with runner.run_lock():
        p = subprocess.Popen(
            [sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        assert f"pid {os.getpid()}) が終わるのを待っています" in p.stderr.readline()
        assert p.poll() is None
    out, err = p.communicate(timeout=30)
    assert out.strip() == "got" and "始めます" in err


def test_busy_run_leaves_the_workdir_alone(dummy):
    tmp, audio, _ = dummy
    with runner.run_lock():
        assert cli.run(["run", str(audio), "--workdir", str(tmp / "w")]) == cli.EXIT_BUSY
    assert not (tmp / "w").exists()


def test_single_stage(dummy, capsys):
    tmp, audio, _ = dummy
    work = ["--workdir", str(tmp / "w")]
    assert cli.run(["stage", "prepare", *work]) == cli.EXIT_FAILED  # 初回は音声が要る
    assert "入力の音声" in capsys.readouterr().err
    assert cli.run(["stage", "prepare", "--audio", str(audio), *work]) == cli.EXIT_OK
    assert list(started(tmp / "w")[0]["stages"]) == ["prepare"]
    capsys.readouterr()
    assert cli.run(["stage", "prepare", *work]) == cli.EXIT_OK
    assert "スキップ" in capsys.readouterr().out
    assert cli.run(["stage", "prepare", "--force", *work]) == cli.EXIT_OK
    assert "スキップ" not in capsys.readouterr().out
    for args in (["stage", "nope"], ["run", str(audio), "--force", "nope"]):
        with pytest.raises(SystemExit) as e:
            cli.run([*args, *work])
        assert e.value.code == cli.EXIT_USAGE


def test_meta_and_jingles_reach_the_stage(dummy, monkeypatch):
    tmp, audio, _ = dummy
    (tmp / "m").mkdir()
    (tmp / "m/meta.json").write_text('{"title": "T", "transcript_path": "t.txt"}')
    seen = {}

    class Fake(runner.Runner):
        def run_all(self, force):
            seen.update(meta=self.meta, params=self.config.stages["assemble"].params, force=force)
            return False

    monkeypatch.setattr(runner, "Runner", Fake)
    args = ["--meta", str(tmp / "m/meta.json"), "--keep-jingles", "--force", "asr"]
    assert cli.run(["run", str(audio), "--workdir", str(tmp / "w"), *args]) == cli.EXIT_OK
    assert seen["meta"].transcript_path == str((tmp / "m/t.txt").resolve())
    assert seen["params"]["keep_jingles"] is True and seen["force"] == {"asr"}


def test_usage_error_does_not_look_like_fallback():
    with pytest.raises(SystemExit) as e:
        cli.run(["run"])
    assert e.value.code == cli.EXIT_USAGE


def test_config_merge(dummy):
    tmp, _, _ = dummy
    c = config.load_config(conf(tmp, tts={"params": {"text": "z"}}))
    assert c.stages["tts"].params == {"text": "z"} and c.stages["asr"].adapter == "dummy"
    c = config.load_config(conf(tmp, tts={"adapter": "new"}))
    assert c.stages["tts"].params == {}
    with pytest.raises(ValueError):
        config.load_config(conf(tmp, nope={}))


def test_schema_roundtrip_and_strictness(tmp_path):
    t = Transcript(engine_version="0", duration=1, items=[])
    t.save(tmp_path / "t.json")
    assert Transcript.load(tmp_path / "t.json") == t and not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValidationError):
        TranslationItem(id="u1", ja="", skip=True, reason="unknown")
    with pytest.raises(ValidationError):
        Meta.model_validate({"titel": "typo"})
    assert Manifest.model_json_schema()


def test_schemas_import_is_light():
    code = "import dub_core.schemas,sys; bad={'torch','numpy','yaml','transformers'}&set(sys.modules); assert not bad, bad"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_clean_environ_drops_system_cuda(tmp_path, monkeypatch):
    from dub_core.envs import clean_environ

    cuda, other = tmp_path / "cuda", tmp_path / "other"
    cuda.mkdir(), other.mkdir()
    (cuda / "libcublas.so.12").touch()
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{cuda}:{other}")
    monkeypatch.setenv("PYTHONPATH", "x")
    env = clean_environ()
    assert env["LD_LIBRARY_PATH"] == str(other)
    assert "PYTHONPATH" not in env
    monkeypatch.setenv("LD_LIBRARY_PATH", str(cuda))
    assert "LD_LIBRARY_PATH" not in clean_environ()


def _half_then_fail(monkeypatch, name: str) -> None:
    """name で始まるファイルへの書き込みを、途中で失敗させる"""
    text = Path.write_text

    def write_text(self, s, *a, **k):
        if self.name.startswith(name):
            text(self, s[: len(s) // 2], *a, **k)
            raise OSError("書き込みの途中で止まった")
        return text(self, s, *a, **k)

    monkeypatch.setattr(Path, "write_text", write_text)


def test_write_atomic_keeps_the_old_content_when_writing_fails(tmp_path, monkeypatch):
    from dub_core.fsutil import write_atomic

    path = tmp_path / "dict.yaml"
    write_atomic(path, "a: 1\n")
    assert path.read_text("utf-8") == "a: 1\n"
    with monkeypatch.context() as m:
        _half_then_fail(m, "dict.yaml")
        with pytest.raises(OSError):
            write_atomic(path, "a: 1\nb: 2\n")
    assert path.read_text("utf-8") == "a: 1\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dict.yaml"]  # 一時ファイルも残さない
    write_atomic(path, b"b: 2\n")
    assert path.read_bytes() == b"b: 2\n"


def test_doc_save_keeps_the_old_content_when_writing_fails(tmp_path, monkeypatch):
    from dub_core.schemas import Refs

    path = tmp_path / "refs.json"
    Refs(refs=[]).save(path)
    before = path.read_bytes()
    with monkeypatch.context() as m:
        _half_then_fail(m, "refs.json")
        with pytest.raises(OSError):
            Refs.model_validate({"refs": [{"speaker": "S1"}]}).save(path)
    assert path.read_bytes() == before
    assert Refs.load(path).refs == []


def test_replace_durably_moves_the_file(tmp_path):
    from dub_core.fsutil import replace_durably

    src, dst = tmp_path / "a.wav", tmp_path / "b.wav"
    src.write_bytes(b"new")
    dst.write_bytes(b"old")
    replace_durably(src, dst)
    assert dst.read_bytes() == b"new" and not src.exists()


TEXT_ADAPTER = """
from dub_core.schemas import Texts
from dub_core.stage_api import Adapter

class AdapterImpl(Adapter):
    def run(self, ctx):
        doc = Texts.load(ctx.source)
        for n, i in enumerate(doc.items, 1):
            if i.id == "bad":
                raise RuntimeError
            i.texts = [f"{i.context}:{t}" for t in i.texts]
            Texts(items=doc.items[:n]).save(ctx.path("texts.json"))
            ctx.log(f"{n}/{len(doc.items)} 件")
"""


def test_translate_text(dummy, capsys):
    tmp, _, root = dummy
    (root / "stages/translate/adapters/text.py").write_text(TEXT_ADAPTER)
    src, dst = tmp / "in.json", tmp / "out.json"
    assert "text" not in envs.adapter_stages()  # 変換の adapter としては選べない
    src.write_text('{"items": [{"id": "e1", "context": "番組", "texts": ["Title", "a\\nb"]}]}')
    assert cli.run(["translate-text", str(src), str(dst)]) == cli.EXIT_OK
    assert "[translate] 1/1 件" in capsys.readouterr().out
    assert json.loads(dst.read_text())["items"][0]["texts"] == ["番組:Title", "番組:a\nb"]

    # 途中で終わっても、訳し終えた分は残る
    src.write_text('{"items": [{"id": "e2", "texts": ["x"]}, {"id": "bad", "texts": ["y"]}]}')
    assert cli.run(["translate-text", str(src), str(dst)]) == cli.EXIT_FAILED
    assert [i["id"] for i in json.loads(dst.read_text())["items"]] == ["e2"]

    with runner.run_lock():
        assert cli.run(["translate-text", str(src), str(dst)]) == cli.EXIT_BUSY
    src.write_text('{"items": [{"texts": "x"}]}')
    assert cli.run(["translate-text", str(src), str(dst)]) == cli.EXIT_FAILED


def test_adapter_can_need_another_adapters_env(dummy, capfd):
    tmp, audio, root = dummy
    ad = root / "stages/tts/adapters"
    text = (ad / "dummy.py").read_text()
    (ad / "maker.py").write_text(
        text + "\n    def fetch(self, log):\n        log('maker ' + self.p['text'])\n"
    )
    (ad / "main").mkdir()
    (ad / "main/__init__.py").write_text(text)
    (ad / "main/pyproject.toml").write_text(
        "[project]\nname='m'\nversion='0'\n[tool.dub]\nneeds=['maker']\n"
    )
    (ad / "main/uv.lock").write_text("")
    env = envs.resolve_env("tts", "main")
    shutil.copytree(envs.resolve_env("tts", "dummy").path, env.path)
    (env.path / envs.STAMP).write_text(env.lock_digest())
    assert envs.needed_adapters("tts", "main") == ["main", "maker"]
    # main 用の設定は、maker には渡さない
    c = conf(tmp, tts={"adapter": "main", "params": {"text": "y"}})
    assert cli.run(["setup", "--config", c]) == 0 and "maker x" in capfd.readouterr().out
    (envs.resolve_env("tts", "maker").path / envs.STAMP).unlink()
    assert cli.run(["run", str(audio), "--workdir", str(tmp / "w"), "--config", c]) == 1
    assert "dub setup" in capfd.readouterr().err
