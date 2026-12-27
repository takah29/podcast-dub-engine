from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import dub_core
from dub_core.envs import StageEnv, clean_environ, resolve_env, stage_dir
from dub_core.schemas import StageResult
from dub_core.stage_api import StageContext


def spawn(ctx: StageContext, env: StageEnv, adapter: str, params: dict) -> StageResult:
    """このステージの adapter を、別の環境のプロセスで動かす"""
    req = ctx.req.model_copy(update={"adapter": adapter, "params": params})
    boot = Path(dub_core.__file__).with_name("_stage_boot.py")
    with tempfile.TemporaryDirectory(prefix="dub-") as tmp:
        req.save(Path(tmp) / "request.json")
        cmd = [str(env.python), str(boot), "--stage-dir", str(stage_dir("tts"))]
        cmd += ["--request", f"{tmp}/request.json", "--result", f"{tmp}/result.json"]
        subprocess.run(cmd, env=clean_environ(), check=True)
        return StageResult.load(f"{tmp}/result.json")


def hear(ctx: StageContext, model: str, paths: list[str]) -> list[str]:
    """読み上げた音声を、asr の環境とモデルで書き取る"""
    env = resolve_env("asr", "cohere")
    return spawn(ctx, env, "_hear", {"model": model, "paths": paths}).metrics["heard"]
