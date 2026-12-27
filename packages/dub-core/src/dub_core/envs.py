# 1ステージ = 1 uv プロジェクト。依存が衝突する adapter は、専用の pyproject.toml と uv.lock を持つ

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .paths import bundle_root, env_root

STAMP = ".dub-ready"


class EnvError(RuntimeError):
    """環境が無いか、作れない"""


@dataclass(frozen=True)
class StageEnv:
    """ステージを動かす Python 環境"""

    name: str
    project: Path  # pyproject.toml と uv.lock のある場所
    path: Path  # 仮想環境の場所

    @property
    def python(self) -> Path:
        return self.path / "bin" / "python"

    def lock_digest(self) -> str:
        """依存関係の版を表すハッシュ"""
        h = hashlib.sha256()
        for f in ("pyproject.toml", "uv.lock"):
            h.update((self.project / f).read_bytes())
        return h.hexdigest()

    def ready(self) -> bool:
        """今の版の環境が揃っているか"""
        stamp = self.path / STAMP
        return (
            self.python.exists()
            and stamp.exists()
            and stamp.read_text().strip() == self.lock_digest()
        )


def stage_dir(stage: str) -> Path:
    return bundle_root() / "stages" / stage


def resolve_env(stage: str, adapter: str) -> StageEnv:
    """adapter を動かす環境"""
    own = stage_dir(stage) / "adapters" / adapter
    if (own / "pyproject.toml").is_file():
        name, project = f"{stage}--{adapter}", own
    else:
        name, project = stage, stage_dir(stage)
    if not (project / "pyproject.toml").is_file():
        raise EnvError(f"ステージ定義がありません: {project}")
    return StageEnv(name, project, env_root() / name)


def needed_adapters(stage: str, adapter: str) -> list[str]:
    """adapter と、それが使う同じステージの adapter(pyproject.toml の tool.dub.needs)"""
    conf = tomllib.loads(
        (resolve_env(stage, adapter).project / "pyproject.toml").read_text("utf-8")
    )
    return [adapter, *conf.get("tool", {}).get("dub", {}).get("needs", [])]


def clean_environ() -> dict[str, str]:
    """呼び出し側の Python と CUDA の設定を、ステージに持ち込まない"""
    drop = ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")
    out = {k: v for k, v in os.environ.items() if k not in drop}
    libs = [
        d
        for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if d and not any(next(Path(d).glob(f"{n}.so*"), None) for n in ("libcublas", "libcudart"))
    ]
    if libs:
        out["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    return out


def setup_env(env: StageEnv, log=print) -> None:
    """環境を作る。揃っていれば何もしない"""
    if env.ready():
        log(f"[setup] {env.name}: 構築済み")
        return
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        raise EnvError("uv が見つかりません。https://docs.astral.sh/uv/ から入れてください")
    log(f"[setup] {env.name}: 構築中 → {env.path}")
    environ = clean_environ()
    environ["UV_PROJECT_ENVIRONMENT"] = str(env.path)
    r = subprocess.run(
        [uv, "sync", "--frozen", "--no-dev", "--project", str(env.project)], env=environ
    )
    if r.returncode != 0:
        raise EnvError(f"{env.name}: uv sync に失敗しました")
    _verify(env)
    (env.path / STAMP).write_text(env.lock_digest() + "\n")


def _verify(env: StageEnv) -> None:
    """torch に、この GPU 用の kernel が入っているかを確かめる"""
    conf = tomllib.loads((env.project / "pyproject.toml").read_text("utf-8"))
    if not conf.get("tool", {}).get("dub", {}).get("cuda_torch"):
        return
    code = (
        "import torch,sys\n"
        "if not torch.cuda.is_available(): sys.exit('CUDA が使えません')\n"
        "cap='sm_%d%d'%torch.cuda.get_device_capability(0); arch=torch.cuda.get_arch_list()\n"
        "print('torch',torch.__version__,'arch',arch)\n"
        "if cap not in arch: sys.exit(f'{cap} に対応しない torch です: {arch}')\n"
        "torch.ones(8,device='cuda').sum().item()\n"
    )
    r = subprocess.run([str(env.python), "-c", code], capture_output=True, text=True)
    if r.returncode != 0:
        raise EnvError(f"{env.name}: torch の確認に失敗しました: {r.stderr.strip()[-500:]}")


def fetch_models(stage: str, adapter: str, params: dict, log=print) -> None:
    """adapter が使うモデルを取得する。取得済みなら、確認だけで終わる"""
    env = resolve_env(stage, adapter)
    boot = Path(__file__).with_name("_stage_boot.py")
    cmd = [str(env.python), str(boot), "--stage-dir", str(stage_dir(stage)), "--fetch", adapter]
    r = subprocess.run([*cmd, "--params", json.dumps(params)], env=clean_environ())
    if r.returncode != 0:
        raise EnvError(f"{stage} ({adapter}): モデルを取得できませんでした(上のメッセージを参照)")


def adapter_stages() -> dict[str, str]:
    """選べる adapter の名前 → ステージの名前"""
    out = {}
    for f in sorted((bundle_root() / "stages").glob("*/adapters/[!_.]*")):
        if f.suffix == ".py" or (f / "__init__.py").is_file():
            out[f.stem] = f.parents[1].name
    for name in (
        "text",
        "voxcpm2",
    ):  # 1話の変換には選べないもの
        out.pop(name, None)
    return out


def setup_all(config: Config, log=print, models: bool = True) -> None:
    """設定にある adapter の環境とモデルを、すべて揃える"""
    done: set[str] = set()
    for stage, sc in config.stages.items():
        for name in needed_adapters(stage, sc.adapter):
            env = resolve_env(stage, name)
            if env.name not in done:
                setup_env(env, log)
                done.add(env.name)
    if models:
        for stage, sc in config.stages.items():
            for name in needed_adapters(stage, sc.adapter):
                log(f"[setup] {stage}: モデルを確認中 ({name})")
                fetch_models(stage, name, sc.params if name == sc.adapter else {}, log)
    log("[setup] 準備が終わりました")
