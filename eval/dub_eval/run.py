"""候補を同じ入力で1ステージずつ動かす共通部分。"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA, RUNS = ROOT / "data", ROOT / "runs"


def episodes() -> list[Path]:
    """評価に使う回(show notes と音声が揃っているもの)。"""
    from fetch_data import EPISODES

    return [DATA / show / date for show, date, _ in EPISODES]


def ep_name(ep: Path) -> str:
    return f"{ep.parent.name}_{ep.name}"


def candidates(stage: str) -> dict[str, dict]:
    return yaml.safe_load((ROOT / "candidates" / f"{stage}.yaml").read_text("utf-8"))


def link(src: Path, dst: Path) -> None:
    """上流の出力を、コピーせずに候補の作業ディレクトリへ渡す。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or not dst.samefile(src):
        dst.unlink(missing_ok=True)
        os.link(src, dst)


def stage(name: str, ep: Path, work: Path, conf: dict | None = None) -> dict | None:
    """`dub stage` を実行し、manifest の記録を返す。失敗したら None。"""
    work.mkdir(parents=True, exist_ok=True)
    cmd = ["uv", "run", "--no-sync", "--project", str(ROOT.parent), "dub", "stage", name]
    cmd += ["--audio", str(ep / "audio.mp3"), "--workdir", str(work), "--wait"]
    cmd += ["--meta", str(ep / "meta.json")]
    if conf:
        f = work / "config.yaml"
        f.write_text(yaml.safe_dump({"stages": {name: conf}}, allow_unicode=True), "utf-8")
        cmd += ["--config", str(f)]
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        print(f"失敗 {name} {work}: {r.stderr.strip()[-400:]}", flush=True)
        return None
    return json.loads((work / "manifest.json").read_text("utf-8"))["stages"][name]


def prepared(ep: Path) -> Path:
    """全候補が共有する prepare の出力。"""
    work = RUNS / "prepare" / ep_name(ep)
    stage("prepare", ep, work)
    return work
