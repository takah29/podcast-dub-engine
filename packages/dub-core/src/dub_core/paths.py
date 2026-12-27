from __future__ import annotations

import os
from pathlib import Path

from . import __version__

_PKG = Path(__file__).resolve().parent


def bundle_root() -> Path:
    """`stages/` と `configs/` を含むディレクトリ"""
    bundled = _PKG / "_bundle"
    if (bundled / "stages").is_dir():
        return bundled
    for p in _PKG.parents:
        if (p / "stages").is_dir() and (p / "configs").is_dir():
            return p
    raise FileNotFoundError("ステージ定義 (stages/) が見つかりません")


def data_home() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(base).expanduser() / "dub"


def env_root() -> Path:
    return data_home() / "envs" / __version__


def selected_path() -> Path:
    return data_home() / "selected.yaml"


def lock_path() -> Path:
    return data_home() / "run.lock"
