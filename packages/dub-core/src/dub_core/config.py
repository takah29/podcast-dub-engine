from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .paths import bundle_root


class StageConfig(BaseModel):
    """1ステージの adapter とパラメータ"""

    model_config = ConfigDict(extra="forbid")
    adapter: str
    params: dict[str, Any] = Field(default_factory=dict)


class Config(BaseModel):
    """全ステージの設定"""

    model_config = ConfigDict(extra="forbid")
    stages: dict[str, StageConfig]


def digest(obj: Any) -> str:
    """キー順によらないハッシュ"""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _merge(base: dict, over: dict) -> dict:
    """既定の設定に、差分の設定を重ねる"""
    out = dict(base)
    for name, o in over.items():
        o = o or {}
        b = base.get(name)
        same = b is not None and o.get("adapter", b["adapter"]) == b["adapter"]
        if same:
            # 同じ adapter なら、差分だけを重ねる
            out[name] = {
                "adapter": b["adapter"],
                "params": {**(b.get("params") or {}), **(o.get("params") or {})},
            }
        else:
            # adapter を替えたら、前のパラメータは引き継がない
            out[name] = o
    return out


def _default() -> dict:
    return yaml.safe_load((bundle_root() / "configs" / "default.yaml").read_text("utf-8"))


def load_config(path: str | Path | None = None) -> Config:
    """既定の設定に、`path` の設定を重ねる"""
    base = _default()
    if path:
        over = yaml.safe_load(Path(path).read_text("utf-8")) or {}
        unknown = set(over) - {"stages"}
        if unknown:
            raise ValueError(f"config に未知のキーがあります: {sorted(unknown)}")
        stages = over.get("stages") or {}
        extra = set(stages) - set(base["stages"])
        if extra:
            raise ValueError(f"config に未知のステージがあります: {sorted(extra)}")
        base = {"stages": _merge(base["stages"], stages)}
    return Config.model_validate(base)
