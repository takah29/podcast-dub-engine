"""ステージ側(adapter)が使うインターフェース。ステージ環境のプロセス内で動く。"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .schemas import Meta, StageRequest, StageResult


class StageContext:
    def __init__(self, req: StageRequest):
        self.req = req
        self.workdir = Path(req.workdir)
        self.show_dir = Path(req.show_dir)
        self.source = Path(req.source) if req.source else None
        self.meta: Meta = req.meta
        self.result = StageResult()

    def path(self, *parts: str) -> Path:
        return self.workdir.joinpath(*parts)

    def log(self, msg: str) -> None:
        print(f"[{self.req.stage}] {msg}", flush=True)


class Adapter(ABC):
    """1つのモデル(または処理方法)。`DEFAULTS` が設定できるパラメータの一覧を兼ねる。"""

    DEFAULTS: dict[str, Any] = {}

    def __init__(self, params: dict[str, Any]):
        unknown = set(params) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"{type(self).__name__}: 未知のパラメータ {sorted(unknown)}")
        self.p = {**self.DEFAULTS, **params}

    def fetch(self, log) -> None:
        """使うモデルをダウンロードしておく(`dub setup` が呼ぶ)。モデルを使わないなら何もしない。"""

    @abstractmethod
    def run(self, ctx: StageContext) -> None:
        """入力ファイルを読み、出力ファイルを書く。記録したい値は ctx.result に入れる。"""


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--request")
    ap.add_argument("--result")
    ap.add_argument("--fetch", metavar="ADAPTER", help="モデルの取得だけを行う")
    ap.add_argument("--params", default="{}")
    a = ap.parse_args(argv)
    sys.path.insert(0, a.stage_dir)
    if a.fetch:
        mod = importlib.import_module(f"adapters.{a.fetch}")
        mod.AdapterImpl(json.loads(a.params)).fetch(lambda m: print(f"[setup] {m}", flush=True))
        return
    req = StageRequest.load(a.request)
    mod = importlib.import_module(f"adapters.{req.adapter}")
    ctx = StageContext(req)
    mod.AdapterImpl(req.params).run(ctx)
    ctx.result.save(a.result)
