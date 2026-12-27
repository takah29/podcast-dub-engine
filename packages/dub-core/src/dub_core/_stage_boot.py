# ステージ環境の python で実行される。`dub_core` だけを import できるようにする

import importlib.util
import sys
from pathlib import Path


def _load_core() -> None:
    """ステージの環境から、dub_core を読めるようにする"""
    pkg = Path(__file__).resolve().parent
    # 先頭に入る dub_core/ 自体を外す
    sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != pkg]
    spec = importlib.util.spec_from_file_location(
        "dub_core", pkg / "__init__.py", submodule_search_locations=[str(pkg)]
    )
    if spec is None or spec.loader is None:
        raise ImportError("dub_core を読み込めません")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dub_core"] = mod
    spec.loader.exec_module(mod)


if __name__ == "__main__":
    _load_core()
    from dub_core.stage_api import main

    main(sys.argv[1:])
