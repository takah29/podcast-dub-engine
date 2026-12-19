"""ステージ環境の python で直接実行される起動スクリプト。

`dub_core` だけを import できるようにする。PYTHONPATH にサービス側の site-packages を
足すと、ステージ環境のパッケージと混ざって衝突するため。
"""

import importlib.util
import sys
from pathlib import Path


def _load_core():
    pkg = Path(__file__).resolve().parent
    # スクリプト実行で先頭に入る dub_core/ 自体を外す(config 等が裸の名前で見えるのを防ぐ)
    sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != pkg]
    spec = importlib.util.spec_from_file_location(
        "dub_core", pkg / "__init__.py", submodule_search_locations=[str(pkg)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dub_core"] = mod
    spec.loader.exec_module(mod)


if __name__ == "__main__":
    _load_core()
    from dub_core.stage_api import main

    main(sys.argv[1:])
