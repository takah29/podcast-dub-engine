"""途中で止まっても、壊れたファイルを残さない書き込み。

いつ止められても(SIGTERM や電源断)、ファイルは前の内容か新しい内容のどちらかになる。
標準ライブラリだけを使う(`dub_core.schemas` から読み込むので、軽く保つ)。
`stagelib/` には置かない。そこを変えると全ステージの作り直しの判定が変わるため。
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    """置き換えを電源断の後にも残す。ディレクトリを開けない環境では何もしない。"""
    with contextlib.suppress(OSError):
        _fsync(path)


def write_atomic(path: str | Path, data: str | bytes, encoding: str = "utf-8") -> None:
    """一時ファイルに書いてから置き換える。書き込みの途中で止まっても、元の内容が残る。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        if isinstance(data, str):
            tmp.write_text(data, encoding=encoding)
        else:
            tmp.write_bytes(data)
        replace_durably(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def replace_durably(src: str | Path, dst: str | Path) -> None:
    """src の中身をディスクに書き出してから、dst を src で置き換える。

    電源が切れても、置き換えの後のファイルが空になったり、後の置き換えより遅れて残ったりしない。
    """
    src, dst = Path(src), Path(dst)
    _fsync(src)
    os.replace(src, dst)
    _fsync_dir(dst.parent)
