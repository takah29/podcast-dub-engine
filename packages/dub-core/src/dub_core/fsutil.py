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
    """置き換えを、電源断の後にも残す"""
    with contextlib.suppress(OSError):
        _fsync(path)


def write_atomic(path: str | Path, data: str | bytes, encoding: str = "utf-8") -> None:
    """一時ファイルに書いてから置き換える"""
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
    """src の中身をディスクに書き出してから、dst を置き換える"""
    src, dst = Path(src), Path(dst)
    _fsync(src)
    os.replace(src, dst)
    _fsync_dir(dst.parent)
