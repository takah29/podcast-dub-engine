"""GPU のメモリの扱い。読み上げと聞き取りの、どちらの環境でも使う。"""

import gc
import time


def free_gpu_memory() -> None:
    """PyTorch が次のために取っておいている、使っていない GPU メモリを返させる。"""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def with_memory(fn, *args):
    """GPU のメモリが足りなければ、空けてやり直す。画面表示など、ほかのソフトと分け合っているため。"""
    for wait in (0, 20, None):
        try:
            return fn(*args)
        except RuntimeError as e:
            if wait is None or "out of memory" not in str(e):
                raise
        # except の中では、失敗した処理のデータがまだ残っている
        free_gpu_memory()
        time.sleep(wait)
