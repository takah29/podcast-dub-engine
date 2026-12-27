import gc
import time


def free_gpu_memory() -> None:
    """PyTorch が確保したままの、使っていない GPU メモリを返させる"""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def with_memory(fn, *args):
    """GPU のメモリが足りなければ、空けてやり直す"""
    for wait in (0, 20, None):
        try:
            return fn(*args)
        except RuntimeError as e:
            if wait is None or "out of memory" not in str(e):
                raise
        # except の中では、失敗した処理のデータが残っている
        free_gpu_memory()
        time.sleep(wait)
