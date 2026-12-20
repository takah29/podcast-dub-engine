"""手本の区間選び。"""

import importlib.util
from pathlib import Path

import numpy as np

_path = Path(__file__).resolve().parents[2] / "stages" / "refs" / "adapters" / "select.py"
_spec = importlib.util.spec_from_file_location("refs_select", _path)
select = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(select)


def test_snr_of_too_short_clip_is_zero():
    # 公式文字起こしの語は長さ 0 のことがあり、20ms に満たない区間が来る
    assert select.snr_db(np.zeros(100, dtype=np.float32), 16000) == 0.0
    x = np.r_[np.zeros(1600), np.sin(np.arange(16000) * 0.2)].astype(np.float32)
    assert select.snr_db(x, 16000) > 30
