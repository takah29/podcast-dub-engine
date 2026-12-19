"""ステージのプロセス(子孫を含む)が使う VRAM の最大値を、外から計測する。

torch 以外(ctranslate2, llama.cpp など)の使用量も数えるため nvidia-smi を使う。
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from pathlib import Path


def _descendants(root: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                stat = (p / "stat").read_text()
            except OSError:
                continue
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            children.setdefault(ppid, []).append(int(p.name))
    out, todo = set(), [root]
    while todo:
        pid = todo.pop()
        out.add(pid)
        todo += children.get(pid, [])
    return out


class VramMonitor(threading.Thread):
    def __init__(self, pid: int, interval: float = 0.5):
        super().__init__(daemon=True)
        self.pid, self.interval = pid, interval
        self.peak_mb: int | None = None
        self._stop_event = threading.Event()

    def run(self) -> None:
        if not shutil.which("nvidia-smi"):
            return
        cmd = ["nvidia-smi", "--query-compute-apps=pid,used_memory"]
        cmd.append("--format=csv,noheader,nounits")
        while not self._stop_event.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
                pids = _descendants(self.pid)
                used = 0
                for line in out.splitlines():
                    pid, _, mb = line.partition(",")
                    if pid.strip().isdigit() and int(pid) in pids and mb.strip().isdigit():
                        used += int(mb)
                self.peak_mb = max(self.peak_mb or 0, used)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self._stop_event.wait(self.interval)

    def stop(self) -> int | None:
        self._stop_event.set()
        self.join(timeout=15)
        return self.peak_mb
