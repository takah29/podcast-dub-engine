"""ローカル LLM を llama.cpp で動かす。サーバーの起動と停止もこの adapter が行う。

llama.cpp は公式のビルド済みバイナリ(版とハッシュを固定)を初回に取得する。
VRAM に載りきらない MoE モデルは、一部の層を自動で CPU に置く。
"""

import hashlib
import os
import socket
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

from dub_core.paths import data_home
from dub_core.stage_api import StageContext
from huggingface_hub import hf_hub_download

from .openai_compat import AdapterImpl as OpenAICompat

BUILD = "b13504"
ASSETS = {
    f"llama-{BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz": "a44294dfa9f892180422f3c79809edf807c01fc5aaab0d0aa076420c74251273",
    f"cudart-llama-{BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz": "86ce5fa1c91863c29ff8f165cd4e039cc44c0921e788356e0083c4b46272cea6",
}


def install(log) -> Path:
    """llama-server の場所を返す。無ければ取得して展開する。"""
    root = data_home() / "llama.cpp" / BUILD
    if not (root / ".ready").exists():
        root.mkdir(parents=True, exist_ok=True)
        for name, sha in ASSETS.items():
            log(f"llama.cpp を取得中: {name}")
            f = root / name
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{name}"
            urllib.request.urlretrieve(url, f)
            with f.open("rb") as fp:
                if hashlib.file_digest(fp, "sha256").hexdigest() != sha:
                    f.unlink()
                    raise RuntimeError(f"{name} のハッシュが合いません")
            with tarfile.open(f) as t:
                t.extractall(root, filter="data")
            f.unlink()
        (root / ".ready").touch()
    return next(root.rglob("llama-server"))


class AdapterImpl(OpenAICompat):
    DEFAULTS = {
        **{k: v for k, v in OpenAICompat.DEFAULTS.items() if k not in ("base_url", "model")},
        "repo": "",
        "file": "",
        "ctx_size": 49152,
        "extra_args": [],
    }

    def start(self, ctx: StageContext) -> str:
        server = install(ctx.log)
        model = hf_hub_download(self.p["repo"], self.p["file"])
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        libs = {str(p.parent) for p in server.parent.parent.rglob("*.so*")}
        env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(sorted(libs))}
        cmd = [str(server), "-m", model, "--host", "127.0.0.1", "--port", str(port)]
        cmd += ["-c", str(self.p["ctx_size"]), "--parallel", "1", "--jinja"]
        cmd += [str(a) for a in self.p["extra_args"]]
        self.log_file = ctx.path("logs", "llama-server.log").open("w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log_file, stderr=subprocess.STDOUT)
        self.p["model"] = self.p["file"]
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server が起動しません(logs/llama-server.log を参照)")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("llama-server の準備が終わりません")
        self._connect(f"http://127.0.0.1:{port}/v1")
        return f"{self.p['repo']}/{self.p['file']} (llama.cpp {BUILD})"

    def stop(self) -> None:
        if getattr(self, "proc", None):
            self.proc.terminate()
            self.proc.wait(timeout=60)
            self.log_file.close()
