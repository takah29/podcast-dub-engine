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


class LlamaServer:
    """llama-server を1つ起動して、使い終わったら止める。"""

    def __init__(
        self, ctx: StageContext, repo: str, file: str, ctx_size: int, extra=(), parallel: int = 1
    ) -> None:
        server = install(ctx.log)
        model = hf_hub_download(repo, file)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        libs = {str(p.parent) for p in server.parent.parent.rglob("*.so*")}
        env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(sorted(libs))}
        cmd = [str(server), "-m", model, "--host", "127.0.0.1", "--port", str(port)]
        cmd += ["-c", str(ctx_size), "--parallel", str(parallel), "--kv-unified", "--jinja"]
        cmd += ["--reasoning-budget-message", "\n\n考えるのはここまでにして、結論を出す。\n"]
        cmd += [str(a) for a in extra]
        self.log_file = ctx.path("logs", "llama-server.log").open("a")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log_file, stderr=subprocess.STDOUT)
        self.url = f"http://127.0.0.1:{port}"
        self.name = f"{repo}/{file} (llama.cpp {BUILD})"
        try:
            self._wait()
        except BaseException:
            self.stop()
            raise

    def _wait(self) -> None:
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server が起動しません(logs/llama-server.log を参照)")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(1)
        raise RuntimeError("llama-server の準備が終わりません")

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=60)
        self.log_file.close()


class AdapterImpl(OpenAICompat):
    DEFAULTS = {
        **{k: v for k, v in OpenAICompat.DEFAULTS.items() if k not in ("base_url", "model")},
        "repo": "",
        "file": "",
        "ctx_size": 49152,
        "extra_args": [],
        "parallel": 6,  # 見直しと審査を同時に流す数。文脈の長さは全体で ctx_size を分け合う
    }
    server: LlamaServer | None = None

    def fetch(self, log) -> None:
        install(log)
        hf_hub_download(self.p["repo"], self.p["file"])

    def start(self, ctx: StageContext) -> str:
        p = self.p
        self.server = LlamaServer(
            ctx, p["repo"], p["file"], p["ctx_size"], p["extra_args"], p["parallel"]
        )
        self.p["model"] = p["file"]
        self._connect(f"{self.server.url}/v1")
        return self.server.name

    def stop(self) -> None:
        if self.server:
            self.server.stop()
            self.server = None
