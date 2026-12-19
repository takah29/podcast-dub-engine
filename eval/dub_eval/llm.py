"""判定に使うローカル LLM。翻訳の候補とは別系統のモデルを使う。"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from typing import Self

from dub_core.envs import clean_environ
from dub_core.paths import data_home
from huggingface_hub import hf_hub_download

REPO, FILE = "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-IQ4_XS.gguf"


class JudgeLLM:
    """`with JudgeLLM() as llm: llm.ask(...)`。バイナリは translate ステージが入れたものを使う。"""

    def __init__(self, repo: str = REPO, file: str = FILE, ctx: int = 8192) -> None:
        self.name, self.repo, self.file, self.ctx = f"{repo}/{file}", repo, file, ctx

    def __enter__(self) -> Self:
        server = next((data_home() / "llama.cpp").rglob("llama-server"))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.url = f"http://127.0.0.1:{s.getsockname()[1]}"
        libs = {str(p.parent) for p in server.parent.parent.rglob("*.so*")}
        env = {**clean_environ(), "LD_LIBRARY_PATH": os.pathsep.join(sorted(libs))}
        cmd = [str(server), "-m", hf_hub_download(self.repo, self.file), "-c", str(self.ctx)]
        cmd += ["--port", self.url.rsplit(":", 1)[1], "--parallel", "1", "--jinja"]
        self.proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError("判定用の llama-server が起動しません")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(1)
        raise RuntimeError("判定用の llama-server の準備が終わりません")

    def __exit__(self, *_) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=60)

    def ask(self, prompt: str) -> str:
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 1500,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["choices"][0]["message"]["content"] or ""
