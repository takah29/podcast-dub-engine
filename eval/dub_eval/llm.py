from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Self

from dub_core.envs import clean_environ
from dub_core.paths import data_home
from huggingface_hub import hf_hub_download

REPO, FILE = "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-IQ4_XS.gguf"


class JudgeLLM:
    """採点に使う LLM。with で起動と終了をする"""

    def __init__(
        self, repo: str = REPO, file: str = FILE, ctx: int = 8192, cache: Path | None = None
    ) -> None:
        """cache を渡すと、応答を保存して再利用する"""
        self.cache = cache
        self.saved: dict[str, str] = {}
        self.asked: set[str] = set()
        if cache and cache.exists():
            self.saved = dict(json.loads(x) for x in cache.read_text("utf-8").splitlines())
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
        """同じ質問が続いたら、温度を上げて聞き直す"""
        key = hashlib.sha256(f"{self.name}\n{prompt}".encode()).hexdigest()
        if key in self.saved:
            self.asked.add(key)
            return self.saved.pop(key)
        out = self._ask(prompt, 0.7 if key in self.asked else 0)
        self.asked.add(key)
        if self.cache:
            with self.cache.open("a", encoding="utf-8") as f:
                f.write(json.dumps([key, out], ensure_ascii=False) + "\n")
        return out

    def _ask(self, prompt: str, temperature: float) -> str:
        """同じ質問には保存した応答を返す"""
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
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
