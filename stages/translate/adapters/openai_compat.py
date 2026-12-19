"""起動済みの OpenAI 互換サーバー(llama.cpp / vLLM など)に問い合わせる。"""

import os

from dub_core.stage_api import StageContext
from openai import OpenAI

from ._common import COMMON_DEFAULTS, TranslateAdapter


class AdapterImpl(TranslateAdapter):
    DEFAULTS = {
        **COMMON_DEFAULTS,
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "default",
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 8192,
        "thinking": False,
        "timeout": 1800,
    }

    def start(self, ctx: StageContext) -> str:
        self._connect(self.p["base_url"])
        return self.p["model"]

    def _connect(self, url: str) -> None:
        key = os.environ.get("OPENAI_API_KEY") or "none"
        self.client = OpenAI(base_url=url, api_key=key, timeout=self.p["timeout"])

    def ask(self, system: str, user: str, schema: dict, seed: int) -> str:
        r = self.client.chat.completions.create(
            model=self.p["model"],
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.p["temperature"],
            top_p=self.p["top_p"],
            # 考えさせると終わらないことがあるので、審査では短めに打ち切る
            max_tokens=min(self.p["max_tokens"], 3000) if self.thinking else self.p["max_tokens"],
            seed=seed,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "out", "strict": True, "schema": schema},
            },
            extra_body={
                "chat_template_kwargs": {"enable_thinking": self.thinking or self.p["thinking"]}
            },
        )
        return r.choices[0].message.content or ""
