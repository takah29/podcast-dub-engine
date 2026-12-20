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
        "think_budget": 1500,
        "timeout": 1800,
        "parallel": 1,  # 同時に問い合わせる数。サーバーが並列処理に対応していれば増やせる
    }

    def start(self, ctx: StageContext) -> str:
        self._connect(self.p["base_url"])
        return self.p["model"]

    def _connect(self, url: str) -> None:
        self.workers = self.p["parallel"]
        key = os.environ.get("OPENAI_API_KEY") or "none"
        self.client = OpenAI(base_url=url, api_key=key, timeout=self.p["timeout"])

    def ask(
        self,
        system: str,
        user: str,
        schema: dict,
        seed: int,
        think: bool = False,
        steady: bool = False,
    ) -> str:
        r = self.client.chat.completions.create(
            model=self.p["model"],
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0 if steady else self.p["temperature"],
            top_p=self.p["top_p"],
            max_tokens=self.p["max_tokens"],
            seed=seed,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "out", "strict": True, "schema": schema},
            },
            extra_body={
                "chat_template_kwargs": {"enable_thinking": think or self.p["thinking"]},
                # 考えが終わらないことがあるので、ここまで来たら結論を出させる(llama.cpp の拡張)
                "thinking_budget_tokens": self.p["think_budget"],
            },
        )
        return r.choices[0].message.content or ""
