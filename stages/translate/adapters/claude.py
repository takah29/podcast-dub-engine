"""Claude API(任意)。認証は環境変数か `ant auth login` を SDK が自動で使う。"""

import anthropic
from dub_core.stage_api import StageContext

from ._common import COMMON_DEFAULTS, TranslateAdapter


class AdapterImpl(TranslateAdapter):
    DEFAULTS = {
        **COMMON_DEFAULTS,
        "model": "claude-opus-5-5",
        "effort": "high",
        "max_tokens": 32000,
    }

    def start(self, ctx: StageContext) -> str:
        self.client = anthropic.Anthropic()
        return self.p["model"]

    def ask(
        self,
        system: str,
        user: str,
        schema: dict,
        seed: int,
        think: bool = False,
        steady: bool = False,
    ) -> str:
        with self.client.beta.messages.stream(
            model=self.p["model"],
            max_tokens=self.p["max_tokens"],
            # 指示は毎回同じなのでキャッシュする
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": self.p["effort"],
                "format": {"type": "json_schema", "schema": schema},
            },
            # 安全分類器が誤って止めたときは、別のモデルで続ける
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as s:
            r = s.get_final_message()
        if r.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"Claude の応答が途中で終わりました: {r.stop_reason}")
        return next(b.text for b in r.content if b.type == "text")
