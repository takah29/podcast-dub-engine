from __future__ import annotations

import json
import math
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor

from dub_core.stage_api import Adapter, StageContext

MAX_LOGGED = 2000  # 使えなかった答えをログに残す字数


def split_script(lines: list[str], limit: int) -> list[range]:
    """台本の行を、およそ limit 字までの、同じくらいの長さに分ける(行の番号の範囲)"""
    total = sum(len(x) + 1 for x in lines)
    each = total / max(1, math.ceil(total / limit))
    out, start, size = [], 0, 0
    for i, x in enumerate(lines):
        if i > start and size + (len(x) + 1) / 2 > each:
            out.append(range(start, i))
            start, size = i, 0
        size += len(x) + 1
    return [*out, range(start, len(lines))] if lines else []


class BadAnswerError(RuntimeError):
    """聞き直しても、LLM が使える形で答えなかった"""


class LlmAdapter(Adapter):
    """LLM への問い合わせ。問い合わせ方(start と ask)は、各 adapter が実装する"""

    workers = 1  # 同時に問い合わせる数
    repairs = 0  # 聞き直した回数
    unpolished = 0  # 下訳のまま使った発話の数

    @abstractmethod
    def start(self, ctx: StageContext) -> str:
        """準備をして、モデル名を返す"""

    def stop(self) -> None:
        """後始末"""

    @abstractmethod
    def ask(
        self,
        system: str,
        user: str,
        schema: dict,
        seed: int,
        steady: bool = False,
    ) -> str:
        """schema に沿った JSON の文字列を返す。steady なら、乱数を使わない"""

    def map(self, fn, items: list, step: str = "") -> list:
        """問い合わせを並列に流す。結果は items の順。step を渡せば、進み具合をログに出す"""
        out: list = []
        if step and items:
            self.ctx.log(f"{step} 0/{len(items)} 件")
        with ThreadPoolExecutor(self.workers) as ex:
            for r in ex.map(fn, items):
                out.append(r)
                if step and (len(out) % 10 == 0 or len(out) == len(items)):
                    self.ctx.log(f"{step} {len(out)}/{len(items)} 件")
        return out

    def ask_json(
        self, system: str, user: str, schema: dict, check, seed: int = 0, steady: bool = False
    ) -> dict:
        """形と内容を確かめ、だめなら指摘を添えて聞き直す。steady なら、最初の1回は乱数を使わない"""
        note, last, before = "", None, None
        answers: list[str] = []
        for n in range(self.p["retries"] + 1):
            raw = self.ask(system, user + note, schema, seed + n, steady=steady and n == 0)
            try:
                d = json.loads(raw)
                missing = set(schema["required"]) - set(d)
                problem = f"キーが足りません: {missing}" if missing else check(d)
                last = d if not missing else last
            except ValueError as e:
                problem = f"JSON として読めません: {e}"
            if not problem:
                return d
            answers.append(raw)
            self.repairs += 1
            self.ctx.log(f"聞き直し: {problem}")
            note = f"\n\n前回の出力の問題: {problem}"
            # 同じ英単語の指摘が続いたら、そのまま使う
            minor = last is not None and "英単語" in problem
            if minor and (problem == before or n == self.p["retries"]):
                return last
            before = problem
        for n, raw in enumerate(answers, 1):
            self.ctx.log(f"使えなかった答え {n}: {' '.join(raw.split())[:MAX_LOGGED]}")
        raise BadAnswerError(f"翻訳 LLM の出力を直せませんでした: {problem}")

    def info(self, notes: bool = True) -> str:
        """番組と回の情報を、質問に添える形にする"""
        m = self.ctx.meta
        rows = (("番組", m.show), ("回", m.title), ("紹介文", m.show_notes if notes else ""))
        return "\n".join(f"{k}: {v}" for k, v in rows if v) or "(番組情報なし)"
