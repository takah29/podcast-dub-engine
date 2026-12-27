from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import soundfile as sf
from dub_core.fsutil import replace_durably, write_atomic
from dub_core.schemas import Ref, TtsSegment, TtsTry
from dub_core.stagelib.cer import reading_cer

from ._audio import CUT_LEVEL, end_level, too_long, trim_silence
from ._gpu import with_memory
from ._model import Job, TtsModel
from ._spawn import hear

# 音声を変えない設定。使い回しの鍵に含めない
NOT_IN_KEY = {"voices", "default_voice", "chain"}
CUT_RETRIES = 2  # 途切れた文を読み直す回数
CACHE = "tts/_cache.json"  # 文ごとの記録(鍵と結果)


class Reader:
    """全文を読んでから、まとめて聞き取って検査し、読み違えた文だけを読み直す。
    不合格のままでも、いちばん良かったものを使う
    """

    def __init__(self, tts: TtsModel, jobs: list[Job], standard: dict[str, Ref]):
        """standard: 話者 → 標準音声の手本"""
        self.tts, self.ctx, self.p = tts, tts.ctx, tts.p
        self.jobs, self.standard = jobs, standard
        self.rels = [f"tts/{j.utt_id}_{j.index:02d}.wav" for j in jobs]
        self.done: list[dict] = []  # 文ごとの記録。jobs と同じ並び

    def read(self) -> list[TtsSegment]:
        self.ctx.path("tts").mkdir(exist_ok=True)
        self.done = self._reusable()
        self._save()
        loaded = True
        for n in range(self.p["max_retries"] + 1):
            todo = [i for i, r in enumerate(self.done) if not r["segment"]]
            read = [i for i in todo if len(self.done[i]["tries"]) == n]
            if read and not loaded:
                self.tts.load(self.ctx)
                loaded = True
            for k, i in enumerate(read, 1):
                self._read_once(i, n)
                if k % 10 == 0 or k == len(read):
                    step = f"読み直し({n}回目) " if n else ""
                    self.ctx.log(f"{step}{k}/{len(read)} 文")
            unheard = [
                (i, k)
                for i in todo
                for k, t in enumerate(self.done[i]["tries"])
                if t["heard"] is None
            ]
            if unheard:
                self.tts.unload()
                loaded = False
                self._check(unheard)
            for i in todo:
                self._settle(i)
            self._save()
        self._remove_unused()
        return [TtsSegment.model_validate(r["segment"]) for r in self.done]

    def _reusable(self) -> list[dict]:
        """前回の記録のうち、鍵と音声がそろっているもの。ほかは空の記録にする"""
        cache, out = self._load(), []
        for rel, key in zip(self.rels, self._keys(), strict=True):
            r = cache.get(rel)
            if r and r["key"] == key and all(self.ctx.path(p).exists() for p in files(rel, r)):
                out.append(r)
            else:
                out.append({"key": key, "tries": [], "segment": None})
        return out

    def _load(self) -> dict[str, dict]:
        """前回の記録。壊れていれば空"""
        path = self.ctx.path(CACHE)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text("utf-8"))
        except ValueError:  # 壊れた記録
            self.ctx.log("文ごとの記録が壊れているので、すべての文を作り直します")
            return {}

    def _save(self) -> None:
        cache = dict(zip(self.rels, self.done, strict=True))
        write_atomic(self.ctx.path(CACHE), json.dumps(cache, ensure_ascii=False))

    def _keys(self) -> list[str]:
        """文ごとの使い回しの鍵。続けて読む前の文の鍵も含む"""
        p = {k: v for k, v in self.p.items() if k not in NOT_IN_KEY}
        # 記録の形が違うものは使わない
        fields = sorted(TtsSegment.model_fields) + sorted(TtsTry.model_fields)
        out: list[str] = []
        for job in self.jobs:
            ref = self.ctx.path(job.ref.path).read_bytes() if job.ref.path else b""
            raw = json.dumps([self.tts.name, job.text, job.ref.text, p, fields], sort_keys=True)
            raw += job.style
            if job.prev is not None:
                raw += self.jobs[job.prev].text + out[job.prev]
            out.append(hashlib.sha256(raw.encode() + ref).hexdigest())
        return out

    def _read_once(self, i: int, n: int) -> None:
        """1文を読む。途切れたら、すぐに読み直す"""
        job, prev = self.jobs[i], self._prev(self.jobs[i])
        ref_path = self.ctx.path(job.ref.path)
        best: np.ndarray | None = None
        level = float("inf")
        for cuts in range(CUT_RETRIES + 1):
            # 検査のあとの読み直しと、乱数を変える
            seed = self.p["seed"] + n + cuts * (self.p["max_retries"] + 1)
            x, sr = with_memory(self.tts.synthesize, job, ref_path, seed, prev)
            x = trim_silence(x, sr)
            if (e := end_level(x, sr)) < level:
                best, level = x, e
            if e <= CUT_LEVEL:
                break
        else:
            cuts += 1  # どれも途切れたら、終わりが一番静かなものを使う
        sf.write(self.ctx.path(try_path(self.rels[i], n)), best, sr)
        self.done[i]["tries"].append(TtsTry(duration=len(best) / sr, cuts=cuts).model_dump())
        self._save()

    def _prev(self, job: Job) -> tuple[str, str] | None:
        """続きとして読ませる、前の文の(音声, 文)"""
        if job.prev is None:
            return None
        text = self.jobs[job.prev].text
        path = best_path(self.rels[job.prev], self.done[job.prev])
        # 息やうなり声の付いたものには続けない
        if too_long(text, sf.info(self.ctx.path(path)).duration):
            return None
        return path, text

    def _check(self, unheard: list[tuple[int, int]]) -> None:
        """(文の番号, 読んだ回)の音声を聞き取り、読みの違いを記録する"""
        paths = [try_path(self.rels[i], n) for i, n in unheard]
        texts = hear(self.ctx, self.p["judge"], paths)
        for (i, n), heard in zip(unheard, texts, strict=True):
            text, t = self.jobs[i].text, self.done[i]["tries"][n]
            c = reading_cer(text, heard)
            why = [f"読みの違い {c:.0%}"]
            if too_long(text, t["duration"]):
                c += 0.5  # 息やうなり声が付いている
                why.append("長すぎる")
            t.update(heard=heard, cer=c, why="、".join(why))

    def _settle(self, i: int) -> None:
        """使う音声を決めて記録する。読み直すなら、何もしない"""
        job, rel, tries = self.jobs[i], self.rels[i], self.done[i]["tries"]
        best = min(range(len(tries)), key=lambda n: tries[n]["cer"])
        t = tries[best]
        if t["cer"] > self.p["cer_target"] and len(tries) <= self.p["max_retries"]:
            return
        status = "ok" if t["cer"] <= self.p["cer_threshold"] else "failed"
        if status == "failed":
            self.ctx.log(f"{rel}: {len(tries)} 回読んでも不合格({t['why']})「{t['heard']}」")
        elif job.ref is self.standard.get(job.ref.speaker):
            status = "fallback"  # 標準音声で読む話者
        tmp = self.ctx.path("tts", "_best.wav")
        shutil.copyfile(self.ctx.path(try_path(rel, best)), tmp)
        replace_durably(tmp, self.ctx.path(rel))
        self.done[i]["segment"] = TtsSegment(
            utt_id=job.utt_id,
            index=job.index,
            text=job.text,
            path=rel,
            duration=t["duration"],
            cer=t["cer"],
            heard=t["heard"],
            attempts=len(tries),
            status=status,
            tries=[TtsTry.model_validate(x) for x in tries],
        ).model_dump()

    def _remove_unused(self) -> None:
        """使わなかった音声を消す"""
        keep = {*self.rels, CACHE}
        for f in self.ctx.path("tts").iterdir():
            if f"tts/{f.name}" not in keep:
                f.unlink()


def try_path(rel: str, n: int) -> str:
    """n 回目に読んだ音声"""
    return f"{rel.removesuffix('.wav')}.{n}.wav"


def files(rel: str, r: dict) -> list[str]:
    """記録が指す音声"""
    return [rel] if r["segment"] else [try_path(rel, n) for n in range(len(r["tries"]))]


def best_path(rel: str, r: dict) -> str:
    """一番良い音声。検査がまだなら、最初に読んだもの"""
    if r["segment"]:
        return rel
    cers = [float("inf") if t["cer"] is None else t["cer"] for t in r["tries"]]
    return try_path(rel, cers.index(min(cers)))
