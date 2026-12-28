from __future__ import annotations

from dub_core.schemas import Qc, Ref, Refs, Translation, TtsSegment, Turns
from dub_core.stage_api import StageContext
from dub_core.stagelib.jatext import split_sentences

from ._model import Job, TtsModel
from ._reader import Reader
from ._voices import fill_presets, given_voices, standard_refs, voice_ref


class TtsAdapter(TtsModel):
    """翻訳を1文ずつ読み上げる"""

    def run(self, ctx: StageContext) -> None:
        self.ctx = ctx
        speaker = {t.id: t.speaker for t in Turns.load(ctx.path("turns.json")).turns}
        tr = Translation.load(ctx.path("translation.json"))
        names = {s.speaker: s.name for s in tr.speakers if s.name}
        weight: dict[str, float] = {}  # 話者 → 話す量
        for it in tr.items:
            if not it.skip:
                weight[speaker[it.id]] = weight.get(speaker[it.id], 0) + len(it.ja)
        refs = {r.speaker: r for r in Refs.load(ctx.path("refs.json")).refs if r.speaker in weight}
        refs, voices, standard = self._prepare(refs, names, weight)
        jobs = self._jobs(tr, speaker, refs, voices)
        self._report(Reader(self, jobs, standard).read())

    def _prepare(
        self, refs: dict[str, Ref], names: dict[str, str], weight: dict[str, float]
    ) -> tuple[dict[str, Ref], dict[str, dict], dict[str, Ref]]:
        """モデルを読み込み、話者ごとの手本、声の指定、標準音声を決める"""
        voices = given_voices(self, sorted(refs), names)
        if self.p["default_voice"] not in ("preset", "original"):
            raise ValueError("default_voice は preset か original で指定してください")
        if self.p["default_voice"] == "preset":
            fill_presets(self, voices, refs, names, weight)
        standard = standard_refs(self, refs, voices, weight)
        for spk, ref in standard.items():
            if not refs[spk].path:
                self.ctx.log(f"{names.get(spk) or spk}: 手本が無いので、標準音声で読みます")
                refs[spk] = ref
        originals = {k: refs[k] for k, std in standard.items() if refs[k] is not std}
        if originals:
            refs |= self.original_refs(originals)
        self.name = self.load(self.ctx)
        for spk, v in voices.items():
            if v.get("preset") or v.get("ref") or v.get("design"):
                refs[spk] = voice_ref(self, spk, v)
        return refs, voices, standard

    def _jobs(
        self, tr: Translation, speaker: dict[str, str], refs: dict[str, Ref], voices: dict
    ) -> list[Job]:
        """読み上げる文の一覧"""
        jobs: list[Job] = []
        for it in tr.items:
            if it.skip:
                continue
            spk, first = speaker[it.id], len(jobs)
            style = voices.get(spk, {}).get("style", "")
            texts = split_sentences(it.ja, self.p["max_chars"], self.p["min_chars"])
            for i, text in enumerate(texts):
                job = Job(it.id, i, text, refs[spk], style)
                if self.p.get("chain") and i:
                    # 前の文の音声に続けて読ませる
                    job.prev = first if self.p["chain"] == "first" else len(jobs) - 1
                jobs.append(job)
        return jobs

    def _report(self, segments: list[TtsSegment]) -> None:
        """検査の結果をまとめる"""
        ctx, judge = self.ctx, self.p["judge"]
        Qc(model=self.name, judge=judge, threshold=self.p["cer_threshold"], segments=segments).save(
            ctx.path("qc.json")
        )
        bad = [s for s in segments if s.status == "failed"]
        for s in bad:
            ctx.log(f"往復チェック不合格 {s.path} CER={s.cer}")
        ctx.result.models = [self.name, judge]
        ctx.result.fallbacks = sum(s.status == "fallback" for s in segments)
        ctx.result.metrics = {
            "segments": len(segments),
            "failed": len(bad),
            "retried": sum(s.attempts > 1 for s in segments),
            "mean_cer": round(sum(s.cer or 0 for s in segments) / max(len(segments), 1), 4),
            "duration": round(sum(s.duration for s in segments), 1),
        }
