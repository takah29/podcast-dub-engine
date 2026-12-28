from __future__ import annotations

from abc import abstractmethod

import numpy as np
import soundfile as sf
from dub_core.schemas import Asr, Diar, DiarSegment, Turn, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.speakers import recheck_speakers
from dub_core.stagelib.turns import TurnParams, assign_speakers, build_turns, move_speakers

COMMON_DEFAULTS = {
    "voice_model": "nvidia/speakerverification_en_titanet_large",  # 話者の見直しに使う。null なら見直さない
}
TURN_DEFAULTS = {
    "max_backchannel_words": 3,
    "max_backchannel_sec": 1.0,
    "max_gap_sec": 2.0,
    "max_turn_sec": 45.0,
    "keep_all_speech": False,
}


class DiarizeAdapter(Adapter):
    """話者を分け、単語をまとめて発話にする"""

    @abstractmethod
    def diarize(self, ctx: StageContext) -> tuple[str, list[DiarSegment]]:
        """(モデル名, 区間)。話者ラベルは何でもよい"""

    def run(self, ctx: StageContext) -> None:
        model, segs = self.diarize(ctx)
        # 話した順に S1, S2, … と付け直す
        names: dict[str, str] = {}
        for s in sorted(segs, key=lambda s: s.start):
            names.setdefault(s.speaker, f"S{len(names) + 1}")
        segs = sorted(
            (s.model_copy(update={"speaker": names[s.speaker]}) for s in segs),
            key=lambda s: s.start,
        )
        asr = Asr.load(ctx.path("asr.json"))
        words = assign_speakers([w for s in asr.segments for w in s.words], segs)
        params = TurnParams(**{k: self.p[k] for k in TURN_DEFAULTS})
        turns = build_turns(words, params)
        models = [model]
        if self.p.get("voice_model"):
            models.append(self.p["voice_model"])
            if moved := self._recheck(ctx, turns):
                segs, words = move_speakers(moved, segs, words)
                turns = build_turns(words, params)
        Diar(model=model, segments=segs).save(ctx.path("diar.json"))
        Turns(turns=turns, keep_all_speech=params.keep_all_speech).save(ctx.path("turns.json"))
        back = sum(t.kind == "backchannel" for t in turns)
        ctx.log(
            f"話者 {len({t.speaker for t in turns})} 人、発話 {len(turns) - back}、相づち {back}"
        )
        names = {t.speaker for t in turns}
        ctx.result.models = models
        ctx.result.metrics = {"speakers": len(names), "turns": len(turns), "backchannels": back}

    def _recheck(self, ctx: StageContext, turns: list[Turn]) -> list[tuple[float, float, str]]:
        """声の特徴から、話者の取り違えを見つける。(開始, 終了, 正しい話者)"""
        talk = [t for t in turns if t.kind == "speech"]
        if len({t.speaker for t in talk}) < 2:
            return []
        audio, sr = sf.read(ctx.path("audio_16k.wav"), dtype="float32")
        vectors = voice_vectors(
            self.p["voice_model"], [audio[int(t.start * sr) : int(t.end * sr)] for t in talk], sr
        )
        new = recheck_speakers([t.speaker for t in talk], vectors, [t.duration for t in talk])
        moved = []
        for t, s in zip(talk, new, strict=True):
            if s != t.speaker:
                ctx.log(f"話者を見直し: {t.start:.1f}秒 {t.speaker} → {s} {t.text[:40]}")
                moved.append((t.start, t.end, s))
        return moved


def voice_vectors(model: str, clips: list[np.ndarray], sr: int) -> list[np.ndarray | None]:
    """発話ごとの、声の特徴ベクトル(長さ1)。短すぎるものは None"""
    import torch
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    net = EncDecSpeakerLabelModel.from_pretrained(model).eval().cuda()
    out: list[np.ndarray | None] = []
    for x in clips:
        if len(x) < sr * 0.5:
            out.append(None)
            continue
        with torch.inference_mode():
            _, e = net.forward(
                input_signal=torch.from_numpy(x)[None].cuda(),
                input_signal_length=torch.tensor([len(x)]).cuda(),
            )
        v = e[0].float().cpu().numpy()
        out.append(v / np.linalg.norm(v))
    return out
