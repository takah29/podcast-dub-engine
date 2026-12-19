"""話者分離の結果から turns.json を作る共通部分。"""

from __future__ import annotations

from abc import abstractmethod

from dub_core.schemas import Asr, Diar, DiarSegment, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.turns import TurnParams, assign_speakers, build_turns

TURN_DEFAULTS = {
    "max_backchannel_words": 3,
    "max_backchannel_sec": 1.0,
    "max_gap_sec": 2.0,
    "max_turn_sec": 45.0,
}


class DiarizeAdapter(Adapter):
    @abstractmethod
    def diarize(self, ctx: StageContext) -> tuple[str, list[DiarSegment]]:
        """(モデル名, 区間)。話者ラベルは何でもよい。"""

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
        Diar(model=model, segments=segs).save(ctx.path("diar.json"))
        asr = Asr.load(ctx.path("asr.json"))
        words = assign_speakers([w for s in asr.segments for w in s.words], segs)
        turns = build_turns(words, TurnParams(**{k: self.p[k] for k in TURN_DEFAULTS}))
        Turns(turns=turns).save(ctx.path("turns.json"))
        back = sum(t.kind == "backchannel" for t in turns)
        ctx.log(f"話者 {len(names)} 人、発話 {len(turns) - back}、相づち {back}")
        ctx.result.models = [model]
        ctx.result.metrics = {"speakers": len(names), "turns": len(turns), "backchannels": back}
