"""ASR adapter の共通部分: VAD の無音位置で区切って認識させる。"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator

import numpy as np
import soundfile as sf
from dub_core.schemas import Asr, AsrSegment, Span, Vad, Word
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.chunking import speech_chunks

SR = 16000


class ChunkedAsr(Adapter):
    max_chunk_sec = 28.0

    @abstractmethod
    def load(self, ctx: StageContext) -> str:
        """モデルを読み込み、モデル名を返す。"""

    @abstractmethod
    def transcribe(self, audio: np.ndarray) -> list[Word]:
        """1区間を認識する。時刻は区間の先頭からの秒。"""

    def chunks(self, ctx: StageContext) -> Iterator[tuple[Span, np.ndarray]]:
        audio, _ = sf.read(ctx.path("audio_16k.wav"), dtype="float32")
        vad = Vad.load(ctx.path("vad.json"))
        for c in speech_chunks(vad.segments, self.max_chunk_sec):
            end = min(c.end, vad.duration)
            yield Span(start=c.start, end=end), audio[int(c.start * SR) : int(end * SR)]

    def run(self, ctx: StageContext) -> None:
        if ctx.meta.transcript_path:
            ctx.log("注意: 公式文字起こしの利用は未実装。音声認識の結果を使います")
        name = self.load(ctx)
        segs = []
        todo = list(self.chunks(ctx))
        for i, (span, audio) in enumerate(todo, 1):
            words = [
                Word(text=w.text.strip(), start=w.start + span.start, end=w.end + span.start)
                for w in self.transcribe(audio)
                if w.text.strip()
            ]
            if words:
                text = " ".join(w.text for w in words)
                segs.append(
                    AsrSegment(start=words[0].start, end=words[-1].end, text=text, words=words)
                )
            if i % 20 == 0 or i == len(todo):
                ctx.log(f"{i}/{len(todo)} 区間")
        if not segs:
            raise RuntimeError("1語も認識できませんでした")
        Asr(model=name, segments=segs).save(ctx.path("asr.json"))
        ctx.result.models = [name]
        ctx.result.metrics = {"words": sum(len(s.words) for s in segs)}
