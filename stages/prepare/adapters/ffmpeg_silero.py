"""ffmpeg で ASR 用と手本用の wav を作り、Silero VAD で発話区間を検出する。"""

import subprocess

import soundfile as sf
import torch
from dub_core.schemas import Span, Vad
from dub_core.stage_api import Adapter, StageContext
from silero_vad import get_speech_timestamps, load_silero_vad


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


class AdapterImpl(Adapter):
    DEFAULTS = {"threshold": 0.5, "min_silence_ms": 200, "min_speech_ms": 150}

    def run(self, ctx: StageContext) -> None:
        src = str(ctx.source)
        wav16, orig = ctx.path("audio_16k.wav"), ctx.path("audio_orig.wav")
        ffmpeg("-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav16))
        ffmpeg("-i", src, "-vn", "-c:a", "pcm_s16le", str(orig))
        audio, sr = sf.read(wav16, dtype="float32")
        ts = get_speech_timestamps(
            torch.from_numpy(audio),
            load_silero_vad(onnx=True),
            threshold=self.p["threshold"],
            sampling_rate=sr,
            min_silence_duration_ms=self.p["min_silence_ms"],
            min_speech_duration_ms=self.p["min_speech_ms"],
        )
        segs = [Span(start=t["start"] / sr, end=t["end"] / sr) for t in ts]
        if not segs:
            raise RuntimeError("発話区間が見つかりません")
        Vad(duration=len(audio) / sr, segments=segs).save(ctx.path("vad.json"))
        speech = sum(s.duration for s in segs)
        ctx.log(f"{len(audio) / sr:.0f} 秒、発話 {speech:.0f} 秒、{len(segs)} 区間")
        ctx.result.models = ["silero-vad 6.3"]
        ctx.result.metrics = {"duration": len(audio) / sr, "speech": speech}
