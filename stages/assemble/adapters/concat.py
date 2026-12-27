import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from dub_core.schemas import (
    Qc,
    Transcript,
    TranscriptItem,
    Translation,
    TtsSegment,
    Turn,
    Turns,
)
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.subtitles import bilingual_text, sentence_cues, to_srt
from dub_core.stagelib.timeline import Clip, Gaps, Placed, layout, natural_pauses, utterance_spans


def speech_level(x: np.ndarray, sr: int) -> float:
    """無音を除いた部分の RMS"""
    n = int(sr * 0.02)
    e = (x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)
    return float(np.sqrt(e[e > e.max() * 1e-3].mean())) if len(e) and e.max() > 0 else 0.0


def smooth_edges(
    x: np.ndarray, sr: int, fade_in: float = 0.008, fade_out: float = 0.03
) -> np.ndarray:
    """両端のプチッという音を防ぐ"""
    x = np.array(x, dtype=np.float32)
    a, b = min(int(fade_in * sr), len(x) // 2), min(int(fade_out * sr), len(x) // 2)
    if a and b:
        x[:a] *= np.sin(np.linspace(0, np.pi / 2, a, dtype=np.float32)) ** 2
        x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b, dtype=np.float32)) ** 2
    return x


def transcript_items(
    turns: list[Turn], tr: Translation, spans: dict[str, tuple[float, float]]
) -> list[TranscriptItem]:
    """発話ごとの対訳。spans: 発話 → 日本語音声の(始まり, 終わり)"""
    items = {i.id: i for i in tr.items}
    names = {s.speaker: s.name for s in tr.speakers}
    out = []
    for t in turns:
        it = items.get(t.id)
        skip = it.skip if it else t.kind == "backchannel"
        reason = it.reason if it else ("backchannel" if skip else None)
        start, end = spans.get(t.id, (None, None))
        out.append(
            TranscriptItem(
                id=t.id,
                speaker=t.speaker,
                speaker_name=names.get(t.speaker, ""),
                start=t.start,
                end=t.end,
                ja_start=start,
                ja_end=end,
                en=t.text,
                ja=it.ja if it else "",
                skip=skip,
                reason=reason,
                cut=it.cut if it else [],
            )
        )
    return out


class AdapterImpl(Adapter):
    """読み上げた文を並べて、1本の音声と対訳にする"""

    DEFAULTS = {
        "gap_speaker_change": 0.30,
        "gap_same_speaker": 0.35,
        "gap_sentence": 0.35,
        # 発話の間の、最短と最長の秒数。null なら、一定の間にする
        "pause_range": [0.15, 0.9],
        "keep_jingles": False,
        "sample_rate": 44100,
        "lufs": -16.0,
        "bitrate": "160k",
        "speed": 1.0,  # 話す速さ。声の高さは変わらない
    }

    def run(self, ctx: StageContext) -> None:
        turns = Turns.load(ctx.path("turns.json")).turns
        tr = Translation.load(ctx.path("translation.json"))
        segs = [s for s in Qc.load(ctx.path("qc.json")).segments if s.path]
        if not segs:
            raise RuntimeError("読み上げた音声が1つもありません")
        speaker = {t.id: t.speaker for t in turns}
        audio = self._load(ctx, segs, speaker)
        head, tail = self._jingles(ctx, turns)
        placed = self._place(turns, segs, speaker, audio, offset=len(head) / self.sr)
        seconds = self._write_audio(ctx, placed, audio, head, tail)
        self._write_text(ctx, turns, tr, segs, placed, seconds)
        ctx.log(f"日本語音声 {seconds:.0f} 秒")
        ctx.result.metrics = {"duration": seconds}

    @property
    def sr(self) -> int:
        return self.p["sample_rate"]

    def _load(
        self, ctx: StageContext, segs: list[TtsSegment], speaker: dict[str, str]
    ) -> dict[str, np.ndarray]:
        """文ごとの音声。話者ごとの音量差をなくす"""

        def load(s: TtsSegment) -> np.ndarray:
            return smooth_edges(self._read(ctx.path(s.path)), self.sr)

        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            audio = dict(zip([s.path for s in segs], pool.map(load, segs), strict=True))
        for spk in {speaker[s.utt_id] for s in segs}:
            paths = [s.path for s in segs if speaker[s.utt_id] == spk]
            level = speech_level(np.concatenate([audio[p] for p in paths]), self.sr)
            for p in paths:
                audio[p] = audio[p] * (0.08 / max(level, 1e-4))
        return audio

    def _place(
        self,
        turns: list[Turn],
        segs: list[TtsSegment],
        speaker: dict[str, str],
        audio: dict[str, np.ndarray],
        offset: float,
    ) -> list[Placed]:
        """文を並べる時刻を決める"""
        clips = [
            Clip(s.utt_id, speaker[s.utt_id], s.path, len(audio[s.path]) / self.sr) for s in segs
        ]
        gaps = Gaps(
            self.p["gap_speaker_change"], self.p["gap_same_speaker"], self.p["gap_sentence"]
        )
        pauses = None
        if self.p["pause_range"]:
            # 相づちは、間の計算から外す
            spans = [(t.id, t.start, t.end) for t in turns if t.kind != "backchannel"]
            pauses = natural_pauses(spans, {s.utt_id for s in segs}, *self.p["pause_range"])
        return layout(clips, gaps, offset=offset, pauses=pauses)

    def _write_audio(
        self,
        ctx: StageContext,
        placed: list[Placed],
        audio: dict[str, np.ndarray],
        head: np.ndarray,
        tail: np.ndarray,
    ) -> float:
        """1本につないで書き出す。長さ(秒)を返す"""
        end = int(placed[-1].end * self.sr)
        mix = np.zeros(end + len(tail) + self.sr // 2, dtype=np.float32)
        mix[: len(head)] += head
        for p in placed:
            x, a = audio[p.clip.path], int(p.start * self.sr)
            mix[a : a + len(x)] += x
        mix[end : end + len(tail)] += tail
        tmp = ctx.path("_mix.wav")
        sf.write(tmp, mix, self.sr, subtype="FLOAT")
        self._encode(tmp, ctx.path("ja.mp3"))
        tmp.unlink()
        return len(mix) / self.sr

    def _write_text(
        self,
        ctx: StageContext,
        turns: list[Turn],
        tr: Translation,
        segs: list[TtsSegment],
        placed: list[Placed],
        seconds: float,
    ) -> None:
        """対訳と字幕を書き出す"""
        names = {s.speaker: s.name for s in tr.speakers}
        transcript = Transcript(
            engine_version=ctx.req.engine_version,
            title=ctx.meta.title,
            duration=seconds,
            items=transcript_items(turns, tr, utterance_spans(placed)),
            points=tr.points,
            chapters=tr.chapters,
        )
        transcript.save(ctx.path("transcript.json"))
        text = {s.path: s.text for s in segs}
        cues = sentence_cues(
            [
                (
                    p.clip.utt_id,
                    names.get(p.clip.speaker) or p.clip.speaker,
                    p.start,
                    p.end,
                    text[p.clip.path],
                )
                for p in placed
            ]
        )
        ctx.path("ja.srt").write_text(to_srt(cues), encoding="utf-8")
        ctx.path("bilingual.txt").write_text(bilingual_text(transcript), encoding="utf-8")

    def _read(self, path: Path) -> np.ndarray:
        """音声をモノラルで読み、サンプルレートと速さをそろえる"""
        sr, speed = self.sr, self.p["speed"]
        if abs(speed - 1) < 0.01:
            x, r = sf.read(path, dtype="float32", always_2d=True)
            return soxr.resample(x.mean(1), r, sr) if r != sr else x.mean(1)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-af", f"atempo={speed:.3f}"]
        cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32)

    def _jingles(self, ctx: StageContext, turns: list[Turn]) -> tuple[np.ndarray, np.ndarray]:
        """冒頭と末尾の元の音声"""
        empty = np.zeros(0, dtype=np.float32)
        if not self.p["keep_jingles"]:
            return empty, empty
        x, r = sf.read(ctx.path("audio_orig.wav"), dtype="float32", always_2d=True)
        x = x.mean(1)
        head = x[: int(turns[0].start * r)]
        tail = x[int(max(t.end for t in turns) * r) :]
        return soxr.resample(head, r, self.sr), soxr.resample(tail, r, self.sr)

    def _encode(self, src: Path, dst: Path) -> None:
        """loudnorm を2回かける(測定と適用)"""
        base = f"loudnorm=I={self.p['lufs']}:TP=-1.5:LRA=11"
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", str(src), "-af"]
        r = subprocess.run(
            [*cmd, base + ":print_format=json", "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        m = json.loads(re.findall(r"\{[^{}]*\}", r.stderr)[-1])
        af = (
            f"{base}:linear=true:measured_I={m['input_i']}:measured_TP={m['input_tp']}"
            f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
            f":offset={m['target_offset']}"
        )
        enc = ["-ar", str(self.sr), "-c:a", "libmp3lame", "-b:a", self.p["bitrate"], str(dst)]
        subprocess.run([*cmd, af, *enc], capture_output=True, check=True)
