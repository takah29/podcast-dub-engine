"""文の音声を発話順に並べ、-16 LUFS の mp3 と transcript.json を書き出す。"""

import json
import re
import subprocess

import numpy as np
import soundfile as sf
import soxr
from dub_core.schemas import Qc, Transcript, TranscriptItem, Translation, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.timeline import Clip, Gaps, layout, utterance_spans


def speech_level(x: np.ndarray, sr: int) -> float:
    """無音を除いた部分の RMS。"""
    n = int(sr * 0.02)
    e = (x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)
    return float(np.sqrt(e[e > e.max() * 1e-3].mean())) if len(e) and e.max() > 0 else 0.0


class AdapterImpl(Adapter):
    DEFAULTS = {
        "gap_speaker_change": 0.30,
        "gap_same_speaker": 0.15,
        "gap_sentence": 0.15,
        "keep_jingles": False,
        "sample_rate": 44100,
        "lufs": -16.0,
        "bitrate": "160k",
        "speed": 1.0,  # 全体の話す速さ(1.1 なら 1 割速い)。声の高さは変わらない
    }

    def run(self, ctx: StageContext) -> None:
        sr = self.p["sample_rate"]
        turns = Turns.load(ctx.path("turns.json")).turns
        tr = Translation.load(ctx.path("translation.json"))
        items = {i.id: i for i in tr.items}
        speaker = {t.id: t.speaker for t in turns}
        segs = [s for s in Qc.load(ctx.path("qc.json")).segments if s.path]
        if not segs:
            raise RuntimeError("読み上げた音声が1つもありません")

        audio = {}
        for s in segs:
            audio[s.path] = self._read(ctx.path(s.path), sr, s.tempo * self.p["speed"])
        # 話者ごとの音量差をなくす(文ごとの強弱は残す)
        for spk in {speaker[s.utt_id] for s in segs}:
            paths = [s.path for s in segs if speaker[s.utt_id] == spk]
            lv = speech_level(np.concatenate([audio[p] for p in paths]), sr)
            for p in paths:
                audio[p] = audio[p] * (0.08 / max(lv, 1e-4))

        head, tail = self._jingles(ctx, turns, sr)
        clips = [Clip(s.utt_id, speaker[s.utt_id], s.path, len(audio[s.path]) / sr) for s in segs]
        gaps = Gaps(
            self.p["gap_speaker_change"], self.p["gap_same_speaker"], self.p["gap_sentence"]
        )
        placed = layout(clips, gaps, offset=len(head) / sr)
        mix = np.zeros(int(placed[-1].end * sr) + len(tail) + sr // 2, dtype=np.float32)
        mix[: len(head)] += head
        for p in placed:
            x, a = audio[p.clip.path], int(p.start * sr)
            mix[a : a + len(x)] += x
        a = int(placed[-1].end * sr)
        mix[a : a + len(tail)] += tail

        tmp = ctx.path("_mix.wav")
        sf.write(tmp, mix, sr, subtype="FLOAT")
        self._encode(tmp, ctx.path("ja.mp3"), sr)
        tmp.unlink()

        spans = utterance_spans(placed)
        names = {s.speaker: s.name for s in tr.speakers}
        out = []
        for t in turns:
            it = items.get(t.id)
            skip = it.skip if it else t.kind == "backchannel"
            reason = it.reason if it else ("backchannel" if skip else None)
            s, e = spans.get(t.id, (None, None))
            out.append(
                TranscriptItem(
                    id=t.id,
                    speaker=t.speaker,
                    speaker_name=names.get(t.speaker, ""),
                    start=t.start,
                    end=t.end,
                    ja_start=s,
                    ja_end=e,
                    en=t.text,
                    ja=it.ja if it else "",
                    skip=skip,
                    reason=reason,
                )
            )
        dur = len(mix) / sr
        Transcript(
            engine_version=ctx.req.engine_version, title=ctx.meta.title, duration=dur, items=out
        ).save(ctx.path("transcript.json"))
        ctx.log(f"日本語音声 {dur:.0f} 秒")
        ctx.result.metrics = {"duration": dur}

    def _read(self, path, sr: int, speed: float) -> np.ndarray:
        if abs(speed - 1) < 0.01:
            x, r = sf.read(path, dtype="float32", always_2d=True)
            return soxr.resample(x.mean(1), r, sr) if r != sr else x.mean(1)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-af", f"atempo={speed:.3f}"]
        cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32)

    def _jingles(self, ctx, turns, sr) -> tuple[np.ndarray, np.ndarray]:
        empty = np.zeros(0, dtype=np.float32)
        if not self.p["keep_jingles"]:
            return empty, empty
        x, r = sf.read(ctx.path("audio_orig.wav"), dtype="float32", always_2d=True)
        x = x.mean(1)
        head = x[: int(turns[0].start * r)]
        tail = x[int(max(t.end for t in turns) * r) :]
        return soxr.resample(head, r, sr), soxr.resample(tail, r, sr)

    def _encode(self, src, dst, sr: int) -> None:
        """loudnorm を2回かける(1回目で測定し、2回目で線形に合わせる)。"""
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
        enc = ["-ar", str(sr), "-c:a", "libmp3lame", "-b:a", self.p["bitrate"], str(dst)]
        subprocess.run([*cmd, af, *enc], capture_output=True, check=True)
