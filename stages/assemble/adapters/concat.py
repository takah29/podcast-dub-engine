"""文の音声を発話順に並べ、-16 LUFS の mp3 と transcript.json、字幕、対訳を書き出す。"""

import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import soxr
from dub_core.schemas import Qc, Transcript, TranscriptItem, Translation, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.subtitles import bilingual_text, sentence_cues, to_srt
from dub_core.stagelib.timeline import Clip, Gaps, layout, natural_pauses, utterance_spans


def speech_level(x: np.ndarray, sr: int) -> float:
    """無音を除いた部分の RMS。"""
    n = int(sr * 0.02)
    e = (x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)
    return float(np.sqrt(e[e > e.max() * 1e-3].mean())) if len(e) and e.max() > 0 else 0.0


def smooth_edges(x: np.ndarray, sr: int, fade_in: float = 0.008, fade_out: float = 0.03):
    """両端を滑らかに消す。背景音や声が急に始まったり切れたりすると、プチッと聞こえるため。"""
    x = np.array(x, dtype=np.float32)
    a, b = min(int(fade_in * sr), len(x) // 2), min(int(fade_out * sr), len(x) // 2)
    if a and b:
        x[:a] *= np.sin(np.linspace(0, np.pi / 2, a, dtype=np.float32)) ** 2
        x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b, dtype=np.float32)) ** 2
    return x


def clean_pauses(x: np.ndarray, sr: int, below: float = -25.0) -> np.ndarray:
    """静かな所に散らばるプチプチ音(1 ミリ秒ほどの突発)を除く。声の出ている所には触らない。"""
    h = int(sr * 0.005)
    n = len(x) // h
    if n < 40:
        return x
    e = 10 * np.log10((x[: n * h].reshape(-1, h) ** 2).mean(1) + 1e-18)
    pad = np.pad(e, 5, mode="edge")  # 突発音そのものは静かな所とみなせるよう、中央値でならす
    level = np.median(np.lib.stride_tricks.sliding_window_view(pad, 11), axis=1)
    quiet = level < np.percentile(e, 80) + below
    # 声の立ち上がりと余韻に掛からないよう、静かな所の端を 10 ミリ秒ずつ狭める
    inner = np.lib.stride_tricks.sliding_window_view(np.pad(quiet, 2, mode="edge"), 5).all(1)
    if not inner.any():
        return x
    cmd = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1"]
    cmd += ["-i", "-", "-af", "adeclick=window=55:overlap=75:arorder=8:threshold=1.5:burst=4"]
    cmd += ["-f", "f32le", "-"]
    raw = subprocess.run(cmd, input=x.tobytes(), capture_output=True, check=True).stdout
    y = np.frombuffer(raw, dtype=np.float32)
    y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
    mix = np.interp(np.arange(len(x)), np.arange(n) * h + h / 2, inner).astype(np.float32)
    return x * (1 - mix) + y * mix


def remove_ticks(x: np.ndarray, sr: int, level: float = -50.0, loudest: float = -30.0):
    """文中の無音にある、孤立した短く小さな雑音を消す。

    前後に 60 ミリ秒以上の静けさがあるものだけを対象にする。「か」「た」などの子音は、
    直後に母音が続くので残る。
    """
    h = int(sr * 0.005)
    n = len(x) // h
    if n < 40:
        return x
    e = 10 * np.log10((x[: n * h].reshape(-1, h) ** 2).mean(1) + 1e-18)
    e -= np.percentile(e, 80)
    edges = np.flatnonzero(np.diff(np.r_[0, (e > level).astype(int), 0])).reshape(-1, 2)
    gain = np.ones(n, dtype=np.float32)
    for k in range(1, len(edges) - 1):
        a, b = edges[k]
        quiet = min(a - edges[k - 1][1], edges[k + 1][0] - b)
        if b - a <= 8 and quiet >= 12 and e[a:b].max() < loudest:
            gain[a - 2 : b + 2] = 0
    if gain.all():
        return x
    smooth = np.interp(np.arange(len(x)), np.arange(n) * h + h / 2, gain)
    return x * smooth.astype(np.float32)


class AdapterImpl(Adapter):
    DEFAULTS = {
        "gap_speaker_change": 0.30,
        "gap_same_speaker": 0.35,
        # 元の英語の文末の間は、中央値で 0.3〜0.4 秒。0.15 秒では息つく間がなく、単調に聞こえる
        "gap_sentence": 0.35,
        # 発話の間を、元の会話に合わせる(最短と最長の秒数)。null なら、上の一定の間にする。
        # 同じ人が続く所は、gap_sentence より短くしない
        "pause_range": [0.15, 0.9],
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

        def load(s) -> np.ndarray:
            x = self._read(ctx.path(s.path), sr, self.p["speed"])
            return smooth_edges(remove_ticks(clean_pauses(x, sr), sr), sr)

        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:  # 重い処理は ffmpeg 側
            audio = dict(zip([s.path for s in segs], pool.map(load, segs), strict=True))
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
        pauses = None
        if self.p["pause_range"]:
            # 相づちは話の途中に挟まるだけなので、間の計算から外す
            spans = [(t.id, t.start, t.end) for t in turns if t.kind != "backchannel"]
            pauses = natural_pauses(spans, {s.utt_id for s in segs}, *self.p["pause_range"])
        placed = layout(clips, gaps, offset=len(head) / sr, pauses=pauses)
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
        transcript = Transcript(
            engine_version=ctx.req.engine_version,
            title=ctx.meta.title,
            duration=dur,
            items=out,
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
