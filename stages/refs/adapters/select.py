"""話者ごとに、声質複製の手本にする 8〜15 秒の区間を選ぶ。

条件: 単一話者・ほかの話者と重ならない・発話が途切れない・BGM や雑音が少ない。
BGM の有無は、語と語の間の静かな部分の大きさ(発話との差)で見積もる。
"""

import numpy as np
import soundfile as sf
from dub_core.schemas import Diar, Ref, Refs, Turns
from dub_core.stage_api import Adapter, StageContext


def snr_db(x: np.ndarray, sr: int) -> float:
    """20ms ごとの音量の、上位と下位の差。BGM や雑音があると隙間が静かにならず、小さくなる。"""
    n = int(sr * 0.02)
    frames = x[: len(x) // n * n].reshape(-1, n)
    if not len(frames):  # 20ms に満たない(公式文字起こしの、長さ 0 の語など)
        return 0.0
    db = 10 * np.log10((frames**2).mean(1) + 1e-9)
    return float(np.percentile(db, 85) - np.percentile(db, 5))


class AdapterImpl(Adapter):
    DEFAULTS = {"min_sec": 8.0, "max_sec": 15.0, "max_pause": 0.7, "margin": 0.15}

    def run(self, ctx: StageContext) -> None:
        audio, sr = sf.read(ctx.path("audio_orig.wav"), dtype="float32", always_2d=True)
        audio = audio.mean(1)
        turns = [t for t in Turns.load(ctx.path("turns.json")).turns if t.kind == "speech"]
        diar = Diar.load(ctx.path("diar.json")).segments
        refs = []
        (ctx.path("refs")).mkdir(exist_ok=True)
        for spk in sorted({t.speaker for t in turns}):
            others = [(s.start, s.end) for s in diar if s.speaker != spk]
            best = self._best([t for t in turns if t.speaker == spk], others, audio, sr)
            if best is None:
                refs.append(Ref(speaker=spk, origin="none", note="重なりのない区間がない"))
                continue
            _, a, b, text = best
            rel = f"refs/{spk}.wav"
            clip = audio[int(a * sr) : int(b * sr)]
            sf.write(ctx.path(rel), clip / max(np.abs(clip).max(), 1e-6) * 0.9, sr)
            note = f"{a:.1f}-{b:.1f}s, 発話と隙間の差 {snr_db(clip, sr):.0f}dB"
            refs.append(Ref(speaker=spk, path=rel, text=text, duration=b - a, note=note))
            ctx.log(f"{spk}: {note}")
        Refs(refs=refs).save(ctx.path("refs.json"))
        ctx.result.metrics = {
            "refs": {r.speaker: round(r.duration, 1) for r in refs},
            "short_refs": sum(r.duration < self.p["min_sec"] for r in refs),
        }

    def _best(self, turns, others, audio, sr):
        lo, hi, m = self.p["min_sec"], self.p["max_sec"], self.p["margin"]
        best = None
        for t in turns:
            ws = t.words
            for i in range(len(ws)):
                # 文頭から始まる区間だけを見る(抑揚が自然に始まる手本にする)
                if i and ws[i - 1].text[-1:] not in ".?!":
                    continue
                for j in range(i, len(ws)):
                    a, b = ws[i].start, ws[j].end
                    if b - a > hi or (j > i and ws[j].start - ws[j - 1].end > self.p["max_pause"]):
                        break
                    if any(s < b and e > a for s, e in others):
                        break
                    if ws[j].text[-1:] not in ".?!" and b - a < lo:
                        continue
                    lead = min(m, (a - ws[i - 1].end) / 2) if i else m
                    tail = min(m, (ws[j + 1].start - b) / 2) if j + 1 < len(ws) else m
                    s, e = max(0, a - max(lead, 0)), b + max(tail, 0)
                    snr = snr_db(audio[int(s * sr) : int(e * sr)], sr)
                    # 長さが足りないことを最も重く見て、次に静かさ、文末で終わるかを見る
                    score = min(b - a, lo) / lo * 60 + min(snr, 45)
                    score += 6 if ws[j].text[-1:] in ".?!" else 0
                    if best is None or score > best[0]:
                        best = (score, s, e, " ".join(w.text for w in ws[i : j + 1]))
        return best
