"""話者ごとに、声質複製の手本にする 8〜15 秒の区間を選ぶ。

条件: 単一話者・ほかの話者と重ならない・発話が途切れない・BGM や雑音が少ない。
BGM の有無は、語と語の間の静かな部分の大きさ(発話との差)で見積もる。
既定では、きれいな区間のうち、落ち着いた話し方の区間を選ぶ。
複製した声は、手本の話し方の勢いと音色を引き継ぐため(張りのある語りを手本にすると、全体が硬くなる)。

きれいな区間が短すぎる話者は、条件を問わず、発話を全部つないで手本にする。
急に別人の声で読まれるより、本人に少し似ていない声の方が気にならないため。
"""

import numpy as np
import soundfile as sf
from dub_core.schemas import Diar, Ref, Refs, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.pitch import pitch_track


def snr_db(x: np.ndarray, sr: int) -> float:
    """20ms ごとの音量の、上位と下位の差。BGM や雑音があると隙間が静かにならず、小さくなる。"""
    n = int(sr * 0.02)
    frames = x[: len(x) // n * n].reshape(-1, n)
    if not len(frames):  # 20ms に満たない(公式文字起こしの、長さ 0 の語など)
        return 0.0
    db = 10 * np.log10((frames**2).mean(1) + 1e-9)
    return float(np.percentile(db, 85) - np.percentile(db, 5))


def calmness(x: np.ndarray, sr: int, words: int) -> tuple[float, float, float, float] | None:
    """話し方の勢い: 高さの幅(半音、10〜90%)、速さ(語/秒)、高さ(Hz)、音量の揺れ(dB)。"""
    f0 = pitch_track(x, sr)
    if len(f0) < 20:
        return None
    st = 12 * np.log2(f0 / np.median(f0))
    st = st[np.abs(st) < 7]  # 半オクターブ以上離れた値は、倍や半分に測り違えたものとみなす
    n = int(sr * 0.016)
    db = 10 * np.log10((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12)
    db = db[db > db.max() - 30]
    spread = float(np.percentile(st, 90) - np.percentile(st, 10))
    return spread, words / (len(x) / sr), float(np.median(f0)), float(db.std())


def soften(x: np.ndarray, sr: int, db: float, lo: float = 1500.0, hi: float = 6000.0) -> np.ndarray:
    """lo から hi にかけて、なだらかに db 下げる(声の芯は残し、張り・硬さを和らげる)。"""
    if not db:
        return x
    f = np.fft.rfftfreq(len(x), 1 / sr)
    t = np.clip(np.log(np.maximum(f, 1) / lo) / np.log(hi / lo), 0, 1)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (-db * t / 20), len(x)).astype(np.float32)


class AdapterImpl(Adapter):
    DEFAULTS = {
        "min_sec": 8.0,
        "max_sec": 15.0,
        "max_pause": 0.7,
        "margin": 0.15,
        "whole_under": 3.0,  # 選んだ区間がこの秒数より短ければ、その話者の発話を全部つなぐ
        # calm: 雑音の少なさが最良から 6dB 以内の区間のうち、落ち着いた話し方の区間 / clean: 最もきれいな区間
        "prefer": "calm",
        "soften_db": 0.0,  # 手本の 1.5kHz から上を、なだらかに下げる量(6kHz 以上でこの値)。0 なら下げない
    }

    def run(self, ctx: StageContext) -> None:
        audio, sr = sf.read(ctx.path("audio_orig.wav"), dtype="float32", always_2d=True)
        audio = audio.mean(1)
        turns = [t for t in Turns.load(ctx.path("turns.json")).turns if t.kind == "speech"]
        diar = Diar.load(ctx.path("diar.json")).segments
        refs = []
        (ctx.path("refs")).mkdir(exist_ok=True)
        for spk in sorted({t.speaker for t in turns}):
            others = [(s.start, s.end) for s in diar if s.speaker != spk]
            mine = [t for t in turns if t.speaker == spk]
            found = list(self._windows(mine, others, audio, sr))
            calm = self._calm(found, audio, sr) if self.p["prefer"] == "calm" else None
            # 同点なら先に見つけた区間
            best = calm or max(found, key=lambda w: w[0], default=None)
            if best and best[2] - best[1] >= self.p["whole_under"]:
                _, a, b, text, *_ = best
                clip, where = audio[int(a * sr) : int(b * sr)], f"{a:.1f}-{b:.1f}s"
            else:
                clip, text = self._whole(mine, others, audio, sr)
                where = "発話の全部"
            if not len(clip):
                refs.append(Ref(speaker=spk, origin="none", note="音声がない"))
                continue
            rel = f"refs/{spk}.wav"
            snr = snr_db(clip, sr)
            clip = soften(clip, sr, self.p["soften_db"])
            sf.write(ctx.path(rel), clip / max(np.abs(clip).max(), 1e-6) * 0.9, sr)
            note = f"{where}, 発話と隙間の差 {snr:.0f}dB" + (", 落ち着いた区間" if calm else "")
            refs.append(Ref(speaker=spk, path=rel, text=text, duration=len(clip) / sr, note=note))
            ctx.log(f"{spk}: {note}")
        Refs(refs=refs).save(ctx.path("refs.json"))
        ctx.result.metrics = {
            "refs": {r.speaker: round(r.duration, 1) for r in refs},
            "short_refs": sum(r.duration < self.p["min_sec"] for r in refs),
        }

    def _whole(self, turns, others, audio, sr) -> tuple[np.ndarray, str]:
        """話者の発話を、長いものから max_sec まで選び、話した順につなぐ。(音声, 書き起こし)"""
        hi, m = self.p["max_sec"], self.p["margin"]
        picked, total = [], 0.0
        for t in sorted(turns, key=lambda t: t.start - t.end):
            if picked and total + t.duration > hi:
                continue
            picked.append(t)
            total += t.duration
        gap, clips = np.zeros(int(0.2 * sr), dtype=np.float32), []
        for t in sorted(picked, key=lambda t: t.start):
            # 前後の余白に、ほかの話者の声を入れない
            a = max([t.start - m, 0.0, *(e for _, e in others if t.start - m < e <= t.start + m)])
            b = min([t.end + m, *(s for s, _ in others if t.end - m <= s < t.end + m)])
            if b > a:
                clips += [audio[int(a * sr) : int(min(b, a + hi) * sr)], gap]
        text = " ".join(t.text for t in sorted(picked, key=lambda t: t.start))
        return (np.concatenate(clips[:-1]) if clips else gap[:0]), text

    def _calm(self, found: list, audio: np.ndarray, sr: int):
        """文末で終わる十分な長さの区間のうち、きれいさが最良から 6dB 以内で、最も落ち着いた区間。"""
        lo = self.p["min_sec"]
        full = [w for w in found if w[4] and w[2] - w[1] >= lo]
        if len(full) < 2:
            return None
        top = max(w[5] for w in full)
        full = [w for w in full if w[5] >= min(top - 6, 40)]
        full.sort(key=lambda w: (w[1], -w[2]))
        picked = []
        for w in full:  # 同じ所から始まる候補は、長いものだけ残す
            if not picked or abs(picked[-1][1] - w[1]) >= 1.0:
                picked.append(w)
        rows, kept = [], []
        for w in picked:
            m = calmness(audio[int(w[1] * sr) : int(w[2] * sr)], sr, len(w[3].split()))
            if m:
                rows.append(m)
                kept.append(w)
        if len(kept) < 2:
            return None
        v = np.array(rows)
        z = (v - v.mean(0)) / (v.std(0) + 1e-9)
        # 高さの幅が小さく、ゆっくりで、低めで、音量の揺れが小さいほど落ち着いている
        score = z[:, 0] + z[:, 1] + 0.5 * z[:, 2] + 0.5 * z[:, 3]
        return kept[int(np.argmin(score))][:5]

    def _windows(self, turns, others, audio, sr):
        """手本の候補: (点数, 始め, 終わり, 文, 文末で終わるか, 発話と隙間の差)。"""
        lo, hi, m = self.p["min_sec"], self.p["max_sec"], self.p["margin"]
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
                    end = ws[j].text[-1:] in ".?!"
                    score += 6 if end else 0
                    yield score, s, e, " ".join(w.text for w in ws[i : j + 1]), end, snr
