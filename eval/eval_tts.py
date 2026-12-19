"""TTS の候補を評価する。話者・手本・訳文は全候補で同じものに固定する。

cd eval && uv run python eval_tts.py run [候補 …] [@回 …]
cd eval && uv run python eval_tts.py score     # 話者類似度、UTMOSv2 など
cd eval && uv run python eval_tts.py preview 候補 [回]   # 会話の順につないだ試聴用の音声を preview/ に作る
cd eval && uv run python eval_tts.py listen    # 候補名を伏せた聞き比べ用の音声を listen/ に作る
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from statistics import mean

from dub_core.schemas import Qc, Refs, Translation, Turns
from dub_eval.run import ROOT, RUNS, candidates, ep_name, episodes, link, prepared, stage
from dub_eval.scorer import rtf, speaker_similarity, utmos

DIAR, TRANSLATION = "nemotron-3-diarization", "plamo-8b+polish"
EPISODES = ["indicator_2026-12-18", "6min-english_2026-12-10"]
LISTEN_EPISODE = "indicator_2026-12-18"
SPEAKERS, UTTERANCES = 2, 5


def upstream(ep) -> dict[str, object]:
    """TTS に渡すファイル。手本の切り出しは全候補で共有する。"""
    name = ep_name(ep)
    work = RUNS / "refs" / name
    diar = RUNS / "diarize" / DIAR / name
    link(prepared(ep) / "audio_orig.wav", work / "audio_orig.wav")
    for f in ("diar.json", "turns.json"):
        link(diar / f, work / f)
    if stage("refs", ep, work) is None:
        raise RuntimeError(f"{name}: 手本を切り出せませんでした")
    files = {"turns.json": diar / "turns.json", "refs.json": work / "refs.json"}
    files["translation.json"] = RUNS / "translate" / TRANSLATION / name / "translation.json"
    files |= {f"refs/{f.name}": f for f in (work / "refs").iterdir()}
    return files


def run(args: list[str]) -> None:
    only = [a for a in args if not a.startswith("@")]
    wanted = [a[1:] for a in args if a.startswith("@")] or EPISODES
    for ep in (e for e in episodes() if ep_name(e) in wanted):
        files = upstream(ep)
        for name, conf in candidates("tts").items():
            if only and name not in only:
                continue
            work = RUNS / "tts" / name / ep_name(ep)
            for rel, src in files.items():
                link(src, work / rel)
            rec = stage("tts", ep, work, conf)
            print(name, ep_name(ep), rec and (rec["seconds"], rec["peak_vram_mb"], rec["metrics"]))


def score() -> None:
    rows: dict[str, list[dict]] = {}
    for name in candidates("tts"):
        for ep in EPISODES:
            work = RUNS / "tts" / name / ep
            if not (work / "qc.json").exists():
                continue
            refs = {r.speaker: r.path for r in Refs.load(work / "refs.json").refs}
            speaker = {t.id: t.speaker for t in Turns.load(work / "turns.json").turns}
            rec = json.loads((work / "manifest.json").read_text("utf-8"))["stages"]["tts"]
            for s in Qc.load(work / "qc.json").segments:
                row = s.model_dump() | {"file": str(work / s.path)}
                row["ref"] = str(work / refs[speaker[s.utt_id]])
                rows.setdefault(name, []).append(row)
            rows[name][-1]["rec"] = rec
    flat = [r for v in rows.values() for r in v]
    # 1秒に満たない音声は、どちらの指標も当てにならないので外す
    long = [r for r in flat if r["duration"] >= 1.0]
    for r, s in zip(long, speaker_similarity([(r["ref"], r["file"]) for r in long]), strict=True):
        r["sim"] = s
    for r, s in zip(long, utmos([r["file"] for r in long]), strict=True):
        r["mos"] = s
    out = {}
    for name, v in rows.items():
        recs = [r["rec"] for r in v if "rec" in r]
        seconds = sum(r["duration"] for r in v)
        out[name] = {
            "segments": len(v),
            "cer": mean(r["cer"] for r in v),
            "failed": mean(r["status"] == "failed" for r in v),
            "first_try": mean(r["attempts"] == 1 for r in v),
            "similarity": mean(r["sim"] for r in v if "sim" in r),
            "utmos": mean(r["mos"] for r in v if "mos" in r),
            "chars_per_second": sum(len(r["text"]) for r in v) / seconds,
            # 作り直しと判定用 ASR の時間も含む、ステージ全体の速さ
            "rtf": rtf(sum(r["seconds"] for r in recs), seconds),
            "peak_vram_mb": max(r["peak_vram_mb"] or 0 for r in recs),
        }
    (RUNS / "tts_scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def preview(name: str, ep: str = LISTEN_EPISODE) -> None:
    work, dst = RUNS / "tts" / name / ep, ROOT / "preview"
    order = {t.id: i for i, t in enumerate(Turns.load(work / "turns.json").turns)}
    segs = sorted(Qc.load(work / "qc.json").segments, key=lambda s: (order[s.utt_id], s.index))
    dst.mkdir(exist_ok=True)
    _encode([work / s.path for s in segs], dst / f"{name}_{ep}.mp3")
    print(dst / f"{name}_{ep}.mp3")


def listen() -> None:
    dst, rng = ROOT / "listen", random.Random()
    names = [
        n for n in candidates("tts") if (RUNS / "tts" / n / LISTEN_EPISODE / "qc.json").exists()
    ]
    work = {n: RUNS / "tts" / n / LISTEN_EPISODE for n in names}
    first = work[names[0]]
    ja = {i.id: i.ja for i in Translation.load(first / "translation.json").items if not i.skip}
    # 長すぎず短すぎない発話を、発話の多い話者から選ぶ
    by_speaker: dict[str, list[str]] = {}
    for t in Turns.load(first / "turns.json").turns:
        if 25 <= len(ja.get(t.id, "")) <= 120:
            by_speaker.setdefault(t.speaker, []).append(t.id)
    top = sorted(by_speaker, key=lambda s: -len(by_speaker[s]))[:SPEAKERS]
    labels = [chr(ord("A") + i) for i in range(len(names))]
    rng.shuffle(labels)
    mapping = dict(sorted(zip(labels, names, strict=True)))
    refs = {r.speaker: r.path for r in Refs.load(first / "refs.json").refs}
    dst.mkdir(exist_ok=True)
    for f in dst.glob("話者*"):  # 前回このコマンドで作ったもの
        f.unlink()
    lines = []
    for k, spk in enumerate(top, 1):
        _encode([first / refs[spk]], dst / f"話者{k}_0_元の声.mp3")
        ids = by_speaker[spk]
        step = len(ids) / min(UTTERANCES, len(ids))
        for n, uid in enumerate([ids[int(i * step)] for i in range(min(UTTERANCES, len(ids)))], 1):
            lines.append(f"話者{k}_{n}: {ja[uid]}")
            for label, name in mapping.items():
                segs = [s for s in Qc.load(work[name] / "qc.json").segments if s.utt_id == uid]
                files = [work[name] / s.path for s in sorted(segs, key=lambda s: s.index)]
                _encode(files, dst / f"話者{k}_{n}_{label}.mp3")
    (dst / "話者と訳文.txt").write_text("\n".join(lines) + "\n", "utf-8")
    (dst / "mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=1), "utf-8")
    print(f"{dst} に {len(lines)} 発話 × {len(names)} 候補を作りました。対応表は mapping.json")


def _encode(files: list, dst) -> None:
    """つないで、音量の差で印象が変わらないように大きさをそろえる。"""
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for f in files:
        cmd += ["-i", str(f)]
    pads = "".join(f"[{i}:a]aresample=48000,apad=pad_dur=0.25[p{i}];" for i in range(len(files)))
    ins = "".join(f"[p{i}]" for i in range(len(files)))
    graph = f"{pads}{ins}concat=n={len(files)}:v=0:a=1,loudnorm=I=-18:TP=-2[o]"
    subprocess.run([*cmd, "-filter_complex", graph, "-map", "[o]", str(dst)], check=True)


if __name__ == "__main__":
    {
        "run": lambda: run(sys.argv[2:]),
        "score": score,
        "listen": listen,
        "preview": lambda: preview(*sys.argv[2:]),
    }[sys.argv[1]]()
