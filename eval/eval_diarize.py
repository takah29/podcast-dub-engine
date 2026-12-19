"""話者分離の候補を評価する。上流の ASR は固定する。

cd eval && uv run python eval_diarize.py run [候補 …]
cd eval && uv run python eval_diarize.py score
"""

from __future__ import annotations

import json
import sys

from dub_core.schemas import Asr, Diar, Turns
from dub_eval.diar import der, label_words, reference_segments, word_speaker_errors
from dub_eval.reference import load_reference
from dub_eval.run import RUNS, candidates, ep_name, episodes, link, stage

ASR = "cohere-transcribe-2"


def run(only: list[str]) -> None:
    for name, conf in candidates("diarize").items():
        if only and name not in only:
            continue
        for ep in episodes():
            src, work = RUNS / "asr" / ASR / ep_name(ep), RUNS / "diarize" / name / ep_name(ep)
            for f in ("audio_16k.wav", "asr.json"):
                link(src / f, work / f)
            rec = stage("diarize", ep, work, conf)
            print(name, ep_name(ep), rec and (rec["seconds"], rec["peak_vram_mb"], rec["metrics"]))


def score() -> None:
    rows = []
    for name in candidates("diarize"):
        for ep in episodes():
            work = RUNS / "diarize" / name / ep_name(ep)
            if not (work / "turns.json").exists():
                continue
            rec = json.loads((work / "manifest.json").read_text("utf-8"))["stages"]["diarize"]
            segs = Diar.load(work / "diar.json").segments
            row = {
                "candidate": name,
                "episode": ep_name(ep),
                "speakers": len({s.speaker for s in segs}),
                "seconds": rec["seconds"],
                "vram_mb": rec["peak_vram_mb"],
            }
            if ref := load_reference(ep):
                words = [w for s in Asr.load(work / "asr.json").segments for w in s.words]
                truth = label_words(words, ref)
                ref_segs, regions = reference_segments(truth)
                row |= der(ref_segs, segs, regions=regions)
                got = [w for t in Turns.load(work / "turns.json").turns for w in t.words]
                row["word_error"], row["errors"] = word_speaker_errors(truth, got)
            rows.append(row)
    (RUNS / "diarize_scores.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    for r in rows:
        show = {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
        print({k: v for k, v in show.items() if k != "errors"})


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else score()
