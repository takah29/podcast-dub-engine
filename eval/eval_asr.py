"""ASR の候補を評価する。

cd eval && uv run python eval_asr.py run [候補 …]   # 認識(GPU)
cd eval && uv run python eval_asr.py score          # 採点
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from dub_core.schemas import Asr, Vad
from dub_eval.reference import load_reference
from dub_eval.run import RUNS, candidates, ep_name, episodes, link, prepared, stage
from dub_eval.scorer import rtf
from dub_eval.wer import Rules, silence_insertions, term_recall, wer


def run(args: list[str]) -> None:
    """引数は候補名か、`@` で始まる回の名前(例: `@6min-english_2026-12-10`)。"""
    only = [a for a in args if not a.startswith("@")]
    eps = [a[1:] for a in args if a.startswith("@")]
    preps = {ep: prepared(ep) for ep in episodes() if not eps or ep_name(ep) in eps}
    for name, conf in candidates("asr").items():
        if only and name not in only:
            continue
        for ep, prep in preps.items():
            work = RUNS / "asr" / name / ep_name(ep)
            for f in ("audio_16k.wav", "vad.json"):
                link(prep / f, work / f)
            rec = stage("asr", ep, work, conf)
            print(
                name, ep_name(ep), rec and rec["seconds"], rec and rec["peak_vram_mb"], flush=True
            )


def score() -> None:
    rules = Rules.load()
    terms = (
        json.loads((RUNS / "terms.json").read_text("utf-8"))
        if (RUNS / "terms.json").exists()
        else {}
    )
    rows, errors = [], {}
    for name in candidates("asr"):
        for ep in episodes():
            work = RUNS / "asr" / name / ep_name(ep)
            if not (work / "asr.json").exists():
                continue
            asr, vad = Asr.load(work / "asr.json"), Vad.load(work / "vad.json")
            rec = json.loads((work / "manifest.json").read_text("utf-8"))["stages"]["asr"]
            words = [w for s in asr.segments for w in s.words]
            hyp = " ".join(w.text for w in words)
            row = {
                "candidate": name,
                "episode": ep_name(ep),
                "words": len(words),
                "silence_ins": silence_insertions(words, vad.segments),
                "rtf": rtf(rec["seconds"], vad.duration),
                "vram_mb": rec["peak_vram_mb"],
            }
            if ref := load_reference(ep):
                text = " ".join(x.text for x in ref)
                raw, norm = wer(text, hyp), wer(text, hyp, rules)
                row |= {"wer_raw": raw.wer, "wer": norm.wer, "ref_words": norm.ref_words}
                row |= {"sub": norm.sub, "del": norm.dele, "ins": norm.ins}
                errors.setdefault(name, Counter()).update(norm.errors)
            if t := terms.get(ep_name(ep)):
                row["term_recall"], row["terms_missed"] = term_recall(t, hyp, rules)
            rows.append(row)
    out = {"rows": rows, "top_errors": {n: c.most_common(20) for n, c in errors.items()}}
    (RUNS / "asr_scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    for r in rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else score()
