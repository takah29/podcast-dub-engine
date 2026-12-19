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
from dub_eval.wer import (
    Rules,
    align,
    drop_untranscribed,
    normalize,
    raw_tokens,
    silence_insertions,
    term_recall,
)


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
    opt = frozenset(p.replace(" ", "_") for p in rules.optional)
    f = RUNS / "terms.json"
    terms = json.loads(f.read_text("utf-8")) if f.exists() else {}
    rows, errors, skipped = [], {}, {}
    for ep in episodes():
        ran = {}
        for name in candidates("asr"):
            work = RUNS / "asr" / name / ep_name(ep)
            if (work / "asr.json").exists():
                words = [w for s in Asr.load(work / "asr.json").segments for w in s.words]
                ran[name] = (work, words, " ".join(w.text for w in words))
        text = " ".join(x.text for x in load_reference(ep) or [])
        raw_ref, ref = raw_tokens(text), normalize(text, rules)
        raw, raw_cut = drop_untranscribed(
            raw_ref, {n: raw_tokens(h) for n, (_, _, h) in ran.items()}
        )
        norm, _ = drop_untranscribed(ref, {n: normalize(h, rules) for n, (_, _, h) in ran.items()})
        skipped[ep_name(ep)] = raw_cut if text else []
        for name, (work, words, hyp) in ran.items():
            vad = Vad.load(work / "vad.json")
            rec = json.loads((work / "manifest.json").read_text("utf-8"))["stages"]["asr"]
            row = {
                "candidate": name,
                "episode": ep_name(ep),
                "words": len(words),
                "silence_ins": silence_insertions(words, vad.segments),
                "rtf": rtf(rec["seconds"], vad.duration),
                "vram_mb": rec["peak_vram_mb"],
            }
            if text:
                r = align(ref, norm[name], opt)
                row |= {"wer_raw": align(raw_ref, raw[name]).wer, "wer": r.wer}
                row |= {"ref_words": r.ref_words, "sub": r.sub, "del": r.dele, "ins": r.ins}
                errors.setdefault(name, Counter()).update(r.errors)
            if t := terms.get(ep_name(ep)):
                row["term_recall"], row["terms_missed"] = term_recall(t, hyp, rules)
            rows.append(row)
    out = {
        "rows": rows,
        "top_errors": {n: c.most_common(20) for n, c in errors.items()},
        "untranscribed": skipped,
    }
    (RUNS / "asr_scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    for r in rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    for ep, t in skipped.items():
        for x in t:
            print(f"採点から除外 {ep}: {x}")


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else score()
