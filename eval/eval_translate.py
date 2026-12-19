"""翻訳の候補を評価する。上流(ASR と話者分離)は固定し、公式の文字起こしを基準に採点する。

cd eval && uv run python eval_translate.py run [候補 …] [@回 …]
cd eval && uv run python eval_translate.py judge [候補 …]    # 判定 LLM(GPU)と品質推定
"""

from __future__ import annotations

import json
import random
import sys

from dub_core.schemas import Translation, Turns
from dub_eval.judge import judge_item, summarize
from dub_eval.llm import JudgeLLM
from dub_eval.naturalness import script, tournament
from dub_eval.reference import load_reference, spans_for_turns
from dub_eval.run import RUNS, candidates, ep_name, episodes, link, stage
from dub_eval.scorer import metricx_qe

ASR, DIAR = "cohere-transcribe-2", "nemotron-3-diarization"
EPISODES = ["indicator_2026-12-18", "indicator_2026-12-02", "6min-english_2026-12-10"]
WINDOW = 6  # 会話の自然さを比べる1場面の発話数
SCENES = 6  # 1話あたりの場面数


def upstream(name: str):
    return RUNS / "diarize" / DIAR / name / "turns.json"


def official_turns(ep) -> dict[str, str]:
    """発話 ID → 公式文字起こしの対応する部分(相づちは除く)。"""
    turns = [t for t in Turns.load(upstream(ep_name(ep))).turns if t.kind == "speech"]
    text = " ".join(x.text for x in load_reference(ep))
    return dict(
        zip([t.id for t in turns], spans_for_turns([t.text for t in turns], text), strict=True)
    )


def run(args: list[str]) -> None:
    only = [a for a in args if not a.startswith("@")]
    wanted = [a[1:] for a in args if a.startswith("@")] or EPISODES
    for name, conf in candidates("translate").items():
        if only and name not in only:
            continue
        for ep in (e for e in episodes() if ep_name(e) in wanted):
            work = RUNS / "translate" / name / ep_name(ep)
            src = upstream(ep_name(ep))
            if conf.get("source") == "official":
                turns, text = Turns.load(src), official_turns(ep)
                for t in turns.turns:
                    t.text = text.get(t.id) or t.text
                work.mkdir(parents=True, exist_ok=True)
                turns.save(work / "turns.json")
            else:
                link(src, work / "turns.json")
            params = dict(conf["params"])
            if conf.get("alt"):
                alt = RUNS / "asr" / conf["alt"] / ep_name(ep) / "asr.json"
                params["alt_asr"] = str(alt)
            rec = stage("translate", ep, work, {"adapter": conf["adapter"], "params": params})
            print(name, ep_name(ep), rec and (rec["seconds"], rec["peak_vram_mb"], rec["metrics"]))


def load_items() -> dict[str, dict]:
    """回 → {"turns": 発話, "official": 公式の英文, "ja": {候補: {発話 ID: 訳}}}"""
    out = {}
    for ep in (e for e in episodes() if ep_name(e) in EPISODES):
        ja = {}
        for name in candidates("translate"):
            f = RUNS / "translate" / name / ep_name(ep) / "translation.json"
            if f.exists():
                items = Translation.load(f).items
                ja[name] = {i.id: i.ja for i in items if not i.skip}
        turns = [t for t in Turns.load(upstream(ep_name(ep))).turns if t.kind == "speech"]
        out[ep_name(ep)] = {"turns": turns, "official": official_turns(ep), "ja": ja}
    return out


def judge(only: list[str]) -> None:
    data, rng = load_items(), random.Random(0)
    names = sorted({n for d in data.values() for n in d["ja"] if not only or n in only})
    scenes, scored, qe = [], [], {n: [] for n in names}
    for d in data.values():
        # 公式の文字起こしに無い発話(広告など)と、広告を省いた発話は採点しない
        ok = [
            t
            for t in d["turns"]
            if len(d["official"][t.id].split()) >= 0.5 * len(t.text.split())
            and all(d["ja"].get(n, {}).get(t.id) for n in names)
        ]
        longer = [t for t in ok if len(t.text.split()) >= 6]
        for t in rng.sample(longer, min(20, len(longer))):
            i = d["turns"].index(t)
            context = script([(x.speaker, d["official"][x.id]) for x in d["turns"][i - 3 : i]])
            scored.append((d["official"][t.id], context, {n: d["ja"][n][t.id] for n in names}))
        for n in names:
            qe[n] += [(d["official"][t.id], d["ja"][n][t.id]) for t in longer]
        starts = range(0, len(ok) - WINDOW + 1, max(1, (len(ok) - WINDOW) // SCENES))
        for s in list(starts)[:SCENES]:
            w = ok[s : s + WINDOW]
            scenes.append(
                {
                    "source": script([(t.speaker, d["official"][t.id]) for t in w]),
                    "outputs": {
                        n: script([(t.speaker, d["ja"][n][t.id]) for t in w])
                        for n in names
                        if not n.endswith("@official")  # 参考値で、実際には選べない
                    },
                }
            )
    flat = [(n, p) for n in names for p in qe[n]]
    values = metricx_qe([p for _, p in flat])
    result = {"metricx": {}, "items": len(scored), "scenes": len(scenes)}
    for n in names:
        v = [x for (m, _), x in zip(flat, values, strict=True) if m == n]
        result["metricx"][n] = sum(v) / len(v)
    with JudgeLLM(cache=RUNS / "translate_judge.jsonl") as llm:
        rows = [judge_item(s, c, o, llm.ask, rng) for s, c, o in scored]
        result["judge"] = summarize(rows)
        result["rows"] = [
            {"source": s, "outputs": o, "scores": x}
            for (s, _, o), x in zip(scored, rows, strict=True)
        ]
        result["natural"] = tournament(scenes, llm.ask, rng)
    result["model"] = llm.name
    (RUNS / "translate_scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    result["natural"].pop("reasons")
    result.pop("rows")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else judge(sys.argv[2:])
