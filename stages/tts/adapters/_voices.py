from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from dub_core.fsutil import write_atomic
from dub_core.schemas import Ref
from dub_core.stage_api import StageContext
from dub_core.stagelib.pitch import median_pitch, octaves

from ._audio import trim_silence
from ._model import TtsModel

VOICE_KEYS = {"preset", "ref", "text", "design", "style"}
VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"
FEMALE_PRESET = 200  # 同梱の声のうち、この高さ(Hz)以上は女性の声
# 声の説明から作る手本に読ませる文
DESIGN_TEXT = (
    "皆さん、こんにちは。今日は、最近気になったニュースについて、"
    "ゆっくりお話ししていきたいと思います。"
)


def load_presets() -> dict[str, dict]:
    """同梱の声の、名前 → 高さなど"""
    return yaml.safe_load((VOICES_DIR / "voices.yaml").read_text("utf-8"))


def assign_presets(
    pitches: dict[str, float | None],
    female: dict[str, bool | None],
    weight: dict[str, float],
    presets: dict[str, float],
    prefer: frozenset[str] = frozenset(),
    taken: dict[str, float] | None = None,
) -> dict[str, str]:
    """よく話す人から順に、高さの近い、空いている声を選ぶ。男性と女性の声は分けて扱う。
    prefer は優先する声、taken は使用中の声と話す量。空きが無ければ、最も話さない人の声を使い回す
    """
    out: dict[str, str] = {}
    used = dict.fromkeys(presets, 0.0) | (taken or {})
    for spk in sorted(pitches, key=lambda s: -weight.get(s, 0)):
        sex = female.get(spk)
        same = [v for v in presets if sex in (None, presets[v] >= FEMALE_PRESET)] or list(presets)
        few = min(used[v] for v in same)
        free = [v for v in same if used[v] == few]
        free = [v for v in free if v in prefer and sex is not None and few == 0] or free
        out[spk] = min(free, key=lambda v: octaves(pitches[spk], presets[v]))
        used[out[spk]] += weight.get(spk, 0) + 1
    return out


def given_voices(tts: TtsModel, speakers: list[str], names: dict[str, str]) -> dict[str, dict]:
    """設定の声の指定を、話者の記号ごとにまとめる"""
    out, used = {}, set()
    for spk in speakers:
        for k in (spk, names.get(spk, "")):
            if k and k in tts.p["voices"]:
                out[spk] = tts.p["voices"][k] or {}
                used.add(k)
                break
    for k in tts.p["voices"].keys() - used:
        tts.ctx.log(f"声の指定 {k} に合う話者がいません(話者: {names or speakers})")
    for k, v in out.items():
        if bad := v.keys() - VOICE_KEYS:
            raise ValueError(f"{k} の声の指定に未知のキーがあります: {sorted(bad)}")
        if sum(bool(v.get(x)) for x in ("preset", "ref", "design")) > 1:
            raise ValueError(f"{k} の声は、preset / ref / design のどれか1つで指定してください")
        if v.get("preset") and v["preset"] not in load_presets():
            names = ", ".join(load_presets())
            raise ValueError(f"同梱の声に {v['preset']} はありません({names})")
        if v.get("style") and not tts.STYLE:
            raise ValueError(f"{type(tts).__module__} は、話し方の指示 (style) に対応していません")
    return out


def voice_ref(tts: TtsModel, spk: str, v: dict) -> Ref:
    """指定された声の手本を番組のフォルダに置く"""
    if v.get("preset"):
        src = VOICES_DIR / f"{v['preset']}.flac"
        return Ref(speaker=spk, path=str(src), duration=sf.info(src).duration)
    if v.get("ref"):
        src = Path(v["ref"]).expanduser()
        if not src.is_absolute():
            raise ValueError(f"手本の音声は絶対パスで指定してください: {src}")
        x, sr = sf.read(src, dtype="float32", always_2d=True)
        x, tag = x.mean(1), hashlib.sha256(src.read_bytes()).hexdigest()[:12]
        if not 5 <= len(x) / sr <= 20:
            tts.ctx.log(f"手本の音声は 5〜20 秒が目安です({src.name}: {len(x) / sr:.1f} 秒)")
        text = v.get("text", "")
    else:
        x, text = None, DESIGN_TEXT
        raw = json.dumps([tts.name, v["design"], DESIGN_TEXT], ensure_ascii=False)
        tag = hashlib.sha256(raw.encode()).hexdigest()[:12]
    dst = tts.ctx.show_dir / "voices" / f"{tag}.wav"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if x is None:
            x, sr = tts.design(v["design"])
            x = trim_silence(x, sr)
        buf = io.BytesIO()
        sf.write(buf, x / max(float(np.abs(x).max()), 1e-6) * 0.9, sr, format="WAV")
        write_atomic(dst, buf.getvalue())
    return Ref(speaker=spk, path=str(dst), text=text, duration=sf.info(dst).duration)


def fill_presets(
    tts: TtsModel, voices: dict, refs: dict[str, Ref], names: dict, weight: dict
) -> None:
    """声の指定がない話者に、同梱の声を割り当てる。名前の分かる話者の声は覚えておく"""
    bundled = load_presets()
    presets = {k: v["pitch"] for k, v in bundled.items()}
    prefer = frozenset(k for k, v in bundled.items() if v.get("prefer"))
    path = tts.ctx.show_dir / "voices.yaml"
    saved = (yaml.safe_load(path.read_text("utf-8")) if path.exists() else None) or {}
    rest = []
    # 声が2人で重なったら、先に覚えた人を残す
    order = {name: i for i, name in enumerate(saved)}
    given = {v.get("preset") for v in voices.values()}
    for spk in sorted(refs, key=lambda s: order.get(names.get(s), len(order))):
        v = voices.setdefault(spk, {})
        if v.get("preset") or v.get("ref") or v.get("design"):
            continue
        mine = saved.get(names.get(spk))
        if mine in presets and mine not in given:
            v["preset"] = mine
            given.add(mine)
        else:
            rest.append(spk)
    taken: dict[str, float] = {}
    for spk, v in voices.items():
        if name := v.get("preset"):
            taken[name] = taken.get(name, 0) + weight.get(spk, 0) + 1
    pitches = {spk: ref_pitch(tts.ctx, refs[spk]) for spk in rest}
    female = {spk: refs[spk].female for spk in rest}
    for spk, name in assign_presets(pitches, female, weight, presets, prefer, taken).items():
        voices[spk]["preset"] = name
        if names.get(spk):
            saved[names[spk]] = name
    if rest:
        text = yaml.safe_dump(saved, allow_unicode=True, sort_keys=False)
        write_atomic(path, "# 話者ごとの声。書き換えると、次の回からその声になる\n" + text)
    for spk in refs:
        if v := voices[spk].get("preset"):
            tts.ctx.log(f"{names.get(spk) or spk} の声: {v}")


def ref_pitch(ctx: StageContext, ref: Ref) -> float | None:
    """手本の声の高さ"""
    if not ref.path:
        return None
    x, sr = sf.read(ctx.path(ref.path), dtype="float32", always_2d=True)
    return median_pitch(x.mean(1), sr)


def standard_refs(
    tts: TtsModel, refs: dict[str, Ref], voices: dict, weight: dict
) -> dict[str, Ref]:
    """手本がまったく無いときに使う、高さの近い同梱の声"""
    originals = {
        k: r
        for k, r in refs.items()
        if not any(voices.get(k, {}).get(x) for x in ("preset", "ref", "design"))
    }
    if not originals:
        return {}
    bundled = load_presets()
    got = assign_presets(
        {k: ref_pitch(tts.ctx, r) for k, r in originals.items()},
        {k: r.female for k, r in originals.items()},
        weight,
        {k: v["pitch"] for k, v in bundled.items()},
    )
    return {k: voice_ref(tts, k, {"preset": v}) for k, v in got.items()}
