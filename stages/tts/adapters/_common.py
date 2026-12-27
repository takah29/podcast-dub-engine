from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tempfile
from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path

import dub_core
import numpy as np
import soundfile as sf
import yaml
from dub_core.envs import StageEnv, clean_environ, resolve_env, stage_dir
from dub_core.fsutil import replace_durably, write_atomic
from dub_core.schemas import Qc, Ref, Refs, StageResult, Translation, TtsSegment, TtsTry, Turns
from dub_core.stage_api import Adapter, StageContext
from dub_core.stagelib.cer import moras, reading_cer
from dub_core.stagelib.jatext import (
    split_sentences,
)
from dub_core.stagelib.pitch import median_pitch, octaves

from ._gpu import free_gpu_memory, with_memory

COMMON_DEFAULTS = {
    "max_chars": 80,
    "min_chars": 12,
    "cer_threshold": 0.15,
    "cer_target": 0.05,  # これ以下なら、作り直さない
    "max_retries": 2,  # 作り直しの上限
    "judge": "CohereLabs/cohere-transcribe-2.0",  # 読み上げの検査に使う ASR
    "seed": 0,
    # 話者の名前か記号(S1 など)→ 声の指定
    #   preset: 同梱の声の名前(stages/tts/voices/)
    #   ref: 手本にする音声ファイル(5〜20 秒)、text: その書き起こし
    #   design: 声の説明、style: 話し方の指示(ほかと併用できる)
    "voices": {},
    # 指定のない話者の声。preset = 同梱の声、clone = 元の話者の声の複製
    "default_voice": "clone",
}
VOICE_KEYS = {"preset", "ref", "text", "design", "style"}
# 音声を変えない設定。使い回しの鍵に含めない
NOT_IN_KEY = {
    "voices",
    "default_voice",
    "chain",
}
# 最後の 20 ミリ秒が、文全体の大きさ + これ(dB)より大きければ、途切れとみなす
CUT_LEVEL = -8.0
CUT_RETRIES = 2  # 途切れた文を読み直す回数
VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"
HIGH_SPEAKER, HIGH_PRESET = 158, 200  # これ以上の高さ(Hz)を、高い声とみなす


# 声の説明から作る手本に読ませる文
DESIGN_TEXT = (
    "皆さん、こんにちは。今日は、最近気になったニュースについて、"
    "ゆっくりお話ししていきたいと思います。"
)


@dataclass
class Job:
    utt_id: str
    index: int
    text: str
    ref: Ref
    style: str = ""
    prev: int | None = None  # 続きとして読ませる、同じ発話の前の文の番号


# 前後の無音を落とす
def trim_silence(x: np.ndarray, sr: int, pad: float = 0.03) -> np.ndarray:
    n = int(sr * 0.01)
    if len(x) < n * 3:
        return x
    e = np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1))
    on = np.flatnonzero(e > max(e.max() * 0.01, 1e-4))
    if not len(on):
        return x
    p = int(pad * sr)
    return x[max(0, on[0] * n - p) : min(len(x), (on[-1] + 1) * n + p)]


# 最後の 20 ミリ秒の大きさ。文全体との差(dB)
def end_level(x: np.ndarray, sr: int) -> float:
    tail = x[-max(int(sr * 0.02), 1) :]
    rms = [float(np.sqrt((v**2).mean())) if len(v) else 0.0 for v in (tail, x)]
    return 20 * float(np.log10(max(rms[0], 1e-6) / max(rms[1], 1e-6)))


# 1文の音声の長さの上限
def max_seconds(text: str) -> float:
    return 4.0 + len(text) / 2.5


# このステージの adapter を、別の環境のプロセスで動かす
def spawn(ctx: StageContext, env: StageEnv, adapter: str, params: dict) -> StageResult:
    req = ctx.req.model_copy(update={"adapter": adapter, "params": params})
    boot = Path(dub_core.__file__).with_name("_stage_boot.py")
    with tempfile.TemporaryDirectory(prefix="dub-") as tmp:
        req.save(Path(tmp) / "request.json")
        cmd = [str(env.python), str(boot), "--stage-dir", str(stage_dir("tts"))]
        cmd += ["--request", f"{tmp}/request.json", "--result", f"{tmp}/result.json"]
        subprocess.run(cmd, env=clean_environ(), check=True)
        return StageResult.load(f"{tmp}/result.json")


# 読み上げた音声を、asr の環境とモデルで書き取る
def hear(ctx: StageContext, model: str, paths: list[str]) -> list[str]:
    env = resolve_env("asr", "cohere")
    return spawn(ctx, env, "_hear", {"model": model, "paths": paths}).metrics["heard"]


# 同梱の声。(読んでいる文, 名前 → 高さなど)
def load_presets() -> tuple[str, dict[str, dict]]:
    d = yaml.safe_load((VOICES_DIR / "voices.yaml").read_text("utf-8"))
    return d["text"], d["voices"]


# よく話す人から順に、高さの近い、空いている声を選ぶ。低い声と高い声は分けて扱う。
# prefer は優先する声、taken は使用中の声と話す量。空きが無ければ、最も話さない人の声を使い回す
def assign_presets(
    pitches: dict[str, float | None],
    weight: dict[str, float],
    presets: dict[str, float],
    prefer: frozenset[str] = frozenset(),
    taken: dict[str, float] | None = None,
) -> dict[str, str]:
    out: dict[str, str] = {}
    used = dict.fromkeys(presets, 0.0) | (taken or {})
    for spk in sorted(pitches, key=lambda s: -weight.get(s, 0)):
        p = pitches[spk]
        same = [v for v in presets if p and (p >= HIGH_SPEAKER) == (presets[v] >= HIGH_PRESET)]
        same = same or list(presets)
        few = min(used[v] for v in same)
        free = [v for v in same if used[v] == few]
        free = [v for v in free if v in prefer and p and few == 0] or free
        out[spk] = min(free, key=lambda v: octaves(pitches[spk], presets[v]))
        used[out[spk]] += weight.get(spk, 0) + 1
    return out


class TtsAdapter(Adapter):
    STYLE = False  # 話し方の指示を文で受け取れるか

    def __init__(self, params: dict):
        super().__init__(params)

    def fetch(self, log) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(self.p["judge"])

    # モデルを読み込み、モデル名を返す
    @abstractmethod
    def load(self, ctx: StageContext) -> str:
        pass

    # 1文を読み上げる。prev は続きとして読ませる前の文(音声, 文)。(モノラル波形, サンプルレート)
    @abstractmethod
    def synthesize(
        self, job: Job, ref_wav: Path, seed: int, prev: tuple[str, str] | None = None
    ) -> tuple[np.ndarray, int]:
        pass

    # 声の説明から手本の音声を作る
    def design(self, description: str) -> tuple[np.ndarray, int]:
        raise ValueError(f"{type(self).__module__} は、声の説明 (design) に対応していません")

    # 声を複製する話者の手本を、モデルに合うものに替える。モデルを読み込む前に呼ばれる
    def clone_refs(self, refs: dict[str, Ref]) -> dict[str, Ref]:
        return refs

    # 設定の声の指定を、話者の記号ごとにまとめる
    def _voices(self, speakers: list[str], names: dict[str, str]) -> dict[str, dict]:
        out, used = {}, set()
        for spk in speakers:
            for k in (spk, names.get(spk, "")):
                if k and k in self.p["voices"]:
                    out[spk] = self.p["voices"][k] or {}
                    used.add(k)
                    break
        for k in self.p["voices"].keys() - used:
            self.ctx.log(f"声の指定 {k} に合う話者がいません(話者: {names or speakers})")
        for k, v in out.items():
            if bad := v.keys() - VOICE_KEYS:
                raise ValueError(f"{k} の声の指定に未知のキーがあります: {sorted(bad)}")
            if sum(bool(v.get(x)) for x in ("preset", "ref", "design")) > 1:
                raise ValueError(f"{k} の声は、preset / ref / design のどれか1つで指定してください")
            if v.get("preset") and v["preset"] not in load_presets()[1]:
                names = ", ".join(load_presets()[1])
                raise ValueError(f"同梱の声に {v['preset']} はありません({names})")
            if v.get("style") and not self.STYLE:
                raise ValueError(
                    f"{type(self).__module__} は、話し方の指示 (style) に対応していません"
                )
        return out

    # 指定された声の手本を番組のフォルダに置く
    def _voice_ref(self, spk: str, v: dict) -> Ref:
        if v.get("preset"):
            src = VOICES_DIR / f"{v['preset']}.flac"
            return Ref(
                speaker=spk, path=str(src), text=load_presets()[0], duration=sf.info(src).duration
            )
        if v.get("ref"):
            src = Path(v["ref"]).expanduser()
            if not src.is_absolute():
                raise ValueError(f"手本の音声は絶対パスで指定してください: {src}")
            x, sr = sf.read(src, dtype="float32", always_2d=True)
            x, tag = x.mean(1), hashlib.sha256(src.read_bytes()).hexdigest()[:12]
            if not 5 <= len(x) / sr <= 20:
                self.ctx.log(f"手本の音声は 5〜20 秒が目安です({src.name}: {len(x) / sr:.1f} 秒)")
            text = v.get("text", "")
        else:
            x, text = None, DESIGN_TEXT
            raw = json.dumps([self.name, v["design"], DESIGN_TEXT], ensure_ascii=False)
            tag = hashlib.sha256(raw.encode()).hexdigest()[:12]
        dst = self.ctx.show_dir / "voices" / f"{tag}.wav"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if x is None:
                x, sr = self.design(v["design"])
                x = trim_silence(x, sr)
            buf = io.BytesIO()
            sf.write(buf, x / max(float(np.abs(x).max()), 1e-6) * 0.9, sr, format="WAV")
            write_atomic(dst, buf.getvalue())
        return Ref(speaker=spk, path=str(dst), text=text, duration=sf.info(dst).duration)

    # 声の指定がない話者に、同梱の声を割り当てる。名前の分かる話者の声は覚えておく
    def _fill_presets(self, voices: dict, refs: dict[str, Ref], names: dict, weight: dict) -> None:
        bundled = load_presets()[1]
        presets = {k: v["pitch"] for k, v in bundled.items()}
        prefer = frozenset(k for k, v in bundled.items() if v.get("prefer"))
        path = self.ctx.show_dir / "voices.yaml"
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
        pitches = {spk: self._ref_pitch(refs[spk]) for spk in rest}
        for spk, name in assign_presets(pitches, weight, presets, prefer, taken).items():
            voices[spk]["preset"] = name
            if names.get(spk):
                saved[names[spk]] = name
        if rest:
            text = yaml.safe_dump(saved, allow_unicode=True, sort_keys=False)
            write_atomic(path, "# 話者ごとの声。書き換えると、次の回からその声になる\n" + text)
        for spk in refs:
            if v := voices[spk].get("preset"):
                self.ctx.log(f"{names.get(spk) or spk} の声: {v}")

    def _ref_pitch(self, ref: Ref) -> float | None:
        if not ref.path:
            return None
        x, sr = sf.read(self.ctx.path(ref.path), dtype="float32", always_2d=True)
        return median_pitch(x.mean(1), sr)

    # 手本がまったく無いときに使う、高さの近い同梱の声
    def _standard(self, refs: dict[str, Ref], voices: dict, weight: dict) -> dict[str, Ref]:
        clones = {
            k: r
            for k, r in refs.items()
            if not any(voices.get(k, {}).get(x) for x in ("preset", "ref", "design"))
        }
        if not clones:
            return {}
        bundled = load_presets()[1]
        got = assign_presets(
            {k: self._ref_pitch(r) for k, r in clones.items()},
            weight,
            {k: v["pitch"] for k, v in bundled.items()},
        )
        return {k: self._voice_ref(k, {"preset": v}) for k, v in got.items()}

    def run(self, ctx: StageContext) -> None:
        self.ctx = ctx
        speaker = {t.id: t.speaker for t in Turns.load(ctx.path("turns.json")).turns}
        refs = {r.speaker: r for r in Refs.load(ctx.path("refs.json")).refs}
        tr = Translation.load(ctx.path("translation.json"))
        names = {s.speaker: s.name for s in tr.speakers if s.name}
        weight: dict[str, float] = {}
        for it in tr.items:
            if not it.skip:
                weight[speaker[it.id]] = weight.get(speaker[it.id], 0) + len(it.ja)
        refs = {k: r for k, r in refs.items() if k in weight}
        voices = self._voices(sorted(refs), names)
        if self.p["default_voice"] == "preset":
            self._fill_presets(voices, refs, names, weight)
        self.standard = self._standard(refs, voices, weight)
        for spk, ref in self.standard.items():
            if not refs[spk].path:
                ctx.log(f"{names.get(spk) or spk}: 手本が無いので、標準音声で読みます")
                refs[spk] = ref
        clones = {k: refs[k] for k, std in self.standard.items() if refs[k] is not std}
        if clones:
            refs |= self.clone_refs(clones)
        self.name = name = self.load(ctx)
        for spk, v in voices.items():
            if v.get("preset") or v.get("ref") or v.get("design"):
                refs[spk] = self._voice_ref(spk, v)
        jobs = [
            Job(
                it.id,
                i,
                text,
                refs[speaker[it.id]],
                voices.get(speaker[it.id], {}).get("style", ""),
            )
            for it in tr.items
            if not it.skip
            for i, text in enumerate(
                split_sentences(it.ja, self.p["max_chars"], self.p["min_chars"])
            )
        ]
        rels = [f"tts/{j.utt_id}_{j.index:02d}.wav" for j in jobs]
        first = 0
        for n, job in enumerate(jobs):
            if n and jobs[n - 1].utt_id != job.utt_id:
                first = n
            if self.p.get("chain") and n > first:
                # 前の文の音声に続けて読ませる
                job.prev = first if self.p["chain"] == "first" else n - 1
        out = self.read(jobs, rels)
        Qc(model=name, judge=self.p["judge"], threshold=self.p["cer_threshold"], segments=out).save(
            ctx.path("qc.json")
        )
        bad = [s for s in out if s.status == "failed"]
        for s in bad:
            ctx.log(f"往復チェック不合格 {s.path} CER={s.cer}")
        ctx.result.models = [name, self.p["judge"]]
        ctx.result.fallbacks = sum(s.status == "fallback" for s in out)
        ctx.result.metrics = {
            "segments": len(out),
            "failed": len(bad),
            "retried": sum(s.attempts > 1 for s in out),
            "mean_cer": round(sum(s.cer or 0 for s in out) / max(len(out), 1), 4),
            "duration": round(sum(s.duration for s in out), 1),
        }

    # 文ごとの記録(鍵と結果)
    def _load_cache(self) -> dict:
        path = self.ctx.path("tts", "_cache.json")
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text("utf-8"))
        except ValueError:  # 壊れた記録
            self.ctx.log("文ごとの記録が壊れているので、すべての文を作り直します")
            return {}

    def _save_cache(self, cache: dict) -> None:
        write_atomic(self.ctx.path("tts", "_cache.json"), json.dumps(cache, ensure_ascii=False))

    # 文ごとの使い回しの鍵。続けて読む前の文の鍵も含む
    def _keys(self, jobs: list[Job]) -> list[str]:
        p = {k: v for k, v in self.p.items() if k not in NOT_IN_KEY}
        # 記録の形が違うものは使わない
        fields = sorted(TtsSegment.model_fields) + sorted(TtsTry.model_fields)
        out: list[str] = []
        for job in jobs:
            ref = self.ctx.path(job.ref.path).read_bytes() if job.ref.path else b""
            raw = json.dumps([self.name, job.text, job.ref.text, p, fields], sort_keys=True)
            raw += job.style
            if job.prev is not None:
                raw += jobs[job.prev].text + out[job.prev]
            out.append(hashlib.sha256(raw.encode() + ref).hexdigest())
        return out

    # 全文を読んでから、まとめて聞き取って検査し、読み違えた文だけを読み直す。
    # 不合格のままでも、いちばん良かったものを使う
    def read(self, jobs: list[Job], rels: list[str]) -> list[TtsSegment]:
        self.ctx.path("tts").mkdir(exist_ok=True)
        cache, keys = self._load_cache(), self._keys(jobs)
        # wav と一致する記録だけを残す
        done: dict[str, dict] = {}
        for rel, key in zip(rels, keys, strict=True):
            r = cache.get(rel)
            if r and r["key"] == key and all(self.ctx.path(p).exists() for p in _files(rel, r)):
                done[rel] = r
            else:
                done[rel] = {"key": key, "tries": [], "segment": None}
        self._save_cache(done)
        loaded = True
        for n in range(self.p["max_retries"] + 1):
            todo = [i for i, rel in enumerate(rels) if not done[rel]["segment"]]
            read = [i for i in todo if len(done[rels[i]]["tries"]) == n]
            if read and not loaded:
                self.load(self.ctx)
                loaded = True
            for k, i in enumerate(read, 1):
                self._read_once(jobs, rels, done, i, n)
                if k % 10 == 0 or k == len(read):
                    step = f"読み直し({n}回目) " if n else ""
                    self.ctx.log(f"{step}{k}/{len(read)} 文")
            check = [i for i in todo if any(t["heard"] is None for t in done[rels[i]]["tries"])]
            if check:
                self.unload()
                loaded = False
                self._check(jobs, rels, done, check)
            for i in todo:
                self._settle(jobs[i], rels[i], done[rels[i]])
            self._save_cache(done)
        keep = {*rels, "tts/_cache.json"}
        for f in self.ctx.path("tts").iterdir():  # 使わなかった音声を消す
            if f"tts/{f.name}" not in keep:
                f.unlink()
        return [TtsSegment.model_validate(done[rel]["segment"]) for rel in rels]

    def unload(self) -> None:
        self.model = None
        free_gpu_memory()

    def _read_once(self, jobs: list[Job], rels: list[str], done: dict, i: int, n: int) -> None:
        job, prev = jobs[i], None
        if job.prev is not None:
            before = jobs[job.prev]
            path = _best(rels[job.prev], done[rels[job.prev]])
            # 息やうなり声の付いたものには続けない
            if not too_long(before.text, sf.info(self.ctx.path(path)).duration):
                prev = (path, before.text)
        ref_path = self.ctx.path(job.ref.path)
        best, level = None, float("inf")
        for cuts in range(CUT_RETRIES + 1):
            # 検査のあとの読み直しと、乱数を変える
            seed = self.p["seed"] + n + cuts * (self.p["max_retries"] + 1)
            x, sr = with_memory(self.synthesize, job, ref_path, seed, prev)
            x = trim_silence(x, sr)
            if (e := end_level(x, sr)) < level:
                best, level = x, e
            if e <= CUT_LEVEL:
                break
        else:
            cuts += 1  # どれも途切れたら、終わりが一番静かなものを使う
        sf.write(self.ctx.path(_try_path(rels[i], n)), best, sr)
        done[rels[i]]["tries"].append(TtsTry(duration=len(best) / sr, cuts=cuts).model_dump())
        self._save_cache(done)

    def _check(self, jobs: list[Job], rels: list[str], done: dict, check: list[int]) -> None:
        todo = [
            (i, n)
            for i in check
            for n, t in enumerate(done[rels[i]]["tries"])
            if t["heard"] is None
        ]
        paths = [_try_path(rels[i], n) for i, n in todo]
        for (i, n), path, heard in zip(
            todo, paths, hear(self.ctx, self.p["judge"], paths), strict=True
        ):
            job, t = jobs[i], done[rels[i]]["tries"][n]
            c = reading_cer(job.text, heard)
            why = [f"読みの違い {c:.0%}"]
            if too_long(job.text, t["duration"]):
                c += 0.5  # 息やうなり声が付いている
                why.append("長すぎる")
            t.update(heard=heard, cer=c, why="、".join(why))

    # 使う音声を決めて記録する
    def _settle(self, job: Job, rel: str, r: dict) -> None:
        tries = r["tries"]
        best = min(range(len(tries)), key=lambda n: tries[n]["cer"])
        t = tries[best]
        if t["cer"] > self.p["cer_target"] and len(tries) <= self.p["max_retries"]:
            return
        status = "ok" if t["cer"] <= self.p["cer_threshold"] else "failed"
        if status == "failed":
            self.ctx.log(f"{rel}: {len(tries)} 回読んでも不合格({t['why']})「{t['heard']}」")
        elif job.ref is self.standard.get(job.ref.speaker):
            status = "fallback"  # 標準音声で読む話者
        tmp = self.ctx.path("tts", "_best.wav")
        shutil.copyfile(self.ctx.path(_try_path(rel, best)), tmp)
        replace_durably(tmp, self.ctx.path(rel))
        r["segment"] = TtsSegment(
            utt_id=job.utt_id,
            index=job.index,
            text=job.text,
            path=rel,
            duration=t["duration"],
            cer=t["cer"],
            heard=t["heard"],
            attempts=len(tries),
            status=status,
            tries=[TtsTry.model_validate(x) for x in tries],
        ).model_dump()


# 文の長さに対して、音声が長すぎるか
def too_long(text: str, seconds: float) -> bool:
    return seconds > 0.8 + 0.25 * moras(text)


def _try_path(rel: str, n: int) -> str:
    return f"{rel.removesuffix('.wav')}.{n}.wav"


# 記録が指す音声
def _files(rel: str, r: dict) -> list[str]:
    return [rel] if r["segment"] else [_try_path(rel, n) for n in range(len(r["tries"]))]


# 一番良い音声。検査がまだなら、最初に読んだもの
def _best(rel: str, r: dict) -> str:
    if r["segment"]:
        return rel
    cers = [float("inf") if t["cer"] is None else t["cer"] for t in r["tries"]]
    return _try_path(rel, cers.index(min(cers)))
