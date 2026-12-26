"""ステージの実行・スキップ判定・manifest の記録・同時実行の防止。"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import Config, StageConfig, digest
from .envs import clean_environ, needed_adapters, resolve_env, stage_dir
from .gpu import VramMonitor
from .paths import lock_path
from .schemas import Manifest, Meta, StageRecord, StageRequest, StageResult


class StageError(RuntimeError):
    pass


class StageCrashError(StageError):
    """ステージのプロセスが、途中で落ちた。"""


class BusyError(RuntimeError):
    pass


@dataclass(frozen=True)
class StageDef:
    """入出力は作業ディレクトリからの相対パス。末尾が `/` のものはディレクトリ全体。"""

    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    uses_source: bool = False
    uses_meta: bool = False


STAGES: tuple[StageDef, ...] = (
    StageDef("prepare", (), ("audio_16k.wav", "audio_orig.wav", "vad.json"), uses_source=True),
    StageDef("asr", ("audio_16k.wav", "vad.json"), ("asr.json",), uses_meta=True),
    StageDef("diarize", ("audio_16k.wav", "asr.json"), ("diar.json", "turns.json")),
    StageDef("refs", ("audio_orig.wav", "diar.json", "turns.json"), ("refs.json", "refs/")),
    StageDef("translate", ("turns.json",), ("translation.json",), uses_meta=True),
    StageDef(
        "tts",
        ("turns.json", "translation.json", "refs.json", "refs/"),
        ("qc.json", "tts/"),
    ),
    StageDef(
        "assemble",
        ("audio_orig.wav", "turns.json", "translation.json", "qc.json", "tts/"),
        ("ja.mp3", "transcript.json", "ja.srt", "bilingual.txt"),
        uses_meta=True,
    ),
)
# `dub translate-text` 用。translate の環境を借りる。1話の変換には含めない
TEXT = StageDef("translate", (), ("texts.json",), uses_source=True)
STAGE_NAMES = tuple(s.name for s in STAGES)

# 途中まで作った分を使って続けられるステージ
RESUMABLE = {"tts"}
# GPU が使えなくなったエラー(cudaErrorInvalidDevice など)。原因は不明で、動かし直すと通る。
# メモリ不足は、ステージの中で空けてやり直しているので含めない
GPU_ERROR = re.compile(r"cudaError|CUDA error(?!: out of memory)")


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextlib.contextmanager
def run_lock(wait: bool = False):
    """GPU を使うジョブを1本に限る、ユーザー単位のロック。プロセスが死ねば自動で外れる。"""
    path = lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            pid = f.read().strip() or "?"
            if not wait:
                raise BusyError(f"別の dub が実行中です (pid {pid})") from None
            print(
                f"dub: 別の dub (pid {pid}) が終わるのを待っています", file=sys.stderr, flush=True
            )
            fcntl.flock(f, fcntl.LOCK_EX)
            print("dub: 空いたので始めます", file=sys.stderr, flush=True)
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()))
        f.flush()
        yield


class Runner:
    def __init__(
        self,
        config: Config,
        workdir: Path,
        show_dir: Path,
        source: Path | None,
        meta: Meta,
        log=print,
    ):
        self.config = config
        self.workdir = workdir.resolve()
        self.show_dir = show_dir.resolve()
        self.meta = meta
        self.log = log
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.show_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.workdir / "manifest.json"
        self.source, self.manifest = self._open_manifest(source)

    def _open_manifest(self, source: Path | None) -> tuple[Path, Manifest]:
        chash = digest(self.config.model_dump())
        old = Manifest.load(self.manifest_path) if self.manifest_path.exists() else None
        if source is None:
            if old is None:
                raise StageError("初回は入力の音声ファイルを指定してください")
            source = Path(old.source)
        source = source.resolve()
        if not source.is_file():
            raise StageError(f"音声ファイルがありません: {source}")
        sha = file_sha256(source)
        m = Manifest(
            engine_version=__version__,
            config_hash=chash,
            source=str(source),
            source_sha256=sha,
            stages=old.stages if old else {},
        )
        return source, m

    # ---- ハッシュ ----

    def _code_digest(self, stage: str, adapter: str) -> str:
        """ステージの実装が変わったら作り直すためのハッシュ。"""
        h = hashlib.sha256()
        root = stage_dir(stage)
        # 使わない adapter の変更では作り直さない。`_` で始まるものは adapter 間の共有部品
        own = root / "adapters" / adapter
        files = [
            *root.glob("*.py"),
            *(root / "adapters").glob("_*.py"),
            *(own.rglob("*.py") if own.is_dir() else [own.with_suffix(".py")]),
            *(Path(__file__).parent / "stagelib").glob("*.py"),
            resolve_env(stage, adapter).project / "uv.lock",
        ]
        for p in sorted(files):
            h.update(p.name.encode())
            h.update(p.read_bytes())
        return h.hexdigest()[:16]

    def _expand(self, rel: str) -> list[Path]:
        p = self.workdir / rel
        if rel.endswith("/"):
            return sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else []
        return [p]

    def _hashes(self, sd: StageDef, sc: StageConfig) -> tuple[str, str]:
        config_hash = digest(
            {
                "adapter": sc.adapter,
                "params": sc.params,
                "code": self._code_digest(sd.name, sc.adapter),
            }
        )
        parts: dict[str, str] = {}
        if sd.uses_source:
            parts["@source"] = self.manifest.source_sha256
        if sd.uses_meta:
            parts["@meta"] = digest(self.meta.model_dump())
            if self.meta.transcript_path:
                parts["@transcript"] = file_sha256(Path(self.meta.transcript_path))
        for rel in sd.inputs:
            for f in self._expand(rel):
                if not f.exists():
                    raise StageError(f"{sd.name}: 入力がありません: {f}(前のステージが未実行)")
                parts[str(f.relative_to(self.workdir))] = file_sha256(f)
        # 声の手本のように、設定に書いたファイルは、中身が変わったときも作り直す
        for who, v in sorted((sc.params.get("voices") or {}).items()):
            if ref := (v or {}).get("ref"):
                f = Path(ref).expanduser()
                if not f.is_file():
                    raise StageError(f"{who} の手本の音声がありません: {f}")
                parts[f"@voice:{who}"] = file_sha256(f)
        return config_hash, digest(parts)

    def _outputs_exist(self, sd: StageDef) -> bool:
        return all((self.workdir / o).exists() for o in sd.outputs)

    # ---- 実行 ----

    def run_stage(self, name: str, force: bool = False) -> bool:
        """1ステージを実行する。スキップしたら False。"""
        sd = next(s for s in STAGES if s.name == name)
        sc = self.config.stages[name]
        config_hash, input_hash = self._hashes(sd, sc)
        rec = self.manifest.stages.get(name)
        if (
            not force
            and rec
            and rec.status == "done"
            and (rec.config_hash, rec.input_hash) == (config_hash, input_hash)
            and self._outputs_exist(sd)
        ):
            self.log(f"[{name}] スキップ(出力済み)")
            return False

        rec = StageRecord(
            status="running",
            adapter=sc.adapter,
            config_hash=config_hash,
            input_hash=input_hash,
            started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        self._record(name, rec)
        self.log(f"[{name}] 開始 (adapter: {sc.adapter})")
        t0 = time.monotonic()
        try:
            result, rec.peak_vram_mb = self._spawn_resuming(sd, sc)
            if not self._outputs_exist(sd):
                raise StageError(f"{name}: 出力が揃っていません: {sd.outputs}")
        except BaseException as e:
            rec.status, rec.error = "failed", (str(e) or type(e).__name__)
            rec.seconds = round(time.monotonic() - t0, 2)
            self.manifest.status = "failed"
            self._record(name, rec)
            raise
        rec.status = "done"
        rec.seconds = round(time.monotonic() - t0, 2)
        rec.models, rec.metrics = result.models, {**result.metrics, "fallbacks": result.fallbacks}
        self._record(name, rec)
        self.log(f"[{name}] 完了 {rec.seconds:.1f}s, ピークVRAM {rec.peak_vram_mb or 0}MB")
        return True

    def _record(self, name: str, rec: StageRecord) -> None:
        self.manifest.stages[name] = rec
        self.manifest.save(self.manifest_path)

    def _spawn_resuming(self, sd: StageDef, sc: StageConfig) -> tuple[StageResult, int | None]:
        """ステージを動かす。途中から続けられるステージが GPU のエラーで止まったら、1回だけ続ける。"""
        try:
            return self._spawn(sd, sc)
        except StageCrashError:
            log = self.workdir / "logs" / f"{sd.name}.log"
            if sd.name not in RESUMABLE or not GPU_ERROR.search(log.read_text("utf-8")):
                raise
            log.replace(log.with_suffix(".1.log"))  # 原因を調べられるように残す
        # 同じプロセスでは GPU の状態が戻らないことがあるので、新しいプロセスで続ける
        self.log(f"[{sd.name}] GPU のエラーで止まったので、続きからやり直します")
        result, peak = self._spawn(sd, sc)
        result.metrics["gpu_restarts"] = 1
        return result, peak

    def _spawn(self, sd: StageDef, sc: StageConfig) -> tuple[StageResult, int | None]:
        env = resolve_env(sd.name, sc.adapter)
        for e in (resolve_env(sd.name, a) for a in needed_adapters(sd.name, sc.adapter)):
            if not e.ready():
                raise StageError(
                    f"{e.name} の環境がありません。先に `dub setup` を実行してください"
                )
        logs = self.workdir / "logs"
        logs.mkdir(exist_ok=True)
        req = StageRequest(
            stage=sd.name,
            adapter=sc.adapter,
            params=sc.params,
            workdir=str(self.workdir),
            show_dir=str(self.show_dir),
            source=str(self.source),
            meta=self.meta,
            engine_version=__version__,
        )
        environ = clean_environ()
        environ["PATH"] = f"{env.path / 'bin'}{os.pathsep}{environ.get('PATH', '')}"
        environ.setdefault("PYTHONUNBUFFERED", "1")
        environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        environ.setdefault("PYTHONFAULTHANDLER", "1")  # 異常終了した場所をログに残す
        boot = Path(__file__).with_name("_stage_boot.py")
        with tempfile.TemporaryDirectory(prefix="dub-") as tmp:
            req.save(Path(tmp) / "request.json")
            result_path = Path(tmp) / "result.json"
            cmd = [str(env.python), str(boot), "--stage-dir", str(stage_dir(sd.name))]
            cmd += ["--request", f"{tmp}/request.json", "--result", str(result_path)]
            log_path = logs / f"{sd.name}.log"
            with log_path.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(
                    cmd,
                    env=environ,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    start_new_session=True,  # 中断時に子孫ごと止めて VRAM を確実に空ける
                )
                mon = VramMonitor(proc.pid)
                mon.start()
                try:
                    for line in proc.stdout:
                        lf.write(line)
                        if line.startswith(f"[{sd.name}]"):
                            self.log(line.rstrip())
                    code = proc.wait()
                finally:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGTERM)
                    peak = mon.stop()
            if code != 0:
                tail = "".join(log_path.read_text("utf-8").splitlines(keepends=True)[-15:])
                print(tail, file=sys.stderr)
                raise StageCrashError(f"{sd.name} が失敗しました (exit {code})。ログ: {log_path}")
            return StageResult.load(result_path), peak

    def translate_text(self) -> Path:
        """source(Texts の JSON)の文章を訳し、結果のファイルを返す。manifest には記録しない。"""
        sc = self.config.stages["translate"]
        params = sc.params if sc.adapter == "plamo" else {}
        self._spawn(TEXT, StageConfig(adapter="text", params=params))
        if not self._outputs_exist(TEXT):
            raise StageError("訳した文章がありません")
        return self.workdir / TEXT.outputs[0]

    def run_all(self, force: set[str] = frozenset()) -> bool:
        """全ステージを順に実行する。標準音声での代替があれば True を返す。"""
        self.manifest.status = "running"
        for s in STAGES:
            self.run_stage(s.name, force=s.name in force)
        fallback = any(r.metrics.get("fallbacks") for r in self.manifest.stages.values())
        self.manifest.status = "done_with_fallback" if fallback else "done"
        self.manifest.save(self.manifest_path)
        return fallback
