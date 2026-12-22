"""`dub` コマンド。"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from . import __version__

EXIT_OK, EXIT_FAILED, EXIT_FALLBACK, EXIT_BUSY, EXIT_USAGE = 0, 1, 2, 3, 64


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse 既定の終了コード 2 は「標準音声で代替」と衝突するので変える
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    ap = Parser(
        prog="dub",
        description="英語ポッドキャストの音声を、話者の声質を保った日本語音声に変換する",
        epilog="終了コード: 0=成功 1=失敗 2=完了(一部の文を標準音声で代替) 3=別の dub が実行中 64=引数の誤り",
    )
    ap.add_argument("--version", action="version", version=f"dub {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=Parser)

    s = sub.add_parser("setup", help="実行に必要な環境とモデルを揃える(揃っていれば確認だけ)")
    s.add_argument(
        "adapter",
        nargs="*",
        help="既定では使わない adapter を足す。書くと、その adapter だけを揃える",
    )
    s.add_argument(
        "--no-models", action="store_true", help="モデルは取得しない(初回の実行時に取得)"
    )
    s.add_argument("--config", type=Path, help="使う adapter を変える設定 (YAML)")

    def common(p):
        p.add_argument("--workdir", type=Path, required=True, help="この回の作業ディレクトリ")
        p.add_argument("--show-dir", type=Path, help="番組ごとの蓄積データ(既定: <workdir>/show)")
        p.add_argument("--meta", type=Path, help="show notes・公式文字起こしのパスなどの JSON")
        p.add_argument("--config", type=Path, help="既定の設定に重ねる YAML")
        p.add_argument("--keep-jingles", action="store_true", help="冒頭と末尾の元音声を残す")
        p.add_argument("--wait", action="store_true", help="別の dub が終わるまで待つ")

    r = sub.add_parser("run", help="1話を変換する")
    r.add_argument("audio", type=Path)
    common(r)
    r.add_argument("--force", action="append", default=[], metavar="STAGE", help="作り直すステージ")

    t = sub.add_parser("stage", help="単一ステージを実行する(開発用)")
    t.add_argument("name")
    t.add_argument("--audio", type=Path, help="入力音声(manifest があれば省略可)")
    common(t)
    t.add_argument("--force", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    sys.exit(run(argv))


def run(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    # 重い処理の import は、--help / --version では行わない
    from .config import load_config
    from .envs import EnvError, only_adapter, setup_all
    from .runner import STAGE_NAMES, BusyError, Runner, StageError, run_lock
    from .schemas import Meta

    def on_term(*_):
        raise KeyboardInterrupt  # ステージのプロセスを止めてから終わるため

    signal.signal(signal.SIGTERM, on_term)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # パイプ越しでも進捗をすぐ出す
    try:
        config = load_config(a.config)
        if a.cmd == "setup":
            try:
                configs = [only_adapter(config, n) for n in a.adapter] or [config]
            except ValueError as e:
                ap.error(str(e))
            with run_lock(wait=True):
                for c in configs:
                    setup_all(c, models=not a.no_models)
            return EXIT_OK

        names = [a.name] if a.cmd == "stage" else a.force
        for n in names:
            if n not in STAGE_NAMES:
                ap.error(f"未知のステージ: {n}({', '.join(STAGE_NAMES)})")
        meta = Meta.load(a.meta) if a.meta else Meta()
        if meta.transcript_path and a.meta:
            # meta ファイルからの相対パスを許す
            meta.transcript_path = str((a.meta.resolve().parent / meta.transcript_path).resolve())
        if a.keep_jingles:
            config.stages["assemble"].params["keep_jingles"] = True
        with run_lock(wait=a.wait):
            runner = Runner(
                config=config,
                workdir=a.workdir,
                show_dir=a.show_dir or a.workdir / "show",
                source=a.audio,
                meta=meta,
            )
            if a.cmd == "stage":
                runner.run_stage(a.name, force=a.force)
                return EXIT_OK
            fallback = runner.run_all(force=set(a.force))
        print(f"完了: {runner.workdir / 'ja.mp3'}")
        return EXIT_FALLBACK if fallback else EXIT_OK
    except BusyError as e:
        print(f"dub: {e}", file=sys.stderr)
        return EXIT_BUSY
    except (StageError, EnvError, ValueError, OSError) as e:
        print(f"dub: {e}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        print("dub: 中断しました(再実行すると続きから再開します)", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    main()
