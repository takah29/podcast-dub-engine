from __future__ import annotations

import argparse
import io
import signal
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from . import __version__

if TYPE_CHECKING:
    from .config import Config
    from .runner import Runner
    from .schemas import Meta

EXIT_OK, EXIT_FAILED, EXIT_FALLBACK, EXIT_BUSY, EXIT_USAGE = 0, 1, 2, 3, 64


class Parser(argparse.ArgumentParser):
    """引数の誤りを、独自の終了コードで知らせる"""

    def error(self, message: str) -> NoReturn:
        # 終了コード 2 は「標準音声で代替」に使う
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: {message}\n")


def build_parser() -> Parser:
    """コマンドと引数の定義"""
    ap = Parser(
        prog="dub",
        description="英語ポッドキャストの音声を、話者の声質を保った日本語音声に変換する",
        epilog="終了コード: 0=成功 1=失敗 2=完了(一部の話者を標準音声で代替) 3=別の dub が実行中 64=引数の誤り",
    )
    ap.add_argument("--version", action="version", version=f"dub {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=Parser)

    s = sub.add_parser("setup", help="実行に必要な環境とモデルを揃える(揃っていれば確認だけ)")
    s.add_argument(
        "adapter",
        nargs="*",
        help="使う adapter を選ぶ。以後の dub run でも、選び直すまでこれを使う",
    )
    s.add_argument(
        "--no-models", action="store_true", help="モデルは取得しない(初回の実行時に取得)"
    )
    s.add_argument("--config", type=Path, help="使う adapter を変える設定 (YAML)")

    def common(p):
        """run と stage に共通の引数"""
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

    x = sub.add_parser("translate-text", help="番組名や紹介文などの短い文章を PLaMo で訳す")
    x.add_argument("input", type=Path, help="訳す文章の JSON(schemas.Texts)")
    x.add_argument("output", type=Path, help="訳文の書き出し先(同じ形)")
    x.add_argument("--config", type=Path, help="既定の設定に重ねる YAML")
    x.add_argument("--wait", action="store_true", help="別の dub が終わるまで待つ")
    return ap


def main(argv: list[str] | None = None) -> None:
    sys.exit(run(argv))


def run(argv: list[str] | None = None) -> int:
    """コマンドを実行し、終了コードを返す"""
    ap = build_parser()
    a = ap.parse_args(argv)
    # --help / --version を軽くするため、使うものは関数の中で import する
    from .envs import EnvError
    from .runner import BusyError, StageError

    signal.signal(signal.SIGTERM, _on_term)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    commands = {"setup": _setup, "translate-text": _translate_text, "run": _convert}
    try:
        return commands.get(a.cmd, _run_stage)(ap, a)
    except BusyError as e:
        print(f"dub: {e}", file=sys.stderr)
        return EXIT_BUSY
    except (StageError, EnvError, ValueError, OSError) as e:
        print(f"dub: {e}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        print("dub: 中断しました(再実行すると続きから再開します)", file=sys.stderr)
        return EXIT_FAILED


def _on_term(*_) -> None:
    """ステージのプロセスを止めてから終わるため"""
    raise KeyboardInterrupt


def _setup(ap: Parser, a: argparse.Namespace) -> int:
    """環境とモデルを揃え、使う adapter の選択を保存する"""
    from .config import load_config, load_selected, save_selected
    from .envs import adapter_stages, setup_all
    from .runner import run_lock

    known = adapter_stages()
    if bad := [n for n in a.adapter if n not in known]:
        ap.error(f"未知の adapter: {', '.join(bad)}({', '.join(sorted(known))})")
    chosen = {known[n]: n for n in a.adapter}
    if len(chosen) < len(set(a.adapter)):
        ap.error("同じステージの adapter は、1つだけ選んでください")
    with run_lock(wait=True):
        selected = load_selected() | chosen
        setup_all(load_config(a.config, selected), models=not a.no_models)
        if chosen:
            save_selected(selected)
    return EXIT_OK


def _translate_text(ap: Parser, a: argparse.Namespace) -> int:
    """短い文章を訳す。訳し終えた分から出力に書く"""
    from .config import load_config
    from .fsutil import write_atomic
    from .runner import TEXT, Runner, run_lock
    from .schemas import Meta, Texts

    config = load_config(a.config)
    Texts.load(a.input)
    with run_lock(wait=a.wait), tempfile.TemporaryDirectory(prefix="dub-text-") as tmp:
        work = Path(tmp)
        done = work / TEXT.outputs[0]

        def log(line: str) -> None:
            if done.exists():  # 1件ごとに渡す
                write_atomic(a.output, done.read_bytes())
            print(line)

        Runner(config, work, work / "show", a.input, Meta(), log).translate_text()
        write_atomic(a.output, done.read_bytes())
    return EXIT_OK


def _convert(ap: Parser, a: argparse.Namespace) -> int:
    """1話を変換する"""
    from .runner import run_lock

    config, meta = _inputs(ap, a, a.force)
    with run_lock(wait=a.wait):
        runner = _runner(a, config, meta)
        fallback = runner.run_all(force=set(a.force))
    print(f"完了: {runner.workdir / 'ja.mp3'}")
    return EXIT_FALLBACK if fallback else EXIT_OK


def _run_stage(ap: Parser, a: argparse.Namespace) -> int:
    """1ステージだけを実行する"""
    from .runner import run_lock

    config, meta = _inputs(ap, a, [a.name])
    with run_lock(wait=a.wait):
        _runner(a, config, meta).run_stage(a.name, force=a.force)
    return EXIT_OK


def _inputs(ap: Parser, a: argparse.Namespace, stages: list[str]) -> tuple[Config, Meta]:
    """設定と、番組の情報。stages は引数で指定されたステージ"""
    from .config import load_config, load_selected
    from .runner import STAGE_NAMES
    from .schemas import Meta

    config = load_config(a.config)
    for n in stages:
        if n not in STAGE_NAMES:
            ap.error(f"未知のステージ: {n}({', '.join(STAGE_NAMES)})")
    meta = Meta.load(a.meta) if a.meta else Meta()
    if meta.transcript_path and a.meta:
        # meta ファイルからの相対パス
        meta.transcript_path = str((a.meta.resolve().parent / meta.transcript_path).resolve())
    if a.keep_jingles:
        config.stages["assemble"].params["keep_jingles"] = True
    for stage, name in load_selected().items():
        if config.stages[stage].adapter == name:
            print(f"{stage}: {name} を使います(dub setup で選択)")
    return config, meta


def _runner(a: argparse.Namespace, config: Config, meta: Meta) -> Runner:
    """作業ディレクトリに書くので、ロックを取ってから作る"""
    from .runner import Runner

    return Runner(
        config=config,
        workdir=a.workdir,
        show_dir=a.show_dir or a.workdir / "show",
        source=a.audio,
        meta=meta,
    )


if __name__ == "__main__":
    main()
