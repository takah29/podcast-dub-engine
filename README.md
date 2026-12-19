# podcast-dub-engine

英語ポッドキャスト1話の音声を、話者の声質を保った日本語音声(mp3)に変換するバッチエンジンです。すべてローカルで動くオープンモデルで構成し、個人で聴くことを目的にしています。

> [!IMPORTANT]
> 他人の声を複製する機能を含みます。変換した音声の公開や配布、本人になりすます使い方はしないでください。使うモデルのライセンスと利用条件にも従ってください。

## 必要なもの

- Linux、NVIDIA GPU(CUDA 12.8 以降に対応したドライバ、VRAM 16GB を想定)
- [uv](https://docs.astral.sh/uv/) と ffmpeg
- 初回はモデルの重みを Hugging Face からダウンロードします

## 使い方

ほかのプロジェクトからは、ライブラリとして import せず CLI として呼び出します。

```bash
uv add "dub-core @ git+https://github.com/<owner>/podcast-dub-engine@<tag>#subdirectory=packages/dub-core"
uv run dub setup
uv run dub run episode.mp3 --workdir work/ep1 --show-dir shows/my-show --meta meta.json
```

`dub setup` は、ステージごとの仮想環境を `${XDG_DATA_HOME:-~/.local/share}/dub/envs/<版>/` に作ります。モデルどうしの依存が衝突しないよう、環境もプロセスもステージごとに分かれています。

### コマンド

| コマンド | 内容 |
|---|---|
| `dub setup [--config <yaml>]` | 設定で使うステージの環境を作る。作成済みなら何もしない |
| `dub run <audio> --workdir <dir> [オプション]` | 1話を変換する |
| `dub stage <name> --workdir <dir> [--audio <audio>] [--force]` | 1ステージだけを実行する(開発用) |
| `dub --version` | 版を表示する |

`dub run` のオプション:

| オプション | 内容 |
|---|---|
| `--show-dir <dir>` | 番組ごとに蓄積するデータの置き場所(既定は `<workdir>/show`)。読み方辞書 `dict.yaml` を読み書きする |
| `--meta <json>` | 番組の情報(下記) |
| `--config <yaml>` | 既定の設定 [configs/default.yaml](configs/default.yaml) に重ねる設定 |
| `--keep-jingles` | 最初の発話より前と、最後の発話より後の元音声を残す |
| `--force <stage>` | 指定したステージを作り直す(複数指定できる) |
| `--wait` | 別の `dub` が実行中なら、終わるまで待つ |

### 終了コード

| コード | 意味 |
|---|---|
| 0 | 成功 |
| 1 | 失敗。`<workdir>/logs/<stage>.log` に詳細がある。再実行すると続きから再開する |
| 2 | 完了したが、一部の文を標準音声で代替した |
| 3 | 別の `dub` が実行中(GPU を使うジョブは常に1本) |
| 64 | 引数の誤り |

### `--meta` の JSON

どの項目も省略できます。

```json
{
  "show": "番組名",
  "title": "回のタイトル",
  "show_notes": "紹介文。固有名詞の認識と訳に使う",
  "transcript_path": "公式文字起こし(この JSON からの相対パス可)",
  "glossary": {"Jane Doe": "ジェーン・ドウ"}
}
```

## 出力

`<workdir>` に次のファイルができます。形式の定義は [schemas.py](packages/dub-core/src/dub_core/schemas.py) にあり、`dub_core.schemas` は軽い依存だけで import できます。

- `ja.mp3`: 日本語音声(-16 LUFS)
- `transcript.json`: 発話の一覧。`schema_version`、`engine_version`、`title`、`duration` と、次の `items`

  | 項目 | 内容 |
  |---|---|
  | `id`, `speaker`, `speaker_name` | 発話 ID、話者 ID、話者の名前(分かった場合) |
  | `start`, `end` | 元音声での時刻(秒) |
  | `ja_start`, `ja_end` | 日本語音声での時刻(秒)。読み上げていなければ `null` |
  | `en`, `ja` | 原文と訳文 |
  | `skip`, `reason` | 読み上げない発話と、その理由(`backchannel` / `filler` / `ad`) |

- `manifest.json`: `schema_version`、`engine_version`、`config_hash`、入力のハッシュ、全体の `status`(`running` / `done` / `done_with_fallback` / `failed`)と、ステージごとの状態、モデル、設定のハッシュ、処理時間、ピーク VRAM、指標

入力と設定が変わらないステージは、再実行するとスキップされます。

## 仕組み

| ステージ | 処理 |
|---|---|
| `prepare` | ASR 用と手本用の wav を作り、発話区間を検出する |
| `asr` | 無音の位置で区切って認識し、単語ごとの時刻を付ける |
| `diarize` | 話者を分け、発話にまとめる。発言の途中の短い相づちは除いて前後をつなぐ |
| `refs` | 話者ごとに、声の手本にする 8〜15 秒の区間を選ぶ |
| `translate` | 回全体から話者の人物像と用語を決め、会話の流れに沿って話し言葉に訳す |
| `tts` | 文ごとに読み上げ、聞き取り直して読みが合わなければ作り直す |
| `assemble` | 間を空けて並べ、音量を揃えて mp3 にする |

使うモデルは `--config` の YAML で、ステージごとに adapter とパラメータを指定して切り替えます。adapter は [stages/](stages/) にあります。

## 開発

```bash
uv run pytest              # dub-core
cd eval && uv run pytest   # 評価指標(モデルを使うテストは -m slow)
```

## ライセンス

[MIT](LICENSE.md)。モデルの重みは、それぞれのライセンスに従います。
