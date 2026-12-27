# podcast-dub-engine

英語ポッドキャスト1話の音声を、話し言葉の日本語音声(mp3)に変換するバッチエンジンです。話者ごとに違う声で読み上げます。声は、元の話者の声の複製(既定)か、同梱の日本語の声から選べます。すべてローカルで動くオープンモデルで構成し、個人で聴くことを目的にしています。

> [!IMPORTANT]
> 他人の声を複製する機能を含みます。変換した音声の公開や配布、本人になりすます使い方はしないでください。使うモデルのライセンスと利用条件にも従ってください。

## 必要なもの

- Linux、NVIDIA GPU(CUDA 12.8 以降に対応したドライバ、VRAM 16GB を想定)
- メインメモリ 64GB を想定(翻訳中に約 27GB 使う)
- [uv](https://docs.astral.sh/uv/)、git、ffmpeg、C コンパイラ(Ubuntu なら `sudo apt install git ffmpeg build-essential`)。C コンパイラは、変換中に PyTorch が使います
- ディスクの空き 50GB ほど(モデルの重みが約 33GB、ステージの環境が約 14GB)

既定のモデルは、どれも登録やトークンなしで Hugging Face から取得できます。

処理時間の目安(RTX 5070 Ti)は、元の音声の長さの 1.3〜2 倍です。10分前後の回で 15〜20分、50分前後の回で 1〜1.5時間かかります。英語の用語や数字が多い番組ほど、読み上げの作り直しが増えて長くなります。初回の `dub setup` は、約 33GB のモデルの取得を含むので、回線の速さによっては 15分以上かかります。

## はじめに

```bash
git clone https://github.com/takah29/podcast-dub-engine.git
cd podcast-dub-engine
uv run dub setup
uv run dub run episode.mp3 --workdir work/ep1
```

`work/ep1/ja.mp3` が日本語音声です。入力は ffmpeg が読める音声なら何でも使えます。同じ番組を続けて変換するときは、`--show-dir` に番組ごとのディレクトリを渡すと、話者の声や読み方が回をまたいで揃います。

## 使い方

ほかのプロジェクトからは、ライブラリとして import せず CLI として呼び出します。

```bash
uv add "dub-core @ git+https://github.com/takah29/podcast-dub-engine@main#subdirectory=packages/dub-core"
uv run dub setup
uv run dub run episode.mp3 --workdir work/ep1 --show-dir shows/my-show --meta meta.json
```

版を固定するときは、`@main` の代わりにコミットを指定してください。

`dub setup` は、ステージごとの仮想環境を `${XDG_DATA_HOME:-~/.local/share}/dub/envs/<版>/` に作り、使うモデルを Hugging Face のキャッシュに取得します。モデルどうしの依存が衝突しないよう、環境もプロセスもステージごとに分かれています。

### コマンド

| コマンド | 内容 |
|---|---|
| `dub setup [<adapter>] [--config <yaml>] [--no-models]` | 設定で使うステージの環境を作り、モデルを取得する。揃っていれば確認だけ。`<adapter>` を書くと、それを使う構成で揃え、以後の `dub run` でも選び直すまで使う。`--no-models` ならモデルは初回の実行時に取得する |
| `dub run <audio> --workdir <dir> [オプション]` | 1話を変換する |
| `dub stage <name> --workdir <dir> [--audio <audio>] [--force]` | 1ステージだけを実行する(開発用)。`dub run` のオプションも使える |
| `dub translate-text <in.json> <out.json> [--config <yaml>] [--wait]` | 番組名や紹介文などの短い文章を PLaMo で訳す(下記) |
| `dub --version` | 版を表示する |

`dub run` のオプション:

| オプション | 内容 |
|---|---|
| `--show-dir <dir>` | 番組ごとに蓄積するデータの置き場所(既定は `<workdir>/show`)。話者ごとの声 `voices.yaml` を読み書きする |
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
| 2 | 完了したが、声の手本がまったく取れない話者を標準音声(同梱の声)で読んだ |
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

公式文字起こしは VTT、SRT、JSON(Podcasting 2.0 の形)、TXT を読めます。音声認識で得た時刻に公式の本文を当てはめるので、人名や数字の誤りが減ります。公式の本文にない広告などは、音声認識の結果を使います。

### `dub translate-text` の JSON

入力と出力は同じ形です(`dub_core.schemas.Texts`)。`texts` は順に訳し、前の訳を後の訳の文脈に使います。改行と、URL だけの行はそのまま残ります。`dub run` と同じロックを使うので、変換中は終了コード 3 になります。

出力は、1件訳し終えるごとに書き直します。途中で止めても、訳し終えた分は残ります。

```json
{"items": [{"id": "ep1", "context": "番組名", "texts": ["回のタイトル", "紹介文"]}]}
```

### 声の設定

既定では、元の話者の声を複製して読み上げます。手本には、話者ごとに雑音の少ない区間のうち、落ち着いた話し方の区間を選びます。複製した声は手本の話し方の勢いと音色を引き継ぐので、張りのある語りを手本にすると、全体が硬く聞こえるためです。

同梱の日本語の声(実在の人の声ではありません)を使うときは、`default_voice: preset` にします。名前の分かった話者の声は `<show-dir>/voices.yaml` に記録し、次の回も同じ声にします。このファイルを書き換えると、次の回からその声になります。同梱の声の一覧は [voices.yaml](stages/tts/voices/voices.yaml) にあります。

`--config` では、次のように指定できます。

```yaml
stages:
  refs:
    params:
      prefer: clean                 # 手本に、最も雑音の少ない区間を選ぶ(既定は calm: 落ち着いた区間)
  tts:
    params:
      default_voice: preset         # 指定のない話者は、同梱の声で読む(既定は clone: 元の声を複製)
      voices:                       # 話者の名前か記号(S1 など)ごとの指定
        ジェーン・ドウ: {preset: soft-female-3}
        S2: {ref: /path/to/voice.wav, text: "その音声の書き起こし"}
      chain: false                  # 文ごとに別々に読む(既定は true)
```

既定では、同じ発話の2文目からは、前の文の音声に続けて読ませます。文ごとに話し方の勢いが切り替わるのを抑えますが、2文目以降がやや速く、声がやや高くなります。気になるときは `chain: false` にしてください。1人が長く話す所で、後半ほど雑音っぽくなるときは、`chain: first`(2文目以降はどれも発話の最初の文に続ける)にすると積み重なりません。

ほんの少ししか話さない人は、発話を全部つないで手本にします。1〜2秒の手本では、本人にあまり似ないことがあります。手本がまったく取れない話者だけ、同梱の声で代えます(終了コード 2)。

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
  | `cut` | 発話の一部だけを広告として省いたときの、省いた原文(`en` の中の、続いた部分ごと)。無ければ空 |

  ほかに、LLM が訳から作った `points`(要点。`text` と、根拠の発話 `ids`)と `chapters`(目次。話題が始まる発話の `id` と `title`)があります。作れなかったときは空です。要点には間違いが混ざることがあります

- `ja.srt`: 日本語音声に合わせた字幕。1文ずつで、話し手が変わったところに名前を付ける
- `bilingual.txt`: 発話ごとに、日本語音声での時刻・話者・訳・原文を並べた対訳。広告として省いた発話は原文だけ載せ、一部だけ省いた発話には省いた原文を添える
- `manifest.json`: `schema_version`、`engine_version`、`config_hash`、入力のハッシュ、全体の `status`(`running` / `done` / `done_with_fallback` / `failed`)と、ステージごとの状態、モデル、設定のハッシュ、処理時間、ピーク VRAM、指標

入力と設定が変わらないステージは、再実行するとスキップされます。

## うまくいかないとき

- 失敗したら、`<workdir>/logs/<stage>.log` を見てください。同じコマンドで再実行すると、終わったステージを飛ばして続きから始めます。
- 辞書や声の指定を変えたあとは、`--force <stage>` でそのステージから作り直します。入力と設定が同じなら同じ結果になるので、何も変えずに作り直しても訳や声は変わりません。読み上げは文ごとに保存してあり、`--force tts` でも、訳と声が変わっていない文は作り直しません。
- 声が合わない話者は、`<show-dir>/voices.yaml` で声を指定してから `--force tts` で作り直してください。
- 人名や用語の表記は、`--meta` の `glossary` に書くと、翻訳で使われます(変換済みの回は `--force translate`)。
- GPU を使うジョブは常に1本です。別の `dub` が動いていると終了コード 3 で止まります。`--wait` を付けると、終わるまで待ちます(`dub setup` はいつも待ちます)。待っている間は、その旨を表示します。

## 限界

- **誤訳が残ります**。50分前後の回で、意味の違う訳が 1〜2 か所ほど残ります。慣用句と短い返事の取り違えが多いので、大事な所は `bilingual.txt` で原文と見比べてください。
- **読み違いが残ります**。文ごとに聞き取り直して確かめていますが、英字の略語、一部の名前、ごく短い文は崩れることがあります。
- **声は話者の声の高さで割り当てます**。境目の高さの人には、合わない声が当たることがあります。同梱の声は低い声4・高い声3なので、それより話者が多い回では同じ声を使い回します。
- **広告は自動で省きます**。ただし、出演者が自分で読む宣伝は、残ることも消えることもあります。何を省いたかは `logs/translate.log` に出ます。
- BGM や効果音は入りません。読み上げた文を並べて作るためです。冒頭と末尾の元音声(ジングルなど)は、`--keep-jingles` で残せます。

## 仕組み

| ステージ | 処理 |
|---|---|
| `prepare` | ASR 用と手本用の wav を作り、発話区間を検出する |
| `asr` | 無音の位置で区切って認識し、単語ごとの時刻を付ける。公式文字起こしがあれば本文を差し替える |
| `diarize` | 話者を分け、声の特徴で取り違えや、1人にまとめられた別人を直して、発話にまとめる。発言の途中の短い相づちは除いて前後をつなぐ |
| `refs` | 話者ごとに、声の手本にする 8〜15 秒の区間を選ぶ |
| `translate` | 広告を除き、話者の人物像と用語を決めてから、翻訳専用モデルの下訳を LLM が話し言葉に整える。最後に原文と突き合わせて意味のずれを直し、日本語の字句を校正する |
| `tts` | 全文を読み上げてから、まとめて聞き取り直し、読みの合わない文だけを読み直す(最大3回) |
| `assemble` | 元の会話に合わせた間を空けて並べ、音量を揃えて mp3 にする。字幕と対訳も書き出す |

既定のモデルは次のとおりです。

| ステージ | モデル | ライセンス |
|---|---|---|
| `asr` | [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | Apache 2.0 |
| `diarize` | [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | OpenMDW 1.1 |
| `diarize`(話者の見直し) | [TitaNet Large](https://huggingface.co/nvidia/speakerverification_en_titanet_large) | CC BY 4.0 |
| `translate` | [PLaMo 3 Translate 8B](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF) | PLaMo Community License |
| `translate` | [Gemma 4 26B A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Apache 2.0 |
| `tts` | [Irodori-TTS v5](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | MIT |
| `tts`(日本語の手本を作る) | [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Apache 2.0 |
| `tts`(聞き取り直し) | `asr` と同じ Cohere Transcribe 2 | Apache 2.0 |

各モデルの使用条件に従ってください。

使うモデルは、`dub setup <adapter>` で選ぶか、`--config` の YAML でステージごとに adapter とパラメータを指定して切り替えます。両方あるときは `--config` が優先です。adapter は [stages/](stages/) にあります。

## 開発

```bash
uv run ruff check . && uv run ty check   # 書き方と型の検査
uv run pytest              # dub-core
cd eval && uv run pytest   # 評価指標(モデルを使うテストは -m slow)
```

## ライセンス

[MIT](LICENSE.md)。モデルの重みは、それぞれのライセンスに従います。
