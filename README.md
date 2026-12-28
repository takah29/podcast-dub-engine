# podcast-dub-engine

複数の話者による英語の会話音声を、日本語の会話音声(MP3)に変換するバッチエンジンです。

話者の識別、音声認識、翻訳、音声合成を一括して行い、話者ごとに異なる日本語の声で、元の会話に合わせた間を保って読み上げます。日本語音声のほかに、字幕と対訳も出力します。処理はすべて、ローカル環境で動作するオープンモデルで行います。個人で聴くことを目的としています。

## 動作要件

- Linux
- NVIDIA GPU(VRAM 16GB を想定。CUDA 12.8 以降に対応したドライバが必要)
- メインメモリ 64GB を想定(翻訳中に約 27GB を使用)
- ディスクの空き容量 約 55GB(モデル 約 37GB、実行環境 約 12GB)
- [uv](https://docs.astral.sh/uv/)、ffmpeg、C コンパイラ(変換中に PyTorch が使用)

Ubuntu では、uv 以外を次のコマンドで導入できます。

```bash
sudo apt install ffmpeg build-essential
```

## クイックスタート

```bash
git clone https://github.com/takah29/podcast-dub-engine.git
cd podcast-dub-engine
uv run dub setup
uv run dub run episode.mp3 --workdir work/ep1
```

初回の `dub setup` では、合計で約 37GB のモデルを Hugging Face から取得します。

変換が完了すると、日本語音声が `work/ep1/ja.mp3` に出力されます。入力には、ffmpeg で読み込める形式の英語音声を指定できます。処理時間の目安は、50分の音声で 30〜40分です(RTX 5070 Ti)。

## 使用方法

`dub run` に音声と、作業ディレクトリ(`--workdir`)を指定します。必要に応じて、次のオプションを追加できます。

```bash
uv run dub run episode.mp3 --workdir work/ep1 --show-dir shows/my-show --meta meta.json --config my.yaml
```

- `--show-dir`: 番組ごとのデータの保存先。同じ番組を継続して変換する場合に指定すると、名前を特定できた話者の声を次回以降も引き継ぎます
- `--meta`: 番組名、紹介文、公式の文字起こし、用語の訳し方を記載した JSON。人名や用語の誤りを減らせます
- `--config`: 広告を省くかどうか、読み上げの速度などの設定を記載した YAML

作業ディレクトリには、次のファイルを出力します。

| ファイル          | 内容                                                                                                                               |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `ja.mp3`          | 日本語音声(-16 LUFS)                                                                                                               |
| `transcript.json` | 発話ごとの原文、訳文、時刻、話者と、全体の要点、目次                                                                               |
| `ja.srt`          | 日本語音声に対応する字幕。1文ごとに区切り、話者が替わる箇所に名前を付けます                                                        |
| `bilingual.txt`   | 日本語音声での時刻、話者、訳文、原文を発話ごとに並べた対訳。広告として省いた箇所は、原文のみを記載します                           |
| `manifest.json`   | 全体の状態(`running` / `done` / `done_with_fallback` / `failed`)と、ステージごとの状態、使用モデル、処理時間、最大 VRAM 使用量など |

詳細は、次のドキュメントを参照してください。

- [コマンドの使用方法](docs/cli.md): オプションと入出力の形式、終了コード、トラブルシューティング、制限事項
- [設定の説明](docs/configuration.md): 設定ファイルの書き方と、項目の一覧

## 声の設定

既定では、同梱の日本語の声で読み上げます。男女各4種類の合成音声で、実在の人物の声ではありません。声の高さと響きから話者の性別を推定し、発話量の多い話者から順に、高さの近い声を割り当てます。同梱の声の一覧は [voices.yaml](stages/tts/voices/voices.yaml) を参照してください。

名前を特定できた話者の声は `<show-dir>/voices.yaml` に記録し、次回以降も同じ声を使用します。このファイルを編集すると、次回の変換から反映されます。

話者ごとの声や、文のつなぎ方は、`--config` で指定する YAML でも設定できます。[設定の説明](docs/configuration.md#声と話し方を変える) を参照してください。

### 元の音声を参照に使う

同梱の声の代わりに、元の音声を参照し、元の話者に近い声で読み上げることもできます。

```yaml
stages:
  tts:
    params:
      default_voice: original       # 既定は preset(同梱の声)
```

この設定を使用するには、話者本人の同意が必要です。これは、音声合成に使用する Irodori-TTS の利用条件で定められています。

話者ごとに、雑音が少なく落ち着いた話し方の区間(8〜15秒)を選び、参照に使用します。VoxCPM2 がその声で短い日本語の音声を生成し、それを手本として Irodori-TTS が本文を読み上げます。発話の短い話者については、すべての発話を連結して参照します。参照区間を取得できない話者には同梱の声を使用し、終了コード 2 を返します。

## 処理の構成

次のステージを順に実行します。各ステージの動作は [設定](docs/configuration.md#ステージごとの項目) で変更できます。

| ステージ | 処理 | 使用するモデル |
|---|---|---|
| `prepare` | 後続の処理で使用する WAV を作成し、発話区間を検出します | - |
| `asr` | 無音の位置で区切って音声認識を行い、単語ごとの時刻を付与します。公式の文字起こしがある場合は、その本文に置き換えます | [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) |
| `diarize` | 話者を識別し、声の特徴に基づいて誤りを補正したうえで、単語を発話にまとめます。発言中の短い相づちは除きます | [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)、[TitaNet Large](https://huggingface.co/nvidia/speakerverification_en_titanet_large)(補正) |
| `refs` | 話者の性別を声から推定し、参照に使用する区間を選びます | - |
| `translate` | 広告を除き、話者の人物像と用語を整理します。翻訳専用モデルによる訳を LLM が話し言葉に整え、原文との照合と日本語の校正を行います。要点と目次も生成します | [PLaMo 3 Translate 8B](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF)(翻訳)、[Gemma 4 26B A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)(推敲、校正など) |
| `tts` | 全文を読み上げた後、音声認識で検査し、読みの一致しない文を最大2回まで読み直します | [Irodori-TTS v5](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)、[VoxCPM2](https://huggingface.co/openbmb/VoxCPM2)(元の音声を参照する場合の手本の生成)、Cohere Transcribe 2(検査) |
| `assemble` | 元の会話に合わせた間隔で音声を並べ、音量を調整して MP3 に変換します。字幕と対訳も出力します | - |
