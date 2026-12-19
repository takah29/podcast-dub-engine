#!/usr/bin/env bash
# 評価のためだけに試す外部ツールの導入と片付け。本体(dub setup)はここを使わない。
#   eval/external.sh setup livoice   … eval/external/ に入れる
#   eval/external.sh clean           … eval/external/ をまるごと消す(ダウンロード済みのモデルは残る)
# 採用したものは stages/ の adapter として作り直し、評価が終わったら clean する。
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)/external"
unset LD_LIBRARY_PATH VIRTUAL_ENV

setup_livoice() { # 音声から音声へ直接訳すモデル(Apache-2.0。EU 域内での利用は対象外)
  local d="$root/livoice" rev=3744e42bc8dee275a18905ac76632b5a3c290d4e
  [ -d "$d" ] || git clone -q https://github.com/Tencent/LIVoice-Simul "$d"
  git -C "$d" checkout -q "$rev"
  uv venv -q --clear --python 3.11 "$d/.venv"
  uv pip install -q --python "$d/.venv/bin/python" torch==2.9.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q --python "$d/.venv/bin/python" -r "$d/requirements.txt"
}

case "${1:-}" in
  setup) mkdir -p "$root"; "setup_${2:?ツール名を指定してください(livoice)}" ;;
  clean) rm -rf "$root"; echo "削除しました: $root" ;;
  *) sed -n '2,5p' "$0"; exit 64 ;;
esac
