#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The chat template's token IDs (README.md section 8): llama-server (the pinned
# image) tokenizes the golden's rendered texts, then llmp-runtime tokenizes the
# same texts; chat_ids.py compares them. Under `spark-job --gpu`.
#
#   chat_ids.sh NAME
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
repo="$(cd "$here/../../.." && pwd)"
out="$LLMP_QG_DATA/${1:?NAME}" port=18930
golden="$here/golden/glm_chat_golden.json"
mkdir -p "$out"
"$f1/run.sh" server "$out/llama" "$port" -m "/model/$LLMP_QG_MODEL_FILE" -ngl 0 -c 2048 -np 1 &
server=$!
trap 'sudo -n docker rm -f "$LLMP_QG_PREFIX-llama" > /dev/null 2>&1 || true; wait $server || true' EXIT
for _ in $(seq 600); do
  curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
  kill -0 $server 2> /dev/null || { echo "server exited" >&2; exit 1; }
  sleep 1
done
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
python3 -I -B "$here/chat_ids.py" llama --base "http://127.0.0.1:$port" --golden "$golden" \
  --corpus "$corpus" --out "$out/llama-ids.json"
sudo -n docker rm -f "$LLMP_QG_PREFIX-llama" > /dev/null 2>&1 || true
python3 "$f1/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
  --store "$LLMP_QG_DATA/store" --artifact "$LLMP_QG_ARTIFACT" --out "$out/native" --slots 1 \
  --context 8192 --chunk 512 --alias "$LLMP_QG_ALIAS" -- \
  bash -c 'exec python3 -I -B "$0" native --golden "$1" --corpus "$4" --llama "$2" --out "$3"' \
  "$here/chat_ids.py" "$golden" "$out/llama-ids.json" "$out/ids-compare.json" "$corpus"
