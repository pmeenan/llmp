#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# X3K2's measurements on a Spark for F17's EXL3 keys (../m35-f17-qwen35/keys.sh). Raw output
# under $D (outside Git).
#
#   run.sh exl3-census KEY DEPTH CONC     ExLlamaV3 v1.6.6 (graphs on) under torch.profiler:
#                                         per-kernel (name, grid, block) table of ~8 decode steps
#   run.sh nsys KEY DEPTH CONC [TAG]      native ($RT) under nsys: Q35-C4's run.sh nsys-c census
#   run.sh g31-import g31-2               llmp import of the staged Gemma 4 31B EXL3 2.0 bpw into the
#                                         shared store (this tree's spark-native CLI); its artifact ID
#   run.sh g31-ids g31-2                  the runtime tokenizer's IDs of the reference corpus (D2f-1c's
#                                         tokenize_ids.py) for gate.sh
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/x3k2"
ids="$HOME/.local/share/llmp/m35-f17/ids"
ref="$(cd "$here/../../.." && pwd)/tools/reference"
image() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]['image_id'])" \
  "$ref/images/images.json" "$1"; }
mode="${1:?mode}"; shift
key="${1:?KEY}"
repo="$(cd "$here/../../.." && pwd)"
store="$HOME/.local/share/llmp/artifacts"
g31="$HOME/.local/share/llmp/models/turboderp/gemma-4-31b-it-exl3@37c1d76c"
case "$key" in
  g31-2) ;;
  *) source "$exp/m35-f17-qwen35/keys.sh" "$key"; ckdir="$(ckpt_dir)" ;;
esac
case "$mode" in
  g31-import)
    mkdir -p "$D/$key"
    "$repo/build/spark-native/src/cli/llmp" import "$g31" --store "$store" 2>&1 | tee "$D/$key/import.log" | tail -5
    grep -oE '[0-9a-f]{64}' "$D/$key/import.log" | tail -1 | tee "$D/$key/artifact.id" ;;
  g31-ids)
    a="$(cat "$D/$key/artifact.id")"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" \
      --store "$store" --artifact "$a" --out "$D/$key/ids-run" --slots 1 --context 32768 --chunk 0 --alias "$key" -- \
      python3 "$exp/m35-d2f1-recon-prefill/tokenize_ids.py" --corpus "$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt" \
      --chars 100000 --out "$D/$key/ids/ids.i32"
    rm -rf "$D/$key/ids-run"; sha256sum "$D/$key/ids/ids.i32"; wc -c "$D/$key/ids/ids.i32" ;;
  exl3-census)
    depth=$2 conc=$3
    o="$D/out/exl3-$key"; mkdir -p "$o"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o:/out" -v "$exp/m35-d2f1e:/e:ro" -v "$ids:/ids:ro" -v "$ckdir:/ckpt:ro" "$(image exl3)" \
      python3 -I -B /e/exl3_ops.py --model /ckpt --ids /ids/ids.i32 --out "/out/ops-$depth-c$conc.json" \
      --depth "$depth" --gen 40 --steps 24 --concurrency "$conc" --profile > "$o/ops-$depth-c$conc.log" 2>&1
    python3 -I "$here/trace_table.py" "$o/ops-$depth-c$conc.trace.json" --steps 8 --top 90 \
      > "$o/table-$depth-c$conc.txt"
    rm -f "$o/ops-$depth-c$conc.trace.json"
    grep "step wall" "$o/ops-$depth-c$conc.log" || true
    head -95 "$o/table-$depth-c$conc.txt" ;;
  nsys)
    bash "$exp/m35-q35c4/run.sh" nsys-c "$key" "$2" "$3" "${4:-}"
    mkdir -p "$D/out"; cp "$HOME/.local/share/llmp/q35c4/out/nsys-$key-native-$2-c$3${4:+-$4}/census.txt" \
      "$D/out/census-$key-$2-c$3${4:+-$4}.txt"
    rm -rf "$HOME/.local/share/llmp/q35c4/out/nsys-$key-native-$2-c$3${4:+-$4}" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
