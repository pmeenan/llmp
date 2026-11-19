#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice KVB's measurements (README.md), one mode per job step on a Spark. Data lives in $D
# (outside Git). MODEL: m2/m3/m4 (Mistral Small 4 EXL3 2.03/3.03/4.03). ARM: `main` (a refbuild of
# the main tip, $KVB_MAIN = its build dir) on the artifact main imported ($old), or `new` (this
# tree's spark-native) on the artifact this tree imported (the scratch store $D/MODEL/store, same
# artifact ID: a re-import replaces). `mixed` is the new binary on the old artifact (merged kv_b).
#
#   run.sh import MODEL                  this tree's importer, from the archive -> $D/MODEL/store
#   run.sh ids MODEL                     the corpus's token IDs (one tokenizer for both arms)
#   run.sh verify MODEL                  verify_split.py: new tensors = the old kv_b's elements, rest byte-equal
#   run.sh drop MODEL ARM                POSIX_FADV_DONTNEED on the arm's artifact (RE-057)
#   run.sh plans ARM MODEL               --debug-plans chat of a 24 KB prompt; counts of the plan's ops
#   run.sh batch ARM MODEL CELLS REPEATS NAME   bench.py batch (C1/C2/C4 decode after 1,024), solo greedy tokens
#   run.sh abdepth MODEL DEPTH REPS TAG  REPS alternated main/new pairs of bench.py speed (C1 prefill of DEPTH, 128 decoded)
#   run.sh ab MODEL CELLS REPS TAG       REPS alternated main/new pairs of `batch`, order flipping each pair
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/kvb"
old_store="$HOME/.local/share/llmp/artifacts"
NEW="$repo/build/spark-native"
archive=/mnt/llm/checkpoints/hf
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
ids() { echo "$D/ids-$1/ids.i32"; }   # the corpus tokenized once by the new tree's server
rt() { case "$1" in new|mixed) echo "$NEW/src/runtime/llmp-runtime" ;; main) echo "${KVB_MAIN:?KVB_MAIN}/src/runtime/llmp-runtime" ;; *) exit 2 ;; esac; }
store() { case "$1" in new) echo "$D/$2/store" ;; main|mixed) echo "$old_store" ;; esac; }
ckpt() {
  case "$1" in
    m2) echo "$archive/turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1" ;;
    m3) echo "$archive/turboderp/Mistral-Small-4-119B-2603-exl3@0c2fc726b6be9359236c75eed71eda97ddc2a156" ;;
    m4) echo "$archive/turboderp/Mistral-Small-4-119B-2603-exl3@1aabb209e7961258acea420e9e62b45c5bb80351" ;;
    *) exit 2 ;;
  esac
}
artifact() {
  case "$1" in
    m2) echo c69363808aaee0202d1483bf47f35440e1abd50bff0fa40ed28ddfb3ae5fcc9c ;;
    m3) echo 40f14dee2157cbb9c13715a5f804380d2197d9e715fe3b0338a4fdaba0adf82a ;;
    m4) echo b322f5150775538ddd9b4a356b294830195b5f4cdf41344f2450cfaf0b1a6e93 ;;
    *) exit 2 ;;
  esac
}
mode="${1:?mode}"; shift
mkdir -p "$D/out"
case "$mode" in
  import)
    m=$1; mkdir -p "$D/$m"
    "$NEW/src/cli/llmp" import "$(ckpt "$m")" --store "$D/$m/store" 2>&1 | tee "$D/$m/import.log" | tail -15 ;;
  ids)
    m=$1
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt new)" --store "$D/$m/store" \
      --artifact "$(artifact "$m")" --out "$D/$m/ids-run" --slots 1 --context 32768 --chunk 0 --alias "$m" -- \
      python3 "$exp/m35-d2f1-recon-prefill/tokenize_ids.py" --corpus "$corpus" --chars 100000 --out "$(ids "$m")"
    sha256sum "$(ids "$m")" ;;
  verify)
    m=$1
    python3 -I "$here/verify_split.py" "$old_store/$(artifact "$m")" "$D/$m/store/$(artifact "$m")" ;;
  drop)
    m=$2; find -H "$(store "$1" "$m")/$(artifact "$m")" -type f -print0 | python3 -I -c "
import os, sys
for p in sys.stdin.buffer.read().split(b'\\0'):
    if p:
        fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
    grep -E "MemFree|^Cached" /proc/meminfo | tr -s ' ' | paste -sd' ' ;;
  plans)
    arm=$1 m=$2
    out="$D/out/plans-$m-$arm"; rm -rf "$out"; mkdir -p "$out"
    cat > "$out/node.toml" << TOML
schema_version = 2
[storage]
data_dir = "$out/data"
installed = "$(store "$arm" "$m")"
[models.$m]
artifact = "$(artifact "$m")"
context = 16384
max_slots = 1
TOML
    head -c 24000 "$corpus" > "$out/prompt.txt"
    "$(rt "$arm")" --config "$out/node.toml" --anchor "$out/enrollment" \
      chat --debug-plans --plain --max-tokens 8 --turn "$m" "$(cat "$out/prompt.txt")" \
      > "$out/chat.out" 2> "$out/chat.log" || rc=$?
    rm -rf "$out/data"; tail -c 300 "$out/chat.out"; echo
    echo "--- plan lines naming a permute/cont/cpy of kv_b or k_b:"
    { grep -c -i -E "cont|permute|cpy" "$out/chat.log" || true; }
    exit "${rc:-0}" ;;
  batch)
    arm=$1 m=$2 cells=$3 repeats=$4 name=$5
    "$0" drop "$arm" "$m"
    LLMP_QG_STORE="$(store "$arm" "$m")" LLMP_QG_ALIAS="$m" F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 \
      "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" "$(artifact "$m")" 4 8192 -- \
      batch --cells "$cells" --prompt 1024 --repeats "$repeats" --warmup --gen 128 --ids "$(ids "$m")"
    rm -rf "$D/out/$name/data" ;;
  ab)
    m=$1 cells=$2 reps=$3 tag=$4
    for rep in $(seq "$reps"); do
      order="main new"; (( rep % 2 == 0 )) && order="new main"
      for arm in $order; do
        n="ab-$tag-$m-$arm-$rep"
        "$0" batch "$arm" "$m" "$cells" 1 "$n" || echo "$n: run failed"
        { grep -hE 'graphs' "$D/out/$n"/*.log 2>/dev/null || true; } | tail -2 > "$D/out/$n/graphs.txt"
        python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(sys.argv[2], json.dumps(r.get('results',r))[:400])" "$D/out/$n/bench.json" "$n" || true
      done
    done ;;
  abdepth)
    m=$1 depth=$2 reps=$3 tag=$4
    for rep in $(seq "$reps"); do
      order="main new"; (( rep % 2 == 0 )) && order="new main"
      for arm in $order; do
        n="abd-$tag-$m-$arm-$rep"
        "$0" drop "$arm" "$m"
        LLMP_QG_STORE="$(store "$arm" "$m")" LLMP_QG_ALIAS="$m" F1_RUNTIME="$(rt "$arm")" F1_CHUNK=0 \
          "$exp/m35-qwen38-27b/job.sh" native "$D/out/$n" "$(artifact "$m")" 1 $((depth + 1024)) -- \
          speed --depths "$depth" --repeats 1 --warmup --gen 128 --ids "$(ids "$m")" || echo "$n: run failed"
        rm -rf "$D/out/$n/data"
        python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(sys.argv[2], json.dumps(r.get('result',r))[:300])" "$D/out/$n/bench.json" "$n" || true
      done
    done ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
