#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# RingW's speed and memory measurements (prereg.json "speed"), D2f-2d's run.sh
# (../m35-d2f2d-prefill-chunk, parked) cut to its speed modes. Slice data lives in $D (outside
# Git). ARM is `new` (this tree's spark-native build), `main` (the refbuild of main: ade94ac5 before
# A4, 7fe5b4d7 in A4, 011a5bd1 in A5, 987ef692 in A6 (gpt-oss), d806e2c7 after StableID; RINGW_BASE) or `s1024` (A4: this tree with kRingSlackRows = 1,024, RINGW_ALT).
# MODEL is g41 (Gemma 4 26B-A4B EXL3 4.10 bpw, D2f-2d's import), gptoss (gpt-oss-120b MXFP4
# GGUF, m35-gpt-oss-120b's store) or a published v1 name (gemma26, gemma3, gemma2,
# llama32-1b-q8_0, qwen38-gguf), served from its store.
#
#   run.sh ids MODEL                    the runtime tokenizer's IDs of the corpus -> $D/ids/MODEL.i32
#   run.sh settings ARM CHUNK           llmp-runtime settings --json of every model at CHUNK and
#                                       context 16,384 (gemma2 8,192) -> $D/out/settings-ARM-CHUNK.json
#   run.sh dropcache MODEL              MemFree/Cached, then POSIX_FADV_DONTNEED over its store (RE-057)
#   run.sh speed ARM MODEL CONTEXT DEPTHS REPEATS NAME   bench.py speed: C1 prefill + 64-token decode
#                                       (CHUNK=N prefill rows, 0 or unset: the model's default)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
D="$HOME/.local/share/llmp/ringw"
D2="$HOME/.local/share/llmp/d2f2d"  # D2f-2d's g41 import and Gemma 4 IDs (read only)
NEW="$repo/build/spark-native"
BASE="$(cd "$repo" && python3 tools/refbuild path "${RINGW_BASE:-011a5bd1}" | tail -n 1 || true)"  # the `main` arm (A4)
ALT="${RINGW_ALT:-$HOME/src/llmp-wt/ringw-s1024}/build/spark-native"  # A4: the slack-1,024 arm
V1="${LLMP_TEST_V1_STORE:-$HOME/.local/share/llmp/artifacts}"
F4="$HOME/.local/share/llmp/m35-f4"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
rt() { case "$1" in new) echo "$NEW/src/runtime/llmp-runtime" ;; main) echo "$BASE/src/runtime/llmp-runtime" ;; s1024) echo "$ALT/src/runtime/llmp-runtime" ;; *) exit 2 ;; esac; }
v1id() { python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));n={v:k for k,v in d['names'].items()};print(d['artifacts'][n[sys.argv[2]]])" "$repo/tests/unit/data/v1_frozen/v1-ids.json" "$1"; }
store() { case "$1" in g41) echo "$D2/g41/store" ;; gptoss) echo "$F4/store" ;; *) echo "$V1" ;; esac; }
artifact() {
  case "$1" in
    g41) cat "$D2/g41/artifact.id" ;;
    gptoss) echo 46ce308d643a3e368ca26bdbf2d247c46298f794d901f63330d36879eb85eb7c ;;
    *) v1id "$1" ;;
  esac
}
# Gemma 4 (EXL3 and GGUF) shares one tokenizer: D2f-2d's g41 IDs.
idsof() { case "$1" in g41|gemma26|gemma31) echo "$D2/ids/g41.i32" ;; gemma3) echo "$D2/ids/gemma3.i32" ;; *) echo "$D/ids/$1.i32" ;; esac; }
model_env() {
  mkdir -p "$D/data/$1"; ln -sfn "$(store "$1")" "$D/data/$1/store"
  export LLMP_QG_DATA="$D/data/$1" LLMP_QG_ALIAS="$1" LLMP_QG_ARTIFACT="$(artifact "$1")"
  export LLMP_QG_IDS="$(idsof "$1")"
}
mode="${1:?mode}"; shift
case "$mode" in
  sha) sha256sum "$here/prereg.json" "$(rt new)" "$(rt main)" 2> /dev/null || true ;;
  ids)
    # CTX: the serving context (gemma2 stops at 8,192). PIECES (gemma2: 3): the corpus's first
    # PIECES x CHARS characters tokenized as PIECES consecutive requests, IDs concatenated.
    m=$1 n="${NAME:-$1}"; model_env "$m"; mkdir -p "$D/ids"; rm -rf "$D/out/ids-run-$n"
    pieces="${PIECES:-1}"; [[ "$m" == gemma2 ]] && pieces="${PIECES:-3}"
    chars="${CHARS:-80000}" parts="$D/out/ids-parts-$n"; rm -rf "$parts"; mkdir -p "$parts"
    python3 -I -c "
import sys
text = open(sys.argv[1], encoding='utf-8').read()
chars, pieces = int(sys.argv[2]), int(sys.argv[3])
for i in range(pieces):
    open(f'{sys.argv[4]}/p{i}.txt', 'w', encoding='utf-8').write(text[i * chars:(i + 1) * chars])
" "$corpus" "$chars" "$pieces" "$parts"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$(rt main)" --store "$(store "$m")" \
      --artifact "$LLMP_QG_ARTIFACT" --out "$D/out/ids-run-$n" --slots 1 --context "${CTX:-16384}" --chunk 0 --alias "$m" -- \
      bash -c 'for ((i = 0; i < $2; i++)); do python3 "$0" --corpus "$1/p$i.txt" --chars 99999999 --out "$1/p$i.i32" || exit 1; done' \
      "$exp/m35-d2f1-recon-prefill/tokenize_ids.py" "$parts" "$pieces"
    for ((i = 0; i < pieces; i++)); do cat "$parts/p$i.i32"; done > "$D/ids/$n.i32"
    rm -rf "$D/out/ids-run-$n/data" "$parts"; sha256sum "$D/ids/$n.i32"; wc -c "$D/ids/$n.i32" ;;
  settings)
    # One artifact serves one model per configuration: each model's own at CHUNK.
    arm=$1 chunk=$2 out="$D/out/settings-$arm-$chunk"; rm -rf "$out"; mkdir -p "$out" "$D/out"
    echo "{" > "$D/out/settings-$arm-$chunk.json"; first=1
    for m in g41 gemma26 gemma3 gemma2 gptoss; do
      ctx=16384; [[ "$m" == gemma2 ]] && ctx=8192
      printf 'schema_version = 2\n[storage]\ndata_dir = "%s"\ninstalled = "%s"\n[models."%s"]\nartifact = "%s"\ncontext = %s\nprefill_chunk = %s\n' \
        "$out/data" "$(store "$m")" "$m" "$(artifact "$m")" "$ctx" "$chunk" > "$out/$m.toml"
      [[ $first == 1 ]] || echo "," >> "$D/out/settings-$arm-$chunk.json"; first=0
      printf '"%s": ' "$m" >> "$D/out/settings-$arm-$chunk.json"
      "$(rt "$arm")" --config "$out/$m.toml" settings --json >> "$D/out/settings-$arm-$chunk.json" \
        2> "$out/err.log" || { tail -n 5 "$out/err.log"; exit 1; }
      rm -rf "$out/data"
    done
    echo "}" >> "$D/out/settings-$arm-$chunk.json"; sha256sum "$D/out/settings-$arm-$chunk.json" ;;
  dropcache)
    m=$1; grep -E "^(MemFree|Cached):" /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo
    dir="$(store "$m")/$(artifact "$m")"
    python3 -I -c "
import os,sys
for root,_,files in os.walk(sys.argv[1]):
    for f in files:
        fd=os.open(os.path.join(root,f),os.O_RDONLY)
        try: os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        finally: os.close(fd)
" "$dir"
    grep -E "^(MemFree|Cached):" /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo ;;
  speed)
    arm=$1 m=$2 context=$3 depths=$4 repeats=$5 name=$6; model_env "$m"
    "$here/run.sh" dropcache "$m"
    F1_RUNTIME="$(rt "$arm")" F1_CHUNK="${CHUNK:-0}" "$exp/m35-qwen38-27b/job.sh" native "$D/out/$name" \
      "$LLMP_QG_ARTIFACT" 1 "$context" -- speed --depths "$depths" --repeats "$repeats" --warmup --gen 64 \
      --ids "$LLMP_QG_IDS"
    rm -rf "$D/out/$name/data" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
