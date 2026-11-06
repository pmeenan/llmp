#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The D-gate of the Qwen3.8-27B DFlash2 drafter (README.md), on spark under
# `spark-job` (--gpu for every mode that loads weights). The IDs are F1's
# (docs/experiments/m35-qwen38-27b: the GGUF tokenizer's, no BOS).
# DFLASH_QUANT (Q4_0, Q8_0 or BF16) picks the drafter file of the reference
# modes.
#
#   dflash.sh compile   OUT        builds tools/reference/dflash_logits.cc with the pinned SDK
#                                  against the release's captured headers and libraries (as
#                                  P2a's mtp.sh compile), the source copied beside the binary
#   dflash.sh ids       OUT        ids-short.i32 (1,024 IDs) and ids-depth.i32 (9,216)
#   dflash.sh ids-long  OUT        ids-long{32k,128k,192k}.i32 and prereg-long.json's spec.py
#                                  prompts, from F1's 207,836 corpus IDs (in/ids-all.i32)
#   dflash.sh reference OUT PHASE BIN [TAG DUMPER_ARGS...]
#                                  dflash_logits in the pinned llmp-llamacpp-reference image
#                                  (default 512-row target batches, flash attention on), the
#                                  phase's anchors (short: 1 .. 1,022; depth: 8,192 .. 9,214),
#                                  wrapped as reference-PHASE[-TAG].jsonl (+ walk-...jsonl)
#   dflash.sh native    OUT PHASE STORE TARGET DRAFTER [TAG]
#                                  benchmarks/dflash_teacher_forced.cc (this tree's spark-native
#                                  build) over the same anchors, as native-PHASE[-TAG].jsonl
#   dflash.sh llama     OUT SPEC SLOTS CONTEXT DRAFTS -- SPEC_PY_ARGS...
#                                  llama-server of the pinned image (P2a's mtp.sh llama), with
#                                  SPEC=1 the drafter (-md, --spec-type draft-dflash, DRAFTS
#                                  drafts), then P2a's spec.py against it
#   dflash.sh compare   OUT CAND REF BOUNDS WALK_BOUNDS REPORT
#                                  logits.py compare and dflash.py walk, the bounds' SHA-256 first
set -euo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
data="$HOME/.local/share/llmp/m35-p2b/in"
scratch="$HOME/.local/share/llmp/llama-reference-v060"
sdk="$HOME/.local/share/llmp/sdk/aarch64-c09daba6ac31edee"
models="$HOME/.local/share/llmp/models/ggml-org/Qwen3.8-27B-GGUF@71bc7b62"
rev="ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747"
target_sha=c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747
manifest="$models/llmp-archive.json"
quant="${DFLASH_QUANT:-Q4_0}"
case "$quant" in Q4_0|Q8_0|BF16) ;; *) echo "unknown DFLASH_QUANT $quant" >&2; exit 2 ;; esac
dflash_file="dflash-Qwen3.8-27B-$quant.gguf"
# The drafter's SHA-256 from the staged revision's archive manifest.
dflash_sha=$(python3 -I -c "import json,sys
m=json.load(open(sys.argv[1]))
print(next(f['sha256'] for f in m['files'] if f['path']==sys.argv[2]))" "$manifest" "$dflash_file")
img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp'][sys.argv[2]])" \
  "$ref/images/images.json" "$1"; }
# The long phases (prereg-long.json): 256 anchors ending 9 before the end, so
# every anchor's seven mask rows score an ID.
anchors() {
  case "$1" in
    short) echo "1 1022" ;; depth) echo "8192 9214" ;;
    long32k) echo "32504 32759" ;; long128k) echo "130808 131063" ;; long192k) echo "196344 196599" ;;
    long262k) echo "261624 261879" ;; long262kb) echo "261368 261623" ;;
    *) echo "bad phase" >&2; exit 2 ;;
  esac
}
# The native harness's prefill chunk and context of a phase.
native_geometry() {
  case "$1" in
    short|depth) echo "512 10240" ;;
    long32k) echo "2048 33024" ;; long128k) echo "2048 131328" ;; long192k) echo "2048 196864" ;; long262k|long262kb) echo "2048 262144" ;;
  esac
}
verify() {
  for f in "Qwen3.8-27B-Q4_K_M.gguf:$target_sha" "$dflash_file:$dflash_sha"; do
    name="${f%%:*}" sha="${f##*:}"
    if [[ ! -f "$models/.verified-$sha" ]]; then
      echo "$sha  $models/$name" | sha256sum --check --quiet
      touch "$models/.verified-$sha"
    fi
  done
}
mode="${1:?mode}" out="${2:?OUT}"
shift 2
case "$mode" in
  compile)
    [[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
    mkdir -m 700 -p "$out"
    "$sdk/bin/clang++" --version > "$out/compiler.txt"
    "$sdk/bin/clang++" --target=aarch64-linux-gnu -march=armv8-a \
      --gcc-install-dir="$sdk/gcc/aarch64-linux-gnu/lib/gcc/aarch64-linux-gnu/16" \
      -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc \
      -I"$scratch/headers/include" -I"$scratch/headers/ggml/include" \
      "$ref/dflash_logits.cc" \
      -L"$scratch/image-closure1/lib" -Wl,-rpath,/app -Wl,--allow-shlib-undefined \
      -lllama -lggml -lggml-base -o "$out/dflash_logits"
    cp "$ref/dflash_logits.cc" "$out/dflash_logits.cc"
    sha256sum "$out/dflash_logits.cc" "$out/dflash_logits" | tee "$out/binaries.sha256" ;;
  ids)
    python3 -I -B "$here/dflash.py" ids --ids "$data/ids.i32" --out "$out" ;;
  ids-long)
    python3 -I -B "$here/dflash.py" ids --long --ids "$data/ids-all.i32" --out "$out"
    python3 -I -B "$here/dflash.py" long-prompts --ids "$data/ids-all.i32" --out "$out" ;;
  ids-long262k)
    python3 -I -B "$here/dflash.py" ids --long --repeat --ids "$data/ids-all.i32" --out "$out"
    python3 -I -B "$here/dflash.py" long-prompts --repeat --ids "$data/ids-all.i32" --out "$out" ;;
  reference)
    phase="${1:?PHASE}" bin="${2:?BIN}"
    shift 2
    suffix="" dumper=(--n-batch 512 --flash-attn on)
    if [[ $# -gt 0 ]]; then suffix="-$1"; shift; dumper=("$@"); fi
    read -r first last < <(anchors "$phase")
    verify
    sha256sum "$bin/dflash_logits" "$bin/dflash_logits.cc"
    image_id=$(img image_id)
    tag="$phase$suffix"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=1g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp --network none --gpus all \
      -v "$out:/out" -v "$models:/ckpt:ro" -v "$bin:/bin-dflash:ro" "$image_id" \
      /bin-dflash/dflash_logits --model /ckpt/Qwen3.8-27B-Q4_K_M.gguf --dflash "/ckpt/$dflash_file" \
      --top-k 20 --out "/out/rows-reference-$tag.jsonl" --walk "/out/walk-reference-$tag.jsonl" \
      --first "$first" --last "$last" "${dumper[@]}" -- "/out/ids-$phase.i32" \
      | tee "$out/settings-reference-$tag.txt"
    python3 -I -B "$here/dflash.py" wrap --rows "$out/rows-reference-$tag.jsonl" \
      --ids "$out/ids-$phase.i32" --settings "$out/settings-reference-$tag.txt" \
      --engine llama.cpp --engine-pin "$(img source_pin) draft-dflash" \
      --checkpoint "$rev/Qwen3.8-27B-Q4_K_M.gguf+$dflash_file" --image "$(img tag)@$image_id" \
      --driver "$bin/dflash_logits.cc" --out "$out/reference-$tag.jsonl"
    sha256sum "$out/reference-$tag.jsonl" "$out/walk-reference-$tag.jsonl" ;;
  native)
    phase="${1:?PHASE}" store="${2:?STORE}" target="${3:?TARGET}" drafter="${4:?DRAFTER}"
    suffix="${5:+-$5}"
    read -r first last < <(anchors "$phase")
    bin="$repo/build/spark-native/benchmarks/llmp_dflash_teacher_forced"
    sha256sum "$bin" "$repo/benchmarks/dflash_teacher_forced.cc" \
      "$repo/tests/support/dflash_teacher_forced.h"
    tag="$phase$suffix"
    read -r chunk context < <(native_geometry "$phase")
    "$bin" "$store" "$target" "$drafter" "$out/ids-$phase.i32" "$out/rows-native-$tag.jsonl" \
      "$out/walk-native-$tag.jsonl" "$first" "$last" 248070 8 "$chunk" "$context" \
      | tee "$out/settings-native-$tag.txt"
    python3 -I -B "$here/dflash.py" wrap --rows "$out/rows-native-$tag.jsonl" \
      --ids "$out/ids-$phase.i32" --settings "$out/settings-native-$tag.txt" \
      --engine llmpalooza --engine-pin "llmp_dflash_teacher_forced $(sha256sum "$bin" | cut -c1-64)" \
      --checkpoint "$rev/$dflash_file" \
      --driver "$repo/benchmarks/dflash_teacher_forced.cc" "$repo/tests/support/dflash_teacher_forced.h" \
      --out "$out/native-$tag.jsonl"
    sha256sum "$out/native-$tag.jsonl" "$out/walk-native-$tag.jsonl" ;;
  llama)
    spec="${1:?SPEC}" slots="${2:?SLOTS}" context="${3:?CONTEXT}" drafts="${4:?DRAFTS}"
    shift 4; [[ "${1:-}" == -- ]] && shift
    mkdir -p "$out"
    verify
    port=18939 name="llmp-p2b-$(basename "$out")"
    args=(-m "/model/Qwen3.8-27B-Q4_K_M.gguf" -ngl 999 -fa on -ctk f16 -ctv f16 -c "$context"
          -np "$slots" --metrics --jinja)
    if [[ "$spec" == 1 ]]; then
      args+=(-md "/model/$dflash_file" -ngld 999 --spec-type draft-dflash --spec-draft-n-max "$drafts")
    fi
    echo "llama-server ${args[*]}" | tee "$out/server-args.txt"
    sudo -n docker run --rm --network host --read-only --user "$(id -u):$(id -g)" --name "$name" \
      --tmpfs /tmp:rw,size=256m --ulimit core=0 --device nvidia.com/gpu=all \
      --mount "type=bind,src=$models,dst=/model,readonly" \
      --entrypoint /app/llama-server "$(img image_id)" --host 127.0.0.1 --port "$port" "${args[@]}" \
      > "$out/server.log" 2>&1 &
    server=$!
    trap 'sudo -n docker rm -f "$name" > /dev/null 2>&1 || true; wait $server || true' EXIT
    for _ in $(seq 600); do
      curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
      kill -0 $server 2> /dev/null || { echo "server exited" >&2; tail -20 "$out/server.log"; exit 1; }
      sleep 1
    done
    python3 -I -B "$repo/docs/experiments/m35-qwen38-27b-mtp/spec.py" "$@" \
      --base "http://127.0.0.1:$port" ;;
  compare)
    cand="${1:?CAND}" reference="${2:?REF}" bounds="${3:?BOUNDS}" walk_bounds="${4:?WALK}"
    report="${5:?REPORT}"
    sha256sum "$bounds" "$walk_bounds"
    rc=0
    python3 -I -B "$ref/logits.py" compare --candidate "$out/$cand.jsonl" \
      --reference "$out/$reference.jsonl" --bounds "$bounds" --report "$report-logits.json" || rc=$?
    python3 -I -B "$here/dflash.py" walk --candidate "$out/walk-$cand.jsonl" \
      --reference "$out/walk-$reference.jsonl" --bounds "$walk_bounds" \
      --report "$report-walk.json" || rc=$?
    python3 -I -B "$here/dflash.py" depths --candidate "$out/$cand.jsonl" \
      --reference "$out/$reference.jsonl" > "$report-depths.json"
    exit $rc ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
