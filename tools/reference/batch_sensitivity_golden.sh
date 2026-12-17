#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice VQ's golden (batch_sensitivity_golden.py): llama.cpp's own batch
# sensitivity on the Gemma GGUFs llmpalooza serves, on a Spark under
# `spark-job --gpu`. Every reference run is offline: --network none, read-only
# root, the archive and the inputs mounted read-only, the only writable mount
# the output directory (outside the repository and the archive).
#
#   batch_sensitivity_golden.sh tokenize OUT     the passage's first 2,048 IDs by
#                                                Gemma 3's GGUF tokenizer: OUT/ids.i32
#   batch_sensitivity_golden.sh run OUT NAME GEOMETRY
#                                                one model (gemma3, gemma26 or gemma31):
#                                                ubatch 4 against ubatch 1 with llama.cpp's
#                                                window-sized sliding cache (GEOMETRY window,
#                                                --swa-full 0, the cache llmpalooza's ring is)
#                                                or a cell a position (full, --swa-full 1,
#                                                this release's default),
#                                                OUT/runs/NAME.GEOMETRY.json
#   batch_sensitivity_golden.sh pack OUT         the golden from every run: OUT/golden/
#   batch_sensitivity_golden.sh tokenize-model OUT NAME
#                                                the passage's first 2,048 IDs by NAME's own
#                                                GGUF tokenizer (a model outside Gemma's
#                                                vocabulary: llama1b): OUT/ids-NAME.i32, which
#                                                rowcount then reads for NAME
#   batch_sensitivity_golden.sh rowcount OUT NAME
#                                                the first two rows of a 2-row and a 4-row
#                                                probe at the test's probe positions, over
#                                                prefill-chunk histories, window-sized sliding
#                                                cache: OUT/runs/NAME.rowcount.json
#   batch_sensitivity_golden.sh run-k OUT NAME GEOMETRY K
#                                                as run, at ubatch K, for X3's golden (NAME e4b:
#                                                Gemma 4 E4B Q8_0, whose KV-shared layers
#                                                launch the query's norm/rope straight into
#                                                the attention): OUT/runs/NAME-kK.GEOMETRY.json
#   batch_sensitivity_golden.sh pack-k OUT       X3's golden from e4b's runs at K 4 and 8:
#                                                OUT/golden-x3/ (docs/experiments/
#                                                m35-x3-pdl-verify/golden/)
#   batch_sensitivity_golden.sh joined OUT NAME  llama.cpp's solo-against-joined spread on
#                                                DenseDecoderServingGpu's two prompts (each
#                                                alone, then both in one ubatch; 3 greedy
#                                                steps): OUT/runs/NAME.joined.json
#   batch_sensitivity_golden.sh pack-joined OUT  the joined golden from llama1b's and
#                                                llama1b-q8's runs: OUT/golden-joined/
#                                                (docs/experiments/m6-dense-joined-spread/golden/)
#   batch_sensitivity_golden.sh pack-rowcount OUT GOLDEN
#                                                adds row_count.json to the golden directory
#                                                GOLDEN (a copy of the committed one) and
#                                                rewrites its provenance: OUT/golden/
#
# Copy OUT/golden/* into docs/experiments/m35-vq-verify-equivalence/golden/.
#
# LLMP_LL_REFERENCE picks the llama.cpp release image: v0.6.0 (the default,
# the image the committed golden was first recorded with) or v0.9.0 (the
# release GGML is pinned to since D3a, whose MMQ/MMVQ build the Q8_1 sums
# from the quantized values as llmpalooza's kernels do;
# docs/experiments/m35-d3a-ggml-v090/prereg-d3a-regate.json).
set -euo pipefail
umask 077
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
inputs="$repo/docs/experiments/m35-vq-verify-equivalence/inputs"
archive=/mnt/llm/checkpoints/hf
case "${LLMP_LL_REFERENCE:-v0.6.0}" in
  v0.6.0) image="llmp-llamacpp-reference:20261103"
          ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
          ll_pin="llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)" ;;
  v0.9.0) image="llmp-llamacpp-reference:20261107-v090"
          ll_id="sha256:8472ec766c5a2460aa40b0227cdbd635c283a623b82c6c3c95a031cacad19566"
          ll_pin="llama.cpp v0.9.0 cd959bae99ff4bed22bef2604f45241c09bbb8c8 (b12110)" ;;
  *) echo "unknown LLMP_LL_REFERENCE ${LLMP_LL_REFERENCE}" >&2; exit 2 ;;
esac
ll_image="$image@$ll_id"
rows=2048 ubatch=4 near_tie=0.5
regions=(--region below_window:0:1024 --region across_window_and_ring:1024:2048)
# DenseDecoderServingGpu's prompts (Tokens(owner, 7 + owner), owners 0 and 1)
# and its three joined decode waves (docs/experiments/m6-dense-joined-spread).
joined_prompts=(--prompt 2,818,5279,529,7001,563,2 --prompt 818,5279,529,7001,563,2,818,529)
joined_steps=3
# The invariant test's probes for a 1,024-token window and its 1,280-cell ring:
# 40, 600, window - 4, window + 4, ring - 6, ring + 6, and min(2 ring - 4, 2,044).
probes=40,600,1020,1028,1274,1286,2044

checkpoint() {
  case "$1" in
    gemma3) echo "ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c gemma-3-4b-it-qat-Q4_0.gguf" ;;
    gemma26) echo "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841 gemma-4-26B-A4B-it-UD-Q4_K_M.gguf" ;;
    gemma31) echo "unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec gemma-4-31B-it-UD-Q4_K_XL.gguf" ;;
    e4b) echo "unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3 gemma-4-E4B-it-Q8_0.gguf" ;;
    llama1b) echo "bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c Llama-3.2-1B-Instruct-Q4_K_M.gguf" ;;
    llama1b-q8) echo "bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c Llama-3.2-1B-Instruct-Q8_0.gguf" ;;
    *) echo "unknown model $1" >&2; exit 2 ;;
  esac
}

# One run of the dumper inside the pinned image: compiled there against the
# release's own llama.h, as the image's llamacpp_logits is (its Dockerfile).
reference() {
  local rev="$1" bin_out="$2"
  shift 2
  docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=1g -e HOME=/tmp --gpus all \
    -v "$archive/$rev:/model:ro" -v "$inputs:/inputs:ro" -v "$here:/src:ro" -v "$bin_out:/out" \
    --entrypoint /bin/bash "$ll_id" -c '
      set -e
      g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -Werror \
        -I/opt/llama-src/include -I/opt/llama-src/ggml/include /src/batch_sensitivity.cc \
        -L/app -Wl,-rpath,/app -lllama -lggml -lggml-base -o /tmp/batch_sensitivity
      /tmp/batch_sensitivity "$@" 2>/dev/null' batch_sensitivity "$@"
}

case "$mode" in
  tokenize)
    mkdir -p "$out"
    read -r rev file <<<"$(checkpoint gemma3)"
    reference "$rev" "$out" tokenize --model "/model/$file" --text /inputs/passage.txt \
      --count "$rows" --out /out/ids.i32
    ;;
  tokenize-model)
    name="${3:?NAME}"
    mkdir -p "$out"
    read -r rev file <<<"$(checkpoint "$name")"
    reference "$rev" "$out" tokenize --model "/model/$file" --text /inputs/passage.txt \
      --count "$rows" --out "/out/ids-$name.i32"
    ;;
  run)
    name="${3:?NAME}" geometry="${4:?GEOMETRY}"
    case "$geometry" in window) swa=0 ;; full) swa=1 ;; *) echo "unknown geometry" >&2; exit 2 ;; esac
    read -r rev file <<<"$(checkpoint "$name")"
    mkdir -p "$out/runs"
    cp "$out/ids.i32" "$out/runs/ids.i32"
    reference "$rev" "$out/runs" measure --model "/model/$file" --ids /out/ids.i32 \
      --rows "$rows" --ubatch "$ubatch" --near-tie "$near_tie" --swa-full "$swa" "${regions[@]}" \
      > "$out/runs/$name.$geometry.json"
    cat "$out/runs/$name.$geometry.json"
    ;;
  pack)
    mkdir -p "$out/golden"
    models=()
    for name in gemma3 gemma26 gemma31; do
      read -r rev file <<<"$(checkpoint "$name")"
      models+=(--model "$name=$rev/$file=$out/runs/$name.window.json=$out/runs/$name.full.json")
    done
    python3 -I -B "$here/batch_sensitivity_golden.py" pack --hf-root "$archive" \
      --ids "$out/ids.i32" --passage "$inputs/passage.txt" "${models[@]}" \
      --out-dir "$out/golden" --image "$ll_image" --source-pin "$ll_pin" \
      --dumper "$here/batch_sensitivity.cc" \
      --command "tools/reference/batch_sensitivity_golden.sh pack OUT (after: tokenize OUT; run OUT gemma3|gemma26|gemma31 window|full)"
    ;;
  run-k)
    name="${3:?NAME}" geometry="${4:?GEOMETRY}" k="${5:?K}"
    case "$geometry" in window) swa=0 ;; full) swa=1 ;; *) echo "unknown geometry" >&2; exit 2 ;; esac
    read -r rev file <<<"$(checkpoint "$name")"
    mkdir -p "$out/runs"
    cp "$out/ids.i32" "$out/runs/ids.i32"
    reference "$rev" "$out/runs" measure --model "/model/$file" --ids /out/ids.i32 \
      --rows "$rows" --ubatch "$k" --near-tie "$near_tie" --swa-full "$swa" "${regions[@]}" \
      > "$out/runs/$name-k$k.$geometry.json"
    cat "$out/runs/$name-k$k.$geometry.json"
    ;;
  pack-k)
    mkdir -p "$out/golden-x3"
    read -r rev file <<<"$(checkpoint e4b)"
    read -r trev _ <<<"$(checkpoint gemma3)"
    models=()
    for k in 4 8; do
      models+=(--model "e4b-k$k=$rev/$file=$out/runs/e4b-k$k.window.json=$out/runs/e4b-k$k.full.json")
    done
    python3 -I -B "$here/batch_sensitivity_golden.py" pack --hf-root "$archive" \
      --ids "$out/ids.i32" --passage "$inputs/passage.txt" "${models[@]}" --ubatch-per-model \
      --tokenizer "$trev" --out-dir "$out/golden-x3" --image "$ll_image" --source-pin "$ll_pin" \
      --dumper "$here/batch_sensitivity.cc" \
      --command "tools/reference/batch_sensitivity_golden.sh pack-k OUT (after: tokenize OUT; run-k OUT e4b window|full 4|8)"
    ;;
  rowcount)
    name="${3:?NAME}"
    read -r rev file <<<"$(checkpoint "$name")"
    mkdir -p "$out/runs"
    ids=ids.i32
    [[ -f "$out/ids-$name.i32" ]] && ids="ids-$name.i32"
    cp "$out/$ids" "$out/runs/$ids"
    reference "$rev" "$out/runs" rowcount --model "/model/$file" --ids "/out/$ids" \
      --at "$probes" --swa-full 0 > "$out/runs/$name.rowcount.json"
    cat "$out/runs/$name.rowcount.json"
    ;;
  joined)
    name="${3:?NAME}"
    read -r rev file <<<"$(checkpoint "$name")"
    mkdir -p "$out/runs"
    reference "$rev" "$out/runs" joined --model "/model/$file" "${joined_prompts[@]}" \
      --steps "$joined_steps" > "$out/runs/$name.joined.json"
    cat "$out/runs/$name.joined.json"
    ;;
  pack-joined)
    mkdir -p "$out/golden-joined"
    runs=()
    for name in llama1b llama1b-q8; do
      read -r rev file <<<"$(checkpoint "$name")"
      runs+=(--run "$name=$rev/$file=$out/runs/$name.joined.json")
    done
    python3 -I -B "$here/dense_joined_golden.py" pack --hf-root "$archive" "${runs[@]}" \
      --out-dir "$out/golden-joined" --image "$ll_image" --source-pin "$ll_pin" \
      --dumper "$here/batch_sensitivity.cc" \
      --command "LLMP_LL_REFERENCE=${LLMP_LL_REFERENCE:-v0.6.0} tools/reference/batch_sensitivity_golden.sh pack-joined OUT (after: joined OUT llama1b; joined OUT llama1b-q8)"
    ;;
  pack-rowcount)
    golden_in="$(realpath "${3:?GOLDEN}")"
    mkdir -p "$out/golden"
    models=()
    for name in gemma3 gemma26 gemma31; do
      read -r rev file <<<"$(checkpoint "$name")"
      models+=(--model "$name=$rev/$file=$out/runs/$name.rowcount.json")
    done
    python3 -I -B "$here/batch_sensitivity_golden.py" pack-rowcount --hf-root "$archive" \
      --golden "$golden_in" --ids "$out/ids.i32" "${models[@]}" --out-dir "$out/golden" \
      --dumper "$here/batch_sensitivity.cc" \
      --command "tools/reference/batch_sensitivity_golden.sh pack-rowcount OUT GOLDEN (after: rowcount OUT gemma3|gemma26|gemma31; GOLDEN from: pack OUT)"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
