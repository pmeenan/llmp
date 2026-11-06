#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice S3g's independent reference (history_quality.cc): llama.cpp's greedy
# generations and teacher-forced scores for the quality gate on drafterless
# history-copy speculation on the Gemmas
# (docs/experiments/m35-history-copy-drafts/prereg-gemma-quality.json), on a
# Spark under `spark-job --gpu`. Every run is offline: --network none,
# read-only root, the archive mounted read-only, the only writable mount the
# work directory WORK (outside the repository and the archive). Paths inside
# WORK are given relative to it.
#
#   history_quality_golden.sh tokenize WORK NAME
#       WORK/prompts.list (`ID prompts/ID.txt`, written by history_quality.py
#       render) tokenized by NAME's GGUF tokenizer: WORK/prompt_ids.txt
#   history_quality_golden.sh generate WORK NAME ARM PROMPT_UBATCH LOOKUP MAX_TOKENS [FIRST COUNT]
#       greedy generation from WORK/prompt_ids.txt: WORK/ref/ARM[.FIRST].txt
#   history_quality_golden.sh score WORK NAME IN OUT UBATCHES [FIRST COUNT]
#       teacher-forced scores of WORK/IN's generated tokens (UBATCHES a list
#       such as 2,4,8, or - for none): WORK/OUT
#
# NAME is gemma3, gemma26 or gemma31 (the checkpoints slice VQ pins).
set -euo pipefail
umask 077
mode="${1:?mode}" work="$(realpath "${2:?WORK}")" name="${3:?NAME}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
archive=/mnt/llm/checkpoints/hf
ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"

checkpoint() {
  case "$1" in
    gemma3) echo "ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c gemma-3-4b-it-qat-Q4_0.gguf" ;;
    gemma26) echo "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841 gemma-4-26B-A4B-it-UD-Q4_K_M.gguf" ;;
    gemma31) echo "unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec gemma-4-31B-it-UD-Q4_K_XL.gguf" ;;
    *) echo "unknown model $1" >&2; exit 2 ;;
  esac
}
read -r rev file <<<"$(checkpoint "$name")"

# One run of the tool inside the pinned image, compiled there against the
# release's own llama.h (as batch_sensitivity_golden.sh compiles its dumper).
reference() {
  docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=1g -e HOME=/tmp --gpus all \
    -v "$archive/$rev:/model:ro" -v "$here:/src:ro" -v "$work:/work" -w /work \
    --entrypoint /bin/bash "$ll_id" -c '
      set -e
      export LD_LIBRARY_PATH=/app${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}  # the runpath of libllama is relative
      g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -Werror \
        -I/opt/llama-src/include -I/opt/llama-src/ggml/include /src/history_quality.cc \
        -L/app -Wl,-rpath,/app -lllama -lggml -lggml-base -o /tmp/history_quality
      /tmp/history_quality "$@" --model "/model/'"$file"'" 2>/tmp/err || { rc=$?; tail -5 /tmp/err >&2; exit $rc; }' history_quality "$@"
}

shard=()
case "$mode" in
  tokenize)
    reference tokenize --list prompts.list --out prompt_ids.txt
    ;;
  generate)
    arm="${4:?ARM}" ub="${5:?PROMPT_UBATCH}" lookup="${6:?LOOKUP}" max="${7:?MAX_TOKENS}"
    out="ref/$arm.txt"
    if [[ $# -ge 9 ]]; then shard=(--first "$8" --count "$9"); out="ref/$arm.$8.txt"; fi
    mkdir -p "$work/ref"
    reference generate --prompts prompt_ids.txt --out "$out" --max-tokens "$max" \
      --prompt-ubatch "$ub" --lookup "$lookup" "${shard[@]}"
    ;;
  score)
    in="${4:?IN}" out="${5:?OUT}" ubatches="${6:?UBATCHES}"
    [[ "$ubatches" == "-" ]] && ubatches=""
    if [[ $# -ge 8 ]]; then shard=(--first "$7" --count "$8"); fi
    mkdir -p "$(dirname "$work/$out")"
    reference score --transcripts "$in" --out "$out" --ubatches "$ubatches" "${shard[@]}"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
