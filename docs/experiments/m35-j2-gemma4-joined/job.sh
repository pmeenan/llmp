#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One supervised `spark-job --gpu` job of slice J2 (README.md, prereg-j2.json).
# Every mode prints the prereg's SHA-256 first (and the binary's where one runs).
#
#   job.sh golden WORK            the reference: gemma4_joined_golden.sh tokenize, run, summarize
#                                 into the worktree's tests/unit/data/gemma4/joined_rows.json
#   job.sh golden-short WORK      the short-prompt reference (prereg-j2-short.json): tokenize,
#                                 run-short, summarize-short into joined_short_rows.json
#   job.sh ids OUT                the speed IDs: the M3 corpus's first 24,576 IDs by Gemma 4's
#                                 GGUF tokenizer, OUT/ids.i32
#   job.sh cap MODEL OUT ARMS     the cap runs: prefill.py (L 64/256/1024 x C 2/4, TTFT only)
#                                 per arm in ARMS (e.g. r0,r2048,r1024,r1024,r2048,r0)
#   job.sh speed MODEL OUT ORDER  prefill.py, c1gate.py and bench.py batch per arm in ORDER
#   job.sh chat0 MODEL OUT ORDER  diagnostic: bench.py batch alone per arm, history_rows 0
#   job.sh prefill0 MODEL OUT ORDER  diagnostic: prefill.py alone per arm, history_rows 0
#   job.sh test REGEX [ENV=V...]  the GPU/models tests matching REGEX, with ENV set
#
# MODEL is gemma26 or gemma31. LLMP_J2_IDS (default ~/.local/share/llmp/m35-j2/ids.i32).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
j1b="$here/../m35-j1b-qwen35-joined-quality"
j1c="$here/../m35-j1c-qwen35-joined-adopt"
runtime="$repo/build/spark-native/src/runtime/llmp-runtime"
store="${LLMP_TEST_V1_STORE:-$HOME/.local/share/llmp/artifacts}"
ids="${LLMP_J2_IDS:-$HOME/.local/share/llmp/m35-j2/ids.i32}"
mode="${1:?mode}"
shift
sha256sum "$here/prereg-j2.json" "$here/prereg-j2-v2.json" "$here/prereg-j2-short.json"
model_args() {
  case "$1" in
    gemma26) echo "--artifact a1f1c523b126353f0d186dff0602f91651b05d65118006ed48958ae4f275e9e1 --alias gemma26 --chunk 1024" ;;
    gemma31) echo "--artifact 090809981d2909085798273e665a0db58351a8e6029b13bc04ced857c9130943 --alias gemma31 --chunk 256" ;;
    *) echo "model is gemma26 or gemma31" >&2; exit 2 ;;
  esac
}
case "$mode" in
  golden)
    work="${1:?WORK}"
    bash "$repo/tools/reference/gemma4_joined_golden.sh" tokenize "$work"
    bash "$repo/tools/reference/gemma4_joined_golden.sh" run "$work"
    bash "$repo/tools/reference/gemma4_joined_golden.sh" summarize "$work" \
      "$repo/tests/unit/data/gemma4/joined_rows.json"
    sha256sum "$repo/tests/unit/data/gemma4/joined_rows.json" ;;
  golden-short)
    work="${1:?WORK}"
    bash "$repo/tools/reference/gemma4_joined_golden.sh" tokenize "$work"
    bash "$repo/tools/reference/gemma4_joined_golden.sh" run-short "$work"
    bash "$repo/tools/reference/gemma4_joined_golden.sh" summarize-short "$work" \
      "$repo/tests/unit/data/gemma4/joined_short_rows.json"
    sha256sum "$repo/tests/unit/data/gemma4/joined_short_rows.json" ;;
  ids)
    out="$(realpath -m "${1:?OUT}")"
    mkdir -p "$out"
    corpus="$(realpath "$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt")"
    docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=1g -e HOME=/tmp --gpus all \
      -v "/mnt/llm/checkpoints/hf/unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841:/model:ro" \
      -v "$corpus:/inputs/corpus.txt:ro" -v "$repo/tools/reference:/src:ro" -v "$out:/out" \
      --entrypoint /bin/bash sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b -c '
        set -e
        g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -Werror \
          -I/opt/llama-src/include -I/opt/llama-src/ggml/include /src/batch_sensitivity.cc \
          -L/app -Wl,-rpath,/app -lllama -lggml -lggml-base -o /tmp/batch_sensitivity
        /tmp/batch_sensitivity tokenize --model /model/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
          --text /inputs/corpus.txt --count 24576 --out /out/ids.i32 2>/dev/null'
    sha256sum "$out/ids.i32" ;;
  cap)
    m="${1:?MODEL}" out="${2:?OUT}" arms="${3:?ARMS}"
    sha256sum "$runtime"
    # shellcheck disable=SC2046
    exec python3 "$here/arms.py" --runtime "$runtime" --store "$store" $(model_args "$m") \
      --out "$out" --arms "$arms" -- \
      python3 "$j1b/prefill.py" --ids "$ids" --lengths 64,256,1024 --cells 2,4 --no-e2e ;;
  speed)
    m="${1:?MODEL}" out="${2:?OUT}" order="${3:?ORDER}"
    sha256sum "$runtime"
    # shellcheck disable=SC2046
    exec python3 "$here/arms.py" --runtime "$runtime" --store "$store" $(model_args "$m") \
      --out "$out" --arms "$order" -- \
      bash -c 'set -e
        python3 "$0/prefill.py" --ids "$2" --lengths 64,256,1024 --cells 2,4
        python3 "$1/c1gate.py" --ids "$2" --slots 4 --runs 5
        python3 "$0/../m35-qwen38-27b/bench.py" batch --api llmp --base "$LLMP_BASE" \
          --model "$LLMP_MODEL" --ids "$2" --cells 1,2,4,1,2,4,1,2,4 --out "$LLMP_ARM_OUT/bench.json"' \
      "$j1b" "$j1c" "$ids" ;;
  chat0)
    m="${1:?MODEL}" out="${2:?OUT}" order="${3:?ORDER}"
    sha256sum "$runtime"
    # shellcheck disable=SC2046
    exec python3 "$here/arms.py" --runtime "$runtime" --store "$store" $(model_args "$m") \
      --history-rows 0 --out "$out" --arms "$order" -- \
      bash -c 'exec python3 "$0" batch --api llmp --base "$LLMP_BASE" --model "$LLMP_MODEL" --ids "$1" --cells 1,2,4,1,2,4,1,2,4 --out "$LLMP_ARM_OUT/bench.json"' \
      "$here/../m35-qwen38-27b/bench.py" "$ids" ;;
  prefill0)
    m="${1:?MODEL}" out="${2:?OUT}" order="${3:?ORDER}"
    sha256sum "$runtime"
    # shellcheck disable=SC2046
    exec python3 "$here/arms.py" --runtime "$runtime" --store "$store" $(model_args "$m") \
      --history-rows 0 --out "$out" --arms "$order" -- \
      python3 "$j1b/prefill.py" --ids "$ids" --lengths 64,256,1024 --cells 2,4 ;;
  test)
    regex="${1:?REGEX}"
    shift
    cd "$repo"
    exec env "$@" ~/.local/bin/mise run test -- spark-native -- -R "$regex" -L 'gpu|models' -V ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
