# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Gemma 4 E4B's inputs for F1's Q-gate scripts (../m35-qwen38-27b/: run.sh,
# qgate.sh, job.sh, native.py, bench.py, variance.py), which read these
# LLMP_QG_* overrides. Sourced by gate.sh. F16_QUANT selects the GGUF (Q8_0
# by default; Q4_K_M, BF16, QAT_Q4_K_XL, QAT_Q2_K_XL, GOOGLE_Q4_0, E2B_Q8_0),
# F16_ARTIFACT its imported artifact.
quant="${F16_QUANT:-Q8_0}"
export LLMP_QG_DATA="${LLMP_QG_DATA:-$HOME/.local/share/llmp/m35-f16}"
repo=unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3
export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/unsloth/gemma-4-E4B-it-GGUF@bfc15c38"
export LLMP_QG_MODEL_FILE="gemma-4-E4B-it-$quant.gguf"
case "$quant" in
  Q8_0) export LLMP_QG_MODEL_SHA=f8854aa4480df62585a279e7ca0a881554fc18a41c59c4f62642d16a2ae47012
        export LLMP_QG_MODEL_SIZE=8192953472 ;;
  Q4_K_M) export LLMP_QG_MODEL_SHA=85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87
          export LLMP_QG_MODEL_SIZE=4977171584 ;;
  BF16) export LLMP_QG_MODEL_SHA=38e0dba6818d18e2b41062c7b3b9083dcfddc44767078c415ff7e13661911ba5
        export LLMP_QG_MODEL_SIZE=15053097856 ;;
  QAT_Q4_K_XL|QAT_Q2_K_XL)
    repo=unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4f"
    export LLMP_QG_MODEL_FILE="gemma-4-E4B-it-qat-UD-${quant#QAT_}.gguf"
    if [[ "$quant" == QAT_Q4_K_XL ]]; then
      export LLMP_QG_MODEL_SHA=df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3
      export LLMP_QG_MODEL_SIZE=4215695776
    else
      export LLMP_QG_MODEL_SHA=79dde517866cfbb5c00230b530de17910fc7fc78f8827554d0e14281ce5faf03
      export LLMP_QG_MODEL_SIZE=3219532192
    fi ;;
  GOOGLE_Q4_0)
    repo=google/gemma-4-E4B-it-qat-q4_0-gguf@4b4a2c1d584be7264f87aac328a1bc739ce81b6c
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/google/gemma-4-E4B-it-qat-q4_0-gguf@4b4a2c1d"
    export LLMP_QG_MODEL_FILE=gemma-4-E4B_q4_0-it.gguf
    export LLMP_QG_MODEL_SHA=676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee
    export LLMP_QG_MODEL_SIZE=5154941280 ;;
  E2B_Q8_0)
    repo=unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/unsloth/gemma-4-E2B-it-GGUF@0314792d"
    export LLMP_QG_MODEL_FILE=gemma-4-E2B-it-Q8_0.gguf
    export LLMP_QG_MODEL_SHA=605d3c2647d7c58c1e4b5375ccb5702acf94c2611b4c8d4877812f8fdd32d053
    export LLMP_QG_MODEL_SIZE=5048352864 ;;
  *) echo "unknown F16_QUANT $quant" >&2; return 2 ;;
esac
export LLMP_QG_CKPT="$repo/$LLMP_QG_MODEL_FILE"
export LLMP_QG_ARTIFACT="${F16_ARTIFACT:-}"
export LLMP_QG_ALIAS=gemma4e4b
export LLMP_QG_PREFIX=llmp-f16
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth

# 0: speed and batch serve with the model's own prefill chunk (the E policy's 512 rows,
# src/spec/mappings/gemma4.cc kPolicies) rather than F1's 4,096, as section 5's runs did.
export F1_CHUNK="${F1_CHUNK:-0}"
