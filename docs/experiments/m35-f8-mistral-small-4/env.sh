# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Mistral Small 4's inputs for F1's Q-gate scripts (../m35-qwen38-27b/), which read
# these LLMP_QG_* overrides. Sourced by gate.sh. F8_QUANT picks the GGUF variant
# (MXFP4_MOE default, UD-Q4_K_XL); F8_REFVAR picks a reference arm whose first shard's
# metadata gguf_meta.py rewrote (README section 2): "" the file as published.
repo=unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff
quant="${F8_QUANT:-MXFP4_MOE}"
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-f8"
# The node's one artifact store (AGENTS.md rule 14, 2026-11-17).
export LLMP_QG_STORE="${LLMP_QG_STORE:-$HOME/.local/share/llmp/artifacts}"
export LLMP_QG_STAGED="$HOME/.local/share/llmp/models/unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721/$quant"
if [[ -n "${F8_REFVAR:-}" ]]; then
  export LLMP_QG_MODELS="$LLMP_QG_DATA/gguf-$quant-$F8_REFVAR"
else
  export LLMP_QG_MODELS="$LLMP_QG_STAGED"
fi
export LLMP_QG_MODEL_FILE="Mistral-Small-4-119B-2603-$quant-00001-of-00003.gguf"
case "$quant" in
  MXFP4_MOE)
    export LLMP_QG_MODEL_SHA=a46511af19832459a6a967c5a259d5b824c808017d33683d281fa0144c690009 LLMP_QG_MODEL_SIZE=7875616 ;;
  UD-Q4_K_XL)
    export LLMP_QG_MODEL_SHA=fd3cc46082e4e64eb623eea4611b02583d1de4c20a59411bf1820925d5117dfe LLMP_QG_MODEL_SIZE=7875616 ;;
esac
export LLMP_QG_CKPT="$repo/$quant/$LLMP_QG_MODEL_FILE${F8_REFVAR:+ (metadata arm $F8_REFVAR)}"
export LLMP_QG_ARTIFACT="${F8_ARTIFACT:-}"
export LLMP_QG_ALIAS=mistral4
# The published GGUFs state no Llama 4 query scale: their stored context is 8,192 (README 1a).
export LLMP_QG_CONTEXT="${LLMP_QG_CONTEXT:-8192}"
# The depth phase's 8,192 IDs fill that context: score the prompt only (max_tokens 0).
export LLMP_QG_MAX_TOKENS="${LLMP_QG_MAX_TOKENS:-0}"
export LLMP_QG_PREFIX=llmp-f8
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export F1_CHUNK="${F1_CHUNK:-0}"
