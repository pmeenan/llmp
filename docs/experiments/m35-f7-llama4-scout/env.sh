# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Llama 4 Scout's inputs for F1's Q-gate scripts (../m35-qwen38-27b/), which read
# these LLMP_QG_* overrides. Sourced by gate.sh. The GGUF is the two-shard
# UD-Q4_K_XL; llama.cpp opens shard 2 from the same mounted directory.
repo=unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f56a66dc13a3a4b6bdc9cf7ee4c364b47
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-f7"
export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f/UD-Q4_K_XL"
export LLMP_QG_MODEL_FILE=Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00001-of-00002.gguf
export LLMP_QG_MODEL_SHA=bc2e19afa97799f31a9e99818f235bb3a16fa12b695cf49d3ab7c93eca1d4d45
export LLMP_QG_MODEL_SIZE=49647697664
export LLMP_QG_CKPT="$repo/UD-Q4_K_XL/$LLMP_QG_MODEL_FILE"
export LLMP_QG_ARTIFACT="${F7_ARTIFACT:-}"
export LLMP_QG_ALIAS=scout
export LLMP_QG_PREFIX=llmp-f7
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth
export F1_CHUNK="${F1_CHUNK:-0}"
