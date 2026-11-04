# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# gpt-oss-120b's inputs for F1's Q-gate scripts (../m35-qwen38-27b/: run.sh,
# qgate.sh, job.sh, native.py, bench.py, variance.py), which read these
# LLMP_QG_* overrides. Sourced by gate.sh. The artifact is job f4-import1's.
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-f4"
export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/ggml-org/gpt-oss-120b-GGUF@238abdd2"
export LLMP_QG_MODEL_FILE=gpt-oss-120b-MXFP4.gguf
export LLMP_QG_MODEL_SHA=582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d
export LLMP_QG_MODEL_SIZE=63387346208
export LLMP_QG_CKPT="${LLMP_QG_CKPT:-ggml-org/gpt-oss-120b-GGUF@238abdd290bb874b90a5da1b4549881b7d05c091/gpt-oss-120b-MXFP4.gguf}"
export LLMP_QG_ARTIFACT="${LLMP_QG_ARTIFACT:-46ce308d643a3e368ca26bdbf2d247c46298f794d901f63330d36879eb85eb7c}"
export LLMP_QG_ALIAS=gptoss
export LLMP_QG_PREFIX=llmp-f4
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth
