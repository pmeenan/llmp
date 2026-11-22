# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# gpt-oss-20b MXFP4 inputs for m35-qwen38-27b's Q-gate and speed scripts.
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-go20b"
export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/ggml-org/gpt-oss-20b-GGUF@ef9b12f2"
export LLMP_QG_MODEL_FILE=gpt-oss-20b-MXFP4.gguf
export LLMP_QG_MODEL_SHA=27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901
export LLMP_QG_MODEL_SIZE=12109566624
export LLMP_QG_CKPT="${LLMP_QG_CKPT:-ggml-org/gpt-oss-20b-GGUF@ef9b12f2ff56c69cf32153a02784e7a3c88bf524/gpt-oss-20b-MXFP4.gguf}"
export LLMP_QG_ARTIFACT="${LLMP_QG_ARTIFACT:-c6e2d930fe69a23fc0e8d53f7c9be98a7924c7380c1ddf280f06b6f71c964465}"
export LLMP_QG_ALIAS=gptoss20b
export LLMP_QG_PREFIX=llmp-go20b
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth
