# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Muse Glimmer 30B's inputs for F1's Q-gate scripts (../m35-qwen38-27b/:
# run.sh, qgate.sh, job.sh, native.py, bench.py, variance.py), which read
# these LLMP_QG_* overrides. Sourced by gate.sh. LLMP_QG_ARTIFACT names the
# artifact `llmp import` published (README.md section 1).
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-f3"
export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/meta-models/Muse-Glimmer-30B-GGUF@70bf1b61"
export LLMP_QG_MODEL_FILE=Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf
export LLMP_QG_MODEL_SHA=4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e
export LLMP_QG_MODEL_SIZE=16756683904
export LLMP_QG_CKPT="${LLMP_QG_CKPT:-meta-models/Muse-Glimmer-30B-GGUF@70bf1b61ac09f91b24d39038091b41c582bc5d7a/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf}"
export LLMP_QG_ARTIFACT="${LLMP_QG_ARTIFACT:-322a1546bc814479d2bc870773964c2b773c0154f27ce1c6cbac152be8bc94c5}"
export LLMP_QG_ALIAS=muse
export LLMP_QG_PREFIX=llmp-f3
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth

# 0: serve with the model's own prefill chunk (Muse's mapping policy: 1,024 rows) rather than F1's 4,096.
export F1_CHUNK="${F1_CHUNK:-0}"
