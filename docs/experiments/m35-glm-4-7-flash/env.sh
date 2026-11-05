# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GLM-4.7-Flash Q8_0's inputs for F1's Q-gate scripts (../m35-qwen38-27b/: run.sh,
# qgate.sh, job.sh, native.py, bench.py, variance.py), which read these
# LLMP_QG_* overrides. Sourced by gate.sh.
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-f5"
export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/unsloth/GLM-4.7-Flash-GGUF@0d32489e"
export LLMP_QG_MODEL_FILE=GLM-4.7-Flash-Q8_0.gguf
export LLMP_QG_MODEL_SHA=8c0922b03326932a40315ce92bbee01cc836ad18664268019143c898bdd7dd0b
export LLMP_QG_MODEL_SIZE=31842799968
export LLMP_QG_CKPT="${LLMP_QG_CKPT:-unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q8_0.gguf}"
export LLMP_QG_ARTIFACT="${LLMP_QG_ARTIFACT:-47f677bbed711a27ca1aea91f7879ee30392dfb3bdef7fbb130f93afe070f829}"
export LLMP_QG_ALIAS=glm47
export LLMP_QG_PREFIX=llmp-f5
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth
