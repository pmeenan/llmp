# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Bonsai-27B Q1_0 and Ternary-Bonsai-27B PQ2_0/Q2_0 inputs for F1's Q-gate
# scripts (../m35-qwen38-27b/). Sourced by gate.sh; F9B_MODEL picks
# bonsai_q1 (default), ternary_pq2, or ternary_q2.
F9B_MODEL="${F9B_MODEL:-bonsai_q1}"
case "$F9B_MODEL" in
  bonsai_q1)
    repo=prism-ml/Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/prism-ml/Bonsai-27B-gguf@f10afb35"
    export LLMP_QG_MODEL_FILE=Bonsai-27B-Q1_0.gguf
    export LLMP_QG_MODEL_SIZE=3803452480
    export LLMP_QG_ALIAS=bonsai-27b-q1_0
    ;;
  ternary_pq2)
    repo=prism-ml/Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/prism-ml/Ternary-Bonsai-27B-gguf@86e89f34"
    export LLMP_QG_MODEL_FILE=Ternary-Bonsai-27B-PQ2_0.gguf
    export LLMP_QG_MODEL_SIZE=7165121600
    export LLMP_QG_ALIAS=ternary-bonsai-27b-pq2_0
    ;;
  ternary_q2)
    repo=prism-ml/Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/prism-ml/Ternary-Bonsai-27B-gguf@86e89f34"
    export LLMP_QG_MODEL_FILE=Ternary-Bonsai-27B-Q2_0.gguf
    export LLMP_QG_MODEL_SIZE=7165121600
    export LLMP_QG_ALIAS=ternary-bonsai-27b-q2_0
    ;;
  *) echo "F9B_MODEL must be bonsai_q1, ternary_pq2, or ternary_q2" >&2; return 2 ;;
esac
export F9B_DEPTH=9216
export LLMP_QG_IMAGE_KEY=prism-cuda
export LLMP_QG_MODEL_SHA="$(python3 -I -c '
import json, pathlib, sys
m = json.loads(next(pathlib.Path(sys.argv[1]).glob("llmp-archive.json")).read_text())
print(next(f["sha256"] for f in m["files"] if f["path"] == sys.argv[2]))' \
  "$LLMP_QG_MODELS" "$LLMP_QG_MODEL_FILE" 2>/dev/null || echo UNKNOWN)"
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-f9b/$F9B_MODEL"
export LLMP_QG_STORE="$HOME/.local/share/llmp/m35-f9b/store"
export LLMP_QG_CKPT="$repo/$LLMP_QG_MODEL_FILE"
export LLMP_QG_ARTIFACT="${F9B_ARTIFACT:-}"
export LLMP_QG_PREFIX="llmp-f9b-$F9B_MODEL"
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth
export F1_CHUNK="${F1_CHUNK:-0}"
