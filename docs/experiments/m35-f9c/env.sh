# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Ternary-Bonsai-2-27B PQ2_0 (rotated Hadamard) inputs for F1's Q-gate
# scripts (../m35-qwen38-27b/). Sourced by gate.sh.
F9C_MODEL="${F9C_MODEL:-bonsai2_pq2}"
case "$F9C_MODEL" in
  bonsai2_pq2)
    repo=prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3b35a0a630cece372c2127528e0994386
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3"
    export LLMP_QG_MODEL_FILE=Ternary-Bonsai-2-27B-PQ2_0.gguf
    export LLMP_QG_MODEL_SIZE=7206168928
    export LLMP_QG_ALIAS=ternary-bonsai-2-27b-pq2_0
    ;;
  *) echo "F9C_MODEL must be bonsai2_pq2" >&2; return 2 ;;
esac
export F9C_DEPTH=9216
export LLMP_QG_IMAGE_KEY=prism-cuda
export LLMP_QG_MODEL_SHA="$(python3 -I -c '
import json, pathlib, sys
m = json.loads(next(pathlib.Path(sys.argv[1]).glob("llmp-archive.json")).read_text())
print(next(f["sha256"] for f in m["files"] if f["path"] == sys.argv[2]))' \
  "$LLMP_QG_MODELS" "$LLMP_QG_MODEL_FILE" 2>/dev/null || echo UNKNOWN)"
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-f9c/$F9C_MODEL"
export LLMP_QG_STORE="$HOME/.local/share/llmp/m35-f9c/store"
export LLMP_QG_CKPT="$repo/$LLMP_QG_MODEL_FILE"
export LLMP_QG_ARTIFACT="${F9C_ARTIFACT:-}"
export LLMP_QG_PREFIX="llmp-f9c-$F9C_MODEL"
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth
export F1_CHUNK="${F1_CHUNK:-0}"
