# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Phi-3.5-mini and Command-R 7B's inputs for F1's Q-gate scripts (../m35-qwen38-27b/), which
# read these LLMP_QG_* overrides. Sourced by gate.sh; F9A_MODEL picks phi (default) or cmdr.
F9A_MODEL="${F9A_MODEL:-phi}"
case "$F9A_MODEL" in
  phi)
    repo=bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17e749a471ccb62ade694486011a75cda3
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17"
    export LLMP_QG_MODEL_FILE=Phi-3.5-mini-instruct-Q8_0.gguf
    export LLMP_QG_MODEL_SIZE=4061222688
    export LLMP_QG_ALIAS=phi35
    export F9A_DEPTH=9216   # past LongRoPE's original context (4,096) and a second 8,192 chunk
    ;;
  cmdr)
    repo=bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934c45cb839d84c8ca01d87f1cfa51aaa3f
    export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934"
    export LLMP_QG_MODEL_FILE=c4ai-command-r7b-12-2024-Q8_0.gguf
    export LLMP_QG_MODEL_SIZE=8541100160
    export LLMP_QG_ALIAS=cmdr7b
    export LLMP_QG_CONTEXT=8192
    export F9A_DEPTH=8191   # one under the GGUF's context_length (8,192: the runtime needs room for the one generated token), twice the 4,096 window
    ;;
  *) echo "F9A_MODEL must be phi or cmdr" >&2; return 2 ;;
esac
# The file's SHA-256 is the staged manifest's (stage-model verified it against the archive).
export LLMP_QG_MODEL_SHA="$(python3 -I -c '
import json, pathlib, sys
m = json.loads(next(pathlib.Path(sys.argv[1]).glob("llmp-archive.json")).read_text())
print(next(f["sha256"] for f in m["files"] if f["path"] == sys.argv[2]))' \
  "$LLMP_QG_MODELS" "$LLMP_QG_MODEL_FILE" 2>/dev/null || echo UNKNOWN)"
export LLMP_QG_DATA="$HOME/.local/share/llmp/m35-f9a-$F9A_MODEL"
export LLMP_QG_CKPT="$repo/$LLMP_QG_MODEL_FILE"
export LLMP_QG_ARTIFACT="${F9A_ARTIFACT:-}"
export LLMP_QG_PREFIX="llmp-f9a-$F9A_MODEL"
export LLMP_QG_BOUNDS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLMP_QG_DEPTH_BOUNDS=depth
export F1_CHUNK="${F1_CHUNK:-0}"
