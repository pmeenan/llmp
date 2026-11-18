#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One MLA-MHA speed run (README.md): a fresh llmp-runtime serving ARTIFACT at
# CONTEXT with one slot and prefill chunk CHUNK (0: the model's default), the
# prompt form ARM (LLMP_DIAGNOSTIC_MLA_PREFILL: absorbed, expanded or measured),
# driven by F1's bench.py speed over DEPTHS (comma list), after the artifacts'
# page cache is dropped (RE-057). MLA_RUNTIME: another build's runtime (main's).
#
#   speed.sh ARTIFACT CONTEXT ARM CHUNK DEPTHS OUT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
f1="$here/../m35-qwen38-27b"
artifact="${1:?ARTIFACT}" context="${2:?CONTEXT}" arm="${3:?ARM}" chunk="${4:?CHUNK}"
depths="${5:?DEPTHS}" out="${6:?OUT}"
data="$HOME/.local/share/llmp/m35-mla-mha"
export LLMP_QG_STORE="$HOME/.local/share/llmp/artifacts" LLMP_QG_ALIAS=mla F1_CHUNK="$chunk"
export F1_RUNTIME_ENV="LLMP_DIAGNOSTIC_MLA_PREFILL=$arm"
[[ -n "${MLA_RUNTIME:-}" ]] && export F1_RUNTIME="$MLA_RUNTIME"
python3 "$here/../m35-f8-mistral-small-4/dropcache.py" "$LLMP_QG_STORE/$artifact"
exec "$f1/job.sh" native "$out" "$artifact" 1 "$context" -- speed --depths "$depths" \
  --repeats "${MLA_REPEATS:-3}" --warmup --gen 128 --gen-long 256 --ids "$data/ids/ids.i32"
