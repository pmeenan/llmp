#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One prefill census under nsys (README.md; F8b's recipe, ../m35-f8b-exl3-speed/run.sh
# nsys-prefill): ARTIFACT served at CONTEXT, one DEPTH-token request with one generated
# token, prompt form ARM, chunk CHUNK (0: default); prefill_census.py's top kernels.
#
#   nsys.sh RUNTIME ARTIFACT CONTEXT DEPTH ARM CHUNK OUT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
rt="${1:?RUNTIME}" artifact="${2:?ARTIFACT}" context="${3:?CONTEXT}" depth="${4:?DEPTH}"
arm="${5:?ARM}" chunk="${6:?CHUNK}" o="${7:?OUT}"
store="$HOME/.local/share/llmp/artifacts"
rm -rf "$o"; mkdir -p "$o"
python3 -I -B "$exp/m35-f8-mistral-small-4/dropcache.py" "$store/$artifact"
NSYS_REAL="$rt" NSYS_OUT="$o/trace" F1_RUNTIME_ENV="LLMP_DIAGNOSTIC_MLA_PREFILL=$arm" \
  python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$exp/m35-d2f1-recon-prefill/nsys_wrap.sh" \
  --store "$store" --artifact "$artifact" --out "$o/run" --slots 1 --context "$context" \
  --chunk "$chunk" --alias mla -- python3 "$exp/m35-d2f2-moe-experts/nsys_client.py" \
  --ids "$HOME/.local/share/llmp/m35-mla-mha/ids/ids.i32" --depth "$depth" --gen 1 --out "$o/client.json"
python3 "$exp/m35-d2f2b-moe-prefill/prefill_census.py" "$o/trace.nsys-rep" --top 40 | tee "$o/census.txt"
