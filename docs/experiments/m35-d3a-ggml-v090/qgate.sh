#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# D3a's run of a family's existing Q-gate (prereg-d3a.json) on the D3a runtime:
# its own `gate.sh native` at 512-row chunks under the tag -d3a (the family's
# -final dumps stay as they were), then logits.py compare against every
# llama.cpp v0.6.0 reference geometry the family recorded, with the family's
# committed bounds (depth: bounds-${LLMP_QG_DEPTH_BOUNDS:-depth-v2}.json, as
# qgate.sh final). Run on a Spark under spark-job --gpu.
#
#   qgate.sh FAMILY_DIR    e.g. docs/experiments/m35-glm-4-7-flash
#   F16_QUANT=Q8_0 D3A_QG_SUBDIR=qg-Q8_0 qgate.sh docs/experiments/m35-f16-gemma4-e4b
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
family="$(cd "${1:?FAMILY_DIR}" && pwd)"
# shellcheck source=/dev/null
source "$family/env.sh"
out="$LLMP_QG_DATA/${D3A_QG_SUBDIR:-qg}"  # E4B keeps qg-QUANT (F16_QUANT)
logits="$here/../../../tools/reference/logits.py"
sha256sum "$here/prereg-d3a.json" "$family/bounds-short.json" \
  "$family/bounds-${LLMP_QG_DEPTH_BOUNDS:-depth-v2}.json" \
  "$here/../../../build/spark-native/src/runtime/llmp-runtime"
status=0
for p in short depth; do
  bounds="$family/bounds-$p.json"
  [[ "$p" == depth ]] && bounds="$family/bounds-${LLMP_QG_DEPTH_BOUNDS:-depth-v2}.json"
  rm -rf "$out/native-$p-d3a-run"
  bash "$family/gate.sh" native "$p" 512 -d3a
  for ref in "$out"/reference-"$p".jsonl "$out"/reference-"$p"-*.jsonl; do
    [[ -f "$ref" ]] || continue
    tag="$(basename "$ref" .jsonl)"
    report="$out/compare-$p-d3a-vs-${tag#reference-}.json"
    python3 -I -B "$logits" compare --candidate "$out/native-$p-d3a.jsonl" --reference "$ref" \
      --bounds "$bounds" --report "$report" --json > /dev/null || status=$?
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$report" "$tag"
  done
done
exit $status
