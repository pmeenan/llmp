#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6b's cross-model runs after review (README section 6, "Other models"): main's
# runtime (OLD_RUNTIME) against this tree's, on spark-b under `spark-job --gpu`.
# Outputs go to $G6B2_DATA (outside Git).
#
#   cross.sh hashes          both runtimes' SHA-256 and the GLM bounds'
#   cross.sh dsv4 BLOCKS     speed_gate.py's deepseek family (DeepSeek V4 Flash 0731 GGUF with
#                            DSpark speculation, chunk 4,096): C1 prefill of an 8K-class prompt,
#                            C1/C2/C4 decode; BLOCKS ABBA blocks after one priming run
#   cross.sh qwen BLOCKS     speed_gate.py's qwen38-gguf family with prefill_chunk 1,024 in both
#                            arms (below the 2,048-row compact threshold, so its routed products
#                            take the new order)
#   cross.sh c12             gpt-oss-120b at 12 slots, F1's bench.py batch --cells 12, runs
#                            old/new/new/old (one block)
#   cross.sh glm PHASE...    GLM-4.7-Flash Q8_0's Q-gate (m35-glm-4-7-flash) on the new runtime:
#                            a native dump at 512-row chunks per phase, compared with each of
#                            the five llama.cpp reference geometries under its bounds
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
f1="$here/../m35-qwen38-27b"
out="${G6B2_DATA:-$HOME/.local/share/llmp/m35-g6b2}"
new_runtime="$repo/build/spark-native/src/runtime/llmp-runtime"
old_runtime="${OLD_RUNTIME:-$HOME/src/llmp-wt/g6b-base/build/spark-native/src/runtime/llmp-runtime}"
mkdir -p "$out"
qwen_template() {  # the family's own configuration, chunk 1,024
  python3 -I -B - "$repo/tools" << 'PY'
import sys
sys.path.insert(0, sys.argv[1])
import speed_gate
text = speed_gate.config_template(speed_gate.FAMILIES["qwen38-gguf"], "new")
assert text.count("prefill_chunk = 4096\n") == 1
sys.stdout.write(text.replace("prefill_chunk = 4096\n", "prefill_chunk = 1024\n"))
PY
}
gate() {  # FAMILY BLOCKS [plan args...]
  local family="$1" blocks="$2"; shift 2
  local dir="$out/$family"
  mkdir -p "$dir"
  python3 -B "$repo/tools/speed_gate.py" plan --family "$family" --old "$old_runtime" \
    --new "$new_runtime" --out "$dir" --blocks "$blocks" "$@" > "$dir/steps"
  cat "$dir/steps"
  while read -r line; do eval "$line" || echo "step failed: $line"; done < "$dir/steps"
  python3 -B "$repo/tools/speed_gate.py" verdict "$dir" --family "$family" --json > "$dir/verdict.json"
  echo "verdict rc $?: $dir/verdict.json"
}
mode="${1:?mode}"
shift
case "$mode" in
  hashes)
    sha256sum "$old_runtime" "$new_runtime" "$here/../m35-glm-4-7-flash/bounds-short.json" \
      "$here/../m35-glm-4-7-flash/bounds-depth.json" ;;
  dsv4) gate deepseek "${1:?BLOCKS}" ;;
  qwen)
    qwen_template > "$out/qwen38-gguf-c1024.toml"
    cat "$out/qwen38-gguf-c1024.toml"
    gate qwen38-gguf "${1:?BLOCKS}" --old-config "$out/qwen38-gguf-c1024.toml" \
      --new-config "$out/qwen38-gguf-c1024.toml" ;;
  c12)
    # shellcheck source=../m35-gpt-oss-120b/env.sh
    source "$here/../m35-gpt-oss-120b/env.sh"
    n=0
    for which in old new new old; do
      n=$((n + 1))
      rt="$old_runtime"; [[ "$which" == new ]] && rt="$new_runtime"
      F1_RUNTIME="$rt" "$f1/job.sh" native "$out/c12-$n-$which" "$LLMP_QG_ARTIFACT" 12 4096 -- \
        batch --ids "$LLMP_QG_DATA/ids2/ids.i32" --cells 12 || echo "run $n failed"
      python3 -c "import json,sys;c=json.load(open(sys.argv[1]))['result']['cells'][0];print(sys.argv[2],c['cell'],round(c['decode_tok_s'],2),round(c['prefill_wall_s'],3),c['greedy_ok'])" \
        "$out/c12-$n-$which/bench.json" "$n $which" || true
    done ;;
  glm)
    # shellcheck source=../m35-glm-4-7-flash/env.sh
    source "$here/../m35-glm-4-7-flash/env.sh"
    export LLMP_QG_DATA="$out/glm"  # its store links the standing `artifacts` store
    status=0
    for phase in "$@"; do
      "$f1/qgate.sh" native "$LLMP_QG_DATA/qg" "$phase" 512 -g6b
      for g in "" -b8 -b64 -b2048 -faoff; do
        report="$LLMP_QG_DATA/qg/compare-$phase-g6b-vs${g:--512}.json"
        python3 -I -B "$repo/tools/reference/logits.py" compare \
          --candidate "$LLMP_QG_DATA/qg/native-$phase-g6b.jsonl" \
          --reference "$LLMP_QG_DATA/qg/reference-$phase$g.jsonl" \
          --bounds "$here/../m35-glm-4-7-flash/bounds-$phase.json" --report "$report" \
          --json > /dev/null || status=1
        python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$report" "$phase vs${g:--512}"
      done
    done
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
