#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6b's model runs (prereg-model.json), G6a's method (../m35-g6a-mxfp8-mma/run.sh)
# with two runtimes: OLD_RUNTIME (main) and this tree's build (new). On
# spark-b under `spark-job --gpu`. Outputs go to $G6B_DATA (outside Git).
#
#   run.sh hashes                  the pre-registration's, bounds', inputs' and both runtimes' SHA-256
#   run.sh quality ARM...          new runtime: per arm (default, q8_1, fp4) a native depth dump at
#                                  chunk 4,096, scored against the GGUF-weights truth and llama.cpp
#   run.sh speed old|new ARM...    per arm 8K/32K prefill and decode, 3 repeats
#   run.sh dsv4 old|new            DeepSeek V4 Flash 0731 default arm: speed_gate.py quality's
#                                  fixed scored passage (mean NLL)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
oss="$here/../m35-gpt-oss-120b"
f1="$here/../m35-qwen38-27b"
# shellcheck source=../m35-gpt-oss-120b/env.sh
source "$oss/env.sh"
out="${G6B_DATA:-$HOME/.local/share/llmp/m35-g6b}"
truth="$out/ref/depth-ggufw-fp32.jsonl"
new_runtime="$repo/build/spark-native/src/runtime/llmp-runtime"
old_runtime="${OLD_RUNTIME:-$HOME/src/llmp-wt/g6b-base/build/spark-native/src/runtime/llmp-runtime}"
mkdir -p "$out/qg"
runtime_of() {
  case "$1" in
    old) echo "$old_runtime" ;;
    new) echo "$new_runtime" ;;
    *) echo "unknown runtime $1" >&2; exit 2 ;;
  esac
}
extra() {
  case "$1" in
    default) echo '' ;;
    q8_1) echo 'fp4_activation_encoding = "q8_1"' ;;
    fp4) echo 'fp4_activation_encoding = "fp4"' ;;
    *) echo "unknown arm $1" >&2; exit 2 ;;
  esac
}
score() {  # CANDIDATE REFERENCE BOUNDS REPORT LABEL
  python3 -I -B "$repo/tools/reference/logits.py" compare --candidate "$1" --reference "$2" \
    --bounds "$3" --report "$4" --json > /dev/null || true
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL',r['targets'],round(r['ppl_delta_pct'],4),round(r['mean_abs_nll_diff'],5),r['hard_mismatches'],r['near_tie_mismatches'])" "$4" "$5"
}
mode="${1:?mode}"
shift
case "$mode" in
  hashes)
    sha256sum "$here/prereg-model.json" "$oss/bounds-forward-ggufw-depth.json" "$oss/bounds-depth.json" \
      "$truth" "$LLMP_QG_DATA/qg/reference-depth.jsonl" "$LLMP_QG_DATA/qg/prompts-depth.json" \
      "$LLMP_QG_DATA/ids2/ids.i32" "$old_runtime" "$new_runtime" ;;
  quality)
    cp -n "$LLMP_QG_DATA/qg/prompts-depth.json" "$out/qg/prompts-depth.json"
    for arm in "$@"; do
      F1_EXTRA_TOML="$(extra "$arm")" LLMP_QG_DATA="$LLMP_QG_DATA" \
        "$f1/qgate.sh" native "$out/qg" depth 4096 "-c4096-$arm"
      score "$out/qg/native-depth-c4096-$arm.jsonl" "$truth" "$oss/bounds-forward-ggufw-depth.json" \
        "$out/qg/compare-truth-$arm.json" "truth $arm"
      score "$out/qg/native-depth-c4096-$arm.jsonl" "$LLMP_QG_DATA/qg/reference-depth.jsonl" \
        "$oss/bounds-depth.json" "$out/qg/compare-llamacpp-$arm.json" "llama.cpp $arm"
    done ;;
  speed)
    which="${1:?old|new}"; shift
    rt="$(runtime_of "$which")"
    for arm in "$@"; do
      name="speed-$which-$arm-$(date +%H%M%S)"
      F1_RUNTIME="$rt" F1_EXTRA_TOML="$(extra "$arm")" "$f1/job.sh" native "$out/$name" \
        "$LLMP_QG_ARTIFACT" 1 40960 -- speed --depths 8192,32768 --repeats 3 --ids "$LLMP_QG_DATA/ids2/ids.i32"
      echo "$which $arm -> $out/$name/bench.json"
    done ;;
  dsv4)
    which="${1:?old|new}"
    dir="$out/dsv4-$which"
    mkdir -p "$dir"
    python3 -I -B "$repo/tools/speed_gate.py" quality --family deepseek --runtime "$(runtime_of "$which")" \
      --label "$which" --out "$dir" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
