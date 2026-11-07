#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6a's gpt-oss-120b runs (prereg-model.json) through gpt-oss's inputs
# (../m35-gpt-oss-120b/env.sh) and F1's scripts (../m35-qwen38-27b), on
# spark-b under `spark-job --gpu`. Outputs go to $G6A_DATA (outside Git).
#
#   run.sh hashes              the pre-registration's, bounds', inputs' and runtime's SHA-256
#   run.sh quality ARM...      per arm (q8_1, mxfp8, fp4) a native depth dump at chunk 4,096,
#                              scored against the GGUF-weights truth and the llama.cpp dump
#   run.sh speed ARM...        per arm 8K/32K prefill and decode, 3 repeats (bench.py speed)
#   run.sh dsv4 ARM...         DeepSeek V4 Flash 0731 (q8_1, mxfp8, default): G2c's quality
#                              method, tools/speed_gate.py quality's fixed scored passage (mean NLL)
#
# Every arm names its encoding explicitly, so a rerun on any tree measures
# what its name says. The recorded runs used runtime 0325ff78, where an unset
# key meant Q8_1: its `q8_1` arm was unset and its DeepSeek `default` arm
# (output dsv4-default) is this script's `q8_1`. Since G6a an unset key means
# MXFP8 for MXFP4 weights, which the `default` arm now measures.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
oss="$here/../m35-gpt-oss-120b"
f1="$here/../m35-qwen38-27b"
# shellcheck source=../m35-gpt-oss-120b/env.sh
source "$oss/env.sh"
out="${G6A_DATA:-$HOME/.local/share/llmp/m35-g6a}"
truth="$out/ref/depth-ggufw-fp32.jsonl"
runtime="$repo/build/spark-native/src/runtime/llmp-runtime"
mkdir -p "$out/qg"
extra() {
  case "$1" in
    q8_1) echo 'fp4_activation_encoding = "q8_1"' ;;
    mxfp8) echo 'fp4_activation_encoding = "mxfp8"' ;;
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
      "$LLMP_QG_DATA/ids2/ids.i32" "$runtime" ;;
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
    for arm in "$@"; do
      name="speed-$arm-$(date +%H%M%S)"
      F1_EXTRA_TOML="$(extra "$arm")" "$f1/job.sh" native "$out/$name" "$LLMP_QG_ARTIFACT" 1 40960 -- \
        speed --depths 8192,32768 --repeats 3 --ids "$LLMP_QG_DATA/ids2/ids.i32"
      echo "$arm -> $out/$name/bench.json"
    done ;;
  dsv4)
    for arm in "$@"; do
      case "$arm" in
        q8_1) setting='fp4_activation_encoding = "q8_1"' ;;
        default) setting="" ;;
        mxfp8) setting='fp4_activation_encoding = "mxfp8"' ;;
        *) echo "unknown DeepSeek arm $arm" >&2; exit 2 ;;
      esac
      dir="$out/dsv4-$arm"
      mkdir -p "$dir"
      python3 -I -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import speed_gate as s
print(s.config_template(s.FAMILIES["deepseek"]) + sys.argv[2], end="")' "$repo/tools" \
        "${setting:+$setting$'\n'}" > "$dir/template.toml"
      python3 -I -B "$repo/tools/speed_gate.py" quality --family deepseek --runtime "$runtime" \
        --label new --out "$dir" --config-template "$dir/template.toml"
    done ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
