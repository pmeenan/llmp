#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35PF's quality runs (prereg.json "quality") on a Spark, under `spark-job --gpu-functional`:
# F17's native dumps (../m35-f17-qwen35/gate.sh native: chunk 512 unless given, F16 K/V) of
# this tree (new) and of main ($MAIN_RT), each arm in its own directory under $D/q.
#
#   qual.sh dump ARM KEY PHASE [CHUNK]     ARM new or main
#   qual.sh truth KEY PHASE TRUTH          each dump of KEY PHASE against the BF16 truth's dump
#                                          (logits.py compare, F17's bounds file for the fields)
#   qual.sh same KEY PHASE                 new's dump against main's, row for row (same_dumps.py)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
f17="$here/../m35-f17-qwen35"
D="${D:-$HOME/.local/share/llmp/q35pf}/q"
f17q="$HOME/.local/share/llmp/m35-f17/q"
mode="${1:?mode}"; shift
case "$mode" in
  dump)
    arm="${1:?ARM}" key="${2:?KEY}" phase="${3:?PHASE}" chunk="${4:-512}"
    out="$D/$arm"; mkdir -p "$out"
    [[ -f "$out/prompts-$phase.json" ]] || bash "$f17/gate.sh" prompts "$out" > /dev/null
    rt="$repo/build/spark-native/src/runtime/llmp-runtime"; [[ "$arm" == main ]] && rt="${MAIN_RT:?MAIN_RT}"
    F17_RUNTIME="$rt" bash "$f17/gate.sh" native "$key" "$out" "$phase" "$chunk"
    rm -rf "$out"/native-*-run ;;
  truth)
    key="${1:?KEY}" phase="${2:?PHASE}" truth="${3:?TRUTH}"
    for f in "$D"/*/native-"$key"-"$phase"*.jsonl; do
      python3 -I -B "$repo/tools/reference/logits.py" compare --candidate "$f" --reference "$f17q/$truth" \
        --bounds "$f17/bounds-$key-$phase.json" --report "${f%.jsonl}.vs-truth.json" > /dev/null || true
      python3 -c "import json,sys;r=json.load(open(sys.argv[1]))['result'];print(sys.argv[2],json.dumps({k:r[k] for k in ('mean_abs_nll_diff','hard_mismatches','ppl_delta_pct')}))" \
        "${f%.jsonl}.vs-truth.json" "${f#"$D"/}"
    done ;;
  same)
    key="${1:?KEY}" phase="${2:?PHASE}"
    python3 "$here/../m35-gdnp/same_dumps.py" "$D/new/native-$key-$phase.jsonl" "$D/main/native-$key-$phase.jsonl" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
