#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NV4P-GLIM's quality gate (README.md): F3's NVFP4 short gate (../m35-muse-glimmer-30b/gate2.sh
# native + compare: prompts-short.json, chunk 512, F16 K/V, 1 slot) with a named runtime and
# store, so the old and the new import score on the one main build.
#
#   quality.sh native NAME RUNTIME STORE ARTIFACT   -> $LLMP_QG_DATA/qg/native-short-NAME.jsonl
#   quality.sh compare NAME                         NAME against vLLM's three dumps with F3's bounds
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
source "$here/../m35-muse-glimmer-30b/env.sh"
ref="$repo/tools/reference"
out="$LLMP_QG_DATA/qg"
bounds="$here/../m35-muse-glimmer-30b/bounds-short-nvfp4.json"
case "${1:?mode}" in
  native)
    name="${2:?NAME}" rt="${3:?RUNTIME}" store="${4:?STORE}" artifact="${5:?ARTIFACT}"
    python3 "$here/../m35-qwen38-27b/native.py" serve --runtime "$rt" --store "$store" \
      --artifact "$artifact" --out "$out/native-short-$name-run" --slots 1 --context 10240 --chunk 512 \
      --alias "$LLMP_QG_ALIAS" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-short.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$rt" | cut -c1-64)" \
      --checkpoint "$name" --out "$out/native-short-$name.jsonl"
    sha256sum "$out/native-short-$name.jsonl" ;;
  compare)
    name="${2:?NAME}"; sha256sum "$bounds"; status=0
    for g in b256 b512 b1024; do
      python3 -I -B "$ref/logits.py" compare --candidate "$out/native-short-$name.jsonl" \
        --reference "$out/reference-short-nvfp4-$g.jsonl" --bounds "$bounds" \
        --report "$out/compare-short-$name-vs-$g.json" --json > /dev/null || status=$?
      python3 -I -B -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],sys.argv[3],'pass' if d['pass'] else 'FAIL','targets',r['targets'],'ppl%',round(r['ppl_delta_pct'],4),'mean',round(r['mean_abs_nll_diff'],5),'hard',r['hard_mismatches'],'near',r['near_tie_mismatches'])" "$out/compare-short-$name-vs-$g.json" "$name" "$g"
    done
    exit $status ;;
esac
