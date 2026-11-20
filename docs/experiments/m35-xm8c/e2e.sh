#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM8c end-to-end arm (prereg.json "speed_gate"): one bench.py run of Qwen3.8 27B NVFP4
# (artifact 16271518..., the shared store) or Llama 3.3 70B NVFP4, the cache dropped.
#
#   e2e.sh RUNTIME KIND ARTIFACT [EXTRA_TOML]     (alias keys via EXTRA_TOML)
# (job xm8c-spec2's fp4dec arm set XM8C_FP4_DECODE=1, read by a temporary hook of the build
# it ran, since removed; its int8 arm passed nvfp4_activation_encoding = "int8", since withdrawn.)
#
# KIND spec: speculative C1 with the MTP drafter (87f58820...), depth 1,024, gen 128, 3 repeats
#   (F7f round 7's cell); batch: C1,C2,C4,C8 with 1,024-token prompts, 128 tokens.
# Prints the per-repeat (spec) or per-cell (batch) decode tok/s; run under `spark-job --gpu`.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
q27="$repo/docs/experiments/m35-qwen38-27b"
store="${XM8C_STORE:-$HOME/.local/share/llmp/artifacts}"
runtime="${1:?RUNTIME}" kind="${2:?KIND}" artifact="${3:?ARTIFACT}" extra="${4:-}"
ids="${XM8C_IDS:-$HOME/.local/share/llmp/m35-f17/ids/ids.i32}"
drafter=87f5882099d0c2a98cdc1d054002b9c6afab02d379bce11dede17df70c6d2970
o="${XM8C_OUT:-$HOME/.local/share/llmp/m35-xm8c/out}/$(date +%s%N)"
mkdir -p "$(dirname "$o")"
python3 -I "$repo/docs/experiments/m35-f7-llama4-scout/dropcache.py" "$store/$artifact" ${XM8C_DROP:-}
case "$kind" in
  spec)
    export F1_EXTRA_TOML="drafter = \"$drafter\"\\nspeculation = true\\n$extra"
    python3 "$q27/native.py" serve --runtime "$runtime" --store "$store" --artifact "$artifact" --out "$o" \
      --slots 4 --context 40960 --chunk 0 --alias q38 -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$q27/bench.py" speed --depths 1024 \
      --gen 128 --repeats 3 --warmup --ids "$ids" --model q38 --out "$o/bench.json"
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('spec', [round(x['decode_tok_s'],2) for x in d['result']])" "$o/bench.json" ;;
  batch)
    export F1_EXTRA_TOML="$extra"
    python3 "$q27/native.py" serve --runtime "$runtime" --store "$store" --artifact "$artifact" --out "$o" \
      --slots 8 --context 40960 --chunk 0 --alias q38 -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$q27/bench.py" batch --cells 1,2,4,8 \
      --ids "$ids" --model q38 --prompt 1024 --gen 128 --out "$o/bench.json"
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('batch', [(c['cell'],round(c['decode_tok_s'],2)) for c in d['result']['cells']])" "$o/bench.json" ;;
  *) echo "unknown kind $kind" >&2; exit 2 ;;
esac
find "$o" -mindepth 1 -maxdepth 1 ! -name bench.json -exec rm -rf {} +
