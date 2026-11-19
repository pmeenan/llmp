#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# XM9 arrival A/B (prereg.json): run.sh ab MODEL OUTDIR RUNTIME [CELLS]
#   four fresh runtimes, arms alternating off,on,on,off (LLMP_DIAGNOSTIC_MIXED_CAUSAL=0|1;
#   ORDER overrides the order); INTERVAL=S sends open loop (request k at k*S s).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$here/../../.."
cmd="$1"; model="$2"; out="$3"; rt="$4"
cells="${5:-2x30000,4x30000,2x3700,4x3700}"
case "$model" in qwen25*) cells="${5:-2x22000,4x22000,2x3700,4x3700}" ;; esac
mkdir -p "$out"
order="${ORDER:-off on on off}"
[[ "$cmd" == ab ]] || { echo "usage: run.sh ab MODEL OUTDIR RUNTIME [CELLS]" >&2; exit 2; }
i=0
for arm in $order; do
  i=$((i + 1))
  env=()
  case "$arm" in off) env=(--runtime-env LLMP_DIAGNOSTIC_MIXED_CAUSAL=0) ;;
                 on) env=(--runtime-env LLMP_DIAGNOSTIC_MIXED_CAUSAL=1) ;; esac
  python3 "$root/tools/arrival_bench.py" run --runtime "$rt" --models-toml "$here/$model.toml" \
    --model "$model" --label "$arm" --out "$out/$model-$i-$arm.json" --cells "$cells" \
    --repeats "${REPEATS:-1}" --interval "${INTERVAL:-0}" "${env[@]}"
done
python3 "$root/tools/arrival_bench.py" summary "$out"/$model-*.json
