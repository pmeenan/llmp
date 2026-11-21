#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# prereg.json's truth-spread bounds for every key and phase, from F17's reference dumps (three geometries
# each) and the sdpa and eager BF16 truth dumps; written once, never rewritten (truth_spread_bounds.py).
#   bounds.sh QDIR           QDIR holds the dumps (reference-KEY-PHASE[-GEOM].jsonl, truth-Qwen3.8-27B-PHASE[-eager].jsonl)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
q="${1:?QDIR}"
ref="$here/../../../tools/reference"
for phase in short depth; do
  for key in q38-27b-exl3-4 q38-27b-exl3-3 q38-27b-fp8 q38-27b-nvfp4 q38-27b-mlx; do
    case "$key" in
      *exl3*) geoms=("" -c512 -c64) ;;
      *fp8|*nvfp4) geoms=("" -b1024 -b256) ;;
      *mlx) geoms=("" -c128 -c32) ;;
    esac
    dumps=(); for g in "${geoms[@]}"; do dumps+=("$q/reference-$key-$phase$g.jsonl"); done
    python3 -I -B "$here/truth_spread_bounds.py" --logits "$ref" --truth "$q/truth-Qwen3.8-27B-$phase.jsonl" \
      --eager "$q/truth-Qwen3.8-27B-$phase-eager.jsonl" --out "$here/bounds-$key-$phase-truthspread.json" \
      --label "$phase" "${dumps[@]}"
  done
done
