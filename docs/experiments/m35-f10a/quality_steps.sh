#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Prints a spark-job steps file: native dumps (chunk 512 governing and 64) for KEYs and both phases, each compared
# against the sdpa truth under the pre-registered bounds (bounds.sh). Run from the repository root on the Spark.
#   quality_steps.sh QDIR KEY...
q="${1:?QDIR}"; shift
g=docs/experiments/m35-f10a
for key in "$@"; do
  for phase in short depth; do
    for chunk in 512 64; do
      sfx=""; [[ "$chunk" == 512 ]] || sfx="-c$chunk"
      echo "bash $g/gate.sh native $key $q $phase $chunk"
      echo "python3 -I -B tools/reference/logits.py compare --candidate $q/native-$key-$phase$sfx.jsonl --reference $q/truth-Qwen3.8-27B-$phase.jsonl --bounds $g/bounds-$key-$phase-truthspread.json --report $q/vs-truth-$key-$phase$sfx.json || true"
    done
  done
done
