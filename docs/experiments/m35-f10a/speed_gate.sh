#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# prereg.json's speed gate for one key, under `spark-job --gpu`: ROUNDS rounds, each a native arm and the key's
# reference arm (speed.sh: 8K prefill + decode, then C1/C2/C4, one server session), the order alternating by round.
# Results $OUT/KEY-{native,reference}-R/ ; the table is summarize.py's.
#   speed_gate.sh KEY OUT [ROUNDS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
key="${1:?KEY}" out="${2:?OUT}" rounds="${3:-3}"
mkdir -p "$out"
for r in $(seq "$rounds"); do
  if (( r % 2 )); then order=(native reference); else order=(reference native); fi
  for arm in "${order[@]}"; do
    rm -rf "$out/$key-$arm-$r"
    bash "$here/speed.sh" "$arm" "$key" "$out/$key-$arm-$r"
  done
done
python3 -I -B "$here/summarize.py" "$out" "$key"
