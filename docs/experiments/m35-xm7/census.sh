#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM7's per-kernel decode census (README.md) on a Spark, under `spark-job --gpu`:
# m35-xm3/run.sh serves each KEY=ARTIFACT under nsys while m35-xm3/client.py runs
# its C1/C2/C4 decode rounds; kernels.py then sums each decode step's kernels.
# Raw traces are deleted; $OUT/<key>.kernels.json, .census.json and .client.json stay.
#
#   RT=.../llmp-runtime OUT=DIR census.sh KEY=ARTIFACT...
# ROUTED: kernels.py's --routed regex (the routed-expert kernels, case-insensitive; the
# default also takes dense MMVQ/vecq products and activation quantization, alike in both arms).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${RT:?RT}" "${OUT:?OUT}"
routed="${ROUTED:-(?i)moe|_id|vecq|mul_mat_vec_q|coop|expert|routed|mmvq|quantize|q8_1}"
for kv in "$@"; do
  key="${kv%%=*}"
  KEEP=1 bash "$here/../m35-xm3/run.sh" "$kv" || true
  w="$OUT/$key.d"
  if [[ -f "$w/trace.sqlite" ]]; then
    python3 "$here/kernels.py" "$w/trace.sqlite" "$OUT/$key.client.json" --routed "$routed" \
      --json "$OUT/$key.kernels.json" || echo "$key: kernels.py failed"
  else
    echo "$key: no trace"
  fi
  rm -rf "$w"
done
