#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# D2: held-out target likelihoods (native_screen.py quality --heldout) at prefill_chunk 128.
#   run_quality.sh RUNTIME LABEL OUT_DIR [RATES]
set -euo pipefail
R=$1; L=$2; S=$3; RATES=${4:-"40 45"}
H=$(cd "$(dirname "$0")" && pwd)
sha256sum "$R"
for rate in $RATES; do
  OUT=$S/quality-$rate-$L; rm -rf "$OUT"; mkdir -p "$OUT"
  python3 -B "$H/../m35-u7e-qwen2/native_screen.py" quality --heldout --family qwen25 --runtime "$R" \
    --label "$L" --out "$OUT" --config-template "$H/configs/exl3-$rate-c128.toml"
done
