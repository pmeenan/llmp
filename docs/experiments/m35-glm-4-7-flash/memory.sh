#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Peak node memory at the 32K speed run (README.md section 7): llama.cpp, llmpalooza in
# shared-machine mode and in the default dedicated mode, each one 32K repeat with the speed
# run's settings; bench.py samples MemAvailable every 100 ms from before the engine starts
# (F1's job.sh). Under `spark-job --gpu`.
#
#   memory.sh NAME_PREFIX      -> $LLMP_QG_DATA/NAME_PREFIX-{ref,shr,ded}
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
prefix="${1:?NAME_PREFIX}"
ids="$LLMP_QG_DATA/ids2/ids.i32"
args=(-- speed --ids "$ids" --depths 32768 --repeats 1)
"$f1/job.sh" llama "$LLMP_QG_DATA/$prefix-ref" 1 40960 "${args[@]}"
F1_EXTRA_TOML='[memory]\nmode = "shared"' "$f1/job.sh" native "$LLMP_QG_DATA/$prefix-shr" \
  "$LLMP_QG_ARTIFACT" 1 40960 "${args[@]}"
"$f1/job.sh" native "$LLMP_QG_DATA/$prefix-ded" "$LLMP_QG_ARTIFACT" 1 40960 "${args[@]}"
