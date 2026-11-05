#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Peak node memory at the 32K speed run (README.md section 5b): llama.cpp,
# llmpalooza in shared-machine mode and in the default dedicated mode, each one
# 32K repeat, the speed run's settings; bench.py samples MemAvailable every 100 ms
# from before the engine starts (F1's job.sh).
#
#   memory.sh OUT_DIR
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
out="${1:?OUT_DIR}"
ids="$LLMP_QG_DATA/ids2/ids.i32"
args=(-- speed --ids "$ids" --depths 32768 --repeats 1)
"$f1/job.sh" llama "$out/ref" 1 40960 "${args[@]}"
F1_EXTRA_TOML='[memory]\nmode = "shared"' "$f1/job.sh" native "$out/shr" "$LLMP_QG_ARTIFACT" 1 40960 "${args[@]}"
"$f1/job.sh" native "$out/ded" "$LLMP_QG_ARTIFACT" 1 40960 "${args[@]}"
