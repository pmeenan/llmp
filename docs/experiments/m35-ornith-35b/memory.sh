#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Peak node memory at the 32K speed run (README.md section 3): llama.cpp,
# llmpalooza in shared-machine mode and in the default dedicated mode, each one
# 32K repeat, the speed run's settings; bench.py samples MemAvailable every 100 ms
# from before the engine starts (job.sh).
#
#   memory.sh OUT_DIR ARTIFACT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:?OUT_DIR}" artifact="${2:?ARTIFACT}"
ids="$HOME/.local/share/llmp/m35-f2/ids1/ids.i32"
args=(-- speed --ids "$ids" --depths 32768 --repeats 1)
"$here/job.sh" llama "$out/ref" 1 40960 "${args[@]}"
F2_EXTRA_TOML='[memory]\nmode = "shared"' "$here/job.sh" native "$out/shr" "$artifact" 1 40960 "${args[@]}"
"$here/job.sh" native "$out/ded" "$artifact" 1 40960 "${args[@]}"
