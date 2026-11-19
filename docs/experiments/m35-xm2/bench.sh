#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# One XM2 kernel comparison (README.md section 1): our prefill attention (BENCH, a build's
# llmp_prefill_attention_bench) and, unless NOREF is set, vLLM's FA2 and FlashInfer
# (ref_attention.sh) over SHAPES, REPEATS timed calls a shape, CSV lines into OUT.
#   bench.sh BENCH SHAPES REPEATS OUT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bench="${1:?BENCH}" shapes="${2:?SHAPES}" repeats="${3:?REPEATS}" out="${4:?OUT}"
mkdir -p "$(dirname "$out")"
"$bench" "$shapes" "$repeats" | tee "$out"
[[ -n "${NOREF:-}" ]] || "$here/ref_attention.sh" "$shapes" "$repeats" "$out.ref"
