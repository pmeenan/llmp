#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GLM-MX's speed cells (README.md), GLM-F5's method (../m35-glm-f5/quant-gate.sh speed): F1's
# job.sh/bench.py, each engine at its production defaults (native chunk 4,096, one slot, context
# 40,960; llama-server -ngl 999 -fa on, F16 K/V, its 512-row batch), exact-ID prompts, 8K and 32K,
# a warm-up then 2 repeats a depth, decode by the slope from 128 to 512 generated tokens. Under
# `spark-job --gpu`; output in $LLMP_QG_DATA/NAME (outside Git).
#
#   speed.sh native NAME [RUNTIME]         (default: this tree's spark-native llmp-runtime)
#   speed.sh llama NAME
#   speed.sh batch-native NAME [RUNTIME]   C1/C2/C4 decode (bench.py batch --cells 1,2,4: 1,024-ID
#   speed.sh batch-llama NAME              prompts, 128 tokens, greedy cross-check; 4 slots)
#   speed.sh bands ARM NAME [DEPTHS]       the expanded-prefill bands (attention.mla's kExpandedPrefill):
#                                          LLMP_DIAGNOSTIC_MLA_PREFILL=ARM (absorbed | measured, the
#                                          default policy), one-chunk prompts (default 1,024, 2,048, 4,096
#                                          tokens), 3 repeats after a warm-up, 16 generated tokens
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
engine="${1:?engine}" name="${2:?NAME}"
out="$LLMP_QG_DATA/$name"
[[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
speed=(speed --depths 8192,32768 --repeats 2 --warmup --gen-long 512 --ids "$LLMP_QG_IDS")
case "$engine" in
  native)
    [[ -z "${3:-}" ]] || export F1_RUNTIME="$3"
    exec "$f1/job.sh" native "$out" "$LLMP_QG_ARTIFACT" 1 40960 -- "${speed[@]}" ;;
  llama)
    exec "$f1/job.sh" llama "$out" 1 40960 -- "${speed[@]}" ;;
  batch-native)
    [[ -z "${3:-}" ]] || export F1_RUNTIME="$3"
    exec "$f1/job.sh" native "$out" "$LLMP_QG_ARTIFACT" 4 40960 -- batch --cells 1,2,4 --ids "$LLMP_QG_IDS" ;;
  bands)
    export F1_RUNTIME_ENV="LLMP_DIAGNOSTIC_MLA_PREFILL=$2" name="${3:?NAME}"
    out="$LLMP_QG_DATA/$name"
    [[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
    exec "$f1/job.sh" native "$out" "$LLMP_QG_ARTIFACT" 1 40960 -- speed --depths "${4:-1024,2048,4096}" \
      --repeats 3 --warmup --gen 16 --ids "$LLMP_QG_IDS" ;;
  batch-llama)
    exec "$f1/job.sh" llama "$out" 4 40960 -- batch --cells 1,2,4 --ids "$LLMP_QG_IDS" ;;
  *) echo "unknown engine $engine" >&2; exit 2 ;;
esac
