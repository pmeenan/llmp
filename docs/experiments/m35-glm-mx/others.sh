#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GLM-MX's other-model cells (README.md, prereg.json `other_models`): the models patch 0026's
# whole-tile launch also reaches, native prefill at 8K and 32K (Mistral Small 4: 4,096 and 7,680, its
# artifact's range ends at 8,192), this tree against main's
# refbuild. Each engine at its production defaults (one slot, context 40,960 or the artifact's 8,192, the model's
# chunk), exact-ID prompts of the model's own tokenizer, a warm-up then 2 repeats a depth.
# Under `spark-job --gpu`; output in ~/.local/share/llmp/m35-glmmx/NAME (outside Git).
#
#   others.sh FAMILY NAME [RUNTIME]    FAMILY: mistral4 | gemma26 | gptoss | dsv4
#   others.sh ids-dsv4 RUNTIME         dsv4's prompt IDs (the M3 corpus through its tokenizer)
#
# MLA_PREFILL=ARM (absorbed | measured) and DEPTHS=LIST: Mistral Small 4's expanded-prefill bands
# (LLMP_DIAGNOSTIC_MLA_PREFILL), 3 repeats a depth.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
f1="$here/../m35-qwen38-27b"
d="$HOME/.local/share/llmp"
export LLMP_QG_DATA="${LLMP_QG_DATA:-$d/m35-glmmx}" LLMP_QG_STORE="$d/artifacts"
family="${1:?FAMILY}" context=40960 depths=8192,32768
case "$family" in
  mistral4) art=017caadcbf5c75b47c012fb2bec03438ce5bfa1855b46197766d27bcc8736689 ids="$d/m35-f8/ids1/ids.i32"
    context=8192 depths=4096,7680 ;;  # its artifact serves 512 to 8,192
  gemma26) art=8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8 ids="$d/m35-f16/ids2/ids.i32" ;;
  gptoss) art=86c33c0c49bdae66c9f9cfc1f689b03619176b6bf72858cc85c280597f6574dd ids="$d/m35-f4/ids2/ids.i32" ;;
  dsv4|ids-dsv4) art=a7d4b845e9e15dfe46b7c0f8461ab174c3df0f5e01a969d0d7f75927b44ec2bf ids="$LLMP_QG_DATA/ids-dsv4/ids.i32" ;;
  *) echo "unknown family $family" >&2; exit 2 ;;
esac
export LLMP_QG_ALIAS="$family"
if [[ "$family" == ids-dsv4 ]]; then
  [[ ! -e "$ids" ]] || exit 0
  exec python3 "$f1/native.py" serve --runtime "${2:?RUNTIME}" --store "$LLMP_QG_STORE" --artifact "$art" \
    --out "$LLMP_QG_DATA/ids-dsv4/serve" --slots 1 --context 16384 --chunk 0 --alias dsv4 -- \
    python3 "$here/../m35-mla-mha/ids.py" --corpus "$d/corpus/m3-reference-corpus.txt" --count 40000 \
    --out "$ids" --model dsv4
fi
name="${2:?NAME}" out="$LLMP_QG_DATA/$name"
[[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
[[ -z "${3:-}" ]] || export F1_RUNTIME="$3"
repeats=2
if [[ -n "${MLA_PREFILL:-}" ]]; then export F1_RUNTIME_ENV="LLMP_DIAGNOSTIC_MLA_PREFILL=$MLA_PREFILL"; repeats=3; fi
exec "$f1/job.sh" native "$out" "$art" 1 "$context" -- speed --depths "${DEPTHS:-$depths}" --repeats "$repeats" --warmup \
  --gen 16 --ids "$ids"
