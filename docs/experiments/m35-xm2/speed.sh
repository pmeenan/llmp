#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM2 end-to-end prefill A/B (README.md section 4, prereg.json): for one family, runs
# main's refbuild (MAIN, a runtime) and this tree's spark-native runtime alternately,
# A B B A, each a fresh one-slot server after the artifacts' page cache is dropped
# (RE-057), driven by F1's bench.py speed over DEPTHS with 3 repeats a run.
#   speed.sh MAIN FAMILY DEPTHS OUT
# CTX: the served context (default 12,288; Mistral Small 4 is capped at 8,192).
# FAMILY: gptoss | qwen27 | mistral4 | gemma26 | muse | llama70
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
main="${1:?MAIN}" family="${2:?FAMILY}" depths="${3:?DEPTHS}" out="${4:?OUT}"
data="$HOME/.local/share/llmp"
case "$family" in
  gptoss) art=86c33c0c49bdae66c9f9cfc1f689b03619176b6bf72858cc85c280597f6574dd ids=$data/m35-xm2/ids-gptoss/ids.i32 ;;
  qwen27) art=8578e3358f71ab77b6e885242970cfc8e822cf7a1910e0959e02948adefb4a3b ids=$data/m35-f17/ids/ids.i32 ;;
  mistral4) art=017caadcbf5c75b47c012fb2bec03438ce5bfa1855b46197766d27bcc8736689 ids=$data/m35-f8/ids1/ids.i32 ;;
  gemma26) art=8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8 ids=$data/m35-f16/ids2/ids.i32 ;;
  muse) art=c2a6a9a385b46e215b8bc56c3553913ee7ac860451728864389dc41643d626d5 ids=$data/m35-xm2/ids-muse/ids.i32 ;;
  llama70) art=75ad562e7cbd14ec089b8401e1c83b8f076accea76e42b7d9f49e9eef80f493a ids=$data/m35-xm2/ids-llama70nv4/ids.i32 ;;
  *) echo "unknown family $family" >&2; exit 2 ;;
esac
export LLMP_QG_STORE="$data/artifacts" LLMP_QG_ALIAS="$family" F1_CHUNK=0
xm2="$repo/build/spark-native/src/runtime/llmp-runtime"
i=0
for arm in ${ARMS:-main xm2 xm2 main}; do
  i=$((i + 1))
  python3 "$here/../m35-f8-mistral-small-4/dropcache.py" "$LLMP_QG_STORE/$art" > /dev/null
  runtime="$main"; [[ "$arm" == xm2 ]] && runtime="$xm2"
  F1_RUNTIME="$runtime" "$here/../m35-qwen38-27b/job.sh" native "$out/$family-$i-$arm" "$art" 1 "${CTX:-12288}" \
    -- speed --depths "$depths" --repeats 3 --warmup --gen 16 --ids "$ids"
done
