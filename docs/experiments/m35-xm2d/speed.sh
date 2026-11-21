#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# XM2d end-to-end prefill A/B (README.md, prereg.json): XM2's protocol (../m35-xm2/speed.sh, ../m35-xm2c/speed.sh) with
# this slice's prompt IDs. For one family, main's refbuild (MAIN, a runtime) and this tree's
# spark-native runtime alternately (ARMS, default main xm2d xm2d main main xm2d), each a fresh
# one-slot server after the artifact's page cache is dropped (RE-057), F1's bench.py speed over
# DEPTHS with 3 repeats a run.
#   speed.sh MAIN FAMILY DEPTHS OUT
# FAMILY: gptoss | qwen27 | gemma26 | gemma31 | llama70
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
main="${1:?MAIN}" family="${2:?FAMILY}" depths="${3:?DEPTHS}" out="${4:?OUT}"
data="$HOME/.local/share/llmp"
case "$family" in
  gptoss) art=86c33c0c49bdae66c9f9cfc1f689b03619176b6bf72858cc85c280597f6574dd ids=$data/m35-f4/ids2/ids.i32 ;;
  qwen27) art=8578e3358f71ab77b6e885242970cfc8e822cf7a1910e0959e02948adefb4a3b ids=$data/m35-f17/ids/ids.i32 ;;
  gemma26) art=8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8 ids=$data/m35-f16/ids2/ids.i32 ;;
  gemma31) art=d1d8b9d52f1b2b7cacbec2dabf9c0a7ccd874a22eb9db1d6a96af9e740b8e640 ids=$data/m35-f16/ids2/ids.i32 ;;
  llama70) art=75ad562e7cbd14ec089b8401e1c83b8f076accea76e42b7d9f49e9eef80f493a ids=$data/m35-xm2c/ids-llama70/ids.i32 ;;
  *) echo "unknown family $family" >&2; exit 2 ;;
esac
export LLMP_QG_STORE="$data/artifacts" LLMP_QG_ALIAS="$family" F1_CHUNK=0
new="$repo/build/spark-native/src/runtime/llmp-runtime"
i=0
for arm in ${ARMS:-main xm2d xm2d main main xm2d}; do
  i=$((i + 1))
  python3 "$here/../m35-f8-mistral-small-4/dropcache.py" "$LLMP_QG_STORE/$art" > /dev/null
  runtime="$main"; [[ "$arm" == xm2d ]] && runtime="$new"
  F1_RUNTIME="$runtime" "$here/../m35-qwen38-27b/job.sh" native "$out/$family-$i-$arm" "$art" 1 "${CTX:-12288}" \
    -- speed --depths "$depths" --repeats 3 --warmup --gen 16 --ids "$ids"
done
