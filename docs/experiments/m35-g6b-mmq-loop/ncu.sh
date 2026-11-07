#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6b's counter profile (README section 1): Nsight Compute, as root (the
# GB10's performance counters need it; owner authorization 2026-11-06, for
# profiling only), over the MMQ tile kernel `mul_mat_q` of every arm of
# llmp_fp4_activation_bench at the given shapes and widths. --set full,
# clocks left alone (--clock-control none), caches flushed per pass. Each
# report is chowned back to the invoking user. On a Spark under
# `spark-job --gpu`, after building the benchmark target. Outputs go to
# $G6B_DATA/ncu/<tag>/.
#   ncu.sh <tag> <bench args...>     e.g. ncu.sh base --only gpt-oss-120b-gate_up --rows 4096
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
tag="$1"; shift
out="${G6B_DATA:-$HOME/.local/share/llmp/m35-g6b}/ncu/$tag"
bench="${BENCH:-$repo/build/spark-native/benchmarks/llmp_fp4_activation_bench}"
ncu="${NCU:-/usr/local/cuda/bin/ncu}"
mkdir -p "$out"
sha256sum "$bench"
"$ncu" --version | tail -1
for spec in "$@"; do
  # spec: name=<bench args separated by '+'>
  name="${spec%%=*}"; args="${spec#*=}"; args="${args//+/ }"
  echo "== $name: $args"
  # shellcheck disable=SC2086
  sudo -n "$ncu" --set full --clock-control none --kernel-name-base function \
    --kernel-name regex:'^mul_mat_q$' --force-overwrite -o "$out/$name" \
    "$bench" $args --samples 1 > "$out/$name.bench.txt" 2>&1
  echo "ncu rc $?"
  sudo -n chown "$(id -u):$(id -g)" "$out/$name.ncu-rep" "$out/$name.bench.txt" 2>/dev/null
  grep -m3 -E 'ERR_|==ERROR==' "$out/$name.bench.txt" || true
  "$ncu" --import "$out/$name.ncu-rep" --page details --csv --print-kernel-base demangled \
    > "$out/$name.details.csv"
  "$ncu" --import "$out/$name.ncu-rep" --page raw --csv --print-kernel-base demangled \
    > "$out/$name.raw.csv"
  wc -l "$out/$name.details.csv" "$out/$name.raw.csv"
done
