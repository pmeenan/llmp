#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6a's gap profile (README "Where the remaining gap is"): nsys over
# llmp_fp4_activation_bench on the gpt-oss gate/up product at M 4,096 (two
# warm-ups and three samples, so five launches of each arm's kernels), the
# kernel summary as CSV; then an ncu pass over the three tile kernels for
# stall reasons and pipe utilization, which needs the GPU's performance
# counters (ERR_NVGPUCTRPERM otherwise). On a Spark under `spark-job --gpu`,
# after building the benchmark target; outputs go to $G6A_DATA/prof.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="${G6A_DATA:-$HOME/.local/share/llmp/m35-g6a}/prof"
bench="$repo/build/spark-native/benchmarks/llmp_fp4_activation_bench"
ncu="${NCU:-$(command -v ncu || echo /usr/local/cuda/bin/ncu)}"
mkdir -p "$out"
sha256sum "$bench"
nsys profile --force-overwrite true -o "$out/gate_up" --trace cuda \
  "$bench" --only gate_up --rows 4096 --samples 3 > "$out/bench.csv"
nsys stats --force-export true --report cuda_gpu_kern_sum --format csv "$out/gate_up.nsys-rep" \
  | grep -E '^Time|mul_mat_q|quantize_mmq|mm_ids_helper' | cut -c1-220
"$ncu" --kernel-name regex:mul_mat_q --launch-skip 0 --launch-count 6 \
  --section WarpStateStats --section ComputeWorkloadAnalysis --section Occupancy --csv \
  "$bench" --only gate_up --rows 4096 --samples 1 > "$out/ncu.csv" 2>&1
echo "ncu rc $?"
wc -l "$out/ncu.csv"
grep -m3 -E 'ERR_|==ERROR==' "$out/ncu.csv" || true
