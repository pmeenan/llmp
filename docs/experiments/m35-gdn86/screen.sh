#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GDN86 operator screens on sm_86: 3 invocations of each bench arm over 64..8,192 rows.
# Run under hostlock shared; OUT (default $PWD) receives <name>.<n>.jsonl; summarize with agg.py OUT.
B=${BENCH_DIR:?BENCH_DIR (build/native/benchmarks)}
S=${1:-$PWD}
T="64 256 512 1024 2048 4096 8192"
run() { name=$1; shift; for i in 1 2 3; do "$@" > $S/$name.$i.jsonl 2>$S/$name.$i.err || echo "FAIL $name $i"; done; }
run chunk_f32 $B/llmp_gdn_chunk_bench $T
run chunk_bf16 $B/llmp_gdn_chunk_bench --bf16 $T
run chunk_grouped $B/llmp_gdn_chunk_bench --grouped $T
run gate_f32 $B/llmp_gdn_chunk_bench --gate $T
run gate_bf16 $B/llmp_gdn_chunk_bench --gate --zbf16 $T
run gp_bf16 $B/llmp_gdn_gate_products_bench $T
run gp_f16 $B/llmp_gdn_gate_products_bench --f16 $T
