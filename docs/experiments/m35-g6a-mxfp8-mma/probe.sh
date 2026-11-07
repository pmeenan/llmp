#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6a's instruction probe (probe.cu): builds it with the build tree's CUDA
# compiler (the SDK's nvcc) for sm_121a and runs it, on a Spark under
# `spark-job --gpu`. The binary goes to $G6A_DATA/probe (outside Git).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="${G6A_DATA:-$HOME/.local/share/llmp/m35-g6a}/probe"
nvcc="${NVCC:-$(sed -n 's/^set(CMAKE_CUDA_COMPILER "\(.*\)")$/\1/p' \
  "$repo"/build/spark-native/CMakeFiles/*/CMakeCUDACompiler.cmake | head -1)}"
mkdir -p "$out"
sha256sum "$here/probe.cu"
"$nvcc" --version | tail -2
"$nvcc" -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -o "$out/probe" "$here/probe.cu"
"$out/probe"
