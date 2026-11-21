#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NORMW-4's quality gate when the frozen pixels differ: ImageGenerationGpu.OrdinaryServer-
# ConsumesInstalledSourceAndRequests with LLMP_IMAGE_SERVICE_UPSTREAM_QUALITY=1 exports the
# 1,024x1024, 40-step image (the test then fails only its frozen-pin assertion on a changed
# arm); compare_image.py judges each export against the diffusers reference (32 dB, 0.98 SSIM).
# Run under `spark-job --gpu-functional --mem PEAK` from the worktree root.
#   image-quality.sh OUT OLD_STORE NEW_STORE
set -uo pipefail
out="${1:?OUT}" old="${2:?OLD_STORE}" new="${3:?NEW_STORE}"
ref="$HOME/.local/share/llmp/references/qwen-image-2.1/native/ref1"
mkdir -p "$out"; out="$(cd "$out" && pwd)"
d="$PWD/build/spark-native/tests/unit"
for arm in old new; do
  store=$old; [[ $arm == new ]] && store=$new
  mkdir -p "$out/$arm"
  ( cd "$d" && LLMP_TEST_SCRATCH="$d/scratch" LLMP_TEST_DATA="$d/data" LLMP_TEST_SUITE_RUN=1 \
    LLMP_IMAGE_IMPORT_STORE="$store" LLMP_IMAGE_GENERATION_STORE="$store" \
    LLMP_IMAGE_SERVICE_UPSTREAM_QUALITY=1 LLMP_IMAGE_SCREEN_OUTPUT="$out/$arm" \
    ./image_generation_gpu_test --gtest_filter=ImageGenerationGpu.OrdinaryServerConsumesInstalledSourceAndRequests ) \
    > "$out/$arm.log" 2>&1
  echo "$arm test rc=$?"; tail -3 "$out/$arm.log"
  python3 -I docs/experiments/m35-component-numerics/compare_image.py "$out/$arm/image.rgba8" "$ref" | tee "$out/$arm.compare.json"
done
