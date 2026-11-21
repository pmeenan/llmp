#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NORMW-4's Qwen-Image A/B: ImageGenerationGpu.PublishedCompositionMatchesFrozenPixels
# (1024x1024, 40 steps, the frozen pixel pin) on one build, ROUNDS rounds, arms old and new
# alternated (the order flipping each round; FLIP=1 starts with old), each arm's artifact files
# dropped from the page cache first. Per arm: googletest's XML (wall time, pass/fail) and the test's
# published_pixel_sha256 property. Run under `spark-job --gpu` (speed) or `--gpu-functional`
# (identity only: ROUNDS=1) from the worktree root.
#   image-speed.sh OUT OLD_STORE NEW_STORE [ROUNDS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:?OUT}" old="${2:?OLD_STORE}" new="${3:?NEW_STORE}" rounds="${4:-3}"
mkdir -p "$out"
ids=(1e75f4c7b0bb3f3d082869ce1f74a9676112a5c9e3ba398daa7bbb1f6903c1a9
     4c08e5f9c14960ea17f09177c34ce41827ff13d94cce3a864ec937f7a899c75a
     9489c58eb3ef258bc6845faede1a0cc95314941328000ed70a5203838c330305)
drop() {
  python3 -I - "$@" << 'EOF2'
import os, sys
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
EOF2
}
arm() {  # ARM ROUND
  local a=$1 r=$2 store=$old; [[ $a == new ]] && store=$new
  for id in "${ids[@]}"; do drop "$store/$id"; done
  grep -E '^(MemFree|Cached):' /proc/meminfo > "$out/$a-$r.meminfo.txt"
  # The ctest entry (unit.ImageGenerationGpu) runs the whole suite, so run the one test's binary
  # directly with ctest's environment; googletest's XML carries time and the pixel property.
  local d="$PWD/build/spark-native/tests/unit"
  ( cd "$d" && LLMP_TEST_SCRATCH="$d/scratch" LLMP_TEST_DATA="$d/data" LLMP_TEST_SUITE_RUN=1 \
    LLMP_IMAGE_IMPORT_STORE="$store" LLMP_IMAGE_GENERATION_STORE="$store" \
    ./image_generation_gpu_test --gtest_filter=ImageGenerationGpu.PublishedCompositionMatchesFrozenPixels \
      --gtest_output="xml:$OLDPWD/$out/$a-$r.xml" ) 2>&1 | tee "$out/$a-$r.log" | tail -5 || true
}
for r in $(seq "$rounds"); do
  if (( (r + ${FLIP:-0}) % 2 )); then arm new "$r"; arm old "$r"; else arm old "$r"; arm new "$r"; fi
done
python3 -I - "$out" << 'EOF3'
import glob, re, sys, xml.etree.ElementTree as ET
out = sys.argv[1]
for f in sorted(glob.glob(out + '/*.xml')):
    for tc in ET.parse(f).getroot().iter('testcase'):
        props = {p.get('name'): p.get('value') for p in tc.iter('property')}
        fail = tc.find('failure') is not None
        print(f.split('/')[-1], tc.get('time'), 'FAIL' if fail else 'ok', props.get('published_pixel_sha256', ''))
EOF3
