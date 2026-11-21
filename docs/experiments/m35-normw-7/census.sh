#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NORMW-7's per-kernel census: one image_bench 1x1 cell at SIZE (STEPS steps, one cold and one warm
# pass) under nsys (CUDA trace only), per arm, then `nsys stats cuda_gpu_kern_sum` as CSV.
#   census.sh OUT RUNTIME OLD_SHARE NEW_SHARE [SIZE] [STEPS]
# RT_OLD=PATH profiles the old arm on another binary.
set -euo pipefail
out="${1:?OUT}" rt="${2:?RUNTIME}" old="${3:?OLD_SHARE}" new="${4:?NEW_SHARE}"
size="${5:-512x512}" steps="${6:-10}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
for a in old new; do
  share=$old run=${RT_OLD:-$rt}; [[ $a == new ]] && share=$new run=$rt
  wrap="$out/rt-$a.sh"
  printf '#!/bin/bash\nexec /usr/local/bin/nsys profile -t cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none -f true -o %q %q "$@"\n' \
    "$out/$a" "$(readlink -f "$run")" > "$wrap"
  chmod +x "$wrap"
  python3 -B "$root/tools/image_bench.py" run --runtime "$wrap" --share "$share" \
    --models-toml "$root/docs/experiments/m35-image-batching/models.toml" --model image \
    --cells 1x1 --size "$size" --steps "$steps" --repeats 1 --label "$a" --out "$out/$a.json"
  /usr/local/bin/nsys stats -q -r cuda_gpu_kern_sum -f csv -o "$out/$a" "$out/$a.nsys-rep" > /dev/null
done
ls "$out"
