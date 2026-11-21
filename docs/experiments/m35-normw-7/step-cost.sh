#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NORMW-7's Qwen-Image per-step A/B: tools/image_bench.py, one 1x1 cell at SIZE, 4 and 20 denoiser
# steps a run (three passes: one cold, two warm), arms alternated per round (FLIP=1 starts with new);
# per-step cost = (warm 20-step wall - warm 4-step wall) / 16. Each arm is a models directory whose
# artifacts/ holds composition b237b421 and its components. Run under `spark-job --gpu`.
#   step-cost.sh OUT RUNTIME OLD_SHARE NEW_SHARE [ROUNDS] [SIZE]
# RT_OLD=PATH runs the old arm on another binary (a binary A/B: give both arms one share).
set -euo pipefail
out="${1:?OUT}" rt="${2:?RUNTIME}" old="${3:?OLD_SHARE}" new="${4:?NEW_SHARE}" rounds="${5:-3}"
size="${6:-512x512}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
mkdir -p "$out"
arm() {  # ARM ROUND
  local a=$1 r=$2 share=$old run=${RT_OLD:-$rt}; [[ $a == new ]] && share=$new run=$rt
  for steps in 4 20; do
    python3 -B "$root/tools/image_bench.py" run --runtime "$run" --share "$share" \
      --models-toml "$root/docs/experiments/m35-image-batching/models.toml" --model image \
      --cells 1x1 --size "$size" --steps "$steps" --repeats 2 --label "$a-r$r-s$steps" \
      --out "$out/$a-r$r-s$steps.json"
  done
}
for r in $(seq "$rounds"); do
  if (( (r + ${FLIP:-0}) % 2 )); then arm old "$r"; arm new "$r"; else arm new "$r"; arm old "$r"; fi
done
python3 -I - "$out" << 'PY'
import glob, json, sys
out = sys.argv[1]
rows = {}
for f in sorted(glob.glob(out + '/*-r*-s*.json')):
    rec = json.load(open(f))
    arm, r, s = rec['label'].split('-')
    warm = [p['wall_s'] for p in rec['cells'][0]['passes'][1:]]
    ok = all(p['ok'] for p in rec['cells'][0]['passes'])
    pngs = sorted({h for p in rec['cells'][0]['passes'] for q in p['requests'] for h in q.get('pngs', [])})
    rows.setdefault((arm, r), {})[s] = (min(warm), ok, pngs)
for (arm, r), v in sorted(rows.items()):
    if 's4' in v and 's20' in v:
        step = (v['s20'][0] - v['s4'][0]) / 16
        print(f"{arm} {r}: 4 steps {v['s4'][0]:.3f} s, 20 steps {v['s20'][0]:.3f} s, "
              f"per step {1000 * step:.1f} ms, ok {v['s4'][1] and v['s20'][1]}, png20 {v['s20'][2]}")
PY
