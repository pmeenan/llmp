#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# FP8-PREFILL speed gate: 3 rotating rounds of (new, main, vLLM) on
# Qwen3.8-27B-FP8 (8K prefill + decode, then C1/C2/C4), run under
# `spark-job --gpu` on spark.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="${1:?OUT}"
main_rt="${2:?MAIN_RT}"
rounds="${3:-3}"

new_rt="$repo/build/spark-native/src/runtime/llmp-runtime"
store="${LLMP_F17_STORE:-$HOME/.local/share/llmp/artifacts}"
art="d79f7cffd301f8e54cdfa44f16bc9e1a03abd84e47abe5899c75bde4da96c744"
ids="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}/ids/ids.i32"
q27="$repo/docs/experiments/m35-qwen38-27b"

rm -rf "$out"
mkdir -p "$out"

drop_cache() {
  python3 -I - "$1" << 'EOF2'
import os, sys
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass
EOF2
}

run_native() {
  local rt="$1" arm_out="$2"
  rm -rf "$arm_out"
  drop_cache "$store/$art"
  LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) python3 "$q27/native.py" serve \
    --runtime "$rt" --store "$store" --artifact "$art" \
    --out "$arm_out" --slots 4 --context 40960 --chunk 0 --alias q38-27b-fp8 -- \
    bash -c 'python3 "$0" speed --depths 8192 --repeats 3 --warmup --ids "$1" --api llmp --base "$LLMP_BASE" --model "$2" --out "$3/bench-speed.json" && exec python3 "$0" batch --cells 1,2,4 --ids "$1" --api llmp --base "$LLMP_BASE" --model "$2" --out "$3/bench-batch.json"' \
    "$q27/bench.py" "$ids" q38-27b-fp8 "$arm_out"
}

for r in $(seq "$rounds"); do
  case $(( (r - 1) % 3 )) in
    0) order=(new main reference) ;;
    1) order=(main reference new) ;;
    2) order=(reference new main) ;;
  esac
  for arm in "${order[@]}"; do
    echo "=== round $r arm $arm ==="
    case "$arm" in
      new) run_native "$new_rt" "$out/q38-27b-fp8-new-$r" ;;
      main) run_native "$main_rt" "$out/q38-27b-fp8-main-$r" ;;
      reference) bash "$repo/docs/experiments/m35-f10a/speed.sh" reference q38-27b-fp8 "$out/q38-27b-fp8-reference-$r" ;;
    esac
  done
done

python3 - "$out" "$rounds" << 'PYEOF'
import json, pathlib, statistics, sys
out = pathlib.Path(sys.argv[1])
rounds = int(sys.argv[2])
cells = {}
for arm in ("new", "main", "reference"):
    for r in range(1, rounds + 1):
        d = out / f"q38-27b-fp8-{arm}-{r}"
        sp = json.loads((d / "bench-speed.json").read_text())
        sp = sp.get("result", sp)
        for row in sp:
            if row.get("depth") == 8192:
                cells.setdefault((arm, "prefill8k"), []).append(row["prefill_tok_s"])
                cells.setdefault((arm, "decode8k"), []).append(row["decode_tok_s"])
        ba = json.loads((d / "bench-batch.json").read_text())
        ba = ba.get("result", ba)
        for c in ba["cells"]:
            cells.setdefault((arm, f"c{c['cell']}"), []).append(c["decode_tok_s"])
summary = {}
for cell in ("prefill8k", "decode8k", "c1", "c2", "c4"):
    n, m, v = cells[("new", cell)], cells[("main", cell)], cells[("reference", cell)]
    nm, mm, vm = statistics.median(n), statistics.median(m), statistics.median(v)
    summary[cell] = {
        "new": [round(nm, 2), round(min(n), 2), round(max(n), 2), len(n)],
        "main": [round(mm, 2), round(min(m), 2), round(max(m), 2), len(m)],
        "vllm": [round(vm, 2), round(min(v), 2), round(max(v), 2), len(v)],
        "new_over_main": round(nm / mm, 4),
        "new_over_vllm": round(nm / vm, 4),
        "main_over_vllm": round(mm / vm, 4),
        "meets_0.909": (nm / vm) >= 0.909,
    }
print(json.dumps(summary, indent=2))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
PYEOF
