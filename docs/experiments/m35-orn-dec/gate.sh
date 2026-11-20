#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# ORN-DEC's A/B (prereg.json) under `spark-job --gpu`: OLD and NEW runtimes, REPEATS rounds, arm
# order flipped each round, the artifact's page cache dropped before every server start.
#   OLD=runtime NEW=runtime gate.sh OUT [REPEATS]
# Per arm and round: NVFP4 batch C1/C2/C4 (12 slots, context 4,096), NVFP4 8K speed (1 slot,
# context 40,960, 3 repeats), Q4_K_M batch C1/C2/C4 (12 slots, context 4,096).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
f1="$here/../m35-qwen38-27b"
out="${1:?OUT}" repeats="${2:-3}"
nv=e50b517667484c1504604c8b2a452659b5389d75dca9a2f525b17d78b8d36bb1
q4=0c39b91bff172fa311a800b54e0829244e34bca8105facb3c9af9b5566233c2e
ids="${IDS:-$HOME/.local/share/llmp/m35-f17/ids/ids.i32}"
export LLMP_QG_ALIAS=ornith LLMP_QG_PREFIX=llmp-orndec F1_CHUNK=0
export LLMP_QG_STORE="${STORE:-$HOME/.local/share/llmp/artifacts}"
mkdir -p "$out"
drop() {
  python3 -I - "$LLMP_QG_STORE/$1" << 'EOF2'
import os, sys
for d, _, files in os.walk(sys.argv[1]):
    for f in files:
        try:
            fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
EOF2
}
run() {  # ARM ROUND NAME ARTIFACT SLOTS CONTEXT BENCH-ARGS...
  local arm=$1 r=$2 name=$3 art=$4 slots=$5 ctx=$6; shift 6
  local o="$out/$arm-$name-$r.d"
  rm -rf "$o"; drop "$art"
  F1_RUNTIME="$rt" "$f1/job.sh" native "$o" "$art" "$slots" "$ctx" -- "$@" --ids "$ids" \
    > "$out/$arm-$name-$r.log" 2>&1 || echo "$arm $name $r failed" >&2
  cp "$o/bench.json" "$out/$arm-$name-$r.json" 2> /dev/null || true
  grep -E '"cell"|"depth"' "$out/$arm-$name-$r.log" | cut -c1-200 | sed "s/^/$arm $name $r /" || true
  rm -rf "$o"
}
for r in $(seq "$repeats"); do
  arms=(old new); ((r % 2 == 0)) && arms=(new old)
  for arm in "${arms[@]}"; do
    if [[ $arm == old ]]; then rt="${OLD:?}"; else rt="${NEW:?}"; fi
    run "$arm" "$r" nvb "$nv" 12 4096 batch --cells 1,2,4
    run "$arm" "$r" nvs "$nv" 1 40960 speed --depths 8192 --repeats 3
    run "$arm" "$r" q4b "$q4" 12 4096 batch --cells 1,2,4
  done
done
python3 -I - "$out" << 'EOF3'
import json, pathlib, statistics, sys
out = pathlib.Path(sys.argv[1]); cells = {}
for f in sorted(out.glob("*-*-[0-9]*.json")):
    arm, name, _ = f.stem.split("-")
    res = json.loads(f.read_text())["result"]
    if name == "nvs":
        rows = [x for x in (res if isinstance(res, list) else res.get("rows", [])) if x.get("repeat", 0) >= 1]
        cells.setdefault(f"{arm}_nv_prefill8k", []).append(statistics.median(x["prefill_tok_s"] for x in rows))
        cells.setdefault(f"{arm}_nv_decode8k", []).append(statistics.median(x["decode_tok_s"] for x in rows))
    else:
        fmt = name[:2]
        for c in res["cells"]:
            cells.setdefault(f"{arm}_{fmt}_c{c['cell']}", []).append(c["decode_tok_s"])
            cells.setdefault(f"{arm}_{fmt}_c{c['cell']}_greedy_ok", []).append(c["greedy_ok"])
        cells.setdefault(f"{arm}_{fmt}_solo_tokens", []).append(res["solo_tokens"])
summary = {}
for key, v in cells.items():
    if key.endswith("_greedy_ok"):
        summary[key] = v
    elif key.endswith("_solo_tokens"):
        summary[key + "_rounds_equal"] = all(x == v[0] for x in v)
    else:
        summary[key] = {"median": round(statistics.median(v), 2), "min": round(min(v), 2),
                        "max": round(max(v), 2), "n": len(v)}
for key in list(summary):
    if key.startswith("new_") and isinstance(summary[key], dict):
        o = summary.get("old_" + key[4:])
        if o:
            summary["ratio_" + key[4:]] = round(summary[key]["median"] / o["median"], 3)
print(json.dumps(summary, indent=1)); (out / "summary.json").write_text(json.dumps(summary, indent=1))
EOF3
