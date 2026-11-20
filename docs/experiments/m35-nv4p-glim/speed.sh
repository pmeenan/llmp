#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NV4P-GLIM's A/B on a Spark under `spark-job --gpu` (README.md): Muse Glimmer 30B NVFP4's new
# import (W8A8 ModelOpt FP8) against the old one (W8A16), the same llmp-runtime build and the same
# Glimmer harness (../m35-muse-glimmer-30b/gate.sh speed|batch: F1's job.sh and bench.py). REPEATS
# rounds, arms alternated (the order flips each round), page cache dropped for the artifact first.
#   8K prefill: bench.py speed --depths 8192 --repeats 3 (1 slot, context 40,960)
#   C1/C2/C4:   bench.py batch --cells 1,2,4 (12 slots, context 4,096, 1,024-ID prompts)
#
#   RT=runtime ART=artifact-id NEW_STORE=dir OLD_STORE=dir speed.sh OUT [REPEATS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../m35-muse-glimmer-30b/env.sh"
f1="$here/../m35-qwen38-27b"
out="${1:?OUT}" repeats="${2:-3}"
art="${ART:?ART}" ids="$LLMP_QG_DATA/ids2/ids.i32"
export F1_RUNTIME="${RT:?RT}"
mkdir -p "$out"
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
  local arm=$1 r=$2 store
  unset F1_EXTRA_TOML
  # newopt: the new import with the per-alias opt-out of the W8A8 declaration (a diagnostic arm).
  if [[ $arm == new ]]; then store="${NEW_STORE:?}"
  elif [[ $arm == newopt ]]; then store="${NEW_STORE:?}"; export F1_EXTRA_TOML='fp8_activation_encoding = "bf16"'
  else store="${OLD_STORE:?}"; fi
  export LLMP_QG_STORE="$store"
  drop "$store/$art"
  grep -E '^(MemFree|Cached):' /proc/meminfo > "$out/$arm-$r.meminfo.txt"
  local o mode
  for mode in "${modes[@]}"; do
    drop "$store/$art"; o="$out/$arm-$mode-$r.d"; rm -rf "$o"
    if [[ $mode == speed ]]; then "$f1/job.sh" native "$o" "$art" 1 40960 -- speed --depths 8192 --repeats 3 --ids "$ids"
    else "$f1/job.sh" native "$o" "$art" 12 4096 -- batch --cells 1,2,4 --ids "$ids"; fi
    cp "$o/bench.json" "$out/$arm-$mode-$r.json"; rm -rf "$o"
  done
}
arms=(${ARMS:-new old}) modes=(${MODES:-speed batch}) n=${#arms[@]}
for r in $(seq "$repeats"); do
  for i in $(seq 0 $((n - 1))); do arm "${arms[$(((i + r - 1) % n))]}" "$r"; done
done
python3 -I - "$out" << 'EOF3'
import json, pathlib, statistics, sys
out = pathlib.Path(sys.argv[1]); cells = {}
for f in sorted(out.glob("*-*-[0-9]*.json")):
    arm, mode, _ = f.stem.split("-")
    res = json.loads(f.read_text())["result"]
    a = cells.setdefault(arm, {})
    if mode == "speed":
        rows = [r for r in (res if isinstance(res, list) else res.get("rows", res.get("speed", []))) if r.get("depth") == 8192]
        warm = [r["prefill_tok_s"] for r in rows if r.get("repeat", 0) >= 1] or [r["prefill_tok_s"] for r in rows]
        a.setdefault("prefill", []).append(statistics.median(warm))
        dec = [r["decode_tok_s"] for r in rows if "decode_tok_s" in r and r.get("repeat", 0) >= 1]
        if dec:
            a.setdefault("decode8k", []).append(statistics.median(dec))
    else:
        for c in res["cells"]:
            a.setdefault(f"c{c['cell']}", []).append(c["decode_tok_s"])
row = {}
for arm, cs in cells.items():
    for cell, v in cs.items():
        row[f"{arm}_{cell}"] = {"median": round(statistics.median(v), 2), "min": round(min(v), 2), "max": round(max(v), 2), "n": len(v)}
for cell in ("prefill", "decode8k", "c1", "c2", "c4"):
    for a in ("new", "newopt"):
        if f"{a}_{cell}" in row and f"old_{cell}" in row:
            row[f"{cell}_{a}_over_old"] = round(row[f"{a}_{cell}"]["median"] / row[f"old_{cell}"]["median"], 3)
print(json.dumps(row, indent=1)); (out / "summary.json").write_text(json.dumps(row, indent=1))
EOF3
