#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-C6's same-day gate (prereg.json) for one of F17's keys on a Spark, under
# `spark-job --gpu`: REPEATS rounds, each a native arm (RT, Q35-C4's run.sh
# batch: C1/C2/C4) and the key's reference arm (vLLM: F17's speed.sh
# reference batch; ExLlamaV3: exl3_speed.py at concurrency 1, 2 and 4), the
# arm order alternating by round. Each arm drops its files from the page cache
# first (run.sh / speed.sh). Results: $OUT/<key>-<arm>-<round>.json.
#
#   RT=.../llmp-runtime gate.sh KEY OUT [REPEATS]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
key="${1:?KEY}" out="${2:?OUT}" repeats="${3:-3}"
: "${RT:?RT}"
source "$exp/m35-f17-qwen35/keys.sh" "$key"
ids="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}/ids/ids.i32"
mkdir -p "$out"
native() {
  RT="$RT" bash "$exp/m35-q35c4/run.sh" batch "$key" 1,2,4 "q35c6-$key-native-$1"
  cp "$HOME/.local/share/llmp/q35c4/out/q35c6-$key-native-$1/bench.json" "$out/$key-native-$1.json"
  rm -rf "$HOME/.local/share/llmp/q35c4/out/q35c6-$key-native-$1"
}
reference() {
  local o="$out/$key-ref-$1.d"; rm -rf "$o"
  if [[ "$engine" == exl3 ]]; then
    for c in 1 2 4; do
      bash "$exp/m35-f17-qwen35/speed.sh" reference "$key" "$o/c$c" -- --depth 1024 --gen 128 --repeats 3 --concurrency "$c"
    done
    python3 - "$o" "$out/$key-ref-$1.json" << 'EOF'
import json, sys, pathlib, statistics
o = pathlib.Path(sys.argv[1])
cells = []
for c in (1, 2, 4):
    d = json.loads((o / f"c{c}" / "exl3-speed.json").read_text())
    cells.append({"cell": c, "decode_tok_s": statistics.median(x["decode_tok_s"] for x in d["result"]), "raw": d})
pathlib.Path(sys.argv[2]).write_text(json.dumps({"result": {"cells": cells}}))
EOF
  else
    bash "$exp/m35-f17-qwen35/speed.sh" reference "$key" "$o" -- batch --cells 1,2,4 --ids "$ids"
    cp "$o/bench.json" "$out/$key-ref-$1.json"
  fi
  rm -rf "$o"
}
for r in $(seq "$repeats"); do
  if (( r % 2 )); then native "$r"; reference "$r"; else reference "$r"; native "$r"; fi
done
python3 "$here/summarize.py" "$out" "$key"
