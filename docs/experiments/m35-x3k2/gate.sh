#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# X3K2's same-day speed gate (prereg.json) for one EXL3 key on a Spark, under `spark-job --gpu`:
# REPEATS rounds of three arms, the order rotated by round: the candidate RT and main's MAIN
# (each: bench.py batch C1/C2/C4 after 1,024-ID prompts, 128 tokens, then bench.py speed at
# depth 8,192, C1, 3 repeats) and ExLlamaV3 v1.6.6 (exl3_speed.py at concurrency 1, 2, 4,
# depth 1,024, and concurrency 1 at depth 8,192; 128 tokens, median of 3 repeats a call). Each
# arm's artifact or checkpoint is dropped from the page cache first (RE-057). Results:
# $OUT/<key>-<arm>-<round>.json ({"cells": {"1","2","4","8k": decode tok/s}}); summary on stdout.
#
#   RT=.../llmp-runtime MAIN=.../llmp-runtime gate.sh KEY OUT [REPEATS]
#
# KEY: an F17 key (../m35-f17-qwen35/keys.sh), or g31-2 (Gemma 4 31B EXL3 2.0 bpw, mul1;
# artifact id in $HOME/.local/share/llmp/x3k2/g31-2/artifact.id, IDs from `run.sh g31-ids`).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/.."
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
key="${1:?KEY}" out="${2:?OUT}" repeats="${3:-3}"
: "${RT:?RT}" "${MAIN:?MAIN}"
store="$HOME/.local/share/llmp/artifacts"
if [[ "$key" == g31-2 ]]; then
  ckdir="$HOME/.local/share/llmp/models/turboderp/gemma-4-31b-it-exl3@37c1d76c"
  [[ -f "$ckdir/llmp-archive.json" ]] || ckdir=/mnt/llm/checkpoints/hf/turboderp/gemma-4-31b-it-exl3@37c1d76c7d1a43592f97078478948447e1f98cea
  artifact="$(cat "$HOME/.local/share/llmp/x3k2/g31-2/artifact.id")"
  ids="$HOME/.local/share/llmp/x3k2/g31-2/ids"
else
  source "$exp/m35-f17-qwen35/keys.sh" "$key"; ckdir="$(ckpt_dir)"
  ids="$HOME/.local/share/llmp/m35-f17/ids"
fi
image="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$ref/images/images.json")"
mkdir -p "$out"
drop() {
  python3 -I - "$@" << 'EOF'
import os, sys
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
EOF
  grep -E '^(MemFree|Cached):' /proc/meminfo | tr -s ' ' | paste -sd' '
}
native() {  # ARM RUNTIME ROUND
  local o="$out/$key-$1-$3.d"; rm -rf "$o"; mkdir -p "$o"
  for mode in batch speed; do
    drop "$store/$artifact"
    local args=(batch --cells 1,2,4 --prompt 1024 --gen 128)
    [[ $mode == speed ]] && args=(speed --depths 8192 --repeats 3 --warmup --gen 128)
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$2" --store "$store" --artifact "$artifact" \
      --out "$o/$mode" --slots 4 --context 12288 --chunk 0 --alias "$key" -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$exp/m35-qwen38-27b/bench.py" \
      "${args[@]}" --ids "$ids/ids.i32" --model "$key" --out "$o/$mode.json" > "$o/$mode.log" 2>&1
  done
  python3 - "$o" "$out/$key-$1-$3.json" << 'PY'
import json, sys, pathlib, statistics
o = pathlib.Path(sys.argv[1])
b = json.loads((o / "batch.json").read_text())["result"]["cells"]
s = json.loads((o / "speed.json").read_text())["result"]
cells = {str(c["cell"]): c["decode_tok_s"] for c in b}
cells["8k"] = statistics.median(r["decode_tok_s"] for r in s)
pathlib.Path(sys.argv[2]).write_text(json.dumps({"cells": cells, "raw_batch": b, "raw_speed": s}))
print(sys.argv[2], {k: round(v, 2) for k, v in cells.items()})
PY
  rm -rf "$o"
}
reference() {  # ROUND
  local o="$out/$key-ref-$1.d"; rm -rf "$o"; mkdir -p "$o"
  for cell in 1 2 4 8k; do
    drop "$ckdir"
    local depth=1024 conc=$cell
    [[ $cell == 8k ]] && depth=8192 conc=1
    mkdir -p "$o/c$cell"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$o/c$cell:/out" -v "$ids:/ids:ro" -v "$exp/m35-d2f2-moe-experts:/exp:ro" -v "$ckdir:/ckpt:ro" \
      "$image" python3 -I -B /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 --out /out/exl3-speed.json \
      --depth "$depth" --gen 128 --repeats 3 --concurrency "$conc" > "$o/c$cell.log" 2>&1
  done
  python3 - "$o" "$out/$key-ref-$1.json" << 'PY'
import json, sys, pathlib, statistics
o = pathlib.Path(sys.argv[1])
cells, raw = {}, {}
for c in ("1", "2", "4", "8k"):
    d = json.loads((o / f"c{c}" / "exl3-speed.json").read_text())
    cells[c] = statistics.median(x["decode_tok_s"] for x in d["result"])
    raw[c] = d
pathlib.Path(sys.argv[2]).write_text(json.dumps({"cells": cells, "raw": raw}))
print(sys.argv[2], {k: round(v, 2) for k, v in cells.items()})
PY
  rm -rf "$o"
}
arm() {  # NAME ROUND
  case "$1" in
    cand) native cand "$RT" "$2" ;;
    main) native main "$MAIN" "$2" ;;
    ref) reference "$2" ;;
  esac
}
orders=("cand main ref" "ref cand main" "main ref cand")
for r in $(seq "$repeats"); do
  for a in ${orders[$(( (r - 1) % 3 ))]}; do arm "$a" "$r"; done
done
python3 "$here/summarize.py" "$out" "$key"
