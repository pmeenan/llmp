#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-DQ's quality re-gate (prereg.json) on a Spark; F17's gate.sh does each dump. Data in $O (outside Git).
#
#   regate.sh prompts                     prompts-fresh.json: twelve fresh 1,024-ID documents of F17's ids.i32
#   regate.sh truth                       truth-Qwen3.5-4B-fresh.jsonl (transformers BF16)
#   regate.sh native ARM RT CHUNK RUN     RT = llmp-runtime of ARM (main or new): $O/ARM-cCHUNK-rRUN.jsonl
#   regate.sh bounds                      bounds-main-spread.json from main's runs against the truth (refuses to overwrite)
#   regate.sh verdict                     every new run against the truth under those bounds, and the controls
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
f17="$here/../m35-f17-qwen35"
O="${Q35_O:-$HOME/.local/share/llmp/q35dq}"
key=q35-4b-nvfp4
mode="${1:?mode}"; shift
mkdir -p "$O"
case "$mode" in
  prompts)
    python3 -I -c "
import array, json, sys
ids = array.array('i'); ids.frombytes(open(sys.argv[1], 'rb').read())
docs = {f'fresh-{o}': list(ids[o:o + 1024]) for o in range(24576, 24576 + 12 * 1024, 1024)}
assert len(docs) == 12 and all(len(v) == 1024 for v in docs.values()), len(ids)
json.dump(docs, open(sys.argv[2], 'w'))" "$HOME/.local/share/llmp/m35-f17/ids/ids.i32" "$O/ids-fresh.json"
    python3 -I -B "$repo/tools/reference/logits.py" prompts --ids-json "$O/ids-fresh.json" --out "$O/prompts-fresh.json" \
      --source "m3-reference-corpus.txt Q-gate IDs (m35-f17 ids.i32), twelve 1,024-ID documents at offsets 24,576 + 1,024 k, no BOS"
    sha256sum "$O/prompts-fresh.json" ;;
  truth) bash "$f17/gate.sh" truth "$key" "$O" fresh ;;
  native)
    arm=$1 rt=$2 chunk=$3 run=$4
    w="$O/work-$arm-c$chunk-r$run"; rm -rf "$w"; mkdir -p "$w"; ln -s "$O/prompts-fresh.json" "$w/prompts-fresh.json"
    F17_RUNTIME="$rt" bash "$f17/gate.sh" native "$key" "$w" fresh "$chunk"
    suffix=""; [[ "$chunk" == 512 ]] || suffix="-c$chunk"
    mv "$w/native-$key-fresh$suffix.jsonl" "$O/$arm-c$chunk-r$run.jsonl"; rm -rf "$w"
    sha256sum "$O/$arm-c$chunk-r$run.jsonl" ;;
  bounds) python3 -I -B "$here/regate_bounds.py" bounds --logits "$repo/tools/reference" --truth "$O/truth-Qwen3.5-4B-fresh.jsonl" \
            --out "$here/bounds-main-spread.json" "$O"/main-c*-r*.jsonl ;;
  verdict) sha256sum "$here/bounds-main-spread.json"
           for c in 64 4; do python3 "$here/../m35-gdnp/same_dumps.py" "$O/new-c$c-r1.jsonl" "$O/main-c$c-r1.jsonl" || true; done
           python3 -I -B "$here/regate_bounds.py" verdict --logits "$repo/tools/reference" --truth "$O/truth-Qwen3.5-4B-fresh.jsonl" \
             --bounds "$here/bounds-main-spread.json" --report "$here/regate-result.json" "$O"/main-c*-r*.jsonl "$O"/new-c*-r*.jsonl ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
