#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llama.cpp's solo greedy tokens (and top-5 log probabilities) of the twelve batch prompts, for the
# C12 diagnostic (README.md section 6): llama-server, one slot, each prompt alone, 64 tokens.
#
#   llama_solo.sh NAME   -> $LLMP_QG_DATA/NAME/solo.json
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
out="$LLMP_QG_DATA/${1:?NAME}" port=18931
mkdir -p "$out"
"$f1/run.sh" server "$out/srv" "$port" -m "/model/$LLMP_QG_MODEL_FILE" -ngl 999 -fa on -ctk f16 -ctv f16 \
  -c 4096 -np 1 &
server=$!
trap 'sudo -n docker rm -f "$LLMP_QG_PREFIX-srv" > /dev/null 2>&1 || true; wait $server || true' EXIT
for _ in $(seq 600); do
  curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
  kill -0 $server 2> /dev/null || { echo "server exited" >&2; exit 1; }
  sleep 1
done
python3 -I -B - "$f1" "http://127.0.0.1:$port" "$LLMP_QG_DATA/ids2/ids.i32" "$out/solo.json" << 'PY'
import json, sys
sys.path.insert(0, sys.argv[1])
import bench
ids = bench.read_ids(__import__("pathlib").Path(sys.argv[3]))
rows = []
for i in range(12):
    prompt = ids[i * bench.STRIDE:i * bench.STRIDE + 1024]
    reply = bench.post(sys.argv[2], "/completion", {"prompt": prompt, "n_predict": 64, "temperature": 0,
                                                    "top_k": 1, "cache_prompt": False, "n_probs": 5,
                                                    "return_tokens": True})
    steps = [[(t["id"], round(t["logprob"], 4)) for t in s["top_logprobs"]]
             for s in reply["completion_probabilities"]]
    rows.append({"prompt": i, "tokens": reply["tokens"], "top5": steps})
json.dump(rows, open(sys.argv[4], "w"))
print("llama solo tokens for 12 prompts")
PY
