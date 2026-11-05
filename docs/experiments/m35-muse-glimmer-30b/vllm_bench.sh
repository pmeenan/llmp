#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# vLLM v0.33.0 (llmp-vllm-reference:20261103) serving the ModelOpt NVFP4 checkpoint on
# loopback while F1's bench.py drives it (README.md section 9): the C1 speed cell's
# reference. vLLM's completions API takes token-ID prompts and `return_tokens_as_token_ids`,
# so bench.py's `llmp` client speaks to it unchanged. --kv-cache-dtype bfloat16 (auto follows
# a checkpoint's FP8 KV declaration).
#
#   vllm_bench.sh OUT -- BENCH_ARGS...
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
source "$here/env.sh"
ref="$repo/tools/reference"
out="${1:?OUT}"; shift; [[ "${1:-}" == -- ]] && shift
ckpt=nvidia/Muse-Glimmer-30B-NVFP4@47818374517751c48c55cde2621594926b1888b6
image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['vllm']['image_id'])" "$ref/images/images.json")
port=18940 name="llmp-f3-vllm-$$"
mkdir -m 700 -p "$out"
LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
export LLMP_MEM_BEFORE_KB
trap 'sudo -n docker logs "$name" > "$out/vllm-server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
  -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
  -v "/mnt/llm/checkpoints/hf/$ckpt:/ckpt:ro" "$image" \
  vllm serve /ckpt --served-model-name muse --host 127.0.0.1 --port "$port" --max-model-len 16384 \
  --gpu-memory-utilization 0.5 --max-num-seqs 1 --no-enable-prefix-caching \
  --generation-config vllm --kv-cache-dtype bfloat16 --limit-mm-per-prompt '{"image":0,"video":0}'
for _ in $(seq 110); do
  curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
  [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { echo "vLLM exited" >&2; exit 1; }
  sleep 5
done
python3 "$here/../m35-qwen38-27b/bench.py" "$@" --model muse --api llmp --base "http://127.0.0.1:$port" --out "$out/bench.json"
