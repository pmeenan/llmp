#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# vLLM v0.33.0 (llmp-vllm-reference:20261103) serving the BF16 or the ModelOpt NVFP4 checkpoint
# on loopback while bench.py drives it (README.md section 8): the C1 speed cell's reference.
# vLLM's completions API takes token-ID prompts and `return_tokens_as_token_ids`, so bench.py's
# `llmp` client speaks to it unchanged.
#
#   vllm_bench.sh bf16|nvfp4 OUT -- BENCH_ARGS...   (F2_VLLM_SEQS, F2_VLLM_BATCH_ARGS: see the end)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
kind="${1:?bf16|nvfp4}" out="${2:?OUT}"; shift 2; [[ "$1" == -- ]] && shift
case "$kind" in
  bf16) ckpt=ornith-ai/Ornith-1.5-35B-A3B@10fbf86fed7ecee4a061f8b499a618f46001cac1 util=0.75 ;;
  nvfp4) ckpt=ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9cc47fa1986a7a1a4e9a80f7f118b03aa util=0.5 ;;
  *) exit 2 ;;
esac
image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['vllm']['image_id'])" "$ref/images/images.json")
port=18930 name="llmp-f2-vllm-$kind-$$"
mkdir -m 700 -p "$out"
LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
export LLMP_MEM_BEFORE_KB
trap 'sudo -n docker logs "$name" > "$out/vllm-server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
  -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
  -v "/mnt/llm/checkpoints/hf/$ckpt:/ckpt:ro" "$image" \
  vllm serve /ckpt --served-model-name ornith --host 127.0.0.1 --port "$port" --max-model-len 16384 \
  --gpu-memory-utilization "$util" --max-num-seqs "${F2_VLLM_SEQS:-1}" --no-enable-prefix-caching \
  --generation-config vllm --kv-cache-dtype bfloat16 --limit-mm-per-prompt '{"image":0,"video":0}'
for _ in $(seq 240); do
  curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
  [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { echo "vLLM exited" >&2; exit 1; }
  sleep 5
done
python3 "$here/bench.py" "$@" --model ornith --api llmp --base "http://127.0.0.1:$port" --out "$out/bench.json"
# F2_VLLM_SEQS and F2_VLLM_BATCH_ARGS (NV4P-ORN): a second bench.py run on the same server, e.g. the C1/C2/C4 batch cells.
if [[ -n "${F2_VLLM_BATCH_ARGS:-}" ]]; then
  # shellcheck disable=SC2086
  python3 "$here/bench.py" $F2_VLLM_BATCH_ARGS --model ornith --api llmp --base "http://127.0.0.1:$port" --out "$out/bench-batch.json"
fi
