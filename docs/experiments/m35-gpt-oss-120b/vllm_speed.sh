#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
#   vllm_speed.sh NAME   the speed cell (8K and 32K, 3 repeats) of vLLM v0.33.0
#                        on openai/gpt-oss-120b's safetensors, into
#                        ~/.local/share/llmp/m35-f4/NAME/bench.json
# The comparator of the BF16 (safetensors) artifact's speed cell (README
# section 4): vLLM's own defaults for one sequence (CUDA graphs on, prefix
# caching off so each repeat prefills), driven by F1's bench.py inside the
# container through the OpenAI completions route with token-ID prompts.
set -euo pipefail
name="${1:?NAME}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ref="$here/../../../tools/reference"
data=~/.local/share/llmp/m35-f4
out="$data/$name"
model=~/.local/share/llmp/models/openai/gpt-oss-120b@b5c939de
image=$(python3 -c "import json;print(json.load(open('$ref/images/images.json'))['vllm']['image_id'])")
[[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
mkdir -m 700 -p "$out"
cname=llmp-f4-vllm-speed-$$
port=18742
args=(--served-model-name gptoss --host 127.0.0.1 --port $port --max-model-len 40960
  --gpu-memory-utilization 0.80 --max-num-seqs 1 --no-enable-prefix-caching
  --generation-config vllm)
echo "image $image"
sudo -n docker run -d --name $cname --read-only --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network none --gpus all \
  --shm-size 8g -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$out:/out" -v "$here/../m35-qwen38-27b:/f1:ro" -v "$data/ids2:/ids:ro" \
  -v "$model:/ckpt:ro" "$image" vllm serve /ckpt "${args[@]}" > /dev/null
trap 'sudo -n docker logs $cname > "$out/server.log" 2>&1; sudo -n docker rm -f $cname > /dev/null 2>&1' EXIT
for _ in $(seq 580); do
  sudo -n docker exec $cname python3 -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status==200 else 1)" 2> /dev/null && break
  [ "$(sudo -n docker inspect -f '{{.State.Running}}' $cname)" = true ] || { echo "vLLM exited" >&2; exit 1; }
  sleep 1
done
sudo -n docker exec $cname python3 -I -B /f1/bench.py speed --depths 8192,32768 --repeats 3 \
  --ids /ids/ids.i32 --model gptoss --api llmp --base "http://127.0.0.1:$port" --out /out/bench.json
