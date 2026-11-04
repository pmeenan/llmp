#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
#   vllm.sh [TAG [VLLM_ARGS...]]  dumps qg/vllm-{short,depth}TAG.jsonl
# Diagnostic (F4): vLLM v0.33.0 (pinned llmp-vllm-reference) scoring the same
# prompts on openai/gpt-oss-120b (the GGUF's source, MXFP4 safetensors; its
# YaRN honours rope_scaling.truncate: false), through logits.py's openai driver.
set -uo pipefail
tag="${1:-}"; shift || true; extra=("$@")
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ref="$here/../../../tools/reference"
qg=~/.local/share/llmp/m35-f4/qg
model=~/.local/share/llmp/models/openai/gpt-oss-120b@b5c939de
image=$(python3 -c "import json;print(json.load(open('$ref/images/images.json'))['vllm']['image_id'])")
pin=$(python3 -c "import json;print(json.load(open('$ref/images/images.json'))['vllm']['source_pin'])")
name=llmp-f4-vllm-$$
port=18741
args=(--served-model-name gptoss --host 127.0.0.1 --port $port --max-model-len 10240
  --gpu-memory-utilization 0.80 --max-num-seqs 1 --max-logprobs 20 --logprobs-mode raw_logprobs
  --no-enable-prefix-caching --generation-config vllm --enforce-eager "${extra[@]}")
sudo -n docker run -d --name $name --read-only --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network none --gpus all \
  --shm-size 8g -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
  -v $qg:/out -v $ref:/llmp:ro -v $model:/ckpt:ro "$image" vllm serve /ckpt "${args[@]}"
trap 'sudo -n docker logs $name > $qg/vllm-server$tag.log 2>&1; sudo -n docker rm -f $name >/dev/null 2>&1' EXIT
for i in $(seq 500); do
  sudo -n docker exec $name python3 -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status==200 else 1)" 2>/dev/null && break
  [ "$(sudo -n docker inspect -f '{{.State.Running}}' $name)" = true ] || { echo "vLLM exited"; exit 1; }
  sleep 1
done
for p in short depth; do
  sudo -n docker exec $name python3 -I -B /llmp/logits.py openai --base http://127.0.0.1:$port \
    --model gptoss --prompts /out/prompts-$p.json --top-k 20 --engine vllm --engine-pin "$pin" \
    --checkpoint openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a \
    --image "llmp-vllm-reference:20261103@$image" --server-args "vllm serve /ckpt ${args[*]}" \
    --out /out/vllm-$p$tag.jsonl || exit 1
  sha256sum $qg/vllm-$p$tag.jsonl
done
