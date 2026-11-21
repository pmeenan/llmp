#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# INK-1: the Inkling 2 Mini vLLM reference (quality dumps and speed), one mode a call,
# on a Spark under spark-job (docs/workflow-reference.md). The image is
# images.json's "vllm-ink" (the official vllm/vllm-openai:inkling-2-mini arm64 image).
#
#   ref.sh ids   OUT         tokenize the Q-gate corpus with the checkpoint's tokenizer (BOS first);
#                            writes prompts-short.json (1,024 IDs) and prompts-depth.json (9,216)
#   ref.sh dump  OUT PHASES [BATCHED [TAG]]
#                            teacher-forced vLLM dump of each phase (short,depth) from one server,
#                            reference-ink-PHASE[-TAG].jsonl; BATCHED is --max-num-batched-tokens
#                            (the geometry knob, default 8192)
#   ref.sh speed OUT [SPEC]  one vLLM server (no prefix cache, BF16 K/V, 4 seqs, 40,960 context),
#                            m35-qwen38-27b/bench.py speed (8K prefill) then batch (C1/C2/C4), 3
#                            repeats; SPEC=dspark adds the recipe's drafter
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
q27="$repo/docs/experiments/m35-qwen38-27b"
rev=ed40e7da625f594fc9c4990f5f66be24873c22d7
ckpt="thinkingmachines/Inkling-2-Mini@$rev"
staged="$HOME/.local/share/llmp/models/thinkingmachines/Inkling-2-Mini@${rev:0:8}"
ckdir="$([[ -f $staged/llmp-archive.json || -f $staged/manifest.json ]] && echo "$staged" || echo "/mnt/llm/checkpoints/hf/$ckpt")"
corpus="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"
image() {  # KEY: images.json's field; image_id falls back to the local image while the entry is "TBD"
  local v; v=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" \
    "$ref/images/images.json" vllm-ink "$1")
  if [[ "$v" == TBD ]]; then v=$(sudo -n docker image inspect -f '{{.Id}}' "$(image tag)"); fi
  echo "$v"
}
docker_common=(--rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" -e HOME=/tmp
  -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g)
mode="${1:?mode}" out="${2:?OUT}"; shift 2
mkdir -p "$out"
vllm_run() {  # NAME PORT -- vllm serve args...
  local name="$1" port="$2"; shift 3
  sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network "${LLMP_INK_NET:-none}" --gpus all --shm-size 8g \
    -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$out:/out" -v "$ref:/llmp:ro" -v "$ckdir:/ckpt:ro" "$(image image_id)" \
    vllm serve /ckpt --host 127.0.0.1 --port "$port" "$@"
  local probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
  for _ in $(seq 360); do
    sudo -n docker exec "$name" python3 -c "$probe" > /dev/null 2>&1 && return 0
    [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name")" == true ]] || { echo "vLLM exited" >&2; return 1; }
    sleep 5
  done
  return 1
}
case "$mode" in
  ids)
    sudo -n docker run -i "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" -v "$ckdir:/ckpt:ro" \
      -v "$corpus:/corpus.txt:ro" "$(image image_id)" python3 -I -B - << 'EOF2'
import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/ckpt")
text = open("/corpus.txt", encoding="utf-8").read()[:400000]
ids = tok(text, add_special_tokens=False)["input_ids"]
bos = tok.convert_tokens_to_ids("<|begin_of_text|>")
ids = [bos] + ids
for name, count in (("short", 1024), ("depth", 9216)):
    json.dump({name: ids[:count]}, open(f"/out/ids-{name}.json", "w"))
import struct
open("/out/ids.i32", "wb").write(struct.pack(f"<{len(ids)}i", *ids))
print("bos", bos, "ids", len(ids), "vocab", len(tok))
EOF2
    for p in short depth; do
      sudo -n docker run "${docker_common[@]}" -v "$out:/out" -v "$ref:/llmp:ro" "$(image image_id)" \
        python3 -I -B /llmp/logits.py prompts --ids-json "/out/ids-$p.json" --out "/out/prompts-$p.json" \
        --source "m3-reference-corpus.txt (first 400,000 characters), Inkling-2-Mini tokenizer (HF fast, no special-token insertion), <|begin_of_text|> first"
    done
    sha256sum "$out"/prompts-*.json ;;
  dump)
    phases="${1:?PHASES}" batched="${2:-8192}" tag="${3:-}"
    name="llmp-ink-vllm-$$" port=18741
    trap 'sudo -n docker logs "$name" > "$out/vllm-ink${tag:+-$tag}.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    args=(--served-model-name ink --max-model-len 10240 --gpu-memory-utilization "${INK_VLLM_UTIL:-0.6}"
      --max-num-seqs 1 --max-logprobs 20 --logprobs-mode raw_logprobs --no-enable-prefix-caching
      --generation-config vllm --kv-cache-dtype bfloat16 --max-num-batched-tokens "$batched"
      --limit-mm-per-prompt '{"image":0,"video":0}')
    vllm_run "$name" "$port" -- "${args[@]}"
    for phase in ${phases//,/ }; do
      dump="reference-ink-$phase${tag:+-$tag}.jsonl"
      sudo -n docker exec "$name" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
        --model ink --prompts "/out/prompts-$phase.json" --top-k 20 --engine vllm \
        --engine-pin "$(image source_pin)" --checkpoint "$ckpt" \
        --image "$(image tag)@$(image image_id)" \
        --server-args "vllm serve /ckpt ${args[*]}" --out "/out/$dump"
      sha256sum "$out/$dump"
    done ;;
  speed)
    spec="${1:-}"
    name="llmp-ink-vllm-$$" port=18752
    trap 'sudo -n docker logs "$name" > "$out/server${spec:+-$spec}.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    args=(--served-model-name ink --max-model-len 40960 --gpu-memory-utilization "${INK_VLLM_UTIL:-0.5}"
      --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm --kv-cache-dtype bfloat16
      --limit-mm-per-prompt '{"image":0,"video":0}')
    [[ "$spec" == dspark ]] && args+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
    LLMP_INK_NET=host vllm_run "$name" "$port" -- "${args[@]}"
    nosolo=(); [[ "$spec" == dspark ]] && nosolo=(--no-solo)  # no log probabilities beside a drafter
    for m in "speed --depths 8192" "batch --cells 1,2,4"; do
      python3 "$q27/bench.py" $m --repeats 3 --warmup "${nosolo[@]}" --ids "${INK_IDS:-$HOME/.local/share/llmp/m35-ink/q/ids.i32}" --model ink --api llmp \
        --base "http://127.0.0.1:$port" --out "$out/bench-${m%% *}${spec:+-$spec}.json"
    done ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
