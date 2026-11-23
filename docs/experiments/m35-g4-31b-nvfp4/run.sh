#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
f1="$repo/docs/experiments/m35-qwen38-27b"
f5="$repo/docs/experiments/m35-glm-4-7-flash"
g431="$repo/docs/experiments/m35-g4-31"
d2f1="$repo/docs/experiments/m35-d2f1-recon-prefill"

DATA="${G4NV31_DATA:-$HOME/.local/share/llmp/m35-g4-31b-nvfp4}"
STORE="$DATA/store"
Q="$DATA/q"
SP="$DATA/speed"
ART="${G4NV31_ART:-}"
export F1_PORT="${F1_PORT:-18973}"
CKPT_NAME="nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac"
CKPT_DIR="${G4NV31_CKPT_DIR:-/mnt/llm/checkpoints/hf/$CKPT_NAME}"
BF16="google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475"
BF16_DIR="/mnt/llm/checkpoints/hf/$BF16"
CORPUS="$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt"

CLI="${G4NV31_CLI:-$repo/build/spark-native/src/cli/llmp}"
RT="${G4NV31_RT:-$repo/build/spark-native/src/runtime/llmp-runtime}"

img() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$ref/images/images.json" "$1" "$2"; }

resolve_art() {
  if [[ -n "$ART" ]]; then return 0; fi
  ART="$(find "$STORE" -maxdepth 1 -mindepth 1 -type d ! -name '.*' -printf '%f\n' | head -n 1)"
  if [[ -z "$ART" ]]; then echo "no artifact found in $STORE" >&2; exit 2; fi
}

drop_store() {
  resolve_art
  find -H "$STORE/$ART" -type f -print0 | python3 -I -c "
import os, sys
for p in sys.stdin.buffer.read().split(b'\\0'):
    if p:
        fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
}

vllm_start() {
  VLLM_OUT="$1"
  VLLM_TAG="$2"
  local port="$3"; shift 3
  VLLM_NAME="llmp-g4nv31-vllm-$$"
  vllm_args=(--served-model-name g4nv31 --host 127.0.0.1 --port "$port" --kv-cache-dtype auto
    --no-enable-prefix-caching --generation-config vllm "$@")
  trap 'sudo -n docker logs "$VLLM_NAME" > "$VLLM_OUT/vllm-server-$VLLM_TAG.log" 2>&1 || true; sudo -n docker rm -f "$VLLM_NAME" > /dev/null 2>&1 || true' EXIT
  sudo -n docker run -d --name "$VLLM_NAME" --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
    -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -v "$VLLM_OUT:/out" -v "$ref:/llmp:ro" -v "$CKPT_DIR:/ckpt:ro" --entrypoint vllm "$(img "${VLLM_IMG:-vllm}" image_id)" \
    serve /ckpt "${vllm_args[@]}" > /dev/null
  local probe="import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port/v1/models',timeout=5).status == 200 else 1)"
  for _ in $(seq 240); do
    sudo -n docker exec "$VLLM_NAME" python3 -c "$probe" > /dev/null 2>&1 && return 0
    [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$VLLM_NAME")" == true ]] || { echo "vLLM exited" >&2; sudo -n docker logs "$VLLM_NAME" 2>&1 | tail -40 >&2; return 1; }
    sleep 5
  done
  echo "vLLM not ready in 20 min" >&2; return 1
}

mode="${1:?mode}"; shift
mkdir -m 700 -p "$DATA" "$Q" "$SP" "$DATA/ids"

case "$mode" in
  smoke)
    resolve_art
    rm -rf "$DATA/smoke/run"
    python3 "$f1/native.py" serve --runtime "$RT" --store "$STORE" --artifact "$ART" \
      --out "$DATA/smoke/run" --slots 1 --context 4096 --chunk 0 --alias g4nv31 -- \
      python3 -I -B -c '
import json, os, sys, urllib.request
body = {"model": "g4nv31", "max_tokens": 64, "temperature": 0,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]}
req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
reply = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=1800).read())
print(json.dumps(reply["choices"][0]), reply.get("usage"))
assert "Paris" in reply["choices"][0]["message"]["content"], reply
'
    rm -rf "$DATA/smoke/run/data"
    ;;

  prompts)
    resolve_art
    python3 "$f1/native.py" serve --runtime "$RT" --store "$STORE" --artifact "$ART" \
      --out "$DATA/ids/run" --slots 1 --context 32768 --chunk 0 --alias g4nv31 -- \
      python3 "$d2f1/tokenize_ids.py" --corpus "$CORPUS" --chars 100000 --out "$DATA/ids/ids.i32"
    rm -rf "$DATA/ids/run/data"
    cp "$HOME/.local/share/llmp/m35-f16/prompts/prompts-short.json" "$Q/prompts-short.json"
    python3 -I -c "
import array, json, sys
ids = array.array('i'); ids.frombytes(open(sys.argv[1], 'rb').read())
docs = [{'id': f'corpus-{o}', 'ids': [2] + list(ids[o:o+1023])} for o in (2048, 6144, 10240, 14336)]
assert all(len(d['ids']) == 1024 for d in docs), len(ids)
json.dump({'format': 'llmp-logit-prompts/1', 'source': 'm3-reference-corpus.txt, llmp-runtime Gemma 4 tokenizer, <bos> + 1023 IDs', 'documents': docs}, open(sys.argv[2], 'w'))
" "$DATA/ids/ids.i32" "$Q/prompts-short-docs.json"
    hf_image="$(img hf image_id)"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --shm-size 8g \
      -v "$Q:/out" -v "$g431:/exp:ro" -v "$BF16_DIR:/ckpt:ro" "$hf_image" \
      python3 -I -B /exp/turn_prompts.py --tokenizer /ckpt --short /out/prompts-short.json \
      --docs /out/prompts-short-docs.json --out /out/prompts-short-turn.json
    sha256sum "$DATA/ids/ids.i32" "$Q/prompts-short-turn.json"
    ;;

  truth)
    attn="${1:?sdpa|eager}"
    hf_image="$(img hf image_id)"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
      -v "$Q:/out" -v "$ref:/llmp:ro" -v "$BF16_DIR:/ckpt:ro" "$hf_image" \
      python3 -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-short-turn.json \
      --dtype bfloat16 --attn "$attn" --checkpoint "$BF16" \
      --image "llmp-hf-reference:20261103@$hf_image" --out "/out/truth-$attn-turn.jsonl"
    python3 -I -B "$g431/turn_rows.py" --prompts "$Q/prompts-short-turn.json" "$Q/truth-$attn-turn.jsonl"
    sha256sum "$Q/truth-$attn-turn-text.jsonl"
    ;;

  vllm-ref)
    batched="${1:?BATCHED}"
    port=18974
    vllm_start "$Q" "b$batched" "$port" --max-model-len 4096 --gpu-memory-utilization 0.7 \
      --max-num-seqs 1 --max-logprobs 20 --logprobs-mode raw_logprobs \
      --max-num-batched-tokens "$batched" --enforce-eager
    sudo -n docker exec "$VLLM_NAME" python3 -I -B /llmp/logits.py openai --base "http://127.0.0.1:$port" \
      --model g4nv31 --prompts /out/prompts-short-turn.json --top-k 20 --engine vllm \
      --engine-pin "$(img "${VLLM_IMG:-vllm}" source_pin)" --checkpoint "$CKPT_NAME" \
      --image "$(img "${VLLM_IMG:-vllm}" image_id)" --server-args "vllm serve /ckpt ${vllm_args[*]}" \
      --out "/out/vllm-b$batched-turn.jsonl"
    python3 -I -B "$g431/turn_rows.py" --prompts "$Q/prompts-short-turn.json" "$Q/vllm-b$batched-turn.jsonl"
    sha256sum "$Q/vllm-b$batched-turn-text.jsonl"
    ;;

  bounds)
    python3 -I -B "$g431/truth_spread_bounds.py" --logits "$ref" \
      --truth "$Q/truth-sdpa-turn-text.jsonl" --eager "$Q/truth-eager-turn-text.jsonl" \
      --out "$here/bounds-nvfp4-truthspread-turn-text.json" --label "turn-text" \
      "$Q/vllm-b2560-turn-text.jsonl" "$Q/vllm-b3072-turn-text.jsonl" "$Q/vllm-b4096-turn-text.jsonl"
    sha256sum "$here/bounds-nvfp4-truthspread-turn-text.json"
    ;;

  native-q)
    resolve_art
    chunk="${1:?CHUNK}"
    rm -rf "$Q/native-n$chunk-turn-run" "$Q/native-n$chunk-turn.jsonl"
    python3 "$f1/native.py" serve --runtime "$RT" --store "$STORE" --artifact "$ART" \
      --out "$Q/native-n$chunk-turn-run" --slots 1 --context 4096 --chunk "$chunk" --alias g4nv31 -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$Q/prompts-short-turn.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$RT" | cut -c1-64)" \
      --checkpoint "$CKPT_NAME" --out "$Q/native-n$chunk-turn.jsonl"
    rm -rf "$Q/native-n$chunk-turn-run/data"
    python3 -I -B "$g431/turn_rows.py" --prompts "$Q/prompts-short-turn.json" "$Q/native-n$chunk-turn.jsonl"
    sha256sum "$Q/native-n$chunk-turn-text.jsonl"
    python3 -I -B "$ref/logits.py" compare --candidate "$Q/native-n$chunk-turn-text.jsonl" \
      --reference "$Q/truth-sdpa-turn-text.jsonl" --bounds "$here/bounds-nvfp4-truthspread-turn-text.json" \
      --report "$Q/tcompare-n$chunk-truth.json"
    for b in 2560 3072 4096; do
      echo "--- native n$chunk vs vllm b$b ---"
      python3 -I -B "$ref/logits.py" compare --candidate "$Q/native-n$chunk-turn-text.jsonl" \
        --reference "$Q/vllm-b$b-turn-text.jsonl" --bounds "$here/bounds-nvfp4-truthspread-turn-text.json" \
        --report "$Q/compare-n$chunk-vllm-b$b.json" || true
    done
    ;;

  contamination)
    resolve_art
    rm -rf "$Q/contamination"
    mkdir -p "$Q/contamination"
    python3 "$f1/native.py" serve --runtime "$RT" --store "$STORE" --artifact "$ART" \
      --out "$Q/contamination/run" --slots 4 --context 4096 --chunk 4096 --alias g4nv31 -- \
      bash -c 'exec python3 "$0" --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$f5/contamination.py" --ids "$DATA/ids/ids.i32" \
      --out "$Q/contamination/contamination.json"
    rm -rf "$Q/contamination/run/data"
    cat "$Q/contamination/contamination.json"
    ;;

  native-speed)
    resolve_art
    tag="${1:?TAG}"
    out="$SP/native-$tag"
    rm -rf "$out"; mkdir -p "$out"
    drop_store
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    python3 "$f1/native.py" serve --runtime "$RT" --store "$STORE" --artifact "$ART" \
      --out "$out/run-c1" --slots 1 --context 16384 --chunk 0 --alias g4nv31 -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" \
      speed --ids "$DATA/ids/ids.i32" --depths 8192 --gen 128 --repeats 3 --model g4nv31 --out "$out/speed-8k.json"
    rm -rf "$out/run-c1/data"
    drop_store
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    python3 "$f1/native.py" serve --runtime "$RT" --store "$STORE" --artifact "$ART" \
      --out "$out/run-batch" --slots 4 --context 16384 --chunk 0 --alias g4nv31 -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" \
      batch --ids "$DATA/ids/ids.i32" --cells 1,2,4 --prompt 1024 --gen 128 --repeats 3 --model g4nv31 --out "$out/batch.json"
    rm -rf "$out/run-batch/data"
    ;;

  vllm-speed)
    tag="${1:?TAG}"
    out="$SP/vllm-$tag"
    rm -rf "$out"; mkdir -p "$out"
    port=18975
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); export LLMP_MEM_BEFORE_KB
    vllm_start "$out" "speed-$tag" "$port" --max-model-len 16384 --gpu-memory-utilization 0.65 --max-num-seqs 4 --max-num-batched-tokens 8192
    python3 "$f1/bench.py" speed --api llmp --base "http://127.0.0.1:$port" --ids "$DATA/ids/ids.i32" \
      --depths 8192 --gen 128 --repeats 3 --model g4nv31 --out "$out/speed-8k.json"
    python3 "$f1/bench.py" batch --api llmp --base "http://127.0.0.1:$port" --ids "$DATA/ids/ids.i32" \
      --cells 1,2,4 --prompt 1024 --gen 128 --repeats 3 --model g4nv31 --out "$out/batch.json"
    ;;

  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
