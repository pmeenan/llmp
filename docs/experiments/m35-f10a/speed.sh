#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F10a/F11c speed arms (F17's speed.sh, one session per arm: 8K prefill + decode after it, then C1/C2/C4), one engine a call, run under
# `spark-job --gpu` (the page cache dropped before the job):
#
#   speed.sh ENGINE KEY OUT          (ENGINE native|reference; bench modes speed then batch in one server session;
#                                     ExLlamaV3's generator runs 8K and C1/C2/C4 as separate processes)
#
# ENGINE native: llmp-runtime on the key's artifact (slots 4, context 40,960),
#   m35-qwen38-27b/job.sh's native arm; reference: the key's own engine
#   (keys.sh), llama-server (job.sh's llama arm), TensorFold's server
#   (`tensorfold serve`, no drafts, no prompt cache), vLLM's server (BF16 K/V,
#   no prefix cache) or ExLlamaV3's generator (m35-d2f2-moe-experts/exl3_speed.py,
#   which takes its own arguments). BENCH_ARGS go to m35-qwen38-27b/bench.py
#   (speed --depths 8192 / batch --cells 1,2,4), with --ids the corpus IDs.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
q27="$repo/docs/experiments/m35-qwen38-27b"
data="${LLMP_F17_DATA:-$HOME/.local/share/llmp/m35-f17}"
store="${LLMP_F17_STORE:-$HOME/.local/share/llmp/artifacts}"
arm="${1:?ENGINE}" key="${2:?KEY}" out="${3:?OUT}"; shift 3; [[ "${1:-}" == -- ]] && shift
ids_file="$data/ids/ids.i32"
nosolo=""
source "$here/keys.sh" "$key"
ckdir="$(ckpt_dir)"
mkdir -p "$(dirname "$out")"
# RE-057: a filled page cache stalls plan lowering in either arm; drop this
# arm's files (the artifact or the checkpoint) and record memory first.
grep -E '^(MemFree|Cached):' /proc/meminfo > "$out.meminfo-before.txt"
python3 -I - "$store/$artifact" "$ckdir" << 'EOF2'
import os, sys
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass
EOF2
image() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]))[sys.argv[2]];print(d[sys.argv[3]])" \
  "$ref/images/images.json" "$1" "$2"; }
serve_wait() {  # PORT NAME: until /v1/models answers, or the container stops
  for _ in $(seq 360); do
    curl -sf "http://127.0.0.1:$1/v1/models" > /dev/null && return 0
    [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$2" 2> /dev/null)" == true ]] || { echo "$2 exited" >&2; return 1; }
    sleep 5
  done
  return 1
}
case "$arm" in
  native)
    # m35-qwen38-27b/job.sh's native arm, on the shared store.
    LLMP_MEM_BEFORE_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) exec python3 "$q27/native.py" serve \
      --runtime "$repo/build/spark-native/src/runtime/llmp-runtime" --store "$store" --artifact "$artifact" \
      --out "$out" --slots 4 --context 40960 --chunk 0 --alias "$key" -- \
      bash -c 'python3 "$0" speed --depths 8192 --repeats 3 --warmup --ids "$1" --api llmp --base "$LLMP_BASE" --model "$2" --out "$3/bench-speed.json" && exec python3 "$0" batch --cells 1,2,4 --ids "$1" --api llmp --base "$LLMP_BASE" --model "$2" --out "$3/bench-batch.json"' "$q27/bench.py" "$ids_file" "$key" "$out" ;;
  reference) ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac
bench() {  # API BASE: speed then batch on the running server (TensorFold has no log probabilities: --no-solo)
  local extra=(); [[ "$engine" == tensorfold ]] && extra=(--no-solo)
  python3 "$q27/bench.py" speed --depths 8192 --repeats 3 --warmup --ids "$ids_file" --model "$key" --api "$1" --base "$2" --out "$out/bench-speed.json"
  python3 "$q27/bench.py" batch --cells 1,2,4 --ids "$ids_file" --model "$key" --api "$1" --base "$2" "${extra[@]}" --out "$out/bench-batch.json"
}
case "$engine" in
  llamacpp)
    # llama-server v0.6.0 (m35-qwen38-27b/run.sh's image), job.sh's flags: F16 K/V, flash attention.
    mkdir -p "$out"
    port=18753 name="llmp-f17-llama-$$"
    trap 'sudo -n docker logs "$name" > "$out/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --network host --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,size=256m --ulimit core=0 --device nvidia.com/gpu=all \
      --mount "type=bind,src=$ckdir,dst=/model,readonly" --entrypoint /app/llama-server \
      ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db \
      --host 127.0.0.1 --port "$port" -m "/model/$model_file" -ngl 999 -fa on -ctk f16 -ctv f16 \
      -c 40960 -np 4
    for _ in $(seq 300); do
      curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
      [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name" 2> /dev/null)" == true ]] || { echo "llama-server exited" >&2; exit 1; }
      sleep 1
    done
    bench llama "http://127.0.0.1:$port" ;;
  tensorfold)
    mkdir -p "$out"
    tf_tag=llmp-tensorfold:cb2ebf0-m35-reference port=18751 name="llmp-f17-tf-$$"
    trap 'sudo -n docker logs "$name" > "$out/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --network host --gpus all --shm-size 8g -e HOME=/tmp \
      -e PYTHONDONTWRITEBYTECODE=1 -v "$ckdir:/ckpt:ro" --entrypoint python3 "$tf_tag" \
      -m tensorfold serve /ckpt --host 127.0.0.1 --port "$port" --context 40960 --no-drafts \
      --prompt-cache-gib 0 --parallel 4
    serve_wait "$port" "$name"
    bench llmp "http://127.0.0.1:$port" ;;
  vllm)
    mkdir -p "$out"
    port=18752 name="llmp-f17-vllm-$$"
    trap 'sudo -n docker logs "$name" > "$out/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
      -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -v "$ckdir:/ckpt:ro" \
      "$(image vllm image_id)" vllm serve /ckpt --served-model-name "$key" --host 127.0.0.1 --port "$port" \
      --max-model-len 40960 --gpu-memory-utilization "${F17_VLLM_UTIL:-0.5}" --max-num-seqs 4 \
      --no-enable-prefix-caching --generation-config vllm --kv-cache-dtype bfloat16 \
      --limit-mm-per-prompt '{"image":0,"video":0}'
    serve_wait "$port" "$name"
    bench llmp "http://127.0.0.1:$port" ;;
  exl3)
    mkdir -p "$out"
    # exl3_speed.py (its first repeat is a warm-up): 8K prefill and decode, then 1,024-ID C1/C2/C4
    for cell in "8192 1" "1024 1" "1024 2" "1024 4"; do
      set -- $cell
      sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
        -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
        -v "$out:/out" -v "$data/ids:/ids:ro" -v "$repo/docs/experiments/m35-d2f2-moe-experts:/exp:ro" \
        -v "$ckdir:/ckpt:ro" "$(image exl3 image_id)" python3 -I -B /exp/exl3_speed.py --model /ckpt \
        --ids /ids/ids.i32 --out "/out/exl3-d$1-c$2.json" --depth "$1" --gen 128 --repeats 3 --concurrency "$2"
    done ;;
esac
