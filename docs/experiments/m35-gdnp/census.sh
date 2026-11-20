#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GDNP's prefill censuses (a copy of ../m35-fp8p/run.sh) on a Spark (under `spark-job --gpu`): one long prefill of an F17 key
# (../m35-f17-qwen35/keys.sh), native under nsys or vLLM (the F17 image, eager: nsys drops
# graph-node kernels on the GB10) under the host's nsys, then prefill_census.py on the last of
# REPEATS sequential requests of DEPTH IDs. Raw output in $D (outside Git).
#
#   run.sh nsys-native KEY DEPTH [TAG]     native ($RT, default this tree's spark-native)
#   run.sh nsys-vllm KEY DEPTH             vLLM
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; fp8p="$here/../m35-fp8p"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
f17="$exp/m35-f17-qwen35"
q4="$exp/m35-q35c4"
D="${D:-$HOME/.local/share/llmp/gdnp}"
store="$HOME/.local/share/llmp/artifacts"
ids="$HOME/.local/share/llmp/m35-f17/ids"
RT="${RT:-$repo/build/spark-native/src/runtime/llmp-runtime}"
ref="$repo/tools/reference"
nsys_dir=/opt/nvidia/nsight-systems/2025.3.2
repeats="${REPEATS:-3}"
image() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]['image_id'])" \
  "$ref/images/images.json" "$1"; }
mode="${1:?mode}"; shift
key="${1:?KEY}"; source "$f17/keys.sh" "$key"; ckdir="$(ckpt_dir)"
drop() {
  python3 -I - "$store/$artifact" "$ckdir" << 'EOF2'
import os, sys
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
EOF2
}
census() { python3 "$fp8p/prefill_census.py" "$1/trace.nsys-rep" --top ${TOP:-80} --classes \
  'gemm=(?i)gemm|cutlass|tile_?kernel|matrix|mma|sm\d+_xmma|cublas|Kernel2|gemv' \
  'attention=(?i)flash|attn|fmha' 'gdn=(?i)gdn|chunk_|recurr|conv1d|causal_conv|fused_recurrent|gated_delta|l2norm|delta_rule|solve_tril|wy_|repeat' \
  'quant=(?i)quant|fp8|convert|cvt' > "$1/census.txt"; head -50 "$1/census.txt"; rm -f "$1/trace.nsys-rep"; }
case "$mode" in
  nsys-native)
    depth=$2 tag=${3:-}; drop
    out="$D/out/nsys-$key-native-$depth${tag:+-$tag}"; rm -rf "$out"; mkdir -p "$out"
    NSYS_REAL="$RT" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$q4/nsys_wrap.sh" --store "$store" --artifact "$artifact" \
      --out "$out/run" --slots 1 --context 32768 --chunk 0 --alias "$key" -- \
      python3 "$fp8p/prefill_client.py" --ids "$ids/ids.i32" --depth "$depth" --repeats "$repeats" --out "$out/client.json"
    rm -rf "$out/run"; census "$out" ;;
  nsys-vllm)
    depth=$2; drop
    out="$D/out/nsys-$key-vllm-$depth"; rm -rf "$out"; mkdir -p "$out"
    port=18772 name="llmp-gdnp-vllm-$$"
    trap 'sudo -n docker logs "$name" > "$out/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
      -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -v "$ckdir:/ckpt:ro" \
      -v "$nsys_dir:$nsys_dir:ro" -v "$out:/out" --entrypoint "$nsys_dir/target-linux-sbsa-armv8/nsys" \
      "$(image vllm)" profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o /out/trace \
      vllm serve /ckpt --served-model-name "$key" --host 127.0.0.1 --port "$port" \
      --max-model-len 32768 --gpu-memory-utilization "${F17_VLLM_UTIL:-0.5}" --max-num-seqs 4 \
      --no-enable-prefix-caching --generation-config vllm --kv-cache-dtype bfloat16 --enforce-eager \
      --limit-mm-per-prompt '{"image":0,"video":0}'
    for _ in $(seq 360); do
      curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
      [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name" 2> /dev/null)" == true ]] || { echo "vllm exited" >&2; exit 1; }
      sleep 5
    done
    LLMP_BASE="http://127.0.0.1:$port" LLMP_MODEL="$key" python3 "$fp8p/prefill_client.py" --ids "$ids/ids.i32" \
      --depth "$depth" --repeats "$repeats" --out "$out/client.json"
    sudo -n docker stop -t 180 "$name" > /dev/null
    for _ in $(seq 120); do [[ -f "$out/trace.nsys-rep" ]] && break; sleep 2; done
    nsys export --type sqlite --force-overwrite true --output "$out/trace.sqlite" "$out/trace.nsys-rep" > /dev/null
    census "$out" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
