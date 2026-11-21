#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35PF's 8K prefill censuses on a Spark (under `spark-job --gpu`): REPEATS sequential
# prefills of DEPTH distinct corpus IDs (../m35-fp8p/prefill_client.py) of an F17 key
# (../m35-f17-qwen35/keys.sh), the engine under the host's nsys, then census.py on the
# last prefill (segments split at idle gaps). Raw output in $D (outside Git).
#
#   census.sh native KEY DEPTH [TAG]   native ($RT, default this tree's spark-native)
#   census.sh llama KEY DEPTH          llama-server (F17's image and flags)
#   census.sh tf KEY DEPTH             TensorFold (F17's image and flags)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
fp8p="$exp/m35-fp8p" q4="$exp/m35-q35c4"
D="${D:-$HOME/.local/share/llmp/q35pf}"
store="$HOME/.local/share/llmp/artifacts"
ids="$HOME/.local/share/llmp/m35-f17/ids"
RT="${RT:-$repo/build/spark-native/src/runtime/llmp-runtime}"
nsys_dir=/opt/nvidia/nsight-systems/2025.3.2
repeats="${REPEATS:-3}"
mode="${1:?mode}" key="${2:?KEY}" depth="${3:?DEPTH}" tag="${4:-}"
source "$exp/m35-f17-qwen35/keys.sh" "$key"; ckdir="$(ckpt_dir)"
out="$D/out/nsys-$key-$mode-$depth${tag:+-$tag}"; rm -rf "$out"; mkdir -p "$out"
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
census() {
  [[ -f "$out/trace.sqlite" ]] || nsys export --type sqlite --force-overwrite true --output "$out/trace.sqlite" "$out/trace.nsys-rep" > /dev/null
  python3 "$here/census.py" "$out/trace.nsys-rep" --gap-ms "${GAP_MS:-40}" --top "${TOP:-80}" --classes \
    'gemm=(?i)gemm|cutlass|tile_?kernel|matrix|mma|mmq|mul_mat|qmm|xmma|cublas|Kernel2|gemv|prefill_kernel|expert' \
    'attention=(?i)flash|attn|fmha' \
    'gdn=(?i)gdn|chunk|recurr|conv1d|ssm_conv|causal_conv|gated_delta|l2norm|delta|solve_tril|wy_|repeat' \
    'quant=(?i)quant|fp8|convert|cvt' 'norm=(?i)norm' > "$out/census.txt"
  head -60 "$out/census.txt"; rm -f "$out/trace.nsys-rep" "$out/trace.sqlite"
}
client() { LLMP_BASE="http://127.0.0.1:$1" LLMP_MODEL="$key" python3 "$fp8p/prefill_client.py" \
  --ids "$ids/ids.i32" --depth "$depth" --repeats "$repeats" --out "$out/client.json"; cat "$out/client.json"; echo; }
docker_wait() {  # PORT NAME URLPATH
  for _ in $(seq 360); do
    curl -sf "http://127.0.0.1:$1$3" > /dev/null && return 0
    [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$2" 2> /dev/null)" == true ]] || { echo "$2 exited" >&2; return 1; }
    sleep 2
  done
  return 1
}
docker_end() {  # NAME
  sudo -n docker stop -t 180 "$1" > /dev/null
  for _ in $(seq 120); do [[ -f "$out/trace.nsys-rep" ]] && break; sleep 2; done
}
case "$mode" in
  native)
    NSYS_REAL="$RT" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$q4/nsys_wrap.sh" --store "$store" --artifact "$artifact" \
      --out "$out/run" --slots 1 --context 32768 --chunk 0 --alias "$key" -- \
      python3 "$fp8p/prefill_client.py" --ids "$ids/ids.i32" --depth "$depth" --repeats "$repeats" --out "$out/client.json"
    cat "$out/client.json"; echo; rm -rf "$out/run"; census ;;
  llama)
    port=18781 name="llmp-q35pf-llama-$$"
    trap 'sudo -n docker logs "$name" > "$out/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --network host --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=4g -e HOME=/tmp --ulimit core=0 --device nvidia.com/gpu=all \
      -v "$nsys_dir:$nsys_dir:ro" -v "$out:/out" \
      --mount "type=bind,src=$ckdir,dst=/model,readonly" --entrypoint "$nsys_dir/target-linux-sbsa-armv8/nsys" \
      ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db \
      profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o /out/trace \
      /app/llama-server --host 127.0.0.1 --port "$port" -m "/model/$model_file" -ngl 999 -fa on -ctk f16 -ctv f16 \
      -c 40960 -np 4
    docker_wait "$port" "$name" /health; client "$port"; docker_end "$name"; census ;;
  tf)
    port=18782 name="llmp-q35pf-tf-$$"
    trap 'sudo -n docker logs "$name" > "$out/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --network host --gpus all --shm-size 8g -e HOME=/tmp \
      -e PYTHONDONTWRITEBYTECODE=1 -v "$ckdir:/ckpt:ro" -v "$nsys_dir:$nsys_dir:ro" -v "$out:/out" \
      --entrypoint "$nsys_dir/target-linux-sbsa-armv8/nsys" llmp-tensorfold:cb2ebf0-m35-reference \
      profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o /out/trace \
      python3 -m tensorfold serve /ckpt --host 127.0.0.1 --port "$port" --context 40960 --no-drafts \
      --prompt-cache-gib 0 --parallel 4
    docker_wait "$port" "$name" /v1/models; client "$port"; docker_end "$name"; census ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
