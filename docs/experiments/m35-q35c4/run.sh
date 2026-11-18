#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-C4's measurements on a Spark: per-decode-step kernel censuses (census.py, D2f-1e's) of
# the native runtime and of the same-format reference at C1/C2/C4, for F17's keys
# (../m35-f17-qwen35/keys.sh) on the shared store. Raw output in $D (outside Git).
#
#   run.sh nsys-c KEY DEPTH CONC [TAG]     native ($RT, default this tree's spark-native) under
#                                          nsys, CONC concurrent requests of 40 tokens, census
#   run.sh nsys-vllm-c KEY DEPTH CONC      vLLM (the F17 image, eager: nsys drops graph-node
#                                          kernels on the GB10) under the host's nsys, census
#   run.sh nsys-exl3-c KEY DEPTH CONC      ExLlamaV3's generator, eager, census
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
exp="$here/.."
f17="$exp/m35-f17-qwen35"
D="$HOME/.local/share/llmp/q35c4"
store="$HOME/.local/share/llmp/artifacts"
ids="$HOME/.local/share/llmp/m35-f17/ids"
RT="${RT:-$repo/build/spark-native/src/runtime/llmp-runtime}"
ref="$repo/tools/reference"
nsys_dir=/opt/nvidia/nsight-systems/2025.3.2
image() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]['image_id'])" \
  "$ref/images/images.json" "$1"; }
mode="${1:?mode}"; shift
key="${1:?KEY}"; source "$f17/keys.sh" "$key"; ckdir="$(ckpt_dir)"
drop() {
  python3 -I - "$store/$artifact" "$ckdir" << 'EOF'
import os, sys
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
EOF
}
case "$mode" in
  nsys-c)
    depth=$2 conc=$3 tag=${4:-}; drop
    out="$D/out/nsys-$key-native-$depth-c$conc${tag:+-$tag}"; rm -rf "$out"; mkdir -p "$out"
    NSYS_REAL="$RT" NSYS_OUT="$out/trace" python3 "$exp/m35-qwen38-27b/native.py" serve \
      --runtime "$here/nsys_wrap.sh" --store "$store" --artifact "$artifact" \
      --out "$out/run" --slots 4 --context 8192 --chunk 0 --alias "$key" -- \
      python3 "$here/nsys_client_c.py" --ids "$ids/ids.i32" --depth "$depth" --gen 40 --conc "$conc" --out "$out/client.json"
    rm -rf "$out/run"
    python3 "$here/census.py" "$out/trace.nsys-rep" --last 24 --top 60 > "$out/census.txt"
    head -40 "$out/census.txt"
    rm -f "$out/trace.nsys-rep" ;;
  nsys-vllm-c)
    depth=$2 conc=$3; drop
    out="$D/out/nsys-$key-vllm-$depth-c$conc"; rm -rf "$out"; mkdir -p "$out"
    port=18762 name="llmp-q35c4-vllm-$$"
    trap 'sudo -n docker logs "$name" > "$out/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
    sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=16g --tmpfs /root:rw,exec,size=8g --network host --gpus all --shm-size 8g \
      -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vllm -e PYTHONDONTWRITEBYTECODE=1 -v "$ckdir:/ckpt:ro" \
      -v "$nsys_dir:$nsys_dir:ro" -v "$out:/out" --entrypoint "$nsys_dir/target-linux-sbsa-armv8/nsys" \
      "$(image vllm)" profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o /out/trace \
      vllm serve /ckpt --served-model-name "$key" --host 127.0.0.1 --port "$port" \
      --max-model-len 8192 --gpu-memory-utilization "${F17_VLLM_UTIL:-0.5}" --max-num-seqs 4 \
      --no-enable-prefix-caching --generation-config vllm --kv-cache-dtype bfloat16 --enforce-eager \
      --limit-mm-per-prompt '{"image":0,"video":0}'
    for _ in $(seq 360); do
      curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
      [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name" 2> /dev/null)" == true ]] || { echo "vllm exited" >&2; exit 1; }
      sleep 5
    done
    LLMP_BASE="http://127.0.0.1:$port" LLMP_MODEL="$key" python3 "$here/nsys_client_c.py" --ids "$ids/ids.i32" \
      --depth "$depth" --gen 40 --conc "$conc" --out "$out/client.json"
    sudo -n docker stop -t 180 "$name" > /dev/null
    for _ in $(seq 120); do [[ -f "$out/trace.nsys-rep" ]] && break; sleep 2; done
    nsys export --type sqlite --force-overwrite true --output "$out/trace.sqlite" "$out/trace.nsys-rep" > /dev/null
    python3 "$here/census.py" "$out/trace.nsys-rep" --last 24 --top 60 > "$out/census.txt"
    head -40 "$out/census.txt"
    rm -f "$out/trace.nsys-rep" ;;
  nsys-exl3-c)
    depth=$2 conc=$3; drop
    out="$D/out/nsys-$key-exl3-$depth-c$conc"; rm -rf "$out"; mkdir -p "$out"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e EXL3_GRAPHS=0 --network none --gpus all --shm-size 8g \
      -v "$out:/out" -v "$exp/m35-d2f2-moe-experts:/exp:ro" -v "$here:/e:ro" -v "$ids:/ids:ro" -v "$ckdir:/ckpt:ro" \
      "$(image exl3)" nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
      --flush-on-cudaprofilerstop=true --cuda-flush-interval=100 --cuda-event-trace=false -o /out/trace \
      python3 -I -B /e/exl3_nsys.py /exp/exl3_speed.py --model /ckpt --ids /ids/ids.i32 \
      --out /out/exl3-speed.json --depth "$depth" --gen 40 --repeats 1 --concurrency "$conc"
    sudo -n docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp --tmpfs /tmp \
      -v "$out:/out" "$(image exl3)" nsys export --force-overwrite true --type sqlite --output /out/trace.sqlite /out/trace.nsys-rep > /dev/null
    python3 "$here/census.py" "$out/trace.nsys-rep" --last 24 --top 60 > "$out/census.txt"
    head -40 "$out/census.txt"
    rm -f "$out/trace.nsys-rep" ;;
  batch)
    # bench.py batch (C1/C2/C4 decode, F17's speed arm) on $RT; NAME the output; POLICY (optional)
    # the target's whole planner policy through the runtime's paid diagnostic tuple.
    cells=$2 name=$3; drop
    if [ -n "${POLICY:-}" ]; then
      export F1_RUNTIME_ENV="LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES=auto,LLMP_DIAGNOSTIC_NODE_CAP_BYTES=119185342464,LLMP_DIAGNOSTIC_TARGET_POLICY=$(printf "%b" "$POLICY")"$'\n'
    fi
    out="$D/out/$name"; rm -rf "$out"
    python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$RT" --store "$store" --artifact "$artifact" \
      --out "$out" --slots 4 --context 40960 --chunk 0 --alias "$key" -- \
      bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$exp/m35-qwen38-27b/bench.py" \
      batch --cells "$cells" --ids "$ids/ids.i32" --model "$key" --out "$out/bench.json"
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[2],[(c['cell'],round(c['decode_tok_s'],2)) for c in d['result']['cells']])" "$out/bench.json" "$name"
    find "$out" -mindepth 1 -maxdepth 1 ! -name bench.json -exec rm -rf {} + ;;
  plans)
    # CONC concurrent requests with --debug-plans (functional): the plans' kernel choices.
    conc=$2 tag=${3:-}
    out="$D/out/plans-$key-c$conc${tag:+-$tag}"; rm -rf "$out"; mkdir -p "$out"
    PLANS_REAL="$RT" python3 "$exp/m35-qwen38-27b/native.py" serve --runtime "$here/plans_wrap.sh" \
      --store "$store" --artifact "$artifact" --out "$out/run" --slots 4 --context 8192 --chunk 0 --alias "$key" -- \
      python3 "$here/nsys_client_c.py" --ids "$ids/ids.i32" --depth 1024 --gen 8 --conc "$conc" --out "$out/client.json"
    mv "$out/run/runtime.log" "$out/runtime.log"; rm -rf "$out/run"
    { grep -o -E "(exl3|llmp|ggml|fused)\.[a-z0-9_.]+" "$out/runtime.log" || true; } | sort | uniq -c | sort -rn | head -60 ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
