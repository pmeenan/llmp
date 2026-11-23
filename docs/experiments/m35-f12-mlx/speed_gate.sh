#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F12-MLX-38 folded D-085 speed gate on spark-b (--gpu):
# 3 alternated rounds (native vs TensorFold cb2ebf05), page cache dropped
# before each arm, measuring 8K prefill/decode (3 repeats + warmup) and
# 1K C1/C2/C4 decode + wall throughput.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
q27="$repo/docs/experiments/m35-qwen38-27b"
data="${LLMP_F12_DATA:-$HOME/.local/share/llmp/m35-f12-mlx}"
store="${LLMP_F12_STORE:-$data/store}"
out="$data/speed"
runtime="${F12_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
key="q38-27b-mlx"
ckpt_dir="/mnt/llm/checkpoints/hf/TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f"
artifact="${F12_ARTIFACT:?F12_ARTIFACT must be set to the imported artifact ID}"
ids_file="${LLMP_F12_IDS:-$HOME/.local/share/llmp/m35-f17/ids/ids.i32}"
tf_tag="llmp-tensorfold:cb2ebf0-m35-reference"

mkdir -p "$out"

drop_cache() {
  python3 -I - "$store/$artifact" "$ckpt_dir" << 'EOF2'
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
}

run_native() {
  local d="$1"
  rm -rf "$d"
  mkdir -p "$(dirname "$d")"
  drop_cache
  grep -E '^(MemFree|MemAvailable|Cached):' /proc/meminfo > "$d.meminfo-before.txt"
  python3 "$q27/native.py" serve \
    --runtime "$runtime" --store "$store" --artifact "$artifact" \
    --out "$d" --slots 4 --context 40960 --chunk 0 --alias "$key" -- \
    bash -c '
      set -euo pipefail
      python3 "$0" speed --depths 8192 --repeats 3 --warmup --ids "$1" --api llmp --base "$LLMP_BASE" --model "$2" --out "$3/bench-speed.json"
      python3 "$0" batch --cells 1,2,4 --ids "$1" --api llmp --base "$LLMP_BASE" --model "$2" --out "$3/bench-batch.json"
    ' "$q27/bench.py" "$ids_file" "$key" "$d"
}

run_tf() {
  local d="$1"
  mkdir -p "$d"
  drop_cache
  grep -E '^(MemFree|MemAvailable|Cached):' /proc/meminfo > "$d/meminfo-before.txt"
  local port=18751 name="llmp-f12-tf-$$"
  trap 'sudo -n docker logs "$name" > "'"$d"'/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' RETURN
  sudo -n docker run -d --name "$name" --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=16g --network host --gpus all --shm-size 8g -e HOME=/tmp \
    -e PYTHONDONTWRITEBYTECODE=1 -v "$ckpt_dir:/ckpt:ro" --entrypoint python3 "$tf_tag" \
    -m tensorfold serve /ckpt --host 127.0.0.1 --port "$port" --context 40960 --no-drafts \
    --prompt-cache-gib 0 --parallel 4
  for _ in $(seq 360); do
    curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
    [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name" 2> /dev/null)" == true ]] || { echo "$name exited" >&2; return 1; }
    sleep 2
  done
  python3 "$q27/bench.py" speed --depths 8192 --repeats 3 --warmup --ids "$ids_file" --model "$key" --api llmp --base "http://127.0.0.1:$port" --out "$d/bench-speed.json"
  python3 "$q27/bench.py" batch --cells 1,2,4 --ids "$ids_file" --model "$key" --api llmp --base "http://127.0.0.1:$port" --no-solo --out "$d/bench-batch.json"
}

for r in 1 2 3; do
  if (( r % 2 == 1 )); then
    echo "=== Round $r: native then reference ==="
    run_native "$out/r$r-native"
    run_tf "$out/r$r-reference"
  else
    echo "=== Round $r: reference then native ==="
    run_tf "$out/r$r-reference"
    run_native "$out/r$r-native"
  fi
done

echo "=== Speed gate summary ==="
python3 -I -B "$repo/docs/experiments/m35-f10a/summarize.py" "$out" "$key" | tee "$out/summary.txt"
