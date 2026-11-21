#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Q35-C9's measurements on a Spark (README.md). The native census and batch modes are
# ../m35-q35c4/run.sh's; this adds llama-server's census (the F17 image, its own CUDA graphs
# traced as nodes by the host's nsys), steps cut at the embedding lookup (llama-server samples
# on the CPU, so no argmax kernel). Raw output in $D (outside Git).
#
#   run.sh nsys-llama-c KEY DEPTH CONC     llama-server under nsys, CONC requests of 40 tokens
#   run.sh <other mode> ...                ../m35-q35c4/run.sh
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
c4="$here/../m35-q35c4"
mode="${1:?mode}"
[[ "$mode" == nsys-llama-c ]] || exec "$c4/run.sh" "$@"
shift
key="${1:?KEY}" depth="${2:?DEPTH}" conc="${3:?CONC}"
source "$here/../m35-f17-qwen35/keys.sh" "$key"; ckdir="$(ckpt_dir)"
D="$HOME/.local/share/llmp/q35c9"
ids="$HOME/.local/share/llmp/m35-f17/ids"
nsys_dir=/opt/nvidia/nsight-systems/2025.3.2
out="$D/out/nsys-$key-llama-$depth-c$conc"; rm -rf "$out"; mkdir -p "$out"
port=18763 name="llmp-q35c9-llama-$$"
trap 'sudo -n docker logs "$name" > "$out/server.log" 2>&1 || true; sudo -n docker rm -f "$name" > /dev/null 2>&1 || true' EXIT
sudo -n docker run -d --name "$name" --network host --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,size=4g -e HOME=/tmp --ulimit core=0 --device nvidia.com/gpu=all \
  -v "$nsys_dir:$nsys_dir:ro" -v "$out:/out" \
  --mount "type=bind,src=$ckdir,dst=/model,readonly" --entrypoint "$nsys_dir/target-linux-sbsa-armv8/nsys" \
  ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db \
  profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o /out/trace \
  /app/llama-server --host 127.0.0.1 --port "$port" -m "/model/$model_file" -ngl 999 -fa on -ctk f16 -ctv f16 \
  -c 40960 -np 4
for _ in $(seq 300); do
  curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
  [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$name" 2> /dev/null)" == true ]] || { echo "llama-server exited" >&2; exit 1; }
  sleep 1
done
LLMP_BASE="http://127.0.0.1:$port" LLMP_MODEL="$key" python3 "$c4/nsys_client_c.py" --ids "$ids/ids.i32" \
  --depth "$depth" --gen 40 --conc "$conc" --out "$out/client.json"
sudo -n docker stop -t 180 "$name" > /dev/null
for _ in $(seq 120); do [[ -f "$out/trace.nsys-rep" ]] && break; sleep 2; done
nsys export --type sqlite --force-overwrite true --output "$out/trace.sqlite" "$out/trace.nsys-rep" > /dev/null
python3 "$c4/census.py" "$out/trace.nsys-rep" --marker "${MARKER:-get_rows}" --last 24 --top 60 > "$out/census.txt"
head -40 "$out/census.txt"
rm -f "$out/trace.nsys-rep"
