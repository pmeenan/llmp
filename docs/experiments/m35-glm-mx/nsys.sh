#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GLM-MX's prefill nsys pair (README.md): one capture of each engine serving three DEPTH-token
# prompts (bench.py speed --warmup --repeats 1 --gen 1: three prefills, one token each) at its
# production defaults (native chunk 4,096; llama-server's 512-row batch), under
# `spark-job --gpu`. Traces go to $LLMP_QG_DATA/NAME (outside Git), exported to SQLite for
# kernels.py.
#
#   nsys.sh native|llama NAME [DEPTH]     (QUANT, F1_RUNTIME, F1_EXTRA_TOML as env.sh / job.sh)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
repo="$(cd "$here/../../.." && pwd)"
engine="${1:?engine}" name="${2:?NAME}" depth="${3:-8192}"
out="$LLMP_QG_DATA/$name"
nsys_root=/opt/nvidia/nsight-systems/2025.3.2
nsys="$nsys_root/target-linux-sbsa-armv8/nsys"
"$nsys" --version
[[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
mkdir -m 700 -p "$out"
bench=(speed --depths "$depth" --repeats 1 --warmup --gen 1 --ids "$LLMP_QG_IDS" --model "$LLMP_QG_ALIAS")
if [[ "$engine" == native ]]; then
  runtime="${F1_RUNTIME:-$repo/build/spark-native/src/runtime/llmp-runtime}"
  wrapper="$out/llmp-runtime-nsys"
  cat > "$wrapper" << WRAP
#!/bin/bash
exec "$nsys" profile -t cuda --cuda-graph-trace=node --force-overwrite true \\
  -o "$out/native" "$runtime" "\$@"
WRAP
  chmod 700 "$wrapper"
  sha256sum "$runtime"
  python3 "$f1/native.py" serve --runtime "$wrapper" --store "$LLMP_QG_STORE" \
    --artifact "$LLMP_QG_ARTIFACT" --out "$out/run" --slots 1 --context 40960 --chunk "${CHUNK:-4096}" \
    --alias "$LLMP_QG_ALIAS" -- \
    bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" \
    "${bench[@]}" --out "$out/bench.json"
  for _ in $(seq 120); do [[ -s "$out/native.nsys-rep" ]] && break; sleep 1; done
  report="$out/native"
else
  [[ "$engine" == llama ]] || exit 2
  image=ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db
  port=18929
  cname="$LLMP_QG_PREFIX-$name"
  trap 'sudo -n docker rm -f "$cname" > /dev/null 2>&1 || true' EXIT
  sudo -n docker run -d --rm --network host --read-only --user "$(id -u):$(id -g)" \
    --name "$cname" --tmpfs /tmp:rw,exec,size=8g --env HOME=/tmp --ulimit core=0 \
    --device nvidia.com/gpu=all \
    --mount "type=bind,src=$LLMP_QG_MODELS,dst=/model,readonly" \
    --mount "type=bind,src=$nsys_root,dst=/nsys,readonly" \
    --mount "type=bind,src=$out,dst=/out" \
    --entrypoint /nsys/target-linux-sbsa-armv8/nsys "$image" \
    profile -t cuda --cuda-graph-trace=node --force-overwrite true -o /out/llama \
    /app/llama-server --host 127.0.0.1 --port "$port" -m "/model/$LLMP_QG_MODEL_FILE" \
    -ngl 999 -fa on -ctk f16 -ctv f16 -c 40960 -np 1 > /dev/null
  for _ in $(seq 600); do
    curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
    sudo -n docker inspect "$cname" > /dev/null 2>&1 || { echo "server exited" >&2; exit 1; }
    sleep 1
  done
  python3 "$f1/bench.py" "${bench[@]}" --api llama --base "http://127.0.0.1:$port" \
    --out "$out/bench.json"
  sudo -n docker kill --signal=SIGINT "$cname" > /dev/null
  for _ in $(seq 300); do sudo -n docker inspect "$cname" > /dev/null 2>&1 || break; sleep 1; done
  report="$out/llama"
fi
"$nsys" export --type sqlite --force-overwrite true -o "$report.sqlite" "$report.nsys-rep"
rm -f "$report.nsys-rep"
python3 -I -B "$here/kernels.py" "$report.sqlite" --prefills 3 > "$out/kernels.txt"
head -60 "$out/kernels.txt"
