#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The C1 node-level nsys pair (README section 4): one capture of each engine
# serving one bench.py speed repeat at depth DEPTH (default 8192), the same
# prompt, under `spark-job --gpu`. Traces go to $LLMP_QG_DATA/NAME (outside Git) and
# are exported to SQLite for tools/nsys_steps.py.
#
#   nsys.sh native NAME    llmp-runtime under `nsys profile`, served as gate.sh
#                          speed serves it (1 slot, context 40,960)
#   nsys.sh llama NAME     the pinned llama-server image's binary under the
#                          host's nsys, mounted read-only into the container
#                          (1 slot, context 40,960, as gate.sh speed)
#
# Both capture CUDA only with graph nodes traced (--cuda-graph-trace=node); the
# whole run is captured and nsys_steps.py selects the last decode steps.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
f1="$here/../m35-qwen38-27b"
repo="$(cd "$here/../../.." && pwd)"
engine="${1:?engine}" name="${2:?NAME}"
out="$LLMP_QG_DATA/$name"
ids="$LLMP_QG_DATA/ids2/ids.i32"
nsys_root=/opt/nvidia/nsight-systems/2025.3.2
nsys="$nsys_root/target-linux-sbsa-armv8/nsys"
"$nsys" --version
[[ ! -e "$out" ]] || { echo "$out exists" >&2; exit 2; }
mkdir -m 700 -p "$out"
if [[ -n "${F3_CELLS:-}" ]]; then  # a concurrency cell instead: F3_CELLS=12 (gate.sh batch's serving)
  bench=(batch --cells "$F3_CELLS" --ids "$ids" --model "$LLMP_QG_ALIAS")
  slots=12 ctx_native=4096 ctx_llama=18432
else
  bench=(speed --depths "${F3_DEPTHS:-8192}" --repeats 1 --ids "$ids" --model "$LLMP_QG_ALIAS")
  slots=1 ctx_native=40960 ctx_llama=40960
fi
if [[ "$engine" == native ]]; then
  wrapper="$out/llmp-runtime-nsys"
  cat > "$wrapper" << EOF
#!/bin/bash
exec "$nsys" profile -t cuda --cuda-graph-trace=node --force-overwrite true \\
  -o "$out/native" "$repo/build/spark-native/src/runtime/llmp-runtime" "\$@"
EOF
  chmod 700 "$wrapper"
  sha256sum "$repo/build/spark-native/src/runtime/llmp-runtime"
  python3 "$f1/native.py" serve --runtime "$wrapper" --store "$LLMP_QG_DATA/store" \
    --artifact "$LLMP_QG_ARTIFACT" --out "$out/run" --slots "$slots" --context "$ctx_native" --chunk 4096 \
    --alias "$LLMP_QG_ALIAS" -- \
    bash -c 'exec python3 "$0" "$@" --api llmp --base "$LLMP_BASE"' "$f1/bench.py" \
    "${bench[@]}" --out "$out/bench.json"
  # The runtime's SIGTERM ends nsys's collection; wait for its report.
  for _ in $(seq 120); do [[ -s "$out/native.nsys-rep" ]] && break; sleep 1; done
  report="$out/native"
else
  [[ "$engine" == llama ]] || exit 2
  image=ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db
  port=18928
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
    -ngl 999 -fa on -ctk f16 -ctv f16 -c "$ctx_llama" -np "$slots" > /dev/null
  for _ in $(seq 600); do
    curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
    sudo -n docker inspect "$cname" > /dev/null 2>&1 || { echo "server exited" >&2; exit 1; }
    sleep 1
  done
  python3 "$f1/bench.py" "${bench[@]}" --api llama --base "http://127.0.0.1:$port" \
    --out "$out/bench.json"
  # SIGINT ends the capture; nsys writes its report before the container exits.
  sudo -n docker kill --signal=SIGINT "$cname" > /dev/null
  for _ in $(seq 300); do sudo -n docker inspect "$cname" > /dev/null 2>&1 || break; sleep 1; done
  report="$out/llama"
fi
"$nsys" export --type sqlite --force-overwrite true -o "$report.sqlite" "$report.nsys-rep"
ls -la "$out"
