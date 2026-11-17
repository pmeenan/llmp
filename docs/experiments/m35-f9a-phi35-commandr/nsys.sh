#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F9a's prefill diagnosis (README section 5): the native runtime under the host's nsys, one 8,192-id
# prefill and a short decode; the report is OUT.sqlite (tools/nsys_steps.py or the kernel summary
# kernels.py reads it). Usage (a Spark, F9A_MODEL and F9A_ARTIFACT as gate.sh): nsys.sh native OUT, or
# nsys.sh llama OUT [UBATCH]: the pinned llama.cpp image's llama-bench (pp 8,192, flash attention on) under
# the same nsys mounted read-only.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
repo="$(cd "$here/../../.." && pwd)"
out="${2:?OUT}"
nsys_root=/opt/nvidia/nsight-systems/2025.3.2
nsys="$nsys_root/target-linux-sbsa-armv8/nsys"
mkdir -p "$out"
if [[ "$1" == llama ]]; then
  image=ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db
  chmod 777 "$out"
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=256m \
    --ulimit core=0 --device nvidia.com/gpu=all --mount "type=bind,src=$LLMP_QG_MODELS,dst=/model,readonly" \
    --mount "type=bind,src=$out,dst=/out" --mount "type=bind,src=$nsys_root,dst=/nsys,readonly" \
    --entrypoint /nsys/target-linux-sbsa-armv8/nsys "$image" profile -t cuda --force-overwrite true -o /out/llama \
    /app/llama-bench -m "/model/$LLMP_QG_MODEL_FILE" -p 8192 -n 0 -ngl 99 -fa 1 -ub "${3:-512}" -r 1
  "$nsys" export --type sqlite --force-overwrite true -o "$out/llama.sqlite" "$out/llama.nsys-rep"
  rm -f "$out/llama.nsys-rep"
  exit
fi
runtime="$repo/build/${F9A_BUILD:-spark-native}/src/runtime/llmp-runtime"
printf '#!/bin/bash\nexec "%s" profile -t cuda --cuda-graph-trace=node --force-overwrite true -o "%s" "%s" "$@"\n' \
  "$nsys" "$out/native" "$runtime" > "$out/wrapper"
chmod 700 "$out/wrapper"
F1_RUNTIME="$out/wrapper" "$here/../m35-qwen38-27b/job.sh" native "$out/run" "$LLMP_QG_ARTIFACT" 1 "${F9A_CTX:-16384}" -- \
  speed --depths 8192 --repeats 1 --gen 8 --ids "$LLMP_QG_DATA/ids1/ids.i32"
for _ in $(seq 120); do [[ -s "$out/native.nsys-rep" ]] && break; sleep 1; done
"$nsys" export --type sqlite --force-overwrite true -o "$out/native.sqlite" "$out/native.nsys-rep"
rm -f "$out/native.nsys-rep"
