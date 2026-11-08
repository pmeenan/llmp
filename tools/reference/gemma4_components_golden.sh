#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The independent reference's spread for ComponentsGemma4ModelsGpu's 26B-A4B
# case (D3a; docs/experiments/m35-d3a-ggml-v090/prereg-d3a-regate.json):
# llama.cpp's full log-probability rows for the test's two-token prompt
# frontier and its one decode, on the GGUF the Gemma 4 26B-A4B artifact was
# imported from, at two batch geometries (n_ubatch 1, a decode a token as the
# served decode, and 4, the three tokens as one prefill). The test measures
# llama.cpp's own distance from its FP64 reference executor with these rows
# and holds the served model to twice it. Run on a Spark under
# `spark-job --gpu`, offline: --network none, read-only root, the archive
# read-only, the only writable mount WORK (outside the repository).
#
#   gemma4_components_golden.sh run WORK
#       WORK/pick.jsonl (n_ubatch 1, the frontier's argmax: the decode's
#       token T), then WORK/ub<U>.jsonl for U in 1 4 over [2, 818, T, 0]
#       (llamacpp_logits' rows, every token of the vocabulary)
#   gemma4_components_golden.sh pack WORK VQ_OUT OUT_DIR
#       OUT_DIR/{gemma26_components.safetensors,llama1b_rowcount.json,
#       provenance.json} by d3a_regate_golden.py, with VQ_OUT the
#       batch_sensitivity_golden.sh directory holding llama1b's rowcount run
#       (tokenize-model VQ_OUT llama1b; rowcount VQ_OUT llama1b)
#
# LLMP_LL_REFERENCE picks the llama.cpp release image as
# gemma4_likelihood_golden.sh does (default here v0.9.0).
set -euo pipefail
umask 077
mode="${1:?mode}" work="$(realpath -m "${2:?WORK}")"
archive=/mnt/llm/checkpoints/hf
case "${LLMP_LL_REFERENCE:-v0.9.0}" in
  v0.6.0) image="llmp-llamacpp-reference:20261103"
          ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
          ll_pin="llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)" ;;
  v0.9.0) image="llmp-llamacpp-reference:20261107-v090"
          ll_id="sha256:8472ec766c5a2460aa40b0227cdbd635c283a623b82c6c3c95a031cacad19566"
          ll_pin="llama.cpp v0.9.0 cd959bae99ff4bed22bef2604f45241c09bbb8c8 (b12110)" ;;
  *) echo "unknown LLMP_LL_REFERENCE ${LLMP_LL_REFERENCE}" >&2; exit 2 ;;
esac
rev="unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841"
file="gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
# The test's prompt (tests/unit/components_gemma4_models_gpu_test.cc kPrompt).
prompt=(2 818)

ids() {  # ids OUT TOKENS...
  python3 -I -c 'import struct, sys; open(sys.argv[1], "wb").write(struct.pack("<%di" % (len(sys.argv) - 2), *map(int, sys.argv[2:])))' "$@"
}
dump() {  # dump DOC OUT UBATCH TOPK
  docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,size=1g -e HOME=/tmp -e LD_LIBRARY_PATH=/app --gpus all \
    -v "$archive/$rev:/model:ro" -v "$work:/work" -w /app \
    --entrypoint /opt/llmp-reference/llamacpp_logits "$ll_id" \
    --model "/model/$file" --top-k "$4" --out "/work/$2" \
    --n-ubatch "$3" --n-batch 2048 --flash-attn on -- "/work/$1" 2>/dev/null | tail -1
}

case "$mode" in
  run)
    mkdir -p "$work"
    ids "$work/pick.i32" "${prompt[@]}" 0
    dump pick.i32 pick.jsonl 1 1
    pick="$(python3 -I -c 'import json, sys; r = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]; print(r[1]["top"][0][0])' "$work/pick.jsonl")"
    echo "decode token $pick"
    ids "$work/doc.i32" "${prompt[@]}" "$pick" 0
    for ub in 1 4; do dump doc.i32 "ub$ub.jsonl" "$ub" 262144; done
    sha256sum "$work"/*.jsonl ;;
  pack)
    vq="$(realpath "${3:?VQ_OUT}")" out="$(realpath -m "${4:?OUT_DIR}")"
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    python3 -I -B "$here/d3a_regate_golden.py" pack --hf-root "$archive" --components "$work" \
      --rowcount "$vq/runs/llama1b.rowcount.json" --ids "$vq/ids-llama1b.i32" --out-dir "$out" \
      --image "$image@$ll_id" --source-pin "$ll_pin" \
      --logits-dumper "$here/llamacpp_logits.cc" --rowcount-dumper "$here/batch_sensitivity.cc" \
      --command "LLMP_LL_REFERENCE=${LLMP_LL_REFERENCE:-v0.9.0} tools/reference/gemma4_components_golden.sh pack WORK VQ_OUT OUT_DIR (after: run WORK; batch_sensitivity_golden.sh tokenize-model VQ_OUT llama1b; rowcount VQ_OUT llama1b)"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
