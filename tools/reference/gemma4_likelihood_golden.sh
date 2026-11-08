#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The independent reference for Gemma4ServingGpu's likelihood rows
# (CompleteLikelihoodRowsMatchOwnedOneTokenFrontiersAndStopAtPrefix, slice
# X2; docs/experiments/m35-x2-likelihood-rows/prereg.json): llama.cpp's
# teacher-forced scores of the fixture's six-token prompt on the GGUFs the
# Gemma 4 26B-A4B and 31B artifacts were imported from, once per batch
# geometry (n_ubatch 1 to 6, flash attention on: the axis the test crosses,
# a six-row chunk against one-row prefills), so the gate holds native rows
# to the truth within the truth's own spread on that axis. Run on a Spark
# under `spark-job --gpu`, offline: --network none, read-only root, the
# archive read-only, the only writable mount WORK (outside the repository).
#
#   gemma4_likelihood_golden.sh run WORK
#       WORK/<name>-ub<U>.jsonl for name gemma26, gemma31 and U 1..6
#       (llamacpp_logits' rows, top 16)
#   gemma4_likelihood_golden.sh summarize WORK OUT
#       OUT (tests/unit/data/gemma4/likelihood_rows.json): per model and
#       row, the target's log-probability range over the geometries and
#       every geometry's argmax
#
# LLMP_LL_REFERENCE picks the llama.cpp release image: v0.6.0 (the default,
# the image the committed golden was first recorded with) or v0.9.0 (the
# release GGML is pinned to since D3a, whose MMQ/MMVQ build the Q8_1 sums
# from the quantized values as llmpalooza's kernels do;
# docs/experiments/m35-d3a-ggml-v090/prereg-d3a-regate.json).
set -euo pipefail
umask 077
mode="${1:?mode}" work="$(realpath "${2:?WORK}")"
archive=/mnt/llm/checkpoints/hf
case "${LLMP_LL_REFERENCE:-v0.6.0}" in
  v0.6.0) image="llmp-llamacpp-reference:20261103"
          ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
          ll_pin="llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)" ;;
  v0.9.0) image="llmp-llamacpp-reference:20261107-v090"
          ll_id="sha256:8472ec766c5a2460aa40b0227cdbd635c283a623b82c6c3c95a031cacad19566"
          ll_pin="llama.cpp v0.9.0 cd959bae99ff4bed22bef2604f45241c09bbb8c8 (b12110)" ;;
  *) echo "unknown LLMP_LL_REFERENCE ${LLMP_LL_REFERENCE}" >&2; exit 2 ;;
esac
# The fixture's prompt (tests/unit/gemma4_serving_gpu_test.cc `prompt`).
prompt=(2 818 5279 529 7001 563)

checkpoint() {
  case "$1" in
    gemma26) echo "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841 gemma-4-26B-A4B-it-UD-Q4_K_M.gguf" ;;
    gemma31) echo "unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec gemma-4-31B-it-UD-Q4_K_XL.gguf" ;;
    *) echo "unknown model $1" >&2; exit 2 ;;
  esac
}

case "$mode" in
  run)
    python3 -I -c 'import struct, sys; open(sys.argv[1], "wb").write(struct.pack("<%di" % (len(sys.argv) - 2), *map(int, sys.argv[2:])))' \
      "$work/prompt.i32" "${prompt[@]}"
    for name in gemma26 gemma31; do
      read -r rev file <<<"$(checkpoint "$name")"
      for ub in 1 2 3 4 5 6; do
        docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
          --tmpfs /tmp:rw,size=1g -e HOME=/tmp -e LD_LIBRARY_PATH=/app --gpus all \
          -v "$archive/$rev:/model:ro" -v "$work:/work" -w /app \
          --entrypoint /opt/llmp-reference/llamacpp_logits "$ll_id" \
          --model "/model/$file" --top-k 16 --out "/work/$name-ub$ub.jsonl" \
          --n-ubatch "$ub" --n-batch 2048 --flash-attn on -- /work/prompt.i32 2>/dev/null | tail -1
      done
    done
    sha256sum "$work"/*.jsonl ;;
  summarize)
    out="${3:?OUT}"
    python3 -I - "$work" "$out" "$image@$ll_id ($ll_pin)" "${prompt[@]}" <<'EOF'
import json, pathlib, sys
work, out, image = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
prompt = [int(t) for t in sys.argv[4:]]
checkpoints = {
    "gemma26": "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
    "gemma31": "unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-UD-Q4_K_XL.gguf",
}
models = {}
for name, ckpt in checkpoints.items():
    rows = []
    for ub in range(1, 7):
        lines = [json.loads(l) for l in (work / f"{name}-ub{ub}.jsonl").read_text().splitlines() if l]
        assert [r["target"] for r in lines] == prompt[1:], (name, ub)
        for i, r in enumerate(lines):
            if ub == 1:
                rows.append({"target": r["target"], "logprobs": [], "argmax": []})
            rows[i]["logprobs"].append(round(r["target_logprob"], 6))
            if r["top"][0][0] not in rows[i]["argmax"]:
                rows[i]["argmax"].append(r["top"][0][0])
    for r in rows:
        r["min"], r["max"] = min(r["logprobs"]), max(r["logprobs"])
    models[name] = {"checkpoint": ckpt, "rows": rows}
doc = {
    "generator": "tools/reference/gemma4_likelihood_golden.sh (run, summarize)",
    "engine": image,
    "geometry": "llamacpp_logits, flash attention on, n_batch 2048, n_ubatch 1..6 (logprobs in that order); float64 log-softmax",
    "prompt": prompt,
    "models": models,
}
out.write_text(json.dumps(doc, indent=1) + "\n")
EOF
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
