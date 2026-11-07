#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The independent reference for Gemma4EnvelopeServingGpu's joined prompt
# gate (slice J2, docs/experiments/m35-j2-gemma4-joined/prereg-j2.json):
# llama.cpp's teacher-forced scores of two 1,152-ID documents on the GGUFs the
# Gemma 4 26B-A4B and 31B artifacts were imported from, once per batch
# geometry (n_ubatch 1, 2, 4, 16, 64, 256, 512, 1,024 and 2,048, flash
# attention on). n_ubatch 1 is the truth; the other geometries are the
# reference's own spread on the axis joining crosses (a step's rows, so its
# products' arithmetic and a mixture's routing), from which
# gemma4_joined_golden.py derives the gate's bounds. Run on a Spark under
# `spark-job --gpu`, offline: --network none, read-only root, the archive and
# the passage read-only, the only writable mount WORK (outside the repository).
#
#   gemma4_joined_golden.sh tokenize WORK
#       WORK/ids-<name>.i32: the VQ passage's first 2,304 IDs by each model's
#       GGUF tokenizer (they must be equal; the documents are cut from them)
#   gemma4_joined_golden.sh run WORK
#       WORK/<name>-ub<U>.jsonl (llamacpp_logits' rows, top 64) for both models
#   gemma4_joined_golden.sh summarize WORK OUT
#       OUT (tests/unit/data/gemma4/joined_rows.json), by gemma4_joined_golden.py
#
# The short-prompt set (docs/experiments/m35-j2-gemma4-joined/
# prereg-j2-short.json) scores prompts of 3 to 81 IDs, the lengths the long
# set (96 to 1,149) leaves out. Its documents are the first 96 IDs of A and B
# (after tokenize), run at the same geometries:
#   gemma4_joined_golden.sh run-short WORK
#       WORK/doc-<A|B>-short.i32 and WORK/<name>-short-ub<U>.jsonl
#   gemma4_joined_golden.sh summarize-short WORK OUT
#       OUT (tests/unit/data/gemma4/joined_short_rows.json)
set -euo pipefail
umask 077
mode="${1:?mode}" work="$(realpath -m "${2:?WORK}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
inputs="$repo/docs/experiments/m35-vq-verify-equivalence/inputs"
archive=/mnt/llm/checkpoints/hf
image="llmp-llamacpp-reference:20261103"
ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
geometries=(1 2 4 16 64 256 512 1024 2048)

checkpoint() {
  case "$1" in
    gemma26) echo "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841 gemma-4-26B-A4B-it-UD-Q4_K_M.gguf" ;;
    gemma31) echo "unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec gemma-4-31B-it-UD-Q4_K_XL.gguf" ;;
    *) echo "unknown model $1" >&2; exit 2 ;;
  esac
}

case "$mode" in
  tokenize)
    mkdir -p "$work"
    for name in gemma26 gemma31; do
      read -r rev file <<<"$(checkpoint "$name")"
      docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
        --tmpfs /tmp:rw,exec,size=1g -e HOME=/tmp --gpus all \
        -v "$archive/$rev:/model:ro" -v "$inputs:/inputs:ro" -v "$here:/src:ro" -v "$work:/out" \
        --entrypoint /bin/bash "$ll_id" -c '
          set -e
          g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -Werror \
            -I/opt/llama-src/include -I/opt/llama-src/ggml/include /src/batch_sensitivity.cc \
            -L/app -Wl,-rpath,/app -lllama -lggml -lggml-base -o /tmp/batch_sensitivity
          /tmp/batch_sensitivity tokenize --model "/model/$1" --text /inputs/passage.txt \
            --count 2304 --out "/out/ids-$2.i32" 2>/dev/null' tokenize "$file" "$name"
    done
    cmp "$work/ids-gemma26.i32" "$work/ids-gemma31.i32"
    python3 -I - "$work" <<'EOF'
import struct, sys, pathlib
work = pathlib.Path(sys.argv[1])
raw = (work / "ids-gemma26.i32").read_bytes()
ids = list(struct.unpack("<%di" % (len(raw) // 4), raw))
assert len(ids) == 2304 and ids[0] == 2, (len(ids), ids[:1])
docs = {"A": ids[:1152], "B": [2] + ids[1152:2303]}
for name, doc in docs.items():
    assert len(doc) == 1152
    (work / f"doc-{name}.i32").write_bytes(struct.pack("<%di" % len(doc), *doc))
EOF
    sha256sum "$work"/*.i32 ;;
  run)
    for name in gemma26 gemma31; do
      read -r rev file <<<"$(checkpoint "$name")"
      for ub in "${geometries[@]}"; do
        # Resumable: a geometry whose rows are all there (2 x 1,151) is kept.
        if [[ -f "$work/$name-ub$ub.jsonl" && $(wc -l <"$work/$name-ub$ub.jsonl") -eq 2302 ]]; then
          continue
        fi
        docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
          --tmpfs /tmp:rw,size=1g -e HOME=/tmp -e LD_LIBRARY_PATH=/app --gpus all \
          -v "$archive/$rev:/model:ro" -v "$work:/work" -w /app \
          --entrypoint /opt/llmp-reference/llamacpp_logits "$ll_id" \
          --model "/model/$file" --top-k 64 --out "/work/$name-ub$ub.jsonl" \
          --n-ubatch "$ub" --n-batch 2048 --flash-attn on -- /work/doc-A.i32 /work/doc-B.i32 \
          2>/dev/null | tail -1
      done
    done
    sha256sum "$work"/*.jsonl ;;
  summarize)
    out="${3:?OUT}"
    python3 -I "$here/gemma4_joined_golden.py" --work "$work" --out "$out" \
      --engine "$image@$ll_id" --geometries "$(IFS=,; echo "${geometries[*]}")" ;;
  run-short)
    python3 -I - "$work" <<'EOF'
import struct, sys, pathlib
work = pathlib.Path(sys.argv[1])
for name in ("A", "B"):
    raw = (work / f"doc-{name}.i32").read_bytes()
    ids = list(struct.unpack("<%di" % (len(raw) // 4), raw))
    assert len(ids) == 1152 and ids[0] == 2, (name, len(ids))
    (work / f"doc-{name}-short.i32").write_bytes(struct.pack("<96i", *ids[:96]))
EOF
    for name in gemma26 gemma31; do
      read -r rev file <<<"$(checkpoint "$name")"
      for ub in "${geometries[@]}"; do
        # Resumable: a geometry whose rows are all there (2 x 95) is kept.
        if [[ -f "$work/$name-short-ub$ub.jsonl" && $(wc -l <"$work/$name-short-ub$ub.jsonl") -eq 190 ]]; then
          continue
        fi
        docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
          --tmpfs /tmp:rw,size=1g -e HOME=/tmp -e LD_LIBRARY_PATH=/app --gpus all \
          -v "$archive/$rev:/model:ro" -v "$work:/work" -w /app \
          --entrypoint /opt/llmp-reference/llamacpp_logits "$ll_id" \
          --model "/model/$file" --top-k 64 --out "/work/$name-short-ub$ub.jsonl" \
          --n-ubatch "$ub" --n-batch 2048 --flash-attn on -- /work/doc-A-short.i32 \
          /work/doc-B-short.i32 2>/dev/null | tail -1
      done
    done
    sha256sum "$work"/doc-*-short.i32 "$work"/*-short-ub*.jsonl ;;
  summarize-short)
    out="${3:?OUT}"
    python3 -I "$here/gemma4_joined_golden.py" --work "$work" --out "$out" --set short \
      --engine "$image@$ll_id" --geometries "$(IFS=,; echo "${geometries[*]}")" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
