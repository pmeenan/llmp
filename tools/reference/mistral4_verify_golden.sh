#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# M6 F56's independent reference for Mistral Small 4's multi-row verify
# (docs/experiments/m6-f56-mistral4-verify): llama.cpp v0.6.0 scores the
# reference corpus's first 1,024 IDs teacher-forced, one row a decode (the
# truth) and in decodes of 8, 16 and 512 rows (its own batch sensitivity), on
# the MXFP4_MOE GGUF with F8's Mistral-arithmetic metadata arm (shard 1's
# yarn_log_multiplier 0 and attn_factor 1 / (1 + 0.1 ln 128): llama.cpp's own
# kernels then compute the author's plain softmax scale; docs/experiments/
# m35-f8-mistral-small-4). On a Spark under `spark-job --gpu-functional`,
# offline (--network none, read-only root); WORK is the only writable mount.
#
#   mistral4_verify_golden.sh arm WORK GGUF_DIR
#       WORK/gguf: shard 1 rewritten (gguf_meta.py), shards 2-3 hard-linked
#       from GGUF_DIR (the staged MXFP4_MOE copy; pack checks every shard's
#       size against the archive's manifest)
#   mistral4_verify_golden.sh tokenize WORK CORPUS
#       CORPUS's first 6,000 bytes (WORK/passage.txt) by the GGUF tokenizer:
#       WORK/ids.txt, BOS then the first 1,023 IDs
#   mistral4_verify_golden.sh score WORK
#       WORK/scores.jsonl (ubatch_scores.cc, every target, ubatches 1,8,16,512)
#   mistral4_verify_golden.sh pack WORK OUT
#       OUT/verify_quality.json and provenance.json (mistral4_verify_golden.py)
#
# VARIANT names the GGUF (default MXFP4_MOE; M6 F66 adds UD-Q4_K_XL): GGUF_DIR
# is that variant's staged directory, every mode takes the same VARIANT, and the
# metadata arm is the same (F8 ran both GGUFs on it).
set -euo pipefail
umask 077
mode="${1:?mode}" work="$(realpath "${2:?WORK}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
image="llmp-llamacpp-reference:20261103@sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
variant="${VARIANT:-MXFP4_MOE}"
case "$variant" in
  MXFP4_MOE) shards=3 ;;
  UD-Q4_K_XL) shards=3 ;;
  *) echo "unknown VARIANT $variant" >&2; exit 2 ;;
esac
shard1="Mistral-Small-4-119B-2603-$variant-00001-of-0000$shards.gguf"

# One tool inside the pinned image, compiled there against the release's llama.h.
reference() {
  local tool="$1"; shift
  docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=1g -e HOME=/tmp --gpus all \
    -v "$work/gguf:/model:ro" -v "$here:/src:ro" -v "$work:/work" -w /work \
    --entrypoint /bin/bash "${image#*@}" -c '
      set -e
      export LD_LIBRARY_PATH=/app${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
      tool="$1"; shift
      g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -I/opt/llama-src/include \
        -I/opt/llama-src/ggml/include "/src/$tool.cc" -L/app -Wl,-rpath,/app -lllama -lggml \
        -lggml-base -o "/tmp/$tool"
      "/tmp/$tool" "$@"' reference "$tool" "$@"
}

case "$mode" in
  arm)
    src="$(realpath "${3:?GGUF_DIR}")"
    mkdir -p "$work/gguf"
    python3 -I -B "$repo/docs/experiments/m35-f8-mistral-small-4/gguf_meta.py" "$src/$shard1" \
      "$work/gguf/$shard1" mistral4.rope.scaling.yarn_log_multiplier=f32:0 \
      mistral4.rope.scaling.attn_factor=f32:0.6733086
    for ((i = 2; i <= shards; ++i)); do
      ln -f "$src/Mistral-Small-4-119B-2603-$variant-0000$i-of-0000$shards.gguf" "$work/gguf/"
    done
    ;;
  tokenize)
    head -c 6000 "${3:?CORPUS}" > "$work/passage.txt"
    echo "passage passage.txt" > "$work/passage.list"
    reference history_quality tokenize --model "/model/$shard1" --list passage.list \
      --out passage_ids.txt
    # BOS (1) as the runtime's literal route prepends it, then 1,023 IDs.
    python3 -I -B -c '
import sys
ids = sys.stdin.read().split()[2:]
print(" ".join(["1"] + ids[:1023]))' < "$work/passage_ids.txt" > "$work/ids.txt"
    ;;
  score)
    reference ubatch_scores "/model/$shard1" ids.txt 1 1,8,16,512 scores.jsonl
    ;;
  pack)
    python3 -I -B "$here/mistral4_verify_golden.py" --work "$work" --out "${3:?OUT}" \
      --variant "$variant" --shards "$shards" --image "$image" \
      --command "VARIANT=$variant tools/reference/mistral4_verify_golden.sh pack WORK OUT (after: arm, tokenize, score)"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
