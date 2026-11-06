#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# G1c: the Qwen2 FP16 control's exact truth (prereg-g1c-qwen2-fp16-v2.json). On a Spark, from
# the repository root: transformers FP32 on the fixture's F16 GGUF in the pinned HF reference
# image, then the test's truth table tests/unit/data/qwen2_fp16_truth.txt.
#   docs/experiments/m35-gpt-oss-120b/qwen2_truth.sh OUT_DIR
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
ref="$repo/tools/reference"
out="${1:?out dir}"; mkdir -p "$out"
oracles="$HOME/.local/share/llmp/references/qwen2-oracles"
ckpt=Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a29953eb74d5343926648285ec7e67
gguf=qwen2.5-0.5b-instruct-fp16.gguf
hf_image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$ref/images/images.json")
sha256sum "$here/prereg-g1c-qwen2-fp16-v2.json" "$here/qwen2_truth.py" "$ref/logits_hf.py" "$oracles"/fp16-*.f32le
python3 -I -B "$here/qwen2_truth.py" ids "$oracles" "$out/ids.json"
python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids.json" --out "$out/prompts.json" \
  --source "the Qwen2 FP16 control (control-tokens.txt) and heldout (first 577 of heldout-ids.i64le)"
sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
  -v "$out:/out" -v "$ref:/llmp:ro" -v "/mnt/llm/checkpoints/hf/$ckpt:/ckpt:ro" "$hf_image" \
  python3 -I -B /llmp/logits_hf.py --model /ckpt --gguf "$gguf" --prompts /out/prompts.json \
  --dtype float32 --attn eager --checkpoint "$ckpt/$gguf" --image "llmp-hf-reference:20261103@$hf_image" \
  --out /out/truth-fp32.jsonl
python3 -I -B "$here/qwen2_truth.py" table "$oracles" "$out/truth-fp32.jsonl" "$repo/tests/unit/data/qwen2_fp16_truth.txt"
sha256sum "$out/truth-fp32.jsonl" "$repo/tests/unit/data/qwen2_fp16_truth.txt"
