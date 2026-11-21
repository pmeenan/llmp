#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NORMW-6's truth comparison for the Gemma 4 E4B QAT w4a16 compressed-tensors re-import (prereg.json,
# "e4b_qat_truth"): transformers on the staged checkpoint scores the same prompts the old and new
# native dumps scored, BF16 then FP32, in the pinned quant reference image (compressed-tensors
# installed), then logits.py compares each native dump to each truth. Run as one
# `spark-job --gpu-functional --mem 48G` job on the Spark that staged the checkpoint.
#
#   hf-e4b.sh IDENT_DIR     IDENT_DIR holds ids/prompts-short.json and old.jsonl, new.jsonl
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ref="$(cd "$here/../../../tools/reference" && pwd)"
d="${1:?IDENT_DIR}"
ckpt=google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa2357fb2bad8c51699a7558a4d1a965bb
tag="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['quant']['tag'])" "$ref/images/images.json")"
img="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['quant']['image_id'])" "$ref/images/images.json")"
mkdir -p "$d/hf"
cp -n "$d/ids/prompts-short.json" "$d/hf/"
for dt in bfloat16 float32; do
  docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all --shm-size 8g \
    -v "$d/hf:/out" -v "$ref:/llmp:ro" -v "/mnt/llm/checkpoints/hf/$ckpt:/ckpt:ro" "$img" \
    python -I -B /llmp/logits_hf.py --model /ckpt --prompts /out/prompts-short.json \
    --dtype "$dt" --attn default --checkpoint "$ckpt" --image "$tag@$img" --out "/out/reference-$dt.jsonl"
done
cat > "$d/hf/bounds-open.json" <<'J'
{"format": "llmp-logit-bounds/1", "bounds": {"expected_targets": 1023, "near_tie": 0.5, "max_hard_mismatches": 1023}}
J
for dt in bfloat16 float32; do for arm in old new; do
  python3 -I -B "$ref/logits.py" compare --candidate "$d/$arm.jsonl" --reference "$d/hf/reference-$dt.jsonl" \
    --bounds "$d/hf/bounds-open.json" --report "$d/hf/compare-$arm-vs-$dt.json" --json > /dev/null || true
  python3 -I -B -c "import json,sys;r=json.load(open(sys.argv[1]))['result'];print(sys.argv[2],sys.argv[3],'mean|dNLL|',round(r['mean_abs_nll_diff'],5),'hard',r['hard_mismatches'],'near',r['near_tie_mismatches'],'ppl%',round(r['ppl_delta_pct'],4),'max',round(r['max_abs_nll_diff'],4))" "$d/hf/compare-$arm-vs-$dt.json" "$arm" "vs-$dt"
done; done
