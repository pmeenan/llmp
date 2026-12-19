#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# M6 F66's independent reference for Mistral Small 4 EXL3's multi-row verify
# (docs/experiments/m6-f66-mistral4-formats): ExLlamaV3, stock (the reference
# F8 held the EXL3 artifacts against), scores F56's golden IDs (BOS and the
# corpus's first 1,023; the GGUF and the EXL3 exports share Mistral's
# tokenizer) teacher-forced through logits_exl3.py: one token a cached forward
# (the truth, as F56's one row a decode), 8- and 16-token cached forwards, and
# one uncached forward of all 1,024 (its own batch sensitivity). On a Spark
# under `spark-job --gpu-functional`, offline (--network none, read-only root,
# the staged checkpoint read-only); WORK is the only writable mount.
#
#   mistral4_verify_exl3_golden.sh prompts WORK
#       WORK/prompts.json (llmp-logit-prompts/1) from F56's golden IDs
#   mistral4_verify_exl3_golden.sh score WORK CKPT_DIR
#       WORK/exl3-c{1,8,16,0}.jsonl (logits_exl3.py --chunk N, top 2)
#   mistral4_verify_exl3_golden.sh pack WORK OUT REPO@REVISION
#       OUT/verify_quality.json and provenance.json (mistral4_verify_chunk_golden.py)
set -euo pipefail
umask 077
mode="${1:?mode}" work="$(realpath "${2:?WORK}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
registry="$here/images/images.json"
tag="$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['exl3']['tag'])" "$registry")"
id="$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['exl3']['image_id'])" "$registry")"
golden_ids="$repo/docs/experiments/m6-f56-mistral4-verify/golden/verify_quality.json"

case "$mode" in
  prompts)
    python3 -I -B - "$golden_ids" "$work/prompts.json" <<'PY'
import json, sys
ids = json.load(open(sys.argv[1]))["ids"]
json.dump({"format": "llmp-logit-prompts/1", "source": "m6-f56-mistral4-verify golden ids",
           "documents": [{"id": "corpus", "ids": ids}]}, open(sys.argv[2], "w"))
PY
    ;;
  score)
    ckpt="$(realpath "${3:?CKPT_DIR}")"
    for chunk in 1 8 16 0; do
      docker run --rm --network none --gpus all --read-only --tmpfs /tmp:rw,exec,size=8g \
        --shm-size 4g --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
        -v "$ckpt:/ckpt:ro" -v "$here:/llmp:ro" -v "$work:/out" "$id" \
        python3 -I -B /llmp/logits_exl3.py --model /ckpt --prompts /out/prompts.json \
          --checkpoint "$(basename "$ckpt")" --image "$tag@$id" --chunk "$chunk" --top-k 2 \
          --out "/out/exl3-c$chunk.jsonl"
    done
    ;;
  pack)
    python3 -I -B "$here/mistral4_verify_chunk_golden.py" --engine exllamav3 --work "$work" --out "${3:?OUT}" \
      --checkpoint "${4:?REPO@REVISION}" --image "$tag@$id" \
      --command "tools/reference/mistral4_verify_exl3_golden.sh pack WORK OUT ${4} (after: prompts, score)"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
