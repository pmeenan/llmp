#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# M6 F66's independent reference for Mistral Small 4 NVFP4's multi-row verify
# (docs/experiments/m6-f66-mistral4-formats): vLLM (the comparator M3.10
# measured the NVFP4 artifact against) scores F56's golden IDs (BOS and the
# corpus's first 1,023; every export shares Mistral's tokenizer) on the same
# NVFP4 checkpoint, teacher-forced through logits_vllm.py: one token a forward
# over its paged cache (the truth, as F56's one row a decode), 8- and 16-token
# forwards, and the whole sequence in one forward (its own batch sensitivity).
# On a Spark under `spark-job --gpu-functional`, offline (--network none,
# read-only root, the staged checkpoint read-only); WORK is the only writable
# mount.
#
#   mistral4_verify_vllm_golden.sh prompts WORK
#       WORK/prompts.json (llmp-logit-prompts/1) from F56's golden IDs
#   mistral4_verify_vllm_golden.sh score WORK CKPT_DIR
#       WORK/vllm-c{1,8,16,0}.jsonl (logits_vllm.py --chunk N, top 2)
#   mistral4_verify_vllm_golden.sh pack WORK OUT REPO@REVISION
#       OUT/verify_quality.json and provenance.json (mistral4_verify_chunk_golden.py)
set -euo pipefail
umask 077
mode="${1:?mode}" work="$(realpath "${2:?WORK}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
registry="$here/images/images.json"
tag="$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['vllm']['tag'])" "$registry")"
id="$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['vllm']['image_id'])" "$registry")"

case "$mode" in
  prompts)
    "$here/mistral4_verify_exl3_golden.sh" prompts "$work"
    ;;
  score)
    ckpt="$(realpath "${3:?CKPT_DIR}")"
    for chunk in 1 8 16 0; do
      docker run --rm --network none --gpus all --read-only --tmpfs /tmp:rw,exec,size=16g \
        --shm-size 8g --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
        -e VLLM_CACHE_ROOT=/tmp/vllm -v "$ckpt:/ckpt:ro" -v "$here:/llmp:ro" -v "$work:/out" \
        "$id" python3 -I -B /llmp/logits_vllm.py --model /ckpt --prompts /out/prompts.json \
          --checkpoint "$(basename "$ckpt")" --image "$tag@$id" --chunk "$chunk" --top-k 2 \
          --out "/out/vllm-c$chunk.jsonl"
    done
    ;;
  pack)
    python3 -I -B "$here/mistral4_verify_chunk_golden.py" --engine vllm --work "$work" \
      --out "${3:?OUT}" --checkpoint "${4:?REPO@REVISION}" --image "$tag@$id" \
      --command "tools/reference/mistral4_verify_vllm_golden.sh pack WORK OUT ${4} (after: prompts, score)"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
