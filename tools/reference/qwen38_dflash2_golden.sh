#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Produces OUT_DIR/dflash2_logits.json and OUT_DIR/provenance.json
# (qwen38_dflash2_golden.py) in the pinned llama.cpp reference image: GPU, no
# network, read-only root, the revision mounted read-only at its archive path
# (HF_ROOT: the archive's hf/, or a staged copy of the revision mounted in
# its place), the only writable mount OUT_DIR. Run on a Spark under
# `spark-job --gpu`; copy both files into
# docs/experiments/m35-qwen38-27b-dflash2/golden/ afterwards.
#
# Usage: tools/reference/qwen38_dflash2_golden.sh OUT_DIR IDS.i32 [REVISION_DIR]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
registry="$here/images/images.json"
field() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['llamacpp'][sys.argv[2]])" "$registry" "$1"; }
out_dir="$(realpath "${1:?usage: qwen38_dflash2_golden.sh OUT_DIR IDS.i32 [REVISION_DIR]}")"
ids="$(realpath "${2:?IDS.i32}")"
rev=ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747
revision_dir="$(realpath "${3:-/mnt/llm/checkpoints/hf/$rev}")"
mkdir -p "$out_dir"
command="tools/reference/qwen38_dflash2_golden.sh OUT_DIR IDS.i32 $revision_dir"
sudo -n docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,size=8g --gpus all \
  --user "$(id -u):$(id -g)" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e LLMP_REFERENCE_HOST="$(hostname -s)" \
  -v "$revision_dir:/hf/$rev:ro" -v "$here:/gen:ro" -v "$out_dir:/out" -v "$ids:/ids.i32:ro" \
  "$(field image_id)" \
  python3 -I -B /gen/qwen38_dflash2_golden.py --out-dir /out --container "$(field tag)@$(field image_id)" \
    --command "$command" --hf-root /hf --ids /ids.i32 --source-pin "$(field source_pin)"
