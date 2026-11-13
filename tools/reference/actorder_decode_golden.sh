#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Produces OUT_DIR/actorder_decode.json and OUT_DIR/provenance.json
# (actorder_decode_golden.py) in the pinned quant reference image: CPU only, no network,
# archive read-only, the only writable mount OUT_DIR. Run on a Spark under
# `spark-job`; copy both files into
# docs/experiments/m35-f11b-actorder-decode/golden/ afterwards.
#
# Usage: tools/reference/actorder_decode_golden.sh OUT_DIR [HF_ROOT]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
registry="$here/images/images.json"
tag="$(python3 -c "import json,sys; e=json.load(open('$registry'))['quant']; print(e['tag'])")"
id="$(python3 -c "import json,sys; e=json.load(open('$registry'))['quant']; print(e['image_id'])")"
out_dir="$(realpath "${1:?usage: actorder_decode_golden.sh OUT_DIR [HF_ROOT]}")"
hf_root="${2:-/mnt/llm/checkpoints/hf}"
mkdir -p "$out_dir"
command="tools/reference/actorder_decode_golden.sh OUT_DIR $hf_root"
sudo -n docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,size=8g \
  --shm-size 4g --user "$(id -u):$(id -g)" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e LLMP_REFERENCE_HOST="$(hostname -s)" \
  -v "$hf_root:/hf:ro" -v "$here:/gen:ro" -v "$out_dir:/out" \
  "$id" \
  python -I -B /gen/actorder_decode_golden.py --out-dir /out --container "$tag@$id" \
    --command "$command" --hf-root /hf
