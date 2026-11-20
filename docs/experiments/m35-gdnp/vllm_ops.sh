#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# vllm_ops.py inside the vLLM reference image (under `spark-job --gpu`); arguments go to it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ref="$here/../../../tools/reference"
img=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['vllm']['image_id'])" "$ref/images/images.json")
exec sudo -n docker run --rm --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,size=8g \
  --network none --gpus all -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -v "$here:/exp:ro" \
  --entrypoint python3 "$img" /exp/vllm_ops.py "$@"
