#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The chat-template fixtures (README.md section 8): transformers 5.22.1
# (llmp-hf-reference:20261103) renders render_fixture.py's conversations with the
# GGUF's template and with the checkpoint's own (chat_template.jinja of the
# NVFP4 repo, the tokenizer's files too), read from the archive read-only.
#
#   template.sh OUT          writes OUT/muse-glimmer-gguf.json and OUT/muse-glimmer.json
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="${1:?OUT}"
mkdir -m 700 -p "$out"
ckpt=$(ls -d /mnt/llm/checkpoints/hf/nvidia/Muse-Glimmer-30B-NVFP4@47818374*)
gguf="$HOME/.local/share/llmp/models/meta-models/Muse-Glimmer-30B-GGUF@70bf1b61/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
python3 -I -B "$here/extract_template.py" "$gguf" "$out/gguf.jinja"
cp "$ckpt/chat_template.jinja" "$out/checkpoint.jinja"
sha256sum "$out/gguf.jinja" "$out/checkpoint.jinja"
image=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['hf']['image_id'])" "$repo/tools/reference/images/images.json")
run=(sudo -n docker run --rm --network none --read-only --tmpfs /tmp:rw,size=2g --user "$(id -u):$(id -g)"
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -v "$ckpt:/ckpt:ro" -v "$here:/gen:ro" -v "$out:/out"
  -v "$repo/tests/unit/data/chat/qwen3.8.json:/base.json:ro" --entrypoint python3 "$image")
"${run[@]}" -I -B /gen/render_fixture.py --template /out/gguf.jinja --tokenizer /ckpt --base /base.json \
  --out /out/muse-glimmer-gguf.json --name muse-glimmer-gguf --compare-template /out/checkpoint.jinja
"${run[@]}" -I -B /gen/render_fixture.py --template /out/checkpoint.jinja --tokenizer /ckpt --base /base.json \
  --out /out/muse-glimmer.json --name muse-glimmer
