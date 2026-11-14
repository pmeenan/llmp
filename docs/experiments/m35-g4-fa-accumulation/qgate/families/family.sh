# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G4 (copied from ../../../m35-d3b-ggml-mmq/qgate/, with deepseek-iq2xxs added): the families' inputs for qgate.sh and run.sh, sourced with the family's
# name (speed_gate.py's): `deepseek` or `qwen38-gguf`. Sets repo, ref, out,
# models, model_file, ckpt, store, artifact, alias, extra (TOML lines for the
# model's table), bos_id, corpus, corpus_sha and the reference image's
# image_id, image_tag and pin.
# shellcheck shell=bash
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
ref="$repo/tools/reference"
share="$HOME/.local/share/llmp"
out="$share/m35-g4/qg2/$1"
corpus="$share/m36-baselines/inputs/corpus-1facc957.md"
corpus_sha=55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb
store="$share/artifacts"
published() {
  python3 -I -c "import sys; sys.path.insert(0, sys.argv[1]); import speed_gate; print(getattr(speed_gate, sys.argv[2]))" \
    "$repo/tools" "$1"
}
case "$1" in
  deepseek)
    models="$share/models/unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93/UD-Q2_K_XL"
    model_file="DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf"
    ckpt="unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93fb787c21338159b0af3318bb3f4d9768/UD-Q2_K_XL"
    artifact="$(published DSV4_V1)"
    alias=deepseek extra="" bos_id=0 ;;
  qwen38-gguf)
    models="$share/models/unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee/UD-IQ3_XXS"
    model_file="Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf"
    ckpt="unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66/UD-IQ3_XXS"
    artifact="$(published QWEN_GGUF_V1)"
    # speed_gate's qwen38-gguf configuration names the NVFP4 checkpoint's tokenizer files.
    tok="$share/models/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6"
    alias=qwen38gguf bos_id=248044
    extra="tokenizer = \"$tok/tokenizer.json\"\\nchat_template = \"$tok/chat_template.jinja\"\\n" ;;
  deepseek-iq2xxs)
    models="$share/models/antirez/deepseek-v4-gguf@f71f23d5"
    model_file="DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf"
    ckpt="antirez/deepseek-v4-gguf@f71f23d5/$model_file"
    artifact="$(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); k=next(k for k,v in d['names'].items() if v == 'deepseek-iq2xxs'); print(d['artifacts'][k])" "$repo/tests/unit/data/v1_frozen/v1-ids.json")"
    alias=deepseek extra="" bos_id=0 ;;
  *) echo "unknown family $1" >&2; exit 2 ;;
esac
image_id=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['image_id'])" "$ref/images/images.json")
image_tag=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['tag'])" "$ref/images/images.json")
pin=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['source_pin'])" "$ref/images/images.json")
