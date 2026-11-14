#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G4's quality re-gate of VerifyEquivalenceGpu's gemma31 case (../prereg-verify.json):
# the golden's 2,048 IDs (../../m35-vq-verify-equivalence/golden/batch_sensitivity.json)
# scored teacher-forced through literal completions, by RUNTIME at prefill
# chunks of CHUNK rows (1: the one-row decode kernels; 4: the four-row verify
# kernels; 512 and 2048: the truth's geometries), into DUMP. On a Spark under
# `spark-job --gpu`; dumps under ~/.local/share/llmp/m35-g4/verify (outside Git).
#
#   run.sh RUNTIME CHUNK TAG      (history_rows 0: a 1-row chunk must not be smaller than a verify)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
runtime="$(realpath "${1:?RUNTIME}")" chunk="${2:?CHUNK}" tag="${3:?TAG}"
out="$HOME/.local/share/llmp/m35-g4/verify"
mkdir -p "$out"
if [[ ! -f "$out/prompts.json" ]]; then
  python3 -I -B -c "import json,sys; d=json.load(open(sys.argv[1])); json.dump({'golden': d['ids']}, open(sys.argv[2],'w'))" \
    "$repo/docs/experiments/m35-vq-verify-equivalence/golden/batch_sensitivity.json" "$out/ids.json"
  python3 -I -B "$repo/tools/reference/logits.py" prompts --ids-json "$out/ids.json" --out "$out/prompts.json" \
    --source "m35-vq-verify-equivalence golden batch_sensitivity.json ids (2,048)"
fi
store="$HOME/.local/share/llmp/u2-v1-artifacts"
artifact=090809981d2909085798273e665a0db58351a8e6029b13bc04ced857c9130943
rm -rf "$out/run-$tag"
F1_EXTRA_TOML="${F1_EXTRA_TOML:-history_rows=0}" python3 "$repo/docs/experiments/m35-qwen38-27b/native.py" serve --runtime "$runtime" --store "$store" \
  --artifact "$artifact" --out "$out/run-$tag" --slots 1 --context 4096 --chunk "$chunk" --alias gemma31 -- \
  bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
  "$repo/tools/reference/logits.py" --prompts "$out/prompts.json" --top-k 20 --engine llmpalooza \
  --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
  --checkpoint unsloth/gemma-4-31B-it-GGUF@c1ac76e9/gemma-4-31B-it-UD-Q4_K_XL.gguf --out "$out/$tag.jsonl"
rm -rf "$out/run-$tag/data"
grep -m1 "prefill_chunk" "$out/run-$tag/runtime.log" | cut -c1-200 || true
sha256sum "$out/$tag.jsonl"
