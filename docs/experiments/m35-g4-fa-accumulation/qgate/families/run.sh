#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G4's copy of D3b's native side of the quality gate, on a Spark under
# `spark-job --gpu`: serves RUNTIME (one slot, F16 K/V, CHUNK-row prefill
# chunks, the family's published v1 artifact), scores prompts-PHASE.json with
# logits.py's openai driver into native-PHASE-TAG-cCHUNK.jsonl, deletes the
# run's state directory, and compares the dump with the governing reference
# (reference-PHASE.jsonl: llama.cpp, 512-row batches, flash attention on)
# under bounds-FAMILY-PHASE.json. The other four reference geometries are
# compared too, for information (prereg.json: only the governing comparison
# decides). Prints the bounds' and runtime's SHA-256 first.
#
#   run.sh FAMILY PHASE RUNTIME TAG CHUNK
#       FAMILY deepseek | qwen38-gguf; PHASE depth2k | depth8k; TAG names the build (old, new)
#
# Exit status: 0 when the governing comparison passes, 1 when it fails, other on error.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
family="${1:?FAMILY}" phase="${2:?PHASE}" runtime="$(realpath "${3:?RUNTIME}")" tag="${4:?TAG}" chunk="${5:?CHUNK}"
# shellcheck source=family.sh
source "$here/family.sh" "$family"
bounds="$here/bounds-$family-$phase.json"
name="native-$phase-$tag-c$chunk"
[[ -f "$bounds" && -f "$out/reference-$phase.jsonl" ]] || { echo "no bounds or reference for $family $phase" >&2; exit 2; }
[[ ! -e "$out/$name.jsonl" ]] || { echo "$out/$name.jsonl exists" >&2; exit 2; }
echo "family $family phase $phase artifact $artifact chunk $chunk"
sha256sum "$bounds" "$runtime" "$out/prompts-$phase.json" "$out/reference-$phase.jsonl"
rm -rf "$out/$name-run"
F1_EXTRA_TOML="$extra" python3 "$repo/docs/experiments/m35-qwen38-27b/native.py" serve \
  --runtime "$runtime" --store "$store" --artifact "$artifact" --out "$out/$name-run" --slots 1 \
  --context 10240 --chunk "$chunk" --alias "$alias" -- \
  bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
  "$ref/logits.py" --prompts "$out/prompts-$phase.json" --top-k 20 --engine llmpalooza \
  --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
  --checkpoint "$ckpt" --out "$out/$name.jsonl"
rm -rf "$out/$name-run/data"
sha256sum "$out/$name.jsonl"
summary() {
  python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL','targets',r['targets'],'ppl_delta_pct',round(r['ppl_delta_pct'],4),'mean_abs_dnll',round(r['mean_abs_nll_diff'],5),'hard',r['hard_mismatches'],'near_tie',r['near_tie_mismatches'])" "$1" "$2"
}
status=0
python3 -I -B "$ref/logits.py" compare --candidate "$out/$name.jsonl" \
  --reference "$out/reference-$phase.jsonl" --bounds "$bounds" \
  --report "$out/compare-$name.json" --json > /dev/null || status=$?
[[ -f "$out/compare-$name.json" ]] || { echo "compare wrote no report" >&2; exit 2; }
summary "$out/compare-$name.json" "GOVERNING $family $phase $tag c$chunk vs reference-512:"
for geo in b8 b64 b2048 faoff; do
  [[ -f "$out/reference-$phase-$geo.jsonl" ]] || continue  # G4: the informational geometries only where dumped
  python3 -I -B "$ref/logits.py" compare --candidate "$out/$name.jsonl" \
    --reference "$out/reference-$phase-$geo.jsonl" --bounds "$bounds" \
    --report "$out/compare-$name-vs-$geo.json" --json > /dev/null || true
  summary "$out/compare-$name-vs-$geo.json" "  info vs reference-$geo:"
done
exit $status
