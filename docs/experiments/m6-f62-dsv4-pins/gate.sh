#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# M6 F62's quality re-gate of the DeepSeek V4 frozen pins (prereg.json): G4's
# copy of D3b's teacher-forced gate (../m35-g4-fa-accumulation/qgate/families/,
# whose family.sh names the inputs), against the current pinned llama.cpp
# reference (tools/reference/images/images.json `llamacpp`), with bounds
# re-derived from that reference's own five-geometry spread before any native
# run. On spark-b (the artifacts' host); everything that loads weights under
# spark-job. Raw output stays outside Git, under ~/.local/share/llmp/m6-f62/FAMILY.
#
#   gate.sh FAMILY prompts                      prompts-depth2k.json (the corpus's first
#                                               2,048 IDs, the GGUF's tokenizer, no BOS)
#   gate.sh FAMILY reference                    the five geometries: 512 (governing), b8,
#                                               b64, b2048, faoff
#   gate.sh FAMILY bounds                       bounds-FAMILY.json here by G4's rule
#                                               (refuses to overwrite)
#   gate.sh FAMILY native RUNTIME TAG CHUNK     llmp-runtime (one slot, F16 K/V, CHUNK-row
#                                               prefill chunks), compared with every
#                                               geometry; exit 1 when the governing one fails
#
# FAMILY is family.sh's `deepseek` (UD-Q2_K_XL, DSV4_V1) or `deepseek-iq2xxs`.
# F62_DRAFTER=ID (added after review) serves the target with that drafter attached
# (`drafter`, `speculation = true`), so the scored prefill runs the drafter-attached plan.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
family="${1:?FAMILY}" mode="${2:?mode}"
shift 2
# shellcheck source=../m35-g4-fa-accumulation/qgate/families/family.sh
source "$here/../m35-g4-fa-accumulation/qgate/families/family.sh" "$family"
out="$share/m6-f62/$family"
corpus="$share/corpus/m3-reference-corpus.txt"  # the same bytes as corpus-1facc957.md
mkdir -p "$out"
docker_common=(run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)"
               -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none)
summary() {
  python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));r=d['result'];print(sys.argv[2],'pass' if d['pass'] else 'FAIL','targets',r['targets'],'ppl',round(r['candidate']['ppl'],4),round(r['reference']['ppl'],4),'ppl_delta_pct',round(r['ppl_delta_pct'],4),'mean_abs_dnll',round(r['mean_abs_nll_diff'],5),'max',round(r['max_abs_nll_diff'],4),'hard',r['hard_mismatches'],'near_tie',r['near_tie_mismatches'],'top1',round(r['top1_agreement'],4))" "$1" "$2"
}
case "$mode" in
  prompts)
    echo "$corpus_sha  $corpus" | sha256sum --check --quiet
    docker "${docker_common[@]}" -v "$out:/out" -v "$models:/ckpt:ro" \
      -v "$corpus:/corpus.md:ro" --entrypoint /app/llama-tokenize "$image_id" \
      -m "/ckpt/$model_file" -f /corpus.md --ids --log-disable > "$out/corpus-ids.txt"
    python3 -I -B - "$out" "$bos_id" << 'EOF'
import ast, json, pathlib, sys
out, bos = pathlib.Path(sys.argv[1]), int(sys.argv[2])
ids = ast.literal_eval((out / "corpus-ids.txt").read_text().strip().splitlines()[-1])
print(f"corpus tokens {len(ids)}, first IDs {ids[:4]}, BOS {bos} present: {ids[0] == bos}")
(out / "ids-depth2k.json").write_text(json.dumps({"depth2k": ids[:2048]}))
EOF
    python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-depth2k.json" --out "$out/prompts-depth2k.json" \
      --source "m3-reference-corpus.txt (55381941...), the GGUF's tokenizer via the pinned llama.cpp reference's llama-tokenize (no BOS), first 2,048 IDs"
    rm -f "$out/corpus-ids.txt"
    sha256sum "$out/prompts-depth2k.json" ;;
  reference)
    for geo in 512 b8 b64 b2048 faoff; do
      case "$geo" in
        512) suffix="" dumper=(--n-batch 512 --n-ubatch 512 --flash-attn on) ;;
        b8) suffix=-b8 dumper=(--n-batch 8 --n-ubatch 8 --flash-attn on) ;;
        b64) suffix=-b64 dumper=(--n-batch 64 --n-ubatch 64 --flash-attn on) ;;
        b2048) suffix=-b2048 dumper=(--n-batch 2048 --n-ubatch 2048 --flash-attn on) ;;
        faoff) suffix=-faoff dumper=(--n-batch 512 --n-ubatch 512 --flash-attn off) ;;
      esac
      target="$out/reference-depth2k$suffix.jsonl"
      if [[ -e "$target" ]]; then echo "kept $target"; continue; fi
      docker "${docker_common[@]}" --gpus all \
        -v "$out:/out" -v "$ref:/llmp:ro" -v "$models:/ckpt:ro" "$image_id" \
        python3 -I -B /llmp/logits.py llamacpp --binary /opt/llmp-reference/llamacpp_logits \
        --model "/ckpt/$model_file" --prompts /out/prompts-depth2k.json --top-k 20 \
        --engine-pin "$pin" --checkpoint "$ckpt" --image "$image_tag@$image_id" \
        --out "/out/reference-depth2k$suffix.jsonl" -- "${dumper[@]}"
      sha256sum "$target"
    done ;;
  bounds)
    target="$here/bounds-$family.json"
    [[ ! -e "$target" ]] || { echo "$target exists: bounds are never rewritten" >&2; exit 2; }
    python3 -I -B "$repo/docs/experiments/m35-qwen38-27b/variance.py" --all-pairs \
      --json "$out/variance-depth2k.json" "$out"/reference-depth2k{,-b8,-b64,-b2048,-faoff}.jsonl
    python3 -I -B - "$out" "$target" "$family" "$pin" << 'PY'
import json, math, pathlib, sys
out, target, family, pin = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
pairs = json.loads((out / "variance-depth2k.json").read_text())["pairs"]
assert len(pairs) == 20 and all(p["targets"] == 2047 for p in pairs)
hard = max(len(p["hard"]) for p in pairs)
mean = max(p["mean_abs_nll_diff"] for p in pairs)
ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
bounds = {"expected_targets": 2047, "near_tie": 0.5, "max_hard_mismatches": max(1, 3 * hard),
          "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
          "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
note = (f"M6 F62 pin re-gate (G4's rule), {family}, depth2k, from {pin}'s own five-geometry spread "
        f"before any native run (20 ordered pairs): worst hard mismatches {hard}, worst mean |dNLL| "
        f"{mean:.5f}, worst |PPL change| {ppl:.4f}%.")
target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds}, indent=1) + "\n")
print(target.name, bounds)
PY
    sha256sum "$target" ;;
  native)
    runtime="$(realpath "${1:?RUNTIME}")" tag="${2:?TAG}" chunk="${3:?CHUNK}"
    bounds="$here/bounds-$family.json" name="native-$tag-c$chunk"
    [[ -f "$bounds" && -f "$out/reference-depth2k.jsonl" ]] || { echo "no bounds or reference" >&2; exit 2; }
    if [[ -n "${F62_DRAFTER:-}" ]]; then extra+="drafter = \"$F62_DRAFTER\"\\nspeculation = true\\n"; fi
    echo "family $family artifact $artifact chunk $chunk drafter ${F62_DRAFTER:-none}"
    sha256sum "$bounds" "$runtime" "$out/prompts-depth2k.json" "$out/reference-depth2k.jsonl"
    rm -rf "$out/$name-run" "$out/$name.jsonl"
    F1_EXTRA_TOML="$extra" python3 "$repo/docs/experiments/m35-qwen38-27b/native.py" serve \
      --runtime "$runtime" --store "$store" --artifact "$artifact" --out "$out/$name-run" --slots 1 \
      --context 10240 --chunk "$chunk" --alias "$alias" -- \
      bash -c 'exec python3 -I -B "$0" openai --base "$LLMP_BASE" --model "$LLMP_MODEL" "$@"' \
      "$ref/logits.py" --prompts "$out/prompts-depth2k.json" --top-k 20 --engine llmpalooza \
      --engine-pin "llmp-runtime $(sha256sum "$runtime" | cut -c1-64)" \
      --checkpoint "$ckpt" --out "$out/$name.jsonl"
    rm -rf "$out/$name-run/data"
    sha256sum "$out/$name.jsonl"
    status=0
    for geo in "" -b8 -b64 -b2048 -faoff; do
      report="$out/compare-$name-vs${geo:--512}.json"
      rc=0
      python3 -I -B "$ref/logits.py" compare --candidate "$out/$name.jsonl" \
        --reference "$out/reference-depth2k$geo.jsonl" --bounds "$bounds" \
        --report "$report" --json > /dev/null || rc=$?
      [[ -f "$report" ]] || { echo "compare wrote no report" >&2; exit 2; }
      if [[ -z "$geo" ]]; then status=$rc; summary "$report" "GOVERNING $family $tag c$chunk vs 512:"
      else summary "$report" "  info vs ${geo#-}:"; fi
    done
    exit $status ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
