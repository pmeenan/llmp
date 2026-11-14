#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G4's copy of D3b's teacher-forced quality gate (../../prereg-pins.json, amendment 1):
# llama.cpp v0.6.0 (tools/reference/images/images.json `llamacpp`) is the
# independent truth on the same GGUF, through tools/reference/logits.py's
# llamacpp driver; llmp-runtime is scored with the openai driver (run.sh).
# Everything that loads weights runs on spark-b under `spark-job --gpu`. Raw
# output stays outside Git, under ~/.local/share/llmp/m35-d3b/qg/FAMILY.
#
#   qgate.sh prompts   FAMILY             prompts-depth2k.json (first 2,048 IDs) and
#                                         prompts-depth8k.json (first 8,192) of the standard
#                                         corpus, tokenized by the image's llama-tokenize (the
#                                         GGUF's own tokenizer and its default, no BOS)
#   qgate.sh reference FAMILY PHASE GEO   one reference dump; GEO is 512 (the governing
#                                         geometry: 512-row batches, flash attention on, written
#                                         to reference-PHASE.jsonl), b8, b64, b2048 or faoff
#                                         (reference-PHASE-GEO.jsonl)
#   qgate.sh variance  FAMILY PHASE       every ordered pair of the five geometries
#                                         (../../m35-qwen38-27b/variance.py --all-pairs)
#   qgate.sh bounds    FAMILY             bounds-FAMILY-PHASE.json by prereg.json's rule
#                                         (refuses to overwrite)
#
# FAMILY is speed_gate's `deepseek` (DeepSeek V4 Flash 0731 UD-Q2_K_XL, DSV4_V1) or
# `qwen38-gguf` (Qwen3.8 Flash Next UD-IQ3_XXS, QWEN_GGUF_V1). family.sh holds their inputs.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:?mode}" family="${2:?FAMILY}"
shift 2
# shellcheck source=family.sh
source "$here/family.sh" "$family"
mkdir -p "$out"
docker_common=(run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)"
               -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none)
case "$mode" in
  prompts)
    echo "$corpus_sha  $corpus" | sha256sum --check --quiet
    sudo -n docker "${docker_common[@]}" -v "$out:/out" -v "$models:/ckpt:ro" \
      -v "$corpus:/corpus.md:ro" --entrypoint /app/llama-tokenize "$image_id" \
      -m "/ckpt/$model_file" -f /corpus.md --ids --log-disable > "$out/corpus-ids.txt"
    python3 -I -B - "$out" "$bos_id" << 'EOF'
import ast, json, pathlib, sys
out, bos = pathlib.Path(sys.argv[1]), int(sys.argv[2])
ids = ast.literal_eval((out / "corpus-ids.txt").read_text().strip().splitlines()[-1])
print(f"corpus tokens {len(ids)}, first IDs {ids[:4]}, BOS {bos} present: {ids[0] == bos}")
for phase, count in (("depth2k", 2048), ("depth8k", 8192)):
    assert len(ids) >= count
    (out / f"ids-{phase}.json").write_text(json.dumps({phase: ids[:count]}))
EOF
    for p in depth2k depth8k; do
      python3 -I -B "$ref/logits.py" prompts --ids-json "$out/ids-$p.json" --out "$out/prompts-$p.json" \
        --source "corpus-1facc957.md (55381941..., the same bytes as m3-reference-corpus.txt), the GGUF's tokenizer via llama.cpp v0.6.0 llama-tokenize (its default: no BOS, the GGUF sets add_bos_token false), first IDs"
    done
    rm -f "$out/corpus-ids.txt"
    sha256sum "$out"/prompts-*.json ;;
  reference)
    phase="${1:?PHASE}" geo="${2:?GEO}"
    case "$geo" in
      512) suffix="" dumper=(--n-batch 512 --n-ubatch 512 --flash-attn on) ;;
      b8) suffix=-b8 dumper=(--n-batch 8 --n-ubatch 8 --flash-attn on) ;;
      b64) suffix=-b64 dumper=(--n-batch 64 --n-ubatch 64 --flash-attn on) ;;
      b2048) suffix=-b2048 dumper=(--n-batch 2048 --n-ubatch 2048 --flash-attn on) ;;
      faoff) suffix=-faoff dumper=(--n-batch 512 --n-ubatch 512 --flash-attn off) ;;
      *) echo "unknown geometry $geo" >&2; exit 2 ;;
    esac
    target="$out/reference-$phase$suffix.jsonl"
    [[ ! -e "$target" ]] || { echo "$target exists" >&2; exit 2; }
    sudo -n docker "${docker_common[@]}" --gpus all \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$models:/ckpt:ro" "$image_id" \
      python3 -I -B /llmp/logits.py llamacpp --binary /opt/llmp-reference/llamacpp_logits \
      --model "/ckpt/$model_file" --prompts "/out/prompts-$phase.json" --top-k 20 \
      --engine-pin "$pin" --checkpoint "$ckpt" --image "$image_tag@$image_id" \
      --out "/out/reference-$phase$suffix.jsonl" -- "${dumper[@]}"
    sha256sum "$target" ;;
  variance)
    phase="${1:?PHASE}"
    # prereg.json's missing_geometry: a geometry llama.cpp could not run is left out.
    dumps=()
    for suffix in "" -b8 -b64 -b2048 -faoff; do
      if [[ -f "$out/reference-$phase$suffix.jsonl" ]]; then dumps+=("$out/reference-$phase$suffix.jsonl")
      else echo "left out: reference-$phase$suffix.jsonl (no dump)"; fi
    done
    [[ ${#dumps[@]} -ge 3 ]] || { echo "fewer than three geometries" >&2; exit 2; }
    python3 -I -B "$repo/docs/experiments/m35-qwen38-27b/variance.py" --all-pairs \
      --json "$out/variance-$phase.json" "${dumps[@]}" ;;
  bounds)
    python3 -I -B - "$out" "$here" "$family" << 'PY'
import json, math, pathlib, sys
out, here, family = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
phases = [p for p in ("depth2k", "depth8k") if (out / f"variance-{p}.json").exists()]
prompts = {p: json.loads((out / f"prompts-{p}.json").read_text()) for p in phases}
for phase in phases:
    expected = sum(len(d["ids"]) - 1 for d in prompts[phase]["documents"])
    target = here / f"bounds-{family}-{phase}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    pairs = json.loads((out / f"variance-{phase}.json").read_text())["pairs"]
    n = round((1 + math.sqrt(1 + 4 * len(pairs))) / 2)
    assert n >= 3 and n * (n - 1) == len(pairs) and all(p["targets"] == expected for p in pairs), phase
    hard = max(len(p["hard"]) for p in pairs)
    mean = max(p["mean_abs_nll_diff"] for p in pairs)
    ppl = max(abs(p["ppl_delta_pct"]) for p in pairs)
    bounds = {"expected_targets": expected, "near_tie": 0.5,
              "max_hard_mismatches": max(1, 3 * hard),
              "max_abs_ppl_delta_pct": max(2.0, round(2 * ppl, 4)),
              "max_mean_abs_nll_diff": math.ceil(mean * 1.25 * 1000) / 1000}
    note = (f"G4 pin re-qualification (D3b's rule), {family}, phase {phase}, from llama.cpp v0.6.0's self-variance before "
            f"any native run (prereg.json's rule, F4's, over the {len(pairs)} ordered pairs of its {n} "
            f"geometries{'' if n == 5 else ', ' + str(5 - n) + ' left out as unrunnable'}): worst hard mismatches {hard}, worst mean |dNLL| {mean:.5f}, worst |PPL "
            f"change| {ppl:.4f}%.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
