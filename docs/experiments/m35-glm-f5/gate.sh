#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# GLM-F5's q8_0 KV quality gate (prereg.json), adapted from ../m35-kvq4/gate.sh, through F1's
# scripts (../m35-qwen38-27b/qgate.sh, native.py, job.sh) with ../m35-glm-4-7-flash/env.sh.
# Dumps go to $LLMP_QG_DATA/qg (outside Git), named kvq8-*.
#
#   gate.sh ref PHASE G [TAG DUMPER_ARGS...]
#                                     R_g: llamacpp_logits with K and V Q8_0, batch = ubatch = G,
#                                     flash attention on, in the pinned image (the dumper is
#                                     compiled inside it from tools/reference/llamacpp_logits.cc
#                                     with the Dockerfile's command line; the image is unchanged);
#                                     with TAG, the given dumper arguments replace the cache type
#                                     (a K-only or V-only arm: --cache-type-k q8_0) and the
#                                     dump is kvq8-reference-PHASE-TAG.jsonl
#   gate.sh native PHASE ARM   llmp-runtime, 512-row chunks, one slot; ARM n8 = q8_0 (the decision tree's diagnostic), n4 = [models.*]
#                                     kv_cache_encoding = "q8_0", n16 = the key absent (default F16)
#   gate.sh measure PHASE NAME CANDIDATE.jsonl
#                                     logits.py compare of CANDIDATE against T (the governing
#                                     reference-PHASE.jsonl), measurement-only bounds, into
#                                     kvq8-compare-PHASE-NAME.json
#   gate.sh bounds             bounds-FAMILY-{short,depth}.json from the R_g reports, by
#                                     prereg.json's rule (refuses to overwrite)
#   gate.sh check PHASE ARM    N8 or N16 against T with bounds-PHASE.json
#   gate.sh plans ARM NAME    one short chat turn with --debug-plans at that K/V encoding: the plan's
#                                     attention recipes (confirms ggml.flash_attn_ext.mma_mla over llmp.kv_decode.f16 for the latent cache)
#   gate.sh speed ARM NAME     one C1 decode speed reading at 8,192 deep (job.sh/bench.py)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
f1="$here/../m35-qwen38-27b"
ref="$repo/tools/reference"
family=glm mode="${1:?mode}"
shift 1
famdir="$here/../m35-glm-4-7-flash"
# shellcheck disable=SC1091
source "$famdir/env.sh"
export LLMP_QG_STORE="$HOME/.local/share/llmp/artifacts"
out="$LLMP_QG_DATA/qg"
image_id=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['image_id'])" "$ref/images/images.json")
image_tag=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['tag'])" "$ref/images/images.json")
pin=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['source_pin'])" "$ref/images/images.json")
case "$mode" in
  ref)
    phase="${1:?PHASE}" g="${2:?G}"
    name="q8-b$g" cache=(--cache-type q8_0)
    if [[ $# -gt 2 ]]; then name="$3"; shift 3; cache=("$@"); fi
    mkdir -p "$out/kvbin"
    cp "$ref/llamacpp_logits.cc" "$out/kvbin/llamacpp_logits.cc"
    sudo -n docker run --rm --read-only --tmpfs /tmp:rw,exec,size=8g --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --network none --gpus all \
      -v "$out:/out" -v "$ref:/llmp:ro" -v "$LLMP_QG_MODELS:/ckpt:ro" --entrypoint /bin/bash "$image_id" -c '
        set -e
        g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -Werror \
          -I/opt/llama-src/include -I/opt/llama-src/ggml/include \
          /out/kvbin/llamacpp_logits.cc -L/app -Wl,-rpath,/app \
          -lllama -lggml -lggml-base -o /out/kvbin/llamacpp_logits
        exec python3 -I -B /llmp/logits.py llamacpp --binary /out/kvbin/llamacpp_logits \
          --model "/ckpt/$0" --prompts "/out/prompts-$1.json" --top-k 20 \
          --engine-pin "$2" --checkpoint "$3" --image "$4" \
          --out "/out/kvq8-reference-$1-$6.jsonl" -- \
          --n-batch "$5" --n-ubatch "$5" --flash-attn on "${@:7}"' \
      "$LLMP_QG_MODEL_FILE" "$phase" "$pin" "$LLMP_QG_CKPT" "$image_tag@$image_id" "$g" "$name" "${cache[@]}"
    sha256sum "$out/kvq8-reference-$phase-$name.jsonl" ;;
  native)
    phase="${1:?PHASE}" arm="${2:?ARM}"
    case "$arm" in n8) export F1_KV_ENCODING=q8_0 ;; n16) export F1_KV_ENCODING= ;; *) exit 2 ;; esac
    "$f1/qgate.sh" native "$out" "$phase" 512 "-kvq8-$arm" ;;
  measure)
    phase="${1:?PHASE}" name="${2:?NAME}" cand="${3:?CANDIDATE}"
    mkdir -p "$out/kvbin"
    echo '{"format":"llmp-logit-bounds/1","bounds":{"expected_targets":'"$([[ $phase == short ]] && echo 1023 || echo 9215)"',"near_tie":0.5,"max_hard_mismatches":1000000}}' \
      > "$out/kvbin/measure-$phase.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$cand" --reference "$out/reference-$phase.jsonl" \
      --bounds "$out/kvbin/measure-$phase.json" --report "$out/kvq8-compare-$phase-$name.json" > /dev/null
    python3 - "$out/kvq8-compare-$phase-$name.json" "$name" << 'PY'
import json, sys
r = json.load(open(sys.argv[1]))["result"]
print(sys.argv[2], "h", r["hard_mismatches"], "a", round(r["mean_abs_nll_diff"], 5), "p", round(r["ppl_delta_pct"], 4),
      "ppl", round(r["candidate"]["ppl"], 4), "T", round(r["reference"]["ppl"], 4), "near", r["near_tie_mismatches"])
PY
    ;;
  bounds)
    python3 -I -B - "$out" "$here" "$famdir" "$family" << 'PY'
import json, math, pathlib, sys
out, here, famdir, family = (pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]),
                             pathlib.Path(sys.argv[3]), sys.argv[4])
for phase, expected in (("short", 1023), ("depth", 9215)):
    target = here / f"bounds-{phase}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    f16 = json.loads((famdir / f"bounds-{phase}.json").read_text())["bounds"]
    reports = sorted(out.glob(f"kvq8-compare-{phase}-R*.json"))
    rs = [json.loads(p.read_text())["result"] for p in reports]
    assert rs and all(r["targets"] == expected for r in rs)
    assert any(p.name.endswith("-R512.json") for p in reports)
    h = max(r["hard_mismatches"] for r in rs)
    a = max(r["mean_abs_nll_diff"] for r in rs)
    p = max(r["ppl_delta_pct"] for r in rs)
    bounds = {"expected_targets": expected, "near_tie": 0.5,
              "max_hard_mismatches": h + f16["max_hard_mismatches"],
              "max_ppl_increase_pct": math.ceil((p + f16["max_abs_ppl_delta_pct"]) * 1e4) / 1e4,
              "max_mean_abs_nll_diff": math.ceil((a + f16["max_mean_abs_nll_diff"]) * 1000) / 1000}
    note = (f"GLM-F5 q8_0 KV, {family}, phase {phase}, from llama.cpp's own Q8_0 K/V cost against its F16 truth "
            f"(prereg.json's rule over {', '.join(p.stem.split('-')[-1] for p in reports)}): worst hard {h}, "
            f"worst mean |dNLL| {a:.5f}, worst signed PPL change {p:.4f}%; plus the family's F16 bounds "
            f"(hard {f16['max_hard_mismatches']}, mean |dNLL| {f16['max_mean_abs_nll_diff']}, "
            f"|PPL change| {f16['max_abs_ppl_delta_pct']}%). Written before any native q8_0 run.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  check)
    phase="${1:?PHASE}" arm="${2:?ARM}"
    sha256sum "$here/bounds-$phase.json" "$repo/build/spark-native/src/runtime/llmp-runtime" \
      "$out/reference-$phase.jsonl"
    python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$phase-kvq8-$arm.jsonl" \
      --reference "$out/reference-$phase.jsonl" --bounds "$here/bounds-$phase.json" \
      --report "$out/kvq8-compare-$phase-$arm.json" ;;
  plans)
    arm="${1:?ARM}" name="${2:?NAME}" dir="$LLMP_QG_DATA/$name"
    case "$arm" in n8) kv='kv_cache_encoding = "q8_0"' ;; *) kv="" ;; esac
    mkdir -p "$dir"
    printf 'schema_version = 2\n[storage]\ndata_dir = "%s/data"\ninstalled = "%s/store"\n[models.%s]\nartifact = "%s"\ncontext = 8192\nprefill_chunk = 512\nmax_slots = 1\n%s\n' \
      "$dir" "$LLMP_QG_DATA" "$LLMP_QG_ALIAS" "$LLMP_QG_ARTIFACT" "$kv" > "$dir/node.toml"
    head -c 6000 "$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt" > "$dir/prompt.txt"
    "$repo/build/spark-native/src/runtime/llmp-runtime" --config "$dir/node.toml" --anchor "$dir/enrollment" \
      chat --debug-plans --plain --max-tokens 4 --turn "$LLMP_QG_ALIAS" "$(cat "$dir/prompt.txt")" \
      > "$dir/chat.out" 2> "$dir/chat.log" || true
    rm -rf "$dir/data"
    grep -c "llmp.kv_decode.f16" "$dir/chat.log" || true
    grep -c "llmp.kv_decode.f16" "$dir/chat.log" || true
    grep -oE "ggml\.flash_attn_ext\.[a-z0-9_]+|attention[a-z_.]*dense[a-z_.0-9]*" "$dir/chat.log" | sort | uniq -c ;;
  speed)
    arm="${1:?ARM}" name="${2:?NAME}"
    case "$arm" in n8) export F1_KV_ENCODING=q8_0 ;; n16) export F1_KV_ENCODING= ;; *) exit 2 ;; esac
    exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 40960 -- \
      speed --depths 8192,32768 --repeats 2 --warmup --gen-long 512 --ids "$LLMP_QG_DATA/ids2/ids.i32" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
