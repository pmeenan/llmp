#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# KVQ4's quality gate (prereg.json) on spark-b, through F1's scripts
# (../m35-qwen38-27b/qgate.sh, native.py, job.sh) with each family's inputs
# (../m35-muse-glimmer-30b/env.sh, ../m35-gpt-oss-120b/env.sh). Dumps go to
# the family's $LLMP_QG_DATA/qg (outside Git), named kvq4-*.
#
#   gate.sh FAMILY ref PHASE G [TAG DUMPER_ARGS...]
#                                     R_g: llamacpp_logits with K and V Q4_0, batch = ubatch = G,
#                                     flash attention on, in the pinned image (the dumper is
#                                     compiled inside it from tools/reference/llamacpp_logits.cc
#                                     with the Dockerfile's command line; the image is unchanged);
#                                     with TAG, the given dumper arguments replace the cache type
#                                     (KVQ4-2's K-only and V-only arms: --cache-type-k q4_0) and the
#                                     dump is kvq4-reference-PHASE-TAG.jsonl
#   gate.sh FAMILY native PHASE ARM   llmp-runtime, 512-row chunks, one slot; ARM n8 = q8_0 (the decision tree's diagnostic), n4 = [models.*]
#                                     kv_cache_encoding = "q4_0", n16 = the key absent (default F16)
#   gate.sh FAMILY measure PHASE NAME CANDIDATE.jsonl
#                                     logits.py compare of CANDIDATE against T (the governing
#                                     reference-PHASE.jsonl), measurement-only bounds, into
#                                     kvq4-compare-PHASE-NAME.json
#   gate.sh FAMILY bounds             bounds-FAMILY-{short,depth}.json from the R_g reports, by
#                                     prereg.json's rule (refuses to overwrite)
#   gate.sh FAMILY check PHASE ARM    N4 or N16 against T with bounds-FAMILY-PHASE.json
#   gate.sh FAMILY plans ARM NAME    one short chat turn with --debug-plans at that K/V encoding: the plan's
#                                     attention recipes (confirms ggml.flash_attn_ext.vec_q4_0; round 2: llmp.kv_decode.f16)
#   gate.sh FAMILY speed ARM NAME     one C1 decode speed reading at 8,192 deep (job.sh/bench.py)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
f1="$here/../m35-qwen38-27b"
ref="$repo/tools/reference"
family="${1:?FAMILY muse|gptoss}" mode="${2:?mode}"
shift 2
case "$family" in
  muse) famdir="$here/../m35-muse-glimmer-30b" ;;
  gptoss) famdir="$here/../m35-gpt-oss-120b" ;;
  *) echo "unknown family $family" >&2; exit 2 ;;
esac
# shellcheck disable=SC1091
source "$famdir/env.sh"
out="$LLMP_QG_DATA/qg"
image_id=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['image_id'])" "$ref/images/images.json")
image_tag=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['tag'])" "$ref/images/images.json")
pin=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['llamacpp']['source_pin'])" "$ref/images/images.json")
case "$mode" in
  ref)
    phase="${1:?PHASE}" g="${2:?G}"
    name="q4-b$g" cache=(--cache-type q4_0)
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
          --out "/out/kvq4-reference-$1-$6.jsonl" -- \
          --n-batch "$5" --n-ubatch "$5" --flash-attn on "${@:7}"' \
      "$LLMP_QG_MODEL_FILE" "$phase" "$pin" "$LLMP_QG_CKPT" "$image_tag@$image_id" "$g" "$name" "${cache[@]}"
    sha256sum "$out/kvq4-reference-$phase-$name.jsonl" ;;
  native)
    phase="${1:?PHASE}" arm="${2:?ARM}"
    case "$arm" in n4) export F1_KV_ENCODING=q4_0 ;; n8) export F1_KV_ENCODING=q8_0 ;; n16) export F1_KV_ENCODING= ;; *) exit 2 ;; esac
    "$f1/qgate.sh" native "$out" "$phase" 512 "-kvq4-$arm" ;;
  measure)
    phase="${1:?PHASE}" name="${2:?NAME}" cand="${3:?CANDIDATE}"
    mkdir -p "$out/kvbin"
    echo '{"format":"llmp-logit-bounds/1","bounds":{"expected_targets":'"$([[ $phase == short ]] && echo 1023 || echo 9215)"',"near_tie":0.5,"max_hard_mismatches":1000000}}' \
      > "$out/kvbin/measure-$phase.json"
    python3 -I -B "$ref/logits.py" compare --candidate "$cand" --reference "$out/reference-$phase.jsonl" \
      --bounds "$out/kvbin/measure-$phase.json" --report "$out/kvq4-compare-$phase-$name.json" > /dev/null
    python3 - "$out/kvq4-compare-$phase-$name.json" "$name" << 'PY'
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
    target = here / f"bounds-{family}-{phase}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    f16 = json.loads((famdir / f"bounds-{phase}.json").read_text())["bounds"]
    reports = sorted(out.glob(f"kvq4-compare-{phase}-R*.json"))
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
    note = (f"KVQ4, {family}, phase {phase}, from llama.cpp's own Q4_0 K/V cost against its F16 truth "
            f"(prereg.json's rule over {', '.join(p.stem.split('-')[-1] for p in reports)}): worst hard {h}, "
            f"worst mean |dNLL| {a:.5f}, worst signed PPL change {p:.4f}%; plus the family's F16 bounds "
            f"(hard {f16['max_hard_mismatches']}, mean |dNLL| {f16['max_mean_abs_nll_diff']}, "
            f"|PPL change| {f16['max_abs_ppl_delta_pct']}%). Written before any native Q4_0 run.")
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds},
                                 indent=1) + "\n")
    print(target.name, bounds)
PY
    ;;
  check)
    phase="${1:?PHASE}" arm="${2:?ARM}"
    sha256sum "$here/bounds-$family-$phase.json" "$repo/build/spark-native/src/runtime/llmp-runtime" \
      "$out/reference-$phase.jsonl"
    python3 -I -B "$ref/logits.py" compare --candidate "$out/native-$phase-kvq4-$arm.jsonl" \
      --reference "$out/reference-$phase.jsonl" --bounds "$here/bounds-$family-$phase.json" \
      --report "$out/kvq4-compare-$phase-$arm.json" ;;
  plans)
    arm="${1:?ARM}" name="${2:?NAME}" dir="$LLMP_QG_DATA/$name"
    case "$arm" in n4) kv='kv_cache_encoding = "q4_0"' ;; n8) kv='kv_cache_encoding = "q8_0"' ;; *) kv="" ;; esac
    mkdir -p "$dir"
    printf 'schema_version = 2\n[storage]\ndata_dir = "%s/data"\ninstalled = "%s/store"\n[models.%s]\nartifact = "%s"\ncontext = 8192\nprefill_chunk = 512\nmax_slots = 1\n%s\n' \
      "$dir" "$LLMP_QG_DATA" "$LLMP_QG_ALIAS" "$LLMP_QG_ARTIFACT" "$kv" > "$dir/node.toml"
    head -c 6000 "$HOME/.local/share/llmp/corpus/m3-reference-corpus.txt" > "$dir/prompt.txt"
    "$repo/build/spark-native/src/runtime/llmp-runtime" --config "$dir/node.toml" --anchor "$dir/enrollment" \
      chat --debug-plans --plain --max-tokens 4 --turn "$LLMP_QG_ALIAS" "$(cat "$dir/prompt.txt")" \
      > "$dir/chat.out" 2> "$dir/chat.log" || true
    rm -rf "$dir/data"
    grep -c "flash_attn_ext.vec_q4_0" "$dir/chat.log" || true
    grep -c "llmp.kv_decode.f16" "$dir/chat.log" || true
    grep -oE "ggml\.flash_attn_ext\.[a-z0-9_]+|attention[a-z_.]*dense[a-z_.0-9]*" "$dir/chat.log" | sort | uniq -c ;;
  speed)
    arm="${1:?ARM}" name="${2:?NAME}"
    case "$arm" in n4) export F1_KV_ENCODING=q4_0 ;; n8) export F1_KV_ENCODING=q8_0 ;; n16) export F1_KV_ENCODING= ;; *) exit 2 ;; esac
    exec "$f1/job.sh" native "$LLMP_QG_DATA/$name" "$LLMP_QG_ARTIFACT" 1 12288 -- \
      speed --depths 8192 --repeats 1 --ids "$LLMP_QG_DATA/ids2/ids.i32" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
