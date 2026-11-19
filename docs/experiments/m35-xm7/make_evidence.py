#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""selected-q8-quality-evidence.json from qgate.sh's outputs (prereg-quality.json): for each
MODEL=QGDIR, the prompts' and every dump's SHA-256, the bounds file, each candidate and control
chunk's compare reports against the six geometries, and the governing verdict.

    make_evidence.py --runtime-sha CAND --main-sha MAIN --out FILE MODEL=QGDIR...
"""
import argparse
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
GEOS = ("512", "b1", "b4", "b8", "b64", "faoff")
p = argparse.ArgumentParser()
p.add_argument("--runtime-sha", required=True)
p.add_argument("--main-sha", required=True)
p.add_argument("--out", type=pathlib.Path, required=True)
p.add_argument("models", nargs="+")
a = p.parse_args()


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


models, ok = {}, True
for spec in a.models:
    name, d = spec.split("=", 1)
    d = pathlib.Path(d)
    bounds = HERE / f"bounds-{name}.json"
    entry = {"prompts_sha256": sha(d / "prompts-turn.json"),
             "bounds": {"file": bounds.name, "sha256": sha(bounds),
                        **json.loads(bounds.read_text())["bounds"]},
             "references": {g: sha(d / f"reference-{g}-turn-text.jsonl") for g in GEOS},
             "arms": {}}
    for f in sorted(d.glob("compare-*-512.json")):
        tag = f.name[len("compare-"):-len("-512.json")]
        cells = {}
        for g in GEOS:
            r = json.loads((d / f"compare-{tag}-{g}.json").read_text())
            res = r["result"]
            cells[g] = {"pass": r["pass"], "targets": res["targets"],
                        "ppl_delta_pct": round(res["ppl_delta_pct"], 4),
                        "mean_abs_nll_diff": round(res["mean_abs_nll_diff"], 5),
                        "hard_mismatches": res["hard_mismatches"]}
        arm = {"dump_sha256": sha(d / f"native-{tag}-turn-text.jsonl"), "against": cells,
               "governing_pass": cells["512"]["pass"]}
        entry["arms"][tag] = arm
        if tag.startswith("cand"):
            ok &= arm["governing_pass"]
    models[name] = entry
body = {"format": "llmp-component-numerical-quality-evidence-v1",
        "semantic": "product.selected_block32_q8", "change": "q8_vector_reduction",
        "scope": "Selected-expert (routed) products of the listed encodings in ffn.moe "
                 "(gate_up_experts, gate_experts, up_experts, down_experts) at 2 to 8 rows (row 1 is measured as a control, not granted): "
                 "Q8_1-prepared activations through llmp.vecq.experts(_glu). Quality only; "
                 "speed is prereg-speed.json's and prereg-speed-landing.json's.",
        "device": {"device_class": "sm_121", "device_model": "NVIDIA GB10", "arch": 121,
                   "multiprocessors": 48},
        "encodings": ["q4_k", "q5_k"], "rows": list(range(2, 9)),
        "preregistration_sha256": sha(HERE / "prereg-quality.json"),
        "runtime_sha256": a.runtime_sha, "control_runtime_sha256": a.main_sha,
        "runtime_note": "the candidate granted a superset of the landing record (Q4_K, Q5_K and "
                        "Q5_1 at rows 1 to 8, with the record's digest literal provisional); the "
                        "landing record grants Q4_K and Q5_K at rows 2 to 8, every one of which "
                        "the candidate exercised, so the measured coverage includes it",
        "method": "qgate.sh: turn-format documents, llama.cpp on the same GGUF at six "
                  "geometries, D3b's bounds from its own spread, candidate chunks cand-cN = "
                  "N-row prefill chunks (N = 1..8), main's control main-cN",
        "models": models, "pass": ok}
a.out.write_text(json.dumps(body, indent=1) + "\n")
print(a.out.name, "pass" if ok else "FAIL", sha(a.out))
