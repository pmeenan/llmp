#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""NORMW-Q27's dry run: which sealed artifacts still hold plain BF16/F16 norm-like parameters.

Reads every artifact's index.json (resources: name, format.encoding, bytes) and manifest.json
under a store and counts the resources a re-import would widen to F32 (WeightRole::f32_read,
RE-086): plain BF16/F16 copies of norm scales, norm-like per-channel vectors and router biases
of at most 512 KiB (1 MiB as F32). Each such tensor costs one cpy_scalar_contiguous<bf16,float>
launch a decode step. Tensors the import reshapes or permutes (GDN conv taps, dt_bias, ssm_a,
which are tiled) are listed apart: the widening does not reach them. It is a name screen of the
sealed index, not the importer's decision; the re-import's own diff is the authority.

    scan_norms.py [STORE]    one JSON line per artifact, sorted by count
"""
import json, os, pathlib, re, sys

store = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.local/share/llmp/artifacts"))
NORM = re.compile(r"(norm|layernorm|exp_probs_b|router_bias|expert_scale|router_scale|layer_scale)", re.I)
RESHAPED = re.compile(r"(ssm_conv1d|ssm_dt\.bias|ssm_a$|conv1d)")
rows = []
for a in sorted(store.iterdir()):
    try:
        idx = json.loads((a / "index.json").read_text())
        man = json.loads((a / "manifest.json").read_text())
    except (OSError, ValueError):
        continue
    if man.get("layout", {}).get("container") != "safetensors":
        continue
    plain, reshaped = {}, 0
    for r in idx["resources"]:
        enc = r["format"]["encoding"]
        if enc not in ("bf16", "f16") or r.get("part", "data") != "data" or r["bytes"] > 512 * 1024:
            continue
        n = r["name"]
        if RESHAPED.search(n):
            reshaped += 1
        elif NORM.search(n):
            k = re.sub(r"\d+", "N", n)
            plain[k] = plain.get(k, 0) + 1
    src = [s["name"] for s in man.get("source", []) if s["name"].endswith((".safetensors", ".json"))][:1]
    cfg = {}
    try:
        cfg = json.loads((a / "meta" / "config.json").read_text())
    except (OSError, ValueError):
        pass
    rows.append({"id": a.name, "content": (a / "content.sha256").read_text().split()[0][:12],
                 "arch": man["model"].get("architecture"), "name": cfg.get("_name_or_path") or (cfg.get("architectures") or ["?"])[0],
                 "importer_build": man["importer"].get("build"),
                 "norm_converts_per_step": sum(plain.values()), "kinds": plain, "reshaped_not_widened": reshaped})
rows.sort(key=lambda r: -r["norm_converts_per_step"])
for r in rows:
    print(json.dumps(r))
