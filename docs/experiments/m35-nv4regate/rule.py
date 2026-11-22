#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""NV4-REGATE's pre-registered multi-geometry rule (prereg.json "rule"), applied as written.

  rule.py --logits tools/reference --truth truth-sdpa.jsonl --eager truth-eager.jsonl --out result.json
          --ref REF1.jsonl REF2.jsonl ... --native N1.jsonl N2.jsonl ...

Per metric m in (mean |dNLL|, hard mismatches at the 0.5-nat near-tie rule, |PPL change %|), all against the sdpa truth:
  W   = max over the reference's geometries; Sr = max - min over them
  Sn  = max - min over native's distinct geometries
  T   = the eager truth against the sdpa truth
  bound = W + max(Sr, Sn) + T            (governing: native mean over its geometries <= bound)
  guard = W + 2 * max(Sr, Sn)            (every single native geometry <= guard)
Native geometries whose dump equals another's on every row (every row's NLL equal) count once.
Unrounded; refuses to overwrite.
"""
import argparse, itertools, json, pathlib, sys

p = argparse.ArgumentParser()
p.add_argument("--logits", required=True)
p.add_argument("--truth", required=True)
p.add_argument("--eager", required=True)
p.add_argument("--out", required=True)
p.add_argument("--ref", nargs="+", required=True)
p.add_argument("--native", nargs="+", required=True)
a = p.parse_args()
out = pathlib.Path(a.out)
if out.exists():
    raise SystemExit(f"{out} exists: results are never rewritten")
sys.path.insert(0, a.logits)
import logits  # noqa: E402

KEYS = (("mean_abs_nll_diff", "mean |dNLL|"), ("hard_mismatches", "hard rows"), ("ppl_delta_pct", "|PPL change| %"))
truth = logits.Dump(a.truth)


def stats(path):
    r = logits.compare(logits.Dump(path), truth, 0.5)
    return {"targets": r["targets"], **{k: abs(r[k]) if k == "ppl_delta_pct" else r[k] for k, _ in KEYS},
            "ppl_signed_pct": r["ppl_delta_pct"]}


refs = {pathlib.Path(x).name: stats(x) for x in a.ref}
t = logits.compare(logits.Dump(a.eager), truth, 0.5)
T = {k: abs(t[k]) if k == "ppl_delta_pct" else t[k] for k, _ in KEYS}
nat_paths = [(pathlib.Path(x).name, x) for x in a.native]
distinct, dup = [], []
for n, x in nat_paths:
    d = logits.Dump(x)
    for dn, dd in distinct:
        if d.rows.keys() == dd.rows.keys() and all(d.rows[k]["nll"] == dd.rows[k]["nll"] for k in d.rows):
            dup.append((n, dn)); break
    else:
        distinct.append((n, d))
nats = {n: stats(dict(nat_paths)[n]) for n, _ in distinct}
targets = {s["targets"] for s in list(refs.values()) + list(nats.values())} | {t["targets"]}
assert len(targets) == 1, targets
res = {"format": "llmp-nv4regate-result/1", "targets": targets.pop(), "truth_eager_vs_sdpa": T, "reference": refs,
       "native": nats, "native_duplicates_counted_once": dup, "metrics": {}}
ok = True
for k, label in KEYS:
    rv = [s[k] for s in refs.values()]
    nv = [s[k] for s in nats.values()]
    W, Sr, Sn = max(rv), max(rv) - min(rv), max(nv) - min(nv)
    S = max(Sr, Sn)
    bound, guard = W + S + T[k], W + 2 * S
    mean = sum(nv) / len(nv)
    gov = mean <= bound
    worst = max(nv)
    gd = worst <= guard
    ok &= gov and gd
    res["metrics"][k] = {"label": label, "W": W, "Sr": Sr, "Sn": Sn, "T": T[k], "bound": bound, "guard": guard,
                         "native_mean": mean, "native_worst": worst, "native_min": min(nv),
                         "governing_pass": gov, "guard_pass": gd}
res["pass"] = ok
out.write_text(json.dumps(res, indent=1) + "\n")
pathlib.Path(f"{out}.license").write_text(
    "SPDX-FileCopyrightText: 2026 llmpalooza contributors\nSPDX-License-Identifier: Apache-2.0\n")
for k, m in res["metrics"].items():
    print(f"{m['label']:16s} W {m['W']:.4f} Sr {m['Sr']:.4f} Sn {m['Sn']:.4f} T {m['T']:.4f} | bound {m['bound']:.4f} "
          f"guard {m['guard']:.4f} | native mean {m['native_mean']:.4f} worst {m['native_worst']:.4f} "
          f"{'pass' if m['governing_pass'] and m['guard_pass'] else 'FAIL'}")
print("PASS" if ok else "FAIL")
