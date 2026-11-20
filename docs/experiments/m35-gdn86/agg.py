# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""GDN86: median and worst-pair ratios of the screen.sh outputs (python3 -I agg.py DIR)."""
import json,glob,sys,statistics as st,collections
S=sys.argv[1]
for name in ["chunk_f32","chunk_bf16","chunk_grouped","gate_f32","gate_bf16","gp_bf16","gp_f16"]:
    d=collections.defaultdict(lambda: collections.defaultdict(list)); nm={}
    for f in sorted(glob.glob(f"{S}/{name}.*.jsonl")):
        for l in open(f):
            r=json.loads(l)
            if "kernel" in r: d[r["tokens"]][r["kernel"]].append(r["ms"])
            else: nm.setdefault(r["tokens"],[]).append(list(r.values())[1:])
    print("==",name)
    for t in sorted(d):
        ks=list(d[t]); 
        un,fu=(ks[0],ks[1]) if ks[0] in("conv+chunked","chunk+norm_gate","bf16+gemm2+gates","f16 cublas x2+gates") else (ks[1],ks[0])
        u,f=d[t][un],d[t][fu]
        print(f"{t:6d} {st.median(u):.4f} ({min(u):.4f}-{max(u):.4f})  {st.median(f):.4f} ({min(f):.4f}-{max(f):.4f})  ratio {st.median(u)/st.median(f):.2f} worst {min(u)/max(f):.2f} n={len(u)} nmse={max(x[0] for x in nm[t]):.1e}")
