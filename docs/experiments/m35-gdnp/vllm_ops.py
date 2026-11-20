# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Operator timing of the chunked gated delta rule vLLM runs on this GPU.

Runs inside the vLLM image (tools/reference/images): FlashInfer's
`chunk_gated_delta_rule` (vLLM's `fi_chunk_gated_delta_rule` arguments: BF16
q, k, v, F32 decay e^g, beta and state) at Qwen3.8-27B's GDN shape (16 key and
48 value heads of 128) and, for comparison, FLA's Triton `chunk_gated_delta_rule`
vendored in vLLM. Prints one JSON line per (kernel, tokens): median, min and
max milliseconds over REPS timed calls after warmups.

    python3 vllm_ops.py [--tokens 4096 8192] [--reps 20]
"""
import argparse
import json

import torch

p = argparse.ArgumentParser()
p.add_argument("--tokens", type=int, nargs="*", default=[512, 4096, 8192])
p.add_argument("--reps", type=int, default=20)
a = p.parse_args()
torch.manual_seed(0)
hk, hv, d = 16, 48, 128
dev = "cuda"


def timed(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(a.reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e))
    out.sort()
    return out[len(out) // 2], out[0], out[-1]


for t in a.tokens:
    q = torch.nn.functional.normalize(torch.randn(t, hk, d, device=dev), dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(t, hk, d, device=dev), dim=-1).to(torch.bfloat16)
    v = torch.randn(t, hv, d, device=dev).to(torch.bfloat16)
    g = -(0.01 + 1.5 * torch.rand(t, hv, device=dev) * torch.rand(t, hv, device=dev))
    beta = torch.rand(t, hv, device=dev)
    h0 = 0.1 * torch.randn(1, hv, d, d, device=dev)
    cu = torch.tensor([0, t], device=dev, dtype=torch.int64)
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi

        r = timed(lambda: fi(q=q, k=k, v=v, g=torch.exp(g), beta=beta, initial_state=h0,
                             output_final_state=True, cu_seqlens=cu, backend="flashinfer"))
        print(json.dumps({"kernel": "flashinfer.chunk_gated_delta_rule", "tokens": t,
                          "ms": r[0], "min": r[1], "max": r[2]}), flush=True)
    except Exception as ex:  # noqa: BLE001
        print(json.dumps({"kernel": "flashinfer.chunk_gated_delta_rule", "error": repr(ex)[:300]}))
    try:
        from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule as fla

        r = timed(lambda: fla(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0),
                              beta.unsqueeze(0), scale=d ** -0.5, initial_state=h0,
                              output_final_state=True, cu_seqlens=cu.to(torch.int32)))
        print(json.dumps({"kernel": "fla.chunk_gated_delta_rule", "tokens": t,
                          "ms": r[0], "min": r[1], "max": r[2]}), flush=True)
    except Exception as ex:  # noqa: BLE001
        print(json.dumps({"kernel": "fla.chunk_gated_delta_rule", "error": repr(ex)[:300]}))
