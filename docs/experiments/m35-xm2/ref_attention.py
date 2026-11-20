# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM2 comparator: prefill attention as vLLM runs it on GB10 (README.md).

vLLM 0.33 on compute capability 12.x selects FLASH_ATTN (vllm_flash_attn's FA2,
`_vllm_fa2_C`) first and FlashInfer second (vllm/platforms/cuda.py,
_get_backend_priorities). This times both on the shapes of shapes.txt: Q rows R,
K/V cells C (the chunk's rows end at the last cell: bottom-right causal), FP16,
NHD layout, one sequence. Median of N timed calls after warmups, each after an
L2-displacing 512 MiB write, CUDA events. Prints CSV:
name,engine,ms_median,ms_min,ms_max,tflops
FLOPs count only the visible (row, cell) pairs: 4 * D * Hq * pairs (QK and PV).
"""
import sys

import torch

REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 9


def visible_pairs(rows, cells, window):
    if window < 0:  # no mask (XM2b): every cell visible, not causal
        return rows * cells
    off = cells - rows
    total = 0
    for r in range(rows):
        hi = off + r + 1
        lo = max(0, hi - window) if window > 0 else 0
        total += hi - lo
    return total


def timed(fn, flush):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for _ in range(2):
        fn()
    out = []
    for _ in range(REPEATS):
        flush.zero_()
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        out.append(start.elapsed_time(stop))
    out.sort()
    return out[len(out) // 2], out[0], out[-1]


def main():
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    import flashinfer

    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    torch.manual_seed(0)
    for line in open(sys.argv[1]):
        line = line.split("#")[0].strip()
        if not line:
            continue
        name, d, dv, hq, hkv, rows, cells, window, sinks = line.split()
        d, dv, hq, hkv, rows, cells, window = map(int, (d, dv, hq, hkv, rows, cells, window))
        sinks = sinks == "1"
        q = torch.randn(rows, hq, d, dtype=torch.float16, device="cuda") * 0.5
        k = torch.randn(cells, hkv, d, dtype=torch.float16, device="cuda") * 0.5
        v = torch.randn(cells, hkv, dv, dtype=torch.float16, device="cuda") * 0.5
        scale = d ** -0.5
        flops = 4.0 * d * hq * visible_pairs(rows, cells, window)
        if dv != d:
            flops = 2.0 * (d + dv) * hq * visible_pairs(rows, cells, window)
        cu_q = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, cells], dtype=torch.int32, device="cuda")
        s_aux = torch.randn(hq, dtype=torch.float32, device="cuda") if sinks else None
        arms = []
        if dv == d and d <= 256:
            def fa2():
                return flash_attn_varlen_func(
                    q, k, v, rows, cu_q, cells, cu_seqlens_k=cu_k, softmax_scale=scale,
                    causal=window >= 0, window_size=[window - 1, 0] if window > 0 else [-1, -1],
                    fa_version=2, s_aux=s_aux)
            arms.append(("fa2", fa2))
        def fi():
            return flashinfer.single_prefill_with_kv_cache(
                q, k, v, causal=window >= 0, sm_scale=scale, window_left=window - 1 if window > 0 else -1)
        if not sinks:
            arms.append(("flashinfer", fi))
        for engine, fn in arms:
            try:
                med, lo, hi = timed(fn, flush)
                print(f"{name},{engine},{med:.4f},{lo:.4f},{hi:.4f},{flops / med / 1e9:.2f}",
                      flush=True)
            except Exception as e:  # recorded, the next arm continues
                print(f"{name},{engine},ERR,{type(e).__name__}: {str(e)[:120]}", flush=True)


if __name__ == "__main__":
    main()
