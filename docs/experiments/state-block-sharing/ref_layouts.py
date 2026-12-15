# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""R0: what a KV layout costs the best block-table attention kernels on this device.

docs/state-block-sharing.md. Times vLLM's FA2 (vllm_flash_attn, fa_version=2, vLLM's
first choice on compute capability 12.x) and FlashInfer on each layout a state-sharing
mechanism would impose, at the M6 pair's and two larger models' shapes, FP16 NHD:

  contig      one contiguous [cells, kv_heads, d] tensor a layer (today's layout, and
              extent aliasing's: the kernel sees the same addresses)
  stride      position-major across layers: a layer's rows L x 2 rows apart in one
              [cells, L, 2, kv_heads, d] buffer (option b)
  paged-B     a block table of B-position blocks, block ids a random permutation of a
              per-layer pool (option a); paged-whole: one block per sequence, the same
              paged kernel with contiguous blocks

Decode: one query row per sequence, C1 and C4, 2K/8K/32K cells. Prefill: causal chunks
of 2K rows over 2K cells, 8K over 8K, and 2K rows ending at 8K cells (a chunk after a
shared 6K prefix). MLA decode (FlashInfer's paged MLA, latent 512 + rope 64, 16 heads)
by page size only: FlashInfer has no unpaged MLA kernel, so paged-whole is its contig.

Each arm is a CUDA graph of N layer calls on distinct per-layer buffers (N layers make
at least 256 MiB, at most the model's L), replayed after a 512 MiB L2-displacing write;
the arms of a case alternate in ABBA order for ROUNDS rounds. Prints CSV:
case,engine,arm,us_per_layer_median,us_min,us_max,ratio_to_contig
  run: ref_layouts.sh ROUNDS OUT (in the pinned vLLM reference image)
"""
import math
import sys

import torch

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
MIB = 1 << 20

MODELS = {
    # name: (q heads, kv heads, head dim, layers)
    "qwen2.5-0.5b": (14, 2, 64, 24),
    "llama-8b": (32, 8, 128, 32),
}
MLA = ("dsv2-lite-mla", 16, 512, 64, 27)  # heads, latent, rope, layers


def layers_for(per_layer_bytes, model_layers):
    return max(1, min(model_layers, math.ceil(256 * MIB / per_layer_bytes)))


class Arm:
    def __init__(self, name, engine, fn, layers):
        self.name, self.engine, self.layers = name, engine, layers
        self.fn = fn
        self.graph = None
        self.samples = []

    def build(self):
        self.fn()  # warm-up and JIT outside the graph
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.fn()
        self.graph = g

    def time(self, flush):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        flush.zero_()
        start.record()
        self.graph.replay()
        stop.record()
        stop.synchronize()
        self.samples.append(start.elapsed_time(stop) * 1000.0 / self.layers)


def run_case(case, arms, flush):
    ok = []
    for arm in arms:
        try:
            arm.build()
            ok.append(arm)
        except Exception as e:  # recorded; the other arms continue
            print(f"{case},{arm.engine},{arm.name},ERR,{type(e).__name__}: {str(e)[:100]}",
                  flush=True)
    for r in range(ROUNDS):
        for arm in (ok if r % 2 == 0 else list(reversed(ok))):
            arm.time(flush)
    medians = {id(arm): sorted(arm.samples)[len(arm.samples) // 2] for arm in ok}
    base = {}
    for wanted in ("contig", "paged-whole"):
        for arm in ok:
            if arm.name == wanted and arm.engine not in base:
                base[arm.engine] = medians[id(arm)]
    for arm in ok:
        s = sorted(arm.samples)
        med = medians[id(arm)]
        ref = base.get(arm.engine)
        ratio = f"{med / ref:.3f}" if ref else ""
        print(f"{case},{arm.engine},{arm.name},{med:.2f},{s[0]:.2f},{s[-1]:.2f},{ratio}",
              flush=True)
    for arm in ok:
        arm.graph = None
    torch.cuda.empty_cache()


def scattered_table(batch, blocks_per_seq, device):
    perm = torch.randperm(batch * blocks_per_seq, device="cpu").to(torch.int32)
    return perm.view(batch, blocks_per_seq).to(device)


def gqa_case(model, batch, cells, rows, flush):
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    import flashinfer

    hq, hkv, d, model_layers = MODELS[model]
    dev = "cuda"
    decode = rows == 1
    per_layer = 2 * batch * cells * hkv * d * 2
    n = layers_for(per_layer, model_layers)
    scale = d ** -0.5
    q = [torch.randn(batch * rows, hq, d, dtype=torch.float16, device=dev) * 0.5
         for _ in range(n)]
    cu_q = torch.arange(0, batch * rows + 1, rows, dtype=torch.int32, device=dev)
    cu_k = torch.arange(0, batch * cells + 1, cells, dtype=torch.int32, device=dev)
    used_k = torch.full((batch,), cells, dtype=torch.int32, device=dev)
    case = f"{model}/{'decode' if decode else 'prefill'}/C{batch}/rows{rows}/cells{cells}"
    arms = []

    kc = [torch.randn(batch * cells, hkv, d, dtype=torch.float16, device=dev) * 0.5
          for _ in range(n)]
    vc = [torch.randn(batch * cells, hkv, d, dtype=torch.float16, device=dev) * 0.5
          for _ in range(n)]

    def fa2_contig():
        for i in range(n):
            flash_attn_varlen_func(q[i], kc[i], vc[i], rows, cu_q, cells, cu_seqlens_k=cu_k,
                                   softmax_scale=scale, causal=True, fa_version=2)
    arms.append(Arm("contig", "fa2", fa2_contig, n))

    big = torch.randn(batch * cells, model_layers, 2, hkv, d, dtype=torch.float16,
                      device=dev) * 0.5

    def fa2_stride():
        for i in range(n):
            flash_attn_varlen_func(q[i], big[:, i, 0], big[:, i, 1], rows, cu_q, cells,
                                   cu_seqlens_k=cu_k, softmax_scale=scale, causal=True,
                                   fa_version=2)
    arms.append(Arm("stride", "fa2", fa2_stride, n))

    pools = {}
    for block in (16, 64, 256, cells):
        per_seq = cells // block
        kp = [torch.randn(batch * per_seq, block, hkv, d, dtype=torch.float16, device=dev)
              * 0.5 for _ in range(n)]
        vp = [torch.randn(batch * per_seq, block, hkv, d, dtype=torch.float16, device=dev)
              * 0.5 for _ in range(n)]
        if block == cells:
            table = torch.arange(batch, dtype=torch.int32, device=dev).view(batch, 1)
        else:
            table = scattered_table(batch, per_seq, dev)
        pools[block] = (kp, vp, table)
        name = "paged-whole" if block == cells else f"paged-{block}"

        def fa2_paged(kp=kp, vp=vp, table=table):
            for i in range(n):
                flash_attn_varlen_func(q[i], kp[i], vp[i], rows, cu_q, cells, seqused_k=used_k,
                                       softmax_scale=scale, causal=True, block_table=table,
                                       fa_version=2)
        arms.append(Arm(name, "fa2", fa2_paged, n))

    # FlashInfer: its own contiguous kernel at C1, then paged wrappers by page size.
    if batch == 1:
        if decode:
            def fi_contig():
                for i in range(n):
                    flashinfer.single_decode_with_kv_cache(q[i][0], kc[i], vc[i], sm_scale=scale)
        else:
            def fi_contig():
                for i in range(n):
                    flashinfer.single_prefill_with_kv_cache(q[i], kc[i], vc[i], causal=True,
                                                            sm_scale=scale)
        arms.append(Arm("contig", "flashinfer", fi_contig, n))
    workspace = torch.empty(256 * MIB, dtype=torch.uint8, device=dev)
    for block, (kp, vp, table) in pools.items():
        per_seq = cells // block
        indptr = torch.arange(0, batch * per_seq + 1, per_seq, dtype=torch.int32, device=dev)
        indices = table.reshape(-1).contiguous()
        last = torch.full((batch,), block, dtype=torch.int32, device=dev)
        name = "paged-whole" if block == cells else f"paged-{block}"
        try:
            if decode:
                w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    workspace, "NHD", use_cuda_graph=True, use_tensor_cores=hq // hkv >= 4,
                    paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices,
                    paged_kv_last_page_len_buffer=last)
                w.plan(indptr, indices, last, hq, hkv, d, block, q_data_type=torch.float16,
                       kv_data_type=torch.float16, sm_scale=scale)

                def fi_paged(w=w, kp=kp, vp=vp):
                    for i in range(n):
                        w.run(q[i], (kp[i], vp[i]))
            else:
                w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                    workspace, "NHD", use_cuda_graph=True, qo_indptr_buf=cu_q,
                    paged_kv_indptr_buf=indptr, paged_kv_indices_buf=indices,
                    paged_kv_last_page_len_buf=last)
                w.plan(cu_q, indptr, indices, last, hq, hkv, d, block, causal=True,
                       sm_scale=scale, q_data_type=torch.float16, kv_data_type=torch.float16)

                def fi_paged(w=w, kp=kp, vp=vp):
                    for i in range(n):
                        w.run(q[i], (kp[i], vp[i]))
            arms.append(Arm(name, "flashinfer", fi_paged, n))
        except Exception as e:
            print(f"{case},flashinfer,{name},ERR,{type(e).__name__}: {str(e)[:100]}", flush=True)
    run_case(case, arms, flush)


def mla_case(batch, cells, flush):
    import flashinfer

    name, heads, ckv, kpe, model_layers = MLA
    dev = "cuda"
    per_layer = batch * cells * (ckv + kpe) * 2
    n = layers_for(per_layer, model_layers)
    case = f"{name}/decode/C{batch}/rows1/cells{cells}"
    q_nope = [torch.randn(batch, heads, ckv, dtype=torch.float16, device=dev) * 0.5
              for _ in range(n)]
    q_pe = [torch.randn(batch, heads, kpe, dtype=torch.float16, device=dev) * 0.5
            for _ in range(n)]
    workspace = torch.empty(256 * MIB, dtype=torch.uint8, device=dev)
    qo = torch.arange(0, batch + 1, dtype=torch.int32, device=dev)
    kv_len = torch.full((batch,), cells, dtype=torch.int32, device=dev)
    arms = []
    for block in (1, 16, 64, cells):
        per_seq = cells // block
        cc = [torch.randn(batch * per_seq, block, ckv, dtype=torch.float16, device=dev) * 0.5
              for _ in range(n)]
        pc = [torch.randn(batch * per_seq, block, kpe, dtype=torch.float16, device=dev) * 0.5
              for _ in range(n)]
        if block == cells:
            table = torch.arange(batch, dtype=torch.int32, device=dev).view(batch, 1)
        else:
            table = scattered_table(batch, per_seq, dev)
        indptr = torch.arange(0, batch * per_seq + 1, per_seq, dtype=torch.int32, device=dev)
        indices = table.reshape(-1).contiguous()
        arm_name = "paged-whole" if block == cells else f"paged-{block}"
        try:
            w = flashinfer.mla.BatchMLAPagedAttentionWrapper(
                workspace, use_cuda_graph=True, qo_indptr=qo, kv_indptr=indptr,
                kv_indices=indices, kv_len_arr=kv_len)
            w.plan(qo, indptr, indices, kv_len, heads, ckv, kpe, block, False,
                   (ckv + kpe) ** -0.5, torch.float16, torch.float16)

            def fi_mla(w=w, cc=cc, pc=pc):
                for i in range(n):
                    w.run(q_nope[i], q_pe[i], cc[i], pc[i])
            arms.append(Arm(arm_name, "flashinfer", fi_mla, n))
        except Exception as e:
            print(f"{case},flashinfer,{arm_name},ERR,{type(e).__name__}: {str(e)[:100]}",
                  flush=True)
    run_case(case, arms, flush)


def main():
    torch.manual_seed(0)
    flush = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    print(f"# device,{torch.cuda.get_device_name()},rounds,{ROUNDS}")
    print("case,engine,arm,us_per_layer_median,us_min,us_max,ratio_to_contig", flush=True)
    for model in MODELS:
        for batch in (1, 4):
            for cells in (2048, 8192, 32768):
                gqa_case(model, batch, cells, 1, flush)
        for rows, cells in ((2048, 2048), (8192, 8192), (2048, 8192)):
            gqa_case(model, 1, cells, rows, flush)
    for batch in (1, 4):
        for cells in (2048, 8192, 32768):
            mla_case(batch, cells, flush)


if __name__ == "__main__":
    main()
