<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-6: Fused biased flash attention (relative bias + row sinks) (2026-11-22)

Slice INK-6 of the INK plan item (`docs/plan.md`), on `spark-b` over the published Inkling 2 Mini
artifact `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257` (content
`5d3f85d1...`, F16 K/V, `context = 10240`, `max_slots = 4`, recipe default `prefill_chunk = 1024`
with the deep-context 256-row cap lifted).
vLLM plain baselines are from INK-1 (`../m35-ink/README.md`): 8K prefill `2,832.4` tok/s, C1/C2/C4
`35.9 / 54.4 / 45.9` tok/s.

## 1. Changes (shared IR, components, and GGML CUDA kernels; D-107)

1. **Shared IR fused op `ir::FusedKind::kBiasedAttention` (`BiasedAttnParams{.scale}`):**
   - Added `BiasedAttnParams` (`src/ir/op.h`), `kBiasedAttention` (`src/ir/op_traits.inc`),
     `ValidateBiasedAttention` (`src/ir/infer.cc`), and `DecomposeBiasedAttention`
     (`src/ir/decompose.cc`), preserving the exact explicit-scores + `kRelativeBias` decomposition
     for CPU reference and unsupported-shape fallback.
   - Updated `EmitBiasedSegmentAttention` (`src/components/attention_core.{h,cc}`) and
     `src/components/attention.cc` to emit `kBiasedAttention` directly from `(queries, keys,
     values, mask, rel_table?, q_pos?, cell_pos?, row_sinks?)`, eliminating eager
     `kRelativeBias` materialization, the `[cells, rows, heads]` F32 score tensor,
     `Cont(Transpose(values))`, and redundant `b.Cont` copies on contiguous outer-axis views in
     batched decode.
   - Lifted the explicit-scores `deep_context = 16384` / `deep_prefill_rows = 256` cap in
     `src/spec/mappings/inkling.cc` (retaining `prefill_rows = 1024`, where `rel_table` is
     96 MiB independent of context length).
2. **Fused CUDA implementation `llmp.attn.biased` (`src/kernels/ggml/biased_attn.cu`,
   `fa2_prefill.{h,kernels.cu}`, `llmp_ops.{h,cc}`, `capabilities.cc`, `lower.cc`,
   `recipe_entries.inc`, `executor.cc`):**
   - **Prefill (`R >= 32`, F16 K/V/mask, `D == Dv in {64, 96, 128, 256}`, aligned, `C % block_n == 0`):**
     Extended `fa2_prefill_kernels.cu` (`Forward<KT, kMasked, kBiased=true>`, `PrepareBiased`,
     `LaunchBiased`) to stage `q_pos`/`cell_pos` in shared memory, add `rel_table[q_pos - cell_pos]`
     on unmasked scores inside the CuTe MMA tile loop, incorporate per-row `row_sinks` in the
     online-softmax epilogue, and reuse step-scoped mask tile classifications (`BiasedAttnScoped`)
     across layers sharing a mask. Existing unbiased `Forward<KT, kMasked, false>` is unchanged.
   - **Decode / small-`R` (`D == Dv == 128`, F16 or F32 K/V and mask):**
     `BiasedAttnDecode128Kernel<KvT, MaskT, kGqa>` + `BiasedAttnCombine128Kernel` — 4 warps/CTA
     GQA-grouped online-softmax kernel sharing K, V, mask, and `cell_pos` loads across up to 4
     query heads per KV head (`kGqa = 3` on Inkling), 32-cell `__ballot_sync` mask skipping,
     hardware `__expf`, rescale skipping when `score <= row_max`, and split-KV (`kMaxSplits = 16`,
     16-byte aligned partials) when `rows * (heads / gqa) < 2 * SMs`.
   - **Generic fallback (`D, Dv <= 512`, arbitrary element strides, F16/F32 K/V and mask):**
     `BiasedAttnGenericKernel<KvT, MaskT>` (1 warp per `(head, row)`).

## 2. Matched A/B speed results (`spark-b`, `--gpu` job `ink6-final-ab3`)

Both `base` (`main` `ba3a4bd5`) and `opt` (INK-6) ran back to back in one exclusive `--gpu` job
after page-cache drop (`bench.py speed --depths 8192 --repeats 3 --warmup` and
`bench.py batch --cells 1,2,4`). Every cell improved; all batch cells passed `greedy_ok = True`.

| Metric | `main` (`ba3a4bd5`) | INK-6 (`opt`) | Speedup | vLLM plain (INK-1) |
| --- | ---: | ---: | ---: | ---: |
| 8K prefill median tok/s (min–max) | 476.7 (475.7–479.3) | **848.7** (848.6–857.3) | **1.780x** | 2,832.4 |
| 8K C1 decode median tok/s (min–max) | 21.42 (20.90–21.53) | **23.55** (23.11–23.72) | **1.099x** | — |
| 1K C1 decode tok/s (wall s) | 24.35 (6.880 s) | **25.41** (6.239 s) | **1.043x** (1.103x wall) | 35.9 |
| 1K C2 decode tok/s (wall s) | 31.24 (11.258 s) | **33.27** (9.973 s) | **1.065x** (1.129x wall) | 54.4 |
| 1K C4 decode tok/s (wall s) | 41.16 (18.605 s) | **44.91** (15.999 s) | **1.091x** (1.163x wall) | 45.9 |

Per-kernel `nsys` breakdown on `opt` (1K prefill + 8 decode, `ink6-final-ab3`):
- Prefill biased attention (`Forward`, 48 visits): **`71.53 ms`** (down from ~250 ms explicit
  scores in INK-5, **~3.5x faster**; `RelativeBiasKernel`, `soft_max_f32`, and `cpy_scalar`
  eliminated from the hot path).
- Decode biased attention (`BiasedAttnDecode128Kernel`, 336 calls across 7 decode steps):
  **`13.38 ms`** (**`1.91 ms/token`** at 1K context; down from 38.29 ms before GQA-3 sharing +
  `__expf`, and eliminating the linear-in-context `Cont(Transpose(values))` copy).
- `chunk = 2048` vs `1024` screen (`ink6-final-ab2`): 8K prefill `848.4` vs `833.9` tok/s (~1.7%),
  while `chunk = 1024` passes all 6/6 `depth` logits checks, so `prefill_rows = 1024` is kept with
  the deep-context 256-row cap removed.

## 3. Quality and test verification (`spark-b`)

- `python3 tools/llmp_boundaries.py`: 924 files, 0 problems.
- `clang-format --dry-run --Werror`: clean on all modified/added C++/CUDA files.
- `ink6-build7` (`--shared`): `IrTest` passed (including new `BiasedAttentionHasStrictContract`).
- `ink6-func6` (`--gpu-functional`, 24G):
  - `biased_attn_gpu_test`: **4/4 PASSED** (FA2 MMA prefill causal + sliding window, 128-dim
    single-split and multi-split decode, rel-only / sinks-only / fully-masked rows, generic
    fallback `D=40, Dv=48` F32 KV/mask).
  - `inkling_golden_gpu_test`: **9/9 PASSED** (2 timing-only tests skipped without
    `LLMP_INK3_TIMING=1`; `attn0`, `attn5`, `attn5far` all ~50x tighter than the BF16 bound,
    matching reference to 4 significant digits).
  - `components_catalog_gpu_test`: **4/4 PASSED**.
  - `ggml_ext_ops_test`: **109/109 PASSED**.
- `ink6-final-gate` (`--gpu-functional`, 48G, INK-4b `gate.sh` vs vLLM 8192):
  - **depth (9,215 targets):** **ALL 6/6 PASS** — PPL `7.4727` vs `7.4947` (`-0.29%`, limit
    `0.52%`), mean `|dNLL|` `0.1085` (limit `0.1241`), max `|dNLL|` `2.4701` (limit `2.6506`),
    hard `76` (limit `113`), top-1 `0.9393` (limit `0.9342`), top-20 `0.9213` (limit `0.9121`).
  - **short (1,023 targets):** PPL `5.9071` vs `6.0766` (`-2.79%`, toward F32 truth as in
    INK-4b/INK-5), mean `|dNLL|` `0.1029` (PASS <= `0.1199`), max `|dNLL|` `2.4319` (limit
    `2.3624`), hard `10` (limit `9`), top-1 `0.9511` (PASS >= `0.9365`), top-20 `0.9155`
    (PASS >= `0.9125`).
