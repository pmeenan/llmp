<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F7e: Llama 4 Scout NVFP4, routed GEMV form and few-row W4A4 tiles (2026-11-18)

[prereg.json](prereg.json), with its two amendments, governs these runs. Builds are spark-native
on main `7bc73bf5` (this tree) and main's refbuild of that commit. Artifact: `c646a9c3...` in the
shared store. IDs are F7d's (SHA-256 `8450287b86c9e6de...`, regenerated); Qwen3.8's are its own
tokenization of the same corpus prefix (`7d33a5e585f61614...`).

## What vLLM v0.33.0 runs on GB10 (its image's source)

| Part | vLLM | Llmpalooza |
| --- | --- | --- |
| Attention | FLASH_ATTN as FA2 varlen, for prefill and decode (`platforms/cuda.py` priorities for cc 12.x; `fa_utils.py` picks FA2 below cc 9/10). Chunked local layers wrap the same kernel. Prefill takes one CTA per query head, with no packed GQA. | GGML `flash_attn_ext` group-one MMA, about 20 TFLOPS at 8K |
| Dense NVFP4 | FlashInfer `mm_fp4` cutlass at the default tactic: 128x128x256, data parallel, at every M | CUTLASS 128x128x256 ping-pong: the same tile |
| QKV and activation quantization | Merged `QKVParallelLinear` with one input scale (`modelopt.py`), so one quantization and one GEMM (N 7,168) | Separate q, k and v; k and v at N 1,024 take the vector kernels at 4 rows |

The 8K prefill gap is therefore the attention kernel's efficiency (FA2 against GGML's MMA), not
KV reuse across the 5 query heads, which FA2's prefill does not do either.

## C4 step on this tree's base (nsys node trace, spark, f7e-g1, 99 steps)

The step took 107.4 ms, every kernel included.

| Part | ms per step | Note |
| --- | --- | --- |
| Routed experts, `Gemv` (per-slot form) | 58.2 | |
| Dense W4A4 GEMM, CUTLASS (q, o and the shared expert's gate, up and down) | 21.5 | About 4.9 GB, about 226 GB/s: at bandwidth. F7d's "65%" does not hold. |
| lm_head (`mul_mat_f`, BF16) | 8.9 | |
| Owner attention (`flash_attn_ext_vec` and combine) | 6.7 | |
| `SplitScalesToAtoms`, the GEMM's per-call weight scale move | 3.3 | |
| k and v vector products (N 1,024) | 2.9 | |
| `QuantizeDenseRows`, per call | 2.6 | |
| Everything else | about 3.3 | |

## Levers

**Narrower CTA tiles for the W4A4 GEMM: fails, reverted.** The data is in [tiles.json](tiles.json).
- 128 x 64 and 128 x 32 tiles were forced through the GEMM at 1 to 512 rows.
- On K5120 N5120 they lost at every row count below 64: 0.67-0.79x for 64 and 0.37-0.49x for 32.
- On K5120 N1024 the 64 tile was even with 128 (1.01-1.04x, overlapping ranges).
- A call at N 1,024 costs about 36 us whatever its tile. The fixed cost is the call's quantization,
  scale move and launches, not the count of multiprocessors.

**Expert-major routed GEMV below 5 tokens: lands, shape-keyed.** Decode tok/s, spark, two runs an
arm:

| Forced from | Scout C2 | Scout C3 | Scout C4 | Qwen3.8 C3 | Qwen3.8 C4 |
| --- | --- | --- | --- | --- | --- |
| 5 (main) | 28.58 / 28.70 | 32.00 / 32.04 | 37.70 / 37.93 | 56.01 / 56.21 | 64.17 / 64.37 |
| 2 (f7e-g1) | 27.94 / 28.02 | — | 40.34 / 40.56 | — | — |
| 3 (f7e-g2) | — | 32.80 / 32.81 | — | 54.95 / 55.11 | 64.17 / 64.20 |

No single token threshold passes, so the form is keyed on the share of expert reads that
independent routings repeat: 1 - E[distinct experts] / (used x tokens).

| Shape, tokens | Repeated share | Effect of the expert-major form |
| --- | --- | --- |
| Scout 1 of 16, 4 tokens | 9.0% | 1.07x |
| Scout, 3 tokens | 6.1% | 1.025x |
| Scout, 2 tokens | 3.1% | 0.975x |
| Qwen3.8 10 of 512, 3 or 4 tokens | 2.9% or less | 1.00x and 0.98x |

- The form is taken from 5 tokens as before, or at a repeated share of at least 8%.
- Today only Scout's 4-token waves move. No other NVFP4 MoE in model-support.md reaches 8% at 4 tokens
  or fewer.
- The outputs are the per-slot form's, bit for bit (`qwen38_moe_test` ExpertMajorProductsMatchTheirPerSlotProducts,
  now 2 to 16 tokens).
- `LLMP_DIAGNOSTIC_MOE_GEMV_MAJOR_TOKENS` forces a threshold. It is an A/B switch only.

## Confirmation against main and vLLM (spark-b, f7e-fin, tok/s)

The page cache was dropped before every server start. Order: batch n, m, v, v, m, n, then 8K n, v,
v, n, then Qwen3.8 n, m, m, n.

| Cell | this tree | main | vLLM | D-085 line (best vLLM / 1.10) |
| --- | --- | --- | --- | --- |
| C1 | 18.66 / 18.97 | 18.95 / 18.92 | 18.13 / 18.69 | 16.99: pass |
| C2 | 28.43 / 28.80 | 28.74 / 28.71 | 29.70 / 30.69 | 27.90: pass (1.02-1.03x the line) |
| C4 | 39.40 / 40.18 | 37.30 / 37.44 | 46.45 / 46.83 | 42.57: **fail** (0.93-0.94 of the line) |
| 8K prefill | 1758-1779 | — | 2938-3110 | 2827: **fail** (0.63) |
| 8K decode | 18.68-18.77 | — | 18.52-18.85 | pass |

- C4 gains 1.05-1.07x over main, with disjoint ranges.
- C1 and C2 overlap main.
- vLLM's batched C2/C4 outputs differ from its own solo greedy outputs (`greedy_ok` false); ours match.

Qwen3.8 Flash Next `3d39c092` (C1 / C2 / C4):

| Arm | Runs |
| --- | --- |
| this tree | 27.65 / 43.76 / 65.03 and 27.07 / 40.11 / 75.73 |
| main | 27.62 / 43.73 / 61.98 and 27.67 / 43.79 / 64.92 |

- The policy keeps Qwen3.8 on its old form at every cell.
- The second native run formed different waves (its C4 is above every arm), and its C1 sits 2% under
  main. That cell was re-run in f7e-q2 below.
- Llama 3.3 70B NVFP4 is dense, with no `llmp.moe.gemv`, so its cell cannot move and was not run
  (amendment 2).

Qwen3.8 C1 was re-run in f7e-q2 (n, m, m, n): this tree 19.85 and 27.53, main 27.22 and 27.57.
- The first arm started straight after f7e-t2's build on the same Spark (RE-057). Its prefill wall
  was 1.10 s, against 0.58-0.59 s in every other run, so the whole run was slow, not its decode
  path.
- The last arm, 27.53, lies within main's 27.22-27.57. The cell does not regress.
- By construction a single token never takes the policy.

**Scout NVFP4 is still not served:** C4 and 8K prefill fail.

## Open: per-op gaps to vLLM

**C4: 4.7 ms to the line.** The step is 99.6 ms at 40.18 tok/s against 94.0 ms.
- The weight-scale move at import would save 3.3 ms. Declared W4A4 dense weights would be stored as
  scale atoms, which needs the few-row vector kernels (C1-C3) to read atoms. F7c moved the atoms
  out of import.
- Merging q/k/v and gate/up into one quantization and one product, as vLLM does, would remove about
  2.6 ms of per-call quantization. It would also move k and v (2.9 ms on the vector kernels) into
  the q GEMM's tiles.
- Owner attention: 6.7 ms, against FA2-decode's packed 5 heads.

**8K prefill.**
- Port or adopt an FA2-class D128 prefill kernel. vLLM runs FA2, not packed GQA. GGML's MMA
  reaches about 20 TFLOPS.
- Shared activation quantization would save about 0.15 s.
