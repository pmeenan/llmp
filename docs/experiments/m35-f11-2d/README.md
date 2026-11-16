<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11-2d: affine decode products at 2 to 4 rows

Slice F11-2d of M3.5 (2026-11-15), on F11's Llama 3.3 70B checkpoints
([F11 report](../m35-f11-llama33-70b/README.md), [F11-2b](../m35-f11-2b/README.md)).
Pre-registration: [prereg.json](prereg.json), written before the table, quality and
end-to-end runs it governs. Runs: [run.sh](run.sh) (spark-b for Llama, spark for
Qwen3.8 MLX).

## What changed

- **Input prepared once a product.** F11-2b's tensor-core vector kernel
  (`AffineVectorKernel`, `src/kernels/decode/decode_affine.cu`) prepared its
  input in every block: each of a product's blocks (896 for Llama's gate/up
  GLU) read every input row over all of K for the F16 prescale and split it
  into parts, so input work grew with rows x blocks. Now, when the caller
  gives scratch (`decode::AffineVectorScratch`; the selected-products source
  requests it for every affine `vector` / `vector_glu` call), a small kernel
  (`AffinePrepareKernel`) computes each row's F16 prescale, its F16 parts in
  fragment order and (MLX) each group's input sum once; the product kernel
  copies each stage's parts and sums into a 2-stage `cp.async` ring beside
  the codes, or, where the ring does not fit beside the codes without
  lowering residency, reads them from global memory (L2). The values are the
  same bits as each block's own preparation
  (`DecodeGpuTest.AffinePreparedInputMatchesEachBlocksOwn`).
- **F16 tiles for every affine model.** The codes minus the zero point (or
  8) are exact in F16 as in BF16, and F11-2b's exact power-of-two prescale
  gives the two F16 parts the F32 input's range and its value within 2^-22
  (BF16's three parts: 2^-23) in two thirds of the columns, so 4 rows fit
  one n-tile. The BF16 three-part path is gone.
- **Re-measured device table.** `affine_tiles.h` is keyed by groups a chunk,
  offset form (MLX) and kind (plain, one-input GLU, act-order two-input GLU)
  with a second row of thresholds, `AffinePreparedRule`, for where the
  prepared input runs (it is a speed-only feature: it runs only where it
  won, below that each block prepares its own). Both are derived by
  DevThresh's rule from 3-pass sweeps on the GB10 (spark-b `--gpu`) and the
  RTX 3080 Ti (hostlock), `llmp_decode_templates --case affine_decode` with
  `.tiles` (production's choice), `.tiles.inblock` and `.tiles.global` arms.
- **Act-order GLUs on tiles from 2 rows.** The two-gather GLU (GPTQ
  `desc_act`, compressed-tensors `actorder`) took the F32 kernel up to 16
  rows in F11-2b's table; it now takes tiles from 2 rows.
- **PDL.** Both kernels wait (`cudaGridDependencySynchronize`) before any
  read of the previous kernel's output; `tools/pdl_audit.py` over the
  spark-native `decode_affine.cu.o` finds no access before a wait (0 of the
  judged functions).

## Product level (GB10, medians of 3 passes, us)

`own` is each block preparing its own input (F11-2b's structure with F16
tiles), `new` is production's choice. Llama 3.3 70B shapes, AWQ:

| Product | rows | F32 | own | new |
| --- | ---: | ---: | ---: | ---: |
| gate_up GLU (K 8192, N 2x28672) | 1 | 1053 | 1052 | F32 (table) |
| | 4 | 2317 | 1079 | 1075 |
| down_proj (K 28672, N 8192) | 4 | 1430 | 699 | 609 |
| q_proj (8192 x 8192) | 4 | 419 | 173 | 158 |
| v_proj (8192 x 1024) | 4 | 78 | 43 | 31 |
| act-order gate_up GLU (GPTQ) | 4 | 2559 (F11-2b's choice) | 1106 | 1106 |

GPTQ and compressed-tensors (BF16 models) now run the F16 kernel, so their
plain products match AWQ's.

## End to end: Llama 3.3 70B (spark-b `--gpu`, `f112d-e2e1`)

New (this tree on `fca24820`) against the main refbuild `fca24820`, both
spark-native, page cache of the artifact and both build trees dropped before
every server start, arm order alternating per format. Batch: 1,024-token
prompts, 128 tokens, 4 slots; decode tok/s; every greedy check passed.
Bound: native >= vLLM / 1.10 at C1/C2/C4 (AWQ v0.33.0 5.92/11.66/22.70, GPTQ
5.91/11.60/22.57; compressed-tensors against GPTQ's), every cell >= main / 1.10.

| Format | Cell | New | Main | New / main | New / vLLM |
| --- | --- | ---: | ---: | ---: | ---: |
| AWQ | C1 | 5.48 | 5.55 | 0.987 | 0.926 |
| AWQ | C2 | 10.75 | 10.80 | 0.995 | 0.922 |
| AWQ | C4 | 20.07 | 19.16 | 1.048 | **0.884** |
| GPTQ | C1 | 5.53 | 5.51 | 1.004 | 0.936 |
| GPTQ | C2 | 10.65 | 9.24 | 1.153 | 0.918 |
| GPTQ | C4 | 19.63 | 11.90 | 1.650 | **0.870** |
| CT | C1 | 5.51 | 5.50 | 1.002 | 0.932 |
| CT | C2 | 10.64 | 9.26 | 1.149 | 0.917 |
| CT | C4 | 19.59 | 11.95 | 1.639 | **0.868** |

8K prompt, one slot, 128 tokens, median of repeats 2 and 3 (vLLM C1 decode
AWQ 5.54, GPTQ 5.58; prefill 393/384):

| Format | Decode new / main | New / vLLM | Prefill tok/s new / main |
| --- | ---: | ---: | ---: |
| AWQ | 5.216 / 5.206 | 0.942 | 417.9 / 412.6 |
| GPTQ | 5.187 / 5.186 | 0.930 | 406.4 / 409.3 |

AWQ re-measured (`f112d-rep`, 3 more runs an arm, order alternating), all
4 runs an arm, decode tok/s range (median):

| Cell | New | Main |
| --- | --- | --- |
| C1 | 5.48 to 5.53 (5.53) | 5.48 to 5.55 (5.53) |
| C2 | 10.75 to 10.84 (10.78) | 10.69 to 10.80 (10.72) |
| C4 | 20.07 to 20.22 (20.17) | 18.98 to 19.16 (19.08) |

C1 and C2 are main's within its spread (the first runs' 0.987 and 0.995
were run-to-run noise); C4 is 1.057x
main with non-overlapping ranges. C4 against vLLM: 0.889 at the median.

C1 and C2 pass the vLLM bound in every format; C4 does not (0.87 to 0.88).
No cell is below main / 1.10; act-order C2/C4 gain 1.15x and 1.65x (the GLU
on tiles from 2 rows).

## Where C4's remaining time goes (nsys, AWQ new, `f112d-e2e1`)

`tools/nsys_steps.py` over C1 and C4 runs (64 tokens, last 50 decode steps,
`--cuda-graph-trace=node`): the step span grows from 180.7 to 196.4 ms
(+15.6 ms) and the idle gap after a step from 1.1 to 4.4 ms, so a C4 step
costs 200.8 ms (19.9 tok/s). vLLM's 22.70 tok/s is 176 ms a step; the
bound needs 193.8 ms. By kernel, C4 against C1:

| Kernel | C1 ms | C4 ms | Diff |
| --- | ---: | ---: | ---: |
| gate_up GLU (F32 at 1 row, tiles at 4) | 85.2 | 87.4 | +2.2 |
| q/o/down products (tiles) | 76.0 | 78.9 | +2.9 |
| k/v products | 6.2 | 7.2 | +1.0 |
| input preparation (new) | 0 | 1.9 | +1.9 |
| decode attention (`flash_attn_ext_vec`, one launch a row: 80 -> 320) | 3.3 | 11.1 | +7.8 |
| its combine and the KV stores (`k_set_rows` at C1, `GroupedStores` at C4) | 1.5 | 2.9 | +1.4 |
| lm_head (8.9 ms at both), norms, rope, sampling | | | < 0.5 each |
| host gap between steps | 1.1 | 4.4 | +3.3 |

The products are now nearly flat from 1 to 4 rows (+8 ms of 16.9 ms of
kernel growth, including the preparation). The largest remainder is
decode attention running one launch per row (sequence) and the per-row
combine and stores (+9.2 ms), then the host's step gap (+3.3 ms); the
attention growth alone exceeds the 7 ms the bound needs. One decode-attention launch over every row's
sequence (a segment-table form, as S1b-2a plans for verify graphs) is a
shared attention change, not this slice's: it is the named lead for the C4
exception, with the host step gap second.

## Quality (spark-b `--gpu-functional`, `f112d-q1`)

F11's gate at prefill chunk 16 (every linear a decode product) against the
FP32 truth and vLLM's three geometries. Rule: mean |dNLL| <= vLLM's smallest,
|PPL change| <= vLLM's largest, hard mismatches <= vLLM's largest.

| Format | Phase | Native mean / PPL / hard | vLLM smallest mean, largest PPL | Pass |
| --- | --- | --- | --- | --- |
| AWQ | short | 0.00088 / 0.0096 / 0 | 0.00270, 0.0181 | yes |
| AWQ | depth | 0.00114 / 0.0043 / 0 | 0.00296, 0.0064 | yes |
| GPTQ | short | 0.00191 / 0.0124 / 0 | 0.02129, 0.1645 | yes |
| GPTQ | depth | 0.00203 / 0.0003 / 0 | 0.02337, 0.1348 | yes |
| CT | short | 0.00191 / 0.0014 / 0 | 0.02040, 0.0952 | yes |
| CT | depth | 0.00219 / 0.0059 / 0 | 0.02283, 0.0687 | yes |

GPTQ and compressed-tensors moved from BF16 to F16 parts and stay about 10x
closer to the truth than BF16 vLLM.

## Qwen3.8 Flash Next MLX 4-bit (served; groups of 32)

Artifact `9d322a6d...`; its tiles moved from BF16 to F16 parts. Main arm:
refbuild `8c2fb86e` (this tree's base after the rebase).

**Speed** (spark `--gpu`, `f112d-mlx`; counting-sequence IDs, 22,891 of them,
`--ignore-eos`, every request generated its 128 tokens; order new, main,
main, new for batch). Decode tok/s, new / main:

| Cell | Run 1 | Run 2 | 8K (median of repeats 2, 3) |
| --- | --- | --- | --- |
| C1 | 24.32 / 24.26 | 24.28 / 24.33 | 23.63 / 23.81 (0.992) |
| C2 | 36.65 / 36.08 | 36.79 / 36.52 | |
| C4 | 50.37 / 49.12 | 50.33 / 50.61 | |

Every cell is within main / 1.10 (0.99 to 1.03).

**Quality** (Teacher32, `llmp_qwen38_quality_diag --teacher-only --mode
mlx_norm_fix`, against TensorFold MLX's heads `f80b4a7a...`, the payload F11-2b
regenerated; spark-b `f112d-t32b`, `f112d-t32c`). Mean NLL (target match;
argmax agreement with TensorFold), by prefill chunk (decode products at that
many rows):

| Chunk | Main | New |
| ---: | --- | --- |
| 1 | 0.8339 (28/32; 32/32) | 0.8339 (28/32; 32/32), same bits |
| 4 | 0.7957 (28/32; 32/32) | 0.7705 (28/32; 32/32) |
| 8 | 0.8091 (28/32; 32/32) | 0.7763 (28/32; 32/32) |
| 16 | 0.8613 (28/32; 32/32) | **0.8890** (28/32; 32/32) |
| 512 | 0.8680 (27/32; 31/32) | 0.8680, same bits |
| mean of 1-16 | 0.8250 | 0.8174 |

The pre-registered bound (mean NLL <= 0.8395 at chunk 16) fails in **both**
arms. Addendum a ([prereg.json](prereg.json)), written before the chunk 1/4/8
runs, re-gates on main's own spread across chunks: new's mean over the chunks
passes (0.8174 against 0.8250 x 1.02) but its worst chunk does not (0.8890
against main's worst 0.8613), so the MLX gate is **not passed**. The per-row
differences at chunk 16 go both ways (rows 5, 13, 25 worse; 8, 11, 14 better).
The tile products are row-invariant (a row's bits do not depend on the other
rows, and split-K follows N, K and the device only), so chunks 4, 8 and 16 run
the same product arithmetic for a row; what differs between chunks is how the
prompt is chunked, which moves main by 0.066 NLL. No product shape responsible
for chunk 16 alone has been found. Open: an arm with a third F16 part (or
BF16's three parts) at 16 rows would show whether the input's 2^-22 (against
2^-23) matters; until then the MLX result is recorded, not passed.

The Qwen3.8 MLX `models` and `gpu` tests (`-R 'FrozenDigests|Qwen38|Mlx|DecodeGpu'
-L 'gpu|models'`, spark): 131 of 132 passed; the one failure,
`DecodeGpuTest.SelectedGluCapturesSameAndMixedFormatsInBothOperandOrders`,
bound an affine GLU without the scratch it now requests (the test gave the
act-order gate's scratch only); fixed in the test, passing on the 3080 Ti and in
spark-b's shared set. One skip, the opt-in 106 GB publication half
(`LLMP_TEST_MLX_PUBLICATION_STORE`).

## Outcome

Llama: decision tree B (quality passes, no cell below main / 1.10, C4 below
vLLM / 1.10): the faster kernel lands and F11's speed exception narrows to C4
(0.87 to 0.89 of vLLM), with the lead above. Qwen3.8 MLX: speed passes, the
Teacher32 gate is not passed (above); landing waits on that ruling or the
three-part arm.
