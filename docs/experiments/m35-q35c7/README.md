<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-C7: Qwen3.8-27B EXL3 C4 against ExLlamaV3, per-op diff (M3.5, 2026-11-18)

Q35-C6 left EXL3 4.0 at 0.901 of ExLlamaV3's C4 (line 0.909) and took its
census against vLLM only. This slice took ExLlamaV3's own kernel census,
landed the one lever that keeps every bit (the norm and its F16 conversion
in one launch), and re-gated 4.0 and 3.0 the same day on `spark-b`.
Bounds and the decision tree: `prereg.json`, written before the gate.

## Census against ExLlamaV3 (job `q35c7-census1`, spark-b, main `1e8611e9`)

`run.sh nsys` (Q35-C4's nsys-c, the last 24 decode steps) for native;
`run.sh exl3-ops` (D2f-1e's `exl3_ops.py --profile`: torch.profiler over 10
decode steps of ExLlamaV3 v1.6.6 with its graphs) for the reference. C4,
1,024-token prompts. ms a step:

| Operation | Native 4.0 | ExLlamaV3 4.0 | Native 3.0 | ExLlamaV3 3.0 |
| --- | --- | --- | --- | --- |
| Step wall | 72.3 | 67.6 | 60.1 | 54.3 |
| Trellis products (head included) | 62.2 (369 GEMM + 32 GEMV) | 61.9 (incl. `exl3_mgemm` pairs) | 48.6 | 45.2 |
| GDN recurrence | 4.39 (F32 state, 91.5 us a layer) | 1.72 (FP16 state, 35.9 us) | 4.42 | 1.75 |
| Norms before products | 0.74 + 0.73 F32-to-F16 conversion | 0.50 (F16 output) | 0.72 + 0.71 | ~0.5 |
| GDN beta/alpha products | 0.76 (two F16 vector products) | 0.36 (`gdn_ba_gemv_rows`, one) | | |
| Attention | 1.26 + 0.11 mask range | 1.25 + 0.04 combine | 1.28 | |
| Idle | 1.5 | ~0.7 | 1.5 | |

- **The recurrence's state format is the largest difference (2.7 ms a step on
  both keys).** ExLlamaV3's `Cache(recurrent_dtype=torch.half)` default keeps
  the GDN state in FP16 (`modules/gated_delta_net.py`: "stored in fp16 (the
  cache's default for GDN and KDA layers)", computed in FP32, rounded once a
  pass). Native keeps F32 (components/gdn.cc's state contract): 48 layers ×
  4 owners × 3.1 MB read and written is 1.2 GB a step, 275 GB/s at 4.4 ms,
  the GB10's bandwidth. No kernel change closes it at F32.
- **3.0's products are 3.4 ms slower than ExLlamaV3's**, unlike 4.0's: native
  runs 28 K2 products a step through the upstream GEMV at 102 us each
  (2.9 ms) where ExLlamaV3 issues one K2 `exl3_mgemm` a step, and its K3
  products split across two GEMM instances and multi-GEMMs.
- Norm and conversion: 1.48 ms native against 0.50; the lever below.

## Lever: the norm writes the product's F16 input (`llmp.rms_norm_mul_f16`)

When a plan's `ggml.rms_norm_mul.fused` step is followed by the
`ggml.convert` of its F32 rows (the trellis products' input staging,
planner `trellis_products`), lowering now emits one launch
(`RmsNormMulF16Kernel`, llmp_fused.cu) that writes both: the F32 rows with
GGML's reduction order and arithmetic, and their round-to-nearest F16 copy.
Both outputs are bit for bit the two recipes' (`qwen38_fused_test`
`NormMulF16*`, both variants of GGML's reduction, sm_86 and GB10), so quality
is unchanged. The pairing needs both steps on one lane, in one lane region
and on the same side of the prologue (`ggml_lower_test`
`FusedNormPairsWithTheConversionOfItsProductOnly`). Every model whose norm
feeds an F16-input product this way takes it (the EXL3 families).

Operator, 4.0 C4 census (`q35c7-gate1`/`q35c7-gate2` step 1): 129 launch pairs, 1.478 ms
a step (5.8 + 5.7 us), become 129 launches of 4.8-4.9 us, 0.62 ms (2.38x);
1,724 kernels a step become 1,595.

## Same-day gate (job `q35c7-gate2`, spark-b)

`gate.sh`: three rounds per key of three arms (candidate, main `1e8611e9`'s
refbuild, ExLlamaV3 v1.6.6 `exl3_speed.py` at concurrency 1, 2, 4, median of 3
repeats), the order rotated by round, each arm's files dropped from the page
cache first. Decode tok/s, median (range) of 3:

| Key | Candidate C1 / C2 / C4 | Main C1 / C2 / C4 | ExLlamaV3 C1 / C2 / C4 | C4 ratio | 0.909 |
| --- | --- | --- | --- | --- | --- |
| EXL3 4.0 | 15.03 / 28.57 / 53.79 (53.65-53.88) | 15.01 / 28.53 / 53.63 (53.46-53.82) | 15.84 / 29.71 / 58.49 (58.43-59.28) | 0.920 | meets |
| EXL3 3.0 | 18.18 / 34.35 / 64.21 (64.08-64.41) | 18.21 / 34.52 / 64.28 (64.23-64.37) | 17.61 / 34.15 / 73.68 (73.65-73.72) | 0.871 | fails |

- **The lever is neutral end to end** (candidate/main 0.995-1.003 on every
  cell, within main's range): the conversion it removes ran while the next
  product launched (programmatic dependent launch), so it was mostly off the
  critical path. An earlier candidate without the kernel's
  `ggml_cuda_pdl_lc` (job `q35c7-gate1`, killed after 4.0's rounds) ran C2
  0.8% below main: the dependent product then waited for the norm to end.
  It is kept under the paper-cut rule (operator 2.38x, no cell regressing).
- **4.0 meets the line today, and main would too (0.917):** ExLlamaV3 ran
  58.49 here against 59.30 in `q35c7-gate1` two hours earlier on the same
  host (0.904 there). The pass rests on the reference's day-to-day spread,
  not on this change; against its fastest round (59.28) the candidate is
  0.907.
- **3.0 is 0.871** (F17: 0.81): 7.4 ms a step short of ExLlamaV3, 2.7 ms of
  it the FP16 recurrence and 3.4 ms the K2/K3 product plans.

## Open (scheduled until served)

- **GDN recurrent state in FP16, as ExLlamaV3's default** (2.7 ms a step on
  both keys, about 4% of 4.0's step): a state-format choice across every GDN
  kernel (decode owners, columns/lanes, chunked prefill, verify commit), the
  component's state contract, spill and the CPU reference. Quality must be
  measured against truth over long decodes before it can be a default
  (rule 11); otherwise a per-alias mode.
- **3.0's products** (3.4 ms): the K2 layers run the upstream GEMV at 4 rows
  (28 a step, 102 us); ExLlamaV3 runs them as `exl3_mgemm`. Q35-C6's screen
  measured the multi-GEMM 1.06-1.14x faster than the GEMV at K2: a fusion
  row for those shapes, then the K3 GEMM instance per shape.
- **The beta/alpha products as one** (0.76 against 0.36 ms) and idle time
  (1.5 against 0.7 ms).

Files: `prereg.json`, `run.sh`, `gate.sh`, `summarize.py`. Raw outputs under
`~/.local/share/llmp/q35c7` on `spark-b` are deleted at cleanup.
