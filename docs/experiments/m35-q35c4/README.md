<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-C4: qwen35 batched-decode scaling (M3.5, 2026-11-17)

F17 left C4 decode below D-085 for every Qwen3.8-27B format. This slice
looked for one shared cause in qwen35's batched decode, measured with
per-step kernel censuses on `spark`.

There was no single cause. The C1-to-C4 cost splits into two parts:

- **The decode module's vector products (FP8, NVFP4).** These are the
  formats whose products run in the decode module. Each warp computes one
  output row, so every row re-reads every input row's F32 segment from
  L1/L2:
  - that is 64 bytes per input row per 16-value segment, beside 8 to 16
    bytes of weight;
  - at four input rows the input traffic, not the weight's bytes, bounds
    the product.
- **Per-owner small kernels (all formats; the whole EXL3 gap).** Each GDN
  layer runs these once per owner:
  - convolution, history and recurrence (`GdnColumnsKernel` 4 x 20 us);
  - the key-grouped q/k repeat;
  - the output concat;
  - the state stores.

  Attention also runs once per owner: `owner_attention` does not match
  qwen35. Its scaled scores, head size 256 and 24/4 heads fail both owner
  recipes (`AcceptsOwnerAttention`, `OwnerCommonScaledPays`). Together this
  is about 1,200 extra kernels a step at C4.

## Census (nsys, `--cuda-graph-trace=node`, 1,024-token prompts, last 24 decode steps)

`run.sh nsys-c` / `nsys-vllm-c`. The vLLM arms are eager: on the GB10, nsys
drops graph-node records for Torch graphs. ExLlamaV3's trace recorded only
3 kernels and is not used.

| Key | Native C1 ms/step | Native C4 | Native C4, this slice | vLLM C4 (eager) |
| --- | --- | --- | --- | --- |
| NVFP4 | 86.0 | 140.6 | 103.5 | 97.2 |
| FP8 | 126.3 | 164.0 | 156.4* | 141.8 |
| EXL3 4.0 | 67.1 | 77.7 | (unchanged) | n/a |

\* The FP8 census ran with the first form (4 rows a warp everywhere), before
the screen chose (2,1) for FP8.

Per-op C1 to C4, native:

- **FP8 products:** +30.3 ms.
- **GDN `GdnColumnsKernel`:** +3.1 ms. The recurrence is not the gap:
  vLLM's batched `fused_recurrent_gated_delta_rule_packed_decode_kernel`
  takes 74 us a layer against our 4 x 20 us.
- **Attention:** +1.3 ms (4 per-owner `flash_attn_ext_f16` launches against
  vLLM's one split-KV launch).
- **Other per-owner kernels** (conv, repeat, concat, history, set_rows): about
  +1.3 ms.
- **Idle between kernels** (EXL3: 1.9 to 4.3 ms).

At C4, vLLM runs FP8 gate/up (N 34,816, K 5,120) as one CUTLASS blockwise
GEMM in 805 us. Our two vector kernels took 2 x 500 us.

## The change

`src/kernels/decode/templates.cuh` adds `VectorOutsKernel`:

- Each warp computes 2 or 4 adjacent output rows from one load of each input
  row's segment, optionally prefetching 2 segments.
- Each output row keeps VectorKernel's fmaf sequence, so it keeps the same
  bits (checked: the chunk-4 quality dumps below are equal to main's).

`VectorOutsOf` takes it only in the cells the screen measured at 1.05x or
better:

- exactly 2 or 4 input rows;
- at least 160 blocks;
- on sm_121;
- for NVFP4 split and FP8 block-scaled split.

Everything else keeps VectorKernel.

Screen (`llmp_decode_templates --case nvfp4_dense|fp8_scaled --rows R`,
Qwen3.8-27B's shapes added; a screening build with a temporary
`LLMP_DIAGNOSTIC_VECTOR_OUTS` switch, not in this tree; `screen.py`), median
us. Forms are outs,depth; 1,1 is VectorKernel and 1,2 the pipelined
VectorKernel (the incumbent from K 8,192):

| Cell | 1,1 | 1,2 | 2,1 | 2,2 | 4,1 | Chosen |
| --- | --- | --- | --- | --- | --- | --- |
| NVFP4 r4 K5120 N17408 | 398 | 434 | 252 | 280 | **227** | 4,1 (1.75x) |
| NVFP4 r4 K6144 N5120 | 147 | 163 | 103 | 115 | **71** | 4,1 (2.06x) |
| NVFP4 r4 K17408 N5120 | 422 | 453 | 339 | **316** | 352 | 2,2 (1.43x over 1,2) |
| NVFP4 r2 K5120 N17408 | 226 | 244 | 216 | **208** | 215 | 2,2 (1.09x) |
| NVFP4 r2 K17408 N5120 | 240 | 244 | 263 | **232** | 277 | 2,2 (1.05x over 1,2) |
| FP8 r4 K5120 N17408 | 477 | 490 | **402** | 517 | 427 | 2,1 (1.19x) |
| FP8 r4 K17408 N5120 | 746 | **474** | 624 | 518 | 614 | 1,2 (incumbent) |
| FP8 r2 K5120 N17408 | **379** | 384 | 380 | 412 | 402 | 1,1 (incumbent) |

The tiles (`llmp.decode.matrix`) and W4A4 GEMM (`llmp.nvfp4.gemm.cutlass`)
lose at 2 and 4 rows on these shapes: NVFP4 r4 K5120 N17408 tiles 371, W4A4
268. Moving 2 to 4 rows to the tiles (`vector_rows 1`) roughly halved C4
end to end (FP8 13.5, NVFP4 19.9 tok/s).

## End-to-end A/B (`run.sh batch`, main refbuild `d806e2c7` against this tree, 2 runs each, spark)

| Key | C1 old / new | C2 old / new | C4 old / new |
| --- | --- | --- | --- |
| NVFP4 | 11.50 / 11.51 | 21.88 / 22.26 | 28.25 / 37.91 (+34%) |
| FP8 | 7.90 / 7.90 | 15.49 / 15.47 | 24.44 / 27.27 (+11.6%) |
| EXL3 4.0 | 14.88 / 15.00 | 27.55 / 27.98 | 49.78 / 50.94 (not touched) |

## Gate (prereg.json)

Measured on `spark` (job `q35c4-gate2`). Each arm ran 3 times, arms
alternated per key, and the page cache was dropped before each arm. Native
is this tree; references are vLLM v0.33.0 (`speed.sh reference`, C4) and
ExLlamaV3 v1.6.6 (`exl3_speed.py`, 3 repeats at concurrency 4). Medians, in
decode tok/s:

| Key | Native C1 / C2 / C4 | Reference C4 | C4 ratio | Bound 0.909 |
| --- | --- | --- | --- | --- |
| NVFP4 | 11.49 / 22.24 / 37.95 | 44.57 | 0.851 | fails |
| FP8 | 7.92 / 15.50 / 27.26 | 30.25 | 0.901 | fails |
| EXL3 4.0 | 14.86 / 27.66 / 50.37 | 58.93 | 0.855 | fails |

C4 fails on all three keys. The slice still lands its gain, per prereg.json:

- **Gain:** C4 rises from 0.63 to 0.85 (NVFP4) and from 0.81 to 0.90 (FP8).
- **No regression:** C1 and C2 are unchanged against main (A/B above, ranges
  overlapping).
- **Gap stays open:** the remaining C4 gap stays a plan item, with the census
  diff above (rule 11: the formats stay scheduled until they pass).

Qwen3.8 Flash Next (`qwen38` family, `speed_gate.py run`, job `q35c4-fn2`):
- Its MTP drafter was being re-imported after the StableID reseal, so this
  check ran without speculation.
- 3 alternated blocks per arm, decode tok/s, median.
- C1 / C2 / C4: old 27.17 / 43.37 / 64.54, new 27.16 / 43.34 / 64.30
  (ratio 1.000 / 0.999 / 0.996, ranges overlapping).
- No regression.

## Quality

F17's same-format gate on short prompts at prefill chunk 4, so that every
step's products take the 4-row forms, against F17's vLLM dumps and bounds
(unchanged):

| Key | Hard mismatches | PPL delta | Mean abs dNLL |
| --- | --- | --- | --- |
| NVFP4 | 23 (limit 84) | 1.24% (limit 2.0) | 0.129 (limit 0.2) |
| FP8 | 0 (limit 3) | 0.08% (limit 2.0) | 0.042 (limit 0.0687) |

Both pass. Both dumps equal main's refbuild dumps row for row (1,024 rows),
apart from the engine pin.

## Open

- **C4 per-owner overhead (all formats, the whole EXL3 gap):**
  - batch the per-owner GDN conv, history and recurrence (or one
    owner-cohort launch);
  - read key-grouped q/k in the recurrence instead of repeating them (an IR
    parameter of `kGatedDeltaNet`);
  - let `owner_attention` take scaled D256 with GQA 6 (measured against
    the 4 vector launches);
  - fewer concats.
- **Further FP8/NVFP4 product work** (our vector kernels against vLLM's
  CUTLASS GEMMs at C4); the screen's VectorOutsOf for other decoders (MXFP8,
  MXFP4, NVFP4 atoms, Q8) and devices (sm_86).

Files: `run.sh` (modes nsys-c, nsys-vllm-c, nsys-exl3-c, batch, plans),
`census.py`, `nsys_client_c.py`, `exl3_nsys.py` (D2f-1e's), `nsys_wrap.sh`,
`plans_wrap.sh`, `screen.py`, `prereg.json`. Raw traces and outputs stayed in
`~/.local/share/llmp/q35c4` on `spark` and were deleted at hand-back.
