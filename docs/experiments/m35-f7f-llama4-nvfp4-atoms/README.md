<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F7f: W4A4 NVFP4 scale atoms at import (Scout, Llama 3.3 70B)

Status (2026-11-19, round 6): **land-ready.** End to end against main (3 runs an arm,
disjoint ranges): Scout C1 1.033, C2 1.016, C4 1.035, 8K decode 1.030; Llama 3.3 70B
C1 1.007, C2 1.029, C4 1.194, 8K decode 1.005; bits identical to main. The rounds 4-5
one-row loss was the width of the atom line a block reads with the scales streaming
cold (round 6 below).
Pre-registration and amendments: [prereg.json](prereg.json).

## What the tree does

- **Import.** A declared W4A4 NVFP4 dense matrix (rank 2, one matrix, K a multiple
  of 64, N of 128) stores its block scales in CUTLASS's SM1xx scale atoms
  (`Layout::kScaleAtoms`, `RelayoutBlockScaledMatrix`). This is a lossless move of
  the same bytes, and the matrix keeps its tensor scale.
- **GEMM.** `llmp.nvfp4.gemm.cutlass` reads the stored atoms. It drops the per-call
  `SplitScalesToAtoms` move and the activation-scale memset; `QuantizeDenseRows`
  now zeroes the padded rows itself.
- **Decode vectors.** These read the atoms through `Nvfp4Atoms` (per segment), or,
  for whole 128-row atoms, through the CTA-staged form (`Nvfp4StagedAtoms` in
  `templates.cuh`). In the staged form, a block's 8 warps take rows that share
  32-byte atom sectors, and the block stages its whole K of their scales into
  shared memory before the unchanged vector arithmetic.
  - The staged form is bit-identical to the unstaged one (decode_gpu_test
    `StagedScaleAtomsKeepTheUnstagedBits`).
  - The staged form is also bit-identical to main's split products end to end
    (see Quality below).

## Operator screen (spark-b GB10, `llmp_decode_templates --case nvfp4_dense --atoms`, 7 batches)

The table gives split vector time / atoms time, so a value above 1 means atoms are
faster. The best form is listed per row count, with its range over the 13 shapes
(Scout's, 70B's and Qwen3.8 27B's). Forms are forced with
`LLMP_DIAGNOSTIC_ATOM_OUTS` (u = unstaged; 1, 2, 4 = staged output rows per warp).

| Rows | Vector, unstaged | Vector, best staged | GLU, unstaged | GLU, staged |
| --- | --- | --- | --- | --- |
| 1 | 0.91-1.04 | 0.93-1.04 (form 1) | 0.95-1.03 | 0.94-1.07 |
| 2 | 0.78-1.28 | 0.89-1.17 (form 2) | 0.91-1.01 | 0.87-1.04 |
| 4 (N 1024 only; the GEMM takes wider N) | 0.97-1.02 | 1.14-1.59 (form 2) | 0.98 | 0.97 |

- **Staging does not close the gap.** At one row, staged and unstaged are within
  each other's ranges. The N 1024 products lose 3-7% in both forms. At two rows the
  staged GLU is slower than the unstaged GLU.
- **Two tunings had no effect or made it worse.** These were a shared-memory
  carveout chosen for 4 resident blocks, and a carveout of 0 (0.52-0.96).
- **The scale sectors are not the bound.** Removing every global scale load (the
  staged form) left the two-row GLU 5-12% behind split. Split is no faster in
  scale traffic than staged shared memory, yet still wins. The per-row cost is
  therefore elsewhere: issue or latency in the two-row GLU, and launch latency for
  N 1024. An ncu comparison would be needed to name it.

Policy in the tree:
- staged form 1 at one row;
- staged form 2 at exactly 2 or 4 rows;
- unstaged at 3, 8 and 16 rows;
- staged GLU at one row only.

## End to end (spark-b, 3 runs per arm, alternated, page cache dropped; main = refbuild 909b28a7)

| Cell | This tree | Main | Ratio |
| --- | --- | --- | --- |
| Scout C1 decode tok/s | 18.93-18.94 | 19.04-19.06 | 0.994 (disjoint) |
| Scout C2 | 28.03-28.17 | 28.90-28.97 | **0.969** (disjoint) |
| Scout C4 | 41.09-41.21 | 40.20-40.44 | 1.020 (disjoint) |
| Scout 8K decode | 18.69-18.75 | 18.77-18.79 | 0.995 (disjoint) |
| Scout 8K prefill | 1776.9-1779.8 | 1758.8-1768.1 | 1.008 (disjoint) |
| Llama 3.3 70B NVFP4 C1 | 5.24-5.25 | 5.45-5.46 | **0.963** (disjoint) |
| Llama 3.3 70B NVFP4 C2 | 10.39-10.40 | 10.23-10.27 | 1.014 (disjoint) |
| Llama 3.3 70B NVFP4 C4 | 18.43-18.48 | 15.60-15.65 | 1.182 (disjoint) |

70B's C1 loss (-3.7%) exceeds what its shapes' one-row screen predicts (0.93-1.03,
mostly at parity). Whether every 70B product takes the staged form (first and
outputs whole atoms, scales 16-byte aligned), or some fall back to the unstaged
decoder, is unchecked (`--debug-plans` / kernel timing per op): the first thing
to look at next.

## Quality

Llama 3.3 70B NVFP4 was checked with `gate.sh native` on both arms over the same
prompts (1,024 and 9,216 IDs from `ids-l`):
- chunk 512, short and depth;
- CHUNK=1, short (every row through the one-row vector kernels).

Every logit record is identical to main's; only `engine_pin` differs. The tree
therefore keeps main's NVFP4 gate results against vLLM (F11). Scout: the
same three dumps are identical to main's too.

## Open

- Rows 1-2 lose end to end: 70B C1 -3.7%, Scout C2 -3.1%, Scout C1 and 8K decode
  -0.5%. The gate needs at least 1.05x where the
  feature runs and no slower cell. Options:
  - find the two-row GLU's and N 1024's per-row cost with ncu, which needs owner
    permission beyond G6b;
  - or, with a D-entry and owner sign-off, a second scale layout for the vector
    rows (+12.5% scale bytes).
- Verify plans (D-092) keep W4A4 products in the vector kernels up to 16 rows. There,
  rows 5-16 run unstaged atoms at 0.96-1.00x of split (screen 1), still unmeasured
  end to end.
- The RTX 3080 Ti (sm_86) never runs the GEMM, so every W4A4 row count would read
  atoms there; no screen has been made.

## Round 4 (2026-11-19, spark-b, main = refbuild b30e6ee1, 3 runs an arm alternated)

Kernel: `StagedAtomsKernel` fetches codes Depth segments ahead; whole groups carry no
per-segment guard and decode their scales first, so input loads issue ahead of the
first FMA as in main's pipelined VectorKernel (SASS). Policy: Depth 2 on the GB10,
two output rows a warp only from 160 blocks. A global-scale form (no staging,
`LLMP_DIAGNOSTIC_ATOM_SCALES=g`) and occupancy limits (`LLMP_DIAGNOSTIC_ATOM_PAD`)
measured the same or worse. Bits: decode_gpu_test 46/46 on the GB10 (both scale
forms, including the random-scale GEMM test), 44/44 on sm_86.

| Cell | This tree | Main | Ratio |
| --- | --- | --- | --- |
| Scout C1 | 18.75-18.79 | 18.96-19.01 | 0.990 (disjoint) |
| Scout C2 | 28.30-28.43 | 28.73-28.83 | 0.986 (disjoint) |
| Scout C4 | 40.81-40.88 | 40.02-40.17 | 1.019 (disjoint) |
| Scout 8K decode | 18.50-18.57 | 18.68-18.72 | 0.993 (disjoint) |
| Scout 8K prefill | 1764.6-1769.9 | 1766.4-1769.9 | 1.000 |
| 70B C1 | 5.23-5.24 | 5.41-5.43 | 0.966 (disjoint) |
| 70B C2 | 10.23-10.24 | 10.11-10.20 | 1.012 (disjoint) |
| 70B C4 | 18.33-18.40 | 15.55-15.60 | 1.177 (disjoint) |
| 70B 8K decode | 4.99 | 5.14 | 0.970 (disjoint) |
| 70B 8K prefill | 671-684 | 666-677 | 1.023 |

Per op (nsys, one decode burst): 70B C1 gate/up K8192 N28672 6006 vs 5788 ms (0.964),
q/o plus down 4907 vs 4685 ms (0.955); Scout's 2-row VectorOuts shapes 0.96, and its
2-row N 1024 (k/v, one wave) 146 vs 117 ms (0.80). Every other op is identical.


## Round 5 (2026-11-19, spark-b, main = refbuild b30e6ee1)

**Per-op cause.** Round 4's global-scale form (no shared memory, scale bytes read
from the atoms a segment at a time) ran within 0.2% of the staged form end to end
(70B C1 gate/up 596.7 vs 595.7 us a launch), so neither scale traffic nor staging
was the cost. The SASS of main's one-row kernel showed the arithmetic E2M1 decode
(nibble table, I2FP, FMUL by one half, FSEL for the sign, FMUL by the scale) at 10
instructions an element, 163 a 16-value segment with the FMAs, and the staged
kernel's loop added per-segment guards, 64-bit address math and a UE4M3 NaN branch
(BSSY/BRA) on top. At 230 GB/s a 16-value segment arrives every ~90 cycles an SM and
each costs ~160 issue slots of the SM's 4 a cycle, so these kernels were half
issue-bound, not purely byte-bound, and the atoms kernel's extra instructions were
its gap.

**What changed (bit-identical; all NVFP4 decode templates, split and atoms alike).**
- `Fp4Pairs` (decoders.cuh) on the Blackwell arch-specific targets (sm_100a/120a/
  121a): `cvt.rn.f16x2.e2m1x2` turns a byte's two E2M1 codes into an exact F16 pair,
  `HMUL2` by the UE4M3 scale (exact: at most 6 significant bits, 2^-10 to 2,880; a
  NaN scale stays NaN), then the exact widening to F32, so every product is the same
  F32 as `E2m1(code) * s` and the FMA sequence is unchanged: 3 instructions an
  element with the FMA. The sm_86 path keeps the arithmetic decode.
- `E4m3` and `Ue4m3` (float_formats.cuh) in integer selects (Ue4m3 multiplies the
  magnitude by NaN or one), so a segment's scale decode carries no branch.
- `StagedAtomsKernel`: whole groups are fetched without per-segment selects; the
  guarded tail fetch is peeled out of the loop. Loop body: 83.5 instructions a segment
  (main's pipelined split loop: 82).

**Bits.** decode_gpu_test 46/46 on the GB10 (both scale forms), 44/44 on sm_86 (the
arithmetic path there). Llama 3.3 70B NVFP4 `gate.sh native` dumps against main's
refbuild b30e6ee1 on the same prompts: chunk 512 short (1,024 records) and depth
(9,216) and CHUNK=1 short (1,024, every linear through the one-row vectors): every
record identical (jobs f7f-r5-gt2, f7f-r5-q2).

**Operator screen** (`llmp_decode_templates --case nvfp4_dense --atoms`, 7 batches,
split time / atoms time, job f7f-r5-scr3; `*` = atoms slower with disjoint ranges).
Policy: staged, depth 2 (depth 1 below 160 blocks), one output row a warp at one row,
two at two rows, at four rows two from K 8,192 and four below.

| Shape | Rows 1 | Rows 2 | Rows 4 (vectors run here only in verify plans at N >= 5120) |
| --- | --- | --- | --- |
| K5120 N5120 | 0.987 | 0.965 | 0.887* |
| K5120 N1024 (Scout k/v) | 0.941* | 0.977 | 0.995 |
| K5120 N8192 (Scout gate/up) | 0.977 | 1.006 | 0.929* |
| K8192 N5120 (Scout down) | 0.960 | 1.005 | 1.006 |
| K8192 N8192 (70B q/o) | 0.995 | 1.010 | 1.047 |
| K8192 N1024 (70B k/v) | 0.953 | 0.973 | 1.092 |
| K8192 N28672 (70B gate/up) | 1.019 | 1.023 | 1.021 |
| K28672 N8192 (70B down) | 1.026 | 1.311 | 0.941* |
| K5120 N17408 | 1.032 | 1.016 | 1.012 |
| K17408 N5120 | 0.987 | 1.126 | 0.833* |
| K5120 N10240 | 1.011 | 1.003 | 1.016 |
| K6144 N5120 | 1.019 | 0.998 | 0.918* |
| K5120 N12288 | 1.024 | 1.011 | 0.975 |

- The decoder change did not shorten the split vector itself on the large shapes
  (K8192 N28672 558.7 -> 566.0 us, K28672 N8192 587 -> 622 us between rounds, run to
  run; N 1024 shapes 1.11-1.12x faster): those kernels are byte-bound; the atoms
  kernel's extra instructions were what it could not afford, and they are gone (atoms
  K8192 N28672 0.986 -> 1.019, K28672 N8192 0.993 -> 1.026 against split).
- One-wave shapes (N 1024, 128 blocks) still lose ~5% at one row in every atoms form
  (unstaged 0.918, global scales 0.879, depth 2 0.904, depth 1 0.941): about 0.5 us a
  launch of latency no form hides at one wave.
- Four rows below K 8,192 (verify plans only; the GEMM takes these rows otherwise):
  two output rows a warp lost 0.62-0.87x, four rows a warp 0.89-0.98x; open.
- The sm_86 screen (RTX 3080 Ti, arithmetic decode): one row 0.90-1.05x, two rows
  1.02-1.91x (the split path there has no two-output form).

**Planner.** The 70B decode plan (`--debug-plans`, job f7f-r5-pl2) takes
`llmp.decode.vector.nvfp4.scale_atoms` for every linear at one row and `ggml.swiglu`
for the GLU: the `mul_mat_glu` pattern never forms a fused vector GLU for these
weights (the gate and up read one input and feed only the GLU, so the refusal is the
candidate check for `Fused(kMatMulGlu)`, not the graph shape; the same holds for main,
whose nsys showed two vector launches a layer). The fused atoms GLU measured 1.007x two
atoms vectors at K8192 N28672 and 0.913x at K28672 N8192, so fusing is not a lever
worth the planner work here; open as a note.

**End to end** (jobs f7f-r5-e2e5s, f7f-r5-e2e5l; 3 runs an arm alternated, page
cache dropped; this tree before the rebase onto 2648448e, main = refbuild b30e6ee1):

| Cell | This tree | Main | Ratio |
| --- | --- | --- | --- |
| Scout C1 | 18.97-19.10 | 18.87-19.00 | 1.006 (overlap) |
| Scout C2 | 28.53-28.72 | 28.76-28.77 | 0.993 (disjoint) |
| Scout C4 | 40.84-40.85 | 40.03-40.13 | 1.019 (disjoint) |
| Scout 8K decode | 18.61-18.65 | 18.69-18.70 | 0.996 (disjoint) |
| Scout 8K prefill | 1767-1778 | 1754-1765 | 1.005 (disjoint) |
| 70B C1 | 5.24-5.28 | 5.36-5.43 | 0.968 (disjoint) |
| 70B C2 | 10.39-10.46 | 10.03-10.21 | 1.023 (disjoint) |
| 70B C4 | 18.35-18.41 | 15.51-15.60 | 1.182 (disjoint) |
| 70B 8K decode | 5.00-5.03 | 5.14-5.15 | 0.970 (disjoint) |
| 70B 8K prefill | 683-685 | 671-685 | 1.007 (overlap) |

The 70B one-row cells did not move (round 4: 0.966 and 0.970) although the operator
screen now has every 70B shape at 0.995-1.026x of split and the decoder change left
the split kernel's time unchanged. The bench (two copies of one weight, 64 launches a
graph) is therefore not reproducing what costs the atoms kernel in the model's step;
the per-op nsys of round 5 (job f7f-r5-diag, below) is the next evidence.

**Per op in the step (job f7f-r5-diag, 70B C1, one burst):** gate/up K8192 N28672
595.7 us a launch against main's 572.4 (0.961); down 604.0, q/o 181.1 against main's
lumped 309.4 x 1.5 (0.955); k/v 25.1 against 25.9 (1.03, the depth-1 one-wave rule). The
same kernel binary on the same shape is at parity in the bench. The one difference the
bench removes: its scale buffers (14.7 MB a copy, two copies alternated) can stay in the
L2 between launches, while the step streams them cold. Every atoms form (staged lines of
16 B at a 512-byte stride, the global form's bytes at the same stride, the plain
unstaged decoder) reads the scale atoms as scattered 32-byte sectors a block, 1/8 of the
bytes in a DRAM-unfriendly pattern, where the split layout streams them; a 30-70% DRAM
efficiency on those bytes is the 4%. Round 4's lg = ln and the bench/step disagreement
both fit this and nothing else tried does.

Next (not run; the bench edit is in the tree): screen with cold scales
(`LLMP_DIAGNOSTIC_ATOM_COPIES=8`: eight weight copies so no scale buffer survives in
L2 between launches) at rows 1 for the default form and `LLMP_DIAGNOSTIC_ATOM_OUTS=4`
(Span 8: a block's eight consecutive rows read 128 contiguous bytes of each atom, a
whole L2 line). If the cold bench reproduces the step's 0.96 and form 4 closes it, the
staged policy takes Span 8 at one row; if no form reads the atoms efficiently, a block
per 128-row group (cluster or 16-row warps) or the owner's second scale layout is what
remains.

## Round 6 (2026-11-19, spark-b, main = refbuild b30e6ee1)

**The gap is the atom line width a block reads, visible only with cold scales.**
Round 5's bench ran two weight copies, and between two launches of one copy the
other copy's 117 MB of codes did not evict the 14.7 MB scale buffer: split and atoms
both read L2-warm scales (cold screen on spark, `LLMP_DIAGNOSTIC_ATOM_COPIES=8`, job
f7f-r6-cold, cross build: split K8192 N28672 one row 564.6 us with two copies, 580.9
with eight). A model step streams every scale byte from DRAM once, so the bench was
blind to how the atoms are read. Forced forms in the real 70B C1 step (one decode
burst under nsys, `F1_RUNTIME_ENV=LLMP_DIAGNOSTIC_ATOM_OUTS=...`; jobs f7f-r6-diag,
f7f-r6-diagb; us a launch):

| Linear (one row) | Span 2 (1 out/warp, 32 B an atom) | Span 4 (2 outs, 64 B) | Span 8 (4 outs, 128 B) | unstaged | global scales | main's split |
| --- | --- | --- | --- | --- | --- | --- |
| gate/up K8192 N28672 | 591.6 | 571.7 | **565.7** | 591.0 | 604.0 | 568.0 |
| q/o K8192 N8192 | 179.9 | 171.7 | **168.2** | — | — | ~177 (lumped with down: 307.3 over both) |
| down K28672 N8192 | 602.1 | **578.1** | past the default shared bytes (fell to unstaged, 633.9) | — | — | ~568 |
| k/v K8192 N1024 (one wave, depth 1) | 24.9 | 25.4 | 25.1 | 25.4 | 24.2 | 25.7 |

The cold bench agrees (split / atoms, rows 1, 7 batches, 8 copies): default form (Span
2) 1.009 at K8192 N28672 and 1.043 at K28672 N8192; Span 4 1.038 and 1.099; Span 8
1.041 (K28672 at Span 8 does not fit the default shared memory). Every shape except
the one-wave N 1024 products is at or above 1.0 at Span 4 and 8 (0.98 and 0.94-0.90
there; the policy keeps Span 2 at depth 1 below 160 blocks, 24.9 vs 25.7 in the step).

Scout's step (job f7f-r6-sdiag3, C1 and C2 bursts, us a launch; the policy's round-5
forms against Span 8 forced and main's split):

| Linear | C1 Span 2 | C1 Span 8 | C1 main | C2 Span 4 (round 5) | C2 Span 8 | C2 main |
| --- | --- | --- | --- | --- | --- | --- |
| gate/up K5120 N8192 | 110.4 | **106.2** | 112.8 | 112.4 | **110.0** | 109.8 |
| q K5120 N5120 | 73.7 | **66.1** | 73.0 | 72.5 | **70.1** | ~70 (lumped with down: 86.5 over both) |
| down K8192 N5120 | 112.8 | **104.1** | 106.4 | 114.8 | **109.2** | ~120 |
| k/v K5120 N1024 (one wave) | 17.5 | 17.5 | 16.8 | 21.7 (Span 2, the 160-block rule) | **18.5** | 19.1 |

**Policy (templates.cuh `StagedAtomsOuts`, `LaunchAtomsVector`).** At one and two
input rows the staged form starts at four output rows a warp (Span 8, a whole
128-byte line of every atom a block) and halves while its staged bytes exceed the
default shared memory; the 160-block minimum no longer narrows it (the one-wave k/v
products measured the same or better at Span 8 than at Span 2 in both steps). 70B
gate/up, q/o and k/v take Span 8, down (K 28,672: 56 KiB of scales a block) Span 4;
every Scout linear Span 8. Four input rows keep round 5's forms (verify plans only).
No shared-memory opt-in and no second scale layout. The kernels' arithmetic is
untouched (the forms already existed; the diags above ran them in the steps), so the
round-5 bit identity holds; decode_gpu_test reruns on the final tree.

**70B C1 step under the policy (job f7f-r6-diagc4, us a launch):** gate/up 569.0 (Span
8) against main's 568.0, down 580.3 (Span 4), q/o 169.3 (Span 8), k/v 25.1 against 25.7
(main's q/o and down lumped: 307.3 a launch over both); the burst's GPU time 11,681 ms
against main's 11,727 (round 5's policy: 12,118).

**End to end** (jobs f7f-r6-e2e6s4, f7f-r6-e2e6l4; 3 runs an arm alternated, page cache
dropped; this tree rebased onto 2648448e, main = refbuild b30e6ee1):

| Cell | This tree | Main | Ratio |
| --- | --- | --- | --- |
| Scout C1 | 19.68-19.76 | 19.04-19.08 | 1.033 (disjoint) |
| Scout C2 | 29.21-29.26 | 28.78-28.79 | 1.016 (disjoint) |
| Scout C4 | 41.53-41.62 | 40.09-40.19 | 1.035 (disjoint) |
| Scout 8K decode | 19.33-19.37 | 18.75-18.82 | 1.030 (disjoint) |
| Scout 8K prefill | 1771.5-1786.6 | 1757.9-1765.4 | 1.005 (disjoint) |
| 70B C1 | 5.47-5.48 | 5.43-5.44 | 1.007 (disjoint) |
| 70B C2 | 10.52-10.53 | 10.15-10.24 | 1.029 (disjoint) |
| 70B C4 | 18.55-18.57 | 15.54-15.59 | 1.194 (disjoint) |
| 70B 8K decode | 5.19 | 5.13-5.16 | 1.005 (disjoint) |
| 70B 8K prefill | 665.6-692.4 | 671.3-693.8 | 1.002 (overlap) |

Every cell is within or above main's range (the prereg's bound), the C4 gains are
kept, and the one-row cells that failed rounds 4 and 5 are now small wins. Land-ready
by the round-6 decision: rebased onto main 22bc161d, shared set and the NVFP4 models
tests on the final tree (jobs f7f-r6-fshared, f7f-r6-fmodels).

Open after landing:
- Four input rows (verify plans only, `verify_rows` above 1): the round-5 screen's
  losses below K 8,192 (0.83-0.93x) were measured with warm scales; a cold screen or a
  verify-plan step diag decides the Cols 4 form.
- The one-wave N 1,024 products lose ~0.5 us a launch at one row (25.1 vs 25.7 and
  17.5 vs 16.8 in the steps); no form hides a launch's latency at one wave.
- `llmp_decode_templates --atoms` should default to cold scales (8 copies): the warm
  bench misled rounds 3-5.

## Round 7 (2026-11-19, spark-b and spark, main = refbuild de090c96 of 22bc161d)

The adversarial review of round 6 found evidence gaps, not code faults: the 4-row and
5-16-row atom forms had only a warm screen, the GLU stayed at Span 2, the pre-registered
Qwen3.8 27B NVFP4 guard had never run, and the shared decoder change was unmeasured on
an FP8 model. Pre-registration: the round-7 amendment in [prereg.json](prereg.json),
written before any of the runs below.

**Cold screen** (`llmp_decode_templates --case nvfp4_dense --atoms`, 7 batches, now
8 weight copies by default so the scales stream from DRAM; split time / atoms time, 13
shapes; jobs f7f-r7-scr1c, f7f-r7-scr2, f7f-r7-scr3). Forms forced with
`LLMP_DIAGNOSTIC_ATOM_OUTS` (u unstaged; 1, 2, 4 output rows a warp = Span 2, 4, 8).

| Rows | unstaged | 1 out (Span 2) | 2 outs (Span 4) | 4 outs (Span 8) | Policy after round 7 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.96-1.06 | 0.94-1.06 | 0.98-1.09 | 0.86-1.07 (N 1024 one-wave 0.86, 0.93; else 0.97-1.07) | 4 (unchanged; the step diags of round 6 decide the one-wave shapes) |
| 2 | 0.91-1.29 | 0.88-1.14 | 1.00-1.24 | 1.02-1.29 | 4 (unchanged) |
| 3 (Cols 4) | 0.96 (0.955-0.963, disjoint) | **0.55-0.81** | — (was forbidden at rows below Cols) | — | 4: the padded row re-reads row 0 (rescreen below) |
| 4 | 0.54-1.04 | 0.51-1.21 | 0.84-1.73 | **0.96-2.26** where Span 8 fits (0.96-0.98 on three K 5,120-6,144 cells, within the split's range; K 28,672 falls back: 0.98) | 4 (was 2 from K 8,192, from the warm screen) |
| 5 (Cols 8) | 0.97-0.99 (disjoint on most) | **0.62-0.65** | — | — | 4 (rescreen below) |
| 8 | 0.98-0.99 (disjoint) | 0.92-0.99 | 1.37-1.81 | **2.06-2.99** (K 28,672 falls back: 0.99) | 4 (was unstaged) |
| 12 (Cols 16) | 0.99-1.00 | **0.72-0.79** | — | — | 4 (rescreen below) |
| 16 | 0.99-1.01 | 0.97-1.03 | 1.41-1.85 | **2.12-2.91** (K 28,672 falls back: 1.00) | 4 (was unstaged) |

- At 8 and 16 rows main's split `VectorKernel` has no several-output form and re-reads
  the input for every output row; four output rows a warp over the staged atoms share
  it, 2.1-3.0x. At K 28,672 Span 8 exceeds the default shared memory and the policy
  halves to Span 4 (1.39x and 1.85x at 8 and 16 rows).
- One output row a warp at four or more input rows is slow in every form (0.5-0.8x);
  round 6's rule "several output rows only at exactly Cols rows" sent 3, 5-7 and 9-15
  rows there, so the rule is gone: the padded input rows re-read row 0 (their sums are
  never written), and the form is the same at every row count a Cols serves.
- The unstaged decoder loses 1-4% at 3-16 rows (disjoint ranges): the scattered
  32-byte scale sectors. It remains only as the fallback for products that are not
  whole atoms.
- GLU (gate and up over two atom weights; the fused form only where the planner forms
  `Fused(kMatMulGlu)`, which the 70B and Scout plans do not): the vector policy applied
  (Span 8, halved to fit). Rows 1: 1.00-1.11 except K28672 N8192, where only Span 2
  fits two regions and measured 0.95-0.97 against the unstaged GLU's 1.02: a GLU at one
  or two rows that narrows to Span 2 takes the unstaged GLU. Rows 2: 1.07-1.55; rows 4:
  1.31-2.10; rows 5-16 unstaged (0.90-1.02; K28672 N8192 at 5 rows 0.90, open, verify
  plans only).
- Register report (sm_121a, `-Xptxas -v`): the policy's depth-2 staged forms use 48-149
  registers without spills up to Cols 8 (207 at Cols 8, Outs 4); Cols 16 at Outs 4 hits
  255 with 582/500 bytes of spills and still measures 2.1-2.9x. The GLU's Outs 4 forms
  spill at Cols 2-4 (44-656 bytes) and still win 1.1-2.1x; a leaner GLU form is open.

**Rescreen under the final policy (job f7f-r7-scr3, after the four-outs build; split /
atoms, default form):** rows 3 1.23-1.80 (K28672 N8192 0.889, disjoint: Span 8 does not
fit and the halved Span 4 form loses at Cols 4, so that case now takes the unstaged
decoder, 0.96-0.98); rows 4 0.96-2.26 (K5120 N5120 0.963 and N8192 0.979 overlap the
split's range; K28672 0.937, the same case); rows 5 1.39-1.99 (K28672 0.99, Span 4 at
Cols 8: 0.97-0.99); rows 12 1.64-2.26 (K28672 1.43 at Span 4); the GLU at one row with
the Span-2 rule: K28672 N8192 1.017, the others 0.97-1.10. The cells still below the split
vector: K 28,672 at 3-5 rows (0.96-0.99 on the unstaged fallback, disjoint at 3 rows:
0.961), three K 5,120-6,144 cells at 4 rows (0.96-0.98, within the split's range), rows
1 K17408 N5120 (0.97-0.99) and the one-wave N 1,024 GLU at one row (0.966; launch latency
in the bench, see round 6). Premise correction (review): 3 rows are not verify-only. The
declared GEMM starts at 4 rows for N >= 5,120 and 5 below (`Nvfp4GemmMinRows`), so a C3
decode step runs the 3-row vector over atoms, and off the GB10 (or with `fp4_inputs`
off) every row count 1-16 does; the 70B down K28672 N8192 at 3 rows (0.961, disjoint)
is therefore an open cell under the prereg bound, recorded here, not a verify-only one.

**Qwen3.8 27B NVFP4 guard (spark, job f7f-r7-e2eq27c; this tree on a new import
into the slice store against main on the shared store's `16271518…`, the same ID
(stable IDs, D-138; the new import's manifest carries the atoms layout); batch C1/C2/C4,
prompt 1,024, gen 128, 3 runs an arm alternated, page cache dropped):**

| Cell | This tree | Main | Ratio |
| --- | --- | --- | --- |
| C1 | 11.93-12.02 | 11.57-11.62 | 1.032 (disjoint) |
| C2 | 22.88-22.95 | 22.39-22.58 | 1.019 (disjoint) |
| C4 | 40.27-40.38 | 36.83-36.93 | 1.094 (disjoint) |

Main's cells reproduce Q35-C6's (11.55 / 22.42 / 36.78). C4's gain is the per-step
`SplitScalesToAtoms` XM6's census had measured at about 6.1 ms of a 108 ms step, now
gone (the GEMM reads the stored atoms); against vLLM's C4 of 44.87 the native C4 moves
from 0.820 to 0.898.

**Speculative C1 cell (spark, job f7f-r7-spec, queued at hand-back):** the MTP drafter
`mtp-Qwen3.8-27B-Q4_0.gguf` imported against the 27B NVFP4 target in both stores (job
f7f-r7-mtp, drafter ID `87f58820…` in both); bench.py speed, depth 1,024, gen 128, 3
repeats, `speculation = true`, 3 runs an arm alternated. Result: 21.54-22.17 tok/s
against main's 18.18-18.97 (9 repeats an arm): **1.177x, disjoint** (the verify rows take
the staged forms). The 27B C1/C2/C4 guard above ran on the round-6 policy build; its rerun
on the round-7 build (job f7f-r7-e2eq27d): C1 11.93-11.95 against 11.52-11.54 (1.035), C2
22.87-22.97 against 22.32-22.36 (1.027), C4 40.22-40.39 against 36.78-36.94 (1.093), all
disjoint.

**Decoder check on an FP8 model (spark, job f7f-r7-e2efp8; Qwen3.8 27B FP8 `d79f7cff…`
from the shared store in both arms, batch C1/C4, 3 runs an arm alternated):** C1 7.98-7.99
against main's 7.88 (1.013, disjoint); **C4 26.54-26.58 against 27.54-27.66 (0.962,
disjoint): a loss under the prereg bound** (fixed in round 8). Nothing in this tree is meant to touch
FP8 at four rows (the W8A8 GEMM reads FP8 codes directly); the candidates are the
branch-free `E4m3`/`Ue4m3` decode (`float_formats.cuh`) wherever an FP8 decode template
or scale decode runs in the C4 step, and run-order effects (the tree's runs were 1, 4
and 5 of 6). Resolved in round 8 (below): the branch-free `E4m3` was the cause. The
Qwen3.8 Flash Next NVFP4 artifact is in neither shared store today, so the NVFP4 MoE
decode path is covered by Scout's round-6 cells only.

**Bits.** decode_gpu_test 47/47 on the GB10 (the new halving test
`StagedScaleAtomsHalveTheLineWhileTheScalesExceedSharedMemory`: K 32,768 and 65,536 at
N 256, Span 8 and 4 past 48 KiB), both scale forms; 45 passed and 2 skipped (the cluster split and the
W8A8 GEMM need arch 121) on the RTX 3080 Ti with the final launcher. The staged forms'
arithmetic is unchanged from round 5 (the new policy only picks other Outs, each
bit-identical to the unstaged decoder in `StagedScaleAtomsKeepTheUnstagedBits`), so the
round-5 gate.sh dumps against main stay the lossless evidence.

**Tests added.** `DeclaredNvfp4MatrixWithPartialAtomsStaysSplit` (K 352 or N 192 stay
split; `HeadPermutationPlan::Make` refuses NVFP4, so no permuted NVFP4 matrix reaches the
relayout) and the halving test above.

**Open after round 7.**
- The sm_86 build (RTX 3080 Ti) runs the atoms forms at every row count; no W4A4
  checkpoint fits its 12 GB, so no screen was made there (moot today).
- The one-wave N 1,024 products lose ~0.5 us a launch at one row in the bench; the step
  diags of round 6 measured them at or above main.
- The unstaged GLU at 5-16 rows loses up to 10% at K 28,672 (verify plans only, and
  only where the planner fuses a GLU over two declared weights).
- A leaner Regions-2 staged form (the Outs 4 GLU spills).
- Unit coverage (review): no test pins Cols 8/16 at two outputs a warp (the K 28,672
  policy), a GLU at two outputs (K 12,289-24,576), or padded rows at Cols 8/16; neither
  staged test asserts which form ran. The bench's arm equality is weak (identical copies,
  constant scales): the unit tests carry the bit evidence.
- The MTP drafter `87f58820…` in spark's shared store was re-imported by this tree's
  importer (job f7f-r7-mtp) for the main arm of the speculative cell. Round 8 re-imported
  it with main's importer into a scratch store (job f7f-r8-mtpcheck): every file is
  identical to the shared store's (`diff -r`; the Q4_0 drafter has no W4A4 tensor), so
  main serves no unlanded format.

## Round 8 (2026-11-19, spark and spark-b; rebased on main 83affd6b, main arm = its refbuild 561db865)

**FP8 regression found and fixed.** A C4 burst under nsys per arm (job f7f-r8-nsys,
Qwen3.8 27B FP8 `d79f7cff…`, 64 tokens a request, both arms on the round-7 build and
main's refbuild) shows the step's loss in one kernel family. Measured burst: 9,851 ms
against 9,508 ms (+3.6%).

| Kernel (C4) | This tree (round 7) | Main |
| --- | --- | --- |
| `VectorKernel<Fp8ScaledSplit, 4>` (4,033 launches) | 2,562 ms, 143 registers | 2,012 ms, 128 registers |
| `VectorOutsKernel<Fp8ScaledSplit, 4, 2>` (all grids) | 5,574 ms, 108 registers | 5,775 ms, 104 registers |

Every other kernel is within 1%. Both FP8 kernels decode elements through
`precision::E4m3` (`UnpackE4m3x4`), which round 7 had made branch-free, together with the
UE4M3 scale decode. Fix: `E4m3` is main's branching form again. Only `Ue4m3`, the NVFP4
block-scale decode, keeps the branch-free form (now standalone). The finite bits are
unchanged in both.

**Re-measured (job f7f-r8-ab, exclusive, page cache dropped, batch C1/C4, prompt 1,024,
gen 128, 3 runs an arm alternated, main arm first for FP8):**

| Model | Cell | This tree | Main | Ratio |
| --- | --- | --- | --- | --- |
| Qwen3.8 27B FP8 | C1 | 7.85-7.87 | 7.84-7.86 | 1.002 (overlapping) |
| Qwen3.8 27B FP8 | C4 | 27.44-27.55 | 27.37-27.56 | 1.000 (overlapping) |
| Qwen3.8 27B NVFP4 | C1 | 11.88-11.91 | 11.49-11.50 | 1.035 (disjoint) |
| Qwen3.8 27B NVFP4 | C4 | 39.57-39.79 | 36.62-36.77 | 1.080 (disjoint) |

FP8 is at parity with main again. Round 7's FP8 C1 1.013 is gone with the branch-free
`E4m3`, and that was never a target of this slice. Every cell is within or above main's
range (prereg bound).

**Plans (review item; `--debug-plans`, rows 1, 2 and 4, jobs f7f-r8-plans on both
Sparks).**
- No 70B, Scout or 27B NVFP4 plan carries a fused dense GLU (`vector_glu`,
  `fused.matmul_glu`). Their decode products are `llmp.decode.vector.nvfp4.scale_atoms`
  (70B, Scout) or `llmp.nvfp4.gemm.cutlass`, with `ggml.swiglu` separate.
- Scout's `llmp.moe.glu_quantize` is the routed-expert MoE, not an atoms GLU.
- The unstaged GLU's 5-16-row loss therefore reaches none of these models today.

**Checks on the final tree (rebased, fix in).**
- spark-b f7f-r7-fbuild2 → f7f-r7-gtestf: decode_gpu_test 47/47 on the GB10; the atoms
  and NVFP4 filter under `LLMP_DIAGNOSTIC_ATOM_SCALES=g` passed; decode_selected_products_test
  24/24.
- f7f-r7-fshared2: the shared `-LE 'models|timing'` set passed 5,108 of 5,108. Not run: 3
  disabled timing tests. Skipped: `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`
  (profile).
- f7f-r7-fmodels3: the NVFP4 and dense `models` selection passed 12/12, with 3 skips: two
  ModelOpt proofs that are opt-in under a confined cgroup, and
  `Qwen38ModelOptPairsEveryWeight` (Qwen3.8 Flash Next NVFP4 is not staged on either Spark).
- Workstation RTX 3080 Ti (sm_86): decode_gpu_test passed 45, with 2 skipped that need
  arch 121.

