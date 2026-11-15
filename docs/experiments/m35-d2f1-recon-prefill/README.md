<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2f-1: EXL3 prefill reconstructs into cuBLAS

Slice D2f-1 of M3.5 (2026-11-14), the first part of the D2 follow-up
(native EXL3 at 0.18-0.39x of ExLlamaV3 v1.6.6,
[D2](../m35-d2-exllamav3/README.md#against-the-reference-d-085)).
Bounds and the decision tree were registered in [prereg.json](prereg.json)
before any measurement; [run.sh](run.sh) is every step's command.

## Cause and change

ExLlamaV3 multiplies past 144 rows (`AUTO_RECONSTRUCT_THRESHOLD`, `exl3.py`)
by reconstructing the weights to F16 and calling cuBLAS, fused from 1,024
rows. Llmpalooza's generic (device-selected) EXL3 source declared the same
two paths, `exl3.device.linear.reconstruct` (145-1,023 rows) and
`.reconstruct_fused` (1,024 rows and more), but at priority 0, below the
packed GEMM's 1, so every prefill ran the packed GEMM. The change:

- `src/kernels/exl3/selected_source.cc`: both paths rank 3, above the packed
  GEMM (1) and below the pinned per-model sources' own reconstructions (4),
  which `DeviceSelectedSource` composes with the generic one (at 4 they tied
  and name order chose). Their row ranges meet neither the GEMV's nor the
  row tiles'. They stay not row-invariant, so D-092 verify plans and exact
  continuations keep the packed GEMM at any row count (unit-tested).
- `src/kernels/exl3/recon_gemm.{h,cc}`: unpinned GEMMs (the generic source's
  shapes) ran `cublasLtMatmulAlgoGetHeuristic` at every check and every
  launch; its choice is now kept per (m, k, n, ldc, output, SMs, operand
  alignment). The heuristic is told the operands' real alignment (at most
  256 B): cuBLASLt otherwise assumes 256 B, while `CheckReconGemm`
  guarantees 16 (review finding). Round 3 adds a bounded workspace (below).

## Round 1: priority only (`d2f1-speed`, `d2f1-quality2`)

spark, `--gpu`, C1, exact token IDs, prefill tok/s medians (native: 5
repeats after a warm-up; ExLlamaV3: 3), decode tok/s in brackets. `main` is
the refbuild of `2e437051`.

| Model | Depth | d2f1 | main | ExLlamaV3 | d2f1 / ExLlamaV3 | d2f1 / main |
| --- | --- | --- | --- | --- | --- | --- |
| Muse 30B 4.0 bpw | 512 | 613 (13.2) | 230 (13.2) | 423 (15.8) | 1.45 | 2.67 |
| | 2,048 | 991 (13.0) | 227 (13.1) | 925 (15.8) | 1.07 | 4.37 |
| | 8,192 | 1,051 (12.7) | 227 (12.7) | 927 (15.6) | 1.13 | 4.63 |
| Qwen2.5 0.5B 4.5 bpw | 512 | 6,231 (254) | 3,811 (257) | 20,449 (284) | **0.31** | 1.63 |
| | 2,048 | 27,855 (249) | 3,818 (244) | 37,545 (278) | **0.74** | 7.30 |
| | 8,192 | 21,819 (229) | 3,655 (226) | 35,615 (252) | **0.61** | 5.97 |

Peak node memory: Muse 35.03 GiB (main 34.92), Qwen 3.64 GiB (main 2.82).

## Round 2 and the bounded workspace (`d2f1-speed2`, `d2f1-speed3`)

Round 2 (the heuristic cache and the operand alignment, still no
workspace) moved Muse to 617/991/1,055 tok/s at 512/2,048/8,192 and Qwen
4.5 bpw to 6,492/28,225/21,876. The prereg's `d085_fails_only` branch
then asked for upstream's bounded cuBLASLt workspace (16 MiB): the
unpinned reconstruct GEMMs' heuristic (`recon_gemm.cc`) is given
`MAX_WORKSPACE_BYTES` = 16 MiB, a workspace carved from the call's scratch
after the weight slice (`kReconWorkspaceBytes`, `ReconGemmOperands`,
`CheckReconstructedScratch` covers it), and `Run` passes it. The cache key
includes its size. Pinned algorithms still run with none.

Round 3 (`d2f1-speed3`, same protocol; decode tok/s in brackets):

| Model | Depth | d2f1 | main | ExLlamaV3 | d2f1 / ExLlamaV3 | d2f1 / main |
| --- | --- | --- | --- | --- | --- | --- |
| Muse 30B 4.0 bpw | 512 | 587 (13.1) | 230 (13.2) | 423 (15.8) | 1.39 | 2.55 |
| | 2,048 | 968 (13.0) | 227 (13.1) | 925 (15.8) | 1.05 | 4.26 |
| | 8,192 | 1,028 (12.7) | 227 (12.7) | 927 (15.6) | 1.11 | 4.53 |
| Qwen2.5 0.5B 4.5 bpw | 512 | 20,360 (251) | 3,811 (257) | 20,449 (284) | 0.996 | 5.34 |
| | 2,048 | 28,086 (247) | 3,818 (244) | 37,545 (278) | **0.75** | 7.36 |
| | 8,192 | 21,910 (226) | 3,655 (226) | 35,615 (252) | **0.62** | 6.00 |

The workspace takes Qwen's 512-row cell from 6,492 to 20,360 tok/s
(0.32x to 0.996x of ExLlamaV3: the 512 gap was a host/algorithm cost of the
zero-workspace heuristic, not GPU work, since the same kernels' GPU busy
time was about 21 ms of a 78 ms request) and leaves 2K and 8K where they
were. Muse reads 2-5% lower than round 2 at every depth (587/968/1,028
against 617/991/1,055), inside D-085's 10% and still 1.05-1.39x of
ExLlamaV3; decode is unchanged (0.99-1.01x of main). Kept; peak node
memory Muse 35.1 GiB, Qwen 3.35 GiB.

### Ruling and what stays open

Per the prereg's `d085_fails_only` branch and the orchestrator's ruling,
D2f-1 lands on its passing parts: Muse prefill passes D-085 against
ExLlamaV3 at all three depths (1.05-1.39x), Qwen 4.5 bpw at 512 rows
passes (0.996x), and nothing regresses against main (2.5-7.4x faster).
Open, with their located causes (nsys, `d2f1-nsys`; the profiles were
raw output and were deleted with the slice's other Spark data):

- Qwen 4.5 bpw at 2K and 8K rows (0.75x, 0.62x of ExLlamaV3). The gap is
  outside the EXL3 linears (about 100 ms of the 8K request): attention is
  `flash_attn_ext_f16` D64 with a mask and GQA, 146-233 ms of about
  394 ms (optimization inventory T40), and about 150 ms is F32 elementwise
  work that fusion should absorb; ExLlamaV3's whole request is 230 ms.
  Owners: D2f-2 / D2f-3 and the T40 attention item, not this slice.
- The 512-row host cost: nsys has no CPU samples on the Sparks
  (`perf_event_paranoid` 4, the sampling tables are empty), so the host
  function is named by elimination: in the gaps the driver thread is on
  CPU with no OS or CUDA call (scratch VMM map/unmap about 5 ms), and the
  gap closed when the heuristic got a workspace. The per-launch
  descriptor and layout creation in `ReconGemm::Prepare` (four cuBLASLt
  objects a GEMM, per check and per launch) is the D2f-1b lead if a
  profile ever shows host time again; not built.


## Quality (`d2f1-quality2`; re-run on the final tree with the workspace: `d2f1-final-gpu`, `d2f1-final-gpu2`)

All prereg bounds pass, on both runs (Muse's d2f1 rows reproduce to the digit; Qwen's re-run values are in the table). Muse against ExLlamaV3's teacher-forced logits
(`prompts-short.json`, 1,023 targets, `bounds-short.json` of
[m35-muse-glimmer-30b](../m35-muse-glimmer-30b/README.md)):

| Arm | Hard mismatches | PPL change | mean \|dNLL\| | Paired bound (1.10 x main + 0.001) |
| --- | --- | --- | --- | --- |
| main, chunk 512 | 0 | -0.088% | 0.00594 | |
| d2f1, chunk 512 (reconstruct) | 0 | -0.078% | 0.00587 | 0.00753 |
| d2f1, chunk 1,024 (fused) | 0 | -0.143% | 0.00492 | 0.00753 |

Qwen2.5 against ExLlamaV3's `Model.forward` over passage 100004 (802
targets; [qwen_compare.py](qwen_compare.py)); every arm's
\|mean NLL - reference\| is under 0.0004 nats against 0.01 and its max
\|d\| under 0.051 against 0.5:

| Rate | main 512 paired mean \|d\| | d2f1 512 | d2f1 1,024 | Bound |
| --- | --- | --- | --- | --- |
| 4.0 bpw | 0.00470 | 0.00448 | 0.00437 | 0.00617 |
| 4.5 bpw | 0.00483 | 0.00412 | 0.00429 | 0.00632 |

Both reconstruct paths are closer to the reference than main's packed
GEMM at both models.
