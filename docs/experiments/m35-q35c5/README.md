<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-C5: qwen35 C4 per-owner overhead (M3.5, 2026-11-18)

Q35-C4's census left the C4 gap to per-owner kernels: GDN conv, history,
store, key-grouped repeat, recurrence and the owners' concat, plus attention,
once per request. This slice joins them across a step's owners. Bounds and
decisions: `prereg.json`, written before each run it governs.

## Lever 1: one GDN convolution and one recurrence for all owners

Round-1 pattern `gdn_owners` (src/planner/fusions.cc `GdnOwnersMatch`)
replaces each GDN layer's per-owner decode chains with two kernels:

- `llmp.gdn.owners_conv`: the convolution, SiLU and q/k L2 norm of every
  owner's row, with each owner's history written in place.
- `llmp.gdn.owners_step`: the gated delta rule of every owner, each state
  written in place, with key-grouped q/k read directly (no repeat).

Each node takes up to 7 owners. Each owner's output, next history and next
state are bit-identical to its own per-owner kernels
(`Qwen38FastTest.GdnOwnerCohortsMatchEachOwnersOwnKernelsBitForBit`: 1, 2, 4,
5 and 9 owners, 1 to 5 rows, grouped and tiled, F32 and BF16 rows; RTX 3080
Ti). The recurrence state stays each owner's own; that invariant is exact.

It matches one row an owner and two or more owners only. Run 1 (job
`q35c5-ab`) also matched a lone owner: no key won at C1, and NVFP4 C1 fell
just below main's range (11.53-11.56 against 11.57-11.67).

## Lever 2: owner attention at D256, GQA 6, scaled scores

`OwnerCommonGroupedDecode` gives head size 256 the 8-head grouped tile at GQA
ratios above 4 that are not a multiple of 8, as GGML's decode does. Gemma 4
E2B's 8 over 1 is not measured grouped and keeps its group-one tile.
`OwnerCommonScaledPays` admits head size 256 for 2 to 4 owners up to 4,096
cells.

Operator, `llmp_attention_precision owners --cases clef-d256-gqa6` (D256, 24
over 4, scale 0.0625), 7 repeats, spark, median us. Per-owner is per-request
`flash_attn_ext`; joined is `owner_roots.mma_common`. Rel. RMS against FP64
is 2.7e-4 to 2.9e-4 in both arms.

| Owners x cells | Per-owner | Joined | Speedup |
| --- | --- | --- | --- |
| 2 x 1,024 | 18.66 | 12.88 | 1.45x |
| 2 x 2,048 | 29.33 | 20.30 | 1.45x |
| 2 x 4,096 | 143.81 | 121.52 | 1.18x |
| 2 x 8,192 | 302.82 | 297.34 | 1.02x |
| 4 x 1,024 | 38.56 | 20.91 | 1.84x |
| 4 x 2,048 | 154.51 | 108.16 | 1.43x |
| 4 x 4,096 | 317.16 | 256.06 | 1.24x |
| 4 x 8,192 | 602.19 | 553.37 | 1.09x |
| 1,024 / 8,192 / 1,024 / 1,024 | 228.37 | 264.88 | 0.86x |

The 4,096-cell cap (the widest owner's read) keeps the 8,192 cells and the
mixed cell per owner.

## End to end

`../m35-q35c4/run.sh batch 1,2,4` on spark. Decode tok/s, 3 runs an arm,
alternated; median (range).

Old arm: refbuild of main `7bc73bf5`.

Run 2 (job `q35c5-ab2`): lever 1 only.

| Key | C1 old / new | C2 old / new | C4 old / new |
| --- | --- | --- | --- |
| NVFP4 | 11.51 / 11.49 | 22.33 / 22.30 | 36.46 (36.44-36.47) / 36.51 (36.49-36.55) |
| FP8 | 7.87 / 7.87 | 15.39 / 15.44 | 27.12 (27.12-27.13) / 27.28 (27.27-27.36) |
| EXL3 4.0 | 14.81 / 14.81 | 27.64 (27.04-27.69) / 28.13 (28.07-28.14) | 50.31 (49.09-50.33) / 52.47 (52.46-52.54) |

Run 3 (job `q35c5-ab3`): both levers, the landing tree.

| Key | C1 old / new | C2 old / new | C4 old / new |
| --- | --- | --- | --- |
| NVFP4 | 11.47 / 11.51 | 22.28 / 22.30 | 36.41 (36.33-36.48) / 36.72 (36.69-36.74), +0.9% |
| FP8 | 7.86 / 7.86 | 15.37 / 15.47 | 27.15 (27.14-27.46) / 27.48 (27.47-27.52), +1.2% |
| EXL3 4.0 | 14.82 / 14.82 | 27.62 (27.60-27.63) / 28.20 (27.95-28.21) | 50.36 (50.31-50.40) / 53.16 (53.04-53.47), +5.6% |

No cell regresses (C1/C2 ranges overlap or sit above main's). C4 wins with
disjoint ranges on all three keys; EXL3 C2 too. The NVFP4 and FP8 gains are
below 1.05x: they land under the paper-cut clause (the joined GDN chain
replaces 4 to 8 kernels an owner a layer with 2 a layer, and the joined
attention measured 1.18x to 1.84x above), with no end-to-end cell regressing.

Qwen3.8 Flash Next (`tools/speed_gate.py run --family qwen38`, default
config with its MTP drafter, 2 alternated blocks, decode tok/s C1 / C2 / C4):
old 48.67 / 70.19 / 82.56 and 43.76 / 61.75 / 78.51; new 48.45 / 69.29 /
82.21 and 47.78 / 66.03 / 79.30. Ranges overlap: no regression. The spread
is sampled speculation's; 2 blocks, not the prereg's 3.

Against Q35-C4's references (vLLM v0.33.0 44.57 / 30.25, ExLlamaV3 v1.6.6
58.93; 2026-11-17, not re-run the same day): NVFP4 0.82, FP8 0.91, EXL3
0.90. Today's main arm runs below Q35-C4's own numbers (NVFP4 36.4 against
37.95), so a same-day reference run is owed before calling the line. C4 stays
open: the product gap to vLLM's CUTLASS GEMMs (NVFP4, FP8) and the remaining
EXL3 per-owner and idle time.

## Quality

Lever 1 changes no arithmetic: bit-equal per owner, as tested above. Lever 2
changes the attention tile qwen35 decode runs at 2 to 4 owners. Against FP64,
its relative RMS (2.8e-4 to 2.9e-4) matches the per-owner kernel's (2.7e-4
to 2.8e-4) in every cell of the operator table. F17's gate (single-stream,
chunk 4) does not exercise owner attention, so it was not re-run.

Files: `prereg.json`. Raw outputs stayed under `~/.local/share/llmp/q35c4/out`
and `~/.local/share/llmp/q35c5` on `spark` and were deleted at hand-back.
