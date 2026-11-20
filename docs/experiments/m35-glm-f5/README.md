<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-F5: q8_0 KV on MLA's latent cache, and GLM-4.7-Flash Q4_K_M / MXFP4_MOE (2026-11-20)

Slice GLM-F5 on `spark` (GB10), tree main `4fdb2bc7` plus this slice (worktree `m35/glm-f5`).
Protocols: [prereg.json](prereg.json) (q8_0 KV) and [prereg-quant.json](prereg-quant.json) (the
two quants), written before their runs, bounds files never edited.

## 1. q8_0 KV on the latent cache

`attention.mla`'s latent cache (K cell 576 = 512 latent + 64 rope; V the first 512 values of each
cell) stored Q8_0 cells but refused at configuration ("not implemented for the latent cache"; the
planner refused the cast, node 51). Now the absorbed step decodes the read cells to a transient F16
tensor (`Convert` of a Q8_0 view, as `attention.cc` does for Q4_0) and runs the same
`ggml.flash_attn_ext.mma_mla`; K is the decoded cells, V a strided view of them. No kernel reads Q8_0
at D576/512: upstream's own path converts K to F16 (`launch_fattn` `need_f16_K`) before its
tensor-core MLA kernel, so this is the same shape of work. The expanded prefill form stays F16-only
(`expandable` requires F16), so a Q8_0 cache always runs absorbed. The store writes whole 576-wide rows
(18 blocks). The scalar reference's `StoreStateRow` limit rose from 512 to 1,024 values.

Unit evidence (job `glmf5-b2`, 49 of 49 pass): `ComponentsCatalogGpuTest.MlaExpandedAndAbsorbedPrefillMatchFp64AtProductionHeads`
now also runs both geometries (320/256 and 576/512) with `kv_encoding` q8_0, start and depth, against the FP64
reference with the Q8_0 store codec (outputs within 2e-2, state within 2e-2); `ComponentsTest.MlaLatentQ80KvAcceptsQ8Cells`.

**Quality gate** ([gate.sh](gate.sh); Q8_0 artifact `090a8926…`): T = the F5 llama.cpp v0.6.0 F16-KV dumps;
R_g = the same image with `type_k = type_v = q8_0`, flash on, batch 512/64/2048; N16 and N8 = this
build, 512-row chunks, F16 and q8_0 KV. h = hard mismatches, a = mean |dNLL|, p = signed PPL change
against T.

| arm | short h / a / p% | depth h / a / p% |
| --- | --- | --- |
| R512 | 1 / 0.0798 / -0.37 | 12 / 0.0756 / -0.03 |
| R64 | 0 / 0.0795 / -0.13 | 6 / 0.0763 / -0.05 |
| R2048 | 0 / 0.0780 / -0.62 | 13 / 0.0756 / -0.01 |
| N16 (F16 KV) | 0 / 0.0644 / -0.22 | 4 / 0.0684 / -0.04 |
| **N8 (q8_0 KV)** | **1 / 0.0743 / +0.12** | **5 / 0.0746 / -0.19** |
| bounds (`bounds-short/depth.json`) | 4 / 0.166 / 1.874 | 37 / 0.165 / 1.994 |

N8 passes every bound in both phases (bounds = max over R_g plus the F5 F16 allowance, written
by `gate.sh bounds` before any native run). Its cost over N16 is +0.0099 / +0.0062 in a, and its PPL
is within 0.12% / 0.19% of truth, as llama.cpp's own q8_0 cache is (R512 -0.37% / -0.03%).
Default stays F16 (D-108): q8_0 is a per-alias opt-in of 612 bytes a token a layer against 1,152.

**Speed** (`glmf5-speed`, `--gpu`, C1, 2 repeats x 2 runs a cell, decode by slope; the arms alternated, run-to-run range under 1%
except N16's 32K decode, 33.2-34.8): q8_0 against F16 KV, prefill 8K 1,617 against 1,931 tok/s (0.84x), 32K 864 against 886 (0.97x);
decode 8K 39.5 against 44.1 tok/s (0.90x), 32K 25.3 against 34.6 (0.73x). The mode trades speed for cache size (about 0.53x the bytes) and is not a
speed feature, so no 1.05x rule applies; the decode cost is the per-step decode of every read cell (read x 576 x 2 bytes of F16 written and
read each layer), which grows with depth. llama.cpp's q8_0 decode was not measured (open): a one-row vector kernel at D576/512 does not exist, upstream converts
the same way.

Reviewed adversarially (opus): no defect; it asked for (a) a 202K-context q8_0 run (the transient
decoded buffer is read x 576 x 2 bytes, about 234 MB at 202,752 cells, now in the absorbed step's
activation peak), (b) one-row decode, multi-segment and measured-prefill q8_0 cases in the unit test,
(c) a q8_0 decode comparison against llama.cpp's q8_0. All three are open (plan.md).

## 2. Router-id export: not done (not small)

The routed expert ids (`EmitRouter`'s `ids`, `components/moe.cc`) are a graph intermediate; exporting them
per layer is a new `StepGraph` output (like `hidden`, `sampled`), planner pinning of 46 layers' I32 tensors,
a host readback in `engine`, and an API for it. That is a cross-layer change, so it stays open with this
design for the C12 hypothesis (the 12-slot diagnostic in `../m35-glm-4-7-flash/README.md` section 6):
a diagnostic-only `StepGraph::router_ids` (layer, rows x used I32) read after a step by a debug flag.

## 3. K-quant and MXFP4_MOE

Archive: `unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d` already held both on the
NAS (catalog `present`; no download needed): `GLM-4.7-Flash-Q4_K_M.gguf` (18,312,339,808 bytes) and
`GLM-4.7-Flash-MXFP4_MOE.gguf` (17.0 GB). Staged on `spark` (jobs `glmf5-stage`, `glmf5-stage2`), imported
into the standing store with `llmp import` (jobs `glmf5-imp1`, `glmf5-imp2`): Q4_K_M
`9e694681c83c3e3cf0e86f1c2d951a34362947f1c9b47119ec64ad3330fac5ba`, MXFP4_MOE
`7553a485a352007ae435fce22103aefef499f33e2653949811b38a9ece1f8d86` (the Q8_0 re-import verified as
`090a892668098932e4159e3fd34795cf25e689d16bc57c4a153714ef9cd7fcbf`). The `deepseek2` mapping read both unchanged.

**Q-gate** ([quant-gate.sh](quant-gate.sh), [quant.env](quant.env); F5's rule over llama.cpp's five geometries
per quant, same IDs and prompts; bounds `bounds-QUANT-PHASE.json`): native (512-row chunks, F16 KV, one slot)
passes all 10 comparisons for each quant.

| quant | phase | bounds h / a / p% | native vs 512-batch reference h / a / p% | range of a over the 5 geometries |
| --- | --- | --- | --- | --- |
| Q4_K_M | short | 15 / 0.114 / 2.17 | 0 / 0.0750 / -0.17 | 0.073-0.081 |
| Q4_K_M | depth | 69 / 0.109 / 2.0 | 9 / 0.0774 / +0.17 | 0.069-0.079 |
| MXFP4_MOE | short | 330 / 0.391 / 8.45 | 62 / 0.2555 / -2.17 | 0.100-0.298 |
| MXFP4_MOE | depth | 2,610 / 0.387 / 10.18 | 589 / 0.2623 / -4.14 | 0.092-0.276 |

MXFP4_MOE caveat: llama.cpp's own geometries disagree widely on this file (its bounds are 10-100x Q8_0's),
and native sits near its 8-row-batch dump (a 0.100 / 0.092) and 0.25-0.30 from the others. The rule passes it;
that does not show native is closer to an independent truth than llama.cpp's own spread, which no
BF16/FP32 reference here can check (`zai-org/GLM-4.7-Flash` BF16 is not archived). Open: a quality gate
against the BF16 checkpoint for MXFP4_MOE.

**Speed against llama.cpp v0.6.0** (`glmf5-speed`, `--gpu`, same Spark, C1, 2 repeats per engine, native arm first; decode by slope;
ranges under 3%): native over llama.cpp.

| quant | prefill 8K | prefill 32K | decode 8K | decode 32K |
| --- | --- | --- | --- | --- |
| Q4_K_M | 1,968 / 1,779 = 1.11x | 893 / 953 = 0.94x | 58.5 / 57.9 = 1.01x | 43.1 / 43.4 = 0.99x |
| MXFP4_MOE | 1,675 / 2,035 = **0.82x** | 882 / 1,028 = **0.86x** | 54.3 / 54.0 = 1.00x | 41.0 / 41.9 = 0.98x |

Q4_K_M is within D-085 everywhere. **MXFP4_MOE fails the prefill cells (more than 10% slower)**: recorded open item
(Parity gaps are debugging): the per-op diff against llama.cpp's MXFP4 expert products at 512-row chunks is the next step; decode is at parity.
(Q8_0's F5 prefill was +22%/+19% and Q4_K_M's is at parity, so the MXFP4 expert products are the likeliest source; not yet diffed.)

Not run for the two quants (stay open): C1-C12 batching, 202K long context, memory ratio, swap, chat
template, contamination, and their `approvals.cc` pins.

## 4. Jobs and hosts

All on `spark`: builds and tests `glmf5-b1`, `glmf5-b2` (`--shared`); stage/import `glmf5-stage`,
`glmf5-stage2`, `glmf5-imp1`, `glmf5-imp2`; gates `glmf5-q8gate*`, `glmf5-qg*`, `glmf5-serial`
(`--gpu-functional`); speed `glmf5-speed` (`--gpu`); shared set `glmf5-shared` (`-LE 'models|timing'` 5,143 of 5,143 pass; `-R Glm` 5 of 5). Failed first attempts: a
quote in `quant.env`, the missing installed store (`LLMP_QG_STORE`), two jobs on the speed gate's fixed port,
and an empty `compareall` tag; none produced results. Raw dumps stay in `~/.local/share/llmp/m35-f5` and
`m35-glmf5-*` outside Git.
