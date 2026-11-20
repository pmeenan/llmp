<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ORN-DEC: owner-scoped numerical grants at any slot count (Ornith NVFP4 batched decode)

Plan item Ornith/F2 ([plan.md](../../plan.md)). NV4P-ORN measured Ornith 1.5 35B-A3B NVFP4's batched
decode at 0.89x/0.84x/0.72x of vLLM v0.33.0 (C1/C2/C4) while the 1-slot 8K decode was at parity, and
the 12-slot C1 cell 11% under the 1-slot decode ([NV4P-ORN](../m35-nv4p-orn/README.md)). Pre-registration:
[prereg.json](prereg.json). Results: [results.json](results.json). Scripts: [diag.sh](diag.sh) (cells by
slot count), [nsys-rt.sh](nsys-rt.sh) (the runtime under nsys), [gate.sh](gate.sh) (the A/B), all over F1's
`job.sh` and `bench.py` (1,024-ID prompts, 128 tokens, greedy, top-2 log probabilities in the batch cells).
Everything ran on `spark`, `--gpu`; the NVFP4 artifact `e50b5176…` was copied there from `spark-b`.

## Diagnosis: the slot count, not the batch, and only NVFP4

| Cell (C1, 1,024 tokens) | NVFP4 1 slot | NVFP4 12 slots | Q4_K_M 1 slot | Q4_K_M 12 slots |
| --- | --- | --- | --- | --- |
| decode tok/s | 83.0 | 70.3 | 90.8 | 90.2 |
| prefill wall s | 0.215 | 0.398 | 0.336 | 0.337 |

The same lone request ran 15% slower and prefilled 1.85x slower on a 12-slot server, in every slot
(eight repeated C1 cells, slots reused: 66.3-70.2 tok/s), and only for NVFP4. The startup report gave the
counter: `max_missing_numerical_qualifications` 0 at one slot, 40 at twelve. nsys (one capture per
config, 100 decode steps) put the whole step difference (12.16 against 14.38 ms) in the routed experts:
one slot runs the `moe_experts` fusion (`llmp.moe.gemv`, 3.0 ms a step; the grouped CUTLASS GEMM in
prefill), twelve slots the generic decode-module route (`TileKernel<Nvfp4Atoms>`, `RouteKernel`,
`get_rows`, broadcast multiplies, 5.7 ms). Every other kernel matched within 0.03 ms.

Cause (`runtime/component_admission.cc`, `AdmittedNumerics`): an owner-scoped evidence record (four
owners' 4,096-row chunks: the ModelOpt audit's NVFP4 expert intermediates, MXFP8 product inputs, GDN BF16
intermediates, HC norm intermediates, and G5's TF32 products) was dropped whole when the server had more
slots than the record's owners. A 12-slot server therefore planned every step, solo ones included, without
those grants: the exact paths, slower, and numerically not the arithmetic NV4P-ORN's quality gate scored
(it scores at one slot). Q4_K_M takes row-list records, which never looked at the slot count.

## Change

An owner-scoped record now grants the rows it measured, `rows_per_owner x min(slots, owners)` (times its
row parameter), whatever the slot count. The changes are row-local (each row's arithmetic is the same
however a step's rows split among owners), so a step within the measured rows takes them and a larger one
(a joined prefill past 16,384 rows) takes the exact path, as at four slots. A 12-slot server's grants are
now exactly the 4-slot server's (`ComponentAdmissionModelOptTest.OwnerScopedNumericsGrantTheirMeasuredRowsAtAnySlotCount`).
Generic: every model whose components those records scope (`numerical_evidence.cc`) now runs its
qualified numerics at more than four slots, as it did at four; servers at the default four slots are
unchanged. Only Ornith was measured here.

## Gate (`orndec-gate1`, 3 rounds alternated, cache dropped per server; min-median-max)

| Cell | old (main 4fdb2bc7) | new | new/old | bound |
| --- | --- | --- | --- | --- |
| NVFP4 C1 | 68.83-68.99-69.55 | 81.01-81.74-82.17 | **1.185** | win >= 1.05 |
| NVFP4 C2 | 98.72-98.79-98.90 | 121.91-122.09-122.86 | **1.236** | win |
| NVFP4 C4 | 128.01-128.59-128.75 | 166.95-167.44-168.33 | **1.302** | win |
| NVFP4 8K prefill (1 slot) | 7,055-7,083-7,085 | 7,070-7,071-7,077 | 0.998 | >= 7,024 |
| NVFP4 8K decode (1 slot) | 76.48-76.68-76.74 | 76.51-76.54-76.61 | 0.998 | >= 76.22 |
| Q4_K_M C1 | 88.67-89.09-90.31 | 88.84-88.94-89.02 | 0.998 | >= 87.03 |
| Q4_K_M C2 | 127.26-127.98-128.32 | 127.63-128.24-128.43 | 1.002 | >= 126.20 |
| Q4_K_M C4 | 180.58-181.58-181.95 | 181.02-181.24-181.86 | 0.998 | >= 179.21 |

Every cell passes; the NVFP4 batch cells win with disjoint ranges, the others sit inside old's spread.
The batch greedy rule now holds at NVFP4 C2/C4 in every round (old failed it in every round).
Quality (`orndec-solo`): the new 12-slot server's solo greedy tokens equal the 1-slot server's for all
four prompts, which is the numerics the NV4P-ORN gate scored; the old 12-slot server's differed in all four.

## Against the comparators

| Cell | native new | vLLM v0.33.0 NVFP4 (`spark-b`) | native/vLLM | was |
| --- | --- | --- | --- | --- |
| C1 / C2 / C4 tok/s | 81.7 / 122.1 / 167.4 | 77.8 / 116.9 / 178.6 | 1.05 / 1.04 / **0.94** | 0.89 / 0.84 / 0.72 |
| 8K decode / prefill | 76.5 / 7,071 | 75.3 / 7,507 | 1.02 / 0.94 | |

Q4_K_M against llama.cpp v0.6.0 batched (F2's record, the only comparator recorded for it): 88.9 / 128.2 /
181.2 against 71.0 / 100.5 / 135.0 (1.25x-1.34x); the format was not affected. Every cell is inside D-085's
band now. Lead for the remaining NVFP4 C4 gap (6%): the routed experts at 4 tokens still run
`llmp.moe.gemv`'s per-(token, expert) MMVQ-style dot products, where vLLM's fused MoE groups the pairs; not
profiled against vLLM here.

## Checks and state

Tests: see the slice hand-back (`component_admission_test` on `spark`, the shared `-LE 'models|timing'`
set and `unit.ApprovalsModels`). C1-C12, the depth set and swap for the NVFP4 remain open (plan.md).
