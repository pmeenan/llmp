<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NV4P-ORN: Ornith 1.5 35B-A3B NVFP4 re-imported on main 0ad8b5a3

Plan items Ornith/F2 and CP ([plan.md](../../plan.md)). The checkpoint
(`ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9`, ModelOpt MIXED_PRECISION, [F2](../m35-ornith-35b/README.md)
sections 9-10) predates NV4P (ModelOpt FP8 W8A8, FP4 GEMM in the decode module) and NV4P-GLIM
(`WeightRole::f32_read`: BF16 norm scales widen to F32 at import, RE-086). Pre-registration:
[prereg.json](prereg.json), written before the new import was scored or timed. Results:
[results.json](results.json). Scripts: [env.sh](env.sh), [quality.sh](quality.sh), [speed.sh](speed.sh)
(and `../m35-ornith-35b/vllm_bench.sh`, which gained `F2_VLLM_SEQS` and `F2_VLLM_BATCH_ARGS`).

## Arms (all on `spark-b`, one runtime build, main 0ad8b5a3)

The 2026-11-05 artifact `24c01b82...` and F2's data directory (ids, truth, vLLM dumps) no longer exist
on either Spark, so the old arm was rebuilt: stable ID (D-138) `e50b5176...` in both arms, content
digests old `ff63909b...` (import with refbuild `6cc4cd16...` = main e4369103, the commit before NV4P: W8A16
FP8 layers, BF16 norm scales) and new `24d727b0...` (this tree: fp8_inputs declared, F32 norms).
Prompts: the corpus's first 1,024 IDs from the NVFP4 checkpoint's HF tokenizer (F2's llama.cpp IDs are gone;
`quality.sh ids`), so numbers differ slightly from F2q's (old arm +1.65% / 0.301 / 81 here, +2.78% / 0.311 / 90
there). Truth: transformers 5.22.1 BF16, regenerated (`orn-truth`); vLLM v0.33.0 NVFP4, bf16 KV, regenerated at
256/512/1,024 (`orn-vllm`, spark).

## Quality: inside the F2q bounds; W8A8 is farther from the BF16 truth than W8A16

Bounds [bounds-short-nvfp4-quality.json](../m35-ornith-35b/bounds-short-nvfp4-quality.json) (`53a2d280...`,
hard <= 151, mean <= 0.529, |PPL| <= 4.77%), 1,023 targets (`orn-qnat2`, `orn-qcmp2`, `orn-qopt`):

| Arm | vs BF16 truth: PPL / mean / hard / near | vs vLLM b256 hard | b512 | b1024 |
| --- | --- | --- | --- | --- |
| old (W8A16) | +1.648% / 0.3015 / 81 / 55 | 57 | 76 | 71 |
| **new (W8A8)** | **+3.263% / 0.3303 / 98 / 49** | 71 | 79 | 84 |
| new, opt-out `fp8_activation_encoding = "bf16"` | +1.648% / 0.3015 / 81 / 55 (equal to old) | 57 | 76 | 71 |

New passes the gate. Three findings: (1) the opt-out arm equals old exactly, so the F32 norm widening is
exact and the whole quality difference is W8A8; (2) W8A8 sits at vLLM NVFP4's own distance to the truth
recorded in F2q (99 hard, mean 0.319, PPL 3.45%), as the declared scheme should, but is **not** closer to vLLM
in hard mismatches (F2's hypothesis that W8A8 explains the agreement failure is not supported: 71/79/84 against
a bound of 65 where W8A16 had 57/76/71; against vLLM the v3 bounds (mean 0.27, PPL 1.7) also fail for new on mean at b512/b1024 (0.2724, 0.2755 against 0.27); PPL passes everywhere, see results.json); (3) it breaks the prereg's soft regression line (hard +21% against old, line 10%),
so the choice of default is flagged: W8A8 is the checkpoint's declared numerics (D-130 amendment) and 1.39x on
prefill, the per-alias opt-out is the better-quality mode. Depth set: still not run (no BF16 or vLLM depth dumps).

## Speed (`spark-b`, `--gpu`, job `orn-speed-b`, 3 rounds alternated, cache dropped per arm; min-median-max)

| Cell | old | new | new/old | bound (old min less range) |
| --- | --- | --- | --- | --- |
| 8K prefill tok/s | 5,022-5,036-5,058 | 7,015-7,019-7,028 | **1.394** (disjoint) | >= 1.05x |
| 8K decode tok/s | 77.50-77.56-77.67 | 77.49-77.71-78.12 | 1.002 | 77.33 |
| C1 | 68.79-68.94-68.96 | 69.13-69.23-69.35 | 1.004 | 68.62 |
| C2 | 98.94-99.48-99.85 | 98.49-98.65-98.66 | 0.992 | 98.03 |
| C4 | 128.96-129.17-129.28 | 128.81-129.06-129.52 | 0.999 | 128.64 |

Every cell passes; C2 is 0.8% under old's median, inside old's range less its spread (98.03). 

## Against vLLM (`orn-vllm-speed`, `spark-b`, `--gpu`; v0.33.0, `--kv-cache-dtype bfloat16`, max-num-seqs 4)

| Cell | native new | vLLM | native/vLLM |
| --- | --- | --- | --- |
| 8K prefill tok/s (median repeats 2-3) | 7,019 | 7,507 (7,406 / 7,505 / 7,509) | **0.935** (1.07x slower: inside D-085's 1.10; F2: 0.62) |
| 8K decode tok/s | 77.7 | 75.3 | 1.03 |
| C1 / C2 / C4 tok/s | 69.2 / 98.7 / 129.1 | 77.8 / 116.9 / 178.6 | 0.89 / 0.84 / 0.72 |

The prefill gap F2 recorded (-37.7%) is closed to 6.5% by main's attention, GDN and product work and
this re-import (old arm 5,036: the W8A16 projections cost 1.39x). **No profile was taken**: prefill is inside
the band. The batched decode cells are outside it. The 1-slot 8K decode (77.7) is at parity but the 12-slot C1
cell is 11% lower (69.2), the same request; the C2 and C4 gaps grow from there. Caveats: vLLM ran max-num-seqs 4
and its C2 cell failed the greedy-equals-solo check (`greedy_ok` false), its tok/s are still its numbers. The
decode gap is open work under plan.md Ornith/F2 (C1-C12), with that lead (slot-count overhead before batching).

## Checks and state

No source changed, so no shared test set ran. No `models` test names Ornith (the only Ornith one is the
DFlash drafter importer in `drafter_pipeline_test.cc`, not touched). Jobs: `orn-build`, `orn-refold`,
`orn-stage`, `orn-ids`, `orn-imp-new3`, `orn-imp-old3`, `orn-truth`, `orn-qnat2`, `orn-qcmp2`, `orn-qopt`,
`orn-speed-b`, `orn-vllm-speed` on `spark-b`; `orn-vllm` on `spark`.
