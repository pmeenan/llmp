<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NV4-REGATE: Qwen3.8-27B NVFP4 and FP8 on a pre-registered multi-geometry rule (M3.5, 2026-11-21)

Owner ruling 2026-11-21 (option a): F10a's NVFP4 PPL miss was a bound narrower than one native geometry's sampling error
([nv4bias](../m35-nv4bias/README.md): native depth PPL +2.96..+3.67% over eight chunks, vLLM 3.24-3.27%). This slice re-gates
NVFP4 (`nvidia/Qwen3.8-27B-NVFP4@482ca0f3`, artifact `16271518`) and FP8 (`Qwen/Qwen3.8-27B-FP8@017b9c7a`, `d79f7cff`) on
[prereg.json](prereg.json) (written before any dump; rule applied by [rule.py](rule.py)). Tree: main `af40717b`, spark-native refbuild,
no code change. Rows: REGATE-2's 20 documents of 1,024 IDs (20,460 targets; disjoint from F17, F10a and NV4-BIAS rows, never
dumped for NVFP4/FP8). Truth: transformers BF16 sdpa (governing) and eager. Reference: vLLM v0.33.0 at 8192/512/256
batched tokens (8192 = 1024 for 1,024-token documents). Native: chunks 64, 128, 256, 512, 768, 1,024 (6 distinct dumps each).

Rule: per metric (mean |dNLL|, hard rows, |PPL %|) against the sdpa truth, W = vLLM's worst geometry, Sr = vLLM's spread, Sn =
native's spread, T = eager vs sdpa truth. Bound = W + max(Sr, Sn) + T applied to the **mean over native's geometries**; guard =
W + 2 max(Sr, Sn) applied to **every** native geometry.

| Quant | Metric | W | Sr | Sn | T | Bound | Guard | Native mean (min..worst) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NVFP4 | mean abs dNLL | 0.2880 | 0.0031 | 0.0058 | 0.0368 | 0.3307 | 0.2997 | 0.2656 (0.2633..0.2691) | pass |
| NVFP4 | hard rows | 1644 | 32 | 84 | 1 | 1729 | 1812 | 1434.5 (1385..1469) | pass |
| NVFP4 | abs PPL % | 2.943 | 0.712 | 1.159 | 0.207 | 4.309 | 5.261 | 2.605 (2.147..3.306) | pass |
| FP8 | mean abs dNLL | 0.1210 | 0.0016 | 0.0039 | 0.0368 | 0.1617 | 0.1288 | 0.1163 (0.1150..0.1189) | pass |
| FP8 | hard rows | 172 | 21 | 36 | 1 | 209 | 244 | 172.7 (159..195) | pass |
| FP8 | abs PPL % | 0.880 | 0.846 | 0.378 | 0.207 | 1.933 | 2.571 | 0.295 (0.083..0.461) | pass |

**Quality passes for both** (every governing mean and every geometry's guard). Native is closer to the truth than vLLM on mean
|dNLL| (NVFP4 0.263-0.269 against 0.285-0.288) and on hard rows; native NVFP4 PPL spans +2.15..+3.31% (vLLM +2.23..+2.94%).
Per-geometry numbers: [result-nvfp4.json](result-nvfp4.json), [result-fp8.json](result-fp8.json).

## Approval: not granted, open on speed

D-085 needs speed too. Standing numbers (F10a, same harness, vLLM v0.33.0): NVFP4 8K prefill 0.599x (about 0.66x after nv4bias's
1.114x, not same-day), C4 0.876x; FP8 8K prefill 0.883x. Both miss 0.909, so no `approvals.cc` entry, `v1-ids.json` change or
model-support row was added and ApprovalsModels was not run. Quality closed; the plan items stay open on speed only (NVFP4 prefill GLU/GEMM
gap and C4; FP8 quantization and SwiGLU rounds).

Process notes: rule.py's native-duplicate check was changed to row-level NLL equality before any result existed (compare() refuses
native as a reference); no duplicates occurred. Raw dumps (13 MB each) were kept out of Git.
