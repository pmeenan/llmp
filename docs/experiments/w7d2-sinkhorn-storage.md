<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Sinkhorn projection storage and BF16 residual carry

The [Wave 10 quality gate](glm53-w10-bf16-corridor-tf32-router-qgate.md)
measured the effect of carrying the residual in BF16 on real weights against
an independent reference. Its projection weights were stored in F32. This
extension covers only the storage of the four-stream `hc.mix` projection
(`fn`). The carry arithmetic, owner and row budgets, and pipeline are unchanged.

On 2026-12-24, Spark B (NVIDIA GB10), base `5cee284d5` with the W7D-2 changes,
job `w7dfprobe` ran the storage test in `hc_sinkhorn_gpu_test`. In
`NarrowProjectionPreservesQualifiedF32CarryArithmetic`, each F16 and BF16
projection was compared with its exact widening to F32. For each F32 and BF16 residual input, post and
combination weights, scale, bias and norm stayed fixed. With 20 Sinkhorn
iterations and BF16 residual output, all 24 packed outputs matched byte for
byte, including residual, normalized stream, post weights and combination
matrix. The cases used width 4096 at 1, 4, 32 and 1024 rows and width 128 at 8192
and 32768 rows. The smaller width limits memory for the large row counts.
The earlier `w7d2-gpu2` run also passed `Bf16ResidualCarryParityAndBench`.

Both F16 and BF16 values widen exactly to F32. The same F32 operands enter
the same multiply and reduction order, so this extension inherits the W10
carry gate only for those identical values. The test checks the invariant that loading the same representable values in a
different source encoding preserves the computation. It provides no evidence
for rounding a checkpoint to a narrower encoding, changing router arithmetic,
or qualifying a new model or serving configuration.
