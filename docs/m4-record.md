<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M4 record — Two-Spark fast full swap

## Summary of outcomes

M4 closed 2026-12-25 on the owner's direction. The development pair runs
GLM-5.3 Flash and DeepSeek V4.1 Flash over two GB10s. Rank 0 serves HTTP
and coordinates the follower on a trusted direct link.
[Configuration and limits](runtime-serving.md#m4-development-pair) apply
only to this opt-in route. General cluster deployment remains in M6a.

## Landed streams and evidence

- **W0–1.** [Reference inventory](m4-references.md), [license audit](licensing.md)
  and U9 component splits for tensor, expert and pipeline parallelism.
  The initial rank imports preceded the [flexible artifact](artifact-format.md)
  that can supply multiple placements from the same prepared cells.
- **W2–3.** The collective provider, GPU lowering and communication pool
  support paired steps over two RoCE rails. Both ranks vote before activation
  and coordinate spill entries and recovery. [W5A](experiments/m4-wave5a.md)
  exercised streamed chat and long prompts on real EXL3 shards.
- **W4.** Added model mappings for GLM MTP and vision, DeepSeek DSpark,
  vision, GGUF and DSML, plus indexer and projection optimizations.
  FP4 index scoring remains opt-in.
- **W5.** [Graph replay and speculation](experiments/m4-wave5d-roofline.md)
  and [live placement, batching and media](experiments/m4-wave5e-roofline-media.md)
  exercised paired execution. GLM EXL3 and NVIDIA NVFP4 ran from full G=2
  imports. The earlier DeepSeek measurements used rank-specific artifacts.
  The 5E sweep used a temporary reader for those shards.
- **W6.** [Exit verification](experiments/m4-wave6-exit.md) verified the
  flexible DeepSeek artifact on both hosts. The slowest swap in the
  matched 0/8K table (thinking disabled, no speculation, one slot) took
  11.382 s; with DeepSeek default thinking enabled, the 8K return missed
  reuse (0 cached tokens) and took 28.939 s (exceeding the 20 s bound).
  Both ranks restored matching state digests for both models and the
  matched controls agreed on all 64 IDs. All four diagnostic-build
  injected refusals rolled back and retried successfully. Each host
  passed 6,169 CPU and 1,169 GPU cases after fixes, with five skips and
  six disabled benchmarks (no `models` sweep run).

## Carried forward

Keep the [M4 gates](plan.md#m4--two-spark-fast-full-swap--in-progress) open wherever evidence is missing.
**Wave 7 (`nsys` prefill + decode roofline profiling and optimization across
C1, C2, and C4 for GLM-5.3 EXL3/NVFP4 and DeepSeek-V4.1 EXL3, including the
EXL3 FP16 shape-4 166/170 → 255 register jump investigation)** is required
before closing M4. Independent quality and interleaved D-142 qualification,
DFlash2 policy at C2/C4, production paired media transfer and G4 video
qualification also remain open. DeepSeek default thinking missed reuse
(28.939 s, exceeding 20 s) and GLM seed generation varied across runs.
Single-node media diagnostics do not qualify the pair. See the
[model matrix](model-support.md#two-spark-development-pair) for candidates.

[Wave 7C](experiments/m4-wave7-roofline.md) measured clean 8K C1/C4
at 1,393/1,746 tok/s for GLM EXL3, 809/977 for GLM NVFP4 with default MLA
and 964/1,179 for DeepSeek EXL3. DFlash2 improved C1 by 42% but lost at C2.
DeepSeek C4 varied substantially between clean runs on the base and
final builds, from 777 to 1,179 tok/s prefill and 44.82 to 80.05 tok/s
decode. These single runs and the paired traces leave M4 open.

[Wave 7E](experiments/m4-wave7-roofline.md#wave-7e-verification) fixed
shifted HC partitioning and short-prefill setup sizing. Final clean 8K C1/C4
reached 1,452/1,755 tok/s for GLM EXL3, 1,123/1,312 for GLM NVFP4
and 916/1,136 for DeepSeek. Each rate is one final-pass observation.
Across 7E clean attempts, GLM EXL3 C4 decode measured 84.26 / 79.29 /
75.21 tok/s versus 85.27 in 7C. DFlash2 speedups over plain GLM ranged
from 1.25–1.75× at C1, 1.01–1.12× at C2 and 1.03–1.14× at C4.
DSpark C1 measured 66.69 and then 70.94 tok/s. DeepSeek prefill
pauses grew, NVFP4 still reported 79 missing product qualifications,
and DFlash2 needs repeat measurements. M4 remains in progress without
D-142 qualification.

[Wave 7G](experiments/m4-wave7-roofline.md#wave-7g-verification)
verified the 7F changes on both ranks. DeepSeek C1 prefill ran 600
HC post-norm kernels and C1 decode ran 4,851. The first chunk pause
fell below 16 ms and maximum primitive fallbacks returned to 40.
NVFP4 ran 328 grouped BF16 SwiGLU kernels per prefill width per rank,
with 76 missing qualifications remaining. Clean GLM EXL3 and NVFP4
8K C1/C4 reached 1,770/1,949 and 1,228/1,475 tok/s. DFlash2 decode
reached 57.00/65.66/94.34 at C1/C2/C4. Clean DeepSeek C4 prefill
varied from 837 to 1,320 and DSpark C1 from 54.71 to 72.81 tok/s.
The [four-wave comparison](experiments/m4-wave7-roofline.md#throughput)
is diagnostic; independent D-142 qualification remains carried forward.

## Closeout verification (2026-12-25)

- **Workstation `cpu` preset (`f63ffd93f`):** `6,210 / 6,210` passed,
  `0` failed (including `sources.closure` D-066 audit).
- **`spark` (`spark-native` universal CUDA):** `6,299` non-GPU passed
  (`3` skipped) and `1,175` GPU passed (`2` skipped, `6` disabled timing
  benchmarks), `0` failed.
- **`spark-b` (`spark-native` universal CUDA):** `6,299` non-GPU passed
  (`3` skipped) and `1,175` GPU passed (`2` skipped, `6` disabled timing
  benchmarks), `0` failed.
- **Closeout fixes:** restored `TensorDesc` to 176 B by packing TP
  metadata into existing padding (`src/ir/graph.h`); worked around AArch64
  relative lookup-table overflow past 2 GiB `.nv_fatbin` via
  `cmake/cuda-fatbin.ld` (RE-162, SHA-256 pinned in
  `tests/sources/check_closure.py`); updated the KDA decode catalog test
  to accept verified `llmp.kda.owners_step_fused`. All five skips were
  verified with `-V` (media core-only refusal, absent Qwen-Image
  composition, two BF16-without-FP4 NVFP4 cases, and Ada FP8-without-TMA).

**Owner note.** The Local Inference Lab checkpoint at `dec48abd` carries
`LicenseRef-LIL-1.0`. Before publishing covered pages or distributing
copies, follow the [recorded attribution and authorization conditions](licensing.md).
The measured NVIDIA NVFP4 checkpoint is a separate source.
