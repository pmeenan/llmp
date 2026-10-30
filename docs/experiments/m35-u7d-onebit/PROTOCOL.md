<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# U7d packed Q1_0 / IQ1_M operator coverage

Protocol fixed before execution, 2026-10-30. The numerical gates below were
unchanged during validation; [results](README.md) record the native operator
checks and the single informational screen. No model qualification is claimed.
Base: `53299cc0`; no checkpoint, artifact migration or transcode.

## Scope and arithmetic

Two block decoders feed the production shared vector, same-format GLU,
matrix-FMA, grouped and row-gather templates. Q1_0 also instantiates the
existing F16 MMA matrix/grouped path within its existing finite-range input
contract. IQ1_M has **no MMA declaration or launcher**: its grouped tiles use
F32 FMA. Neither path allocates expanded weight storage. The generic decoder
arithmetic trait and host declaration table must agree; attempting the absent
MMA launcher must return an error before launching.

IQ1_M's maximum finite decoded magnitude exceeds F16: the packed F16 global
scale is multiplied by an odd local multiplier up to 15 and a grid value
shifted by +/-0.125. F32 retains these decoded products exactly. Activations
remain F32 in the vector/FMA paths. Q1_0's F16 MMA path is tested with finite
F16-range activations; separate large-activation controls explicitly select
F32. No capability claim asserts that every possible F32 input fits F16.

Transient prefill expansion, BF16 IQ1_M arithmetic, MMVQ/MMQ adoption,
measured ranking changes, mixed-format fusion and model quality/speed are
separate work. Existing primitive fallback handles uninstantiated mixed GLUs.

## Independent oracle and numerical gates

The CPU oracle is the actual locked GGML `ggml_get_type_traits(...)->to_float`
implementation, reached through `kernels/reference/decode.cc` in tests and
directly in the benchmark. It is separately compiled from the CUDA decoder.
The pinned source is llama.cpp v0.6.0,
`d81235049384534c167caea52b85a694f6103d14`; Q1_0 decoding is in
`ggml/src/ggml-quants.c:419`, IQ1_M at `:2676`. The device grid table and its
ordering come from `ggml-common.h` and `ggml-cuda/dequantize.cuh:385` at that
same pin. The source lock records their MIT inclusion; the new CUDA unit
carries `MIT AND Apache-2.0`. Implementation identities include the prepared
GGML source-tree digest as well as the native module digest. No upstream
patch, pin or permission change is needed.

- Gather: bit-exact against the CPU decoder, including signed zero and
  infinities; NaN classification agrees (payloads are not contractual).
- F32 products: compare to F64 dot products over the CPU-decoded values.
  Existing broad template controls retain their previously frozen bound
  `(K+4)*2^-24*sum(abs(w*x)) + 2^-24*sum(abs(w))`. The new range controls
  and benchmark use the conservative gamma factor
  `u*(K+4)/(1-u*(K+4))`, `u=2^-24`, in place of its first-order term.
- Q1_0 F16 MMA: add `2^-11*sum(abs(w*x))` for input rounding; its weights
  are exactly F16. The absolute term above covers input subnormals.
- Same-format GLU uses the existing test's propagation of the two product
  bounds through GLU, including its previously fixed transcendental allowance.
- Finite large-scale controls must remain finite and meet the F32 bound.
  IQ1_M values above 65504 and activations above F16 range are explicit cases.

Do not loosen bounds in response to a failed result without a separate
numerical explanation and a revised protocol preceding another run.

## Coverage and execution plan

`decode_gpu_test` includes exhaustive IQ1 grid indices 0..2047 crossed with
all eight local scale codes and both shift signs in both qh nibbles. Global
scale controls vary each of four distributed nibbles through 0..15 and include
zero, signed zero, subnormal, maximum finite, infinity and NaN. Q1_0 uses all
256 byte patterns and positive/negative/exceptional scales.

Existing every-decoder controls cover vector, same-format GLU, matrix/FMA,
grouped routing, gathered rows, graph capture/replay, batched broadcast,
pitched activations and selected-source execution. Matrix-edge controls add
both encodings and cover multiple matrices, empty and mismatched experts,
partial tiles and grouped/matrix arithmetic agreement. New large-range cases
cover one and three blocks and rows 1, 3, 17 and 63; the broad cases include
K384 for Q1_0, K512 for IQ1_M, N136 with outputs [4,131), and rows through
2048. Selected capability controls use K768/N37, and require IQ1_M F32 grouped
execution even without the MMA device feature. Truncated, misaligned, wrong-K
and wrong-layout parts must refuse. Ordinary selected products report zero
scratch; grouped routing descriptors are not expanded weights.

After independent source review and a host grant:

1. Native Spark build only the touched targets: `decode_gpu_test`,
   `decode_selected_products_test`, `decode_selected_rows_test`,
   `decode_selected_grouped_test`, `decode_test`, and `llmp_decode_templates`.
   The consumed-byte binding fix also requires `grouped_binding_test`.
2. Run focused decode/selected tests as a supervised shared job. Read every
   skip. Run source/license/header checks appropriate to the new translation
   unit and source-use metadata. CPU-only build stays at milestone closeout;
   all public declarations and arithmetic metadata remain vendor-free.
3. Other Spark: independent targeted correctness challenge on the same
   candidate, including exceptional gathers and range-safe grouped F32.
4. Timing only after correctness succeeds, exclusively through `spark-job
   --gpu`, no overlapping build. Begin with `llmp_decode_templates --case
   onebit_rect --rows 16 --reps 8 --batches 5`. Only this screen was authorized
   for the first packed-decoder spike; no other shapes were measured.

All jobs have a 600-second limit; ordinary full shared verification is the
orchestrator's once-per-integrated-slice check. No workstation GPU use is
requested. Host assignment and the final integrated revision are recorded
with results, never inferred from this prospective recipe.

## Prospective timing screen

The explicit benchmark cases `onebit_rect` (K768/N384) and `onebit`
(K4096/N4096) invoke the actual production decoder products. They rotate eight
packed copies without claiming cache misses. Rows are 1,4,16,64,256; use
`--rows` to select a rung. F32 vector and FMA are compared where both apply;
Q1_0 also compares F16 MMA. IQ1_M has only the F32 matrix path above 16 rows:
that timing is informational, not a speedup over an invented baseline.

The benchmark checks nonadjacent sampled outputs at the first and last input
rows against pinned CPU decode plus F64 products before reporting timings.
Full-output correctness belongs to the unit suite. Capture and warmup are
outside timing; five alternating forward/reverse batches report median/min/max
microseconds per production launch. Report driver/runtime/device, receipt and
source revision, packed bytes, copies, zero expanded-weight bytes, and process
allocation separately. Shared harness/cuBLAS setup allocations are not decoder
workspace. No measured selection changes are in this spike.

Stop on a failed numerical/shape/lifetime gate. Retain concise aggregate
results and provenance here; raw logs outside Git. Passing this protocol
qualifies operator coverage only, not a model, checkpoint or new quality mode.
