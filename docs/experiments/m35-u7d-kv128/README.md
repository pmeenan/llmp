<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# U7d: quantized D128 attention

The shared dense component admits optional Q8_0 KV at head dimension 128.
Its primitive capability selects the pinned GGML vector instance at every
query-row count, including per-owner fallback when F16 owner fusion is not
eligible. Q4_0 also gains the kernel instance; public configuration remains
`f16` (default) or the per-alias lossy `q8_0` opt-in. D128 and D256 support
positive finite softcap. Persistent state remains blocked, with four blocks
per D128 head: 136 bytes Q8_0, 72 bytes Q4_0, versus 256 bytes F16.

## Bounded screen protocol

Fixed before measurement, 2026-10-30. Run `llmp_kv_attention128_bench` in an
installed `spark-job --gpu` job, at most 600 seconds. No model is loaded.
D128, 14 query heads, two KV heads (GQA7), 1,280 cells, query rows 1/33/1,025,
interleaved per-cell KV heads and causal masks. Each encoding uses the same
seeded normal F32 source, separately quantized by the pinned GGML quantizer.
Eight attention calls per captured graph, eight replays per sample, two
warmups and five samples. Use CUDA events and positive provider completion.
These events measure recorded GPU work; host validation and capture are
outside the timing, so the comparison does not measure host wrapper overhead.

For each case bookend the checked native entry with direct calls to the
identical pinned upstream vector instance. All captured outputs must equal
the direct output exactly and be finite. Compare the native sample median
with the mean of the two upstream medians; investigate a slowdown greater
than 10% (D-085), without tuning the bound after measurement. F16 vector
latency and exact cache/scratch sizes are diagnostic controls; this is not
an end-to-end comparison or a claim of equal quality across encodings, and
F16 vector is not necessarily the fastest F16 prefill path.

Correctness is independent: GPU attention is compared with the CPU reference
over identical quantized bytes, using the existing flash-attention NMSE bound
5e-4. Cases cover GQA1/2/7, rows1/2/33/1,025, softcap, interleaved cache views,
and mask pre-pass padding. Component tests exercise ring and multiple-owner
state, and lowering tests exercise ragged owners and refusal of malformed
shape, strides, padding and finite parameters before kernel execution.

Source provenance: unchanged llama.cpp release v0.6.0,
`d81235049384534c167caea52b85a694f6103d14`, already pinned and MIT-audited in
`third_party/sources.lock.json`. `fattn_vec_quant.cu` retains its MIT AND
Apache-2.0 notices and instantiates `fattn-vec.cuh`; no upstream patch, source
pin, artifact format, or public configuration value changes.
