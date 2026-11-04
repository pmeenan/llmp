<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# IR ops for media (M3.5 slice I1)

The golden that holds the IR's media operations to their upstream
definitions ([engine-components.md](../../engine-components.md#the-graph-ir),
"Media ops"): `golden/media_ops_golden.json` and its `provenance.json`,
written by [`tools/reference/media_ops_golden.py`](../../../tools/reference/media_ops_golden.py)
(run by `media_ops_golden.sh` in the registered `llmp-hf-reference:20261103`
image, offline; torch 2.13 and transformers 5.22.1, the versions in the
provenance). No checkpoint is read: every input is an integer hash times a
power of two (exact in F32), which the tests rebuild from the recorded
recipe.

Cases: `sin` and `cos`; constant and reflection padding (one and two axes);
`conv1d` dense, grouped and dilated, depthwise, depthwise with a channel
multiplier and pointwise; `conv_transpose1d` dense with output padding, the
codec's K = 2s upsampling, Kokoro's depthwise one and a grouped dilated one;
`nn.LSTM` bidirectional from zero state and one direction from a given
state; Kokoro's iSTFT (`torch.istft`, n_fft 20, hop 5, periodic Hann); and
HF's Gemma 4 and Qwen3-VL vision rotary embeddings.

`tests/unit/ir_media_ops_test.cc` (reference executor, each graph as built
and fully decomposed; bound 2e-5) and `tests/unit/media_ops_gpu_test.cc`
(planned, lowered and run through GGML, as built and decomposed; bound
1e-4) load it through `tests/support/golden.h`. The bounds were written
before the first comparison.

## The direct 1-D convolution's gate (`llmp.conv1d.direct`)

Pre-registered (2026-11-04, before the timing run it governs). The direct
kernel (`media_ops.cu`, a thread an output looping over the group's
channels times the taps) is admitted where the receptive field
F = (IC/g) · K is at most a cutoff; past it the planner takes the
decomposition's per-tap GEMMs. The cutoff is set from timings on spark-b
(GB10, the `--gpu` exclusive job, nothing else on the GPU):

- Shapes, one sequence (N = 1), F32 activations and weights, typical of the
  target models: the Qwen3-TTS codec's depthwise K 7 at C 1024; small dense
  convolutions at C 16, 32 and 64, K 7; Kokoro's conv_post (IC 128, OC 22,
  K 7, T 24000) and its generator's resblock convs (C 128, K 3; C 256, K 7);
  its text encoder's (C 512, K 5, T 200); Whisper's conv1 (IC 80 and 128,
  OC 384 and 1280, K 3, T 3000) and conv2 (C 1280, K 3, stride 2).
- Each path: one warm-up run, then the median of 3 batches of 20 runs,
  wall time to a completed fence per batch divided by 20. Direct runs the
  kernel on a GGML node outside the planner (so shapes past the current
  gate are timed too); decomposed plans, lowers and runs the fully
  expanded graph. Both outputs must agree within 1e-3 relative.
- Rule: the cutoff is the largest measured F such that, on every measured
  shape with field at most F, the direct kernel takes at most 1.1 times the
  decomposition's time (D-085's coarse 10%: one run, no calibration).
  Shapes past it keep the decomposition.

Result (job i1-gpu8 on spark-b, 2026-11-04, README e425fead before the
run; `MediaOpsGpuTest.DISABLED_TimingConv1dDirectAgainstDecomposition`,
outputs of the two paths within 1e-3):

| Shape | F | direct (µs) | decomposed (µs) | ratio |
| --- | ---: | ---: | ---: | ---: |
| codec depthwise C1024 K7, T 400 | 7 | 17.4 | 283.2 | 0.06 |
| dense C16 K7, T 4000 | 112 | 27.6 | 87.8 | 0.31 |
| dense C32 K7, T 4000 | 224 | 78.6 | 80.6 | 0.97 |
| Whisper conv1 IC80 OC384 K3, T 3000 | 240 | 755.8 | 162.9 | 4.64 |
| Kokoro resblock C128 K3, T 24000 | 384 | 3117.9 | 1026.2 | 3.04 |
| Whisper conv1 IC128 OC1280 K3, T 3000 | 384 | 3891.5 | 735.2 | 5.29 |
| dense C64 K7, T 4000 | 448 | 256.8 | 93.8 | 2.74 |
| Kokoro conv_post IC128 OC22 K7, T 24000 | 896 | 1008.7 | 1042.9 | 0.97 |
| Kokoro resblock C256 K7, T 2000 | 1792 | 1952.3 | 187.1 | 10.43 |
| Kokoro text C512 K5, T 200 | 2560 | 675.1 | 97.9 | 6.89 |
| Whisper conv2 C1280 K3 s2, T 3000 | 3840 | 19724.8 | 1216.0 | 16.22 |

By the rule the cutoff is **F = 224** (every shape up to it within 1.1;
F 240 at 4.64), now the capability's (`measured_ranks.h`
`kConv1dDirectField`, read by `capabilities.cc` `AcceptsConv1dDirect`). Kokoro's conv_post (F 896, only 22 output channels)
is a near tie that the field alone does not separate; it stays on the
decomposition, 3% slower. The decomposed times include its copies (padding,
the per-tap row copies); the direct kernel is a naive per-output loop, so
past the cutoff a tiled direct kernel, not a wider gate, is the lead if the
GEMM path measures slow in a pipeline.
