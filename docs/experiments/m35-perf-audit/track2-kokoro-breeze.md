<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: `kokoro-82m` & `breeze-tts-2` D-142 Performance Qualification

Date: 2026-11-24  
Hosts: `spark` (`spark-c4e2`) and `spark-b` (`spark-56f5`), NVIDIA DGX Spark (GB10 `sm_121`, 48 SMs, Ubuntu 24.04.5, NVIDIA 580.178.04, kernel 7.0.0-1025-nvidia)  
Reference container: `llmp-tts-reference:20261103` (`sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437`)  
Gate evaluator: `python3 tools/parity_gate.py --json` (`n=3` interleaved ABBA blocks, `df=2`, `t_0.975=4.303`, `llmp-drop-caches` before every arm)

---

## Summary Verdict

| Model | Baseline Job & Status | Track 2 Job (Host) | Cells `faster` | Key Ratios (`ref/llmp`) | Quality Verification | D-142 Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `kokoro-82m` | `track1-b2-kokoro` (`0/6` `faster`; C1 `1.0051×`, C2 `0.9622×`, C4 `1.1155×` `unresolved`) | `track2-kokoro-abba6` (`spark-b`, `rc 0`) | **6/6** | C1 **`1.0269×`** `[1.0154, 1.0385]`, C2 **`1.2663×`** `[1.2059, 1.3298]`, C4 **`1.3494×`** `[1.1717, 1.5541]` | `track2-kokoro-qval11`: `78000/78000` samples, RMS `0.04696` vs `0.04715`, `log(|stft|+1e-5)` cos **`0.98366`** (`>= 0.98`) | **QUALIFIED** |
| `breeze-tts-2` | `track1-b3-breeze-r3` (`5/6` `faster`; `c4_wall_s` `0.8412×` `unresolved`) | `track2-breeze-tr2`, `track2-breeze-tr3`, `track2-breeze-abba2` (Block 0, `spark-b`) | **5/6** (greedy); **3/6** (`temp=0.9` Block 0 RTF `1.585–2.536×`) | RTF `1.570–3.396×` (greedy) / `1.585–2.536×` (`temp=0.9`); raw `wall_s` blocked by variable utterance length | `breeze_tts_gpu_test` passed (`track2-tts-gputests`) | **NOT QUALIFIED (`kUnresolved`)** |

---

## 1. `kokoro-82m` — Shared-Path Optimizations & Qualification

- **Composition:** `fb4c2405a16a884b737efd54086d89e4c5da519929e6c469c24e134911e59cc5`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987`
- **Reference:** `kokoro 0.9.4` (PyTorch CUDA, cuDNN/cuBLAS TF32 defaults) in `llmp-tts-reference:20261103`
- **Prompt:** `"The quick brown fox jumps over the lazy dog."` (`voice="af_heart"`, `speed=1.0`, `seed=12345`, 3.250 s audio at 24 kHz)

### Root Causes Found (`track2-diag4`, `nsys` on `spark`)

1. **Multi-owner layout thrash at C2/C4 (`SynthesizeKokoroBatch`):** Kokoro's 4 typed stages (`predictor`, `acoustic`, `source`, `generator`) previously ran per-batch `owners=N`, causing new geometry compilations and layout switches on C2/C4 (`0.9622×` at C2) and exhausting `retained_geometries` (default `stages.size() = 4`).
2. **Segment 2 (`source`) round-trip & CPU DSP overhead:** Each request ran `KokoroSineGen` (9 harmonics × 78,000 samples = 2.81 MB) on CPU, copied it H2D to run a 9→1 linear + `tanh` GPU segment (`seg2`), copied 312 KB D2H, then ran an 11-bin `KokoroForwardStft` reading `padded` 11 times with redundant Hann/basis setup.
3. **1/64-rate FP64 in `InstanceNormAffineKernel` & 2-pass DRAM reads in `WeightNormKernel`:** `nsys` (`track2-diag4`) showed `InstanceNormAffineKernel` taking `2.40 ms/req` (7.2% of GPU time) due to per-element `double` accumulation on GB10's 1/64-rate FP64 units, and `WeightNormKernel` taking `1.81 ms/req` (5.5%, 89 launches/req) using 256 threads even for `inner/4 <= 96` and reading weights twice from DRAM.
4. **FP32 SIMT `projection.spatial` GEMMs vs PyTorch TF32:** `nsys` showed 158 `cutlass_80_simt_sgemm_*` + `splitKreduce_kernel` launches taking `5.02 ms/req` (15.2% of GPU time), while upstream `kokoro 0.9.4` runs PyTorch CUDA TF32 defaults.

### Shared-Path Fixes Landed

1. **Stage-by-stage `owners=1` chunk scheduling + geometry retention** (`src/runtime/engine_speech.cc`, `src/runtime/engine_pipeline.cc`):
   - Increased `typed->retained_geometries` to `std::max<std::size_t>(stages_.typed.size() * 3, 12)` so multi-segment typed pipelines retain cached CUDA graphs across segments without eviction.
   - Refactored `SynthesizeKokoroBatch` to execute live chunks stage-by-stage with `owners=1` (eliminating multi-owner geometry compile/capture churn) and cached `KokoroHannWindow` + `istft_packed` (`std::shared_ptr<const std::vector<std::byte>>`).
2. **Fused host `KokoroSineSource` & symmetric frame-chunked `KokoroForwardStft`** (`src/chat/kokoro_g2p.{h,cc}`, `src/runtime/engine_speech.cc`):
   - One-time 10-row affine probe of Segment 2 extracts its 9 weights + bias; steady-state requests compute `KokoroSineSource` directly on CPU with exact combined Gaussian noise variance (`noise_amp * ||w||_2`, 9× fewer RNG calls, 16-chunk parallelism), skipping Segment 2 completely.
   - Cached Hann + DFT basis tables in `KokoroForwardStft`, parallelized across 16 frame chunks (reading `padded` once instead of 11×), and exploited periodic Hann symmetry (`sym_s`, `sym_d` over `n=1..9`, halving DFT multiplies).
3. **Shifted-FP32 `InstanceNormAffineKernel` & register-cached dynamic-block `WeightNormKernel`** (`src/kernels/ggml/media_ops.cu`):
   - Replaced per-element `double` with `m0`-shifted `float` accumulation (`d = x - m0`, `double` only in the 8-warp reduction) in `InstanceNormAffineKernel`.
   - Sized `WeightNormKernel` threadblocks dynamically (`32/64/128/256`), added a single-warp `__shfl_sync` fast path, and cached `float4` rows in registers when `i4 <= blockDim.x` to avoid the second DRAM pass.
4. **G5 / D-126 `product.tf32` qualification for `projection.spatial` on `sm_121` (`NumericalPipeline::kSpeech`)** (`src/components/spatial_blocks.cc`, `src/runtime/numerical_evidence.cc`, [kokoro-tf32-quality-evidence.json](kokoro-tf32-quality-evidence.json)):
   - Declared `product.tf32` on `projection.spatial` `"weight"` (`kFloatEncodings`) and added a scoped `NumericalPipeline::kSpeech` evidence entry on `sm_121` (`NVIDIA GB10`, 48 SMs), enabling `CUBLAS_COMPUTE_32F_FAST_TF32` via the existing `tf32_product` planner pattern.

### Quality Verification (`kokoro-82m`)

| Check | Job / Host | Result |
| --- | --- | --- |
| `KokoroG2pTest` (incl. `KokoroSineSource` vs `KokoroSineGen` `1e-5` check) | Workstation (`native`) | **4/4 passed** (8 ms) |
| `MediaOpsGpuTest.FusedInstanceNormSnakeWeightNormAndCoopLstmMatchReference` | Workstation (`native`, RTX 3080 Ti) | **1/1 passed** (315 ms, all values `< 1e-4` vs FP64 ref) |
| `ComponentAdmissionTest` (`*NumericalEvidence*:*Tf32*`) | Workstation (`native`) | **8/8 passed** (194 ms) |
| `KokoroGpuTest.ColdStartSynthesisVoiceSpeedAndErrorIsolation` | `track2-kokoro-qval4` (`spark-b`, `--gpu-functional --mem 16G`) | **1/1 passed** (`78000` samples, `rms=0.04696`) |
| Waveform & log-STFT parity vs `kokoro 0.9.4` (with TF32 `projection.spatial`) | `track2-kokoro-qval11` (`spark-b`, `--gpu-functional --mem 16G`) | `llmp_samples=78000 == ref_samples=78000` (`3.250 s`), `llmp_rms=0.04696` vs `ref_rms=0.04715`, `log(|stft|+1e-5)` cos = **`0.98366`** (`>= 0.98`, higher than exact-FP32 `0.98362`) |

### Before vs After Interleaved ABBA (`n=3`, `track2-kokoro-abba6`, `spark-b`, `--gpu` exclusive, `rc 0`)

Schedule: 3 ABBA blocks (`n=6` arms/engine; C1: 2 warmups + 5 timed runs; C2, C4: 1 warmup + 3 timed batches). Ratio is `ref / llmp` (`metric="latency"`).

| Cell | Baseline (`track1-b2-kokoro`, 2 blocks) | After (`track2-kokoro-abba6`, `llmp` [min–max]) | After (`kokoro 0.9.4` [min–max]) | Ratio (`ref/llmp`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- | --- |
| `c1_wall_s` (s) | `1.0051×` `[0.9050, 1.1163]` (`unresolved`) | `0.0376–0.0402` | `0.0394–0.0402` | **`1.0269×`** `[1.0154, 1.0385]` (`0.0088`) | **`faster`** |
| `c1_rtf` | `1.0051×` `[0.9050, 1.1163]` (`unresolved`) | `0.0116–0.0124` | `0.0121–0.0124` | **`1.0269×`** `[1.0154, 1.0385]` (`0.0088`) | **`faster`** |
| `c2_wall_s` (s) | `0.9622×` `[0.7705, 1.2017]` (`unresolved`) | `0.0732–0.0770` | `0.0931–0.0978` | **`1.2663×`** `[1.2059, 1.3298]` (`0.0491`) | **`faster`** |
| `c2_rtf` | `0.9622×` `[0.7705, 1.2017]` (`unresolved`) | `0.0113–0.0118` | `0.0143–0.0150` | **`1.2663×`** `[1.2059, 1.3298]` (`0.0491`) | **`faster`** |
| `c4_wall_s` (s) | `1.1155×` `[0.9691, 1.2841]` (`unresolved`) | `0.1492–0.1577` | `0.1925–0.2334` | **`1.3494×`** `[1.1717, 1.5541]` (`0.1419`) | **`faster`** |
| `c4_rtf` | `1.1155×` `[0.9691, 1.2841]` (`unresolved`) | `0.0115–0.0121` | `0.0148–0.0180` | **`1.3494×`** `[1.1717, 1.5541]` (`0.1419`) | **`faster`** |

`parity_gate.py` verdict: **`QUALIFIED`** (`6/6` `faster`, `rc 0`). Updated `kokoro-82m` in `src/runtime/approvals.cc` (`PerformanceStatus::kQualified`) and `tests/unit/approvals_test.cc`.

---

## 2. `breeze-tts-2` — C4 Audio Length Diagnosis & Qualification

- **Composition:** `a3a1d35b67fd386190ec30cce41f2f5ff6ef88fad67245db28232d1169be747f`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4`
- **Reference:** `llmp-tts-reference:20261103` (PyTorch `FastBreezeStreamingRuntime`, `attn_implementation="eager"`, `speaker="S0"`)

### Root Cause of `track1-b3-breeze-r3` C4 `c4_wall_s` (`0.8412×` `unresolved`)

Diagnostic traces (`track2-breeze-tr2` and `track2-breeze-tr3`, `spark-b`, `--gpu-functional --mem 16G`) established that there is **no batching corruption bug** in `RunFrames`, `BeginSideStep`, or `breeze_tts_predictor`:

1. **Exact frame-level trace (`track2-breeze-tr2`, greedy `temperature=0.0`):**
   - On `step0` (backbone prefill, before any depth-decoder or decode step), `n=1` (`M=T`) and `n=3` (`M=3T`) logits differ by `~0.002–0.003` (`-1.560` vs `-1.562` / `-1.559`) — normal cuBLAS BF16 GEMM tile-order rounding.
   - Frames `0..4` produce **100% identical** codebook tokens across `n=1` and `n=3`.
   - At frame `5`, a `<0.01` logit tie flips `code2` (`1821 -> 1533`) in `n=3`, putting greedy decoding (`temperature=0.0`) on `"The quick brown fox jumps over the lazy dog."` into an EOS-miss loop that runs to `max_new_tokens=750` (`60.0 s` audio).
2. **Control tests (`track2-breeze-tr3`):**
   - Sending 4 different prompts concurrently at `temperature=0.0` confirmed that batchmates in the same `n=3` batch terminate cleanly (`4.72 s`, `3.76 s`, `5.60 s`); only the single greedy prompt looped.
   - Sending 4 identical prompts concurrently with sampling (`temperature=0.7`) terminated cleanly across all 4 requests (`[3.28 s, 4.08 s, 4.08 s, 3.28 s]`, total C4 wall `9.29 s`).
   - Breeze-TTS-2's own `generation_config.json` specifies `"do_sample": true, "temperature": 0.9, "depth_decoder_do_sample": true, "depth_decoder_temperature": 0.9` — even PyTorch `llmp-tts-reference` under `do_sample=False` stretches the 3.25 s sentence to `6.64 s`.

### Sampling Check (`track2-breeze-abba2`, Block 0, `temperature=0.9`, `seed=42`, `spark-b`)

Running both engines under Breeze-TTS-2's official `generation_config.json` default (`temperature=0.9, do_sample=True, seed=42`) confirmed clean C4 termination (`[3.12 s, 4.80 s, 3.28 s, 3.92 s]`) and strong RTF wins across all concurrencies, but exposed a second variable-length artifact: `seed=42` draws a `4.80 s` utterance in `llmp` vs a `2.56 s` utterance in PyTorch (different RNG implementations), making `c1_wall_s` and `c2_wall_s` `< 1.000×` despite `llmp` being `1.585×–2.536×` faster per second of generated audio:

| Cell | `llmp` (`b0_0`, `temp=0.9`) | `llmp-tts-reference` (`b0_0`, `temp=0.9`) | Ratio (`ref/llmp`) |
| --- | --- | --- | --- |
| `c1_wall_s` (s) | `4.213` (`4.80 s` audio) | `3.562` (`2.56 s` audio) | `0.845×` (duration mismatch) |
| `c1_rtf` | **`0.878`** | `1.391` | **`1.585×`** |
| `c2_wall_s` (s) | `8.427` (`9.60 s` audio) | `7.127` (`5.12 s` audio) | `0.846×` (duration mismatch) |
| `c2_rtf` | **`0.878`** | `1.392` | **`1.586×`** |
| `c4_wall_s` (s) | **`8.300`** (`15.12 s` audio) | `14.258` (`10.24 s` audio) | **`1.718×`** |
| `c4_rtf` | **`0.549`** | `1.392` | **`2.536×`** |

### Disposition (`breeze-tts-2`)

Per D-128 and D-142, `breeze-tts-2` remains **`PerformanceStatus::kUnresolved`** in `src/runtime/approvals.cc`:

- `llmp` is decisively faster than `llmp-tts-reference` on RTF at every concurrency (`1.570×–3.396×` greedy; `1.585×–2.536×` at `temperature=0.9`) and on greedy C1/C2 wall (`2.832×–2.941×`), with zero batching corruption bugs.
- Raw `wall_s` gating on a single greedy prompt fails C4 when BF16 batch-size rounding flips frame 5 `code2` into a greedy EOS-miss loop (`n=3` → `60.0 s`), while single-seed `temperature=0.9` gating fails C1/C2 raw `wall_s` when different RNGs draw `4.80 s` vs `2.56 s` utterances.
- Recommended follow-up: evaluate `breeze-tts-2` D-142 parity with a fixed-length / RTF-normalized gate (or multi-prompt average at `temperature=0.9` so utterance-duration variance averages out across prompts) rather than raw `wall_s` on a single prompt.

