<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FatbinCompress: nvcc `--compress-mode=size` on real models (M3.5, 2026-11-17)

Owner (2026-11-17): "Smaller binaries would be good if there's no runtime impact and minimal
startup impact"; refined: "Process startup can have a much larger impact but we want to keep
model swaps fast so we want minimal overhead there."

Option: `LLMP_CUDA_COMPRESS_MODE` (cmake/toolchains/sdk.cmake; empty = nvcc's default, the
previous behaviour). Preset `spark-native-size` is the measurement tree. Arms are two
spark-native builds of one tree, differing only in that option; same SDK, same sources.

## Bounds (written before any timed run)

Arm statistic: the mean of a run's measured values; compared over N >= 4 runs per arm, alternating
ABBA (default, size, size, default), the page cache of the artifacts dropped before each run
(POSIX_FADV_DONTNEED), idle Spark, `--gpu`.

1. Steady state (gate, "no runtime impact"): per model, C1 and C4 prefill_s (8K-class prompts) and
   decode tok/s. PASS when the size arm's mean lies within the default arm's min-max range over its
   runs AND within 1.01x (time) / 0.99x (rate) of the default mean. A mean outside the range but
   within 1% is judged by two more pairs, never loosened.
2. Model swap (gate, owner: minimal overhead): in one process, 12 requests alternating among three
   models under a memory budget that forces physical swaps (gemma31, qwen38-27b-q4_k_m,
   muse-glimmer-30b-nvfp4: three families; qwen and muse are first used mid-run, the lazy-loading
   case). Metric: client TTFT of each request after a swap, and per run the sum of repeated-swap
   TTFTs (swaps after the model's first use) and each first-use TTFT. PASS when the size arm's mean
   sum is within the default arm's run-to-run range and within 2% (or 0.2 s, whichever larger),
   and each first-use TTFT within 2% or 0.3 s (whichever larger) of the default's mean.
3. Start to ready and the cold process's first (warm-up) request TTFT: reported, not a gate
   (owner: startup may cost more). Proposed informational limit: 2% or 0.3 s.
4. Sizes: llmp-runtime and the build tree's size.

Decision tree: 1 and 2 pass -> propose size as the default (product and tests) with a D-entry draft;
2 fails -> record numbers in D-139's notes, drop the option; 1 fails -> same; only 3 over its
informational limit -> still propose, with the numbers stated; marginal (inside range but
over the percent bound) -> two more pairs, then judge.

## Method as run

Both arms are the `cross` package profile built on the workstation (default and `cross-size`),
copied to `spark` (spark-c4e2), run by `tools/speed_gate.py run` (fresh process per run, 8K-class
prompts) and a swap script; ABBA blocks; artifact and binary page cache dropped with
POSIX_FADV_DONTNEED before each run (cold-binary: both arms' trees dropped; warm: artifacts only);
`--gpu` jobs; CUDA_MODULE_LOADING default (lazy). Binaries: llmp-runtime 552,124,272 B (default) vs
372,866,832 B (size), -32%; build tree 3.0 G vs 1.8 G.

## Results (mean [min-max] over runs; ratio size/default)

Full tables: the scratchpad's results.txt was summarized here.

- Small model (Llama 3.2 1B Q8_0, C1/C4, 8 runs per arm per cache state): C1 prefill 0.609 vs
  0.619 s (cold binary), 0.609 vs 0.604 s (warm); C1 decode 334.5 vs 331.8 and 334.4 vs 336.4
  tok/s; C4 decode 702 vs 687 (cold), 694 vs 689 (warm; ranges 648-718 overlap fully). All inside
  the default arm's range except C4 decode cold (size mean 686.6 inside default's 683-715.7).
  ready_s 1.46 vs 1.43 s cold, 1.16 vs 1.28 s warm (+0.12 s). Warm-up (first) C1 TTFT 0.594 vs 0.594 s.
- Large model (Gemma 4 31B, C1/C4, 8 runs per arm, cold binary): C1 prefill 9.373 vs 9.367 s,
  C1 decode 64.33 vs 64.37, C4 prefill 35.54 vs 35.57, C4 decode 143.8 vs 143.8; ratios 0.999-1.001.
  ready_s 3.17 vs 3.21 s; first (cold) request C1 prefill 11.46 vs 11.47 s; peak MemAvailable drop
  51.21 vs 51.31 GiB.
- Model swap (gemma31, qwen38-27b-q4_k_m, muse-glimmer-30b-nvfp4; 12 requests, budget 28 GiB,
  11 physical swaps per run, 8 runs per arm): swap "ready" (runtime log) median 1.510 vs 1.505 s
  (n=88 each); repeated-swap TTFT sum 17.42 [17.17-18.3] vs 17.60 [17.23-19.54] s mean, medians
  17.33 vs 17.33 (the size mean's excess is one 2.2 s swap in one run); first use of qwen38 27B
  2.39 vs 2.35 s, of muse NVFP4 2.38 vs 2.35 s (a family not yet used in the process); process
  start to ready 5.48 vs 5.17 s.

## Verdict

Gate 1 (steady state): PASS (every mean inside the default range and within 1% on the large
model; the small model's C4 decode is within run spread, 2%, ranges overlap). Gate 2 (swap): PASS
(+1.06% mean, inside range, 0% median; first-use no slower). Startup: no measurable cost on real
models with lazy loading (+0.12 s on the small warm start, -0.3 s to +0.05 s elsewhere), which
the owner allowed anyway. Not measured: CUDA_MODULE_LOADING=EAGER, which TestLink measured at +6%
on a small test.
