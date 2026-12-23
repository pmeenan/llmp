<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 A5 — fresh-server Nemotron Nano decode

## Runtime changes

[A4](../prem4-nemotron-a4/README.md) found that the first history probes
could leave some owners on their anchors. When the others finished early,
the smaller batches sometimes needed new CUDA graphs.

- For drafterless MoE, prefer a balanced first measurement. Every 16th
  eligible partial wave at the same width and context band gets the usual
  rate comparison even if the verify bucket is still cold. The count spans
  requests. Measured buckets and forced wave forms retain their existing
  selection rules. This allows strong partial matches to earn a probe even
  if one owner never proposes.
- History-only prewarm covers C1, C2 and C4 in the 1,024-token prompt read
  class. Requests for greedy logprobs use the device sampler at temperature
  zero. The scored plans follow greedy 8K plans so the latter get first use
  of the plan and graph budget. Scored decode also covers subsets of the
  canonical four slots as requests finish out of order. Joined prefill plans
  for device greedy and host logits follow the decode plans. These are
  plan-only entries and consume no graph captures.
- Explicit `speculation = false` and `--plain` turn off history copies.
  Derived false for a model without a neural drafter still allows qualified
  history copies. The timing runs used the defaults.

## Earlier experiments and warm-server effects

An initial harmonic mean estimate (`a5-abba`) left NVFP4 at 0.9377× C2
and 0.9610× C4 in the first block. Balanced proposals (`a5-balanced`)
brought the four first-arm finishes within 1 ms, with one live capture.
Both runs stopped for the next change.

The superseded `a5-scored` build added scored prewarm and used the number
of anchors to select dense NVFP4 verify arithmetic. This made the greedy
diagnostic pass but slowed verification. The review measured 43.1 to
49.4 ms at 4×4, 38.7 to 46.8 ms at 2×8 and 41.7 to 46.3 ms at 1×16.
The final build restores the measured W4A4 GEMM band and leaves the
row-invariant path unchanged. A diagnostic difference between solo and
batched greedy tokens does not establish a quality regression. See the
[A4 independent quality comparisons](../prem4-nemotron-a4/README.md).
A5 did not repeat the D-151 corpus comparison.

The six fresh arms are `b1_llmp_1` and `b1..b5_llmp_4`. The four warm
arms `b2..b5_llmp_1` reuse the preceding block's last server. The table
uses arithmetic means of C4 decode throughput. Captures count graph
recordings after the final C4 one-token response through the fourth
generation response, in arm order.

| Run | Format | Fresh tok/s | Warm tok/s | Fresh captures | Warm captures |
| --- | --- | ---: | ---: | --- | --- |
| a5-scored | FP8 | 116.91 | 115.08 | 0,0,0,0,0,0 | 5,2,1,1 |
| a5-scored | NVFP4 | 166.87 | 162.46 | 0,0,0,0,0,0 | 2,1,2,1 |
| a5-recheck | NVFP4 | 164.35 | 163.63 | 0,0,0,3,0,3 | 0,0,0,2 |
| a5-joined | NVFP4 | 164.92 | 164.25 | 1,0,0,1,1,0 | 0,0,0,1 |
| a5-joined | FP8 | 114.87 | 116.31 | 0,2,1,0,1,1 | 1,0,0,0 |

All six earlier NVFP4 warm captures and five of nine FP8 warm captures
occurred after the first C4 response finished. NVFP4 warm finish spreads
were 121–547 ms, versus 0–1 ms fresh. This implicates the changing slot
composition as the wave drains. Logs do not identify every graph key.
The remaining four FP8 captures preceded the first finish.

In `a5-joined`, only one warm capture remained per format. The NVFP4
capture came after the first finish and the FP8 capture before it. All
eight fresh captures preceded the first finish. With periodic exploration
restored, fresh finish spreads were 62–254 ms for NVFP4 and 161–758 ms
for FP8. Prewarm reduced live capture without eliminating it.

Unique prompts use distinct prefixes and reuse corpus suffixes.
`CrossHistoryPool` can find matching continuations from earlier cells,
including solo checks and the previous block on a reused server. Zero
prompt-cache violations does not exclude such replay. History can benefit
some members more than others. The fresh/warm split includes this effect
and cannot isolate the cost of graph capture.

With bounded exploration, the original GEMM band and drain prewarm,
`a5-recheck` passed all required NVFP4 phases including C4 decode
(1.0106× parity). C4 wall throughput at 0.9913× [0.9833, 0.9995]
vetoed qualification. One solo comparison differed (`b1_llmp_4 c1`),
with zero cache violations. We stopped before completing FP8 and added
joined short-prompt prefill plans for the next run.

## D-142 measurement

Spark GB10, `a5-joined`, runtime SHA-256
`6a969b0cf769a3bd023bad39c6fe52cc4d4f4d819a21e70ccdcaccb052e1ee18`.
Both quantized checkpoints used the same binary against vLLM 0.35.0rc1
(`llmp-vllm-reference:20261207`, automatic load format, 0.85 GPU utilization).
The prompt ID file SHA-256 was
`114c68df9204c2dd8c223abf69c0c1b7becc6392efe07a8cf2e1e07515ddc7c2`.

`tools/fast_abba.py` used `--unique-prompts --equiv-bound 0.01 --mode swap
--blocks 5 --context 16384 --batch-context 4096 --slots 4 --chunk 0
--kv-encoding f16 --depths 8192 --cells 1,2,4 --prompt 1024 --gen 128
--gen-long 0 --repeats 1`. The five required cells are prefill and the
four decode cells. A reproducibly slower wall cell vetoes qualification.
Unresolved wall cells and greedy agreement at the 0.5-nat
near-tie threshold are diagnostics. Ratios are paired block geometric
means with two-sided 95% intervals and one-sided 95% lower bounds.
Throughputs are tokens/s.

### Nano FP8

Artifact `1df1fe70075e5f8a8a6542eb1db1a63f2249f79e52b5176ecbef7a82d9a68c83`.

Five blocks, `greedy_ok=true`, `cache_n_violations=0`.
All five required cells were faster, with zero failing cells.

| Cell | llmp | vLLM | Ratio | 95% CI | Lower bound | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `prefill_8k` | 7981.81 | 6805.17 | 1.1729× | [1.1653, 1.1805] | 1.1671 | faster |
| `decode_8k` | 54.03 | 46.99 | 1.1414× | [1.0416, 1.2507] | 1.0639 | faster |
| `c1_decode` | 58.57 | 47.00 | 1.2399× | [1.1350, 1.3545] | 1.1585 | faster |
| `c2_decode` | 82.52 | 79.41 | 1.0392× | [1.0115, 1.0677] | 1.0179 | faster |
| `c4_decode` | 115.44 | 113.30 | 1.0190× | [1.0009, 1.0374] | 1.0051 | faster |
| `c1_wall_tok_s` | 52.55 | 43.95 | 1.1913× | [1.1064, 1.2827] | 1.1256 | faster |
| `c2_wall_tok_s` | 73.64 | 72.99 | 1.0089× | [0.9913, 1.0269] | 0.9954 | parity |
| `c4_wall_tok_s` | 101.25 | 100.36 | 1.0089× | [0.9955, 1.0224] | 0.9986 | parity |

C4 decode by block in execution order (tokens/s). Only the first arm of blocks 2–5 reuses a warm llmp server.

| Block | llmp | vLLM | vLLM | llmp | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 116.21 | 111.08 | 111.19 | 114.39 | 1.0374× |
| 2 | 115.76 | 116.01 | 113.59 | 114.11 | 1.0012× |
| 3 | 116.66 | 113.56 | 116.54 | 115.08 | 1.0072× |
| 4 | 117.16 | 113.70 | 113.43 | 115.46 | 1.0242× |
| 5 | 115.67 | 112.30 | 111.62 | 113.95 | 1.0254× |

### Nano NVFP4

Artifact `45c5d5ba677f0f5fde0f9cb825bf62ba015015fccddc61aabd12d3a155ad3f18`.

Five blocks, `greedy_ok=false`, `cache_n_violations=0`.
All five required cells were faster, with zero failing cells.

| Cell | llmp | vLLM | Ratio | 95% CI | Lower bound | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `prefill_8k` | 10840.77 | 9256.18 | 1.1711× | [1.1579, 1.1844] | 1.1610 | faster |
| `decode_8k` | 71.04 | 60.65 | 1.1662× | [1.0748, 1.2654] | 1.0954 | faster |
| `c1_decode` | 79.56 | 60.69 | 1.2982× | [1.1840, 1.4236] | 1.2096 | faster |
| `c2_decode` | 113.71 | 108.81 | 1.0448× | [1.0169, 1.0735] | 1.0233 | faster |
| `c4_decode` | 164.65 | 162.35 | 1.0142× | [1.0032, 1.0252] | 1.0058 | faster |
| `c1_wall_tok_s` | 71.65 | 57.20 | 1.2437× | [1.1482, 1.3472] | 1.1697 | faster |
| `c2_wall_tok_s` | 101.78 | 100.41 | 1.0135× | [0.9890, 1.0386] | 0.9946 | parity |
| `c4_wall_tok_s` | 143.04 | 143.56 | 0.9964× | [0.9914, 1.0013] | 0.9926 | parity |

C4 decode by block in execution order (tokens/s). Only the first arm of blocks 2–5 reuses a warm llmp server.

| Block | llmp | vLLM | vLLM | llmp | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 164.59 | 165.22 | 162.73 | 164.04 | 1.0021× |
| 2 | 164.14 | 161.23 | 161.79 | 163.95 | 1.0157× |
| 3 | 166.47 | 161.01 | 162.55 | 162.72 | 1.0173× |
| 4 | 164.19 | 165.83 | 161.85 | 166.75 | 1.0100× |
| 5 | 162.19 | 161.15 | 160.13 | 167.46 | 1.0259× |

Both NVFP4 differences outside the near-tie band involved request 0.
`b1_llmp_4 c1` first differed at position 11 (solo margin 0.5452 nat)
and `b2_llmp_1 c4` at position 88 (0.7215 nat). The A4 position-1
difference did not recur in those checks. The same threshold flagged
10 of 30 vLLM arm/cell comparisons against its own solo responses.
These are within-engine checks. They do not compare output to independent
truth. The original goal of a clean NVFP4 greedy diagnostic remains unmet.

### Nano BF16 sanity check

`a5-joined-sanity` ran one swap block after rebuilding with updated
approval comments. Runtime SHA-256
`1eaf1b537c27efb5ecf9974f2e54265167d798c613bac12ecbc0e4f77a33bd09`.

Artifact `e7c1a3f10bf948dee589139a042c6ecb4059175c499a0448b7e2f54f076e01c5`.

`greedy_ok=true`, `cache_n_violations=0`.

`prefill_8k` 1.2313×, `decode_8k` 1.1831×, `c1_decode` 1.2212×, `c2_decode` 1.0094×, `c4_decode` 1.0465×, `c1_wall_tok_s` 1.1606×, `c2_wall_tok_s` 0.9730×, `c4_wall_tok_s` 1.0311×.

One block cannot estimate uncertainty. The prior A4 qualification stands.

## Checks and admission

Spark `a5-approval2` ran the following suites in full.

| Suite | Passed | Skipped |
| --- | ---: | ---: |
| `model_settings_test` | 48 | 0 |
| `decoding_test` | 116 | 0 |
| `approvals_test` | 7 | 0 |
| `engine_llm_test` | 120 | 0 |
| `adaptive_wave_mode_test` | 30 | 0 |

Six `ggml_lower_qwen38_test` cases matching `*Declared*:*Nvfp4*` also passed.
Spark `a5-joined-gpu` ran the following GPU checks.

| Suite | Passed | Skipped |
| --- | ---: | ---: |
| `decode_selected_products_test` (full) | 38 | 1 |
| `decode_gpu_test` (`*Nvfp4*:*Staged*`) | 39 | 1 |
| `concurrent_serving_gpu_test` (`*Prewarm*`) | 1 | 0 |

Both skips require BF16 MMA without hardware FP4. GB10 has hardware FP4.
The workstation checks covered clang-format-21 on changed code,
`llmp_boundaries.py`, `llmp_headers.py` and `git diff --check`.

On spark, `llmp-runtime settings --json` with only an artifact ID in each
model section resolved the three Nano artifacts and Cascade BF16
(`882f1e1e1faf6d53dbeeefc953e2d515b8986f9427567e168dd1262142b86a8b`)
to a derived 16,384-token context and four slots. All four had empty
warnings and ignored settings.
