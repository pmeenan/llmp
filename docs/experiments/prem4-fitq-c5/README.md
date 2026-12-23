<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream C, C5 — FITQ on GB10

## Protocol set before measurement

Compare the uncommitted C5 tree to `60003a228` on `spark-b`, with the same
SDK and narrow Spark build. Use the [C4](../prem4-fitq-c4/README.md) artifacts.
Report first-use and warm prefill separately. Use independent fresh chat
turns, no reused tokens, and force the requested decode length even at EOS.
Count tokens after the first token for decode. Compare each phase separately
with three ABBA blocks and `tools/parity_gate.py --equiv-bound 0.01`.
The initial Q8_0 screen uses llama-bench on the same device. Its synthetic
token workload differs from chat. The matched peer run below uses the
same input token IDs as the runtime. Neither the C4 comparison nor a
peer win alone qualifies a model against the fastest applicable reference.

Keep C4's cross-quant quality bounds on each Qwen4 checkpoint against the
same Q8_0 logit dump. Require all 1,022 targets, at most 15% PPL increase,
mean KLD at most 0.5 nats and top-1 agreement at least 0.75. For Qwen3.8
use all 3,557 teacher-forced targets of the independent
[Mia NVFP4 vLLM capture](../fast-swap/reference-qwen3.8-nvfp4-vllm-ppl.json).
Use the same PPL and top-1 bounds. That capture stores only top-1 and
target log probabilities, so it cannot support a top-20 KLD comparison.

## Build and storage observations

- The unmodified `c5-base` build and `c5-build` used the Spark-native
  RelWithDebInfo preset with SDK `aarch64-deb566c1b3e8c436` (NVCC 13.5)
  and `LLMP_CUDA_ARCHITECTURES=121`. This narrows the build only. Dispatch
  uses the existing feature mask and operand properties.
- In `c5-stage`, staging and verification took 933.59 s on `spark-b`
  for `karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2@2fbd974856d55cfc55bb94e1c61b958dbca27b9a`.
  The model file alone was 106,746,578,432 bytes. This exceeds C4's
  900 s window even before local import.
- `cuobjdump -res-usage` on the defining MoE object in `c5-build` gave
  the following counts. C4's report quoted 101 registers for the single
  projection. The rebuilt baseline below used 100. A workstation PTX
  inspection showed lane-indexed four-word phase tables in local memory.
  The baseline ptxas report showed zero spill loads and stores, so stack
  bytes alone were insufficient evidence of a register spill.

| A8 decode kernel | Registers before → after | Stack bytes before → after | Threads at BN 128 |
| --- | ---: | ---: | ---: |
| Gate/up GLU | 128 → 64 | 16 → 0 | 512 |
| Single projection | 100 → 80 | 16 → 0 | 256 |

The decode grid assigns one CTA per pair and column tile, resolving repeated
or empty expert groups with a device-side binary search. A single-token down
projection can now take this path even when each routed lane owns its own
input row. Register counts describe resource limits only. They do not measure
achieved occupancy.

## Kernel changes and first profile

A warp stages two adjacent trellis K16 tiles together. It decodes both K
halves of the INT8 MMA fragment between two warp barriers. Plain8 reads the
fragment directly into registers. The dense path retains BM64 above 32
rows. A8 grouped projection and fused GLU reuse B across up to 32 pairs,
with independent CTAs for additional slices along the routed rows. A
strided loop handles routing skew without reading counts back on the host.
Mixed A16 groups keep their 16-row implementation. The shared epilogues
start on a 16-byte boundary and have eight floats of padding between rows
to change the bank mapping. No bank-conflict counter was collected.

The `c5-profile` exclusive job used Nsight Systems with CUDA tracing,
node-level CUDA graph tracing, no sampling or context switches, and SQLite
export. The process ran 463, 463, 2,048 and 8,192 fresh prompt tokens and
four decode steps per turn. These are exploratory results before the
plain8 follow-up. Summed kernel durations in ms from the warm turns follow.
Gate/up is a single stacked projection in FITQ 1.0 and a fused GLU in 2.0.
Preparation includes both MoE projections. Values show C4 → C5.

| Model | Prompt | Gate/up | Down | Dense MMA | MoE prepare | Prefill tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FITQ 1.0 | 463 | 116.3 → 76.8 | 63.1 → 41.7 | 75.4 → 48.1 | 12.1 → 12.1 | 1412.8 → 1928.0 |
| | 2048 | 422.9 → 221.6 | 224.3 → 132.6 | 287.6 → 211.1 | 56.0 → 56.1 | 1543.8 → 2129.9 |
| | 8192 | 1826.0 → 793.7 | 885.4 → 492.5 | 1223.9 → 932.6 | 307.9 → 283.9 | 1539.2 → 2264.2 |
| FITQ 2.0 | 463 | 163.9 → 111.9 | 60.4 → 38.7 | 97.4 → 65.1 | 15.4 → 15.3 | 1173.6 → 1605.3 |
| | 2048 | 606.1 → 313.6 | 213.1 → 126.3 | 369.4 → 267.4 | 73.6 → 73.0 | 1288.8 → 1851.5 |
| | 8192 | 2674.2 → 1060.9 | 811.9 → 471.4 | 1518.3 → 1124.2 | 402.4 → 384.6 | 1268.0 → 1999.4 |

The 8K traces had different chunking. C4 ran one 8192-row chunk and C5
ran two 4096-row chunks, visible in the dense grid heights of 128 and 64.
For the ABBA runs we set `prefill_chunk = 4096` explicitly on both arms.
The first 463-token turn gave 779.9 → 974.4 and 811.9 → 992.7 tok/s.
In the first FITQ 1.0 C5 turn, the trace had a 61.7 ms gap before a
non-FITQ matrix kernel and 23 CUDA library loads totaling 38.1 ms between
the first input conversion and decode. These intervals can overlap.

At warm 463, gate/up and down decode times per step fell from 3.48 and
1.64 ms to 2.87 and 1.24 ms for FITQ 1.0, and from 4.17 and 1.75 ms
to 3.25 and 1.26 ms for FITQ 2.0. Dense GEMV still accounted for 7.56
and 7.97 ms per step. Per-pair preparation was largely unchanged. The
remaining costs rule out a claim of bandwidth saturation.

The first synthetic operator sweep showed two losses. Plain8 decode GLU
went from 34.53 to 40.38 µs and plain8 projection at 463 rows from
2583.36 to 2687.50 µs. The follow-up uses eight lanes per row for plain8
decode and a single MMA tile for up to 16 plain8 pairs.

## Import

`c5-import` ran as a shared job with a 3600 s timeout. Local
`llmp import` with `--metadata-mib 16384` took 379.461 s. It published
`46646c9ed42b4de5a748fad34a613200b674accb5928fec27eec0b06044960c8`
to `~/llmp-c3-store`. The text mapping excluded visual and MTP weights.
The imported expert arrays use T3, T3.5 and T4. Inspection of all five
target artifact indexes found no plain8 expert arrays. The four Qwen4
checkpoints use T3 through T5 or FQ2.5 through FQ4.5.

## Operator measurements

`c5-sectortime` measured the final kernels from `c5-sectorbuild` with CUDA events.
The two decode kernels still used 64 and 80 registers with zero stack.
The synthetic operands have K=2048, rot_out=128, whole-row A8 with
rot_in=2048 for T and plain8, and A8 blocks of 128 with rot_in=128 for
FQ. Dense uses N=8192 and 463 rows. MoE uses N=512 with eight selections
per token, balanced over eight experts for decode or 256 for prefill.
Each sample includes preparation, projection and the output epilogue.
Each of three blocks ran C4, the intermediate
`c5-build2` kernels, final C5, final C5, intermediate and C4. Each arm
had three warmups and 200 timed calls for decode,
12 for prefill. Times are medians of six samples
in microseconds, C4 → C5, with C4 time divided by C5 time in parentheses.
These synthetic timings isolate operations and do not measure quality.

| Code | Dense projection |
| --- | ---: |
| T4 | 808.17 → 490.57 (1.647×) |
| T6 | 858.94 → 529.13 (1.623×) |
| FQ4 | 864.70 → 569.73 (1.518×) |
| FQ6 | 927.20 → 645.98 (1.435×) |
| Plain8 | 722.41 → 556.09 (1.299×) |

| Code | Tokens | Grouped projection | Gate/up GLU |
| --- | ---: | ---: | ---: |
| T4 | 1 | 57.39 → 30.76 (1.866×) | 78.07 → 42.48 (1.838×) |
| T4 | 463 | 1243.14 → 1139.50 (1.091×) | 2884.63 → 2307.20 (1.250×) |
| T4 | 2048 | 4889.14 → 3314.49 (1.475×) | 11433.03 → 6913.35 (1.654×) |
| FQ4 | 1 | 54.74 → 28.68 (1.909×) | 74.52 → 33.92 (2.197×) |
| FQ4 | 463 | 1276.96 → 1052.82 (1.213×) | 2801.55 → 2127.25 (1.317×) |
| FQ4 | 2048 | 4780.60 → 3072.45 (1.556×) | 10895.75 → 6263.83 (1.739×) |
| Plain8 | 1 | 47.70 → 22.14 (2.154×) | 52.03 → 47.48 (1.096×) |
| Plain8 | 463 | 2560.27 → 2509.74 (1.020×) | 6784.41 → 4732.86 (1.433×) |
| Plain8 | 2048 | 10826.98 → 5421.55 (1.997×) | 29312.74 → 10912.20 (2.686×) |

The intermediate `c5-build2` regressed on plain8 grouped projection at
463 tokens, 2588.86 → 3010.43 µs in `c5-abba`. Two follow-ups compared
each variant with C4 and the intermediate C5 in three six-arm blocks
(C4, C5, variant, variant, C5, C4). Routing short whole-row groups to DP4A (`c5-shorttime`) measured
2568.42, 2605.63 and 3256.85 µs, respectively. Unrolling the plain8 K loop
fourfold (`c5-q38fixed`) gave 2545.21, 2656.21 and 2767.92 µs. Both
variants were rejected.

The `c5-coalescedtime` probe used eight lanes to fetch 32 contiguous
bytes per plain8 weight row. One word exchanged between partner lanes
supplies both K halves of the MMA fragment. The 463-token grouped
projection took 2581.38, 2654.38 and 2540.63 µs in that order. The final
shared loader applies this to both dense and grouped MMA. In the table's
run the C4 range was 2544.01–2580.01 µs versus 2493.42–2529.88 µs for
C5, with six samples each. The intermediate median was 2596.75 µs.

## End-to-end protocol

For comparison with C4, the separate `c5-profile` llama-bench screen
used `-p 463,8192 -n 24,128 -r 3 -ngl 99 -fa 1`. The Q8_0 means were
1396.12 and 1485.44 tok/s for prefill and 51.48 and 51.18 tok/s for
standalone generation. The matched comparison below uses llama-server
from the same `llmp-llamacpp-reference:20261207` image, commit
`6606b17dd`, and `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9` Q8_0.

The prompt repeats “Summarize the history of computing in clear detail. ”
40 times and appends “word ” 7729 times for the long input. Feed the
runtime report's prompt IDs to llama-server on loopback with Flash
Attention on, all layers offloaded, one slot, context 9216,
`temperature=0`, `ignore_eos=true`, and `cache_prompt=false`. Each
arm generates 25 or 129 tokens. Divide 24 or 128 by seconds after the
first token, including for llama-server where `predicted_n` counts
that first token. The llmpalooza arms use `chat --fresh --ignore-stop`
with the same context and one slot. Check prompt IDs, token counts,
zero reuse and speculation mode on every turn.

Each block opens and closes with the Q8_0 peer running both lengths.
Between those runs, each model and length runs C4, C5, C5, C4 in
separate processes. Each process runs two fresh turns per length. The
second is the warm measurement. Summarize with geometric means and the
paired log-ratio 95% intervals from `tools/parity_gate.py`.

## Three interleaved blocks on spark-b

`c5-sectorabba` completed all 72 runtime processes and six peer processes
on the final build. Every 463-token turn had one chunk and every 8K turn
had two. Rates are tok/s,
with the two ratio columns showing C5 divided by each comparator. The
brackets give two-sided 95% confidence intervals. “Parity” uses D-142's
predeclared 1% equivalence test.

| Model | Cell | C4 | C5 | Q8_0 | C5 / C4 | C5 / Q8_0 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| fitq1 | pp463 | 1417.50 | 1948.94 | 1176.61 | 1.375 [1.334, 1.417] faster | 1.656 [1.629, 1.684] faster |
| fitq1 | tg24 | 48.91 | 52.63 | 49.86 | 1.076 [1.063, 1.090] faster | 1.056 [1.048, 1.063] faster |
| fitq1 | pp8192 | 1574.70 | 2328.79 | 1506.39 | 1.479 [1.433, 1.526] faster | 1.546 [1.544, 1.548] faster |
| fitq1 | tg128 | 47.18 | 50.71 | 49.04 | 1.075 [1.057, 1.093] faster | 1.034 [1.032, 1.036] faster |
| fitq2 | pp463 | 1168.96 | 1586.75 | 1176.61 | 1.357 [1.298, 1.420] faster | 1.349 [1.320, 1.378] faster |
| fitq2 | tg24 | 51.44 | 57.27 | 49.86 | 1.113 [1.085, 1.143] faster | 1.149 [1.145, 1.153] faster |
| fitq2 | pp8192 | 1298.05 | 2045.13 | 1506.39 | 1.576 [1.573, 1.578] faster | 1.358 [1.352, 1.363] faster |
| fitq2 | tg128 | 49.51 | 54.70 | 49.04 | 1.105 [1.087, 1.123] faster | 1.115 [1.111, 1.120] faster |
| fitq1-dflash2 | pp463 | 1401.18 | 1923.53 | 1176.61 | 1.373 [1.361, 1.385] faster | 1.635 [1.614, 1.656] faster |
| fitq1-dflash2 | tg24 | 136.04 | 156.47 | 49.86 | 1.150 [1.141, 1.160] faster | 3.138 [3.119, 3.158] faster |
| fitq1-dflash2 | pp8192 | 1578.21 | 2317.71 | 1506.39 | 1.469 [1.462, 1.475] faster | 1.539 [1.535, 1.542] faster |
| fitq1-dflash2 | tg128 | 50.80 | 61.56 | 49.04 | 1.212 [0.813, 1.806] unresolved | 1.255 [1.248, 1.263] faster |

Both non-speculative recipes passed all four warm cells against C4 and the
matched Q8_0 peer. DFlash2 warm tg128 against C4 was inconclusive. C4
ranged from 43.07 to 79.59 tok/s (85–231 drafted tokens), C5 from
61.40 to 61.67 tok/s (198 drafted each time). Aggregate warm draft
acceptance on C4 and C5 was 80.8% on both at 463 tokens, and 38.6% and
41.4% at 8192. A repeated prompt can elicit history drafts despite zero
prefix reuse. This limits generalization of the warm DFlash2 results.

The earlier `c5-abba` screen before the coalesced plain8 loader also
completed three blocks. Its warm pp463 / pp8192 / tg24 / tg128 rates were
1941.90 / 2326.47 / 53.01 / 51.08 for FITQ 1.0, 1588.34 / 2050.69 /
57.45 / 54.91 for FITQ 2.0 and 1921.77 / 2326.51 / 157.11 / 60.06 with
DFlash2. In that run DFlash2 tg24 against C4 was unresolved at 1.088×
[0.836, 1.415]. The two runs use different binaries and are kept separate.

### First turn in each fresh runtime process

First-use rates below include prefill setup in the runtime phase window.
They exclude activation before prefill, including weight page-in. No model
reached 1404 tok/s for first-use pp463. Each exceeded that target on
the warm turn. No comparison here establishes parity with the fastest
applicable reference across formats, so FITQ remains unqualified.

| Model | Cell | C4 | C5 | C5 / C4 |
| --- | --- | ---: | ---: | --- |
| fitq1 | pp463 | 807.96 | 947.89 | 1.173 [1.159, 1.188] faster |
| fitq1 | tg24 | 48.93 | 52.51 | 1.073 [1.050, 1.097] faster |
| fitq1 | pp8192 | 1521.98 | 2198.79 | 1.445 [1.405, 1.485] faster |
| fitq1 | tg128 | 47.16 | 50.66 | 1.074 [1.055, 1.093] faster |
| fitq2 | pp463 | 788.45 | 960.30 | 1.218 [1.190, 1.247] faster |
| fitq2 | tg24 | 51.46 | 57.37 | 1.115 [1.093, 1.137] faster |
| fitq2 | pp8192 | 1268.24 | 1962.87 | 1.548 [1.542, 1.553] faster |
| fitq2 | tg128 | 49.44 | 54.69 | 1.106 [1.090, 1.123] faster |
| fitq1-dflash2 | pp463 | 837.68 | 995.31 | 1.188 [1.169, 1.208] faster |
| fitq1-dflash2 | tg24 | 45.12 | 50.78 | 1.125 [1.123, 1.128] faster |
| fitq1-dflash2 | pp8192 | 1528.42 | 2197.55 | 1.438 [1.434, 1.442] faster |
| fitq1-dflash2 | tg128 | 48.47 | 48.43 | 0.999 [0.934, 1.069] unresolved |

## Quality and Qwen3.8 investigation

`c5-tests2` compared fresh top-20 dumps from the runtime's completions
endpoint with the C4 Q8_0 reference on 1,022 positions for each artifact.
All four cross-quant comparisons passed the predeclared bounds. Both
`c5-finaltests` and `c5-sectortest2` reproduced the four result objects exactly.

| Alias | PPL | Δ PPL | Mean KLD (nats) | Top-1 agreement |
| --- | ---: | ---: | ---: | ---: |
| fitq1 | 23.60775 | −0.461% | 0.03785 | 0.86888 |
| fitq2 | 23.50581 | −0.891% | 0.02881 | 0.89726 |
| fitq2k35 | 23.59311 | −0.523% | 0.04214 | 0.87476 |
| fitq23bpw | 23.50106 | −0.911% | 0.05171 | 0.85029 |

The initial Qwen3.8 artifact above is incorrect. `c5-q38` loaded it,
but the answer to a question about the capital of France degenerated
into repeated backslashes. Both C5 and the unmodified C4 binary
(`c5-q38base`) produced PPL 944.1327 versus 14.6582 on all 3,557
vLLM targets, with 0.15322 top-1 agreement. Neither passed.

We compared source tensors directly with the Mia NVFP4 checkpoint at
`925d7be6c14c6c9442ef83e8f05b5a3c39304f69`. The first 100 input embedding
rows, first head row and first output rotation block of the layer-0
linear attention QKV, Z and output matrices all had cosine similarity
above 0.999. The repository's CPU `DecodeMatrixOriginal` applied to
packed gate/up pairs revealed an asymmetry. The first half matched
Mia's gate. The second half had alternating positive and negative
correlation across 64-row blocks. Undoing the declared 64-wide output
rotation and applying the 128-wide rotation from the file's global
metadata to the up half alone gave the following cosines against
Mia's independently dequantized experts.

| Layer | Expert | Gate 64 | Up 64 | Up 128 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.98865 | −0.00318 | 0.98864 |
| 1 | 1 | 0.98214 | 0.00059 | 0.98211 |
| 6 | 10 | 0.98283 | −0.00298 | 0.98286 |
| 12 | 0 | 0.98305 | 0.00063 | 0.98307 |
| 23 | 100 | 0.98333 | 0.00003 | 0.98334 |
| 30 | 0 | 0.98340 | 0.00347 | 0.98336 |
| 47 | 511 | 0.98978 | 0.00030 | 0.98982 |

The FITQ 1.0 reader recognizes this writer revision and TP2 rotation
metadata. It represents the two output-major halves as separate gate
and up projections, sharing input signs and slicing the existing code,
scale and output-sign extents without changing any payload values.
This uses the existing artifact format and architecture mapping.

Separate gate and up projections need at least 294,912 expert part slices.
The native artifact reader and writer now count those slices against a
separate 2^19 expanded-entry limit. The chunk count is checked after
packing. The conservative workspace estimate and on-disk byte limits
are unchanged. See [D-056](../../decisions.md).

The shared `c5-qfix` job rebuilt the importer and runtime and re-imported
the staged checkpoint with the same metadata budget and timeout in
442.207 s. The corrected content replaced the old artifact under the
same stable ID (D-138). The content digest is
`040f1877a754783ff7f225e286e6ecb84e7fb3c3c4b04f85066c63f64dbac988`.
The index has 576 expert arrays of 512 slices each, 1,468 resources,
24,629 groups and 53,211 chunks.

The exclusive `c5-q38fixed` job checked this digest before loading. The
fresh chat turn answered “The capital of France is Paris.” It used 65
prompt tokens, zero reused, and generated 39 tokens before stopping.
The observed first token took 9.043 s, including 7.984 s to page in
105.05 GB. Decode ran at 25.21 tok/s. This one smoke is not a speed gate.

The final `c5-sectortime` smoke also answered Paris, with a 9.033 s first
token and 24.86 tok/s decode. The two runs against the same capture produced
identical scores. The vLLM comparison **passed** on all 3,557 targets.
Candidate PPL was 14.23727 versus 14.65823 (−2.872%). Top-1 agreement was
0.81473. This is a cross-quant comparison on the captured text corpus.
The result does not cover the unused visual or MTP weights.

## Verification

The source and test file hashes matched the workstation on `spark-b`.
The named GB10 checks in `c5-finaltests` and `c5-sectortest2` each had 98
passes and one skip. The first `c5-sectortests` wrapper stopped at its
binary-exists check before the operator build finished. It ran no tests.

| Binary or filter | Passed | Skipped |
| --- | ---: | ---: |
| `fitq_gpu_test` | 10 | 0 |
| `fitq_e2e_test` | 5 | 0 |
| `decode_gpu_test --gtest_filter=*DeclarationsBindAndSelect*` | 1 | 0 |
| `decode_selected_rows_test` | 29 | 0 |
| `decode_selected_grouped_test` | 15 | 0 |
| `decode_selected_products_test` | 38 | 1 |

`Nvfp4SelectedDequantGemmScratchMatchesFusedPipe` requires BF16 MMA
without hardware FP4. GB10 has hardware FP4. The tests cover graph capture,
dense row invariance at zero tolerance and byte-for-byte single-row versus
grouped MoE for block sizes 0, 64 and 128 with trellis and plain8. They
also exercise empty groups, skewed routing, partial tiles and Split-K
launch estimates. The optional scale test now binds the real padded expert
pitch for the GGML path.

The Spark CPU checks in `c5-finalbuild` passed 124 cases across
`artifact_test`, `artifact_v1_test`, `import_writer_test` and the nine
non-NAS `fitq_format_test` cases. The workstation CPU preset passed
274 cases across those four suites including the two NAS cases,
`artifact_verify_test`, `import_hardening_test`, `import_adversarial_test`
and `import_test` excluding `ImportRealArchivesTest.*`. The dense E8M0
fixture now expects the declared `F8_E8M0` container type. The workstation
RTX 3080 Ti also passed the ten direct FITQ GPU tests.
`clang-format-21 --dry-run --Werror`, `tools/llmp_boundaries.py` (1,232 files),
`tools/llmp_headers.py` and `git diff --check` passed.

## Changed files

- [`CHANGELOG.md`](../../../CHANGELOG.md)
- [`docs/artifact-format.md`](../../../docs/artifact-format.md)
- [`docs/decisions.md`](../../../docs/decisions.md)
- [`src/artifact/artifact.cc`](../../../src/artifact/artifact.cc)
- [`src/artifact/artifact.h`](../../../src/artifact/artifact.h)
- [`src/import/readers/fitq.cc`](../../../src/import/readers/fitq.cc)
- [`src/import/writer.cc`](../../../src/import/writer.cc)
- [`src/kernels/decode/decode_fitq.h`](../../../src/kernels/decode/decode_fitq.h)
- [`src/kernels/decode/decode_fitq_math.cuh`](../../../src/kernels/decode/decode_fitq_math.cuh)
- [`src/kernels/decode/decode_fitq_mma.cu`](../../../src/kernels/decode/decode_fitq_mma.cu)
- [`src/kernels/decode/decode_fitq_moe.cu`](../../../src/kernels/decode/decode_fitq_moe.cu)
- [`src/kernels/decode/selected_grouped.cc`](../../../src/kernels/decode/selected_grouped.cc)
- [`src/kernels/decode/selected_products.cc`](../../../src/kernels/decode/selected_products.cc)
- [`tests/unit/artifact_v1_test.cc`](../../../tests/unit/artifact_v1_test.cc)
- [`tests/unit/decode_selected_rows_test.cc`](../../../tests/unit/decode_selected_rows_test.cc)
- [`tests/unit/fitq_e2e_test.cc`](../../../tests/unit/fitq_e2e_test.cc)
- [`tests/unit/fitq_format_test.cc`](../../../tests/unit/fitq_format_test.cc)
- [`tests/unit/fitq_gpu_test.cc`](../../../tests/unit/fitq_gpu_test.cc)
- [`docs/experiments/prem4-fitq-c5/README.md`](../../../docs/experiments/prem4-fitq-c5/README.md)
