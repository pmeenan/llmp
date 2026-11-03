<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen2 concurrent batching

## Bounded screen protocol (2026-10-30, before measurement)

Use spark-b, one exclusive installed spark-job per batch. Compare the current
single-owner baseline with the candidate using the same production runtime,
source, artifact, context 8,192, four slots and prompt chunk 4,096. Measure FP16
GGUF and EXL3 4.0/4.5 separately. `native_screen.py` reuses `speed_gate.py`'s
streamed chat client, unique prompt construction, process lifecycle and metrics:
2,048-character corpus passages, greedy 64-token replies, C1/C2/C4, one excluded
warm-up pass then two measured passes. Preserve incomplete outputs and failures.
This short D-085 screen is not the M3.6 matched 1% migration gate. A regression
larger than approximately 10% warrants investigation before adoption.

The same-format comparators are the installed pinned llama.cpp v0.6.0 image
for the identical FP16 GGUF and ExLlamaV3's installed audited reference for
both exact EXL3 checkpoints. Keep each comparator's normal batching enabled,
F16 KV, explicit four-request capacity, and the same prompts/output bound.
Report resident Generator API and streamed HTTP boundaries separately. Do not
silently replace an unsupported comparator with the native baseline.

Correctness uses the shared dense-decoder integration with distinct ragged
histories, independent solo greedy controls, actual joined execution counters,
finite complete vocabulary rows, complete per-owner state spill/restore, and
continuation. The existing historical trajectory/state oracles remain separate
controls; replace a digest only after a validated numerical change is observed.

The initial 64-token screen produced an early stop at 58 tokens for one EXL3
4.0 C1 reply and at 62 for one FP16 C4 reply. Those rows remain diagnostics.
Before comparator measurement, the matched workload was shortened to **32 output
tokens for every arm**, with all other inputs and repeat counts unchanged, so
completion counts can be matched without changing either engine's stopping rules.


## Numerical adoption control (declared before held-out scoring)

The first speed-gate quality passage is diagnostic. The adoption check uses
an untouched 4,000-character passage at index 100004 of the same pinned corpus,
instead of the diagnostic's 100003. For each exact FP16/EXL3 format, score
identical fixed text with the unchanged tokenizer on the single-owner baseline
and current runtime. Before reading these held-out outputs, require aligned
targets/counts, finite
losses, candidate mean NLL no more than **0.01 nats above** the baseline
(about 1% perplexity), paired mean absolute target loss at most **0.05 nats**,
and maximum absolute target loss at most **0.5 nats**. These are bounded
engineering acceptance limits, not estimates of statistical significance or a
new general quality claim. Historical full-model EXL3 observations already show
small nonzero reduction/plan variation; this check bounds the user-visible
likelihood change while unchanged exact legacy diagnostics retain their own
historical recipe. All four current G/O checkpoint/spill profiles must still
match their uninterrupted current-policy reference before new digests are used.

## Outcome

Qwen2 now uses the shared dense-decoder policy: up to 16 decode rows,
`vector_rows 16`, `dense_pair`, solo prompt chunks, and ordinary capture/lookahead.
There is no single-owner production exception. The three source-specific
approvals now qualify four owners within their existing 8,192-token envelope.
This is bounded batching qualification, not full-context quality or competitive
speed across every Qwen2 model. The policy is selected at runtime, outside the
stored spec, so no artifact regeneration is required.

Native Spark builds and the final focused run pass **38 inner cases in 28 CTest
entries**: 11 dense serving cases, 20 EXL3 model cases, five EXL3 input controls,
and two admission controls. Nine dense cases cover FP16, EXL3 4.0 and EXL3 4.5
at C1/C2/C4. They use distinct 7/8/9/10-token histories, compare each owner's
four greedy tokens with its solo control, verify actual joined step counts,
check finite complete heads and bit-identical per-owner spill/restore, then
continue without recomputing history. An earlier FP16-only run passed its ten
CTest entries, including unchanged frozen bridge/state/corpus checks. No skips.

The two EXL3 `MatchesSealedLegacy` diagnostics explicitly request their historical
recipe. All current corpus, lifecycle, kept-state, reload and serving tests use
the shared dense policy. Twelve measured EXL3 row/state digests changed; each of
the four G/O lifecycle profiles repeated twice with identical new digests and
all uninterrupted/checkpoint/spill invariants passing. The final test run asserts
these new pins. FP16's frozen pins did not change.

The held-out likelihood comparison passes the declared limits (802 targets per
format, equal returned token strings at every scored position, finite losses).
The HTTP log-probability output exposes token strings, not numeric token IDs;
the observed alignment is the identical input and unchanged tokenizer plus
those equal strings/positions. This checks a numerical
policy change against the same-format accepted baseline, whose original-model
comparisons remain the historical anchors; it is not a new broad quality gate.

| Format | Baseline mean NLL | Candidate mean NLL | Paired mean absolute loss change | Largest absolute loss change |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 4.69986331 | 4.69969443 | 0.01318548 | 0.06815788 |
| EXL3 4.0 | 4.67909793 | 4.67927760 | 0.00482699 | 0.04913576 |
| EXL3 4.5 | 4.69403624 | 4.69377370 | 0.00464640 | 0.03863995 |

## Performance and remaining gaps

The tables below report the two-repeat means; raw per-run JSON and receipt hashes remain outside Git.
All measured arms below complete exactly 32 tokens per request; each format/arm
has 14 measured requests plus seven excluded warm-up requests. Native reports
zero cached prompt tokens. Its overlap-window decode rate is the existing
speed-gate estimate from streamed text lengths, not a direct CUDA timing or
an exact count of tokens in each stream chunk. Wall throughput counts actual
completion tokens over first submission to last terminal event.

| Format | C | Baseline decode tok/s | Candidate decode tok/s | Baseline wall tok/s | Candidate wall tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 1 | 213.3 | 212.8 | 149.3 | 160.2 |
| FP16 | 2 | 212.2 | 361.7 | 153.9 | 218.0 |
| FP16 | 4 | 225.2 | 714.0 | 157.0 | 288.0 |
| EXL3 4.0 | 1 | 275.0 | 274.1 | 102.3 | 108.7 |
| EXL3 4.0 | 2 | 273.0 | 481.7 | 100.6 | 121.6 |
| EXL3 4.0 | 4 | 284.7 | 889.0 | 102.8 | 134.4 |
| EXL3 4.5 | 1 | 264.5 | 266.4 | 99.2 | 103.4 |
| EXL3 4.5 | 2 | 265.7 | 464.0 | 98.8 | 117.7 |
| EXL3 4.5 | 4 | 271.6 | 631.7 | 98.9 | 126.6 |

The unchanged-format comparator screen remains a gap, despite the batching gain:

| Format / comparator boundary | C1 wall tok/s | C2 wall tok/s | C4 wall tok/s |
| --- | ---: | ---: | ---: |
| FP16 native, streamed HTTP | 160.2 | 218.0 | 288.0 |
| FP16 llama.cpp, streamed HTTP | 156.4 | 256.4 | 372.7 |
| EXL3 4.0 native, streamed HTTP | 108.7 | 121.6 | 134.4 |
| EXL3 4.0 ExLlamaV3, resident-ID Generator API | 157.4 | 413.7 | 634.6 |
| EXL3 4.5 native, streamed HTTP | 103.4 | 117.7 | 126.6 |
| EXL3 4.5 ExLlamaV3, resident-ID Generator API | 152.6 | 394.0 | 613.9 |

FP16's C2/C4 wall throughput remains 15.0%/22.7% below llama.cpp. Its estimated
steady decode rates exceed llama.cpp's 184.8/318.1/537.0 tok/s, but its time to
the cohort's last first output is longer: 0.053/0.125/0.263 s versus
0.037/0.054/0.109 s. This small screen identifies a prompt/serving gap without
attributing it to one operation.

The EXL3 comparison has deliberately different boundaries: native includes HTTP,
chat rendering, tokenization and output encoding; ExLlama begins with token IDs
already prepared and times enqueue through completion. Thus the difference is
not a matched pure-kernel or complete-service speed ratio. Both consume the same
chat prompts/tokenizer and exact prompt lengths (436–689 tokens in the measured
passes), with the same F16 cache and output bound. ExLlama's C1 observations
include a substantial first-shape delay; two repeats do not establish a stable
latency distribution. The observed resident API results are substantially faster
at C2/C4; EXL3 end-to-end competitiveness remains open and this slice does not
retune prefill or EXL3 kernels.

The reference's default partial-prefix reuse skipped the common 26-token chat
header even with unique `Request N` content. Those initial measurements are
excluded. The reported **diagnostic no-prefix-reuse policy** replaces only
`exllamav3_ext.count_match_tensor` with a function returning zero. Full-page
matching remains stock; every request asserts `cached_tokens == 0`, so neither
full nor partial prefix reuse receives timing credit. Kernel/tuning selection
and Generator batching are unchanged. This is a disclosed harness control,
not a claim about the stock reference configuration. llama.cpp receives
`cache_prompt=false`, and its recorded cached-token telemetry is zero.

## Provenance and reproduction

Host `spark-b` (`spark-56f5`), NVIDIA GB10, driver 580.178.04, native SDK
`aarch64-8486b6bf58a61039`. The local source base is
`53cdafb3faf1927cb092e27fd047ec922f4f2d88`; the remote Git label is stale and is
not used as source identity. SHA-256 manifests cover 842 runtime, CMake,
toolchain and third-party lock/patch files:

| Arm | Source manifest SHA-256 | Runtime SHA-256 |
| --- | --- | --- |
| Current-base single-owner baseline | `2fe6edf06c0ece41453ae90c2a97b2214c1190f7f3bb955d65a6a131f2b3277b` | `100bbd2ecf7e3e9fc7aad445b1ebd2df234931b163baec5b6f97433ab68fcce1` |
| Measured batched candidate | `e2464b112814a80e11305b078f9ae7884220b7de8f599dd5df097ac25462f673` | `b9f0eb5f398109cc547f1236c05297799a6a7cb08db029b10fd153742926cb2a` |
| Final four-owner approvals | `cfbc5bf67bbd77dfc58907cd8c43392b584071a4fff5eb290789425a669933ef` | `116177ccebf022deb506aceb69fadeba8c90e210ae5fecfeedfb63ac9b64f7b2` |

Only the approval's default owner count separates the final runtime from the
measured candidate; all timing configurations explicitly request four slots.
Held-out quality and final controls use the final runtime/source. The baseline
binary stays beside the build's other runtime binaries so relative CUDA library
search paths remain valid. Earlier scratch-location attempts failed the runtime's
cuBLAS version check before serving and contribute no timings.

Artifacts are the existing published FP16 `864ec30cff9fbb81080e9011f276612d6091d4f10ab42b045affab85e7aa2ff8`,
EXL3 4.0 `e931b03cbb89e98cb913ee86d05a72cb32df638e46c5de17cdb485ab7e69cb2e`,
and EXL3 4.5 `d772b542199ce99a73dd2162fa68de0103da329ff15e830136e00197dbb68e48`.
Source checkpoint pins and unchanged exact payloads are documented in
[model support](../../model-support.md#m2-fixtures-served-on-the-shared-engine)
and the [EXL3 sampling refresh](../m35-generic-import/exl3-sampling-refresh.md).

llama.cpp v0.6.0/b11429 is the installed image
`sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db`,
source `d81235049384534c167caea52b85a694f6103d14`, exact same FP16 GGUF,
four slots with 8,192 context each, batch/ubatch 4,096 and flash attention.
The EXL3 reference reuses the audited installed image
`sha256:5d405cce512e8bb8c9886501fbec2b4323565a691f6d838b76a076cd5d787537`,
source pin `6b84a21b6f1e5da3f291b9e1019061f0de788279` with its existing ARM patch,
and the existing extension SHA-256
`7c9d383f8671fb7c8b6ed224ef289f78c7dcab31fe82e11178e3719bc9847492`.
The inspected `generator/job.py` SHA-256 is
`4564b54b589fa045c9452f4e5e39cb304a090e06714f6f0d2428cbb261eab04b`;
`generator/generator.py` is
`5d9e5741fb297513118fe03830a715713eb334d728c7cdcc8c0839b29dc91de7`.
No source or extension rebuild or new tuning pin is part of the accepted runs.

Run `native_screen.py run` with the ordinary speed-gate arguments and per-format
configuration; `quality --heldout` selects the declared passage. Run
`llama_screen.py` with the pinned GGUF and corpus; it checks HTTP health before
measurement and positively retires its container. `exl3_screen.py` runs inside
the pinned image with the existing source and precompiled extension on PYTHONPATH,
the exact checkpoint and corpus mounted read-only, and writable external output.
It uses four Torch threads, four Generator slots, 32,768 total cache tokens and
4,096 prompt chunk rows. All model work uses installed exclusive `spark-job`.

Raw receipts remain outside Git under `spark-b:~/scratch/m35-u7e/`; accepted
performance records are native block4, `llama32-ready`, and
`exl3-reference{40,45}-fresh2`. The job records are `u7e-native32-matched`,
`u7e-llama32-ready`, `u7e-exl3-fresh2`, `u7e-heldout`, `u7e-repin`, and
`u7e-final-pass`. Every accepted job completed positively; final `spark-job busy`
reported no running/waiting jobs and no GPU compute process. Initial filter,
readiness, binary-location and cache-control failures are retained as failed
attempts, not counted as evidence.

## Remaining single-owner mapping exceptions

Gemma 4 dense and MoE mappings retain single-owner fallback outside their
qualified context/slot envelopes (4,096/two and 8,192/four). Their prompt chunks
remain 256 and 1,024 respectively, reflecting the matched original recipe and
its numerical/shape evidence. Wider multi-owner configurations remain
unqualified; this Qwen2 change does not establish them. The separate
`owner_padded_reads` disable is a measured performance exception: padding unequal
four-owner Gemma 26B-A4B caches regressed decode time by 4.715%, as documented in
`src/spec/mappings/gemma4.cc` and the
[bounded-owner evidence](../gemma4-bounded-owner-roots/README.md). That padding
exception is not itself the reason to serialize owners outside the envelope.
