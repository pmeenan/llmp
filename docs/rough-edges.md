<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rough edges — findings log

CUDA driver, DGX Spark platform, toolchain, and library bugs, quirks,
surprising limits, performance cliffs, and missing capabilities encountered
while building llmpalooza. Log the ones that burned real debugging time and will
bite again — this is a save-future-you log, not a compliance artifact.

**Before adding:** grep for the API/library involved to avoid duplicates.
**Before debugging weirdness:** check here first — it may be known.

A good entry says what environment it happened in (workstation or Spark,
driver, toolkit, compiler versions) and what was observed vs. expected;
include a reproduction when it's cheap to capture. Platform constraints that
were known from documentation before any code existed (Spark's
compatibility-mode-only GDS, no GPUDirect RDMA) are recorded in
[environment.md](environment.md) and D-004/D-034, not here; this log is for
what the documentation did not tell us.

Format:

```
## RE-NNN: Title  (YYYY-MM-DD, status: open | fixed-upstream | worked-around | wontfix)
Environment / Repro or measurement / Observed / Expected / Impact / Links
```

Newest first. RE-numbers are never reused.

## RE-163: FFmpeg 9.1 drops part of MP3 delay in the Xing header (2026-12-25, status: worked-around)

On workstation CPU with LAME 3.100, `MediaDecode.SpeechRoundTrip` decoded
12,529 samples from a 12,000-sample mono tone at 24 kHz. The encoder
spreads the initial skip across packets and the muxer reads only the
first. Passing the complete delay once restored the duration within one
sample. See [the upstream note](upstream/ffmpeg.md#mp3-xing-delay-at-mpeg-2-rates-91).

## RE-162: Universal CUDA payload split AArch64 relative tables from their targets (2026-12-25, status: worked-around)

On both Sparks with SDK `aarch64-deb566c1b3e8c436`, all nine
`ComponentStartupGpu` tests in the M4 `spark-native` build crashed in
fixture setup. GDB showed `DtypeOfEncoding` using `ldrsw` to read a
relative offset of `0x8c0294e0`, then loading from 4 GiB below the intended
address. Check `readelf -SW` on the executable and `readelf -rW` on
`encoding.cc.o`. The `R_AARCH64_PREL32` entries in `.rodata` referenced
`.data.rel.ro` across a `0x89160fe0`-byte `.nv_fatbin`. Linking succeeded
even though the consumer needed a signed 32-bit displacement.

For Linux AArch64 CUDA links, `cmake/cuda-fatbin.ld` puts the payload
before `.rodata`. Relinking the same objects with this layout passed all
nine tests on spark and retained the full CUDA architecture set.

## RE-161: A full prefill chunk can underestimate plan report storage (2026-12-24, status: fixed)

In [Wave 7E](experiments/m4-wave7-roofline.md#wave-7e-verification),
the two-Spark DSpark run refused a 19-token prompt after a successful
seven-token warmup. Both ranks lacked payment for the plan report.
The 256-row setup probe used fused shifted Sinkhorn, while short prefill
decomposed it. Setup now also probes the last short row count (32).
When a fusion has a lower crossover, check the decomposed side for peak
plan metadata as well as the largest chunk for activation space.

## RE-160: A cached Clang PCH can still refer to a removed Spark checkout (2026-12-24, status: worked-around)

On Spark with SDK `aarch64-deb566c1b3e8c436`, a fresh `spark-native`
build reused a components precompiled header referring to another checkout's
`build/spark-local/src/components/CMakeFiles/llmp_components.dir/cmake_pch.hxx.cxx`.
Clang reported a malformed or corrupted precompiled file because that tree
had been removed. Removing the affected build's generated `.pch` and
rebuilding with `CCACHE_DISABLE=1` succeeded. No source restoration or
shared cache purge was needed.

## RE-159: Deferring `cudaGraphExecDestroy` into `DirectStep`'s `active_meanwhile` sped up Llama 1B C4 but regressed Qwen2.5 C2/C4  (2026-12-19, status: fixed)

**Environment:** `spark-b` GB10, `spark-native` narrowed to sm_121; M6 P4f,
base `dbc192985`, `OverlapTiming.TimingOverlappedAgainstTimeSliced`.

**What was tried:** `ModelRunner::RebindPlansOf` moved dead
`Recorded`/`RoutedRecording` graphs into `retired_graphs_` (keeping
`retired_graph_bytes_` charged in `programs_.account()` until drained)
and destroyed them in `DirectStep`'s `active_meanwhile` (and before
`ReclaimCandidates`, `DropPlans`, `Release`) so `cudaGraphExecDestroy`
(32-72 calls, 10.7-21.6 ms/cell in GPU idle gaps) would overlap prefill.

**Observed:** ABBA `n = 12` (`m6-p4f-abba-sb`, `m6-p4f-abba-s2`):
Llama 1B C4 `time_sliced` gained (`1.012x [1.001, 1.024]`,
`1034.9 -> 1021.2 ms`, `a_ttft` `1.033x`), Gemma stayed at parity
(`1.000-1.005x`), but **Qwen2.5 FP16 + EXL3 regressed** in both arms
(`C=2 time_sliced` wall `0.989x [0.981, 0.997]`, `a_ttft` `0.963x`,
decode `0.989x`; `C=4` `+26-33 ms` wall, `+8-11 ms` `a_ttft`, decode
`0.985x`). Reverting the deferral and keeping only batched `SetAccess`
(`m6-p4f-iso`) removed the regression completely (`qwen2` C1/C2
`time_sliced` `1.010x`/`1.011x` `faster`, `overlapped` `1.004-1.005x`).

**Why & Fix (M6 P4g):** diagnostics showed `recl_p=0, recl_g=0` on all
three pairs (pointing away from `ChargeGraph` pressure); the suspected
cause is that draining all ~36 retired graphs in one synchronous burst
inside `active_meanwhile` overran Qwen2.5's short step. P4g drains
retired graphs one at a time only while `PagedNode::DirectStepPending()`
is true, offers retired graphs as `restore_seconds = 0` `kGraph` reclaim
candidates (read-only `ReclaimCandidates`), adds
`PlanCache::set_before_charge_refuse` to drain before any `ChargeGraph`
refusal, and combines this with lazy `RebindPlansOf` (`needs_rebind_`)
and `kSpinQueryInterval = 5 us`. Verified under the combined change on
GB10 ABBA `n = 12` (`m6-p4g-abba-b`, `m6-p4g-abba-s2`): Qwen2.5 C1/C2/C4
`1.011x`/`1.010x`/`1.026x` wall `faster` (`time_sliced`, `a_ttft`
`1.048x`/`1.138x` C2/C4) and `1.008x`/`1.008x`/`1.029x` (`overlapped`,
`a_ttft` `1.044x`/`1.164x` C2/C4), zero regressions; Gemma `a_ttft`
`1.084x–1.144x` `faster` at C2/C4. Links:
[concurrent-cohorts](experiments/concurrent-cohorts/README.md#spin-interval-lazy-rebindplansof-fence-gated-graph-destroy-and-warm-a_ttft-m6-p4g).

## RE-158: PipelinedServingGpu compared a run with one that reused its retained conversations  (2026-12-19, status: fixed)

**Environment:** `spark` GB10, `spark-native` narrowed to sm_121; main
`f9b16a389` and M6 P4e's tree alike.

**Observed:** `PipelinedServingGpu.PlainDecodePipelinesThroughTheCohortAsUnpipelined`
failed at C4 (C1 passed): requests 1 and 3 of the pipelined run diverged
from the unpipelined run within the first sentence (a near tie at a
story's opening).

**Why:** both runs sent the same four prompts to one server, and since R4
a finished request's conversation stays retained, so the second run's
prompts reused the first run's state and prefilled only their last rows:
another composition, not bit-exact. The test compared pipelining across
that difference.

**Fix:** each run starts a new server, and every request asserts it
reused nothing (`cached_tokens == 0`); the test passes (`m6-p4e-pipe2`).
An exact comparison holds only at a fixed composition (rule 11).

## RE-157: Overlapped lanes: a later model's lane, admitted at once, ran its activation before the first model's prompt  (2026-12-19, status: fixed)

**Environment:** `spark` GB10, `spark-native` narrowed to sm_121; M6 P4e,
base `f9b16a389`, `OverlapTiming.TimingOverlappedAgainstTimeSliced`.

**Observed:** with the cross-lane order keeping the oldest prompt first
(the first model's prompts before a later model's), the first model's
own TTFT was still later than time-slicing's on the Llama 1B + Gemma 26B
pair: 0.859x, 0.933x, 0.939x at C1/C2/C4 (`slower`), about 6 ms at C1.

**Why:** the route admits every queued request before the next unit, so
the later model's requests formed their lane at once, and a lane's
activation (a swap unit) runs first, before any prefill. Admission's own
host time (rendering) measured 0.8-2.3 ms a cell, so most of the loss was
that unit, run ahead of the first model's prompt.

**Fix:** `NodeBackend::Start` defers a request while another model's lane
has a prompt still to run (it would run after that prompt anyway), as
time-slicing defers it for the whole cohort; the route keeps it at the
queue's head, for at most the starvation bound in calibrated unit time,
a wait kept with the queued request (then it is admitted with that wait,
D-102). The first model's TTFT medians then matched time-slicing's
(35.1 against 35.6 ms at C1), though not every cell resolved at the 1%
bound (the experiment README). Tests that start both models' requests at
once now queue the later one (`ConcurrentServingGpu::Queue`).

## RE-156: The frozen 40O EXL3 profile scores the first target of a fresh eight-row chunk 0.0955 nats from ExLlamaV3  (2026-12-19, status: resolved — D-151)

Environment: `spark` (GB10), main `3760f43a` plus M6 fix batch 13, `spark-native` narrowed to sm_121;
`qwen2-exl3-4.0`/`-4.5` imported for the run (v1 `cc8cd682…`, `37ecc9d8…`).
With `corpus256.i32le` lost (RE-113), `ComponentRunnerExl3Gpu.Corpus256Scores*` were re-pinned to the
first 256 IDs of the committed ExLlamaV3 fixture and judged against its NLLs for those 255 targets, with
D2's bounds written before the run (paired mean |dNLL| <= 0.0056, max <= 0.5, |mean sum| <= 0.01; D2
registered them for 802 targets of the production path at 128-row chunks). Jobs `m6-fb13-exl3`,
`m6-fb13-diag`. 40G 0.00547, 45G 0.00531 and 45O 0.00518 pass; 40O fails at 0.00578. Its target 0
(one-token context, the first row of the first chunk, truth 14.053) is 0.0955 off; its other 254
targets average 0.00543. 40G, 45O and the production 128-row path are within 0.017 on that target.
Production at 128 rows on the same 255 targets is 0.00527. 40O at 8 rows and at 128 rows differ by
0.00574 per target. 40O is M3.6's frozen pinned selection (`FrozenCache::k40O`, `exl3.pinned.40o.*`),
not what serving selects. The bound stays: no post-hoc change. Whether D2's 802-target bound is the
right predeclared bound for a 255-target subset at another chunk size is the owner's call.

**M6 fix batch 14 (F76a): 40O's GEMV on `o_proj` and `down_proj` moves target 0; ExLlamaV3 runs the
same kernel there but moves it far less** (spark, main `f9b16a38`; jobs `m6-fb14-c256`, `-exl3c`,
`-exl3a`, `-exl3n`, `-diag`, `-diag2`, `-diag3`, `-diag4`). Per op at eight rows, by diagnostic hooks
not kept (one declining 40O's pinned GEMV by K, one letting chosen 40O tuning lookups read 40G's
record): 40O differs from 40G in 48 linears run as `exl3.pinned.40o.linear.gemv` (`o_proj` and
`down_proj`, 24 each: upstream's `exl3_gemv_kernel`, chosen by `UpstreamGemvConfig`, line for line
upstream's `exl3_gemv_cfg`, unchanged in 1.6.6 and 1.7.1) and in two GEMM tuning records at rows <= 8:
gate/up `mgemm` (`0x96c3d290271d3165`, shape 2 vs 40G's 3) and `lm_head` (`0x64e1ba5f4b668f41`, shape
1/256 threads vs 2/512). 40O also lacks 40G's rows <= 8 GEMM records for `o_proj`/q, k/v and
`down_proj`; declined, its pinned GEMV falls back to `exl3.device.linear.gemv` (the same kernel) on
`o_proj` and to `exl3.pinned.40g.linear.gemm` on `down_proj`. Target 0 (40G 14.0476, 40O 14.1488,
+0.101): `down_proj`'s GEMV +0.058 (40O against `o_proj` GEMV with 40G's `down_proj` GEMM, 14.0906);
`o_proj`'s GEMV +0.040 (14.0906 against 40G's GEMM records on both, 14.0502); the gate/up tile
+0.003 (14.0502 against 14.0476, which equals 40G on all 255 targets bit for bit); `lm_head`'s tile
nothing (bit-identical either way); q/k/v run as `exl3.device.sibling3_linear.mgemm` in both. An
earlier reading of this entry, "only the 48 GEMVs, `down_proj`'s +0.058, `o_proj` nothing", missed
that declining `o_proj`'s pinned GEMV kept the same kernel through the device fallback. The GEMV
accumulates its m16n8k16 MMAs in FP16, folded to FP32 every 2-4 k-tiles; target 0 is the first
token, Qwen2's massive-activation row, where FP16 partial sums lose the most. ExLlamaV3 runs that
kernel for the same linears: its `exl3_gemm` tries `exl3_gemv_try_launch` first for m <= 8, and on
GB10 `exl3_gemv_cfg` picks the narrow config for `o_proj` and `down_proj` (n / 32 = 28 blocks fit in
one co-resident wave); the fused <= 8-token MLP (`BC_GatedMLP::run_bszN`, 1.6.6) runs gate/up as
`exl3_mgemm` and `down_proj` through that same `exl3_gemm`. Its own per-target NLLs of the same 255
targets (`tools/reference/logits_exl3.py --chunk N` over the fixture's first 256 IDs, its paged
cache; `EXL3_GEMV=0` keeps its GEMM), target 0 against the fixture's 14.0532 and the paired mean
|dNLL| against the fixture:

| ExLlamaV3 | one pass | 1-row chunks | 1-row, no GEMV | 8-row chunks | 8-row, no GEMV | 128-row chunks |
| --- | --- | --- | --- | --- | --- | --- |
| 1.6.6 (`20261103`, the fixture's) | 14.0442, 0.00480 | **14.1421**, 0.00493 | 14.0581, 0.00437 | 14.0760, 0.00446 | 14.0544, 0.00424 | 14.0571, 0.00459 |
| 1.7.1 (`20261207`) | 14.0442, 0.00400 | 14.0726, 0.00467 | 14.0909, 0.00473 | 14.0720, 0.00464 | 14.0482, 0.00438 | 14.0525, 0.00443 |

Ours at eight rows: 40G 14.0476 (0.00547), 40O **14.1488** (0.00578; the other 254 targets 0.00543),
0.0066 from ExLlamaV3 1.6.6's own one-row GEMV value; without `o_proj`'s GEMV (40G's records for it)
40O would be 14.0502 (0.00558). The reference's own target 0 spans 14.044 to 14.142 (0.098 nats) over
its geometries, and its GEMV alone moves it +0.084 (1.6.6, one row). 4.5 bpw (14 GEMVs) moves little
in both. Not explained: at eight rows ExLlamaV3's GEMV moves target 0 only +0.022 (1.6.6: 14.0760
against 14.0544) and +0.024 (1.7.1: 14.0720 against 14.0482), though by its source it runs the same
kernel on the same `o_proj` and `down_proj` (its q, k, v path not traced), where ours moves
+0.098. Next step (F76a): dump one layer's `o_proj` and `down_proj` input and output rows
for the first eight-row chunk from both engines and diff them, with the GEMV's launch (mmode, config,
FP32 output, the Hadamard-rotated FP16 input) logged on each side; until then no change in 40O (it
runs upstream's kernel by upstream's rule), and the re-gate (for example 40O against ExLlamaV3 at its
own chunking) is the owner's.

**M6 fix batch 16 (F76a, D-151, 2026-12-19): resolved.** Under the owner's universal reference-spread
rule (D-151), quality/agreement thresholds are evaluated against the excess error beyond the
reference engine's own variance/spread interval across its applicable geometries. Re-measured
ExLlamaV3 1.6.6 (`llmp-exl3-reference:20261103`) on the 256 IDs across `c0-g1`, `c1-g1`, `c1-g0`,
`c8-g1`, `c8-g0`, `c128-g1` plus the committed primary fixture (`m6-fb16-exl3-spread4`): 4.0 bpw
target 0 spans `[14.044194, 14.142139]` (`0.097944` nats; env mean span `0.011237`), 4.5 bpw target
0 spans `[16.812538, 16.857187]` (`0.044650` nats; env mean span `0.010816`). Saved as
`tests/unit/data/exl3_reference/{40,45}-corpus256-spread.json` and wired via
`tests/support/reference_spread.h` (`SpreadExcess` / `EvaluateReferenceSpread`), keeping D2's
predeclared bounds (`0.01`, `0.0056`, `0.5`) unchanged and raw deltas recorded. On `spark`
(`m6-fb16-test-ab`): `Corpus256Scores40G` excess mean `0.000838` (raw `0.005470`), `45G` `0.000983`
(`0.005308`), `40O` `0.001070` (`0.005784`, max excess `0.013716` vs raw `0.095540`), `45O`
`0.000968` (`0.005183`): **4/4 pass**. The unexplained 8-row vs 1-row GEMV magnitude gap inside
ExLlamaV3 itself remains a minor diagnostic note, no longer blocking the gate.

## RE-155: A swap refused tens of MiB short with over 100 GiB of idle weights beside it  (2026-12-19, status: fixed)

**Environment:** `spark`/`spark-b` GB10, `spark-native` narrowed to sm_121; main `999a6d8fb` to
`3760f43a8`; defaults (partial eviction, retention on), context 16,384, 2 slots per model. M6 P5's
`tools/swap_ttft_bench.py`.

**Observed:** a swap answered `503` in about 0.04 s: "x to y: the incoming closure cannot fit without held
extents (N MiB short of a ~114,000 MiB budget; occupancy held 0.0, retained 0.0, idle 104,000-111,000,
pinned 3014.1 or 9639.7, loading 0.0, evicting 0.0 MiB)", N 6.4-66.0. Deterministic on `spark` with Gemma
4 31B NVFP4 (`d3d1b825…`) as A and Qwen3.8 NVFP4 (`3d39c092…`) as B, the second warm-up swap to B
(M6 P5's `m6-p5-ab-1`, every synchronous-arm server; again on main `3760f43a8`, `m6-re170-repro1`);
intermittent with the pair the other way round and with DeepSeek V4 Flash and Nemotron 3.5 Bolt on
`spark-b`. Each followed a turn on the outgoing model that built plans and graphs.

**Cause (logged round by round):** plans and graphs give the budget back only what their host charge
holds past the node's floor (`PagedNode::host_charged`; below the floor the start pays them outside the
budget), but the reclaim order offered every one at its full bytes. In the failing swap the first round
selected 1515 weight extents for the swap and took 5 plans and 3 graphs, of which two plans moved 18 MiB;
the plans' host total then sat 68 MiB below the floor (719 of 791 MB, charge 0), so the second round's
66 MiB went to 6 graphs (the cheapest to capture again), each took 0, and `MakeRoomForSwap`, with nothing
freed and no new weights selected, ended the room-making with 27 GiB (14,062 extents) of the outgoing
model's weights untried. The same mispricing destroyed plans and graphs for no room in swaps that
succeeded (about 60 of the outgoing model's in one swap of the repro, planned and captured again at its
return).

**Fix:** `memory::LimitPlansToCharge` (each reclaim round, after the victims tried before are out): in
reclaim order, plans and graphs are offered only up to the charge past the floor (a plan and its graphs
once, a graph after its plan no more than the plan, a shared program's bytes with its group's last
member); the rest are no candidates, and the one that crosses it counts what is left. Inside a plan's or
graph's own charge (`ChargeHost`, `PrepayHost`) the cap is the charge the counted and asking bytes would
need (`PagedNode::host_reclaimable`), the ask is the shortfall in whole extents, and a dropped plan or
graph is credited with what it takes off that charge, below the floor too (the same measure it was
offered by): capped at the current charge (0 near the floor), such a charge found nothing to displace and
was forced past the budget, or a graph's capture refused, beside plans it could have displaced
(`live_state_test` `AHostChargesReclaimMayTakePlansBelowTheFloor`, through `memory::RunReclaim`). A swap's
selection runs as `memory::RunDeferredReclaim`: weight victims deferred to the swap as before, and while
the taken and deferred victims do not cover the need (a 2 MiB charge granule) the next round, without the
victims tried, selects for the rest. Since the charge moves in whole extents, plans and graphs that
together cross no boundary give nothing however many are taken: once a round's plan and graph victims
gave nothing, later rounds (of every reclaim) offer none of them, so the rounds do not run out on them.
`memory_test` (`PlansAndGraphsAreOfferedOnlyUpToTheirChargePastTheFloor`,
`TheChargeCountsAPlanWithItsGraphOnce`, `AGraphCountsNoMoreThanItsPlanWithinTheCharge`,
`ASharedProgramCountsOnlyWithinTheCharge`, `ASwapsReclaimSelectsAgainWhenATakenVictimGaveLess`,
`ASwapsReclaimSelectsAgainWhileTheNeedIsNotCovered`,
`PlansAndGraphsThatGaveNothingAreNotOfferedAgain`); the repro shape on `spark` (`m6-re170-fixrepro`).
A refusal now comes only when held or pinned bytes, or what the
order may not take, leave no room. F51 (a warm-up Bolt to DeepSeek switch refused once, same message,
`evicting` not recorded then) is taken as the same cause: P5 reproduced that pair's refusals with
`evicting 0`; that pair (`spark-b`) was not run again with the fix.

## RE-154: GPU tests that time a race fail beside other processes' GPU work; GB10 device memory is outside the job's memory cgroup  (2026-12-19, status: fixed (two tests; spark-job admission, F77), open (two not reproduced))

**Environment:** `spark`/`spark-b` GB10, driver 580.196.07, `spark-native` narrowed to sm_121; M6 fix batch 12
(F72) on `c8093ebe1`. Load: another process's `ctest -LE 'models|timing' -j 8` (or `-L gpu -j 12`) in a
`--gpu-functional` job, with the case looped beside it.

**Observed and cause:**
- `GgmlPdlOrderTest.I16EarlyPrepareWaitsForProducedInputsAndWeights`'s positive control read no old bytes in
  85 of 1,018 runs (`m6-fb12-ctx`; never alone). The producer (`tests/support/pdl_slow_copy.cu`) spun a
  fixed 4M `clock64()` cycles (~2 ms) before writing, so the early reader had to run inside that window. GPU
  time-slicing between processes' contexts (no MPS) switches the producer out mid-spin, and `clock64()` counts
  on meanwhile: the window can close before the reader has launched. Fix: the positive controls' producer
  waits for the reader's arrival on a device word (bounded by ~1 s), so the control shows whether PDL let the
  reader start early, not whether it won a race: 0 failures in 1,018 runs (`m6-fb12-ctx2`).
- `ConcurrentServingGpu.APausedMemberBesideOverlappedLanesDoesNotReportConcurrent`: b reported no concurrency
  in 3 of 25 runs (`m6-fb12-f72b`). Its trace held one overlapped unit (b's 24 tokens ended right after the
  held member's and a's prefills), and a unit counts as concurrent only when the nested lane queued its step
  while the outer step's fence was still pending: under CPU load the host queues it late. The product report is
  truthful; b now decodes over many units ("Count to thirty.", 64 tokens): 40 of 40 under load (`m6-fb12-cs3`).
- GB10 device allocations are not charged to the allocating process's memory cgroup: 6 GiB of `cuMemAlloc`
  succeeded in a 2 GiB `--mem` scope (`m6-fb12-memcg`); a context charges ~61 MiB. So spark-job's `--mem`
  bounds a GPU job's host memory only, and many GPU tests at once can still exhaust the one memory.
  F77 (fix batch 14): R5b2e's merge check on `spark-b` (`m6-r5em-test`, shared, 20G) lost `KdaGpuTest` x2,
  `Qwen38FastTest` and `Qwen38MoeTest` to `cuDevicePrimaryCtxRetain: CUDA_ERROR_OUT_OF_MEMORY` beside
  another project's functional job that reserved the 48G default and peaked at 85G (`p2-final-func`'s
  recorded `job_peak`, GPU memory included); three builds (16-33G) were admitted after it against its
  48G. Fixed in spark-job: on a unified-memory host (nvidia-smi gives no `memory.total`) each running
  job's supervisor writes its measured own use (resident memory, at most the declaration where a
  memory scope holds the step, plus GPU memory, read afresh each step) to `usage.json`, and
  admission counts it at the larger of its declaration and that peak (workflow-reference.md, "Long
  runs on the Sparks"). A job still grows unchecked between admissions; nothing kills it.

**Not reproduced:** `GemmaNormGpu.UnpinnedWidthsAndCommonQkHeadsMatchReference` (P4d's shared set) and
`OpenDeviceExecution(0)` failing in `GgmlLowerDsv4Gpu` (two cases) and
`GgmlRoundedConsumerGpu.DeclaredCountsSelectOneFullMaskAcrossChangedCapture` (R3e3's shared set on spark-b,
within seconds of each other): no failure in 2,627 GemmaNorm and 1,521 of the others' runs beside the shared
set, the GPU set, and `DenseForkGpu` (including three memcg kills, the jobs that overlapped R3e3's failures).
Their assertions did not print the error; every `OpenDeviceExecution` assertion in the tests now names the
failing CUDA call and its error, so the next occurrence says which.

## RE-153: A budget padded to its occupancy no longer refuses state growth: plans and graphs give the room back  (2026-12-19, status: worked-around)

Environment: `DenseForkGpu.AForkedPeerContinuesExactlyAsItsSource`
(Qwen2.5 0.5B EXL3), `spark-b`, since F63 (`5a91fd682`; found by M6
R3e3, failing on `4f6f0e982` too).

Observed: R3e2b's "a restore refused for room moves back" case pins
`budget - occupancy` of staging and expects the forked source's
`PrepareRestore` refused for room; it succeeded. Since F63 the plans and
graphs charged inside the budget are candidates of the reclaim order a
state materialization runs (`ReclaimFor::kMaterialize`), so the self-fork's
growth took them back.

Expected / works: correct product behaviour; the test's pad was too
small. A test that needs a growth refused for room also pins what the
reclaim order would give back: pin 2 MiB pieces until `Pinned` refuses
one with `over_budget` (the branches it needs kept are in the request,
so their state is never a victim).

## RE-152: A slot's state reads refuse once another owner was selected alone; ctest runs whole gtest suites  (2026-12-19, status: worked-around)

Environment: GB10 models tests (`DenseForkGpu`, `Dsv4Engine*`), M6 R3e3.

Observed: `SlotLifecycle::CopyState` (the tests' `StateImage`,
`StateHash`) failed with "the <model> request slot N is not active" for a
branch read after `SelectRequestBranches` selected another owner alone,
though the same read had worked right after that branch's own request.
And `ctest -R 'Suite\.Case'` found no tests: `llmp_gpu_gtest` registers
one ctest test per gtest suite (`unit.<Suite>`, `--gtest_filter=Suite.*`).

Expected / works: read a branch's state with it selected (select it
alone, read, `EndRequestBranches`). To run single cases, run the test
binary with `--gtest_filter` and the ctest test's environment
(`ctest -N -V -R unit.<Suite>` prints it: `LLMP_TEST_SCRATCH`,
`LLMP_TEST_DATA`, `LLMP_TEST_SUITE_RUN=1`).

## RE-151: A modelled "cost alone" for overlapped lanes read the gain at 0.5x to 3.4x of the walls'; the policy built on it was dropped  (2026-12-18, status: wontfix)

**Environment:** `spark`/`spark-b` GB10, `spark-native` narrowed to sm_121;
M6 P4d, base `c8a2627cb`, `OverlapTiming.TimingOverlappedAgainstTimeSliced`.

**What was tried:** a policy that overlapped two models' lanes only where
each overlapped unit's wall beat what its lanes' tokens would take run
alone (each lane's cost a token alone at its width), at a median of 1.05.

**Observed:** no cost model tracked the walls. (1) Costs a unit: Command
R7B + Phi-3.5 read 0.82-0.86 at C1 while its wall was 2.5% faster (a unit
is no fixed amount of work: a verify wave commits several tokens, a
pipelined unit runs several steps). (2) Costs a token, the median of
every unit's: 1.4-3.5 (a generation's first and last units carry host
work). (3) A ratio of sums over steady units: 3.1-3.4 at C1 for a real
~1.07 (warm-up turns' units committed one token each, the cohort's ~15).
(4) A least-squares fixed part a unit: fits of 49 ms + 0.1 ms a token.
(5) Costs from the current exploration's probes: R7B C4 1.27 at parity.
(6) Sustained probe units only: R7B C1 0.56 with the wall 4% faster, and
the Llama 1B pair's C2 1.36 on a re-run whose wall was 0.888x (slower).
The probes themselves (a lane run alone to measure it) ran about as often
as the lanes overlapped, each one P4b's losing unit-by-unit interleave,
and cut the decode gains P4c had measured. Also learned: a verdict for a
lane set must be keyed by each lane's width (C1 1.04 against C4 1.12 for
the same pair), and one warm-up block per arm left the first overlapped
block slow (0.95 s against 0.56-0.61 s; the timing test runs two).

**Why:** a unit's time alone depends on its content and form (tokens it
commits, pipelining, host work, the switch into it), and the units
available to measure it alone are never the units an overlap replaces.

**What a future policy must measure instead:** the thing decided, at the
same content: wall throughput of windows of overlapped units against
windows of the same lanes time-sliced (an in-cohort A/B), or a
per-shape crossover measured offline (where overlap loses, e.g. two small
memory-bound models), never a modelled cost alone.

**Impact:** seven timing runs (about three hours of GB10 time).

## RE-150: Two CTest runs at once in one build tree break each other's test discovery  (2026-12-18, status: worked-around)

**Environment:** `spark`, `spark-native` tree, the SDK's CTest 4.4 (M6 fix
batch 11, jobs `m6-fb11-f69repro`, `-f69repro2`). **Observed:** a load run
(`ctest -L gpu -j 4`) and a looping `ctest -R <one case>` in the same tree
both stopped at `*_include.cmake:2 (discover_tests)`: "failed parsing json
string" or "file failed to open for reading ...
googletest_discovery_<hash>.json". `DISCOVERY_MODE PRE_TEST` lists every
test binary again at each CTest start and writes the listing to one shared
JSON file per directory, so concurrent CTests in one tree race on it (a
prior `ctest -N` does not help). **Workaround:** one CTest per tree at a
time; loop a case beside a CTest run by running its test binary directly
(`<build>/tests/unit/<binary> --gtest_filter=...`, adding any `ENVIRONMENT`
its `llmp_gtest` call sets), or use a second build tree.

## RE-149: `LiveState::extents()` is not indexed by region extent  (2026-12-18, status: fixed)

Environment: `src/engine/live_state.h`, `SlotLifecycle::BlockGenerations`
(M6 R5b2c review).

Observed: indexing `extents()` by a block's region extent index failed
("a block past its state's region") or named another block: it lists only
the *used* extents (and an alias's block for a mapped place), compacted.
`Llm::restored_blocks_` stayed empty, so re-evicting a restored entry
rewrote every block; the GB10 tests passed because none checked the
bytes written.

Expected / works: `reserved_extents()` is every mapped extent in region
order (region 0 first); `Locate` is the inverse. A "writes nothing" claim
needs a test that counts the bytes written
(`EntrySpillGpu.ARestoredBlockClaimedAgainUnchangedIsNotWrittenAgain`).

## RE-148: Assigning a plain value to a `config::Setting` leaves it unset  (2026-12-18, status: worked-around)

Environment: `src/config/node_config.h` (`Setting<T>`), a GPU test that
overrides `[memory] spill_write_gib_per_day` on a parsed config, M6 R5b2c.

Observed: `config.memory.spill_write_gib_per_day = 0;` compiles (the
implicit `Setting(T)` constructor) but leaves `.set` false, so a reader
that honours only set values (`SpillWritesFor`: `per_day.set ?
per_day.value : default`) keeps the default refill and spill writes stay
on; the test meant to disable them would silently test nothing.

Expected / works: assign the value and the flag, `= {0, true}` (the
two-argument constructor), whenever the reader distinguishes "configured"
from "default". Grep a setting's readers for `.set` before overriding it
in a test.

## RE-147: Selected decode products compared the strides of one-element axes, so Mistral Small 4 EXL3 3.03 with EAGLE refused to start about one start in four  (2026-12-18, status: fixed)

**Environment:** `main` `e2b89918b`, spark-b GB10 (`spark-native`, narrowed
`sm_121`); `llmp-runtime chat` on Mistral Small 4 EXL3 3.03 bpw
(`40f14dee…`) with the EAGLE drafter (`7e52b5cb…`).

**Observed:** startup refused with `measuring a step: selected product
activation dimensions or strides differ` in 3 of 11 starts (`m6-f66-next2`,
`-dbg303b..d`); the same configuration started otherwise, and 2.03 and 4.03
never refused. Instrumented: a one-row per-head product (K 64, N 256, 32
heads; the vector or matrix template) whose input is a view with
`ne = {64, 1, 32, 1}`: the IR descriptor carries the parent's row pitch on the
one-element row axis (`nb[1] = 16384`), the backend tensor the packed one
(`nb[1] = 512`); every live stride agreed. `Matches()`
(`kernels/decode/selected_products.cc`) required all four strides equal, while
`ProductRowsExtent` already treats a singleton axis as consuming no space.
Which implementation serves the product is chosen by measurement, so the
refusal appeared only when the selected template won; a refused lowering at
that point ends startup rather than falling back.

**Fix:** `SameLiveGeometry` (`kernels/decode/product_rows.h`) compares
dimensions and the strides of axes longer than one; selected products, the
I16, FP8 rows and RMS-norm FP8 prepares and the grouped products' router IDs
use it (a one-token route's ID stride is `used`, as EXL3's already was). Tests
`DecodeSelectedProducts.SingletonAxisStridesNeedNotMatchTheBackend`,
`.PrepareSourcesIgnoreSingletonAxisStrides` and
`DecodeSelectedGrouped.OneTokenRouterIdsIgnoreTheirSingletonPitch` fail on
the old checks. 12 of 12 starts after the fix (`m6-f66-fix303`).

**Lesson:** an equality check between two descriptions of one tensor must
compare what addresses memory; a stride on a one-element axis is free, and
two producers will disagree on it. A failure that comes and goes across
starts of one configuration points at a measured choice. Item: M6 F66.

## RE-146: GPU test harnesses bound EXL3 expert parts unlike serving, so every Mistral Small 4 EXL3 case refused with "the gate trellis overlaps the gate suh"  (2026-12-18, status: fixed)

**Environment:** `main` `e2b89918b`, spark-b GB10 (`spark-native`, narrowed
`sm_121`); `Mistral4VerifyQualityGpu` on the three archived Mistral Small 4
EXL3 revisions (2.03, 3.03, 4.03 bpw).

**Observed:** every EXL3 case failed at the first step with `binding a step:
the gate trellis overlaps the gate suh` (`src/kernels/exl3/validate.cc`,
`CheckMoeInputs`), while serving and `llmp_verify_equiv_check` ran the same
artifacts. The test harnesses (`verify_equivalence_gpu_test.cc`,
`component_runner_gemma4_gpu_test.cc`) differ from serving in two ways:
they never set `RunnerConfig::split_expert_parts` (serving does,
`runtime/component_build.cc`), so a split-part expert weight's parts (EXL3's
trellis, `suh`, `svh`; NVFP4's codes and scales) resolved to the same slab
address; and they keyed each weight's place by `WeightRef` alone, so a
second part's place overwrote the first's. Fixing only the second left the
error in place.

**Fix:** both harnesses key places by `(WeightRef, PartRole)`, as serving's
`ComponentHold::place` does, and set `split_expert_parts = true`. All three
EXL3 revisions and NVFP4 now run the quality gate.

**Lesson:** a harness that rebuilds serving's binding by hand must copy every
`RunnerConfig` switch serving sets, or it tests a configuration nobody
serves; a validator refusing in the test only is a harness finding first.
Item: M6 F66.
## RE-145: Plans and graphs held the conversation room the start reported: the in-use floor let graphs ride free, and a prompt batch could reclaim nothing once it owned the runner  (2026-12-18, status: fixed)

**Environment:** `spark-b`, GB10, main at `653ddc5ae`, `spark-native`
narrowed to sm_121; DeepSeek V4 Flash UD-Q2_K_XL with DSpark, four slots,
65,536-token context (`Dsv4EngineDspark.FourSlotSpeculativeWavesFitTheStartupAllowance`,
`models-large`, `--gpu`; failing job `m6-fb9-merge-test`). F61, F63.

**Observed:** slot 3's 4,096-token prefill was refused "initializing
conversation state: the acquisition remains over budget" at a 109.37 GiB
budget whose start reported 2.20 GiB of conversation state room and 0.99
GiB (1,065,765,962 bytes) for "a step's plans". The prewarm had left 96
plans (701 MiB) and 91 graphs (1,175 MiB counted), and the one reclaim the
refusal asked for took nothing. Intermittent: how far the prewarm spills
past the floor depends on the free budget it finds.

**Causes:**

- *The in-use floor counted plans without their graphs.*
  `memory::ProtectFloor` kept the running model's newest plans until their
  own bytes reached `plan_floor_bytes`, their graphs on top. But that floor
  is the working set of plans *and* their expected graphs, and it is what
  the start sets apart outside the budget (the node's host floor). 701 MiB
  of plans under a 1,016 MiB floor kept every plan and all 1,175 MiB of
  graphs, so none of the 860 MiB charged past the floor, inside the budget,
  was a candidate: 2.20 − 0.84 GiB left 1.36 GiB, three 4,096-token slots
  (0.37 GiB each) took 1.12 GiB, and slot 3 was 0.13 GiB short.
- *A prompt batch grew after it owned the runner.*
  `PromptBatch::Prepare` set `batch_active_` before
  `StepTransaction::PrepareBatch` reserved the batch's state, and
  `ModelRunner::ReclaimCandidates` offered nothing while a batch owned the
  runner, so the materialization's reclaim saw none of the running model's
  plans or graphs, protected or not. The batch's own host payments
  (descriptors, private views and plans, frames: `PagedNode::PrepayHost`)
  had the same blind spot, and asked as a graph's capture does (only what
  costs less than a graph). The review reproduced that second refusal on
  spark-b with the first two fixes in, with the prewarm forced past the
  floor (a 128 MiB reserve) under 108.9 and 109.1 GiB caps: 2 of 5 runs
  refused "slot 2/3: deepseek's prefill: the chunk at 0: owned host result
  bytes do not fit".

**Fix:** `ProtectFloor` counts each plan with its graphs and keeps nothing
past the floor, so everything charged inside the budget stays a candidate;
`PromptBatch::Prepare` reserves the batch's state before it owns the runner
(`PrepareBatch` then finds it backed); `PrepayHost` asks the reclaim order
as a plan's charge does (`ReclaimFor::kPlan`: plans, graphs, inactive
weights, never conversation state), still refusing what it then cannot
fit; and an owned batch holds, as a step does, every plan used since it
began, the ones it looks up or installs among them (`engine::PlanHold`,
registered with the `PlanStep` starts from before its first lookup to its
close), so `ModelRunner::ReclaimCandidates` and `Reclaim` offer and take
the model's other plans and graphs while it owns the runner (`Reclaim`
still takes nothing while a flight is unproven, and neither acts while a
step is pipelined). The refusal names what the budget holds besides
extents (plans, graphs and host payments past their floor, token
histories, request memory).

**Tests** (each refused or failed on the base): `memory_test`
`ReclaimOrder.TheFloorKeepsNothingChargedInsideTheBudget` (the failing
start's numbers); `engine_llm_test`
`EngineLlmTest.APromptBatchsStateTakesBackPlansChargedInsideTheBudget`;
`model_runner_test` `PrivateBatchTest.AnOwnedBatchsPaymentTakesBackPlansItDoesNotHold`
(the batch's view payment is the growth; refused "private execution
resource metadata cannot be paid" without the payment and hold fixes, and
with the payment class alone) and
`PrivateBatchTest.AnOwnedBatchsRunnerOffersOnlyPlansTheBatchDoesNotHold`
(every candidate taken while the batch owns the runner; its plan stays and
runs without a rebuild). GPU evidence: on spark-b under `--gpu`, with the prewarm forced past
the floor (the review's diagnostic: 128 MiB reserve, 37 to 64 plans
prewarmed) and the full fix, 10 of 10 four-slot runs passed under 108.9 and
109.1 GiB caps (5 each; `m6-f63-r2-diag`), 26 plan-class and 9 state
reclaims among them; on the clean tree `Dsv4EngineDspark.*` passed 8/8
(`m6-f63-r2-dsv4`). Round 1's runs (5/5 at the automatic budget, 5/5 under
109.0 and 109.375 GiB caps) needed no reclaim.

**Lesson:** a protection rule must count the same bytes as the allowance it
spends (here, plans with their graphs), or what it protects spills into the
room promised to something else; and an ownership guard that disables
reclaim (`batch_active_`) must not span an acquisition that depends on it:
protect what the owner holds, not the whole cache.

## RE-144: A fake-backend slot restore wants whole-extent footprints and pages at the checkpoint's own positions  (2026-12-18, status: worked-around)

Environment: workstation `cpu` preset, `tests/unit/slot_lifecycle_test.cc`
(the fake paged node), M6 R5b2b.

Observed: a test that restores a slot to a shorter checkpoint (rows below
3,000 of a 9,000-position state) failed three different ways before it
passed: `PrepareRestore` refused a footprint of row ranges ("restored
footprint is not an ordered initialized extent set"); `CopyState` with
ranges from `CheckpointRanges` taken at the live (longer) count refused
"a state snapshot would touch an unused extent"; and pages covering only
the checkpoint's rows left "restore has not completed every checkpoint
page".

Expected / works: the footprint is whole extents (one `{region, offset,
kExtent}` range per extent the checkpoint's positions use), and the pages
cover each of those extents whole, the checkpoint's rows holding its
content and the rest zero, as the runtime's own turn checkpoints write
them. Build restore fixtures from the state at the checkpoint's position,
never from the live count.

Impact: about an hour of fixture iteration; the runtime paths were right.

## RE-143: Running another model's unit inside a step hook: the node refused the nested job, host timings absorbed it, and lockstep or overlapped prefills lost  (2026-12-18, status: worked-around)

**Environment:** workstation `cpu` build and `spark`/`spark-b` GB10,
`spark-native` narrowed to sm_121; M6 P4c, base `353323d1e`.

**Observed:** (1) `PagedNode::ScopedStepOverlap`'s callback ran while
`job_active_` was still set, so a nested `Job` on another stream failed
with "a device job cannot recursively dispatch another job". (2) The outer
step's host wall time (calibration `DecodeStep`/`PrefillChunk`, the speed
policy's steady-wave costs, prefill telemetry) included every unit the hook
ran. (3) Two first versions of the overlapped driver lost on GB10. Running
one unit per lane per driver step held a 1B model to a 26B MoE's step rate
(its C4 requests finished at 2.50 s against 0.49 s). Overlapping two
compute-bound prefills made TTFT 0.86-0.88x.

**Fix / workaround:** the hook runs with `job_active_` cleared and its
request marked `overlapped` (`EndRequest` refuses it). Overlapped lanes hold
their models' samples (`Llm::HoldSamples`), and the steady marks include
`PagedNode::overlapped_steps`, which every step queued inside another
step's hook moves (so both the outer and the nested lanes' waves read as
unsteady). A host-only hook (the default path's streaming drain and
grammar bitmask hooks) moves nothing: counting every hook that fired
made every streamed decode wave unsteady with the arm off, starving the
speed policy's wave costs (found in review). The slowest lane runs outermost and the
others repeat while its fence is pending (`OverlappedStepDone`). Only
decoding lanes overlap; a prefill runs alone.

**Impact:** any future work run from a step hook must use the same path.
The measurements are in
[concurrent-cohorts](experiments/concurrent-cohorts/README.md#overlapped-lanes-against-time-slicing-m6-p4c).

## RE-142: The published-model skip passed names it could not resolve, and a GB10-planning test aborted on a narrowed sm_86 build  (2026-12-18, status: fixed)

**Environment:** tests on `main` `48fcc2628`; workstation RTX 3080 Ti with a
`native` build narrowed by `-DLLMP_CUDA_ARCHITECTURES=86` (D-143), and models
tests run on the Sparks outside CTest.

**Observed:** `AbsentPublished` (`tests/support/v1_frozen.h`) skipped a name
the pinned map (`tests/unit/data/v1_frozen/v1-ids.json`) lacked, so a typo or
a map entry without its `artifacts` line (the three Mistral Small 4 EXL3 names
have none; F66 adds them) read as "present" and the test went on to fail somewhere else, or
passed by checking nothing. Run outside CTest, with no `LLMP_TEST_DATA`, the
map's relative path `data/...` resolved against the working directory, so
every name was "unknown" and the test errored later instead of skipping (F56's
`Mistral4VerifyQualityGpu`). `Exl3TrellisSelectionTest.CandidatesFollowRowsRatesShapesAndDevices`
planned every query for arch 121; a narrowed sm_86 build has no images for
it, so `Candidates()` was correctly empty, the expectations failed, and
`.front()` on the empty list aborted the binary.

**Fix:** an unknown name is a test failure; without the map the test skips
saying how to run it; the test data directory falls back to the source tree's
`tests/unit/data`, compiled into every GoogleTest binary (`llmp_test_expected`), so a binary run
outside CTest on a host with the source finds the map and goldens alike. The
selection test plans for the queried device's compute capability and skips
when the build carries no images for it; no `front()` without a size check.

**Lesson:** a skip helper that cannot resolve its input must fail or say so,
never continue; a test that plans for a device must ask the build what it can
serve rather than name an architecture (D-143 narrowed builds carry only
their own). Items: M6 F64, F65.

## RE-141: llama.cpp b13043 scores DeepSeek V4 differently by batch geometry: 8-row batches 5.5% PPL below every larger one  (2026-12-18, status: open)

**Environment:** `spark-b`, GB10; llama.cpp b13043
(`llmp-llamacpp-reference:20261207`, `llamacpp_logits`); DeepSeek V4 Flash
UD-Q2_K_XL and the community IQ2_XXS GGUF; M6 F62, jobs `m6-f62-gpu1`, `-gpu4`.

**Observed.** Teacher-forced over the corpus's first 2,048 IDs, llama.cpp's
8-row batches score UD-Q2_K_XL at PPL 11.105. Its 64-, 512- and 2,048-row
batches, and flash attention off, all score 11.73 to 11.77: 122 to 128 hard
mismatches against the 8-row dump and up to 9.9 nats at a single position.
The large-batch geometries agree with each other within 0.09 mean |ΔNLL|.
IQ2_XXS splits the same way at 1.3%. v0.6.0's five geometries agreed within
0.37%. llmp, at 512-row or one-row chunks and with DSpark attached or not,
agrees with the 8-row cluster (mean 0.087 to 0.092).

**Impact.** Bounds derived from the five-geometry spread are wide for
DeepSeek V4 (mean 0.31, PPL 12%). Until the split is reduced, a DeepSeek gate
against b13043 must decide on a control arm against the same truth, as F62
did.

**Status.** Open: not reduced (which batched op differs) or reported
upstream ([upstream note](upstream/ggml.md#deepseek-v4-batch-geometry-split-in-b13043-re-141)).

## RE-140: Bit-exact model pins left unchecked for three weeks of kernel work  (2026-12-18, status: fixed)

**Environment:** `spark-b`, GB10, `spark-native` narrowed to sm_121; DeepSeek
V4 Flash UD-Q2_K_XL (`a7d4b845`), DSpark (`ece99a8e`), the community
IQ2_XXS target; M6 F62, jobs `m6-f62-gpu1` to `-gpu7`.

**Observed.** The `models-large` publication screens
(`Dsv4EngineTargetGpu.Published*`) did not run from their 2026-11-30 record
until M6, so their digests drifted unseen.
- The recording tree reproduces them exactly on today's stack and today's
  re-imported artifact.
- `heads.0` then moved in 6 of the 12 windows between 13 sampled commits and
  main (M3.7 through GLM-5.3). There was no single culprit to bisect to.
- A full attribution would have cost tens of builds, of up to 20 minutes each,
  on the one host holding the artifact.
- Trees from 2026-12-11 to 12-14 cannot run the screen at all ("a verify of
  16 rows writes layer 2 state compressed_kv's 8 cells twice").
- Since 2026-12-14, the drafter-attached prefill also runs a different plan
  (the drafter's taps read two layers' HC residual, so `hc_bf16_residual`
  leaves it F32 there), so the DSpark pin needs its own arm in a re-gate.

**Fix.** Re-gated (target alone and with DSpark attached) and re-recorded
(F62, [experiments](experiments/m6-f62-dsv4-pins/README.md)).

**Lesson:**
- Run a model's frozen-pin screens at every kernel-wave checkpoint that
  touches its components, `models-large` included. One wave's drift has a
  cause; three weeks' drift leaves only a gate.
- Gate every composition a pin records: a drafter's taps can change the
  target's own plan.

## RE-137: Capping a kernel's residency with a shared-memory carveout is not honoured as the occupancy calculator predicts, and costs L1  (2026-12-18, status: worked-around)

**Environment:** workstation RTX 3080 Ti (sm_86, 80 SMs), CUDA 13.2, driver
595.112.07; `Fp8Sm86VectorKernel` (M6 F29, base `3525d19ec`).

**Observed.** To fix a thin last wave (K 5120 x N 10240, four rows: 640
blocks at five per SM is 1.6 waves) the first attempt capped residency at
four blocks per SM with dynamic shared memory plus
`cudaFuncAttributePreferredSharedMemoryCarveout`, sized so
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` reported four. Timings
showed the cap did not take: an 8 KB carveout ran as if uncapped, and
exact-fit requests at 16 KB failed to reach the predicted residency, while
the occupancy API agreed with the request every time. Where the cap did
take, the carveout took L1 from the kernel: a 64 KB carveout made two-row K
17408 x N 10240 331 us against 221 us. Folding a grid-stride loop into the
one kernel also moved its register count (one-row per-tensor 96 to 106),
costing about 1% on every shape where balancing did not engage.

**Fix.** A second, grid-stride instantiation (`kLoop`) launched with
`ceil(tiles / waves)` blocks only where its measured crossover says it wins;
the plain instantiation keeps main's code and registers. No carveout.

**Lesson:** do not steer residency with shared-memory carveouts on sm_86;
the occupancy calculator reports the request, not what the scheduler does,
and the carveout's L1 cost outweighs the wave fix. Balance the grid
instead, and keep the unbalanced kernel a separate instantiation so its
registers do not move.

## RE-136: Mistral Small 4's greedy output follows its verify's width on raw text: a near-tie regime, not a verify defect  (2026-12-18, status: wontfix)

**Environment:** `spark-b`, GB10, main `3525d19ec`, `spark-native` narrowed to
sm_121; `mistral4-mxfp4_moe` (`017caadc…`), C1 literal completions of S3's
8,000-character raw-text prompt, greedy, `ignore_eos` (M6 F56).

**Observed:** with history drafts on (the default since M3.9), identical
requests in one server gave different tokens and log-probabilities (F52: 0.42
nats on one token, an end-of-sequence log-probability 0.69 nats or more below
plain); with `history_rows` 0 every repeat was bit-identical.

**Cause:** three things compose. (1) A repeat drafts from the cross-request
history pool its predecessors filled, and the verify width comes from measured
costs (RE-107), so identical requests run different waves. (2) From five rows
a verify takes Q8_1-activation products for the Q8_0 weights where decode
keeps F32 (`Q8VectorPriority`), so its rows differ from decode's (mean |dNLL|
about 0.05-0.09 on prose); Mistral 4 claims no exact verify. (3) On S3's prompt
the model is at an end-of-sequence-against-continuing near tie at most
positions (llama.cpp's own top-1 is end-of-sequence at 1,149 of 1,591 prompt
positions), so any arithmetic change moves greedy tokens. Against llama.cpp
v0.6.0's one-row truth every llmp arm stays within the reference's own 8-,
16- and 512-row spread on prose (mean |dNLL| 0.09-0.10 against 0.09-0.15).
On S3's prompt the arms bracket the reference (0.65-0.89 against 0.83-0.87:
verify 5 rows 3% above its worst, decode and 4 rows far below); verify 16
rows changes 320 argmaxes against its 161-170, all end-of-sequence near ties
at 0.5-1 nat, while scoring the actual text better than the truth (mean NLL
3.10 against 3.51). Nothing is fixed in the kernels.

**Lesson:** a run-to-run difference with history drafts on is a composition
change until shown otherwise; compare at a fixed composition (`history_rows`
0) or against a truth within its own spread, never against plain decode, and
read the prompt's own entropy first: a raw-text prompt to an instruct model
can be a near tie at every position. Report and gate:
[F56](experiments/m6-f56-mistral4-verify/README.md),
`Mistral4VerifyQualityGpu`.

## RE-135: DeepSeek V4's bit-for-bit fixtures ran DSpark's hybrid history drafts, and a failed publication screen kept its 100 GiB server  (2026-12-18, status: fixed)

**Environment:** `spark-b`, GB10, main at `653ddc5ae`, `spark-native` narrowed
to sm_121; DeepSeek V4 Flash UD-Q2_K_XL (`a7d4b845`) with DSpark (`ece99a8e`)
and the community IQ2_XXS target; labels `models`, `models-large` (jobs
`m6-fb9-gpu1`, `m6-fb9-gpu2`, `--gpu`).

**Observed and causes:**

- *History drafts beside a drafter, again (RE-105, RE-114).* Since F24 lets
  DeepSeek start on its derived `history_rows`, the DSpark serving fixtures
  ran hybrid (`history_rows=15 (fallback)` beside DSpark) and the publication
  screen's plain arm drafted from history ("incomplete plain generation",
  drafted ≠ 0). A repeated request drafts from the earlier one's history:
  the kept-restart repeat drafted 9 vs 8 and the joined device-token arm 23
  vs 21 with equal tokens. The state hash covers committed state, and it
  moved legitimately: DeepSeek's verify is not row-invariant (`exact_verify`
  off), so other verify widths change committed bits (6 of 8 first-turn rows
  differed; the continuation from the repeat differed in every row, tokens
  equal). With `history_rows = 0` drafts, rows, state and continuation are
  equal, so the fixtures pin it (rule 11: exact only at a fixed composition).
- *A failed screen kept its server.* `native_target::Run` released (leaked)
  its owner on any failure, so the next case found 20 GiB of the node and
  refused at start. A failed run now cancels its restore, tears its server
  down and frees it; only an unproven teardown keeps the owner.
- *Stale frozen digests behind the failures.* With the cause fixed, all
  three DeepSeek frozen files differ from their 2026-11-30 record from
  `heads.0` (the prompt's head, before any decode): M3.7..M6 numerics, not
  bisected. They need a decode-path quality re-gate before a re-record (F59).
- *Budget-edge four-slot case (F61).* Beside other work (a functional job)
  the automatic budget was 109.4 GiB and slot 3's state did not fit; under
  `--gpu` it passes at 113.4 GiB and under a 109.375 GiB cap with 0.6 GB to
  spare. Plans and graphs (0.74 + 1.23 GiB) exceed the start's 1.07 GiB
  step-plans allowance, and the acquisition inside a prefill batch cannot
  reclaim them. The merge check then failed it under `--gpu` at the same
  109.37 GiB budget (`m6-fb9-merge-test`): intermittent, open as F63.

**Lesson:** every bit-for-bit fixture of a speculating model pins the
history-draft default too, drafter or not; a test that keeps a failed owner
to stay safe must still release what a proven teardown frees, or one failure
becomes three.

## RE-134: A swap test's idle conversation was dropped by the spill write budget's value gate, so a digest of "retained" state changed  (2026-12-18, status: fixed)

**Environment:** `spark-b`, GB10, `spark-native` narrowed to sm_121; main at
`e542f9345` (F53).

**Observed:** `ImageGenerationGpu.ServerSwapsRetainStateAcrossImageGeometryGrowth`
failed with "Gemma state changed across image growth and Server swap". On
spark-b it passed at `e7fe5014e` and failed at `4ec3e6db1` (R5b1) and at
`e542f9345`. At R5b1 the Server log says `swap gemma -> image: 1 idle
conversations and 0 paused requests' state dropped, not written back (the
spill write budget)`, and Gemma's history comes back empty (0 of 6 tokens),
so the second snapshot captured a cleared slot. Nothing was corrupted.

**Cause:** this is the design (D-055 as amended 2026-12-17). R5b1 sends a
swap's write-back through the value gate (`ChargeWriteBacks`). Recomputing a
six-token prefill costs less than writing and restoring the slot, so the gate
drops the conversation, and its next turn recomputes it. R5b1 set
`recompute_ms_per_token = 1000` in the Gemma serving tests that expect the
state to survive. This test is in the `model:image` group, which neither
R5b1's nor S2's checks ran, so it kept the old expectation.

**Fix:** the test sets the same override, so the conversation is worth
writing back. Before comparing digests, it checks that the history survived,
and on the time-sliced control that the spill write budget counted a write,
so a drop now reports as a drop and not as a digest mismatch.

**Lesson:** a test that expects state to survive a swap must make that state
worth writing back under the value gate. When a policy changes whether state
is kept, grep every suite that compares state across a swap
(`SaveSnapshot`, `SnapshotDigest`), not only the suites in the changed area.

## RE-133: History drafts proposed one period of a short-period run, not a verify's width  (2026-12-18, status: fixed)

**Environment:** `spark-b`, GB10, main at `e542f9345`, `spark-native` narrowed
to sm_121; DeepSeek V4 Flash 0731 UD-Q2_K_XL (`a7d4b845…`) alone, C1 literal
completions of 2,700 tokens, history drafts only (`history_rows` 7; M6 fix
batch 7, F49).

**Observed:** S3 saw DeepSeek take 34.6, 50.3 or 70.7 s of compute for the
same 2,700 tokens with a fresh prompt per cell, and blamed nothing in the
over-memory pair. It is no paging: DeepSeek alone, with nothing paged, took
33.6–34.9 s on prompts whose greedy text repeats the pangram, 49.7 s on one
that degenerates into `0, 0, 0, …` and 76.9–78.2 s on two that degenerate
into `NULL, NULL, …` (1,343–1,359 waves against 341–354; plain decode takes
about 124 s). The most repetitive text decoded slowest: `HistoryIndex`
proposes the most recent match's continuation, and for a run of period p the
most recent match ends p tokens before the history does, so it proposed p
tokens (2 for `, NULL`) where 7 were wanted.

**Fix:** a continuation that reaches the end of the history goes on as the
period its match shows (`execution::PeriodicContinuation`, an overlapping
copy as LZ77's): the suffix recurs p tokens back, so the next tokens repeat
the last p. Agreement among the newest 8 matches still cuts it where an
older run broke. Only the request's own history: a chained query (drafted
tokens the index does not hold) and cross-history rings show no such period.
The scan reference (`ProposeHistoryCopyDrafts`) follows the same rule. After
the fix the same prompts took 30.0–34.6 s, the text unchanged. Tests:
`HistoryDrafts.OverlappingMatchesContinueWithTheirPeriodWithinTheBudget`
(which pinned the old one-period cut), `HistoryIndex.ShortPeriodRunDraftsTheWholeWidth`.

**Impact:** every history-speculating model on degenerate or tabular output
(repeated tokens, `0, 0`, separators, table rows of one period) decoded at
1.5–2.5x its repetitive-text time. Not paging: S3's over-memory pair pages
A in partially (D-008) and that stays as measured.

## RE-132: One slow first sample priced a wider history verify out for the rest of a service  (2026-12-18, status: fixed)

**Environment:** `spark-b`, GB10, main at `e542f9345`, `spark-native` narrowed
to sm_121; Nemotron 3.5 Bolt (`34b5d1ed…`) C1 literal completions, history
drafts only (M6 fix batch 7, F50).

**Observed:** S3's switching run saw Bolt decode its 7,000 tokens in either
31–34 s or 39–41 s of compute, by server start, whatever the policy. The slow
starts ran 798–802 width-1 draft-verify waves for 6,210 drafted tokens
(7.8 a wave), the fast ones 449–451 for 6,561 (14.6): the slow ones verified
8 rows (7 drafts) where the fast ones verified 16. Reproduced with 8 fresh
starts of a 2,000-token request: 3 of 8 ran 400–500 waves instead of 130–210.
A per-wave trace of `execution::VerifyBucketCosts` showed each slow start's
first 8-row (or 16-row) verify timed at about twice its steady cost
(99–155 ms against 54–75 ms beside other jobs), a cold first sample the
steady-wave check (`steady_mark`, no plan or graph built in the wave) does
not catch. That one sample stood as the bucket's cost: the existing rule
replaced a first sample only when the second was 2.5x faster, a bucket's
second sample comes only when it is chosen, an observed bucket was never
explored again, and the next wider bucket's estimate was extrapolated from
the slow one. So the stream stayed at the narrower verify for the rest of
its band, in that service; a persisted cost was seeded as settled, so a
slow one would have carried across restarts too.

**Fix:** a bucket settles at its second sample; until then it keeps the
faster of its samples (timing noise only slows a wave), the drafterless
exploration (`DecodingOrchestrator`'s two loops) probes an unsettled bucket
again as if unobserved, weighed by what the other buckets predict
(`ProbeEstimateMs`), and a persisted cost seeds a bucket as one sample, so a
new service confirms it once. With the fix the same 8 starts all ran 130–148
waves. Tests: `VerifyBucketCostsTest.SlowFirstSampleStaysUnsettledAndProbesByItsNeighbours`,
`DenseVerifyDecodingTest.VerifyBucketCostsReprobeSlowFirstSample`.

**Impact:** every drafterless history-speculating model (Bolt, DeepSeek V4,
Gemma, Llama, Qwen 2): a third of starts lost up to a fifth of their C1 decode
rate on repetitive text. An unsettled bucket costs one confirming wave a
service. `VerifyWidthSelector` (drafter models) keeps the old 2.5x
first-sample rule; its periodic probes re-measure, so it was left as is.

## RE-131: compute-sanitizer initcheck flags GGML's MMQ reading its activation padding; the reads cannot reach a result  (2026-12-18, status: wontfix)

**Environment:** `spark`, GB10, CUDA 13.0 compute-sanitizer, `ggml_ext_ops_test`
(M6 F55, base `3525d19ec`).

**Observed.** `initcheck` reports 4-byte "Uninitialized __global__ memory
read" in GGML's `mul_mat_q` (Q4_K J 16, Q8_0 J 80, Q8_0 and Q4_K 128-row
fallback tiles) under `FusedMulMatQAddMatchesSeparateMmqAndAdd` and
`BlackwellQ4KQ80Int8MmaMatchesReferenceAndTailShapes`; memcheck, racecheck
and synccheck are clean, the other MMQ, fused GLU, prequantized, grouped and
compact MMA cases report nothing. Logging the launch's buffers placed every
flagged address in the first scratch block, the quantized activations
(`block_q8_1_mmq`), past their last written byte: in the padding `mmq.cu`
adds for "a tile of size J can read in at most J - 1 extra columns", rounded
up to the bytes the block's threads load at once. Nothing writes it, in
upstream llama.cpp either (pool memory, no `cudaMemsetAsync`; upstream
zeroes only a quantized *weight* tensor's row padding, as this suite's
`Place` does). Two reads land there: the y-tile loop loads `J *
MMQ_TILE_Y_K` ints in steps of the block's threads, so its last step runs
past the tile (J 16: 768 loads for 576 slots) into shared-memory slots no
`vec_dot` reads; and a last column tile reaches past the last column (160
columns in 128-column tiles).

**Why it cannot change a result.** A tile's output column `j` sums only
column `j`'s quants and scales (int8 MMA, then that column's `d`/`ds`), so
garbage, even NaN, stays in the columns past the last; `write_back` keeps `j
< j_sup`, the stream-k fixup skips the same columns, and our fused Q8 write
zeroes inactive columns. `MmqOutputDoesNotDependOnItsActivationPadding` fills
the scratch with `0xFF` (NaN scales) and `0x7F` bytes and checks MMQ and MMQ
+ add give the bits they give over zeros, for Q4_K, Q6_K, Q8_0 and Q2_K at
N 256 and 192 and 16, 64 and 160 columns.

**Lesson:** run `initcheck` on GGML's MMQ with the buffers' addresses beside
it; reads in its activation padding are by design. Zeroing the padding would
add a memset to every MMQ launch for no change in output.

## RE-130: Under `-fno-exceptions` a failed `std::expected::value()` aborts with no message, and GPU test fixtures call it on every fence  (2026-12-18, status: worked-around)

**Environment:** `spark`, GB10, a loaded `ctest -j 8` of `GgmlExtOpsTest`,
`Dsv4FastTest` and `CudaPagedNodeTest` (job `m6-fb4-stest2`, 2026-12-17).

`GgmlExtOpsTest.FusedMulMatQAddMatchesSeparateMmqAndAdd` ended "Subprocess
aborted" after 1.03 s, once; 774 later runs passed. Its output was in a log
deleted at cleanup, so the cause is unknown. Not reproduced on `spark-b`
(F45): 3,398 runs in 8 parallel loops beside 161 runs of the suite's
MMQ/fused cases (`m6-fb6-f45-loop1`), then 3,552 in 3 loops beside the whole
suite in 6 repeated shards, 186 shard runs (`m6-fb6-f45-run2`), all passed;
compute-sanitizer memcheck,
racecheck and synccheck report nothing (initcheck flags 4-byte reads of
uninitialized global memory in the Q4_K `mul_mat_q` launch, not traced
further; no fault, and the results match). Every abort in the path it drives
prints first: `base::Check` writes its line, GGML's `ggml_abort` prints and
the build records GGML's CUDA errors instead of aborting
(`ggml_support.cu`), and GGML's scratch comes from the launch context's
pool, never `cudaMalloc`. What does not print is libstdc++: with exceptions
off, `value()` on an error is `__builtin_abort()`. The fixture's `Finish()`
called `Record(stream_).value()` and `Query(fence).value()`, so a device
fault surfacing at the fence, or an event the driver could not create,
aborted silently. The fixture now asserts on each provider result with its
detail. About 30 other GPU test files share the pattern (`grep -l
'Record(stream_).value()' tests/unit`).

**Lesson:** in a test, check a provider or CUDA result with `ASSERT_TRUE(r)
<< r.error().detail`, never `.value()`; and keep a loaded run's full ctest
log (`--output-on-failure`) until its failures are triaged.

## RE-129: The pipelined decode step never runs on a model that speculates, and history copies make nearly every model speculate  (2026-12-18, status: wontfix)

**Environment:** `spark-b` and `spark`, GB10, main `e542f9345`, `spark-native`
narrowed to sm_121 (M6 F48).

**Observed.** P4b2's co-resident cohorts reported `pipelined_hits` 0 in
every cell, and it blamed the cooperative driver. A probe build counting
every refusal point found two things. First, the serving cohort pipelines
exactly as `Llm::Generate` does: with `history_rows` 0, Llama 3.2 1B and
both Qwen2.5 0.5B artifacts claimed 126 of 127 steps at C1 and C4.
Second, both paths claim nothing in the default configuration, because
`Llm::RunPlain`'s `can_pipe` requires `!speculative_`
(`src/runtime/llm_execution.cc:2535`). History-copy drafts are on by
default wherever verify is qualified (`model_settings.cc:1556`). So
every such model, and every drafter model, runs its plain waves
unpipelined. P4b2's padded-head explanation was also wrong for Qwen2.5.

**Cost.** Pipelined against unpipelined plain decode on Llama 3.2 1B
(ABBA n = 4): 1.003-1.005x (Q8_0) and 1.013x (Q4_K_M) decode at C1 and
C4. That is below the 1.05x bar for a speed-only change. Letting a
history-only model's plain waves pipeline anyway did not qualify: a
mismatch drains a pre-launched step, and on in-place state it would
quarantine the slot.

**Impact.** Expect `pipelined_hits` 0 on default-configured models. That
is neither a driver fault nor a padded head. Overlap across models cannot
rely on the pipelined step (P4c: split a unit at `Queue`/`Settle`). Speed
qualifications through the chat route ran without it. Detail:
[pipelined-decode-serving](experiments/pipelined-decode-serving/README.md).

## RE-128: On WSL2 a paused stream's socket takes more output about 100 ms into the pause, once  (2026-12-18, status: worked-around)

**Environment:** `wsl` (WSL2 kernel `6.18.58.1-microsoft-standard-WSL2`,
`tcp_wmem` max 4 MiB, `tcp_rmem` max 32 MiB), `cpu` build of `e7fe5014e`.

`ServerTest.KeepalivesDoNotGrowAPausedReadersOutput` opens a stream whose
client set `SO_RCVBUF` to 4 KiB and never reads, waits for the backend's
`kPaused` phase, sleeps 100 ms, then expects no advance and no output growth
for 200 ms. It failed every run on `wsl` (and on HEAD): 16 advances at the
pause, 24 after. A 10 ms timeline showed the cause: about 100 ms after the
pause the server's pending output drops by about 46 KB at once (73,578 to
27,242 bytes; consistent with TCP's first zero-window probe at its 200 ms
minimum timeout), the cooperative unit resumes for exactly eight advances,
and the stream then stays paused for good (20 of 20 runs; nothing moved in
the next 2.8 s). The workstation's kernel takes far more before the first
pause (219 advances) and nothing after it. Nothing in the product is wrong:
how much a socket takes, and when, is the kernel's. The test now polls until
500 ms (past that probe) pass with no advance and no drain, within its usual
~10 s bound, and checks the stream is still paused before it measures (F31).

**Lesson:** a test of backpressure waits for the backpressure itself, over a
window past TCP's timers, never a fixed settle time after the first stall.

## RE-127: A trace capture stopped as a response ends can miss that request's breakdown spans  (2026-12-18, status: worked-around)

- **Environment:** `spark-b`, GB10, `llmp-runtime` at `e542f9345`, the management trace API (D-147) and S2's request breakdown, driven by `tools/switching_bench.py`.
- **Observed (M6 S3):** a cell's client joined its streams on `[DONE]` and at once sent `POST /llmp/v1/trace/stop`; the capture held three of four requests' `breakdown`/`paged` spans. The runtime's log had all four: the driver records a request's spans just after its response's end goes out (`api_dispatch.cc`, after the log line), so a client that stops the capture the moment it reads the last `[DONE]` races it. The capture reported no drops.
- **Workaround / impact:** the harness waits `--settle` (1 s) after the last response before stopping, and refuses a cell whose spans do not count one pair per request. Any tool that reads breakdowns from a capture (D-055's acceptance runs) needs the same wait or the count check.

## RE-126: Gemma 4 and audio serving tests built on numbers that move: a live prompt chunk, read buckets, a host floor's slack, a fixed diagnostic cap  (2026-12-17, status: fixed)

**Environment:** `spark` and `spark-b`, GB10, main at `64cb98cb1`, `spark-native`
narrowed to sm_121 (fix batch 5, F43/F44).

- *A live prompt chunk and read classes.* `Gemma4EnvelopeServingGpu.FourOwnersInterleaved…`
  asserted M3.7's 4,096-row chunk (`31d308719`) while its fixture still set
  the pre-M3.7 1,024 / 256, so it stopped at that assertion from 2026-12-01
  and hid two more stale expectations. Served unset, the chunk is live: a
  prompt of at least max(1.25 x chunk, 5,120) rows doubles it when 8 GiB are
  free (`Llm::MaybeAdmitDoubledPrefillChunk`, never past a set chunk), so the
  first run's 6,300-row owner moved it to 8,192 and the compared run chunked
  4,600 rows once instead of twice. And its joined decode's reads were
  expected at 256-cell multiples; Gemma 4's recipe has read buckets
  (`default_wave_read_buckets = 4`, `execution::ReadCellsFor`: 7,168 cells for
  6,301). The envelope fixtures set the served 4,096 explicitly and the check
  takes the read class from `ReadCellsFor`.
- *The host floor's slack.* `Gemma4ServingGpu.CapacityRefusalPreservesCompletedPrefixAndPeerProgress`
  charged `FreeBytes() - 16 MiB` of host memory and expected the next scalar
  decode, which needs 105 MiB (26B-A4B) or 210 MiB (31B) of new state, to be
  refused. Host charges first fill the plan floor the fixed memory already
  holds (`PagedNode::SetHostFloor`, the guard's `plan_floor_bytes`, 216 MB) and
  only then the budget, so with about 100 MiB of plans held the charge left
  140 MiB (26B-A4B) and 246 MiB (31B) free, enough for the growth: no refusal,
  and the state grew. Nothing in the product was wrong. The test now charges until
  `FreeBytes()` reads at most 16 MiB and fails if it cannot.
- *A fixed cap above a busy host's budget.* `AudioQualityGpu` prepaid its
  startup (`diagnostic_startup_host_bytes`) beside a fixed 64 GiB
  `diagnostic_budget_cap_bytes`. A prepaid start takes the cap as given and
  refuses one above the ordinary dynamic budget ("diagnostic budget cap
  exceeds the ordinary dynamic budget", `CheckDiagnosticBudgetCap`), which is
  right: a diagnostic cap only lowers the budget, and the dynamic budget follows free memory (D-102).
  On a host busy with other jobs it fell below 64 GiB and the suite failed at
  Start; a rerun passed. The suite now takes the automatic startup payment,
  under which the server lowers the cap to its dynamic budget (`Server::Start`),
  so a real shortage refuses on the footprint instead. The 17 other GPU
  suites that prepaid beside a cap of 24 GiB or more, and
  `benchmarks/encoder_bench`, now take the automatic payment too (fix batch 6,
  F47). Kept on the prepayment: the cases that test it or hold prepared
  images (`gemma_engine_serving`, `qwen38_engine_serving`,
  `image_generation`), and six suites whose 8 or 12 GiB cap is a bound they
  test against (`kokoro`, `whisper`, `qwen3_tts_base`, `_predictor`,
  `_speech`, whose 8 GiB caught F34, and `vision_inkling`): the automatic
  parser loan (about 9 GB) does not fit under them, and raising them would
  loosen that bound. A host whose dynamic budget is under 8 to 12 GiB lacks
  the memory those suites need, so their refusal there is a real shortage.
  `vision_qwen`'s tower fixtures prepay only when `LLMP_TEST_TOWER_CAP_GIB`
  sets a discrete arm's cap (8 GiB on the RTX 3080 Ti), for the same reason.

**Lesson:** build a test's pressure from what the node reports after
charging, not from one reading before, and never give a test a fixed budget
the host may not have.

## RE-125: The absorbed-MLA owner decode was selected for a one-head D512 layer whose V is its own cache  (2026-12-17, status: fixed)

**Environment:** `spark`, GB10, main at `64cb98cb1`, `gemma4-e2b-q8_0` at
context 16,384 with six slots (`Gemma4PerLayerWideServingGpu.JoinsOwnersBeyondEightKAndFourSlots/Gemma4E2B`).

**Observed:** Start failed at calibration's first measured step: "owner MLA
decode requires 16-byte-aligned F16 or split-precision FP8 absorbed K/V prefix
views". E4B passed. The lowering's node check (`FlashAttnOwnersMlaFromNode`)
requires V to be K's prefix in one buffer (`vo->data == ko->data`); E2B's
global layers have one KV head of D512 with K and V in separate caches of the
same layout (offset 0, stride 1,024 bytes), and selection's predicate
(`AcceptsOwnerAttentionMla`) compared only the views' stride and offset, so it
accepted them. E4B has two KV heads, which the predicate refuses. The
26B-A4B and 31B global layers tie V to K's product (`kv_tie`), still two caches
of several heads.

**Fix:** `OperandMemory::root_group` (bits taken from `root_alignment`, still
48 bytes) carries which sources share a storage root when selection asks
about a real graph node (`SelectionView::CandidatesForNode`); the MLA
predicate requires K's and V's to match. Descriptor-only queries leave it 0
and the node's own selection decides. `GgmlLowerTest.OwnerMlaDecodeRequiresVToShareKsStorage`
plans both forms. The single-owner `AcceptsMlaAttention` (F16 output and
the 576/NoPE-512 tile) and `AcceptsMlaFp8Attention` check the same root
(Gemini review), and the owner predicate checks it for non-view operands too.

**Lesson:** a predicate that stands in for a kernel's own node check must
check the same facts; "same layout" is not "same buffer".
## RE-124: `ImageGenerationGpu` came back from two weeks of skipping with three drifts behind its lost input  (2026-12-17, status: fixed)

Environment: `spark-b`, GB10, main at `64cb98cb1`, `spark-native` narrowed to
sm_121. With ref1 restored (F23), 6 of 7 cases failed; the last pass was
2026-11-30. None of the three causes is a numerical regression:

- **Re-import under a stable ID.** RE-113's cleanup took the store, and the
  Qwen-Image VAE was re-imported on 2026-12-16 with the importer current since
  `a2693222b` (2026-11-22), which keeps the VAE encoder for edits. Same artifact
  ID, new `index.json` (68,162 → 104,875 bytes), and the encoder tensors sit in
  the global group between decoder tensors, so the decoder spans 104 chunks of
  that group instead of 103. The test's pinned index identity ("differs: 0", a
  size mismatch) and its selected-weight page union (+2,097,152 B) failed.
- **Co-resident placement (`85e9a98af`, P4a).** The geometry-growth check
  expected a growth prepared while Gemma runs to stay NONRESIDENT until the
  image's own activation. P4a keeps the image active beside Gemma when both fit,
  so `StagedExecution::ReplaceGeometry` pages the growth in at once, by design.
  The swap test now runs the single-resident control; the ordinary Server
  test expects the co-resident outcome.
- **Pixels moved in at least two steps.** Built beside main on today's stack
  and store, `77836a794` (the commit that pinned `c516212f`) still reproduces
  `c516212f` through both the frozen test and the ordinary-Server export, so
  code moved the bits. At `7a172a2f2` (2026-12-07, before the GGML b13046
  refresh): `d7031e15`. On main: `5b50e57c`. Against ref1 (floors
  32 dB / 0.98): `7a172a2f2` gets 39.48 dB / 0.99491 against diffusers' BF16
  output and 42.57 dB / 0.99624 against its FP32-DiT control. Main gets
  38.91 / 0.99452 and 42.80 / 0.99674. Diffusers' own BF16 output gets
  38.77 / 0.99222 against that control. The moves happened somewhere in
  `77836a794..7a172a2f2` and again in `7a172a2f2..64cb98cb1`; neither range was
  bisected further, since quality holds. Re-pinned to `5b50e57c`.

What to take from it: a store re-import under a stable ID changes whatever a
test pins about the artifact's bytes (index identities, page unions). A skipped
suite checks nothing, so after restoring an input, run the whole suite before
calling the restore complete (as in RE-116).

## RE-123: A fast-style death test cannot start CUDA when an earlier case in the same process already did  (2026-12-17, status: fixed)

- **Environment:** `spark-b`, GoogleTest's default `death_test_style` ("fast": fork, no exec), `gemma_engine_serving_gpu_test` run as one process (the binary directly, not `llmp_gpu_gtest`'s suite runner).
- **Observed (M6 F39):** `Gemma3/GemmaEngineGemma3Gpu.UnprovenPreparationStopsServerBeforeOwnerDestruction` exited 62 (`Start()` failed in the child) in a whole-binary run, and passed when run alone. Earlier cases had initialized CUDA in the parent; a forked child cannot use a CUDA context it inherited. The suite runner (`tests/support/gtest_main.cc`, `LLMP_TEST_SUITE_RUN`) already sets "threadsafe", so CTest runs never showed it.
- **Fix / impact:** a death test whose child starts CUDA sets `GTEST_FLAG_SET(death_test_style, "threadsafe")` in its own body (the re-executed child runs that line too, so it runs the statement instead of forking again), as `device_memory_test` and `ggml_kernels_test` do. Only suite runs set it globally.

## RE-122: Hang-recovery tests judged a healthy wait by a 500 ms no-progress window, so a loaded run cancelled it  (2026-12-17, status: fixed)

- **Environment:** `cuda_paged_node_test` in the parallel shared set (`-j 8`), GB10.
- **Observed (M6 F41):** `CudaPagedNodeTest.AHungLeaseIsCancelledAndTheRequestOpensLater` failed with "the lease again: nothing moved for 1 s: its request is cancelled (a hang)": after the held reads were let go, the retried lease's reads took longer than the test's 500 ms `NodeSettings::quiet` to publish a completion on a loaded host. It passed 10 of 10 alone. The product rule is the same (no progress for `quiet`), but the runtime's `quiet` is 10 minutes (`runtime/serving.cc`), so a healthy wait does not misfire under load; the test's short window did.
- **Fix:** the hang tests' `RecordingPatience` applies the short window (the node's own `QuietPatience`) only while the test holds its induced hang (held reads, a shut stream gate), which nothing can move; any other wait is judged over 60 s of no progress, so a regression that stalls fails instead of hanging. All four hang tests use it.

## RE-121: A GPU test launched on the legacy stream without waiting for its inputs from the provider's nonblocking stream  (2026-12-17, status: fixed)

- **Environment:** `dsv4_fast_test`, GB10, provider streams created `CU_STREAM_NON_BLOCKING` (`cuda_device_execution.cc`).
- **Observed (M6 F40):** `Dsv4FastTest.Q51RoutedVecQVariant8And9BitExact` failed intermittently (1 of 7 alone, more often in `-j 8`): variant 8 or 9 differed from variant 4/3, the default, and `MmvqMoe`, though the kernels are deterministic. The test quantized Q8 activations with `kg::RunQuantizeQ8(launch(), q8)` on the fixture's nonblocking stream and then called `kg::LaunchVecQ(..., nullptr)` on the legacy stream, which does not wait for nonblocking streams: the first variant launched could read Q8 blocks not yet written. Every other `LaunchVecQ(..., nullptr)` in the file calls `Finish()` first. An audit of the GPU tests' legacy-stream launches found the same gap once more, in `ggml_ext_ops_test`'s `VecQVariant13WideRowsBitExactAcrossTokens` (token 0's reference). F30's audit (legacy `cudaMemset` before nonblocking work) covered the reverse direction only.
- **Fix:** `ASSERT_TRUE(Finish())` between the quantize and the legacy-stream launches. Not a kernel defect: with the wait, compute-sanitizer racecheck, initcheck and memcheck report nothing, and the case passed 50 of 50 alone and 713 of 713 beside a `-j 8` run of its suites (spark jobs `m6-fb4-stest1`, `-stest2`, `-stest4`). Mixing a provider stream and the legacy stream in a test needs a wait in both directions.

## RE-118: GGML's `integrated` device fact is always false, and `__CUDA_ARCH__ == 1210` cannot express a capability  (2026-12-17, status: worked-around)

**Environment:** llmp's GGML device table (`kernels/ggml/ggml_support.cu`),
GB10 and discrete NVIDIA, GPU-agnostic builds (D-143).

**Observed (M6 F21):** replacing the GB10 SKU gates with queried facts, the
obvious fact, `ggml_cuda_info().devices[d].integrated`, reads `false` on the
GB10 too: llmp fills the table as upstream does, and upstream forces it off
(llama.cpp #15034) so that GGML never takes its host-memory buffer paths. A
gate keyed on it silently turns the measured fast paths off on the very
device they were measured on. Separately, the device-side gates
(`#if __CUDA_ARCH__ == 1210` L2 prefetches in `vecq.cu`, `mmvq_rows.cu`)
key on the SASS image, not on the device: an integrated Thor or a later
integrated part running the `compute_90` PTX never sees them, and a discrete
`sm_121` part would.

**Worked around:** query `cudaDevAttrIntegrated` directly
(GGML's `internal::IntegratedBlockScaledDevice`, cached per device; outside
GGML `kernels/device/device_features.cuh`) and combine it
with the central probe's features (`IntegratedBlockScaledProfile`,
`execution/registry.h`). Device-side choices become a `bool` template
parameter that the host sets from that predicate at launch; on the GB10 the
`true` instantiations compile to the old `== 1210` SASS (`vecq.cu`,
`mmvq_rows.cu`, `decode_q8_0.cu`).

**Impact:** a reviewer grepping for `integrated` finds a fact that looks
right and is wrong; use the queried attribute.

## RE-120: A direct `gtest_discover_tests()` fuses `LABELS "a\;b"` into one label  (2026-12-17, status: fixed)

- **Environment:** CMake 4.4.3 (pinned SDK), `DISCOVERY_MODE PRE_TEST`.
- **Observed:** `gtest_discover_tests(t ... PROPERTIES LABELS "gpu\;gpu-discrete")` called directly gives its cases the single label `gpu;gpu-discrete`; the same arguments through `llmp_gtest` (one more function expansion of `${ARGN}`) give `gpu` and `gpu-discrete`. Unanchored `-L gpu` and `-LE models` match the fused label by substring, so only exact selection shows it: `native-gpu` (`^gpu-discrete$`) silently skipped 5 GPU cases.
- **Fix / impact:** register every further `TEST_FILTER` of a target with another `llmp_gtest` call. `ctest --print-labels` must list no label containing `;`.

## RE-119: GGML b13046's conv2d turned F32 spatial convolutions into F16-staged GEMMs, unannounced  (2026-12-17, status: fixed)

Environment: `spark-b`, GB10, main at `465aed169`; GGML pinned at b13046 since
2026-12-07 (`fa0fc26c0`). Observed: `ImageGenerationServing` and
`ImageSpatialGpuTest.ActualF32VaeParts…` aborted with "a GGML launcher drew more
scratch than its operation's bound" (`launch.cu:69`) in `ggml_cuda_op_conv2d`.
The refresh rewrote that launcher as an implicit GEMM: wherever the device has
tensor-core MMA (or cuBLAS, for pointwise), it converts the padded F32 input and
an F32 kernel to F16 in the pool and keeps split-K partials there. So
`ggml.conv2d.f32`, run with a zero-byte bound, drew unpaid scratch, and paying
it was not enough: `ImageSpatialGpuTest.TiledSourceThreeStripes…` left its
independent F64 convolution enclosure, a quality loss, not a bit change.
Fixed: patch 0033 exposes the pinned direct kernel (the launcher's own
fallback, unchanged) as `ggml_cuda_op_conv2d_direct`, and `ggml.conv2d.f32`
runs it: F32 arithmetic, no pool draw, the pre-refresh behaviour. A GGML
refresh changes kernel behaviour, not just speed: re-run the `models` tests of
every op family its kept files serve.

## RE-117: A capability bit or compute-capability major is not proof the loaded kernel image has the code  (2026-12-16, status: fixed)

**Environment:** GPU-agnostic builds (D-143): exact SASS for the listed
architectures plus `compute_90` PTX that the driver JITs on any later GPU.

**Observed (M6 F6 sweep):** the NVFP4 grouped MoE MMA gated on
`major >= 12`, and three GGML MoE/NVFP4 plans on `cc == GB10`. Their device
code sits under `__CUDA_ARCH__ >= 1200` and builds only for the
`120a`/`121a` targets. On a later GPU (say sm_130) `major >= 12` holds, but
the driver JITs the `compute_90` PTX, where that body is compiled out: an
empty kernel and silent garbage instead of a refusal. A SKU gate avoids that
only by locking out every other device that could run the kernel.

**Expected:** gate on both the queried capability
(`execution::FeaturesForArch`, e.g. `kBlockScaledMma`) and exact SASS for the
device in this build (`CompiledForBlockScaledMma` / `CompiledFor`, or the
kernel's `cudaFuncAttributes` binary/PTX version for a PDL body):
`ggml::BlockScaledMmaRuns`. Third-party build patches had the same problem one
level up: ExLlamaV3's `set(architectures 121-real …)` held only because the
top-level `CMakeLists.txt` silently overwrote the property. Patch 0037 now
reads `CMAKE_CUDA_ARCHITECTURES` directly. The GGML and DS4 patches still
depend on that override.

## RE-116: Qwen2 frozen digests went stale behind their Spark-only models tests, four of them hidden by missing oracle files  (2026-12-17, status: fixed)

M6 merge checks found the `qwen2_fp16` selected-default digests and the
`qwen2_exl3` rows and final states failing; the same pins reproduce at
`77836a794` (2026-11-30, the commit that recorded them) and at `627f69ce0`
(2026-12-04) on the current stack, so later kernel or planner changes moved
them, as in RE-105, in at least two steps: EXL3 and the Q8-KV digest by
`fa0fc26c0` (12-07), the F16 selected-default and Bridge digests after it. The four Bridge `checkpoint_state` digests had moved too,
but no run showed it: those tests stop earlier, on "fixture is not a readable
regular file", when `~/.local/share/llmp/references/qwen2-oracles/` lacks the
four `fp16-*.f32le` logit files. Re-recorded after quality held against FP32
transformers and ExLlamaV3 (numbers in each JSON's `provenance`).
The fused and unfused Bridge heldout pins moved once more with fix batch 2
(`465aed169`, which carried them: `a42688a0f` still gives F17's digest) and
were re-recorded in F27b, again closer to the FP32 truth.

- A digest mismatch says the bits moved, nothing about quality. Gate against
  the test's independent truth first, with the previous pin built beside main.
- A test that fails on a missing input has checked none of its later
  assertions. After restoring a fixture, expect stale pins behind it and run
  the test before calling the fixture fix complete.
- The oracles regenerate byte-identically in seconds from
  `docs/experiments/backend-proof-p0/fp16_reference.cc` in the pinned
  llama.cpp image; the tests pin their SHA-256s.

## RE-114: Qwen3.8 and Gemma 4 serving checks compared requests whose speculation learns across requests, and a diagnostic budget cap never reached weight placement  (2026-12-17, status: fixed)

**Environment:** `spark`, GB10, main at `3c1be7502`, `spark-native` narrowed
to sm_121; Qwen3.8 GGUF (`f89c9e11`, re-imported 2026-12-15) and native
ModelOpt (`3d39c092`, 97 GiB) with its MTP drafter; Gemma 4 26B-A4B and 31B
with the assistant; label `models`, not run between 2026-11-30 and M6.

**Observed and causes** (each traced on a run, jobs `m6-f16-q38base`,
`m6-f16-all1`, `m6-f16-run2`, `m6-f16-run3`):

- *Cross-request history drafts, again (RE-105).* `Qwen38EngineServingGpu.GgufPlain`,
  the GGUF and native `PromptDeviceToken…` cases and the GGUF kept repeat
  compared requests bit for bit with `history_rows` derived (15). The second
  request drafted from the process-wide cross-history pool (drafted 1 vs 0,
  steps 2 vs 3; the second server 3 vs 0). Beside a drafter the default is
  hybrid since `fc7906866`, so the Gemma 4 assistant fixture, whose comment
  said the setting was ignored there, also ran `history_rows=15 (fallback)`;
  and `Qwen38JoinedMtpGpu`'s factory planned a `kVerify` of 1 + 15 rows,
  which its paid domain (at most 3 an owner) refused as "the source does not
  qualify these ordered owner rows".
- *Measured-cost verify widths.* MTP and assistant drafters at depths 2..7
  choose each wave's verify width from measured step costs
  (`VerifyWidthSelector`, `adaptive_verify` since `14075e61b` and
  `53c8623d7`, 2026-12-10). A repeat of the same request learns from the
  first, so `Qwen38MtpKeptGpu`'s repeat drafted 13 vs 14 rows with equal
  tokens and the assistant's 68 vs 60. Neither is a fixed composition. With
  `wave_form` "auto" the same policy may run a short turn plain:
  `NativeC2ServerDefaultOptionsReopen`, which requires MTP work in every
  generation, saw 4 tokens in 3 steps with 0 drafted.
- *A diagnostic cap the placement did not see.* A prepaid diagnostic startup
  (`diagnostic_startup_host_bytes`) passed no startup cap to the component
  build, so the row-table residency choice (`SelectPagedRowTables`) budgeted
  from the host's free memory, kept every table resident (105.7 GB, 50,403
  extents) and the startup guard then refused it against the 104 GiB cap
  (9.6 GB fixed + 105.7 GB). The ordinary (automatic) start passes its cap and
  pages ~27 GB of tables (76.8 GB resident). The bound was right; the
  placement ignored it. `Qwen38JoinedMtpGpu` builds through the factory with
  no cap at all and failed its own 104 GiB inventory check the same way.
- *A stale paid domain.* `b8898c61a` (2026-12-02) prebuilds MTP catch-up draft
  shapes (a lone owner's 1..3 rows and the 3 x 3 joined pairs): the factory
  now returns 36 setup shapes against the test's 28 classes.
- *Frozen digests:* every `qwen38_gguf` key moved, `heads.0` before any
  decode: M3.7..M3.10 kernels and the artifact's re-import; not bisected.
- *Kept restart:* "another build wrote it" after a restart is RE-110 (the
  micro-tuner's re-race); with F12's cache the GGUF and MTP restarts pass.

**Fix:** the bit-for-bit fixtures pin `history_rows = 0` (Qwen3.8 `Run()`,
the kept fixtures, the joined MTP factory, the Gemma 4 assistant) and the MTP
kept and assistant fixtures `draft_rows = 1` (a 2-row verify, outside the
selector's range), the joined MTP factory `adaptive_verify = false` (its
closed shape script pays fixed widths only), and the C2 reopen
`wave_form = "speculative"`;
`ComponentBuildOptions::residency_cap` carries the startup cap (the
diagnostic cap below the measured ceiling) into placement when the start is
not automatic, and the joined test passes its paid domain; that test's
domain also counts the catch-up prebuild. `qwen38_gguf.json` was re-recorded after the Qwen3.8 GGUF
depth-2k quality gate passed against llama.cpp v0.6.0 and b13043 (provenance
in the file); two recording processes agreed. Failure messages now name the
draft counts, the fields that differ and the budget's parts.

**Lesson:** speculation that learns across requests (a shared history pool, a
measured width policy) makes two identical requests different compositions;
a bit-for-bit fixture fixes the composition explicitly (rule 11), and a test
cap must reach every decision it bounds, not only the guard that checks it.

## RE-113: A cleanup removed the Sparks' test references and most staged test inputs, and nothing said so for two weeks  (2026-12-16, status: worked-around)

Environment: both Sparks, `~/.local/share/llmp/`. Observed 2026-12-16: `references/`
held almost none of the inputs `models` tests read, and the shared store lacked
many pinned artifacts. On both hosts `artifacts/` was created at 2026-11-30 23:43:30,
within a second of each other, shortly after the M3.5 closeout, which fits one
cleanup run over both hosts; no job record survives to prove what removed them.
Expected: `references/` is a standing store that no slice or milestone cleanup touches.

Still lost: `qwen2-oracles/corpus256.i32le` (pinned `095ed5e2`, no recorded offset). M6 fix
batch 13 could not reconstruct it: the first 256 Qwen2.5 tokens (the fixture's own
`tokenizer.json`, `c0382117…`) from every character offset of the M3.6 baseline corpus
(`55381941…`, rebuilt from `1facc957`), or a 255-token prefix plus a token cut short, never hash to
`095ed5e2`; the same search finds `natural-43` at its recorded byte 403006. So
`Corpus256Scores*` now take the first 256 IDs of the committed ExLlamaV3 fixture
(`exl3_reference/{40,45}.json`, D2's passage 100004; IDs `1c69e341…`) and are judged against that
reference's NLLs for the same 255 targets under D2's bounds (see RE-156).
Also still lost (open as M6 F76): the Gemma 4 `m35-p3a3-gemma4-{26,31}-hfq` encoder goldens
(`VisionEncoderGpuGemma4`'s quick-GELU truths; `-hf` is read by no test), and
`qwen-q4-head/operand-fixture-v3` with its parent artifacts and `qwen-device-masks/inputs`.
Restored 2026-12-19 (M6 fix batch 14, `m6-fb14-g4` on `spark`, then copied to `spark-b`): the
`-hf2qat` goldens, rerun by the committed recipe (`vision_mtmd_golden.sh hf-encode`/`pack-hf`,
`VARIANT=qat`, `llmp-hf-reference:20261103`, the archive read-only), equal the pinned
`9a7965eb…` and `2920211b…` byte for byte, beside their committed `provenance.json`. The `-hfq`
reruns do not: their generator (`cb6e791b`, never committed) predates `--write-pixels`, and repacked
without the pixel tensors and with the committed settings they have the pinned sizes but other
bytes (`b1420139…`, `13e8f46a…` for `a5dc5154…`, `643d2f48…`), so their rows most likely differ: a quality
re-gate against the committed provenance, not a re-pin (the reruns stay in `spark:~/src/m6-fb14-g4/out`).
Restored 2026-12-17 (M6 F23): `qwen-image-2.1/native/ref1`, regenerated on `spark` by the
committed recipe (`docs/experiments/qwen-image-native/README.md`: the unmodified
`image-reference/Dockerfile` rebuilt as `llmp-image-reference:20260922`, image ID
`sha256:ee772c98…`, not the lost `700d6668…` (a rebuild's layers and timestamps differ);
every pinned package in `requirements.txt` matches
`pip freeze`; `Qwen/Qwen-Image-2.1@790c9263` staged for the run and removed after),
then copied to `spark-b`. `reference.py` itself checks the image against the
baseline: `pixels_match_baseline` true (RGB SHA-256 `7d00b052…`), 14 dropped
tokens, CUDA peak 51.3 GB. `latents_init.bf16` is
`eb7333893ca0409a100955e5305482bb9de8225ee3c21d33fd01fd6c16c042bd`, equal to the
digest recorded in swap.md, m35-component-numerics and m3-final-swap; all 102
files match `reference.json`'s hashes (`reference.json` itself,
`5074ca49…`, carries run timings and so differs per run). The standing
test inputs on both Sparks are 104 files in `ref1/`.
With `ref1` back, `ImageGenerationGpu` runs again on `spark-b` (it skipped as `reference
absent` before) and fails 6 of 7 cases at current main (`~/src/llmp-m6-mb`; the seventh,
`ImportedQ4…`, skips: its Q4_K_M artifact is absent): four with `image source index identity
differs`, one with `the grown workspace is not where the active model puts it`, and
`PublishedCompositionMatchesFrozenPixels` with pixels `5b50e57c…` against the frozen
`c516212f…` (pinned 2026-11-30, when the suite was 11/11). The noise equals its recorded
digest, so these come from code since the pin, not from the restored input (fixed by M6 F42: RE-124; 6 of 7 pass on `spark-b` at main `3760f43a`, the Q4 case skipping as model absent, job `m6-fb13-img`).
Restored the same day, `chat-templates/` on both Sparks (38 templates, 696 of 722
renderings, as the README records; `ChatCorpus` 4/4 pass): fetched on the workstation
(the Sparks lack the tokenizer-reference venv: transformers 5.12.1, Jinja2 3.1.6,
Python 3.12) with the four `local` entries' templates read from the archive's GGUF
headers and `spark`'s `Qwen3.8-Flash-Next-NVFP4@925d7be6`. The recipe was broken:
`collect.py fetch` took each repository's head, not its pinned revision, so six
templates came back different from the corpus (`qwen3.8-flash-next`, `qwen3.8-27b`,
`gemma-4-26b-a4b-it-fp8`, `mistral-small-4-119b`, `phi-4`, `smollm3-3b`), and the
removed `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` repository failed its metadata call.
`collect.py` now pins every entry's revision (`PINS`), falls back to the local
checkout for a removed repository, and reads `HF_TOKEN` for the metadata call only.
All 38 SHA-256 prefixes equal the README's table.
Restored 2026-12-17 on both Sparks from their committed recipes, tensors byte-equal to
the committed provenance: `m35-audio3-e4b-hf` (`vision_mtmd_golden.sh hf-encode`/`pack-hf`)
and `m35-p4-audio-hft`, `-hft2`, `-hft3` (`audio_gemma4_golden.sh`). The recipe's
regenerated `settings.json` lacks three keys the committed provenance records
(`attn`, `history`, `instruction_first`), so the committed provenance was installed.

Impact: affected tests failed or skipped, but `models` tests run by touched group,
so later slices did not see it. Restoring took reference reruns, and some inputs
had no runnable recipe: a golden whose provenance pins only a hash is not
reproducible unless the input's selection (offset, seed, capture command) is
committed with it. Commit the command and every input choice in the change that
pins the hash. Cleanups delete only paths their own slice created, never
`references/` or a subdirectory of it
([workflow-reference.md](workflow-reference.md), "Generated references").

## RE-112: `swap-table` fails its exactness check with adaptive drafting on, and budget caps below startup's host allowance refuse to start  (2026-12-16, status: worked-around)

`llmp_swap_pager swap-table` compares each continued step's logits with the
unswapped continuation bit for bit. A GGUF model on a qualified recipe has
history-copy drafting on by default (`history_rows = 7`), and a Gemma 4
safetensors pair drafted too; the drafter's composition differs between the
two runs (`steps/drafted/accepted 5/10/10 against 14/10/1`), so the logits
differ and the table exits 1 though the swap is exact. Set
`history_rows = 0` (and `speculation = false` where a drafter attaches) in
each model's settings for swap measurements. Separately, `--budget-bytes`
(`diagnostic_budget_cap_bytes`) below the startup host allowance fails with
`invalid startup host allowance or execution cap` (`memory_guard.cc`): the
automatic startup's parser loan (about 9 GB) must fit under the cap first,
so small models cannot be put under switch pressure that way. Tests set
`ServingOptions::diagnostic_startup_host_bytes` (32 MiB) beside a small cap;
`llmp_swap_pager` has no such flag, so its pairs need a cap above the loan.
Size a cap from an uncapped run's occupancy (M6 P2).

## RE-110: The startup kernel micro-tuner raced again on every start, so a restart could refuse every kept conversation  (2026-12-16, status: fixed)

**Environment:** `spark`, GB10, main `5d2c3dac4` plus F8's test changes;
Gemma 2 v1 store; `GemmaEngineServingGpu.JoinedPromptsPastTheRingKeepHeadsStateAndRestartExactly/gemma2`
(label `models`), intermittent since M3.7's micro-tuner (`59476fea7`).

**Observed:** the case failed about one run in three, at "history after
restart" (the kept branches were empty) or on heads and state between two
servers. The server log said `slot N's kept conversation was refused: a kept
conversation's record: another build wrote it`. A per-server dump of
`<state>/tuning/kernels/` showed why: each start raced the layer-0 shapes
again (wall-time medians of four runs, a 1.03× bar, a 50 ms budget) and
merged the result into the cache. On this model the `mma_gqa2` attention
candidate sits on that bar, so it won on some starts and not on others. The
declared tuning is hashed into the execution identity (since `f0ca7ef49`),
and that identity is part of a kept record's build. Ten runs with autotune
on failed three times, every time with no winner on server 2 and the
attention winner on server 3 (job `m6-f12-t2`). Six runs with autotune off
all passed. The F8 runs' head and state mismatches between servers 1 and 2
are probably the same class, though they did not reproduce here. The test
cleared the state directory between servers, so each server raced anew, and
a winner at a row count a joined wave uses (256) would change the prefill's
bits. In these ten runs the servers differed only in winners the prefill does
not use.

**Fix:** the cache is keyed by workload too (`AutotuneWorkloadDigest`: the
stage policy, layer-0 shapes, rows and bar; format v2). A workload that was
raced keeps its result, including "no winner", and later starts reuse it
without racing. A start declares only its own workload's winners, no longer
every model's in the shared file. The engine suite's `ClearStorage` keeps
`tuning/kernels`, as a restart on the machine does.

**Lesson:** anything timed at startup that feeds an identity, a cache key or
a kernel choice has to be recorded and reused, not re-measured. Otherwise
restart exactness and kept state depend on noise. A frozen-digest test that
races in a fresh state directory still depends on the race (RE-105).

## RE-107: `llmp-runtime`'s log-probabilities differ between fresh runs of the same requests because two timed choices differ, and literal completions never reuse state  (2026-12-17, status: worked-around)

On GB10 (`3c1be7502`, Qwen2.5-0.5B FP16 and EXL3 4.0), the same chat requests
sent to a fresh process with a fresh data directory give the same greedy tokens
but different log-probabilities: up to 3.4e-2 nats on the top token of an EXL3
response after a model switch and reuse, 1.1e-3 on FP16 (M0e). The RTX 3080 Ti
(sm_86) shows the same, up to 6e-2 nats on FP16 (F20).

**No kernel is nondeterministic.** With the startup kernel micro-tuner off
(`--no-autotune`) and history-copy drafts off (`history_rows = 0`), four fresh
processes gave bit-identical log-probabilities (top 20, every position) for
every request of M0e's switch schedule: FP16 A1, A2, A3, EXL3 B, FP16 R
reusing 5,795 tokens (F20, sm_86). Two choices made from wall-time
measurements change the composition between processes:

- **The startup micro-tuner** races layer-0 shapes for about 50 ms (4 timed
  replays) and keeps a challenger 1.03x faster. Three fresh starts chose
  `ggml.mul_mat.mmf` once (1.10x) and `llmp.decode.vector.f16.dense` twice
  (1.20x, 1.12x) for FP16's one-row 896x896 product, so decode rows differed
  from the first decoded token. At `3c1be7502` a saved `state/tuning/` did not
  pin it: every start raced again and merged its winners into the cache.
  F12 makes a workload's recorded result final, so a seeded
  `state/tuning/kernels/` pins it.
- **History-copy drafts** (on by default for these stores) choose a plain or a
  verify step, and how many drafts, from measured verify costs
  (`DecodingOrchestrator::HistoryPrefersPlain`, `VerifyWidthSelector`).
  Verify rows are not one-row decode's bits without `exact_verify` (D-092,
  qualified only on Gemma 3/4 GGUF). With the tuner off and drafts on, A1
  first differed at decode position 99; with both on, at position 1.

The adaptive `prefill_chunk` probe is a third timed choice; it did not act in
these sequences (one prompt of 2,048 tokens or more per model and process).

**Workaround:** a comparison that must be exact fixes the composition: the
tuner off or its record seeded (with F12), `history_rows = 0` (or
`exact_verify` where qualified), `prefill_chunk` set. Otherwise compare within
the measured floor
([equivalence](experiments/m6-acceptance/equivalence.md#nondeterminism-floor)),
which is the timed policies' spread, not kernel noise. Regression:
`ChatLogprobsServingGpu.FreshServersAtAFixedCompositionScoreBitForBit` (two
fresh servers, a 2,565-token turn then a turn keeping it, bit for bit; with
the two choices left on it failed 3 of 3 times on FP16 and 1 of 3 on EXL3).

Also: `/v1/completions` requests reuse no prefix (`service_cohort.cc` sets
`reusable` to 0 for a literal request) and report `cached_tokens` 0, so a
retention or reuse experiment driven through it silently measures
recomputation. Use the chat route (it takes `logprobs` and `top_logprobs`).

## RE-106: Model tests that pin an artifact's `manifest.json` bytes break on the next re-import  (2026-12-15, status: worked-around)

**Environment:** `spark`, shared v1 artifact store, Qwen3.8 `models` tests.

**Observed:** after re-imports, the Qwen3.8 serving tests failed their fixture
preflight on all three `manifest.json` size/SHA-256 pins, while the artifact IDs,
`index.json` and kept `meta/*` files were unchanged.

**Expected:** this is by design. The manifest records the importer build and the
produced files' digests, which the artifact ID excludes (D-138,
`src/artifact/identity.h`), so a re-import keeps the ID and replaces the manifest.

**Impact:** a test must not pin `manifest.json` bytes or exact size. Name the
artifact by ID (open checks the manifest against the ID and `content.sha256`),
pin kept source files when the model inputs matter, and only bound the manifest
where a preflight needs a size. A manifest pin also pins `spec.json` through its
digest: a test whose host-memory allowance assumes the spec's size pins or bounds
`spec.json` itself.

## RE-105: A bit-for-bit comparison of two requests broke silently when cross-request history drafts arrived; Gemma frozen digests went stale for two weeks  (2026-12-16, status: fixed)

**Environment:** `spark`, GB10, main at `c80403980`; Gemma 2 2B Q8_0, Gemma 3
4B QAT Q4_0 and Gemma 4 26B-A4B / 31B GGUF v1 stores;
`GemmaNativeV1ServingGpu` (Gemma 3, 26B-A4B, 31B) and `GemmaEngineNativeV1Gpu`
/ `GemmaEngineServingGpu` (Gemma 2, Gemma 3), label `models`, which no slice
ran between M3.5's closeout (2026-11-30) and M6.

**Observed:** all six `GemmaNativeV1ServingGpu` cases failed, as did Gemma 2's
frozen-digest case (`gemma_Gemma2.json`) and `GemmaEngineServingGpu`'s
`PlainTokensAndRowsAgree…`, `HeadsTokensAndRowsAreTheSame…` and
`SnapshotSpill…`. Three separate causes:

- *Approved recipe:* M3.7's `31d308719` lifted Gemma 4's bounded 1,024 /
  256-row prompt chunks to the engine's 4,096 and updated
  `gemma4_serving_gpu_test` and `model_settings_test`, but not this test's
  profile, so Start refused "changed the approved execution recipe".
- *Bit-for-bit request comparisons:* the publication check compares a
  host-headed and a device-token request of the same prompt, and the engine
  suite compares requests and servers. History-copy drafts are on by default
  for these stores (qualified GGUF Gemma 3/4 since `c6f1a75f3`, 2026-11-06;
  `abfdd3e84`, 2026-12-10, added Gemma 2 and broadened qualification). They
  propose from a request's own history and, since `46885f974` (2026-12-09),
  from earlier requests' histories in the cross-history pool. Request 0's
  19-token prompt has no repeat and the pool is empty, so `SpeculatesFrom`
  finds no proposal and it decodes plain. Finishing it publishes its history
  (`PublishCrossHistory`), so request 1's identical prompt matches and runs a
  2-row `kVerify`. The engine suite's prompts repeat a six-token seed, so they
  also match their own history. Verify rows are not bit-identical to one-row
  decodes, because `exact_verify` is off by default (D-092). The prompt state
  was equal; the generated rows' KV differed (layer 0: one byte of row 19, the
  verify's first row). Running the host-headed request twice failed the same
  way, so publication was never at fault. A per-step plan-key trace (phase
  `kVerify`, rows 2, at past 19) showed it.
- *Frozen digests:* kernel changes moved the bits. Gemma 2's and Gemma 3's
  tokens and histories still match; heads, rows and states do not. Gemma 4
  31B owner 1's four greedy tokens flipped back to `506,3640,4184,563` (its
  2026-11-08 to 11-30 value; a near tie that has flipped before). Bisect on
  Gemma 3 (the 11-30 base still matches on today's stack): decode rows moved
  in `f1495463f..627f69ce0`, narrowed to `b1e748d05..5ca9b8e53` (M3.7,
  2026-12-02/03, 33 commits; `1087382a1` `llmp.vecq.siblings` and
  `142695753` fused RmsNorm→Q8_1 are the likeliest, neither confirmed).
  Prefill heads moved in `627f69ce0..d52ce4153` (2026-12-04 to 12-08, 132
  commits across M3.7 and M3.8, including `fa0fc26c0`'s GGML b13046 refresh).
  The bisect stopped there because Spark queues were saturated. With the old
  1,024 / 256 chunks forced, Gemma 4 still differs, so the chunk lift is not
  the cause. The startup micro-tuner is not the cause either: the same
  digests come back with autotune on and off.

**Fix:** the profile takes 4,096. The publication check and the
`GemmaEngineServingGpu` fixture pin history drafts off (`history_rows 0`), so
that both sides decode plain. That fixed the publication check and, in the
engine suite, `PlainTokensAndRowsAgree…`, `HeadsTokensAndRowsAreTheSame…`,
`SnapshotSpill…` and the `max_tokens`-early abort. `CheckPromptPublication`
now documents that its caller must fix the composition.
Independent quality checks on the recording tree:
- Gemma 4 26B-A4B and 31B: `Gemma4EnvelopeServingGpu`'s joined-prompt gates
  against llama.cpp pass (job `m6-f8-q1`, 4/4).
- Gemma 3: `InjectedRowsGpu.Gemma3ImageMatchesLlamaCppMtmd` passes against
  llama.cpp mtmd's teacher-forced scores (`bounds-d3a.json`; one chunk: 51
  rows, greedy agree 48, hard 2, mean |ΔNLL| 0.049). So does
  `VerifyEquivalenceGpu.VerifyRowsMatchDecodesAsTheReferenceBatchesMatch/gemma3`
  (job `m6-f8-q23`).
- Gemma 2: G4's pin re-qualification gate
  (`docs/experiments/m35-g4-fa-accumulation/qgate/gate.sh`, committed
  `bounds-short-gemma2.json` unchanged) passes on main `5d2c3dac4` (fix F13,
  job `m6-f13-gate2`): 5/5 geometries against llama.cpp v0.6.0 `d8123504` and
  5/5 against b13043 `6606b17d`, |PPL delta| <= 0.33% (bound 2.0%), mean
  |ΔNLL| 0.034-0.038 (bound 0.047), 0 hard mismatches. Its inputs had to be
  re-staged: the GGUFs from the archive, the corpus, and the IDs regenerated
  with the committed `collect_reference.cc` (the original IDs' hashes were
  never recorded).

A second recording process gave the same digests.

**Lesson:** an exact check between two *requests* (not one request's rerun at
a fixed composition) also depends on every adaptive policy and shared pool
that acts between them. Pin the policy, or compare with `exact_verify` on. A
frozen-digest test that no slice runs goes stale silently. Its `models` group
belongs in the slices that move kernels.

## RE-104: Universal `spark-native` test builds OOM under 32–72 G `spark-job --mem` caps  (2026-12-15, status: worked-around)

**Environment:** `spark`/`spark-b`, `spark-native` preset at its default
GPU-agnostic architecture list (universal SASS + PTX, D-143), test targets
such as `verify_equivalence_gpu_test` built in `spark-job
--gpu-functional`/`--shared` jobs capped at 32–72 G.

**Observed:** the build is OOM-killed inside the cap (the debug runs behind
RE-103 lost several jobs to it). Each NVCC unit compiles every architecture,
so a parallel build's peak is several times the narrowed build's.

**Workaround:** iterate on a narrowed build tree
(`-DLLMP_CUDA_ARCHITECTURES=121`, kept per checkout) and lower
`CMAKE_BUILD_PARALLEL_LEVEL` (8–10 fit 40–48 G); leave the universal build
to the slice's final checks, sized from `spark-job report` peaks.

## RE-103: Exact verify (D-092) silently lost bit-identity: a measured-winner decode kernel not registered row-invariant, and a GGML launcher whose block size follows the token count  (2026-12-15, status: fixed)

**Environment:** `spark`, GB10, main at `ee2b9254e` (reproduces back to
`11ede2a46`), Gemma 3 4B and Gemma 4 26B-A4B/31B GGUF stores,
`VerifyEquivalenceGpu.ExactVerifyRowsEqualDecodesBitForBit`.

**Observed:** exact-verify rows differed from their one-row decode steps
(Gemma 3 from p 1, largest |dlogit| 6.7; Gemma 4 26B 23.4, 31B from p 0).
Two causes, both arriving after the slice VQ proof (2026-11-14):

- decode took `llmp.vecq` (and its siblings and GLU fusions) as the startup
  micro-tuner's measured winner, but VecQ was registered `row_invariant =
  false`, so the verify plan fell back to `mmvq_rows`, a different reduction.
  The registry's measured winner also matched rows exactly, so a verify at
  4 rows never saw decode's 1-row winner, and the measured fusion ranks
  (`measured_ranks.h` `VecQGluRow`) declined `llmp.vecq.glu` at the verify's
  row count (Q4_0 at 6–8 rows, wide Q4_K 5–8, wide Q6_K 3–8) where decode's
  one row kept it, so 5- and 7-row verifies took GGML's fused MMVQ GLU;
- GGML `b13046`'s `rms_norm_mul_rope_cuda` launches 256 threads for one
  token but 64 for several at D ≤ 256 (another reduction order). At p 0
  attention returns V whatever Q and K are, so the error hides at the first
  row and appears from p 1 on.

**Fix:** VecQ products are row-invariant under `SetVecQOneToken` (each
token takes the one-token configuration) and lowered so in row-invariant
plans; a row-invariant query takes its one-row step's measured winner
and is ranked and fused as that step is (`registry.cc` `HasMeasuredWinner`,
`DeviceRank`; `fusion_ranks.cc` `FusionPreferenceFor`); ggml patch 0032 adds
`one_token_launch`, which the lowering sets on a row-invariant plan's
norm/RoPE (`SetNormRopeOneToken`). Kernel-level guards:
`GgmlExtOpsTest.DecodeQ8ProductsGiveEachTokenItsOneTokenSums`,
`NormRopeOneTokenLaunchGivesEachTokenItsOneTokenRow`,
`CapabilityTest.ARowInvariantQueryTakesItsOneRowStepsMeasuredWinner`,
`FusionRanksTest.ARowInvariantQueryTakesItsOneRowStepsPreference`.

**Lesson:** a kernel registered `row_invariant = true` must be invariant
at every token count it accepts, including after a GGML refresh (grep the
launchers for `nchannels == 1`/`ncols_dst` choices); a new decode-only
fast path needs its row-invariant form or the verify silently diverges.
Only the model test catches it, so run the exact-verify tests after any
GGML bump or decode-kernel change.

## RE-102: A joined-versus-solo gate's reference spread must cross the same kernel boundaries the joined arm does  (2026-12-15, status: worked-around)

**Environment:** `spark-b`, GB10; `DenseDecoderServingGpu` Llama 3.2 1B Q8_0 and
Q4_K_M ([m6-dense-joined-spread](experiments/m6-dense-joined-spread/README.md)).

**Observed:** the joined arm's KL(solo ‖ joined) exceeded twice llama.cpp's spread
(1.23e-3 > 5.35e-4) from Track 2T (2026-11-27) on, unnoticed until M6. Joining the
test's 7- and 8-ID prompts into one 15-row step moves the full-width prompt
projections from Q8_1 MMVQ to Q8_1 MMQ (llama.cpp's own 8-row crossing; the pinned
llama.cpp gathers the requested output rows before the last layer's FFN and the
output head, so those stay narrow); a few Q8_1 activation roundings flip and the
difference compounds through the KV state. The reference had been taken from 2-row against 4-row
probes, both below the crossing. Decode-side suspects (the owner D64 split-K
attention, `llmp.vecq`/`rms_norm_mul_q8` row variants) moved nothing.

**Expected / fix:** take the reference on the axis the test crosses: llama.cpp's own
solo-against-joined runs of the same prompts (`batch_sensitivity joined`; its
spread is 9.3e-4 to 1.0e-3, the same as ours). When a policy changes how rows are
grouped (prompt joining, chunk sizes, wave widths), re-check every agreement gate
whose reference was measured on the old grouping. To bisect such a gate, first rerun
with `ServingOptions::diagnostic_prompts_alone` and print per-row KL: row 0 is the
prompt step.

## RE-101: Speculative arms that differ only in an owner's result kind do not run the same verify  (2026-12-15, status: wontfix)

**Environment:** `spark`, Gemma 4 26B-A4B (`gemma26`) with `gemma26-assistant`, two owners
(greedy, sampled) in one speculative wave,
`GemmaEngineNativeV1Gpu.MixedGreedyAndSampledSpeculativeVerifyMeetsReferenceAndMeasuresTiming`.

**Observed:** the homogeneous arm (the greedy owner returns rows) and the mixed arm (it takes a
device token, `Batching::mixed_greedy`) drafted 3 and 7 tokens an owner in their first wave, and the
drafts differed from one run to the next. The policy pads, snaps and chains a device-greedy owner's
verify (`src/engine/decoding.cc`, the `w.greedy` branches) and picks verify widths from measured
step times (`ObserveVerifyCost`), so the joined verify's rows, both owners', sum in another order.
Gemma 4 26B-A4B is chaotic under that (llama.cpp's own ubatch 4 against 1: 17% argmax changes, 8%
hard, KL up to 13.8), so tokens, drafted counts and the sampled owner's rows parted by token 8 to
11; a teacher-forced prefill at both arms' choices showed near ties or llama.cpp's own spread.
Expected by a test written when both arms drafted alike: bit equality.

**Impact:** never hold two speculative arms with different result kinds, or two runs of a
timing-adaptive policy, to each other bit for bit. The test now scores each arm, 24 rows an owner,
against llmpalooza's own single-owner prefill of the committed tokens (an internal consistency
reference, not an independent truth), with rates and bounds from the independent llama.cpp golden
(`batch_sensitivity.json`, gemma26 `below_window`, plus `bounds-v2.json`'s parity extras;
`hard_extra = 2` is an absolute small-sample slack, as it was on 1,024 rows, not a rate).
Independent quality coverage stays in the golden tests. Exact checks stay for invariants: each
owner's history is its prompt plus its tokens, a sampled token lies within its row's top-k, and
fixed compositions (`row_invariant` mode) match.

## RE-100: A GGML lowering bound into exactly its measured extent refused its own provisional placement  (2026-12-15, status: fixed)

Environment: `spark-b`, GB10, `components_catalog_gpu_test`
(`KdaFusedPipelineEndToEndMatchesReferenceOnGpu`, `decode_t1`), which binds
each step into exactly the extent its measurement reported. Observed:
`the activations (46080 bytes) exceed their region (43776 bytes)`; the same
lowering with any larger region reported 43776. `Lowering::Run` binds twice:
a descriptor-only provisional binding of the logical placement before
`EmitSchedule`, then the physical placement of the emitted schedule.
Fusions that absorb nodes (`llmp.kda.owners_step_fused`, 1f6b1ea0) shrink the
physical placement below the logical one, and the provisional binding checked
the real region against the larger, never-funded logical extent. Callers with a
generous region (a whole workspace) never saw it; an exactly funded one
(per-model workspaces) would. Fix: the provisional binding places activations
from the measurement's placeholder base (`kDistinct`) and checks no region,
so a binding emits the schedule its measurement emitted and funded; the
finalized binding alone binds and checks the real region (bank-attention
checks moved after it). Because the schedule's aliasing decisions (a selected
vector product's disjoint operands, fusions declined on an overlap) now see
placeholder activations apart from every caller address, the finalized binding
also refuses a weight, weight part, state, save or commit input that overlaps
the activation extent it binds: those decisions hold physically only then. Related drift found in the same sweep: `lower.cc`
moved the strided-batched F16 cuBLAS route to `M >= 2` (1b012a8b) while the
cuBLAS launcher's mirror kept `M >= 9`, so planned F32-input products at
`M` 2..8 were refused at launch; both now read one predicate
(`StridedBatchedF16Gemm`, validate.h). When a selection rule has a launch-side
mirror, share the predicate rather than copying it. The 2..16-column route had been
timed with F16 activations only. With F32 activations, interleaved per-kernel
timing on `spark-b` (GB10; 8-10 alternating rounds of 200 launches; medians,
microseconds) measured cuBLAS, with its F16 conversion of the activations,
behind the device's MMF selection on nearly every shape up to MMF's 16 columns:

| K x N x batch | M | cuBLAS | MMF | MMF + Permute/Cont |
| --- | --- | --- | --- | --- |
| 192x512x64 (GLM-5.3 W_kb) | 2 / 8 / 12 / 16 | 47.6 / 22.6 / 26.4 / 26.6 | 12.3 / 14.3 / 16.4 / 18.4 | - |
| 512x256x64 (GLM-5.3 W_vb) | 2 / 8 / 12 / 16 | 22.5 / 22.4 / 25.0 / 26.6 | 14.3 / 16.4 / 20.3 / 22.4 | 18.4 / 20.5 / 24.6 / 27.3 |
| 512x128x128 (DSV3 W_vb) | 2 / 8 / 12 / 16 | 20.6 / 35.6 / 27.2 / 45.7 | 14.3 / 27.0 / 20.5 / 23.7 | 16.9 / 34.3 / 26.7 / 34.0 |
| 512x128x16 | 2 / 8 / 12 / 16 | 8.2 / 8.2 / 8.2 / 8.3 | 4.1 / 5.6 / 6.1 / 6.1 | 6.2 / 8.1 / 9.8 / 10.0 |
| 512x512x8 | 12 / 16 | 9.9 / 10.3 | 8.2 / 8.2 | 12.3 / 12.3 |
| 1024x1024x8 | 2 / 8 / 12 / 16 | 20.5 / 22.7 / 24.2 / 24.3 | 19.9 / 22.6 / 26.9 / 28.6 | - / - / 31.0 / 32.8 |
| 1024x1024x16 | 12 / 16 | 128.9 / 132.6 | 120.8 / 122.5 | 125.7 / 132.6 |
| 4096x1024x8 | 2 / 8 / 12 / 16 | 259.0 / 256.7 / 297.7 / 304.8 | 254.8 / 260.2 / 281.1 / 286.9 | 259.1 / 265.7 / 287.0 / 293.5 |

The `mmvf_rows` kernel the lowering chose at 2..8 columns before 1b012a8b
was slower than both (47-227 us on the MLA shapes). F32 activations therefore
keep the device's MMF selection up to its 16 columns. Where the product is
followed by the Permute+Cont that a strided cuBLAS product writes directly
(W_vb), the fold decides past 8 columns: with it, cuBLAS measured 1.0-1.35x
MMF plus the copy at batches of at most 16, a tie at 64 (0.98-1.03) and
0.74-0.98x at 128, and up to 8 columns MMF plus the copy won at every batch
(0.75-0.98x), so the lowering folds onto cuBLAS past 8 columns at batches of at
most 16. Measured but not encoded: 1024x1024x8 at 9..16 columns, where cuBLAS
leads MMF alone by 8-18% while its neighbours (512x512x8, 1024x1024x16,
2048x1024x8) favour MMF or tie, so no shape class was found. F16 activations
keep cuBLAS from 2 columns (the GLM-5.3 wave's measurement).

## RE-099: A host's older `ctest` fails on this tree with `Unknown CMake command "discover_tests"`  (2026-12-15, status: worked-around)

**Environment:** `spark-b`, a `spark-native` tree configured by the SDK's CMake
4.4.3; the job step ran a bare `ctest --test-dir build/spark-native -R boundaries`,
which resolved to Ubuntu 24.04's `/usr/bin/ctest` 3.28.3.

**Observed:** CTest stopped reading the tree at
`tests/toolchain/gtest_contract_test_*_include.cmake:2 (discover_tests)` and ran
nothing. It looked like a partial build; it is not: CMake 4's
`gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)` writes a `discover_tests()`
call, a CTest command new in 4.4 (`Help/command/discover_tests.rst`:
`versionadded:: 4.4`) that older CTests do not know. The SDK's
`ctest` (`<sdk>/bin/ctest`) lists and runs `smoke.boundaries` in the same tree.

**Workaround:** run the SDK's CTest: `mise run test -- <preset> --locked -- -R …`
(tools/build calls `<sdk>/bin/ctest`), or that binary directly. The top-level
CMakeLists.txt adds a test include file that stops a CTest older than 4.4 at once
with the path of the CTest to run.

## RE-098: The 2026-12-07 llama.cpp and ExLlamaV3 reference images need writable, executable kernel caches on GB10  (2026-12-15, status: worked-around)

**Environment:** `spark`, GB10, `llmp-llamacpp-reference:20261207` (b13043) and
`llmp-exl3-reference:20261207` (ExLlamaV3 v1.7.1) run read-only with a `--tmpfs /tmp`
(slice M0a, [m6-acceptance](experiments/m6-acceptance/README.md)).

**Observed:** with `CUDA_DISABLE_PTX_JIT=1` (the M0 reference cycle's setting), the
llama.cpp child aborts on its first graph: `CUDA error: PTX JIT compilation was
disabled` in `ggml_cuda_kernel_can_use_pdl` (`cudaFuncGetAttributes`): this build
JIT-compiles some kernels' PTX on GB10. ExLlamaV3's first job fails with
`ImportError: …/.triton/cache/…/cuda_utils….so: failed to map segment from shared
object`: Triton builds into `$HOME/.triton`, and Docker's `--tmpfs` is `noexec`.

**Impact / workaround:** without a persistent cache every llama.cpp child load
JIT-compiles again, inside a timed switch. `tools/m6_reference.py` mounts one kernel
cache directory (`--kernel-cache`) as `CUDA_CACHE_PATH` for llama.cpp and
`TRITON_CACHE_DIR` for ExLlamaV3, populated before timing and kept across trials
(kernel caches, not state, per retention-policy.md "Arms").

## RE-097: `llama-server b13043` emits `[0, 0, ...]` on `Mistral-Small-4-119B-2603-MXFP4_MOE` and crashes at `mmq.cuh:1496` on `Inkling-2-Mini-GGUF` 8K prefill and `Bolt-24GB-GGUF`  (2026-12-11, status: open)

- **Environment:** DGX Spark GB10 (`sm_121`) running reference `llama-server b13043` (`llmp-llamacpp-reference:20261207`) during M3.10 ABBA qualification.
- **Observed:**
  1. On `unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721` (`MXFP4_MOE`), `llama-server b13043` completes requests without error but emits degenerate `[0, 0, ...]` token sequences (invalidating it as a reference for `MXFP4_MOE` in b13043; `mistral-small-4-119b-mxfp4_moe` stays qualified against `llama.cpp v1.0.0`).
  2. On `unsloth/Inkling-2-Mini-GGUF` (`@8078d149` and `@ea0c79b2`, `UD-Q8_K_XL`) 8K prefill and on `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF@e0fecb69`, `llama-server b13043` aborts with a CUDA kernel assertion / illegal memory access at `ggml/src/ggml-cuda/mmq.cuh:1496`.
- **Expected / impact:** Reference `llama-server b13043` cannot serve as an ABBA comparator for `Inkling-2-Mini-GGUF` or `Bolt-24GB-GGUF` (so those GGUF checkpoints are tracked as `SCREEN_ONLY` / llmp-only measurements until an upstream GGML/llama.cpp fix lands), and `Mistral-Small-4-119B-2603-MXFP4_MOE` retains its prior `llama.cpp v1.0.0` qualification. Logged in [docs/upstream/ggml.md](upstream/ggml.md).

## RE-096: GGML `flash_attn_ext_f16_process_tile` omits `__syncthreads()` at combine loop exit, causing multi-tile Stream-K shared-memory WAR race  (2026-12-11, status: worked-around)

- **Environment:** DGX Spark GB10 (`sm_121`) and NVIDIA GPUs running GGML b13046 (`fattn-mma-f16.cuh`) or llmpalooza's `src/kernels/ggml/fattn_mma_q16.cuh`.
- **Observed:** `Clef-Q8_0` (`D = 256`, `GQA = 6`, `ncols = 64`) intermittently produced `non-finite logit` during multi-tile Stream-K flash attention. At the end of the `k00` combine loop in `flash_attn_ext_f16_process_tile`, `if (np > 1 || nbatch_combine != DKQ/2) { __syncthreads(); }` skips the barrier when `np == 1 && nbatch_combine == DKQ/2`, allowing fast warps to advance to the next Stream-K tile and overwrite shared memory (`tile_Q`) before slower warps finish reading it.
- **Expected / fix:** Unconditional `__syncthreads()` at the end of the `k00` combine loop in both `third_party/patches/ggml/0030-llmp-fattn-process-tile-sync.patch` and `src/kernels/ggml/fattn_mma_q16.cuh`. Logged in [docs/upstream/ggml.md](upstream/ggml.md).

## RE-095: Workstation agent daemon cgroup caps memory at 32 GiB and parallel CUDA builds OOM-kill the daemon  (2026-12-10, status: worked-around)

- **Environment:** x86-64 Ubuntu 26.04 workstation (61 GiB physical RAM, 0 swap), running agents under `antigravity-cli-daemon.service` (user systemd unit with a 32 GiB cgroup `MemoryMax`), plus `/tmp` mounted on a 31 GiB `tmpfs`.
- **Observed:** Running two parallel `nvcc`/`clang++` CUDA builds (`cicc`/`ptxas` at unconstrained `-j`) inside the daemon's cgroup spiked unit memory to `31.9G` and triggered the kernel OOM killer (`antigravity-cli-daemon.service: Failed with result 'oom-kill'`, killing and restarting the daemon and all active subagent background tasks), even while the host had 28+ GiB RAM free. Separately, killed/aborted `nvcc` runs left ~25 GiB of orphaned `tmpxft_*` files in `/tmp` (`tmpfs`), causing subsequent `nvcc` runs to fail with `Disk quota exceeded` and eating host RAM.
- **Workaround / rule:** On the workstation, run at most **one** heavy CUDA build at a time, cap build parallelism at 8 compile processes (`CMAKE_BUILD_PARALLEL_LEVEL=8` / `-j8`, and `-DLLMP_CUDA_THREADS=1`; owner 2026-12-17 at 6, raised to 8 on 2026-12-23 after `-gline-tables-only` and splitting monolithic `.cu` files reduced per-process peak RSS; nvcc's default `--threads 0` fans every unit out to all cores, so `-j18` ran ~110 `cicc` processes and a load of 117), pass `TMPDIR=~/llmp-scratch/tmp` for CUDA builds (keeping `tmpxft_*` off `/tmp` tmpfs), and periodically clear stale `tmpxft_*` files from `/tmp` (`find /tmp -maxdepth 1 -user "$USER" -name 'tmpxft_*' -mmin +5 -delete`). `tools/build` applies the job, nvcc-thread and `TMPDIR` limits by default on x86-64 hosts (2026-12-17, M6 F32; [workflow-reference.md](workflow-reference.md)); direct `cmake --build` or `ctest` runs still set them by hand.

## RE-094: A de-interleaved NVFP4 gate/up table's block scales were written in row order under a scale-atom layout  (2026-11-21, status: fixed, slice INK-4b)
Environment: the ModelOpt parameter-group reader (INK-4a) relays out an interleaved w13 with `AffinePackKind::kDeinterleavePlanes`; the expert relayout then declares the stacked table `scale_atoms`.
Observed: `indexed_parts.cc` set `scale_atoms` only on `kTransposePlanes` packs, so the de-interleave route wrote plain row-ordered block scales that the grouped GEMM read as 128 x 4 atoms: every NVFP4 gate/up product ran with permuted scales. Coherent greedy text, but Inkling's teacher-forced NLL 0.24 nats from the truth (2.5x vLLM's), flat from position 1. INK-3b's MoE gate missed it because its golden test relays out the checkpoint itself, not through the importer.
Expected / fix: the de-interleave route writes each 256-row group's two 128-row bands as atoms (`ImportRouteTest.DeinterleavePlanesWritesBlockScalesInScaleAtoms`).
Impact / lesson: a component gate on host-relaid weights does not cover the importer's layout; check imported artifact bytes against the checkpoint (numpy) before a full-model gate. Found by per-visit and per-component cuts (`inkling_visit_gpu_test`, docs/experiments/m35-ink4/README.md).

## RE-093: A W4A4 model's PPL moves with the prefill chunk more than a reference-spread PPL bound allows  (2026-11-21, status: open (owner ruled 2026-11-21: re-gate on a multi-geometry rule, slice NV4-REGATE), slice nv4bias)

- **Where:** Qwen3.8-27B NVFP4 (W4A4 MLP and head, W8A8 attention/GDN) against the BF16 truth, F10a's truth-spread
  bounds; spark, main `f189cab3`.
- **Observed:** native's depth PPL change is +2.96% to +3.67% over eight chunk sizes (64-1,024) with no step at any
  kernel-path threshold, and vLLM's own short-set PPL spans +2.23% to +4.05% over its runs; geometries that pick the
  same arithmetic give byte-identical dumps (384 = 512 rows). Accumulation-order changes flip activation-quantization
  roundings, so mean |dNLL| between two geometries (0.15-0.18) is as large as the distance to the truth.
- **Expected:** a quality bound whose PPL allowance covers the measured geometry noise.
- **Impact:** a PPL bound built from a reference's two or three geometries (two of vLLM's are bit-identical) is
  narrower than one geometry's sampling noise (block-bootstrap SE about 0.35 points on 9,215 targets), so a gate at
  one chunk size passes or fails by draw; "n512 is biased" looked like a large-M defect and cost a sweep.
- **Workaround:** sweep native over several chunk sizes before debugging a chunk-size PPL gap; judge the mean.
- **Links:** [nv4bias](experiments/m35-nv4bias/README.md), [F10a](experiments/m35-f10a/README.md).

## RE-092: A stage lease over an inactive model's weights failed as "no lease: image stage failed"  (2026-11-21, status: fixed, slice AUDIO-3)

Spark `spark-b`, `spark-native`. `MediaMixedGpu` called `VisionLlm::Encode` on a model
`Server::Start` had set up but no swap had activated, so its weight files were closed
(`PagedNode::SetActive`, engine/paged_node.h). Every page-in read of the encoder's 193
extents moved nothing (`closed_file_reads`), the request's task ended `kFailed` with no
`WorkError`, and `BeginRequest` said only "image stage: no lease: image stage failed": the
cause showed only in the server's teardown counters, so it read as a GPU fault or a bad
artifact extent. Fix: `BeginRequest` now appends "(N weight reads found their file closed:
the model is not active)" when the closed-file count grew (`WeightFilesTest.
ALeaseOverAnInactiveModelsWeightsSaysItsFilesAreClosed`); a harness that calls a model's
`Encode` or branches directly activates it first (`server_->Activate(model, parts)`), as
the request path's swap does.

## RE-091: Two `mise run test` jobs on one tree race in CMake's configure  (2026-11-21, status: worked-around, slice Q35PF)

- **Where:** spark-b, `spark-job --shared` (`-LE 'models|timing'`) beside `mise run test:models`
  functional jobs on the same worktree (`build/spark-native`, already built).
- **Observed:** every `mise run test` reconfigures before CTest, and two at once fail in configure
  with `file failed to create symbolic link ... File exists` (libyuv's generated headers,
  `lib/llmp/libswscale.so.10`, brotli and highway's `llmp/CMakeLists.txt`); the job ends rc 1
  with no test run.
- **Expected:** a configured, built tree to be safe for concurrent CTest runs.
- **Impact / workaround:** one `mise run test` (or build) at a time per tree: chain the jobs
  (`spark-job wait <previous>` as a step, or one functional job holding every models group of a
  host) rather than queuing several that spark-job may admit side by side; models-split's
  per-group functional jobs can collide with a shared set (seen) or with each other on one host.

## RE-090: An attention tile as accurate as its predecessor moves Clef GGUF decisions past their llama.cpp-agreement bounds  (2026-11-21, status: closed by an implementation-spread gate, slices DSFAIL, DSF-2, DSF-3; image 2 passes by the owner's closer-to-truth ruling (F74, F74b))

- **Where:** `DecisionServingGpu` on GB10. XM2d (806357b5) gave masked D256 prompt attention
  the 64 x 32 tile (`K256w`) when the grid holds more 64-row tiles than the device has
  multiprocessors. On Clef that is every record of about 385 rows or more (cases 1 and 3 of
  the text set, 0 to 3 of the image set). Shorter records stayed bit-identical.
- **Observed:** `ClefFlashQ80AgainstLlamaCpp` (case 1 in the batch {0,1}: 0.00543 from llama.cpp
  against a bound of 0.00423, and 0.00527 from upstream against llama.cpp's 0.00061) and
  `ClefImagesQ4KmAgainstLlamaCpp` (case 0: 0.00132 against 0.00118, and 0.00376 from upstream
  against llama.cpp's 0.00244) fail. Forcing the 64 x 64 tile on main passes both (an A/B in one
  tree). At the operator level, `K256w` is no worse: its NMSE against FP64 is 0.4-1.4% lower than
  64 x 64's on all 11 wide cases of `Fa2PrefillMatchesTheReference`, including 4 new ones whose
  rows end inside a tile (3.4-7.5e-8). On the one arm with a same-weights F32 truth (Clef Q4_K_M,
  G4's `f32/`), `K256w` is closer to that truth in 8 of 12 changed cells (mean 0.0052 against
  0.0061). On Clef-Flash Q8_0 it is farther from upstream's BF16 decision in 9 of 12 cells
  (case 3: 0.009 against 0.003, which is still closer than llama.cpp's 0.0098).
- **Cause:** rounding at the 1e-9 NMSE level, which these decisions amplify to 0.003-0.006 in
  probability. The text and image bounds are llama.cpp's own spread. The fallback compares the
  answer with upstream's BF16 decision, which uses other weights, so it cannot rank changes this
  small.
- **Rule:** before adjusting a Clef GGUF arm for a kernel change, compare it with a same-weights
  F32 truth (`clef_gguf_golden.sh ... f32 f32np4`, plus `MMPROJ=` for images). Those truths, and
  bounds from G4's formula, are owed for Clef-Flash Q8_0 (text) and Clef Q4_K_M (images). The
  image path also needs the F32 branch that the text path already has.
- **DSF-2 (2026-11-21):** the truths and gates exist: `m35-p1-clef-decision-gguf-q8-0/f32/` and
  `m35-p1c-clef-images/clef-q4_k_m-f32/` (llama.cpp v0.6.0, `-fa off`, F32 K/V; the image set's
  compositions added to `clef_gguf_golden.sh`), `bounds-f32.json` in each (max(D_base, |L - T|),
  D_base from this tree with `LLMP_DIAGNOSTIC_FA2_PREFILL=off`), and the image test's F32
  branch. `DecisionServingGpu` with XM2d's tile (jobs dsf2-base/-base3, dsf2-final): 13 of 15
  tests pass. `ClefFlashQ80AgainstLlamaCpp` fails against the F32 truth in case 1, batch of 2:
  0.00377 against 0.00334 (previous tile; llama.cpp's own 0.00166). `ClefImagesQ4KmAgainstLlamaCpp`
  fails case 0, solo and batch {3,2,1,0}: 0.00147 against 0.00127 (previous tile; llama.cpp's
  0.00051). Every other cell is within (the new tile is closer to the truth in several, e.g. image
  case 0 in {0,1,2,3} 0.00013 against 0.0012). These are real misses of 0.0004 and 0.0002 in
  probability, not hidden by the bound; the tile (or the bounds' evidence) is still to be decided.
- **DSF-3 (2026-11-21, owner ruling: re-gate on implementation spread; [experiment](experiments/m35-dsf3-fresh/README.md)):**
  DSF-2's bounds took the F32 truth to be deterministic, so they never sampled how far equally accurate
  implementations of the same operation land from each other (the new tile is closer to FP64, yet these
  decisions amplify 1e-9 rounding to 1e-3). Pre-registered before any native run
  (`m35-dsf3-fresh/prereg.json`): per record, bound = D + S over two comparison arms, the old 64 x 64 tile
  (`LLMP_DIAGNOSTIC_FA2_TILE=64x64`, new) and GGML's kernels (`LLMP_DIAGNOSTIC_FA2_PREFILL=off`; DSF-2 had
  called this arm "the previous tile"; it is a third implementation), D the largest |p - T| and S the largest
  difference between any two answers, solo and in every composition; the default arm is never an input. On
  fresh records (six Clef-Flash Q8_0 texts, five Clef Q4_K_M image records, none used before; native token
  counts equal llama.cpp's; one text record replaced before any bound, amendment 1) the default's every cell is
  within its bound (largest share 0.71; text 3 is 0.00029 above the larger arm). On the old records the same
  rule gives bounds 0.00866 (the 0.00377 cell) and 0.0026 (the 0.00147 cell): both pass, so the two misses
  are inside the implementation spread, not a quality loss. `bounds-f32.json` of both old arms now holds that
  rule's bounds; `DecisionServingGpu` gates the fresh records too. Lesson: a truth that is deterministic
  does not bound a kernel's rounding sensitivity; bound by the spread of equally accurate arms.
- **F35 (2026-12-17): text 5 past its bound, and the "F32 truth" is llama.cpp's rounding.** On M6 main
  (`465aed16`), `ClefFlashQ80FreshRecordsAgainstF32Truth` fails text 5 in batch {0,5}: 0.00174 against
  0.00158 (all three arms; solo 0.00119, {5,1,2,3} 0.00111). Bisect (narrowed sm_121 builds, spark and
  spark-b, jobs `m6-f35-t*`): passes at `920fa85e` (0.00111), fails from M3.5's Track 2CW (`0a1a504c`'s
  single-pass `RmsNormMulVec256`, testable with its fixes at `fbc8fcec`: 0.00248), a reduction-order change;
  other commits move the same cells by up to 0.0013 either way. No kernel lost accuracy:
  `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=0` (upstream's MMQ for every Q8_0 product, an order change only) moves
  {0,5} to 0.00035 and {5,1,2,3} to 0.00190. The gate's truth `flash-q8_0-f32/` is llama.cpp's own Q8_0
  pipeline (`-fa off -ctk f32 -ctv f32`): its matmuls still quantize activations to q8_1, so it carries
  llama.cpp's rounding, and llama.cpp's 0.00053 is only its attention arm's distance. A same-weights truth
  with F32 activations (`llama-quantize --allow-requantize ... F32`, then the same `f32`/`f32np4` runs; own
  spread 0; jobs `m6-f35-dq`, `m6-f35-dr3`) puts text 5 at p = 0.05229: llama.cpp's Q8_0 is 0.00184 (fa off)
  and 0.00131 (fa on) from it, ours 0.00010 ({0,5}, the failing cell), 0.00065 (solo) and 0.00073. Over all
  six records our worst cell against it is 0.00025, 0.00164, 0.01516, 0.00770, 0.00630, 0.00073 against
  llama.cpp's worst arm 0.00016, 0.00200, 0.02728, 0.00536, 0.00695, 0.00184. Lesson: a reference run with
  F32 K/V is not an F32 truth for quantized products; dequantize the weights to F32 for one. Against it the
  bisect's passing commit was the farther one (solo, {0,5}, {5,1,2,3}: 0.00189, 0.00073, 0.00266 at
  `920fa85e`; 0.00239, 0.00064, 0.00010 after Track 2CW). That truth replaced `flash-q8_0-f32/` (DSF-3 prereg
  amendment 2, disclosed as after the failure; same rule and arms): bounds 0.00049-0.01880, the default within
  every one (text 5: 0.00073 of 0.00136; [README](experiments/m35-dsf3-fresh/README.md#amendment-2-slice-f35-2026-12-17-the-text-truth-corrected)).
- **F38 (2026-12-19): the other four F32 truths corrected the same way.** `clef-q4_k_m-f32/` (fresh images),
  `m35-p1-clef-decision-gguf-q8-0/f32/`, `m35-p1c-clef-images/clef-q4_k_m-f32/` and
  `m35-p1-clef-decision-clef-gguf-q4-k-m/f32/` now hold llama.cpp on the weights dequantized to F32 (Clef 27B:
  `Clef-F32.gguf`, 108 GB; own spread 0 on each; spark jobs `m6-fb12-dq`, `m6-fb12-truth2`, `m6-fb12-truth5`).
  A 108 GB F32 GGUF fits one Spark only read past the page cache: `--load-mode dio` (this image has no
  `--no-mmap`; with `--load-mode none` the server died silently after loading), with `-c 4096`. Bounds re-derived
  by the DSF-3 rule from fresh arm runs before the default ran (the Q4_K_M text set's G4 bound replaced by it). All
  old-record gates pass; the fresh image 2 does not: the default is 0.01003 from the corrected truth in every
  cell, farther than both arms (0.00273, 0.00440; bound 0.00714) though nearer than llama.cpp fa on (0.01722),
  and was 0.01197 within 0.02787 against the q8_1 truth, which hid the gap
  ([README](experiments/m35-dsf3-fresh/README.md#amendment-3-m6-fix-batch-12-slice-f38-2026-12-19-the-image-truth-corrected)).
  Open in the M6 schedule; no bound widened.
- **F74 (2026-12-19): image 2 is not a tile defect.** A temporary per-node diagnostic (FP64 reference of each
  masked D256 FA2 node on its real inputs, both tiles run beside it) found the default 64 x 32 tile *more*
  accurate than 64 x 64 on all 160 node evaluations of image 2: NMSE 0.92-0.97x against the F16-Q reference,
  0.979-0.9996x against F32 Q, equal max error. Replacing every node with its exact FP64 result puts image 2 at
  0.01090 (F32 Q) or 0.00432 (F16 Q) from the truth. Unbiased relative noise of 1.4e-5 to 4.5e-5 on that
  result (NMSE 2e-10 to 2e-9, at or below either tile's own error; six seeds each) moves it over 0.0023-0.0113.
  The two comparison arms (0.00273, 0.00440) sample a narrow part of that range, so the gate's 0.00714 bound
  under-samples this record's implementation spread (spark `m6-f74-shadow2`, `m6-f74-noise`;
  [README](experiments/m35-dsf3-fresh/README.md#f74-m6-2026-12-19-image-2s-miss-is-rounding-amplification-not-the-tile)).
  Lesson: before calling a decision miss a kernel's accuracy loss, compare the kernel with an FP64 reference
  on that record's own inputs, and measure how far noise below its error moves the decision.
- **F74b (owner ruling 2026-12-19): closer to the truth than llama.cpp passes.** The fresh gates (`RunFresh`,
  text and images) now apply rule 11 as the older Clef gates' `PassesQuality` does: the DSF-3 bound first, and
  a cell outside it passes when it is no farther from the F32 truth than llama.cpp's answers on that record.
  No bound changed. Image 2 (0.01003 in every cell) passes that way against llama.cpp's 0.01722; every other
  fresh cell is within its bound (spark `m6-fb13-gpu`;
  [README](experiments/m35-dsf3-fresh/README.md#f74b-m6-fix-batch-13-owner-ruling-2026-12-19-closer-to-the-truth-than-llamacpp-passes)).

## RE-089: `Exl3SelectedTest.CapturedDecodeCallsReplayEqualToEagerAndLeaveTheLockAreaZero` hangs when another process holds the GPU  (2026-11-21, status: fixed, slices NORMW-4, NORMW-5, sjtune, F22)

Environment: `spark-b` (GB10), spark-native builds of the NORMW-4 tree and of main `8500dcf9` plus NORMW-5 (no EXL3 or
runtime change). In the shared `-LE 'models|timing'` set (jobs `n4-all`, `n5-all2`), and alone under
`--gpu-functional` (`n5-exl`) while another job's GPU test ran, the case never finished (killed after 5-8 minutes;
CTest reports "Subprocess terminated"). The same binary's case alone on an idle `spark` passes in 0.6 s (`n5-exl2`).
Observed three times. Not investigated: the case captures decode calls into a CUDA graph and checks a lock area, so a
wait on work or memory another process holds is the first suspect. Impact: a shared-set run beside GPU jobs fails on
it; rerun it alone before blaming a change.

Cause and fix (slice sjtune): a race in the test helper, not the kernels. `DeviceBuffers::Take`
(`tests/unit/exl3_selected_test.cc`) filled the split-K lock area with 0xFF by `cudaMemset` on the legacy stream,
which does not order against the provider's `CU_STREAM_NON_BLOCKING` streams. When another process delays the
fill, it can land after `LaunchContext`'s zeroing (`src/kernels/exl3/launch.cc`), leaving -1 lock slots on which
upstream exllamav3's `barrier_acquire` spins forever (it has no timeout). The runtime zeroes its lock area on the
stream it launches on, so product code is unaffected. The helper now synchronizes the legacy stream after each
fill and upload (`Upload`'s pageable copy had the same ordering gap, a wrong-data rather than a hang risk). On
`spark-b` beside a looping GPU load, the unfixed case hung 4 of 8 runs (`sjt-repro-unfixed`, rc 124 after 90 s);
the fixed one passed 12 of 12 in 1.6-2.8 s and the whole binary passed (`sjt-repro-fixed`). Slice RE089-AUDIT audited all
remaining tests using legacy-stream `cudaMemset` or pageable `cudaMemcpy(..., HostToDevice)` before provider-stream
kernels and added `cudaStreamSynchronize(nullptr)` where missing (`dsv4_fast_test.cc`,
`component_runner_qwen2_exl3_gpu_test.cc`, `fp8_glu_gpu_test.cc`, `dsv4_stages_test.cc`, `qwen38_quant_head_test.cc`,
`spec_rows_test.cc`, `ggml_ext_ops_test.cc`, `fp4_gemm_gpu_test.cc`).
Since sjtune every `spark-job` step also passes a per-test CTest timeout (900 s, `models` 2400 s), so a hang of
this kind fails one test instead of holding a slot.

Recurred (slice F22, 2026-12-17): the audit missed the per-test `alloc` lambdas in `exl3_selected_test.cc`, which
zero each buffer by `cudaMemset` on the legacy stream with no wait. `Exl3SelectedTest.Mxfp8DenseSiblingSharingParity`
then intermittently saw its standalone MXFP8 output all zeros: the fill of the output (or of the quantized-input
scratch) landed after the product had run. On `spark-b` beside a looping GPU load the unfixed case failed 326 of
1,000 iterations (518 of the 551 mismatches an all-zero reference); queuing a 20 ms host function on the legacy
stream before each fill reproduced the all-zero output alone. With a legacy-stream wait in every `alloc` (and after
the uploads no later `alloc` covers), 0 of 1,000 under the same load (`m6-f22-run2`). Tests that set up on the
legacy stream call `test_support::AwaitLegacySetup()` before non-blocking-stream work (F30).

## RE-088: Import-time norm widening skips head-permuted tensors (fixed) and the image-pipeline component planner (fixed; a BF16-only fused kernel operand made the widened DiT slower, fixed)  (2026-11-20, status: fixed, slices NORMW-2, NORMW-3, NORMW-4, NORMW-5)

Environment: `spark-b`, refbuild of main `4fdb2bc7` then the NORMW-3 worktree. Two causes, one wrongly named in
NORMW-2. (1) `Widenable()` (`src/import/parameter_folds.cc`) refused any output with a `permutation`, so on the
key-grouped ModelOpt NVFP4 checkpoint the GDN `ssm_dt.bias` stayed BF16 while FP8's widened. Fixed in NORMW-3:
a rank-1 vector of at most 8,192 elements (`PartRoutePlan::PermuteFold`'s bound) widens with its permutation;
Qwen3.8-27B NVFP4's 48 `ssm_dt.bias` are F32 now. The conv taps (rank 2) and `ssm_a` over the bound stay BF16.
(2) NORMW-2 blamed the `if (has_imported_folds || assembled)` gate in `normalize.cc` for the Qwen-Image text
encoder re-importing identically. That was wrong: every safetensors and MLX source is indexed (`IndexedSource`),
so those LLM stages always run the widening; the Qwen-Image components never reach `normalize::Build`. They are
planned by `image_pipeline_detail::PlanComponent` (`src/import/image_pipeline.cc`), which has no widening at all
and published plain copy routes (`ComponentPlan::routes`). Importer fixed in NORMW-4: `PlanComponent` runs `WidenUndeclaredParameters` over the component's stage and
publishes a `CopyRoute::fold` route per widened tensor (`writer.cc` builds `PartRoutePlan::Fold` for it); a
Qwen-Image-2.1 import widens the text encoder's 144 and the DiT's 65 norms, the VAE unchanged. The first re-import was 1.13x slower (50.3 s
against 44.4 s) and its pixels moved: `fused.qk_attention`'s capability rule and check admitted only a BF16 query
norm weight, so with an F32 scale the whole match failed and the DiT ran the primitive attention (nsys census: 1,280
`FlashForwardF16Kernel` plus K/V packs, transposes and converts in place of `FlashForwardBf16RowMajorKernel`). Fixed
in NORMW-5: the kernel reads an F32 or BF16 weight; the re-import is bit-identical at the pixel pin and 0.97x old's
time, installed on both Sparks ([NORMW-4/5](experiments/m35-normw-4/README.md)). Lesson: a widened operand must be
admitted by every fused kernel that read the narrow one; the census's lost fused kernel names the rule. Still open:
the LLM re-imports. NORMW-6 (2026-11-21, [report](experiments/m35-normw-6/README.md)) did them: the LLM safetensors the scan
listed (gpt-oss BF16, Llama 4 Scout, clef, MLX) only predated NV4P-GLIM, and their re-imports widen 48-257 resources each
with byte-identical logits and no speed change. One exception: Gemma 4 E4B QAT `0cf9d0bd` (320 widened, including
`layer_output_scale` and the PLE norms) changes its logits slightly (mean |dNLL| 0.0167 over 1,023 positions, 5 argmax
flips, mean NLL equal) at 1.02x prefill and 1.003-1.008x decode, so an F32 scale is not always numerically neutral: a
kernel that reads the scale narrower or fuses it differs. Compared with transformers on the same checkpoint the new import is no closer than the old (mean |dNLL| 0.0591 against 0.0582), so it is not installed; which resource moves the logits is not bisected.
The Qwen3.8 Flash Next imports need `--metadata-mib 16384` (the 4 GiB default metadata budget refuses 1,597-resource MoE). Links:
[NORMW-2](experiments/m35-normw-2/README.md#why-the-other-candidates-did-not-change),
[NORMW-3](experiments/m35-normw-3/README.md).

Follow-up (MLXFIX): NORMW-3 also widens the 36 head-permuted `ssm_dt.bias` on the Qwen3.8 MLX import (beside the 36
unpermuted `ssm_norm.weight` the undeclared-parameter widening takes), so `ImportMlxNormalizeModelsTest` counts
148 + 36 + 36 + 36 widened members now; test updated.

## RE-087: A peer's speculation changes the owner's wave kind, so a greedy owner's tokens can follow its peer's content at a near-tie: a composition channel, not a leak  (2026-11-20, status: wontfix (owner ruling: I2-class), slices XM2d, XLEAK, MOELEAK)

Spark (GB10), XM2d tree on `add026bc`, `HistoryRowsGemmaGpu.AGreedyOwnersOutputIsIndependentOfItsPeerAndReproducible/gemma26`
(Gemma 4 26B-A4B, `wave_form = "speculative"`, "tokens only"). Observed: the greedy owner's tokens
differed when only the sampled peer's prompt content and seed changed; main passed, and so did this
tree with `LLMP_DIAGNOSTIC_FA2_PREFILL=off`. XM2d's `K256w` tile rounds the owner's 750-row prompt
attention differently from the 64 x 64 tile (NMSE 2-8e-10), which moved the trajectory onto a
0.18-logit top-2 gap at step 44 that flipped.

Cause (slice MOELEAK, a scratch repro test that hashed every op's owner rows): at a fixed wave the
owner is byte-identical across peer content, all 1,058 op hashes including `mul_mat_id.mmq`, on
Gemma 4 26B and gpt-oss-120b, also across the peer's prompt length (cell tiles 64-512), and with a
device-greedy owner beside a device-sampled peer (the chat route's device-verify wave). What differs
is the wave's kind: a drafterless wave is a verify when any unit's history proposes, and
`Llm::RunPreparedGenerationWave` (`src/runtime/llm_execution.cc`) then promotes the non-proposing units into it with
their anchor alone. So the owner's step at position 771 ran as row 0 of a 16-row verify (filled
8 + 8) in one run and as a plain 2-row decode in the other. Plan forms are keyed by a wave's total
rows and engine GEMMs are not batch-invariant (plan.md I2), so the forms round differently: logits
differ by up to 0.179. The dense Gemmas share the dependence without a near-tie; llama.cpp and vLLM
are not invariant to batch composition either.

Ruling (owner, 2026-11-20, option 1; with the 2026-11-13 ruling that timing and composition channels
are fine and content extraction is not): this is I2-class composition dependence, not a leak. The
test now claims what the project rule claims: an owner's output is bit-identical across peer
content at a fixed wave kind and composition. It records each wave's per-unit drafts and compares
the owner's tokens and rows only up to the first wave whose composition differs (all of them in
plain waves); reproducibility still requires the same waves and bit-identical output. Full
invariance stays I2's per-alias batch-invariant mode, off by default.

Not taken (slice XLEAK, [report](experiments/m35-xleak/README.md)): filling a device-sampled unit's
verify to the verify width beside a greedy unit (`Llm::FillsVerifyFor`) fixed only one composition
key, cost llama32 C2 decode 1.38x (wall 1.13x) in mixed greedy and sampled waves, and did not close
this case, since it never made a plain step a verify. Lesson: a divergence that follows only a
peer's content is a composition key first; compare the wave kinds and rows of the two runs before
hunting a data path.

## RE-086: A re-import A/B also compares every other encoding the importer changed since the old import: Muse's "W8A8 decode cost" was 209 per-step BF16 norm converts  (2026-11-20, status: fixed, slice NV4P-GLIM)

NV4P-GLIM's first gate blamed a 0.4% C2 decode loss on the W8A8 declaration (the opt-out arm
looked like old), but decode rows never reach the FP8 GEMM (min 32 rows). An nsys kernel diff of
one decode step (old, new, new opt-out) showed identical products and 209 extra
`cpy_scalar_contiguous<bf16,float>` launches in both new arms: the old artifact (sealed 2026-11-17
from an older import) stored the norm scales as F32, the fresh import as the checkpoint's BF16, and
`NormScale` converted each one every step. Fix: `WeightRole::f32_read` widens such parameters at
import. Lesson: before attributing an import A/B delta to the intended change, diff the two
artifacts' `index.json` formats (every tensor's encoding and params) and, for a decode delta, one
step's kernel list (nsys `--cuda-graph-trace=node`, `glim2-step.py`-style window between argmax
kernels); a three-run opt-out arm within 0.1-0.3% is not proof.

## RE-085: Two translation units instantiating the same CUTLASS block-scaled GEMM kernel left one copy without its shared-memory attribute, so `cudaLaunchKernel` failed with "invalid argument"  (2026-11-19, status: worked-around, slice NV4P)

Spark (GB10, sm_121a), CUDA 13, CUTLASS's SM120 block-scaled NVFP4 GEMM
(`nv_float4_t<float_e2m1_t>`, tile 128x128x256, cluster 1x1x1). The decode
module's declared-W4A4 GEMM (`fp4_gemm.cu`) first used `ElementC = void` (default scheduler) for
its no-residual form, which is the very kernel type `kernels/ggml/
nvfp4_cutlass.cu` instantiates. Both units define the kernel's device symbol;
the linker keeps one copy and the shared-memory opt-in
(`cudaFuncSetAttribute(MaxDynamicSharedMemorySize)`) that each unit's caller
set applied to the other unit's copy, so the launch of the copy without it
failed with `cudaErrorInvalidValue` ("invalid argument", no other hint) once
the kernel needed more than the default 48 KB. Passed on a build where the
symbols resolved the other way, which hid it. Fix: the module's kernel types
differ from `nvfp4_cutlass.cu`'s by construction: the plain and prepared forms
use `Config<void, cutlass::gemm::PersistentScheduler>` (the scheduler named
explicitly), the residual form `Config<float, void>` (`ElementC = float`), so
no device symbol is shared.
Lesson: a CUTLASS kernel type used in two units must be made distinct (or
exist in one unit); an "invalid argument" from `cudaLaunchKernel` of a CUTLASS
kernel that sets a shared-memory attribute is this until proven otherwise.
The explicit scheduler and the float `ElementC` are what separate the symbols.

## RE-084: Archived "main" quality dumps go stale: gate a kernel change against main measured the same day  (2026-11-20, status: worked-around, slice GDNP)

GDNP part 1 compared its chunked GDN kernel's F17 distances to the BF16
truth against F17's archived lanes dumps (`m35-f17/q/native-*.jsonl`) and
concluded it was further from the truth than main (FP8 depth mean |dNLL|
0.0715 vs 0.0586). Main `d9d91f90` measured fresh sits at 0.0726 / 11 /
0.239 (mean / hard / |PPL|%): main itself had moved by more than the
kernel did. Unrelated slices' arithmetic changes (GEMM tiles, quantize-once,
attention kernels) shift these metrics by as much as a precision change, so
a quality comparison needs main's dump from the current refbuild, plus
main's own arms (prefill chunk 64 / 512 / 2,048; native is deterministic run
to run) as its variance. `docs/experiments/m35-gdnp/` (prereg-2.json) does
this. Cause found (FP8DRIFT, 2026-11-20, status stays worked-around): FP8P (d83a974d) made block-FP8 prefill W8A8; main d9d91f90 with `fp8_activation_encoding = "bf16"` measures 0.0588 / 4 / 0.098 (F17 archive 0.0586 / 5 / 0.107), the default 0.0726 / 11 / 0.239 exactly as GDNP saw. Not a kernel regression; inside F17's bounds (0.0836 / 36 / 2.0), closer than vLLM on mean/hard; |PPL| fails the truth re-gate by 0.017 points (plan.md FP8DRIFT). See m35-fp8p README note.

## RE-083: GgmlExtOps tests asserted GB10's device policy as if it were an invariant, so four failed on sm_86  (2026-11-19, status: fixed, slice TD1)

Not a product bug on the workstation RTX 3080 Ti (sm_86, 80 SMs, cc 8.6).
Four tests encoded GB10 (48 SMs, cc 12.1) facts: (1) D2R's Q2 kernels are
GB10's alone (`MulMatIdQ2D2rFits`), so the lowering takes `mul_mat_id.mmq`
elsewhere; (2, 3) `FlashAttnVec256Selected` takes the vector D256 kernel on Ada
(cc 8.9) and newer only, so a one-row Gemma local attention is selected as the
MMA kernel on sm_86 (the vector kernel itself still runs and passes); (4) the
wide-tile case table's "groups change the order" check holds for the
256x2,500 partial-tile case only under GB10's 48-SM stream-k partition (the
bits are equal on 80 SMs; each arm is still within NMSE of FP64). The tests now
derive the expectation from the device (compute capability, SM count).
Lesson: a "selected X" or "bits differ" assertion is a device policy, not a
quality gate; state which device it holds on.

## RE-082: ptxas contracts GGML's `rms_norm_f32` scale differently per architecture, so a bit-equal fused norm is arch-specific  (2026-11-18, status: worked-around, slice q38fused-sm86)

Workstation RTX 3080 Ti (sm_86) against GB10 (sm_121a), GGML v0.9.0. In the
float4 variant with one float4 a thread (rows of up to 4,096 columns,
e.g. the 2,560-column Qwen3.8 streams), `rsqrtf(tmp / ncols +
eps)` is an add after the multiply on sm_121a but one multiply-add on sm_86.
Our fused norms (`RmsNormScale`, rms_norm_order.cuh) matched sm_121a only: on
sm_86 `Qwen38FusedTest.NormIsTheUnfusedNodesInF32AndRoundedInBf16` and
`MixIsTheUnfusedNodes` differed by one ulp in the scale (NMSE against FP64
unaffected, 1e-15). The contraction is now chosen per `__CUDA_ARCH__`
(>= 1200 separate add, else fma). Other targets are unmeasured: a new
architecture's bit-equal fused-norm tests may need the same check. cuobjdump is
not in the SDK; the diagnosis was by trying both forms against GGML's own
output on the device.

## RE-081: A page-cache drop over a tested build tree hangs on the tests' FIFO  (2026-11-17, status: worked-around, slice F11-3)

- **Symptom:** F11-3's Qwen3.8 MLX speed job (spark-b `--gpu`) printed nothing and hit its
  80-minute timeout in the first step, before the server started; the same script had run
  minutes earlier.
- **Cause:** the speed scripts drop the page cache of the artifact and both build trees with
  `os.open(path, O_RDONLY)` + `POSIX_FADV_DONTNEED` over every file `os.walk` finds. The shared
  `-LE 'models|timing'` set leaves a FIFO in the build tree
  (`tests/unit/scratch/import/ImportGgufFilesTest.OpensRegularFiles/fifo.gguf`), and opening a
  FIFO read-only blocks until a writer appears: never.
- **Workaround:** drop only regular files (`lstat` + `S_ISREG`), opened `O_NONBLOCK`
  (`docs/experiments/m35-f11-2d/run.sh`, `m35-f11-3/run.sh`). Older experiment scripts with the
  same loop (m35-d2f1c, m35-d2f1d, m35-d2f2b-moe-prefill, m35-f17-qwen35, the dropcache.py
  copies) hang the same way after a shared set in their build tree; fix them when reused.

## RE-080: Under `wave_form = "auto"`, a wave with a sampling member picks its form by the clock, so exact-invariant tests lose their fixed composition  (2026-11-17, status: worked-around, slice RegFix)

Spark (GB10), main `64b5feb4`, `HistoryRowsGemmaGpu` (gemma3, gemma26,
gemma31). Observed: the greedy owner's logits rows differed between two
runs whose sampled peer differed only in content and seed (`SameRows`,
content independence) since SpeedPolicy-1 (`0da06c21`); green at
`987ef692`. Cause: before SpeedPolicy-1 a wave with a sampling member
always speculated and "wall time never changes a schedule"; since, sampled
waves keep their own costs, measured in service from wave times
(`AdaptiveWaveMode`, "Calibrate": both forms in turns until a width has a
cost, then probes), and the test's runs share one server. So which waves
verify draft rows and which decode plain rows follows the clock, and the
owner's rows take the other arithmetic (multi-row verify against one-row
decode). Not a cross-request leak: with `wave_form` forced (a forced form
takes every wave of two or more), `"speculative"` and `"plain"` alike, all
three models pass bit-exact content independence and reproducibility, rows
kept and tokens only; the same build in `auto` fails. Also note: since
SampSpec-1 a sampled peer speculates on its own history copies (Gemma 4
26B/31B peers drafted 68 and 23 rows), so "a sampled request never
proposes" no longer holds. Reproducibility is an invariant at a fixed composition, and the form
is part of the composition. Impact: a test that holds exact equality across
runs with a sampled member in a speculative model's waves must force
`wave_form` (as `gemma_engine_serving_gpu_test.cc` already does) or compare
at the same recorded forms.

## RE-079: A `unit` test that launches on the real device fails under `mise run test` but passes run directly  (2026-11-17, status: worked-around, slice unitgpu)

Workstation, `native` test preset. The no-GPU presets run with
`LD_LIBRARY_PATH=build/<preset>/cuda-stub`, a stub libcuda, so
`providers::QueryDeviceFacts` finds no device and `Launch` refuses ("selected
products device or persistent workspace differs"). Run directly, the binary
sees the RTX 3080 Ti and passes. Two `DecodeSelectedProducts` I16 cases hit
it. Expected: a `unit` test needs no device. Fix: name such cases
`<Suite>GpuTest` and register them with the `gpu;gpu-discrete` labels and
`RESOURCE_LOCK llmp_gpu` (as m35_qualification_test does); run them with
`mise run test -- native --gpu`. A test that fails only under ctest: check
the stub first.

## RE-078: A window ring sized by the prefill chunk made decode slower as the chunk grew  (2026-11-16, status: worked-around, slice RingW)

Spark, Gemma 4 26B-A4B (and every plain sliding-window model: Gemma 2/3/4,
gpt-oss). A non-chunked window ring held `pad(min(context, window +
max_rows))` cells so a whole prompt chunk could be stored before attention;
once a slot passed the ring, every decode step read the whole ring. Raising
the prefill chunk from 128 to 4,096 made Gemma 4 26B-A4B decode at 8K depth
0.846x (D2f-2d), with no change in the attention code. Expected: decode cost
set by the window. Worked around by RingW: the ring holds the window plus a
bounded slack and a wider chunk attends in sub-segments
([experiment](experiments/m35-ringw/prereg.json)). Gemma 4 E2B/E4B's
KV-shared rings still keep window + chunk (plan.md, RingW open item). When a
decode number moves with `prefill_chunk`, check the ring's cells first
(`llmp-runtime settings --json`).

## RE-077: Four EXL3 GPU tests fail on the workstation's RTX 3080 Ti (sm_86), on main as on the GB10-tuned branches  (2026-11-16, status: fixed, slice RE-077)


Workstation `native` build of main `6e6f55b2`, NVIDIA 595.99.02, RTX 3080 Ti,
run directly (`exl3_selected_test`, `exl3_linear_test`). Observed:
`Exl3SelectedTest.GenericGemvIsOfferedWhereTheDeviceCountsGiveItAPlan` does
not offer the GEMV at 8 rows, k 6,656, n 3,072 although the test passes
synthetic GB10 counts (arch 121), so something in the offer still reads the
host device; `Exl3LinearTest.AReconstructionGemmRunsOnlyItsOwnPin`,
`EveryPathIsExactAcrossMemoryKindsAndThePathsAgree` and
`NoKernelReadsOrWritesOutsideItsOperands` fail with "cuBLASLt refuses the
pinned algorithm for this GEMM: the requested functionality is not
supported" (15 times): the reconstruction GEMM's pinned cuBLASLt algorithm
is a GB10 measurement that sm_86 does not have. Expected: the tests skip or
pick the device's own plan off the GB10, as the reconstruction pins already
do (`exl3_selected_test.cc` skips "the historical reconstruction pins").
Impact: `gpu-discrete` runs of the EXL3 tests are red on main; on the Sparks
they pass. Not fixed in D2f-1d (pre-existing, unrelated to its change).

Fixed (RE-077 slice): (1) the GEMV offer was not reading the host device: the
generic source's counts registry kept the first counts table registered for an
architecture, so earlier tests' arch-121 sources won over the synthetic counts
passed later (the test passed alone, failed after its neighbours). The newest
source's counts now replace the architecture's entry. (2) The product already
plans a zero-config (heuristic) algorithm on any non-GB10 device
(`ReconstructionAlgorithms` has no pin there); only the tests imposed the GB10
pins, so they now use the pin on the 48-SM GB10 and the same GEMM with
cuBLASLt's own algorithm elsewhere (shape/output/stride refusals unchanged), and
the three tests join the `gpu-discrete` set.

## RE-076: LongRoPE's short/long table must follow the context, not the step; Cohere's GGUF has normal tokens outside the byte alphabet  (2026-11-17, status: worked-around, slice F9a)

Two quirks found serving Phi-3.5-mini and Command-R 7B Q8_0. (1) The attention step chose Phi's short
or long factor table per step by `past + rows > original_context_length`: keys rotated before the
crossing stayed on the short table while later queries used the long one. A 9,216-token prompt in
512-row chunks scored PPL +1,606% against llama.cpp; as one chunk (long for every position) it
passed. llama.cpp picks by `n_ctx_seq > original` (all positions) and vLLM by `max_model_len`; HF
recomputes the whole cache at the crossing. The table now follows the slot's KV capacity (the
context), so the reference's own context must match when comparing: llamacpp_logits runs with
n_ctx = the prompt length, so a 1,024-token phase is short there and needs native context
<= 4,096 (README of `m35-f9a-phi35-commandr`). (2) Command-R's GGUF types 1,403 emoji and symbol
tokens (ids 264 to 1666, e.g. U+200D, U+2122) NORMAL although their text is not in the GPT-2
byte alphabet (llama.cpp's converter would type HF added tokens differently; their origin is unverified); the tokenizer refused the vocabulary. They are now
accepted as literal tokens no merge produces, as llama.cpp tokenizes (HF would match such text
to them directly: a difference in tokenization of text containing those symbols, unmeasured).
Also: Command-R's chat template ends a turn with two controls in a row, which the stop probe
joined into an unfindable stop; pinned by template hash.

## RE-075: GGML's vector attention over Q4_0 keys scales Q's rounding error by each block's outlier  (2026-11-16, status: worked-around, slice KVQ4; the gpt-oss loss itself explained 2026-11-17, KVQ4-2)

`vec_dot_fattn_vec_KQ_q4_0` (fattn-common.cuh) takes the dot of K's unsigned
codes with Q's Q8_1 values and subtracts `8 · d_K · Σx`, Σx being the sum of
Q's *unquantized* values, so Q's rounding error is weighted by 8 · d_K on
every code: in a block whose scale an outlier sets, codes that decode to
about zero still add about outlier · Σ(rounding error). On
`kv_quant_gpu_test`'s outlier cases (one K dimension at ~24 sigma, Q at a
quarter of it, sinks) the kernel's NMSE against the exact F64 attention was
1.0e-4 to 6.8e-4 at D64/D128/D256, above upstream's 5e-4 bound at D128 and
D256; with GGML patch 0024 (signed codes, `__vsub4`, no Q_ds.y term) it is
1.0e-5 to 2.3e-5, Q8_0's level. llama.cpp's prefill never runs this kernel
(it converts quantized K/V to F16 beyond two query rows); its decode does.
This is NOT the cause of gpt-oss's excess Q4_0 KV loss (KVQ4): with 0024
gpt-oss short is +137.7% PPL against T (+106.7% before, llama.cpp Q4_0 +19%).
Q4_0 on gpt-oss's sliding-window layers only (Q8_0 elsewhere) costs +41.4%,
on its full layers only +51.7%: the loss is spread over both layer kinds, not
a ring or window defect. Round 2 (Q4_0 prefill decoded to F16 as llama.cpp
does) brings it to +74.8%, still failing. The cause (KVQ4-2, 2026-11-17, found
by dumping llama.cpp's cache layer by layer): since PR 21038 llama.cpp stores
Hadamard-rotated keys and values in a quantized cache (`attn_rot_k`,
`llama_mul_mat_hadamard`), which halves Q4_0's error on gpt-oss's
outlier-heavy keys (decoded-K rel RMS 0.130 to 0.072); our store quantized
the unrotated rows. The rotation is now part of the shared `attention.dense`
path for `q4_0` (attention_core.h `EmitHadamardRows`). Links:
[m35-kvq4](experiments/m35-kvq4/README.md), [upstream/ggml.md](upstream/ggml.md).

## RE-074: The cross build assembled dav1d's AArch64 .S files as x86-64, and FFmpeg's configure could not link  (2026-11-14, status: worked-around, slice xdav1d)

Workstation `cross` preset after MediaIn. `cmake/toolchains/sdk.cmake` gave
only the C and C++ languages the SDK's Clang, `--target` and `-march`. dav1d's
project enables `ASM`, so CMake found the host `cc` for it: no target, so the
`.S` files were assembled for x86-64 ("invalid instruction mnemonic 'clz'").
The spark-native build was unaffected because the host is the target. With
that fixed, FFmpeg's `configure` failed its link test ("cannot open
crtbeginS.o", "unable to find -lgcc"): patch 0001 dropped the shell-quoted
`--gcc-install-dir` from its flags, and a cross Clang finds the sysroot's GCC
runtime only through it. Fix: the SDK toolchain file sets `CMAKE_ASM_COMPILER`,
`CMAKE_ASM_COMPILER_TARGET` and `CMAKE_ASM_FLAGS_INIT` like C's, and the
FFmpeg build passes the unquoted `--gcc-install-dir` to configure's cflags and
ldflags in a cross build. Any new project that enables `ASM` gets the target
from the toolchain file now.

## RE-073: GGML accumulates F16 cuBLAS products in F16 and rounds their output to F16  (2026-11-13, status: worked-around, slice F11)

- **Where:** GB10 (`sm_121`). GGML's `ggml_cuda_mul_mat_cublas` and
  llmpalooza's copy (`src/kernels/ggml/mul_mat_cublas.cu`) used
  `CUBLAS_COMPUTE_16F` with F16 output for F16 weights on NVIDIA from Turing
  on; only Volta, RDNA4 and CDNA wrote F32.
- **Observed:** Llama 3.3 70B AWQ has an F16 output head, and its 128,256
  logits a row were summed over K 8,192 in F16. Teacher-forced over 1,023
  targets, native sat 0.0238 nats mean |ΔNLL| from an FP32 forward of the same
  weights, where vLLM sat 0.0027. With F32 accumulation and output (BF16
  products already had it) native went to 0.0046 (0.0011 with the F16 affine
  tiles F11 tried and reverted).
- **Worked around:** F16 products accumulate in F32 and write F32 on the GB10
  (`F32Output`); other NVIDIA parts keep upstream's choice until measured. The F16 output temporary is gone from the output head's pool
  peak.
- **Impact:** any F16 dense or dequantized-to-F16 cuBLAS product of any model.
  On the GB10 it is faster, not slower, where measured: Qwen2.5 0.5B FP16 prefill −7.3% (C1)
  and −6.8% (C4) time against main, decode unchanged (3 ABBA blocks), since
  the F16 output temporary and its conversion are gone. Not measured on
  GeForce parts, where F32 accumulation is half rate, so they keep F16 output. Pins moved for Qwen2.5
  FP16 and DeepSeek V4 IQ2_XXS; both passed quality against their truths
  before re-recording ([F11 report](experiments/m35-f11-llama33-70b/README.md#8-the-f32-f16-cublas-change-on-served-models)).
- **Links:** [upstream/ggml.md](upstream/ggml.md),
  [F11 report](experiments/m35-f11-llama33-70b/README.md).

## RE-072: vLLM refuses act-order GPTQ and compressed-tensors checkpoints since #54809  (2026-11-13, status: worked-around, slice F11)

- **Where:** vLLM v0.33.0 (`llmp-vllm-reference:20261103`). vLLM #54809
  (2026-09-08) removed group activation ordering. `desc_act: true` GPTQ fails
  at load ("GPTQ group activation ordering (desc_act=True) is no longer
  supported", `gptq_utils.py`), as do compressed-tensors `actorder: group` or
  `dynamic` ("... is no longer supported", `compressed_tensors.py`).
- **Cost:** the pinned reference cannot serve the archived shuyuej GPTQ or the
  RedHatAI W4A16 Llama 3.3 70B checkpoints.
- **Workaround:** use the last vLLM build on the Sparks from before the change,
  `vllm/vllm-openai:qwen38-flash-next` (local image `fc120ece…`, vLLM
  `0.1.dev20073+g8e685d198`). On AWQ it ran within 1% of v0.33.0
  ([F11](experiments/m35-f11-llama33-70b/README.md)). Pair it with an FP32
  truth, because these builds run BF16 models in BF16.
- **Links:** [upstream/vllm.md](upstream/vllm.md).

## RE-071: The NGC PyTorch reference image runs "float32" products in TF32 by default  (2026-11-13, status: worked-around, slice P1c)

`llmp-hf-reference:20261103` (NGC PyTorch) sets
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, so `torch.backends.cuda.matmul.allow_tf32`
is on and a transformers run "in float32" multiplies in TF32 unless the
script turns it off. On Clef's backbone that matters even in a BF16 run:
Qwen3.5's GatedDeltaNet chunk rule runs in float32 without fla, and turning
TF32 off moved a text-only Clef decision by 8.2e-3 (P1c's tower check). A
float32 truth must set `allow_tf32 = False` (matmul and cuDNN) and clear
the image's overrides (`-e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e
NVIDIA_TF32_OVERRIDE=0`, as `gpt_oss_forward.sh` and `clef_decision_golden.sh`'s
`images-t32`/`images-nt` sets do). Clef-Flash's "fp32" truths (P1, P1c)
ran with TF32 on: re-gating them is owed (plan.md, P1).

## RE-070: GGML's MMVQ one-column schedule depends on VDR, so a GGML refresh can break incidental row equality  (2026-11-07, status: worked-around, slice D3a)

- **Where:** GB10 (`sm_121`), GGML v0.9.0 `mmvq.cu`. 2744e48d1 raised
  `VDR_Q6_K_Q8_1_MMVQ` (and Q2_K, Q3_K) from 1 to 2; `should_halve_iters`
  counts K-loop trips in units of `vdr * warp_size / qi`, so for a Q6_K
  product of K 2,560 the one-column launch went from four warps to eight
  while two to four columns stay at four. Rows of a one-column and a
  multi-column product of the same weights then add in different orders.
- **Cost:** Qwen3.8 GGUF accept tests that required layer 0's state from a
  three-row verify to equal three decode steps bit for bit failed with no
  kernel diff of ours. In the same refresh Llama 3.2 1B Q4_K_M's joined
  decode stopped equalling its solo run (not traced to a kernel), and the
  Qwen3.8 quant-head fixture moved for another reason (8fc037672's Q8_1 sums).
- **Rule:** only `llmp.mmvq.rows` (D-092) is row-invariant by design; never
  assert equality across column counts of upstream MMVQ. Gate such paths on
  quality (rule 11), as D3a did.

## RE-069: GGML's vector flash attention read its queries before their producer finished, under PDL  (2026-11-07, status: worked-around, slice X3)
Environment: `spark`, GB10 (sm_121a), the pinned GGML (v0.6.0 with patches 0001-0016) built by
the SDK's NVCC 13.4, programmatic dependent launch (PDL) on, as GGML builds it. GGML's kernels
call launch_dependents first, so the next kernel may start at once, and each waits
(griddepcontrol.wait, `ACQBULK` in SASS) before it reads its predecessor's output. Observed:
`flash_attn_ext_vec` at two query columns a block (D128, D192, D256) loads its queries through
`ggml_cuda_memcpy_1`. That helper's `__restrict__` const source let the compiler emit invariant
loads (`LDG.E.128.CONSTANT`) and schedule some of them above the wait: the first column's 8 at
D256 and 1 at D128, both columns' 12 at D192 (`cuobjdump -sass`, the Spark's system cuobjdump
13.0; no other function in the build loads before its wait). The query rows those loads serve
then read their queries before the kernel that wrote them had finished: every even row at D128
and D256, every row at D192. It showed wherever the queries' producer launches straight into
the attention: Gemma 4 E4B's KV-shared layers (24-41: Q norm/rope, then the attention). Verify
rows 0, 2, ... parted from one-row decode by up to 16 nats while the odd rows matched, and the
broken rows changed from run to run. With PDL off, or with the attention launched without it,
the rows matched llama.cpp's own batch statistics. The ordinary layers were safe only because
K/V work sat between Q and the attention. Upstream's llama.cpp PR 24030 dropped `__restrict__`
from kernel parameters under PDL, but not from this device helper.
Fix: patch 0017 adds `ggml_cuda_memcpy_1_ordered`, the same copy with `GGML_CUDA_RESTRICT`
pointers (empty under PDL on Hopper and newer, a macro it defines before the helpers), and the
vector kernel's query loads take it. A first form that dropped `__restrict__` from
`ggml_cuda_memcpy_1` itself was charged +1.06% on Gemma 3 4B's C2 decode by a 2-block screen
(not confirmed: the same binary drifted 4.3% between screens), so the change stays on the loads
that read a predecessor's output.
**The same class, not patched:** `quantize_q8_1_to_shared`'s `__restrict__` source (the vector
kernel's quantized-K branch) and `ggml_cuda_memcpy_1`'s K, V and mask loads in the tile and MMA
kernels also read a predecessor's output. NVCC schedules them after the wait today, so they are
safe only by the current schedule. `tools/pdl_audit.py` is their guard: it lists every global
access placed before a function's last `ACQBULK` (and, as warnings, kernels that trigger without
ever waiting), and `tools/check spark` runs it over the runtime. Run it after any NVCC or GGML
bump. `GgmlPdlOrderTest` produces the queries (and, for the vector, GQA2 and group-8 kernels,
the keys) with a slow PDL producer and compares against a drained rerun. It failed 30 rows in 12
cases before the patch (D128, D192 and D256 at 2-5 rows), the same in two runs, and passes
after. It warms every kernel first: a kernel's first launch loads its module (lazy loading),
which outlasted the producer in a first version, so its two-row cases passed unpatched.
Look here first whenever rows of one launch disagree by parity, or results change from run to
run with nothing else changing.
[Upstream note](upstream/ggml.md#vector-flash-attention-loads-queries-before-its-pdl-wait).
*It recurs in llmpalooza's own kernels (D3a-g, 2026-11-11):* the I16 `PackedDot`, straight-line
code that reads its one weight block once, had its `__ldg` weight loads (`LDG.E.*.CONSTANT`)
scheduled above `cudaGridDependencySynchronize()`, even with an `asm volatile` memory clobber
and the address passed through an empty `asm`; `pdl_audit.py` listed them and
`GgmlPdlOrderTest.I16EarlyPrepareWaitsForProducedInputsAndWeights` (weights produced by a slow
PDL copy) read zeros. Coherent loads (no `__ldg`) after the wait fixed both. Kernels whose
`__ldg` loads sit in a loop after the wait (`Dot<1>`, `MultiDot`) were not moved. `MultiDot` still uses `__ldg` in a loop that runs at most once for K ≤ 1,024, the case
that broke `PackedDot`, and only `tools/pdl_audit.py` in `check:spark` guards it.

## RE-068: GGML's tensor-core flash attention accumulates P·V in F16  (2026-11-06, status: fixed by GGML patch 0022, 2026-11-13; slices G4/G4b)
Environment: `spark`, GB10, the pinned GGML's `ggml.flash_attn_ext.mma_common`
(`fattn-mma-f16.cuh`, `mma_tile_sizes` on Turing-class MMA: `T_C_VKQ` is `tile<16, 8, half2>`),
which served prefill takes. Observed: the IR's attention node asks for `Accumulate::kF32`, but
this kernel keeps the P·V accumulator in F16 (and rescales it in F16 at each new running
maximum); only Q·K and the row sums are F32. Upstream and llama.cpp do the same. With
queries at scale 4 (a sharper softmax), full attention, its worst error against a direct
double evaluation is 7.4e-3 at 1,024 rows and 1.1e-2 at 4,096 (`g1b-j1b`), about three times
what F16 Q and P alone explain; at scale 1 it is within 2e-3, and the vector kernel is within
the bound at both scales. At model level the BF16 gpt-oss artifact, whose prefill uses this
kernel, passes its exact-forward truth gate at chunk 4,096 (mean |dNLL| 0.162 against 0.249).
Expected: F32 accumulation where the node asks for it, or an IR contract that says F16.
Impact: every model whose prefill attention takes `mma_common`; most likely to matter at long
context. `GptOssAttentionGpuTest.WideChunksMatchADirectEvaluation` holds the scale-4 tensor-core
cases to a reference that models the kernel's declared arithmetic. Slice G4 measures F32 VKQ
accumulators for speed and for quality at 32K-262K.
[Report](experiments/m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05).
G4 (2026-11-12, [report](experiments/m35-g4-fa-accumulation/README.md)): the cause is every Turing-class
MMA kernel, not only `mma_common`: all share `flash_attn_ext_f16_process_tile` (`mma`, `mma_gqa2`,
`mma_wide`, `mma_mla`, the owner kernels; also llmp's `fattn_mma_q16.cuh`), and b12318 is unchanged.
Against an FP64 evaluation at 262,144 cells, F16 accumulation reaches relative RMS error 1.4e-2 (D64,
flat) and 0.42 (D64, coherent values), growing with length; F32 accumulators stay within twice the
F16-operand floor. At model level F16 fails the F32 truth's own chunk spread from 64K on for gpt-oss,
Gemma 4 E2B and 26B-A4B (26B at 128K-262K: mean |dNLL| 0.105 against 0.052, PPL -1.6% against 0.05%).
Fix: patch 0022 (proposed D-134), F32 accumulators with thin tiles at D256 and up and a DV split
at D512 decode. F32 accumulation runs at the F16 tensor rate on the GB10; the untuned path's cost
was register spills. The landed patch also keeps the combine's partial sums in F32. On b12318/CUDA 13.5
the worst 32K cell of eight families is within 3.0% of F16 (Gemma 4 E2B prefill; report section 10).

## RE-067: cuBLAS TF32 tensor-op math and MMF's TF32 MMA round F32 products, a router's included  (2026-11-05, status: worked-around)
Environment: `spark`, GB10, the pinned cuBLAS 13.8.0 and GGML; GGML's cuBLAS path on
llmpalooza's handle, which upstream sets to `CUBLAS_TF32_TENSOR_OP_MATH`, and GGML's MMF
kernel, whose F32 tiles run `mma.sync ... .tf32` on raw F32 bits (`mma.cuh`). Upstream sends an
F32-weight product to MMF at 4-16 columns and to cuBLAS beyond (slices G1, G1b).
Observed: gpt-oss-120b's GGUF keeps its router (`ffn_gate_inp`, 2,880 x 128) in F32. At
prefill the router reaches `cublasSgemm`. With TF32 math on that one product (a test-only
switch on main's otherwise default-math binary), the depth score against an exact forward on
the same weights is 0.464 at chunk 4,096 (main's all-TF32 runtime: 0.465) and 0.376 at 2,048,
against 0.388 and 0.353 in F32. So the router's TF32 accounts for the excess. Over 11 F32 draws
from 128 to 6,144 rows the score spans 0.353-0.395; TF32's draws at 2,560-4,096 span
0.381-0.465 (PPL +13% to +31%), not monotonically in width. The product's own TF32 error does
not depend on width on N(0,1) data (Sgemm at the router's shape: mean 0.0126, against 1e-5 in
F32), and the plans select the same implementations at every width, but the arithmetic still
changes with width elsewhere in the forward (from the 129th row on, runs at different chunks
part). The mechanism is not established; the router's expert selections were counted
directly (S2 in the report). Expected: an F32 product in F32. Impact: any F32 x F32 product
that GGML sends to cuBLAS or MMF: MoE routers kept in F32, DeepSeek V4's F32-accumulated
router and mHC products, the image pipeline's F32 convolutions. Workaround: the handle runs
`CUBLAS_DEFAULT_MATH` (`src/kernels/ggml/cublas.cc`), and F32 weights never take MMF
(`src/kernels/ggml/ops.cu` `SelectMulMat`; 4-16 columns go to cuBLAS); F16/BF16 products are
unchanged. The launcher reaches cuBLAS's F32 compute type only for F32-stored weights or a node
requesting F32 precision (`GGML_PREC_F32`), so a per-call "TF32 for bulk products" policy leaves
no product on TF32 (G1c). The cost is prefill 2.0-2.5% slower for DeepSeek V4 and 3.5-4.2%
slower for the Qwen3.8 GGUF, with decode within noise (accepted by the orchestrator on
2026-11-06; follow-up G5 owns recovery, by role, through declared precisions). Frozen pins
recorded TF32 behaviour; the moved ones were re-qualified on quality against truth and
re-recorded (the report's pin census).
[Report](experiments/m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05).

## RE-066: Two `mise run test` jobs in one build directory leave stale objects  (2026-11-04, status: worked-around)
Environment: `spark-b`, spark-native preset, Ninja through `mise run build`/`test`, two
`spark-job` jobs (one `--shared`, one `--gpu`) started together on the same worktree (slice F4).
Observed: each test job runs its own incremental build first; when both build at once, Ninja's
dependency log (`.ninja_deps`) loses entries, and after the next header change (a merge of main)
objects that include it were not rebuilt: `mapping.h` changed, `mappings/dense.cc.o` kept its old
layout, and the shared CPU set showed 64 failures, nonsense limits ("too many source dialects")
and segfaults. Expected: a dirty header rebuilds its dependents. Impact: wrong binaries that link
and run. Workaround: one build job per directory, then the test jobs (which then build nothing);
after a suspected overlap, move `.ninja_deps` aside and rebuild (a full spark-native rebuild fits
one 590 s job).

## RE-065: NVCC deduced dispatcher returns instantiate host wrappers too early  (2026-10-30, status: worked-around)

On spark-b, SDK `aarch64-8486b6bf58a61039`, NVCC 13.4.92 with Clang
22.1.8, the common owner-attention CUDA dispatcher's deduced `auto` returns
triggered `explicit specialization of
'__wrapper__device_stub_flash_attn_mask_to_KV_max<8>' after instantiation`
in NVCC's generated host stub, with the same diagnostic for stream-K fixups.
The templates were valid before generated host-stub rewriting. Explicit
`std::expected<void, KernelFailure>` return types on the dispatcher and its
callbacks avoid early host return deduction; the same kernel bodies and
launches then compile. No upstream source patch was required. Original failure:
spark-b job `owner-common-build-01`; corrected CUDA compilation in
`owner-common-build-02`, complete targets in `owner-common-build-04`.

## RE-064: Pageable CUDA uploads can race a nonblocking consumer stream  (2026-10-30, status: worked-around)

On spark-b (GB10, driver 580.178.04, SDK `8486b6bf58a61039`, CUDA
runtime 13.4), the new EXL3 3inst CPU oracle intermittently reported O(1)
product errors on the first K2 tile-1/F32 launch after operand allocation.
Later tile launches passed. Ten ordinary repetitions passed, a longer
bounded repetition failed at another shape; racecheck found no shared-memory
hazards and initcheck found no errors. A direct 10,000-launch control using
unchanged allocations also passed.

The test helper used pageable `cudaMemcpy(..., cudaMemcpyHostToDevice)` on
the legacy stream, then launched through a provider `CU_STREAM_NON_BLOCKING`
stream. The pinned SDK's `cuda_runtime_api.h`, “Memcpy / Synchronous”,
explicitly permits return after host staging, before final device DMA completes.
Returning from that copy therefore did not establish the producer-to-consumer
ordering. `cudaStreamSynchronize(nullptr)` after each upload fixes that boundary;
the corrected full 3inst oracle passed 100 repetitions with unchanged numerical
bounds and upstream kernel bodies. Apply the same completion before timing;
`exl3_linear_test` already had this protection. This is a harness ordering
finding, not evidence of an upstream arithmetic bug. Commands, initial failures
and corrected checks: [3inst report](experiments/m35-exl3-3inst/README.md).

It bit again in `DecodeGpuTest.I16SchedulesReturnDotOneBits` (D3a-g's test,
found in D3a-h on spark-b): each schedule's NaN-poisoned output buffer was
uploaded with pageable `cudaMemcpy` and written on a nonblocking stream, so
2 of 50 repetitions failed on random schedules and shapes (the late poison
landing over the products). A `cudaDeviceSynchronize()` after the uploads, as
the file's other I16 tests already had, passed 100 of 100 (jobs `d3ah-i16rep`,
`d3ah-i16rep2`). Device tests that upload with pageable copies and then use a
nonblocking stream need that completion.

A third time in `ComponentsCatalogGpuTest` (CatFlake, 2026-11-14): its
harness zeroed with `cudaMemset` (asynchronous on device memory) and uploaded
with pageable `cudaMemcpy`, both on the legacy stream, then launched on the
provider's nonblocking stream. It passed alone and failed rarely in the `-j6`
shared set; beside looping GPU test binaries it failed 157 of 200 runs, and
with its fills and copies queued on the work stream it passed 100 of 100 (jobs
`cf-before`, `cf-after`). The same pattern was fixed in six other GPU tests.
Prefer queueing harness transfers on the work stream to legacy-stream calls.

## RE-063: Prompt scores depend on the scoring geometry, by up to 13% PPL  (2026-10-29, status: wontfix)

`spark` (GB10, driver 580.178.04), `c36589b2`'s runtime and the gate
passage (`speed_gate.py quality`). M3.6 scored literal prompts one row a
step (the decode path); since `e6c3617a` the shared route scores them in
prefill chunks of the configured `prefill_chunk` (every row's head). Gemma 4
31B's PPL went up 13.4%, 26B-A4B's 13.8% and Qwen3.8 native's 4.8% while
greedy replies stayed byte-identical, which looked like a scoring bug.

It is not one. Each arm equals llama.cpp at the same geometry, bit for bit
on all 1,070 targets: Gemma 4 31B at 256-row chunks gives NLL 9.7004038387 in
both engines (b11254 and v0.6.0 `d812350`), one row a decode 9.5749963928
(M3.6's value, b11254); 26B-A4B at 1,024 rows 9.9205757226 (v0.6.0; b11254
departs from row 416 on, 9.8809), one row 9.7916674254 (b11254). Serving the
current runtime with `prefill_chunk = 1` reproduces M3.6's score digests
exactly (Gemma 2/3/4, Qwen3.8 native). On this raw-text passage (RE-056's
degenerate regime) llama.cpp's own 256-row and one-row runs differ by PPL
+13.4% and 0.72 nats a target, and llmpalooza's 64-, 256- and 1-row Gemma 4
31B scores give 9.811, 9.700 and 9.575. In the turn format the geometries
agree within about 1% (31B 256-row +1.08%, 64-row -0.09%; 26B-A4B -0.57%;
about 0.11 nats a target). Qwen3.8 native NVFP4 moves by -6.4% to +6.0%
a passage between geometries (about 0.5 nats a target, the size of its
spread against Mia's vLLM), pooled +0.87% for one-shot and -1.21% for 256-row
chunks over eight passages (8,683 targets); the gate passage's +4.78% is the
largest of the eight. Against Mia's vLLM (one-shot, FP8 KV) on the gate
passage the one-shot score is +0.86% (M3.6's one-row -3.74%).

Compare scores only at the same `prefill_chunk` (and the same reference
geometry, for example llama.cpp's `n_ubatch`); a digest change across a
geometry change is not a quality change. See RE-056.

## RE-062: QEMU/ASan death tests spin during fatal-signal collection after the Ubuntu 26 upgrade  (2026-10-28, status: worked-around)

Workstation Ubuntu 26.04.1, kernel 7.0.0-42-generic, qemu-user
1:10.2.1+ds-1ubuntu3.3, the LLVM 22.1.8 / GCC 16.2 SDK and GoogleTest
1.18.0. `cross-asan` toolchain checks passed 17/20 cases, including the
sanitizer controls, but all three threadsafe death tests left children
spinning at a core each for over 90 s. Guest syscall tracing reached the
intended `tgkill(SIGABRT)` and QEMU's fatal-signal message. The host uses
Apport's piped `core_pattern`; a zero shell core limit and GTest's fork
flag did not fix the hang. Native x86 sanitizer tests and Spark sanitizer
controls passed. This narrows the problem to emulated fatal-signal/core
handling; it does not identify a particular upstream defect.

The shared test main now applies `platform::MarkNonDumpable()` after
runtime/framework initialization, clearing the core filter and setting
`PR_SET_DUMPABLE=0`, including in re-executed death-test children. All three
death assertions then pass in about 0.35 s each. It keeps the assertions,
signals and threadsafe restarts intact. Setup failures use the pinned
GTest internal-error pipe record, since an ordinary exit code could itself
satisfy a death/exit assertion; two wrapped-syscall controls verify this.
See [the upstream handoff](upstream/other.md#emulated-asan-death-tests-spin-during-fatal-signal-collection-re-062).

## RE-061: Permission-only source sync can invalidate compiler receipts without scheduling a rebuild  (2026-10-22, status: obsolete 2026-10-26)

*Obsolete:* the compiler-identity launcher and its receipts were removed with
U6's exact-site comparison (M3.5 fix F6); a permission-only change no longer
fails a build. The record below is history.

On `spark` with the locked AArch64 SDK and Ninja native build, handing a warm
build from a worktree to the main source copy changed an unchanged header from
0664 to 0644. `rsync -rlpc` updated its permissions and ctime while leaving
its content and mtime unchanged. Ninja therefore considered its consumers
current, but the compiler-owned input receipt correctly refused their stale
ctime during identity generation. An audit of all 195 owned object receipts
found exactly four stale consumers of `src/components/rotation_reference.h`.

Keep source permissions stable across worktrees and hosts. If the guard fires,
verify the exact source hashes and changed input metadata, archive the affected
receipts, and rebuild only the objects with stale recorded inputs. Removing
those four object outputs and rebuilding their original targets refreshed the
receipts; the ordinary native build then passed. Do not edit receipts, relax
the input guard, edit input timestamps to bypass the receipt check or clean
the entire build to hide the mismatch.

## RE-060: GGML MMA head 192 lacks an equal-width configuration  (2026-10-17, status: worked-around)

On `spark`'s native `sm_121` build with the locked GGML
`d81235049384534c167caea52b85a694f6103d14` source, instantiating
`ggml_cuda_flash_attn_ext_mma_f16_case<192,192,8,1>` fails with zero-sized
KQ/V tiles and division by zero in device assertions. Its configuration
tables contain `(DKQ,DV)=(192,128)`, but not `(192,192)`. The failure is the
missing table entry, not an inherent matrix-instruction width limit. A
second compile-size pruning guard replaces all group-one192 device code
with an abort; table entries alone therefore compile but cannot execute.
Patch0008 adds the equal-width case at query columns8/32 using full96-half2
K/V/combine tiles and neighboring192/128 launch geometry. It also narrowly
enables group-one192/128 and192/192 at columns8/32 through the pruning
guard, retaining every existing group8/group16 variant. D192 vector also
exposes an upstream final-loop tail overrun:128 threads write64 extra values
in the second iteration. Patch0008 bounds that per-index write/read, without
changing valid-element arithmetic. Runtime CUDA
queries determine actual occupancy and resources. Equal192 vector remains
a fallback with physically padded KV cells and a mask over the logical tail.
See the [GGML handoff](upstream/ggml.md#mma-head-192-configuration-re-060).
The corrected common-head controls pass on GB10; the fixed D192 prefill
screen qualified MMA over corrected vector with all paid work included.
See the [measured report](experiments/m36-review-kernel-gates/README.md),
including queried resources and workspace allocation accounting. No sm86
execution is established by this result.

## RE-059: GB10 kernel speed depends on where the kernel's free memory puts a device allocation  (2026-10-17, status: resolved in D-124)

Environment: `spark` and `spark-b` (GB10, driver 580.178.04, CUDA 13.0,
4 KiB kernel pages, THP `madvise`), DeepSeek V4 with DSpark at four
slots, 262144/4096, its 2.77 GiB shared workspace resident (`be5c4db6`),
and the Qwen-Image composition.
Measurement: `cuMemCreate` of a 2 MiB device handle (or of one 2.77 GiB
handle) is backed by 64 KiB (order-4) pieces that the kernel's buddy
allocator takes from its smallest free blocks first: mapping the
workspace at the start used 51,131 order-4 free blocks (3.1 GiB) of
`/proc/buddyinfo` and nothing larger, on a host whose free memory lay
69 GiB in blocks under 2 MiB and 30 GiB in larger ones (the previous
runtime's freed backing). Observed, DeepSeek: the same binary's C4
prefill steps took 1.3% more GPU time (34.67 against 34.18 s a pass,
eight 4096-row chunks, identical step counts, growths and plans) than
with the workspace backed during the page-in, and C4 wall throughput was
0.9-1.1% lower in two-run screens on both hosts. Taking fresh backing
first and releasing it after the workspace is mapped (so the workspace
comes from larger free blocks): 6 GiB (128 KiB blocks) recovered 0.32%,
24 GiB (512 KiB) or 66-70 GiB (2 MiB) all of it (−1.0 to −1.1%).
Per-extent `cuMemSetAccess` instead of one range-wide call changed
nothing (−0.16%). Observed, image: the opposite. With the workspace from
2 MiB blocks (and the weights' first gigabytes from the small blocks it
left) the denoiser ran 1.13% (`spark-b`) and 1.25% (`spark`) slower, and
with the small blocks held through the page-in (weights and workspace
all from 2 MiB blocks) 3.47% slower, than with the workspace in the
start's scattered 64 KiB pieces, yet 0.74% faster with only 28 GiB taken
first (the cap below; `spark`); a paged workspace was 3.2% slower in
the 343d375e gate. Expected: device backing whose speed does not depend
on the host's free-memory history; the driver API has no way to ask for
a placement. Impact: a matched comparison can move by 1-3% with which
allocations come first. A `borrow` step in `PagedNode::MapWorkspace`
(take and release the smaller free blocks before a resident workspace, at
most the largest model's weights) recovered DeepSeek's loss (DSpark C4
wall, −0.38%) in an investigation worktree and was **not landed**: the
image's response to placement is not monotonic (−0.74% to +1.25%), so it
would be a workaround for the measured cases, not a placement policy. The
dedicated physical pool ([features.md](features.md), "Physical-memory mode
per node"; D-124) resolves this: in dedicated mode (`mode = "dedicated"`),
`PagedNode` allocates 2 MiB physical backing handles once at start up to the
node's unmapped budget while host physical memory is clean, and recycles them
across swaps and model evictions (the backing lane's pool). Since D-124's
amendment of 2026-10-25 the pool stays within the budget's headroom: charges
outside it (plans and graphs past their floor, request and token memory)
shed handles and the pool grows back lazily when they shrink, so handles made
after the start come from whatever the host's free memory is then. Placement
is deterministic for the handles the start made; post-init creates count
the rest (`backing_creates` in the swap-table report).
This resolves the root cause of M3.6's accepted DSpark C4 wall exception
([m36-record.md](m36-record.md)): in a 2-block matched re-gate on `spark`
against `61f8426f`, `gemma2` passed (`C1.prefill_s` +0.32%, `C2.prefill_s`
−1.18%), `image` passed (`generation_s` −0.01%), and `dspark` passed every
metric (`C1/C2/C4 prefill_s` +0.12% / +0.97% / +0.47%, `C4 wall_tok_s`
−1.99% faster, `C2/C4 decode_tok_s` −10.27% / −17.57% faster after fixing a
secondary bug in `PrefillOrchestrator::Predict` where ready decode peers were
dropped from `cohort` during speculative multi-slot prefill continuation
lookahead). In shared-machine mode (`mode = "shared"`),
demand allocation with idle timeouts and pressure trimming releases working sets
when idle or when competing workloads demand host memory.

## RE-058: EXL3 lock slots cannot live in shared discardable scratch (2026-10-16, status: fixed in R6)

Environment: the GGML backend's selected EXL3 sources. Their launch contexts
initialize lock slots once and retain a live-context address overlap guard.
The old backend carved these slots from the shared pool. Two retained model
backends therefore attempted to own the same lock addresses, refusing the
second model's first EXL3 binding. Pool eviction/remap also replaced initialized
lock bytes while the retained context still considered them initialized.

R6 requires separate selected-source memory in each runner's cataloged
`Runtime`/`Pinned` kernel memory, beside its cuBLAS workspace. It funds
21,015,040 bytes per ordinary backend (22 MiB after 2 MiB physical rounding),
plus explicitly supplied source requirements. It retains backing across model
switches and destroys contexts after positive completion and plan/recording
retirement, before releasing their memory. Shared scratch remains discardable;
there is no shared-pool fallback and the overlap guard remains enforced.
`DecodeSelectedRowsGpu.RetainedExl3ModelsOwnStateAcrossSwitchAndScratchRemap`
covers two retained runners, actual EXL3 work, scratch eviction/remap and
retirement. This is a native integration lifetime fix, not an upstream kernel
patch; see [upstream/exllamav3.md](upstream/exllamav3.md).

## RE-057: A timing run begun with a build's page cache swaps during its first large load  (2026-10-16, status: worked-around)

Environment: `spark` (GB10, 128 GB unified memory, 16 GiB of swap,
`vm.swappiness` 60), M3's swap table (DeepSeek V4 with DSpark beside
Qwen3.8 and Qwen-Image) started right after a `spark-native` build that
left 12.8 GB of page cache. Observed: the startup guard passed (the cache
counts in MemAvailable), but DeepSeek's first load made the kernel swap
about 1.8 GB of anonymous memory out and back while it reclaimed that
cache: the first cycle's rows took 63 and 28 s (page-in 3.8 GB/s, a 33 s
first output, an 8 s evict) where the same rows begun with 0.4 GB of
cache took 8.8 and 6.3 s; later cycles were normal. Expected: reclaiming
clean cache without swapping. Workaround: start timing runs before a
build's or import's cache builds up, or drop the clean cache of the files
it read first (`POSIX_FADV_DONTNEED` on each regular file needs no root;
skip FIFOs and sockets, which block an `open`). Related: RE-052, the same
cache tripping the guard. *Also (2026-10-29, F15a):* it slows more than the
load. A Qwen3.8 native probe started on `spark-b` right after a
`spark-native` build, without the drop, decoded its three 8K C1 requests
at 9.0, 19.2 and 22.9 tok/s and prefilled them in 26.4, 21.3 and 12.4 s;
the same binary and configuration after the drop gave 52.1, 53.2 and
43.1 tok/s and 9.7, 3.6 and 3.8 s. An earlier run at `draft_rows = 2`
(7.6–9.8 tok/s) first looked like a depth bug; the depth makes no
difference (51.0 and 53.1 tok/s after the drop, M3.6 51.2 and 53.1). Drop
the cache before any timing probe, not just before gates.
*It also stalls CUDA graph instantiation (2026-11-14, F11-2b):* Qwen3.8
Flash Next MLX in dedicated mode (a 112 GiB budget), started straight after
a `-j6` shared test set, spent 12.1 s in `cudaGraphInstantiate` plus
`cudaGraphUpload` over its six captures (`instantiate_seconds` in the
runtime's report, a sum; 0.10 s otherwise; an earlier start after a kernel
benchmark recorded 7.4 s), its plan lowering took 4.4 s instead of 0.7 and
its C1 and C2 decode cells ran at 0.80 and 0.40 of the rate. It looked like
the new kernels' doing, because the slice's arm always ran first; reading
a 51 GB artifact before the start (104 GB cached, MemFree 18.6 GB) gave
main's own build a 7.0 s instantiation and 0.52 to 0.65 of its decode
rate, and the next starts, with 70 GB free, were normal in both arms.
Bursts of `NVRM: ... NV_ERR_NO_MEMORY ... _memdescAllocInternal` in
`journalctl -k` came with some slow starts but are no indicator (none in
the reproduced one, 188 lines in a start that instantiated in 0.15 s); low
MemFree beside a large `Cached` is. A slow `instantiate_seconds` is a
reason to read `/proc/meminfo` before you suspect the graph.
*Workaround, automated (2026-11-15):* `spark-job` drops the page cache at the start of every `--gpu` job (`--keep-cache` opts out; [workflow.md](workflow-reference.md#long-runs-on-the-sparks)); start any timing run outside it the same way.
*After a dedicated start, and what else stalls (2026-11-15, PCache,
[report](experiments/m35-pcache/README.md)):* a cache filled from another
process after a dedicated-mode start cannot grow: Qwen3.8 NVFP4's start and
first turn leave MemFree at 2 to 3 GiB, so buffered reads add about 1 GiB of
cache, and the later first uses (C2 and C4 lowering, captures, state growth)
and replays ran the same as without the reads (graph instantiation 1.28 to
1.29 s in each run's second phase; prefill and decode within 2%). The stall
is a start condition, and not only cache: the first start in one job (0.14
GB cached before the launch, about 3 GiB less available than later starts)
swapped 782k pages in and 434k out and stalled 46,780 times in compaction,
with 4.0 s of instantiation and decode at 7 to 55 tok/s instead of 56 to 70;
a start right after a `--fresh` build (its cache dropped) was 30% slower in
first-use prefill with no stall counted, and a start right after an
incremental build (0.8 GB cached before the launch) swapped 56k pages in and
stalled 1,738 times in compaction across its second phase (C2 replays 20
against 70 tok/s), each time the first start of the job. The runtime now
logs MemFree, Cached and MemAvailable before and after the node's start (and
warns when the start's allocation must come out of the cache), and each
graph's instantiation with the host's memory and the direct-reclaim and
compaction stalls across it (`/proc/vmstat`), warning when there were any;
the report's `capture` object and the swap table carry them. A slow
`instantiate_seconds` beside stalls in that line is the host, not the graph.
The runtime takes no root action: drop the clean cache (and avoid starting a
dedicated node beside a build) before the start; the sysctls are operator
guidance only (docs/runtime-serving.md, "The page cache").

## RE-056: Gemma 4 instruct checkpoints are not raw-text language models  (2026-10-15, status: worked-around)

**Environment and finding.** Spark A; the approved Gemma 4 26B-A4B
UD-Q4_K_M and 31B UD-Q4_K_XL GGUFs. Teacher-forced over 6,955 tokens of the
corpus markdown as bare text after BOS (the literal route, as K1's first
run did), llmpalooza gives perplexities of 17,494 and 18,521; llama.cpp
v0.6.0 (`d812350`) `llama-perplexity -c 3072` on the same text gives 18,990
and 25,131, while Gemma 3 4B QAT gives 29.79 there (llmpalooza 29.75).
Both engines tokenize it to the same 6,956 IDs. It is not a scoring bug:
the instruct model predicts badly outside its turn format (top-1 accuracy
18%; it guesses `-` on a third of the rows). Scored as the model's own
turn (`<|turn>user\n…<turn|>\n<|turn>model\n<|channel>thought\n<channel|>`
before the same text, only the text's rows counted), the 26B's perplexity
is 31.12 (top-1 45.7%), the same to the last bit in the frozen M3 runtime.

**Workaround.** Quality comparisons of Gemma 4 score the passage in its turn
format (`tools/k1_quality.py`'s `GEMMA4_TURN`). Raw-text Gemma 4 NLLs in
earlier reports (the M3.6 runtime control's 9.79 and 9.57 nats, the 10.60 and
11.19 corpus controls) remain valid engine-parity checks but say nothing
about quality, and a small relative change there measures noise in a
degenerate regime. See the
[K1 report](experiments/m36-numerical-audit/q8-state.md#why-the-first-gemma-4-rows-were-withdrawn).

## RE-055: CUDA SoftMax needs an explicit empty-row result  (2026-10-13, status: worked-around)

**Environment and finding.** Source inspection of the actual Spark B prepared
GGML v0.6.0/d812 CUDA source found that both `soft_max_f32` and its cooperative
column helper compute `exp(-inf - -inf)` for an entirely masked row, then store
an undefined normalization. Llmpalooza's shared scalar SoftMax contract returns
zero for a nonfinite maximum. This finding preceded the representative GPU
retry; the earlier fixture refusal occurred before kernel execution.

**Correction.** Appended GGML patch 0006 guards each existing final store with
its reduced maximum and positive denominator. Normal finite rows keep the
same arithmetic, dispatch, scratch and synchronization. The source lock records
the new prepared tree rather than editing a prepared tree in place. The
representative masked-attention control retains its entirely masked final query;
cooperative-column runtime coverage is not implied by that row-kernel control.
The first actual retry passed all ten primitive small-graph calls, then refused
a nonfinite optimized result. Source inspection found the same zero-denominator
case in MMA direct writeback, both stream-k fixups and parallel combine.
Appended patch 0007 guards those existing final divisions without sanitizing
nonfinite numerators or altering positive-denominator arithmetic. The original
failed receipt remains evidence; the corrected optimized path needs a fresh
actual run. See the [upstream handoff](upstream/ggml.md#empty-cuda-softmax-rows-re-055).

**D3a continuation (2026-11-07).** The experimental F16-query MMA copy had
not mirrored patch 0007's direct writeback guard. Existing empty sparse rows
with sinks kept a positive denominator; stream-K fixups could mask the omission
with their own final guard. A no-sinks, all-masked D512 control with 72 output
tiles over 48 blocks exposed it: F32 queries returned all 2,129,920 zeros,
F16 queries only 786,432. The local copy now uses the same positive-denominator
conditional, and both return all zeros. The test scales tile count above the
device's SM count to exercise inline normalization on other GPUs too.
[Before/after receipt](experiments/m35-d3a-ggml-v090/attention-noindex-q16-guard.json).

## RE-054: NAS SMB file locks do not reliably exclude a second archive host  (2026-10-10, status: worked-around)

**Observed.** On the owner's Synology CIFS 3.1.1 mounts (`cache=strict`,
no `nobrl`), an initial workstation/Spark `flock` test excluded the second
host and allowed it after release. A repeat against a running archive
writer allowed a Spark contender to acquire the same NAS lock inode while
the workstation still held it. Other probes stalled in CIFS `open` before
reaching nonblocking lock acquisition. A local `/proc/locks` entry is not
proof of cross-host exclusion. The responsible server/client mechanism
has not been isolated; do not attribute this to a specific kernel defect.

**Workaround.** D-115 uses server-atomic directory creation for archive
ownership and a host-local file lock for serialized recovery. Never steal
ownership based on elapsed time; recover only a demonstrably dead local
process. NAS metadata can still block. A periodic pathname query also
stalled a download for 19.59 s with HTTP bytes queued, so locked archive
transfers omit recurring identity checks while retaining final checks and
inline hashes. See [model-archive.md](model-archive.md#writing-a-revision).

## RE-053: CTest reports a parameterized test as skipped, not failed, when one of its parameters skips and another fails  (2026-10-10, status: worked-around)

Environment: `spark`, a `spark-native` build, CMake's `GoogleTest` module
(`gtest_add_tests`, as `llmp_gpu_gtest` uses it). One CTest test is one
`TEST_P` and runs all its parameters in one process, with
`SKIP_REGULAR_EXPRESSION "\[  SKIPPED \]"`. When a test skipped one
parameter (`GTEST_SKIP()` for the other family) and failed the other, the
run printed `[  FAILED  ]` and ended nonzero, yet CTest listed it as
`***Skipped` and the suite ended `100% tests passed` (found with
`gemma_engine_serving_gpu_test`'s death test, whose expected message went to
a log file instead of stderr). A `Skipped` line in a CTest summary is
therefore not evidence of a pass. Work-around: a test for one family alone
belongs to a suite instantiated with that family alone (no in-test
`GTEST_SKIP` for the other), and a summary with skips is read with `-V` or
`--output-on-failure` before it is believed.

## RE-052: The serving start's memory guard fails when the GB10's unified memory is full of other work's page cache  (2026-10-09, status: fixed 2026-10-26; the cause was RE-024's per-CPU lists, not page cache)

Environment: `spark-b` (GB10, 128 GB unified memory), a `spark-native`
build, `plain_tokens_serving_gpu_test`'s
`DeepSeekFourSlots/FourSlotDsparkGpu.SpeculativeWavesFitTheStartupAllowance`
(DeepSeek V4 Flash with its DSpark drafter at four slots), run as a
`--gpu` spark-job right after jobs that read tens of GB of checkpoints
(the importer's model tests read Qwen-Image-2.1's 33.1 GB pipeline and
Qwen3.8's MLX and native checkpoints) while other streams' jobs shared
the host. Observed: the runtime refused to serve at its startup guard
(`runtime/memory_guard.h`, `llmp-wave-startup-guard-v1`, `guard_passed:
false`): `available_after_fixed_bytes` 113,685,413,888 (MemAvailable after
the node's fixed mappings) against the largest weights' 107,854,430,208
plus the 6 GiB uncounted margin, 69 MB of host inputs, 72 MB of plan
floor, 189 MB of scratch and 268 MB of request memory, about 1.2 GB
short. The same test,
unchanged, passed alone 30 minutes later. Expected: a guard that the
machine's own reclaimable cache does not trip. Likely cause (not
isolated): the guard reads Linux's MemAvailable, the kernel's estimate of
what it can reclaim without swapping, which counts page cache only in
part (less the low watermarks, and not what is active or dirty); on the
GB10 that page cache is the same 128 GB the GPU's memory comes from, so
another process's reads lower the number the guard compares with, though
the kernel would give most of it back on demand. Impact: DeepSeek V4 with
DSpark is the largest configuration and has the least slack, so it is the first to fail; a GPU test run after heavy file reads
on the same Spark can fail spuriously. Workaround: rerun once the other
work ends (or drop clean caches first, which needs root). A fix would
count reclaimable file pages the way the paged node's own reclaim sees
them, or retry the guard after asking the kernel to reclaim; neither is
built.

**Measured and fixed (2026-10-26, M3.5 F13, `spark`, kernel
7.0.0-1019-nvidia).** Page cache was not the cause. Reading the 86.7 GB
DeepSeek GGUF (85 GB of clean cache, MemFree 38.5 GB) moved MemAvailable
from 122.47 to 122.51 GB: the kernel's estimate counts the file LRU's pages
(active and inactive) less only min(cache / 2, the low watermarks), 177 MB
here. A serving start with that cache in place passed its guard (122.6 GB
available after the fixed mappings) and the Gemma 3 near-8K swap table
passed while the kernel gave the cache back. What does lower MemAvailable
is RE-024: twenty processes that each wrote and freed 3 GB left 12.4 GB on
the per-CPU free lists, and MemAvailable read 110.35 GB until they drained
(12.0 GB still after 5 s), which is the importer's model tests' pattern
before the observed refusal. `platform::AvailableMemoryBytes` now adds
those lists' free pages (every pageset's `count:` in `/proc/zoneinfo`,
readable by any user) to MemAvailable, so the guard, the startup budget,
metadata admission and the pressure trims read memory the kernel would
give a new allocation. Another process's own memory still counts, as it
should (D-102: a real resource). Test: `Meminfo.PerCpuListPages`
(`platform_test.cc`).

## RE-051: ASan dies at the exit of every thread that installed llmpalooza's signal stack  (2026-10-09, status: fixed 2026-10-29)

Environment: `spark` (GB10, kernel 7.0.0-1019-nvidia), the SDK's Clang
22.1.8 with `-fsanitize=address,undefined` (a `spark-native` build of
`gemma4_serving_gpu_test` with `LLMP_SANITIZE=address;undefined`); the
same runtime is in every `*-asan` preset. ASan gives each new thread an
alternate signal stack it mapped (`use_sigaltstack=1`, the default);
`platform::InstallThreadSignalStack` (D-014's crash policy, called first
by every thread llmpalooza starts: the node's lanes, the memory sampler,
the chat route's threads) replaces it with a 16-byte-aligned
`thread_local` array. At the thread's exit ASan unmaps whatever stack is
installed: `munmap` of that array fails (EINVAL), and ASan ends the
process ("AddressSanitizer failed to deallocate 0x10000 bytes ... (error
code: 22)", `CHECK failed: sanitizer_common.cpp:81 "unable to unmmap"`) at
the first server teardown, before any test assertion. Were the array
page-aligned, ASan would unmap part of the thread's own stack and TLS
instead. Workaround: `ASAN_OPTIONS=...:use_sigaltstack=0` (the GPU runs
also used `protect_shadow_gap=0`). Expected fix: InstallThreadSignalStack
keeps a stack already installed (only a sanitizer's can be: Linux gives a
new thread none), or the sanitizer test presets set `use_sigaltstack=0`.
Until then an ASan run of any test that ends such a thread fails this way
(observed with the GPU serving tests; the `check:spark` and `check:full`
ASan tiers were not run to see which of theirs do).
Fixed 2026-10-29 (F10): `InstallThreadSignalStack` keeps a stack the thread
already has (`CrashPolicy.AThreadKeepsTheSignalStackItHas`). The workstation
`cpu-asan` tier had failed 591 of 3,443 tests this way, which hid nine real
sanitizer findings behind it (two UBs, a use-after-free and six leaks in
tests or deliberate retention; [record](m35-record.md#f10c-workstation-tiers-2026-10-29)).

## RE-050: Qwen3.8's output head is wider than its tokenizer.json  (2026-10-08, status: fixed 2026-10-26, on the device 2026-10-28)

Environment: Qwen3.8 Flash Next NVFP4/MXFP8 (`c4fb47a9…`, the
`Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6` checkpoint's
`tokenizer.json`), any host. The head has 248,320 rows; `tokenizer.json`
names 248,077 tokens (the GGUF's own tokenizer lists all 248,320, so
`qwen3.8-gguf` does not differ). A check written against the tokenizer's
size therefore refuses every Qwen3.8 logit row: `swap-table`'s
continuation check did, and stopped the M3.6 baseline's 11 Qwen3.8-as-A
rows ([m36-baselines](experiments/m36-baselines/README.md#defects-in-the-baseline)).
Fixed there: logit rows are checked against `Llm::logit_width()`, the
model's output vocabulary; token IDs stay checked against the tokenizer.

Open: nothing masks rows 248,077–248,319. Greedy and sampled choice run
over the whole row, so a padding row that won would produce an ID with no
text: the chat route's stream decoder drops it silently, the completions
route answers 500 `invalid_model_token`, `top_logprobs` name it
`token_id:N` and its probability counts in every score, and a kept
conversation holding it is refused at restart (its record checks token
IDs against the tokenizer). Whether those rows ever win, or carry
probability that matters, is not measured. Expected: rows past the
tokenizer masked before choice and scoring, as M3.6's heads component
should do for every family whose head outgrows its tokenizer.

**Fixed (2026-10-26, M3.5 F13), for every family:** every choice and score
reads a head row cut at the tokenizer's size
(`execution::VocabularyRow`), which is exactly a mask of negative infinity
over the padding rows without writing one: host greedy and sampled choice
and speculative verdicts (`Llm::Choose`, `Llm::Keep`) and literal scores
(`api::LiteralRows`), so the padding rows are never picked, never listed
in `top_logprobs`, and take no probability from any score's
normalization. Logit rows keep the head's width (`Llm::logit_width()`),
so no frozen logit or greedy digest changes; a score's log probability
over such a head changes by the padding rows' share (no frozen digest
records one). Whether a padding row ever wins remains unmeasured. Tests:
`VocabularyRow.*` (`sampling_test.cc`),
`LiteralTokens.ScoresIgnoreHeadRowsPastTheTokenizer` (`api_test.cc`),
`RetainedRows/LlmPaddedHead.*` (`llm_scores_test.cc`).

**On the device too (2026-10-28, M3.5 F13 follow-up):** the Server's build
reads the tokenizer before any step is built (`ComponentBuildOptions::
chat_assets`; `Llm::Setup` adopts what it read), and where the head is
wider every stage's greedy argmax (decode, verify, a drafter's proposals;
not a selected head's or a Markov head's) reads only each row's first
`tokenizer.size()` logits (`components::StepOptions::vocabulary`,
`head.linear`), in place: a view of the head's rows at their own stride,
which `llmp.argmax` reads row-strided, with no copy however many rows (C2/C4
decode, verify); the host's proposals from a
drafter's F32 rows (no native draft tokens) read the same rows. The
product and its logits are unchanged. Narrowing the product itself was
tried and refused by the lowering: 248,077 F32 rows make an output stride
(992,308 bytes) that MMVF's 8-byte alignment does not take. A served padded head
(`Llm::choice_vocabulary()`, named on the start's set-up line) therefore
keeps device greedy everywhere, joined waves and plans without retained
rows included; `Llm::PaddedHead`'s veto and the device-choice refusals
remain only for a head whose build did not bound it. Tests:
`ComponentsTest.AHeadBoundAtItsVocabularyNeverChoosesAPaddingRow`,
`LlmTools.ABoundHeadKeepsTheDeviceGreedyChoiceWithoutRetainedRows`,
`LlmTools.HostDraftsOfABoundHeadProposeNoPaddingRow`,
`LlmRender.AHeadBoundAtAnotherVocabularyThanItsTokenizerIsRefused`; the
Qwen3.8 and dense serving model tests check the bound (248,077 on the
ModelOpt target, 151,665 on Qwen2.5 EXL3, none on the GGUFs).

## RE-049: Successful VMM creation can emit recovered memdesc out-of-memory diagnostics  (2026-10-07, status: open upstream; the driver's, not our call pattern, checked 2026-10-26)

Environment: `spark` (`spark-c4e2`), GB10, driver580.178.04,
DGX OS7.6.0/kernel7.0.0-1019-nvidia, pinned CUDA13.4.2 and
SDK`aarch64-c09daba6ac31edee`. A production full-swap control completed
four exact state/continuation rows but logged7 new NVRM messages:
`NV_ERR_NO_MEMORY`/0x51 from `_memdescAllocInternal(pMemDesc)` at
`mem_desc.c:1359`. A separate unprofiled attribution run reproduced3
messages with zero returned backing-provider Create failures. Catalog
occupancy stayed within its actual budget; nearest MemAvailable6.54GiB
and absent large buddy blocks give a fragmentation lead, not a proven cause.

One CUDA-only Nsight capture reproduced13 messages, with all83,314 traced
`cuMemCreate` calls returningSuccess and all four state/continuation rows
exact. The native process's independent exit/retirement was verified.
The installed Nsight serializes these driver names in its RUNTIME table;
name-based API ownership avoids assuming a DRIVER table. UTC epoch/session
offset and RAW/REAL brackets were authenticated. Kernel source/receipt
clocks still differ by a few milliseconds, so exact call IDs are not proven.
For all13 messages, the union of receipt REAL and mapped source times
expanded10ms in both directions contains only `cuMemCreate` among allocator,
creation, module or library APIs; adjacent matching calls succeed and narrow
overlaps last6.05–59.07ms. This supports successful VMM creation as the
recovered-allocation family, without establishing its internal mechanism or
the causes of earlier clusters. A distinct early refcnt0x56 warning from the
profile is separate and remains unexpected. Profile timings are ineligible.

Matched pager comparisons retain and count only this exact known memdesc
message as recovered allocation cost, included in measured time. Actual
reserve/ordinary provider failures, Xid/UVM/refcnt and any other driver or
host allocation errors still refuse a run. Completion-safe counters include
the final joined teardown. Neither physical guards nor the handle reserve
were changed to hide warnings. See the [comparison, exact message and
attribution limits](experiments/partial-weight-eviction/README.md#rejected-first-control-and-attribution)
and [CUDA upstream note](upstream/cuda.md#recovered-memdesc-allocation-diagnostics-during-successful-vmm-creation-re-049).

**Our call pattern, checked against HEAD (2026-10-26, M3.5 F13).** It does
not cause them: the provider makes one 2 MiB `cuMemCreate` per handle with
no retry and no oversized probe (`providers/cuda/cuda_device_memory.cc`), a
load's creates stop at the first failure (`scheduler/services.cc`), and a
pool refill stops after a known failure and lowers the pool's ceiling. A
message logged inside a call that returns success is the driver's own
recovery, so the entry stays the driver's (the upstream note). Two things
have changed since it was written. The dedicated pool (D-124) is now the
GB10's default, so a start creates its handles in one tight loop up to the
budget's headroom (`PagedNode` `Preallocate`): the burst of creates this
entry associates the messages with, at every start; a fill that the device
cannot complete ends on a real failure, logged as the pool's shortfall
(`memory: the node pool started smaller`), which a run that refuses any
unrecovered driver error must expect. And two GPU tests ask for 1 TiB on
purpose (`cuda_pagein_test.cc`, `cuda_graph_test.cc`), leaving genuine
`NV_ERR_NO_MEMORY` messages in the kernel log of any Spark that ran the GPU
suite, so a comparison that scans `dmesg` must bracket its own window.

## RE-048: Early final-row gathering changes Gemma4 quantized arithmetic  (2026-10-07, status: worked-around)

Environment: spark-b GB10, driver 580.178.04, NVCC 13.4 SDK, GGML 0.26.0 /
llama.cpp v0.6.0 at `d812350`, approved Gemma4 26B-A4B and Dense31 artifacts.
Gathering the final attention/residual row before the last FFN is mathematically
row-independent, but changes the quantized products' shape and arithmetic.
Native scalar heads matched stock exactly while same-prefix multirow heads
differed; Gemma26's fresh 260-row head changed the next token with a positive
score gap. Disabling route fusion worsened it; a byte-faithful stock controller
observer selected every route/reduction fusion at all measured layers/shapes.

Ordinary stock Gemma4 gathers after full final-FFN/output normalization. Keeping
that shape makes all three measured heads byte-identical for each profile.
Bounded serving selects it without publishing extra heads. Manual diagnostics
retain their options. Gemma3's stock graph instead explicitly gathers before
the final FFN; do not transfer this correction from Gemma4 by family name.
Fresh prefill and scalar continuation can also differ in stock, so compare
matched execution geometry before diagnosing an owned-state replay failure.
See the [cause and cost controls](experiments/gemma26-production/README.md#http-lifecycle-screen)
and [upstream note](upstream/ggml.md#gemma4-final-ffn-row-shape-re-048).

## RE-047: Parallel full-model GPU tests exhaust Spark memory  (2026-10-04, status: worked-around)

Environment: `spark-b`, GB10, driver 580.178.04, the locked native Spark
suite with CTest parallelism set to the host CPU count. Each Gemma model
test process loads its own roughly 17 GB weight backing. Running the new
serving and runner controls together exhausted physical memory: the kernel
recorded global OOM kills of four model tests, NVIDIA allocation failures,
and transient SSH unresponsiveness. Ordinary process RSS does not explain
the device backing in this unified memory domain.

GPU tests marked `MODELS` now share the CTest `llmp_gpu_model` resource
lock. They run one at a time within a suite; CPU and primitive GPU checks
retain their parallel scheduling. The installed Spark supervisor still
serializes separate jobs. A passing focused model run does not prove that
several independent copies can fit concurrently.

## RE-046: GGML flash-attention total iterations use signed integers  (2026-10-04, status: worked-around)

Environment: pinned llama.cpp b10964, GB10, NVCC 13.4.92. Independent review
found that individually valid extents and output indexing do not bound
`KV_tiles * output_tiles`. The pinned MMA kernel multiplies those iteration
counts in signed int before widening; its launcher's efficiency helper also
computes `100 * output_tiles` in int. Vector launch selection computes
`100 * candidate_blocks` in int. Shared/broadcast operand strides can admit
large logical shapes despite bounded output storage.

The llmpalooza vector planner conservatively bounds all searched candidates at
`INT32_MAX/100`; the D128/D256/D512 MMA planner bounds output efficiency and
total iterations plus the last unaligned iteration advance separately before
pinned invocation. These are conservative admission bounds; a refused vector
shape might have stopped searching before an overflow. Validators also bound combined
Q byte spans, K/V head byte offsets and vector mask row byte starts,
whose pinned products use int, while retaining int64 K/V sequence strides. KV ceil division also funds
its signed addition before dividing, including unpadded D128 extents. Normal D64, D128, D256 and D512
fixtures retain their selected kernels. Oversized metadata is refused before
scratch use or device submission. See the [GGML handoff](upstream/ggml.md)
and [primitive controls](experiments/gemma-local-attention/README.md).

## RE-045: GGML MMVQ dots rows past a partial output block  (2026-10-04, status: worked-around)

Environment: pinned llama.cpp b10964, GB10, SDK NVCC 13.4.92. Independent
review found ordinary and llmpalooza row-invariant MMVQ unconditionally read all
rows in the final selected row block. Q5_1 K704/N129 selects four rows;
three extra 528-byte rows exceed the canonical 384-byte tail. The finding
was proved from the launch geometry and dot loop without submitting an
unsafe GPU launch. It also affects existing formats at eligible small K.

The own kernel now bounds prefetch, reads and output writes by actual N.
Ordinary launch planning reproduces the pinned row-block selection for all
21 compiled types and rejects partial blocks before submission. N129
canonical-tail and strided-output controls cover the guarded path; ordinary
refusal leaves sentinels unchanged. Do not silently enlarge the promised
tail to a full row block. See [GGML handoff](upstream/ggml.md#mmvq-reads-rounded-output-rows-re-045)
and [quant controls](experiments/m35-legacy-quants/README.md).

## RE-044: libstdc++'s `shrink_to_fit` does nothing under `-fno-exceptions`  (2026-10-03, status: worked-around)

Environment: the SDK's Clang with GCC 16.2's libstdc++, `-fno-exceptions`
(D-066), `spark`. Observed: a `std::vector` reserved for 1,000,001
elements and then `shrink_to_fit()` kept its whole capacity (a stop-string
matcher of 27 nodes held 24 MB; `api_test`
StopMatcher.BuildsWithinItsChargeAndIsShared). libstdc++ implements the
request for containers through `std::__shrink_to_fit_aux`
(`bits/alloc_traits.h`): a copy-and-swap inside `try`, compiled only when
`__cpp_exceptions` is defined; otherwise it returns without shrinking (the
standard makes the request non-binding). `std::string::shrink_to_fit`
calls `reserve()` and does shrink. Expected: an exact allocation.
Workaround: copy into an exactly sized vector and swap
(`std::vector<T>(v.begin(), v.end()).swap(v)`). Impact: an allocation kept
silently, and memory accounting that trusts the shrink undercounts.

## RE-043: `rsync -a` of an older source over a build tree leaves stale objects  (2026-10-03, status: worked-around)

Environment: a Spark build tree (`ninja`, preset `spark-native`) fed by
`rsync -a` from more than one workstation worktree. `rsync -a` keeps each
source's modification time. A file copied from a worktree whose copy is
older than the one built last goes back in time, and `ninja` rebuilds only
an output older than its inputs. So the old object stays, and the build
links code the tree no longer holds, with no warning. Observed: a binary
built from one branch carried another branch's scheduler. It confounded
an HTTP comparison (`ds4-output-prefix`, "DSpark with output-A/HCA") and
its explanation, and the binary's checks ran over mixed objects.
Work-around: copy with checksums and fresh times (`rsync -rlpc`, no `-t`),
or `touch` what was copied, and compare a rebuilt binary's hash against
an expected one before measuring.

## RE-042: Clang's CUDA parser requires a cuRAND header absent from the trimmed SDK  (2026-10-02, status: worked-around)

On Spark A, SDK `aarch64-e0a0c85c42806fb1`, Clang22.1.8 and CUDA13.4.92,
the Q-head CUDA clang-tidy check first rejected NVCC-only compile-database
driver flags. Adapting that actual entry for Clang's CUDA host parser then
failed at `__clang_cuda_runtime_wrapper.h:505`: its unconditional
`curand_mtgp32_kernel.h` include is absent from the trimmed SDK, although
the checked kernel uses no cuRAND API.

For this lint check, retain the actual entry's definitions and SDK include
paths, replace NVCC-only driver flags with Clang CUDA host parsing flags,
then supplement headers with `/usr/local/cuda-13.0/include`, after the SDK
paths. The resulting changed-unit check passes. This workaround affects
parsing only: production still compiles with NVCC 13.4.92, unchanged native
flags and the pinned SDK libraries. Preserve the original and adapted
entries; do not replace the production toolchain to repair lint.
See the [Q-head report](experiments/dsv4-qhead/README.md) and
[LLVM note](upstream/other.md#llvm-cuda-lint-parsing-needs-an-unused-curand-header-re-042).

## RE-041: CUDA current free memory can exclude reclaimable inactive GGUF file cache  (2026-10-01, status: worked-around)

Environment: `spark-b` (`spark-56f5`), GB10, kernel `7.0.0-1019-nvidia`,
driver 580.178.04, CUDA 13.4.92 in SDK `aarch64-e0a0c85c42806fb1`.
The matched 32K native ds4 reference refused its full-budget-plus-6-GiB
guard after preparation, before weight loading or inference. Linux
MemAvailable was about 114 GiB, but allocation-only diagnostics observed
CUDA current free memory about 87.11 GB below Linux MemAvailable. The
8K-to-32K budget increase was only 248 MiB.

The inactive original 86,720,111,488-byte GGUF had been fully hashed using
buffered reads. A pinned-FD `mincore` control, sampled after the first
allocation probe and immediately before advice, found all 21,171,903 pages
resident. File-scoped `POSIX_FADV_DONTNEED` reduced residency to zero.
The same 32K allocation probe then observed CUDA free memory after setup
increase from 23,445,520,384 to 110,266,376,192 bytes, while Linux
MemAvailable remained approximately 120.32 GB. Its unchanged 6-GiB guard
changed from refusal to admission. Restoring the original qualified source
and executable then completed the full 32K model with byte-exact logits.

The workaround belongs to this benchmark handoff: advise only the inactive,
authenticated original GGUF after its buffered verification, and retain the
normal native admission guard. No global cache flush, provider accounting
change or guard reduction was made. The diagnostic omits aligned-weight
virtual reservations/catalog entries and does not itself qualify a model
run. These observations establish a cache-sensitive current-free reading;
they do not establish whether a real CUDA allocation would automatically
reclaim that cache, nor identify a driver defect. The benchmark, and
with it this workaround, was removed on 2026-10-04 (`ec8af04` holds it).

See the [matched 32K report](experiments/ds4-matched-32k/README.md#allocation-refusal-and-scoped-cache-control)
and [NVIDIA handoff](upstream/cuda.md#cuda-current-free-memory-excludes-inactive-file-cache-re-041).
Failed run, unchanged allocation probes and scoped cache control remain at
`spark-b:~/scratch/m3-ds4-matched-32k-{native-r1,budget-r1}/`.

On 2026-10-02, Spark A's private query-B control hit the same guard after
preparation, before loading weights or running a numerical sample. An
allocation-only probe with its unchanged paid buffers needed
100,797,513,728 bytes free (94,355,062,784 future weight/state bytes plus
6 GiB), but CUDA reported 97,618,493,440. Advice on only the inactive,
previously hashed 28,800,138,240-byte Mia packed PLE raised the same
probe's CUDA free to 116,689,006,592, admitting the unchanged guard.
Linux MemAvailable changed from 119,751,155,712 to 120,541,548,544 bytes.
The pinned-FD `mincore` vectors stayed all ones for this root-owned 0644
file under the unprivileged reader; those vectors do not substantiate an
evicted-page count. No global cache drop, guard reduction or operand removal
was used. Raw probes, advice and the failed preparation are retained at
`spark:~/scratch/m3-ds4-query-b-factor-r1/`.

## RE-040: FlashInfer accepts a Python profile override but its SM120 wrapper still autotunes both products  (2026-09-30, status: worked-around)

Environment: Spark GB10, FlashInfer0.6.17/a0a6b019 in Mia's pinned image
fc120ece…. `fused_moe/core.py` documents `profile_ids` as absolute product
tactic overrides, but the SM120 wrapper accepts that argument and then
unconditionally runs `AutoTuner.choose_one` for both products. A Python
call with a traced pair therefore does not prove that pair executed.
The source-visible native binding validates and applies absolute IDs;
`[-1,-1]` instead selects its first entries, without the Python autotuner.

The external complete-consumer comparison uses that actual native binding
with source/trace-proved19/56 and ordered19/36, pins all original sources,
and tests every captured graph against eager controls before timing.
This bypass belongs to an operator diagnostic, not the serving runtime.
Its neutral/slower measured result justifies no implementation import.
See [the complete report](experiments/qwen38-fi-down-stage/README.md#complete-consumer-follow-up)
and [the standalone upstream handoff](upstream/flashinfer.md#pinned-python-profile-override-is-ignored-re-040).

## RE-039: A bounded Nsight CLI capture ended before its profiled model, leaving the target outside the job's supervision  (2026-09-30, status: worked-around)

- **Environment:** `spark`, GB10, driver 580.178.04, CUDA 13.4.92,
  Nsight Systems 2025.3.2. Job `m3-final-ds-max-swap` starts at
  10:10:15 EDT, launching `llmp_long_swap` through
  `nsys profile --trace=cuda --sample=none --cpuctxsw=none --delay=2700
  --duration=60 --kill=none --wait=all --export=sqlite`.
- **Observed:** after the bounded capture/export, the profiler exits zero
  and the supervised shell ends, but the model remains a GPU compute
  process with PPID 1 and its own process group. Its output descriptors
  are anonymous pipes. The redirected JSON file contains profiler/export
  text, not a completed native result; no complete native output was
  retained after the profiler exited. `spark-job busy` and the GPU/process probes correctly
  refuse to call the Spark free. A later attempt to adopt the observed
  process finds it already gone; there is no retained application exit
  code or complete swap record.
- **Impact:** a successful bounded profiler capture is neither application
  completion nor proof that the model remains inside the supervisor's
  process group. This maximum-state attempt is excluded from the gate.
  Its completed `.nsys-rep`/SQLite capture can support bounded GPU
  diagnostics, without qualifying the unfinished host/model test.
- **Workaround:** run long validation commands directly under
  `spark-job`; collect bounded profiles separately with application
  lifetime and output collection kept explicitly supervised. Always
  check `busy` and the full memory/process gate before handing off a
  Spark. Do not infer application success from the profiler's exit.
- **Limits:** this is one observed launch/option combination, not an
  isolated Nsight defect or a claim about why the target later exited.
  Pins, failed native output and completed trace remain in
  `spark:~/scratch/m3-extrapolation-ds/final-max-swap/`; see
  [the final context report](experiments/m3-final-context/README.md).
  The launch wrapper is
  `spark:~/scratch/m3-final-launch/llmp-final-ds-max-swap.sh`.

## RE-038: GGML's concat has two kernels, and only the per-row one is bound by the grid's 65,535 channels, so a check that bounded both refused DeepSeek V4 past ~52K positions  (2026-09-29, status: fixed)

- **Environment:** `spark-b`, GB10, the `spark-native` build at `6c182c3`;
  the pinned llama.cpp `b29c606e2`'s `concat.cu`.
- **Observed:** `llmp-runtime` with DeepSeek V4 at `context = 262144`
  failed the 64K prompt's prefill at the chunk at 51,200: "concat beyond
  the kernels' grid" on the CSA layers' concatenation of the window cells
  and the compressed rows, F16 [512, 1, 66,560]. `concat_cuda` launches
  a block per output row, channel and sample (`dim3(ne1, ne2, ne3)`, so at
  most 65,535 channels) only for strided operands; operands contiguous in
  their first three dimensions take `concat_cont`, a one-dimensional grid
  over the plane, and whole copies along dimension 3. Llmpalooza's operation
  check (`CheckConcat`) applied the per-row kernel's limits to both, so
  every CSA layer past about 52K attended cells (the window's cells plus a
  quarter as many compressed rows) was refused. llama.cpp runs the same
  concatenation at 256K.
- **Fixed:** the check follows `concat_cuda`'s dispatch: the grid limits
  apply only where the per-row kernel runs (unit test at 53,248 + 13,312
  channels, and a strided operand still refused).
- **Impact:** a check that is stricter than its kernel's dispatch is a
  silent context ceiling; the long-context ladder found this one at 64K.

## RE-037: GGML takes [n_kv, rows] strides as 32-bit ints (flash attention's mask, `ggml_permute`), so Qwen3.8 past ~147K tokens in 3,584- or 4,096-row chunks is refused  (2026-09-29, status: worked-around)

- **Environment:** `spark-b`, GB10, the `spark-native` build at `6c182c3`
  (the prefill-chunk slice); the pinned llama.cpp `b29c606e2`: the
  `fattn-mma-f16.cuh` launch signature (`nb31`, `nb32` are `int32_t`) and
  `ggml_permute` in `ggml.c` (its `ne` and `nb` locals are `int`).
- **Observed, twice:**
  - `llmp-runtime` with Qwen3.8 at `context = 262144` refused to start:
    "flash attention beyond the kernel's 32-bit extents and strides". The
    chunk's F16 mask is [n_kv, rows]; at 262,144 cells and the default
    4,096 rows its plane is 2^31 bytes, one past `INT32_MAX`. The MMA
    kernel reads the mask only through `nb33` (int64, `ne32` is 1), so
    the truncated value would go unused; llmpalooza's launcher check
    (`validate_ext.cc`) refuses it anyway, as intended.
  - With the chunk at 3,584 rows the service started, and the 256K
    prompt's prefill failed at the chunk at 146,944 (n_kv 150,528):
    "cont on an empty or unmeasurable tensor". The fallback QSA selection
    (past 32,768 cells, RE-031) permutes the indexer's expanded F32
    scores [rows, n_kv] (2,157,969,408 bytes); `ggml_permute` computed
    the view's plane stride in `int` and gave 18446744071572553728
    (2^64 − 2^31 + …). Llmpalooza's operation check refused it before any
    kernel read through it. Upstream fixed the truncation in PR #29227
    (after the pin).
- **Worked around:** `model::Qwen38State` and `Qwen38MostRows` bound a
  chunk so an F32 [padded context, rows] tensor stays under `INT32_MAX`
  bytes, which covers both: the widest chunk is 2,047 rows at 262,144
  (the runtime caps `prefill_chunk` at 2,040, whole 8-row tiles, and logs
  it), 4,095 at 131,072 and 8,191 at 65,536. DeepSeek V4's [n_kv, rows]
  tensors are F16 masks; its fast plan's attention mask spans the ring
  and the compressed cells, so at 1,048,576 positions a 4,096-row chunk's
  mask is 2,183,135,232 bytes and the operation check refuses the last
  chunks of a near-ceiling prompt (found in review, 2026-10-02, when the
  default became 4,096 rows; 2,048 rows stay under). `Dsv4MostRows`
  bounds the chunk under 2^31 bytes: 4,096 rows to 1,030,144 positions,
  4,029 at 1,048,576 (a configured 4,096 runs 4,024; the default there
  stays 2,048 for memory).
- **Impact:** any context × rows product past 2^29 cells in F32 trips it
  until the pin includes #29227; a sparse attention path with block
  tables instead of dense masks and expanded scores removes the tensors
  ([long-context](experiments/long-context/README.md)). The M3 Qwen3.8
  fast graph built none of them, so its chunks went unbounded; the shared
  engine's QSA selection (`components/qsa.cc`) builds F32 [read cells,
  rows] masks and spread scores again, so since M3.6 the serving build
  bounds Qwen3.8's chunk by `Qwen38MostRows` once more (2,040 rows at
  262,144; found 2026-10-15, when Qwen3.8 at its default context failed
  its graph's verification). The executor's
  refusal now names the refused node and its operand, with shapes and
  strides, which is how the second one was found.

## RE-036: GGML's flash-attention mask pre-pass reads whole 8-row tiles from 1,024 query rows on, so a chunk of 1,024+ rows that is not a multiple of 8 is refused  (2026-09-29, status: worked-around)

- **Environment:** `spark`, GB10, the `spark-native` build at `c7c1ead`
  plus the prefill-chunk slice; the pinned llama.cpp `b29c606e2`'s
  `fattn-common.cuh` pre-pass as `kernels/ggml/fattn_mma.cu` dispatches it.
- **Observed:** `llmp-runtime chat` with `prefill_chunk = 4096` (both
  DeepSeek V4 and Qwen3.8) failed its first chunk, a whole 2,164- or
  2,362-token prompt, with "the mask pre-pass reads whole column tiles
  past the mask's rows"; 512-, 1,024- and 2,048-row chunks of the same
  prompts ran (their chunks were under 1,024 rows or multiples of 8).
  For 1,024 query rows or more (and a KV length a multiple of 256) the
  kernel's pre-pass (`flash_attn_mask_to_KV_max`) reads the mask in whole
  tiles of up to 8 rows with no bound on the rows, and the models' graphs
  build masks of exactly the chunk's rows, as llama.cpp's own graph does
  (`llama-graph.cpp`, at the pin and at master `8019dc563`, b11254).
  llama.cpp escapes it only because its default micro-batch of 512 rows
  stays under the threshold, and a larger one over-reads into its compute
  buffer unnoticed; upstream CUDA still has the over-read (Metal fixed the
  same bug in llama.cpp PR 29220, merged 2026-09-21, a precedent for a
  CUDA fix). Llmpalooza's launcher check refuses rather than read past the
  mask, and in the runtime a refused chunk is a node failure.
- **Worked around:** the runtime's prefill (`runtime/prefill.h`) runs a
  chunk of 1,024 rows or more in whole 8-row tiles and its remainder as a
  chunk of its own, and its chunk sizes are multiples of 8. Since the
  long-context baseline the resident harnesses' prompts and perplexity
  chunks tile the same way (`llmp_dsv4_exec`; `llmp_qwen38_exec`'s
  64-row `ChunkRows`); their other `--max-rows` paths (synthetic prefill
  benchmarks) are not covered.
- **Impact:** anything that drives GGML attention with 1,024+ query rows
  must keep them a multiple of 8, or pad the mask's rows (in the models'
  chunk inputs and graphs), or bound the pre-pass's row reads (the
  upstream fix, as Metal's).
- **Exception (slice I3, 2026-11-04):** a media prompt's chunk that takes a
  bidirectional span whole (`Llm::PromptSession::PlanRows`) can be 1,024
  rows or more and not a multiple of 8. It is safe because spans are
  refused on exact-rows masks: its masks are non-exact, padded to
  `kMaskRowAlign` (32) rows, so the pre-pass's 8-row tiles stay inside them
  (a 1,025-row chunk's mask has 1,056 rows, as a 1,032-row chunk's does).
  Checked on the GB10 by `InjectedRowsGpu` (a 1,025-row span against the
  same rows chunked at 1,032).

## RE-035: NVCC contracts `a*b + c*d` and `a*b - c*d` into different FMAs, so one expression copied into another kernel need not give its bits  (2026-09-28, status: worked-around)

- **Environment:** `spark-b`, the SDK's CUDA 13.4 NVCC, sm_121a, default
  `-fmad=true`; `kernels/image`, M3 image speed slice.
- **Observed:** the query norm fused into FlashAttention
  (`flash_attention.cu`) was meant to reproduce `HeadNormRopeComplexKernel`
  (`ops.cu`) bit for bit, from the same C++. The denoiser's latents moved
  (relative RMS to diffusers 0.0174017 → 0.0176318) while a 300-row unit
  test still matched. The SASS of the original showed the complex product
  `n0*c - n1*s` as `fma(n0, c, -(n1*s))` but `n0*s + n1*c` as
  `fma(n0, s, n1*c)`: the product fused is not the same one in the two, and
  a first explicit rewrite that guessed `fma(n1, c, n0*s)` changed the M3
  slice's pixels.
- **Worked around:** both kernels now spell every contraction out with
  `__fmaf_rn` / `__fmul_rn` as the original compiled (read from its SASS),
  the legacy plan's image is again `95fbcbc5…` and the fused plan's latents
  equal it byte for byte; the unit test runs 1,500 rows × 8 heads, enough
  that one query element in 10⁴ rounding differently shows.
- **Impact:** any "same values as that kernel" fusion should compare the
  fused output directly on production-sized data, and write the arithmetic
  with explicit intrinsics on both sides rather than trust the compiler to
  contract two copies alike.

## RE-034: CUTLASS's SM120 MXFP8 GEMM halves its speed on wide products at 8,192 rows unless its tiles are swizzled  (2026-09-28, status: worked-around)

`spark-b`, GB10, CUTLASS 4.7.1's SM120 block-scaled GEMM (MXFP8 × MXFP8,
128 × 128 × 128 tiles, ping-pong or cooperative, the persistent CLC tile
scheduler with its default rasterization), a quick A/B on an idle GPU at
Qwen3.8's shapes. At 4,096 rows the kernel is 1.9–2.5× cuBLAS's BF16
product; at 8,192 rows the wide products fall behind cuBLAS: QKV (n
10,240, k 2,560) 4.66 ms in BF16 out and 7.5 ms in F32 out against 5.3 ms,
Q (n 12,288) 5.6 and 9.0 against 6.3, while the narrow ones (n 2,560 or
6,144) stay ahead. Setting the scheduler's `max_swizzle_size` to 8 with
raster along N gives QKV 2.59 ms and Q 3.09 (F32 3.3 and 3.9), and at
4,096 rows the swizzle is slightly slower (QKV 1.31 against 1.18), which
fits an L2 working-set cliff (the A and B operands of a wave no longer
share the L2). Impact: `kernels/ggml/mxfp8_cutlass.cu` swizzles past 4,096
rows; anything else on CUTLASS's SM120 persistent GEMMs at this size
should A/B the swizzle rather than trust the default heuristic.

## RE-033: GGML's MMVQ changes its launch with the column count, so a multi-token verify's rows differ in their last bits from one-token decoding  (2026-09-28, status: worked-around)

`spark-b`, GB10, the pinned llama.cpp `b29c606e2`'s `mmvq.cu` as llmpalooza
builds it. `calc_nwarps` and `calc_rows_per_block` depend on `ncols_dst`:
on the GB10's table one column of Q8_0, Q4_K, Q5_K or Q6_K runs 8 warps,
two to four columns run 4, so each dot product's partial sums are
reduced in a different order and a column of a 4-column product differs
in the last bits from the same column run alone. Flash attention's MMA
kernel tiles and splits by query rows too, and a float product above one
column leaves MMVF for MMF or cuBLAS. A speculative verify of k + 1 rows
through upstream's plan is therefore not bit-identical to k + 1 decode
steps, one reason llama.cpp's own speculation is not (its issue #25618).
Worked around by D-092's row-invariant plan
(`mmvq_rows.cu`: MMVQ's body with the one-column launch for every
column, attention per query row). Bites again: any new multi-row path
expected to equal one-row decoding, and any comparison of llama.cpp's
speculative and plain outputs.

## RE-032: GGML's ssm_conv reads up to 31 floats past its window when the tokens exceed 32 and are not a multiple of 32  (2026-09-28, status: worked-around)

Environment: `spark-b` (GB10), llama.cpp `b29c606e2`'s `ssm-conv.cu` under
llmpalooza's dispatch (`kernels/ggml/ops_ext.cu SsmConv`), SDK CUDA 13.4.

Observed: `unit.Qwen38FusedTest.GdnConvIsTheUnfusedNodes` aborted once
under the Spark test tier's parallel run and never alone; the process
aborted without a message (the fence query's error through `.value()`).
`compute-sanitizer --tool memcheck` found 25 invalid global reads in
`ssm_conv_long_token_f32<false, 128, 4, 32>` at 40 tokens, 13–17 bytes past
the window's allocation. Past 32 tokens the launcher splits the tokens into
32-token blocks, and each block loads `d_conv - 1 + 32` columns of every
channel's row into shared memory whatever `local_n_t` is, so the last
block of the last channel reads up to `(32 - n_t % 32) % 32` floats past
the window. Only the loads are unbounded: the outputs read loaded columns
below `local_n_t + d_conv - 1`. In llama.cpp the window sits in a larger
compute buffer, so the over-read goes unnoticed.

Expected: loads bounded by the window's columns.

Impact: `CheckSsmConv` did not refuse it, so any unfused graph with an odd
chunk past 32 tokens (Qwen3.8 with `--unfused`, or a prompt's last chunk)
read past the concatenation it convolves, inside the activation region
(no fault seen there). The fused graph's `llmp.gdn.conv` does not over-read
and takes every chunk of 3 or more tokens.

Workaround (the prefill slice's review): `CheckSsmConv` refuses more than
32 tokens that are not whole 32-token blocks, and the unfused graph pads
such a window to whole blocks with copies of its first columns and drops
their outputs (the others are the same bit for bit); the fused test builds
its unfused reference the same way, with no slack. Fix upstream: bound the
load by the window's columns.

## RE-031: GGML's radix top-k picks among tied values nondeterministically, so Qwen3.8's QSA selection varies run to run past 2,051 cells, and DeepSeek V4's indexer past 4,096 positions  (2026-09-28, status: worked-around in both models' fast plans at any depth (Qwen3.8's since its long-context phase 2); fixed for the unfused graphs 2026-10-26 by `llmp.top_k.stable`; GGML's own select is unchanged)

`spark-b`, GB10, driver 580.178.04, the pinned llama.cpp `b29c606e2`'s
`top-k.cu` as llmpalooza builds it (no CUB). For rows over 1,024 columns
`top_k_radix_cuda` compacts the elements above the threshold and those
equal to it with `atomicAdd` on per-row counters (`top-k.cu:170-173`), up
to 64 blocks a row: which of several equal values land in the first k
depends on thread timing. Qwen3.8's QSA indexer selects the top
`budget + ratio − 1` = 2,051 cells from scores that are per block of 4
cells (every score appears four times) and ReLU'd (many exact zeros), so
wherever the k-th value is tied the selected cells, and with them the
attention, change between runs. Observed with M3's swap runner
(`llmp_swap_pairs`, [swap.md](experiments/fast-swap/swap.md)): the same
8,192-token prefill (16 chunks of 512) in one process, weights and state
identical, gave logits that differ from the 11th to the 16th chunk on
(positions past 5,120) in seven of twelve reruns; two processes'
greedy continuations of the same context diverged at the 10th token. The
first 8 chunks (n_kv ≤ 4,096) matched in a repeat, and short prompts
(n_kv ≤ 2,051, no selection) always do, which is why qwen38-native's
repeats were identical. Mia's vLLM is not repeatable by default either,
and its deterministic mode, the oracle's, sets `VLLM_QSA_DET_TOPK=1`
(baselines.md). DeepSeek V4's top-k
(the lightning indexer's) showed no such difference until the
prefill-chunk slice (below).
The 2026-10-04 [same-history cache controls](experiments/qwen38-same-history/README.md#cache-path-and-repeat-controls-2026-10-04)
record actual reference draft and target variation at identical prompt IDs.
Even with both recipe determinism switches on, cold and cached requests
can differ; one repeated cache path does have byte-identical target heads.
Cache counts, request order and reference repeats are required when
interpreting acceptance; this is not proof that top-k causes every
difference. See the [reference handoff](upstream/vllm.md#same-history-acceptance-varies-across-cache-paths-and-repeats).
Impact: llmpalooza's Qwen3.8 is not repeatable past 2,051 cells; any
bit-identity check there must compare against the same state, not a rerun
(the swap runner snapshots the state and runs the unswapped continuation
from it). Fix: a top-k that breaks ties by index (a patch to GGML's radix
select, or llmpalooza's own), part of the Qwen3.8 work. Since the second
prefill pass the fast graph (the default, in prefill and decode) selects
with llmpalooza's own `llmp.qsa.select`, which keeps the lower cell among
equals, and its perplexity run (3,557 positions, past the budget)
repeated exactly three times
([qwen38-native](experiments/qwen38-native/README.md#results-second-pass));
the reference (`--exact`) and unfused graphs keep GGML's top-k, and so
did the fast graph past 32,768 cells (the kernel's shared memory). Since
long context's phase 2 (2026-09-29) the fast graph selects on the device
at any depth up to its configured 262,144 (`llmp.qsa.topk`: a
byte-wise radix select over tiles of 8,192 blocks, then over the tiles'
candidates, ties to the lower cell): two runs of the same 64K and 128K
forced prompts gave identical logits at all 512 steps, so **for Qwen3.8's
default graph RE-031 is closed**
([long-context](experiments/long-context/README.md#phase-2-qwen38-flash-next-flat-with-depth)).
The reference and unfused graphs keep GGML's top-k and are still not
repeatable past 2,051 cells.

**DeepSeek V4 too** (`spark`, 2026-09-29, the `spark-native` build of
the prefill-chunk slice): its lightning indexer keeps the top 512 of its
compressed cells with GGML's top-k, the radix path once there are more
than 1,024 of them (past 4,096 positions). `llmp-runtime chat` prefilling
the same 8,088-token prompt from a cleared state in 4,096-row chunks gave
one of two last rows (top logit 22.639 or 22.914) across 7 runs; with the
radix gather replaced by an index-ordered one (an experiment on the
prepared source, not kept) 6 of 6 runs repeated exactly, so the ties are
the whole cause, not the chunking. 512-row chunks also gave two outcomes
(22.389 three times, 22.579 once) and 2,048-row chunks repeated 7 of 7,
but ties depend on the data, so no chunk size is immune. With the
index-ordered gather the prompt's result was also the same whether it
ran first or after another turn (512 and 4,096 rows), so no earlier
turn's state leaks into a cleared one.
Impact and fix as above: DeepSeek's prefill past 4,096 positions is not
repeatable either; a top-k that breaks ties by index would fix both
models.

**Worked around for DeepSeek V4's fast plan** (`spark`, 2026-09-29, the
long-context phase 2 slice): its indexer now scores and selects with
llmpalooza's own `llmp.dsv4.lid_topk` (`src/kernels/ggml/dsv4_sparse.cu`), a
radix select that keeps the lower row among equals, and two runs of the
32K forced prompt (31,705 tokens, 512 steps) gave the same logits bit for
bit (`judge.py repeat`: 0 of 512 steps differ), where before they differed
from the first step. The reference mode (`--exact on`) keeps GGML's top-k,
as llama.cpp runs it, and does not repeat.

**Fixed for every unfused selection (2026-10-26, M3.5 F13).** The M3.6
engine has no `--exact` mode: what this entry calls the reference and
unfused graphs are now the IR's `kTopK` wherever no fused selection
(`llmp.qsa.topk`, `llmp.dsv4.lid_topk`, `llmp.visible_top_k`) takes it:
QSA's and the indexer's unfused selection, the block-sparse attention's
decomposition, and `kVisibleTopK`'s primitive decomposition (whose NaN
tail relies on ties going to the lower cell). `llmp.top_k.stable`
(`dsv4_sparse.cu` `RunStableTopK`, the visible-prefix radix select with
every cell visible) now computes `kTopK`, ranked above
`ggml.top_k.radix`: the same k highest when values differ, the lower
index among equal values (signed zeros equal, NaN below every number), in
ascending index order (`kTopK`'s consumers take the set), for k up to
65,536; GGML's select stays the candidate past that and is not patched.
The CPU reference (`kernels/reference` `Order`, a stable sort) already
kept the lower index (`ExecTest.ReductionsAndSelectionsTakeTheLowerIndexAmongEquals`).
A served plan that took GGML's select changes bits only where its k-th
value was tied, which GGML decided by timing (by the bitonic network at
1,024 columns or fewer). Test: `GgmlExtOpsTest.StableTopKKeepsTheLowerIndexAmongTiesAndRepeats`.

## RE-030: GGML's tensor-core flash attention reads attention sinks past the last head when query heads per KV head are not a multiple of 8  (2026-09-28, status: worked-around)

Environment: `spark-b` (GB10), llama.cpp `b29c606e2`'s
`fattn-mma-f16.cuh` under llmpalooza's dispatch (`kernels/ggml/fattn_mma*.cu`),
SDK CUDA 13.4.

Observed: with sinks, 24 query heads over 2 KV heads (12 per KV head, as
Qwen3.8's QSA) and D = 256, the kernel faulted with an illegal address when
the 24-float sinks tensor ended flush against an unmapped VMM granule (the
over-read probe in `tests/unit/ggml_ext_ops_test.cc`). The kernel groups 8
query heads per tile (`ncols2`) and reads `sinks_f[jc % ncols2]` from each
group's first head (`fattn-mma-f16.cuh:1402`, `1889`) with no bound, so the
last KV head's second group reads 4 floats past the tensor; the Q loads and
output writes of those padded heads are bounded, the sinks are not. In
llama.cpp a sinks tensor sits inside a larger weight buffer, so the
over-read goes unnoticed and only feeds heads that are discarded.

Expected: sinks read for existing heads only.

Impact: `CheckFlashAttnMma` refuses sinks unless the heads per KV head are
a multiple of 8 (DeepSeek V4's 64 are). A model with sinks and another GQA
ratio needs a padded sinks tensor, or a kernel fix upstream.

**Checked 2026-09-28 for Qwen3.8's QSA** (24 query and 2 KV heads of 256):
it has no sinks, so the over-read does not arise; without sinks the
padded heads' loads and writes are bounded and the result matches an FP64
reference (`unit.Qwen38OpsTest.TensorCoreAttentionAtTwelveQueryHeadsPerKvHead`),
and the check still refuses sinks at that ratio
([qwen38-native](experiments/qwen38-native/README.md#re-030)).

**Owner roots (F4a, 2026-11-14):** the common owner MMA recipe reads sinks
the same way (`sinks_f[column % group]` from the tile's first head). It
takes them only on tiles of one head, or of eight where eight divides the
ratio (gpt-oss's 64 over 8), and refuses sinks on any other group and on
its runtime fallback, which has no sink term (`fattn_owner_common.{cc,cu}`,
`AcceptsOwnerAttentionCommon`).

---

## RE-029: A job's kernel launches can block its lane while the stream is busy  (2026-09-27, status: worked-around)

On `spark-b` (GB10, driver 580.178.04), `llmp_exl3_paged
--cancel-in-flight` queues the 1,023-row EXL3 prefill as one device job
behind a gate: a `cuStreamWaitValue32` on a host flag, queued first.
- The job's launches stopped returning to the submission lane while the
  gate held. They were still blocked 60 s later, and returned only once
  the gate opened. The likely cause, not measured further: the phase has
  more launches than the stream can hold pending, and the driver blocks the
  launching thread while that queue is full (its depth is not documented).
- Nothing synchronizes in llmpalooza's code: `src/kernels/` has no
  synchronizing call.

Impact: `commands.h` says a job only queues and never waits. The driver can
still make it wait, whenever the stream is busy with earlier work and the
phase is long. The device submission lane is then held. The same lane
submits the zone's page-in copies, so a long phase queued behind a slow
one can delay page-ins.
- Correctness is unaffected: leases hold until the fence, and cancellation
  still drains (the run above).
- It matters for M3/M4 latency. Likely fixes are a separate submission
  lane for the zone's copies, or phases split into jobs that fit the
  queue. Measure before choosing.

**Checked 2026-09-28: the wait is not the cause; a full stream is.**
MiaAI-Lab's `patch_ple_offload.py` (at `b8439110`) states that the GB10
reports `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS = 0` and that after a
`cuStreamWaitValue32` "the *next* kernel launch on that stream blocks the
host thread". A probe on `spark` (GB10, driver 580.178.04, driver API
13000), built with the SDK (`aarch64-e0a0c85c42806fb1`, CUDA 13.4.92
headers, clang 22.1.8), gave, in two identical runs:
- `cuDeviceGetAttribute`: `CAN_USE_STREAM_MEM_OPS_V1` (92) = 0,
  `CAN_USE_64_BIT_STREAM_MEM_OPS_V1` (93) = 0,
  `CAN_USE_STREAM_WAIT_VALUE_NOR_V1` (94) = 0,
  `CAN_FLUSH_REMOTE_WRITES` (98) = 0, `CAN_USE_64_BIT_STREAM_MEM_OPS`
  (122) = 1, `CAN_USE_STREAM_WAIT_VALUE_NOR` (123) = 1. CUDA 13.4's
  `cuda.h` has no unsuffixed `CAN_USE_STREAM_MEM_OPS`; attribute 92 is now
  the deprecated `_V1`, and Mia's 0 is that value. The current memory
  operations are supported.
- A `cuStreamWaitValue32` on a mapped host flag returned `CUDA_SUCCESS` and
  gated the stream. Behind it, 1,020 empty-kernel launches returned at
  once (the first in 6–7 µs); the 1,021st blocked the host for the whole
  3 s gate and returned 7–12 µs after the flag was written.
- Behind a 3 s spinning kernel instead of the wait, the 1,022nd launch
  blocked the same way, until the kernel ended.
- With one stream holding 1,000 gated launches, 20,000 launches and 2,000
  small `cuMemcpyHtoDAsync` calls on a second stream never blocked.

So a stream holds about 1,020 pending operations, whatever it waits on,
and a launch into a full stream blocks the calling thread; other streams
are unaffected. Mia's "next launch" did not reproduce with the driver API.

**Also blocked, 2026-09-28 (`spark-b`, same driver):** while one thread is
blocked launching into a full stream, `cuEventCreate` and
`cuStreamCreate` on any other thread block too, for as long as it is
(30 s in the probe below: until the gate opened). `cuEventRecord`,
`cuEventQuery`, `cuMemcpyAsync` and a synchronize on another, idle stream
returned at once. So a separate thread and stream are not enough: a lane
that fences its work must not make events as it goes.

**Worked around 2026-09-28 (M3's swap path):** the zone's copies, in and
out, run on a copy lane of their own (a second device service with its own
submission and completion threads over the zone's stream,
`scheduler.h` `Lanes::copy`), and the CUDA device-execution provider takes
fences' events from a pool made when it opens and kept when a fence is
released (`cuda_device_execution.h`); the paged node makes as many as its
device and copy lanes can hold fences at once (1,042), so neither makes
one as it goes. A job blocked launching into a full
stream then holds up no page-in; a DeepSeek chunk is 4,972 launches.
Checked on `spark-b` by `unit.CudaPagedNodeTest.ACopyLaneLandsPageInsWhileAJobFillsItsStream`
(a job gated by `cuStreamWaitValue32` on a host flag stops after about
1,020 of its 1,500 operations, and a 6 MiB page-in completes in 11–13 ms
meanwhile; without the pool it waited for the gate) and by the swap
runner's overlap probe ([swap](experiments/fast-swap/swap.md)). The depth
was not measured again: the test asserts only that the job stops short.

What it implies for page-in copies sharing the submission lane: the lane
must never launch into a stream that may be full. A phase of more than
about 1,000 launches, queued behind unfinished work on its stream, stalls
the lane and every page-in copy waiting behind it, while the copy stream
itself stays free. The options are the two above, now with a number:
submit the zone's copies from their own thread, or keep each stream's
queued launches under the limit (split phases into jobs of well under
1,000 launches, or count a stream's outstanding launches before
submitting). The depth is observed, not documented, and may change with
the driver; whichever design M3 picks measures it again.

**Measured 2026-09-28: a graph replay is one entry** (`spark-b`, same
driver; `unit.CudaGraphTest.AGraphOfManyKernelsIsOneOperationInItsStream`).
Behind a `cuStreamWaitValue32` gate, a stream took 1,020 replays of a
1,500-kernel graph before the next `cudaGraphLaunch` blocked: the same
depth as plain launches, one entry per replay whatever the graph holds.
DeepSeek's decode steps now replay as graphs (D-090), so a decode job
queues one operation instead of 4,972 and never fills its stream; its
prefill chunks still do.

## RE-028: cuBLAS's handle keeps a 64 MiB default workspace pool that `cublasSetWorkspace` does not free, and nsys's memory trace hides who allocated it  (2026-09-27, status: worked-around)

Environment: `spark` and `spark-b` (GB10, kernel 7.0.0-1019-nvidia, driver
580.178.04), cuBLAS 13.8.0.4, Nsight Systems 2025.3.2
(`--trace=cuda --cuda-memory-usage=true`, SQLite export).

Observed:
- `cublasCreate` makes three `cudaMalloc`s: 1,024, 131,072 and 67,108,864
  bytes. They stay allocated until `cublasDestroy`, even after
  `cublasSetWorkspace` supplies a workspace (GGML's and llmpalooza's 32 MiB)
  that later calls use. With `CUBLAS_WORKSPACE_CONFIG=:4096:2` the two
  large ones become one 8 MiB allocation, and with `:16:8` one 131,072-byte
  one, so they are cuBLAS's default workspace pool. The documentation says
  that pool is "allocated during the cuBLAS context creation" (cuBLAS docs,
  section 2.4.8). On the FP16 bridge these 64.1 MiB were the only
  API-visible memory beyond its declared buffers, identical in all 32 nsys
  passes on both Sparks.
- nsys's memory trace reports each allocation's size exactly, but not its
  caller. `--cudabacktrace` needs CPU sampling, which is unsupported here
  (`perf_event_paranoid` 4), so the pool was named only by resizing it.
- The trace's timestamps count CLOCK_MONOTONIC_RAW from the session's
  start. A program's CLOCK_REALTIME drifted from it by about 3 µs/s
  (0.24 ms after a minute).
- `nsys profile` starts `nsys --start-agent`, which leaves the launcher's
  process tree and holds `/dev/nvidia*` open.

Expected: `cublasSetWorkspace` to release the default pool, or the
documentation to say it does not. Trace time in a documented clock.

Impact: every cuBLAS handle costs 64.1 MiB beyond the workspace llmpalooza
gives it, and llmpalooza cannot free it (`CUBLAS_WORKSPACE_CONFIG` is refused as
a numerics switch). The owner decided on 2026-09-27 that it does not count
against the 32 MiB persistent-workspace figure, and that native may hold
what the bridge holds (backend-proof.md, "Memory and workspace"). To place
readings on an nsys trace, use CLOCK_MONOTONIC_RAW, anchored once by
CLOCK_REALTIME. A GPU-idleness monitor must count the nsys agent as the
run's own.

## RE-027: The Spark's SSD reads recently written data ~11% faster than data at rest  (2026-09-27, status: open)

On `spark-b` (Samsung `MZALC4T0HBL1-00B07`, ext4 root, kernel
7.0.0-1019-nvidia), 2 MiB `O_DIRECT` reads at four in flight ran at
14.7–14.9 GB/s from files written minutes to an hour before, and at
13.2–13.4 GB/s from files at rest, whatever read them (in place into host
VMM or through the landing zone, the runtime or the standalone probe).
In one run, a 9 GiB pattern file written seconds before read at
14.65–14.80, and a 16 GiB one that had read at 14.7–14.9 for the hour
after it was written read at 13.20–13.41, 90 minutes after; a GGUF shard
written six days before read at 13.17–13.41, and the FP16 artifact's shard (installed four
days before) at 12.2–13.3 against 14.3–14.9 for a `dd` copy of it.
Not fragmentation: `filefrag` on `spark-b` found the six-day-old GGUF
shards (32–49 GB) in 18–33 physical runs averaging 1.5–1.9 GB, the 16 GiB
pattern file after it slowed in 22 runs (~745 MiB on average), and the
FP16 artifact's shard in 15 runs for its 988 MB against 5 for the fresh
`dd` copy: all effectively contiguous for 2 MiB reads. The drive's write
cache (SLC) serving recent writes, displaced by later writes or by time,
fits the timing but is inferred, not proven. So the device's bandwidth for artifacts
at rest is ~13.3 GB/s, not the ~14.9 of earlier measurements, which all
read files just written (io-path, storage-queue, dmabuf-direct). Compare
paths on the same file in the same session, and state the file's age.
Evidence: [pagein-perf](experiments/pagein-perf/README.md).

## RE-026: The Spark's SSD reads 4 KiB-offset 2 MiB requests ~18% slower out of order  (2026-09-27, status: worked-around)

On `spark-b` (Samsung `MZALC4T0HBL1-00B07`, ext4 root, kernel
7.0.0-1019-nvidia, io_uring `O_DIRECT` reads of 2 MiB, four in flight),
reads of a pattern file whose offsets were 2 MiB multiples ran at
14.5–14.9 GB/s whether or not consecutive requests were in file order. With
every offset 4 KiB past a 2 MiB multiple, as an artifact's chunks are
(D-056 aligns groups to 4 KiB), the same reads ran at 14.4–14.8 GB/s in
order but 11.9–12.4 GB/s when about 60% of consecutive submissions were
locally swapped (a window of about eight). The runtime's direct reader
started queued reads in the order of their keys, which are reused mailbox
indices, so page-in through the zone hit this and in-place reads (fresh
keys, in order) did not. Worked around: the reader starts reads in arrival
order (`providers/direct_reader.h`). Keep reads of one load in file order.
Evidence: [pagein-perf](experiments/pagein-perf/README.md).

## RE-025: GB10 device memory cannot be exported as a dma-buf, and NVIDIA dma-buf mappings refuse direct I/O  (2026-09-27, status: open)

On `spark` (GB10, driver 580.178.04, CUDA 13.0 toolkit, kernel
7.0.0-1019-nvidia), `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` is 0.
`cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, ...)`
returns `CUDA_ERROR_INVALID_VALUE` (not `NOT_SUPPORTED`) for device VMM and
host VMM, with or without the PCIe flag, and for `cuMemAlloc`. The CUDA 13.4
header's `CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED` (152) is unknown to
this driver (`INVALID_VALUE`), and its "cached mapping on coherent ARM" note
does not apply. Only `cuMemAllocHost` exports. Its `mmap` is CPU-cached but
is a PFN map (`VM_PFNMAP | VM_IO`, smaps `pf io`), so `O_DIRECT`, io_uring
reads and `IORING_REGISTER_BUFFERS` into it fail with `EFAULT`.
`pin_user_pages` refuses such VMAs, and the open module's `nv_dma_buf_mmap`
says so; 610.57.04's source still maps by PFN (read, not tested). The
reverse direction works outside the documentation: a `udmabuf` of a shmem
`memfd` imports through `cuImportExternalMemory(..._DMABUF_FD)`
(documented for Jetson Thor only), and a hugetlb one is refused. The GPU treats it as host-located memory: no
L2 reuse, and 2.6 GB/s random reads with 4 KiB pages. Net: no route lands a
direct read in L2-cacheable memory on the Spark. Evidence:
[dmabuf-direct](experiments/dmabuf-direct/README.md).

## RE-024: MemAvailable misses host memory held on the per-CPU page lists  (2026-09-27, status: worked-around; the runtime counts them since 2026-10-26)

Environment: `spark-b` (kernel 7.0.0-1019-nvidia, 4 KiB pages, 20 CPUs,
driver 580.178.04), an otherwise idle host.

Observed: 64 MiB from `malloc`, written, then freed, moved `RssAnon` by
exactly 64 MiB every time, but `MemAvailable` (and `MemFree`) by anything
from 0 to 62 MiB, and by −15.8 to +70.6 MiB across the census runs' 144
control moves. Waiting 1 to 2.5 s did not help. Freed order-0 pages go to
the freeing CPU's page list and allocations are served from it, without
moving `NR_FREE_PAGES`, which `MemAvailable` reads. This kernel's adaptive
list sizes allow up to 198,125 pages (774 MiB) per CPU per zone
(`/proc/zoneinfo`, `high_max`). `cudaMalloc` and VMM backing, taken in
large blocks, moved `MemAvailable` within about 1 MiB of their size.

Expected: `MemAvailable` to follow an allocation of tens of MiB.

Impact: the M2 census rule (backend-proof.md) voided every run through its
host control. Adding the lists' pages (each zone's pagesets `count:` in
`/proc/zoneinfo`, readable by any user) to `MemAvailable` brings the host
control within 0.4 MiB of 64 MiB; the census reads that sum. Root can
drain the lists instead (`vm.percpu_pagelist_high_fraction`, compaction),
which an unprivileged harness cannot. The runtime's own reading (`platform::AvailableMemoryBytes`) adds them
too since 2026-10-26 (RE-052: 12.4 GB of them refused a serving start).

## RE-023: ext4 reuses inode numbers at once, and coarse timestamps hide the swap  (2026-09-27, status: worked-around)

Environment: the workstation (kernel 7.0.0-31-generic) with a loop-mounted
ext4 made with `mkfs.ext4 -I 128`, and `spark-b` (kernel 7.0.0-1019-nvidia,
ext4 with 256-byte inodes).

Observed: a file deleted and created again gets the same inode number
straight away on both. With 128-byte inodes ext4 has no room for
sub-second timestamps, so the new file's `st_ctim` was also identical to the
old one's (whole seconds, nanoseconds zero) and, at the same size, `fstat`
could not tell them apart. `FS_IOC_GETVERSION` did: the inode generation
differed (`dedc637f` against `7142ca29`); ext4 draws a new one for every
inode it creates. Overlayfs and tmpfs answer the ioctl with `ENOTTY`.

Expected: device, inode and status-change time to identify a file between
two opens.

Impact (until 2026-10-10, when D-056's amendment dropped the identity
comparison on reopen for a size check): the artifact reader's shard identity (`OpenShardForDirectRead`,
`src/artifact/artifact.h`) includes the generation where the file system
reports one; the replacement test fails on the 128-byte-inode ext4 without
it. Where there is none (overlayfs, tmpfs, NFS), a same-size replacement
within one timestamp tick is not detected. The request's declared argument
is a `long` even though ext4, btrfs and xfs write an `int`: FUSE copies back
up to the declared 8 bytes from its server, so the buffer must be a `long`.

## RE-022: The GB10's L2 does not keep host-located CUDA memory, so re-reads go to DRAM  (2026-09-27, status: worked-around)

On `spark` (GB10, driver 580.178.04), GPU reads of memory that CUDA
allocates at a host location miss L2 every time they re-read it. That
covers `cuMemCreate` at `HOST_NUMA` or `HOST` (llmpalooza's host VMM, whether
mapped for the CPU or not) and `cudaMallocHost`. A kernel re-reading a
4 MiB buffer gets 0 of 8,388,608 L2 sector hits and 243 GB/s (DRAM rate).
The same kernel over `cudaMalloc` or device VMM gets 98.4% hits and
1,952 GB/s. Streaming reads run at ~240 GB/s from every kind, so a
bandwidth scan cannot show the difference; that is how D-034's evidence
missed it. Blocks that write to such memory also finish more slowly
(151,936 one-write blocks: 246 vs 96 µs). GEMMs, grouped attention and
matrix-vector products re-read through L2, and ran 1.1–4.9× slower with
all their buffers there (BP-F1). Ordinary memory read through ATS
(pageable, registered, managed) is cached in L2, but it streams at only
~165 GB/s. The CUDA 13.4 headers offer no allocation or access flag for
caching, and a persisting access-policy window does not change it.
`cuMemSetAccess` refuses to map device VMM for the CPU
(`CUDA_ERROR_NOT_SUPPORTED`), and it cannot be exported as a dma-buf
either (RE-025). Measurements, options and reproduction:
[host-vmm-diagnosis](experiments/host-vmm-diagnosis/README.md).
Before placing any buffer the GPU re-reads in host-located memory on the
Spark, measure it with a re-reading kernel, not a scan. D-081 keeps
weights and state in device VMM and uses host VMM only as a landing zone.

## RE-021: GGML's graph object trips UBSan on creation  (2026-09-27, status: worked-around)

In the `cross-asan` build on `spark-b` (address and undefined sanitizers,
GGML's `ggml.c` instrumented too), `ggml_new_graph_custom` and
`ggml_graph_overhead_custom` end the process: `ggml_graph_nbytes` sizes the
graph by advancing a null pointer (`ggml.c:7424`, "applying non-zero offset
96 to null pointer"). The plain builds never notice. So llmpalooza builds no
`ggml_cgraph`: the fusion gates (`src/kernels/ggml/fusion.h`) take a node
list in GGML's order (`GraphOrder`) and count uses as GGML's graph does.
Anything else that needs a `ggml_cgraph` (the graph allocator, CPU
diagnostics) meets this first under the sanitizers.

## RE-020: The reference container denies io_uring setup  (2026-09-26, status: worked-around)

On the workstation, the three `unit.UringTest.*` tests pass, but the
default reference container used by `check:full` returns `EPERM` from
`io_uring_setup`, before any I/O. The tests now explicitly skip when setup
is unavailable (`ENOSYS`, as under qemu-user) or denied (`EPERM`), while
other setup errors still fail. Real I/O remains covered on the workstation
and by `check:spark`; an offline-container pass does not claim that coverage.

## RE-019: CUDA VMM backing escapes cgroup memory accounting on the Spark  (2026-09-25, status: open)

Environment: `spark-c4e2`, GB10, driver 580.178.04, kernel
7.0.0-1019-nvidia, cgroup v2; backing created with `cuMemCreate` through
llmpalooza's CUDA provider.

Observed: 8 GiB of device-local or host-NUMA backing moved the process's
cgroup `memory.current` by at most 40 MiB, while `MemAvailable` fell by the
full 8 GiB at creation. Device backing never appears in the process's RSS;
host backing appears there (as `RssFile`) only while mapped with access.
The driver's per-extent bookkeeping (about 34 KiB of unreclaimable slab per
2 MiB extent) is not charged to the cgroup either.

Expected: memory a process pins to be charged to its cgroup.

Impact: `MemoryMax=` on `llmp.service` would not bound the runtime's
backing, and an OOM decision based on the cgroup would not see it. The
runtime's own budget `B`, checked on every materialization, is the bound;
the memory breakdown reconciles against `MemAvailable`. Measurement:
[vmm-counters](experiments/vmm-counters/README.md).

## RE-018: Btrfs quietly serves misaligned or compressed direct I/O through the page cache  (2026-09-25, status: open; `llmp doctor` warns of an installed or spill role on btrfs since F10a, 2026-10-28)

Environment: the workstation's build tree, btrfs mounted with
`compress=zstd:1`, kernel 7.0.0-31-generic. A file opened with `O_DIRECT`
and read at file offset 1, through io_uring or `preadv`, returned the data
(4096 bytes) instead of `EINVAL`.

Expected: a refusal, as ext4 and XFS give. Btrfs falls back to buffered I/O
for direct I/O it cannot do in place (misaligned requests, and compressed
extents), so the page cache fills and the caller cannot tell.

Impact: a storage role on btrfs can pass D-034's direct-I/O probe
(`platform/direct_io.h`, which accepts btrfs) yet page through the cache,
against D-034's no-page-cache intent. Tests that expect the kernel to refuse
misaligned direct I/O accept either outcome on btrfs
(`unit.UringTest.*`). The Spark roles are ext4.
`llmp doctor` now reports a warning for the `installed` and `spill` roles when
they are on btrfs (`config::DirectIoCaveat`); the runtime still accepts btrfs.

## RE-017: A sleeping thread takes hundreds of microseconds to wake on the Spark  (2026-09-24, status: worked-around)

Environment: `spark-c4e2`, GB10 (Cortex-X925/A725), DGX OS 7.6.0, kernel
7.0.0-1019-nvidia, cpuidle `acpi_idle` with the `menu` governor (LPI-0 to
LPI-3, exit latencies 0/42/231/433 µs), cpufreq `performance`; llmpalooza's
`WakeFlag` (a mutex and condition variable) built with the pinned SDK.

Observed: after a 100–400 µs idle gap, a thread sleeping on a condition
variable took 207–283 µs at p50 and 451–485 µs at p99 to run after it was
signalled (three runs of 5,000 samples; earlier runs gave p50 from 88 to
370 µs). The workstation (i9-11900KF, `intel_idle`) took 2.7–72 µs at p50
across all runs. Polling with `yield` woke in under
1 µs on both, at a whole core's CPU.

Expected: tens of microseconds, as on the workstation.

Likely cause, not isolated: the governor choosing LPI-2 or LPI-3 for the
idle gap. Disabling idle states to confirm it is a system change that needs
the owner's approval.

Impact: a scheduler that sleeps between a launch and its completion can add
up to about half a millisecond per step at the tail. It should poll while a
critical-path completion is imminent, and sleep only when idle. Measurement
and harness: [task-lanes](experiments/task-lanes/README.md). The storage and
device submission lanes poll the same way: asleep between a load's reads
and copies, they took ~100–200 µs, and at the tail ~380 µs, to
wake for the next one, which kept the landing zone below depth
([pagein-perf](experiments/pagein-perf/README.md)). On decode (2026-09-28,
`spark-b`), a scheduler and device lane that slept between a request's
steps added 0.26–0.65 ms a step (DeepSeek, Qwen3.8); polling for 100 ms,
longer than a step, left 0.01 ms, at the cost of two cores (the
scheduler's and the device submission lane's threads) spinning while a
request steps and for 100 ms after its last step. That window is the
paged harness's (`NodeSettings::poll_window`); the scheduler's and the
lanes' defaults stay 200 µs
([swap](experiments/fast-swap/swap.md#a-lease-per-request)).

**Worked around 2026-09-28: the runtime wake (D-094,
[runtime-wake](experiments/runtime-wake/README.md)).** Waking on the GPU's
own signal is slower still on `spark-b` (same driver): a blocking-sync
event's wait returned 1.0–1.4 ms after the step's end at the median, a
host function's futex 1.4–1.7 ms, and a host function holds its stream
until the driver's callback thread runs it. So the device completion
lane sleeps through most of a fence's expected length (its stream's
recent lengths), spins only around its likely ends, and as it starts to
spin wakes the scheduler and the submission lane to poll ahead of the
completion; the scheduler polls after a step for about as long
as its client takes to ask for the next. With a synthetic 45 ms step,
the gap from a step's end to the next step's start fell from 0.56–0.67 ms
(200 µs windows, 2 cores busy) to 26–28 µs at the median, at 0.11–0.12 of
a core while stepping and none while idle; every thread polling (the
harness's 100 ms) took 9 µs and 4 cores. The idle states themselves are
unchanged: a thread that sleeps when it was not anticipated still pays
this.

**Cause confirmed 2026-09-28: the cores' power-down states (D-095,
[runtime-wake](experiments/runtime-wake/README.md#a-latency-hold)).** A
PM QoS request of 0 µs (`/dev/cpu_dma_latency`, only LPI-0, WFI) cut each
sleeping hop on `spark-b` to ~5 µs, D-094's gap from 28–31 to 8–9 µs,
the paged node's to ~10 µs, and a blocking-sync event's wake from 1.0–1.5
ms to 5–35 µs; a request of 50 µs, which still allows LPI-1 (42 µs exit
latency), changed nothing. DeepSeek's decode was no faster for it (the
~0.03 ms a step it saves is under the device's spread), so the runtime
does not hold one (D-095, not adopted); revisit for short-step
workloads.

## RE-016: Ubuntu's snapshot service has no ports archive, so arm64 packages cannot be pinned by date  (2026-09-24, status: worked-around)

`https://snapshot.ubuntu.com/ubuntu-ports/<timestamp>/` answers HTTP 401,
while `https://snapshot.ubuntu.com/ubuntu/<timestamp>/` serves the amd64
archive. With `APT::Snapshot` set in an arm64 Ubuntu 24.04 container, `apt-get
update` still fetches the live `ports.ubuntu.com` indexes, and `apt-get
install systemd` then fails with "Unable to locate package". So the arm64
install-test image (`packaging/install-test/`) takes systemd from the live
ports archive and the test prints the version it got. The SDK is unaffected:
it pins each arm64 `.deb` by URL and SHA-256 (D-070).

## RE-015: A multi-arch image digest can run the wrong architecture from the local image store  (2026-09-23, status: worked-around)

Workstation, Docker 29.8.1 with the containerd image store and qemu binfmt
registered. `docker run ubuntu:24.04@sha256:008173c2…` (the multi-platform
index digest) ran the **arm64** image under qemu-user, with only the warning
"The requested image's platform (linux/arm64/v8) does not match the detected
host platform". An arm64 `ubuntu:24.04` pulled for the D-061 qemu tests was
the local content for that digest. With binfmt registered, nothing fails, so
builds and tests silently run emulated for the wrong target. Workaround: the
reference container's `FROM` and every `docker run` or `docker build` of it
name `--platform linux/amd64` (the Dockerfile skips BuildKit's
`FromPlatformFlagConstDisallowed` check on purpose), and `doctor` inside the
container reports the architecture.

## RE-014: LeakSanitizer aborts AArch64 tests under qemu-user  (2026-09-23, status: worked-around)

Workstation (x86-64), Ubuntu `qemu-user-static` 1:8.2.2+ds-0ubuntu1.18 via
binfmt, running the D-059 GoogleTest suite cross-built with Clang 22.1.8,
`-fsanitize=address,undefined`, the D-060 static GCC 16.2 runtime and the
arm64 compiler-rt from the D-059 SDK, with `QEMU_LD_PREFIX` set to the
sysroot. All 10 tests pass. At exit, LeakSanitizer reports "LeakSanitizer has
encountered a fatal error" and the process exits 1, so a passing suite looks
failed. With `ASAN_OPTIONS=detect_leaks=0` it exits 0, and ASan still catches
the heap-overflow probe. Workaround (D-061): leak detection is off for
emulated AArch64 runs; LSan runs natively on x86-64 and on the Sparks.
ThreadSanitizer under qemu-user was not tried.

## RE-013: Ubuntu 24.04 blocks unprivileged network sandboxes (`unshare -rn`, `bwrap`)  (2026-09-23, status: worked-around)

The workstation, `spark` and `spark-b` (Ubuntu 24.04.5) all set
`kernel.apparmor_restrict_unprivileged_userns=1`. Two unprivileged ways to
deny a build its network both fail:

- `unshare -rn` stops at `write failed /proc/self/uid_map: Operation not permitted`.
- `bwrap --unshare-net` stops at `loopback: Failed RTM_NEWADDR: Operation not permitted`.

Both need an AppArmor profile or root. Workaround (D-061): the offline
build gate runs in the reference container with `docker run --network none`,
which works on the workstation. The owner's `spark` account is not in the
`docker` group; arm64 containers run on the workstation through qemu binfmt
(installed 2026-09-23, D-061). Changing the sysctl or adding an AppArmor
profile is a system change the owner has not made.

## RE-012: Pinned SGLang MiMo-V2 startup fails with a misleading processor error without torchcodec  (2026-09-22, status: worked-around)

`lmsysorg/sglang` nightly `0f6761b5` (arm64 digest `9e1fb4c3…`) on both
Sparks, MiMo-V2.6-Flash-RL. Startup, even for text-only use and with
`--enable-multimodal`, aborted in the tokenizer manager with
`No processor registered for architecture: ['MiMoV2ForCausalLM']`. The real
cause is earlier and swallowed: `multimodal/processors/mimo_v2.py` imports
`torchcodec`, which the image lacks, and SGLang's processor discovery logs and
skips modules that fail to import. Two boots were spent before the import
was tested directly. Workaround: a derived image adding hash-pinned
`torchcodec` 0.16.0 ([MiMo reference](experiments/mimo-reference/README.md));
the MiaAI recipe also installs it. The boot without `--enable-multimodal`
failed identically, so the engine builds this architecture's multimodal
processor regardless of that flag; dropping the flag with `torchcodec`
present was not tried. When a registry lookup reports "not
registered", import the module directly before debugging arguments.

## RE-011: Upstream GGML CUDA broadcast ops abort on strides above 2^32 elements  (2026-09-22, status: open)

stable-diffusion.cpp `c92d73c` built against upstream GGML `8846b79` (CUDA
13.0.3, `sm_121a`), GB10 `spark-b`, Qwen-Image-2.1 Q4_K_M at 2048²/40. All 40
denoising steps completed; the Wan VAE decode then failed
`GGML_ASSERT(s02 <= std::numeric_limits<uint32_t>::max())` in
`src/ggml-cuda/binbcast.cu:270` (exit 133). The same build matched the
patched fork's pixels exactly at 512² and 1024². The assert is unchanged in the
fork and in upstream master `179b60f` (2026-09-22), and upstream master still has
no CUDA `conv3d.cu`, which the fork adds with implicit-GEMM conv2d/conv3d.
Plausibly the fork's conv path never materializes the oversized intermediate
that upstream's im2col path passes to a broadcast op; not verified, and
upstream master was not executed. Impact: GGML CUDA elementwise/broadcast
kernels carry 32-bit stride limits, so very large activation or workspace
tensors (here a 38.3 GiB decode buffer) need chunking or different kernels.
Check tensor strides against these limits before planning GGML execution of
high-resolution image/video decoders. [Report](experiments/image-gguf/README.md).

## RE-010: Adding graph outputs changes logits with CUDA optimizations  (2026-09-22, status: open)

Pinned llama.cpp `b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`, GB10, driver
580.178.04, Gemma 4 26B A4B. A libllama patch that only appended copies of
each layer's routing IDs as graph outputs changed every logit row and 44 of
3,072 teacher-forced predictions with CUDA fusion and graphs enabled. It
changed nothing with both disabled, and the patched library matched the
official one bit-for-bit with the feature off. An eval callback that never requests data
also changed nothing. Extending a tensor's lifetime or adding outputs
changes the compute-buffer layout. A change in which fusions qualify is a
plausible explanation, but these controls disabled fusion and CUDA graphs
together: neither their individual roles nor the specific affected operation
was isolated.

Treat any graph-shape or lifetime change (instrumentation, extra outputs,
debug copies) as a potential numerical-plan change under CUDA optimizations.
Reference controls and llmpalooza's own GGML integration must compare optimized
logits exactly before assuming an observation point is transparent. See the
[fused-routes experiment](experiments/fused-routes/README.md#rejected-design-routes-as-graph-outputs).

## RE-009: Pinned ExLlamaV3 compiles x86-only CPU helpers on Spark  (2026-09-22, status: worked-around)

ExLlamaV3 `6b84a21b6f1e5da3f291b9e1019061f0de788279`, Spark AArch64,
GCC 13.3.0, CUDA 13.0.88 and PyTorch 2.14.0+cu130. Import builds every
extension translation unit, including x86 CPU feature probes, CPU MoE and
CPU collectives. The unmodified build fails on `__builtin_cpu_supports` in
`avx512_target.cpp`; host spin waits also use `__builtin_ia32_pause`.

The [external reference patch](experiments/exl3-reference/arm-reference.patch)
returns false for x86 capability probes on ARM, makes unsupported CPU MoE
and CPU-reduction entry points fail explicitly, and uses the ARM `yield`
instruction for host spin waits. EXL3 GPU kernel bodies are unchanged.
This is a bounded **single-GPU reference build**, not a portable CPU backend
or validation of upstream CPU offload or tensor-parallel collectives.
The [baseline report](experiments/exl3-reference/README.md) records the build
and execution identities. Native llmpalooza integration still adopts only its
audited operation closure; it does not inherit this whole external extension.

## RE-008: Extended reference runs do not always preserve exact top-1 predictions  (2026-09-21, status: open)

Pinned llama.cpp `b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`, GB10,
driver 580.178.04, CUDA fusion and graphs disabled. Two distinct limits surfaced
in the [full paging study](experiments/paging-feasibility/full-study.md):

- DeepSeek V4 Flash sequence snapshots reserialize identically after restore,
  but append-only continuation differs from live state on 16/1,536 top-1
  predictions (0/6/10 by turn). A same-host repeat reproduces those differences;
  restored predictions also match across the two Sparks. Raw/compressed KV and
  compressor state are present in the serializer. Cache compaction changes
  attention shapes, but neither a numerical explanation nor missing semantic
  state has been established. This is not the Gemma rollback failure in RE-007.
- Qwen3.8 Flash Next's identical untraced binary repeated on one host differs
  on 6/1,536 predictions (3/2/1). A restore probe differs on 10, including five
  before any restore, so restoration is not an isolated cause. Qwen also prunes
  the last prefill layer to output rows (`models/qwen4exp.cpp:400`); assuming
  every layer routes the whole input batch aborts capture. Record the actual
  final-layer output-only dependency, without reducing consumed input tokens.

No numerical tolerance is inferred from these counts. Capture defaults remain
strict; Qwen's explicit drift-recording mode labels failed equivalence, and
replay/locality analysis require a separate opt-in. Both large-model spill
returns use conservative recomputation in the study. Raw evidence remains in
external `paging/large-capture-2`, `deepseek-restore-probe-2`, `qwen-capture-1`,
`qwen-capture-3`, and `large-restore-probe-1`; their identities and comparisons
are retained in the study's aggregate evidence. Do not promote these reference
observations into a llmpalooza numerical or restore-compatibility guarantee.

The [image-reference follow-up](experiments/image-reference/README.md)
(2026-09-22) also finds a short Gemma configuration difference with this
llama.cpp revision and its default CUDA fusion/graph settings: a 639-token
continuation restored from 627 saved tokens matches resident execution, but
fresh-context full prefill differs at 15 of 32 generated positions, starting
at zero-based position 17. Full-prefill controls before and after image
generation match each other, so image switching is not required to reproduce
the difference. This is a free-running token comparison, not a teacher-forced
logit diagnosis, and does not establish a common cause with the cases above.
Preserve the failed cross-mode comparison rather than silently declaring
cached and recomputed trajectories equivalent.

## RE-007: Gemma sequence snapshots lose SWA history needed after prompt rollback  (2026-09-21, status: worked-around)

On Spark GB10/driver 580.178.04 and pinned llama.cpp
`b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`, the extended four-turn
Gemma restore probe changed **58/3,072** teacher-forced next-token argmax
predictions versus live full-SWA state (per turn: 0, 12, 19, 27). Ornith
changed **0/3,072**. CUDA fusion and graphs were disabled in both arms.
Each snapshot reserialized byte-for-byte identically after restoration into
a fresh context; that checks the stored bytes, not sufficient context coverage.
Raw negative evidence is `paging/restore-probe-1` on Spark, with the matched
live controls in `paging/small-capture-2`.

Pinned `src/llama-kv-cache.cpp:2080` drops cells outside the final SWA window
when serializing an individual sequence, even with full-SWA allocation.
Gemma uses standard SWA of 1,024 tokens. Its first snapshot ends at position
8,105 and retains SWA positions 7,082–8,105. The canonical next prompt shares
only 7,335 tokens: its first resumed query needs positions 6,312–7,335,
including **770 positions absent from the snapshot**. The next two returns
have the same missing-window count. Successful tail removal does not detect
this gap. Physical cache compaction also changes attention shapes
(`llama-kv-cache.cpp:1250`), but the missing dependencies alone invalidate
assuming equivalent restored execution; the prediction changes are not
classified as harmless numerical noise.

The native session and restore harnesses now check the earliest retained
position against the model's actual SWA window before reuse, including after
full-SWA restoration. They reset and recompute when coverage is insufficient,
following the conservative checkpoint-coverage principle in pinned
`tools/server/server-context.cpp:3297` and `:3349`. They have no older
checkpoint to restore. Replay uses captured recompute routes for Gemma
sequence-spill returns with prefix rollback, and rejects apparent reuse from
legacy normal-SWA captures by selecting the conservative recompute scenario.
Serialized byte identity and a successful short response do not establish
that a checkpoint supports arbitrary template rewrites. The earlier A→B→A
six-token rollback's matching output remains a narrow observation, not a
proof of complete retained-window coverage. Full-history snapshots would be
a different, larger spill contract and are not established by this probe.

## RE-006: Reading MoE routes through the llama.cpp callback changes the CUDA path  (2026-09-21, status: worked-around)

On the pinned reference `b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`,
GB10/driver 580.178.04, a callback at `ffn_moe_topk-N` changed 51 of
3,072 teacher-forced next-token argmax predictions over four Gemma turns.
A repeated untraced control matched all 3,072 original control predictions;
the first traced difference occurred before any conversation reuse. The
short first-cut 118-prediction probe had matched, so it did not expose this.

The scheduler splits and synchronizes the graph at requested callback nodes.
The pinned CUDA implementation has a fused routing operation spanning the
selected top-k view, so this observation point changes the execution path.
Disabling both CUDA fusion and CUDA graphs in **both** traced and control
runs (`GGML_CUDA_DISABLE_FUSION=1`, `GGML_CUDA_DISABLE_GRAPHS=1`) restored
exact prediction equality in the extended retained and recomputed Gemma
captures. Those two settings were changed together; this does not isolate
their individual effects or prove bitwise-logit equivalence.

Keep instrumented-route experiments explicitly matched to their control
configuration, and keep their timing separate from the reference's normal
optimized path. See the
[paging-feasibility experiment](experiments/paging-feasibility/README.md).

**Fusion-preserving capture (2026-09-22).** Reading each layer's IDs at the
end of its gated-activation fusion group, before the down projection
consumes them, keeps upstream fusion and CUDA graphs: logits were
bit-identical to untraced runs on all 3,072 Gemma and 3,072 Ornith outputs,
using the unmodified image
([fused-routes experiment](experiments/fused-routes/README.md)). With fusion
and graphs off, the same read point reproduces the study's recorded routes
exactly. The optimized plan and the plan with both disabled select different
expert sets in 40–43% of token-layer rows, rising with depth. The study's
routes describe the plan with fusion and graphs disabled. New captures should
use the boundary read and re-check untraced equality per model/revision; the
recorded captures were not redone.

## RE-005: Spark perftest warmup option stalled an RDMA-CM sweep  (2026-09-21, status: worked-around)

Environment: both Sparks, kernel `7.0.0-1019-nvidia`, ConnectX firmware
`28.45.4028`, `rdma-core 50.0-2ubuntu0.2`, Ubuntu perftest
`24.01.0+0.38-1build2` (binary reports 6.20), RoCE v2 / MTU 1024.
An `ib_write_bw -d rocep1s0f1 -R -p 18700 -a -n 1000 --report_gbits
--perform_warm_up` server/client pair failed to finish within 90 seconds;
both remote timeouts returned 124. Removing the optional warmup flag
completed the sweep, and the subsequent repeated baseline passed. Duration
tests discard a one-second start/end margin instead.

This is an observed option-combination timeout, not an isolated root cause
or evidence that the DAC requires a reboot. The excluded pilot receipt and
logs remain in workstation `/tmp/llmp-interconnect/host-sweep/`; the
[baseline report](experiments/interconnect/README.md) records the working
protocol. Also, `ib_write_bw --version` prints `Version: 6.20` but exits 1;
do not treat that informational exit as a failed transfer.

## RE-004: llama.cpp Gemma slot restore reports success but default SWA re-prefills  (2026-09-21, status: worked-around)

Environment: `spark-c4e2`, GB10, driver 580.178.04; pinned llama.cpp
`b29c606e28a01b1bc8c1351026a0fa6e616bf6c4` in the CUDA 13.3 ARM64 container;
Gemma 4 26B A4B Unsloth UD-Q4_K_M. Full identities and the retained
[smoke harness](experiments/reference-setup/README.md) accompany the result.

With an 8192-token context, f16 K/V, one slot, batch/microbatch 512, and
default SWA retention, the slot save and fresh-process restore endpoints
both reported **627 tokens / 141,268,896 bytes**. A 639-token continuation
then re-evaluated **all 639 tokens**; the server logged a full prompt
re-processing fallback due to missing cache data. The equivalent resident
continuation evaluated 18 tokens after an internal checkpoint rollback.
The prompt was shorter than the 1024-token sliding window. Successful
serialization counters therefore do not establish useful continuation reuse.

The pinned [server source](https://github.com/ggml-org/llama.cpp/blob/b29c606e28a01b1bc8c1351026a0fa6e616bf6c4/tools/server/server-context.cpp)
uses SWA coverage thresholds and context checkpoints when deciding whether
the common prefix can be reused. `--swa-full` disables that SWA checkpoint
path. With it, two runs restored the 627-token prefix, evaluated only the
12-token extension, and matched all 32 resident-continuation output token
IDs. This is a measured workaround for this pinned configuration, not a
general fix for all hybrid models or proof of long-context coverage.

Cost: logged KV allocation grows from **460 MiB** (160 global + 300 SWA)
to **1760 MiB** (160 global + 1600 full-SWA) at this context. Keep the
normal/windowed and full-SWA reference configurations separate in the
A→B→A experiment and include their actual memory costs. To reproduce the
negative control, remove only `--swa-full` from an external copy of
`smoke.py`; its restore assertions must fail rather than report a pass from
the matching API counters. The two differing continuation token streams in
the negative control alone are not evidence of corrupted KV: they used
different prefill paths. No upstream fix is claimed.

Long-context follow-up: the [A→B→A report](experiments/reference-aba/README.md)
reproduces this behavior at context 32,768. Three default-SWA restore trials
reported 18,303 restored tokens but processed all 18,339 continuation input
tokens. Full-SWA restore reused 18,297 and processed 42, matching every
118-token output. The six-token difference between saved and reusable
counts is legitimate: Gemma's canonical chat template removes the empty
generation-only thinking marker from completed turns. Compare the actual
longest common token prefix, not just the save API's count. A separate
early/late notebook recall check passed. Also retain the measured decode
speed distinction (about 27–28 tokens/s live/recomputed full-SWA versus
46–47 after restore/default SWA); its cause was not isolated here.

## RE-003: nvme-cli 2.8 feature control requires --value, and zero has a different printed form  (2026-09-21, status: worked-around)

Environment: Spark, installed nvme-cli 2.8-1ubuntu0.1. During the bounded
interrupt-coalescing comparison, a command using `set-feature -f 8 -v 263`
set zero: `-v` is **verbosity**, not value, in this version; the value option
is `-V` or `--value`. Also, `get-feature` prints nonzero as
`Current value:0x00000107` but zero as `Current value:00000000`. A parser
requiring `0x` rejected zero, including during the attempted cleanup.

The hardware readback exposed the mismatch before any A/B measurement was
retained. The original value was restored with
`nvme set-feature /dev/nvme0 --feature-id=8 --value=263`, then independently
read back as `0x107`. The comparison was rerun in full with long options,
both output forms accepted, and verified restoration. Do not trust mocks
based on remembered short flags for a device-control command: check the
installed tool's help and read back the actual state. The retained
[coalescing harness](experiments/io-path/coalescing.py) records the original
value before changes and bounds/restores its temporary setting.

## RE-002: cuFile compatibility mode rejects a descriptor opened with O_NOFOLLOW  (2026-09-21, status: worked-around)

Environment: `spark`, GB10, driver 580.178.04, installed libcufile package
1.15.1.6-1 (reported API version 2.12), Linux 7.0.0-1019-nvidia, ext4.
The I/O spike opened its private regular file with
`O_RDONLY | O_DIRECT | O_CLOEXEC | O_NOFOLLOW`; `cuFileHandleRegister`
failed with **5019 / CU_FILE_INVALID_FILE_OPEN_FLAG**. The library log
reported unsupported open flags `229376`. Native direct reads on the same
descriptor worked.

The comparison harness keeps its validated original descriptor open,
reopens `/proc/self/fd/<fd>` with `O_RDONLY | O_DIRECT | O_CLOEXEC`, and
checks device/inode identity before registering that new descriptor with
cuFile. This preserves file identity without following the original user
pathname again. Registration and subsequent GPU-verified reads then passed.
Do not respond by removing path protections from the original file open.
See the [I/O experiment](experiments/io-path/README.md) and its retained
`main.cc`. This workaround is confined to the comparison backend; the
native direct-file candidate does not need it.

## RE-001: CUDA 13.0 NVCC rejects C++23 even with a C++23-capable Clang host  (2026-09-21, status: worked-around)

Environment: x86-64 Ubuntu 24.04, NVCC V13.0.88, Ubuntu Clang 18.1.3;
AArch64 cross target using the Spark DGX OS 7.6.0 snapshot, GB10 `sm_121`.
Passing `-std=c++23` to NVCC fails before compilation with
`Value 'c++23' is not defined for option 'std'`. Clang's support for C++23
does not establish NVCC front-end support. This corrects the expectation
in D-010's original context; its allowance for a separate CUDA dialect
already covers the fix.

The older-toolkit comparison used C++23 `.cc` files and C++20 `.cu`
files and passed cross-built and native Spark runs. The selected D-032
pin instead uses Toolkit 13.4.2 / NVCC 13.4.92, which accepts C++23;
both execution paths passed with an explicit C++23 host/device feature
probe. M1 should use C++23 throughout for that selected SDK. Do not
silently fall back to the installed 13.0 compiler and assume the same
dialect support. See the [reproduction and pins](experiments/toolchain-smoke/README.md)
and [NVCC 13.4 options](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html).
