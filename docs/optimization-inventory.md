<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Optimization inventory

[Pre-M4 E7 routed decode](experiments/prem4-dsv41-e7/README.md) on GB10
measured 183.6 GB/s at one token for mixed EXL3 and 167.2 GB/s for TFQ6
1.00 bpw after review. Both operators improved at two and four tokens.
TFQ6 remains below its 180 GB/s one-token target. Three interleaved
blocks versus `7269fef7e` showed 5.7–6.3% faster TFQ6 decode. Short
prefill reached parity after extending to six blocks. Splitting
integer bias by warp parity preserves the 144-byte block but leaves
FP32 reduction order changed. Greedy IDs diverged on both prompts.
The initial Mia build improved plain decode by 7.0–8.5% and scored
19/22 on GSM8K. Those runs preceded restoration of the original executor
prefetch policy. Neither initial Mia trace showed prefetch across routing.

This inventory covers the current model graph builders, kernel families and
shared execution machinery. It also keeps rejected implementations in view:
a useful preparation, scheduling or reduction step can survive a negative
whole-kernel result. The owner requested this cross-family pass during M3
on 2026-09-29. The linked source declarations are the authoritative lists
of individual implementation identities; this document records techniques,
consumers, eligibility and evidence.

The [current M3 closure status](m3-optimization-status.md) separates completed
review experiments, rejected candidates, selected native changes and open
engine gaps. Individual positive factors do not establish pipeline parity.

The [GGML 0.26.0 release integration](experiments/ggml-release-refresh/README.md)
retains the compact routed worklists, padded preparation, IQ2 occupancy bridge
and independent-owner attention adapters. Native FP4 packing and attention
launch geometry follow the refreshed source interfaces. Its focused operand
controls qualify this integration; prior model quality and speed measurements
retain their historical pins. Recheck each affected model against the new
reference before admitting its current recipe.

The [D3a GGML v0.9.0 integration](experiments/m35-d3a-ggml-v090/README.md)
adds compile-time nullable-KV-row specialization, recovering 16–20% in the
selected dense attention kernels while retaining every correctness barrier.
Qualified shared-I16 Q8 products cover explicit rows 1–15, share activation
preparation and reuse it across paired outputs without expanding stored
weights. GLU fusion yields only when both primitive products have real I16
qualification. Generic history-copy drafting keeps the common continuation
of all same-length longest matches, avoiding ambiguous proposals while
retaining target verification. The final [Gemma26 nine-block gate](experiments/m35-d3a-ggml-v090/gemma26-qualified-glu-final-speed.json)
and [Gemma31 seven-block gate](experiments/m35-d3a-ggml-v090/gemma31-history-consensus-v060-speed.json)
pass their original matched bounds with the recorded runtime/transfer scope;
selected-kernel gains alone do not establish model parity. Rejected schedules
and limits remain linked in the experiment record. Required local qualification
is complete; manual upstream submission remains a separate follow-up.

The [2026-10-01 implementation snapshot](experiments/optimization-inventory/README.md)
adds the independent native request slots, positive private BF16 head-sharing
factor, rejected shared-worklist/exact16 controls and cross-family boundaries
on batching and weight reuse. Its priority order follows the current M3 gaps.

The [Gemma3 native runner](gemma3.md) consumes held-request direct steps,
unchanged-placement checks, Clear backing reuse, graph capture beside eager
execution and state-only prefill through the shared skeleton. Its bounded C1
own controls pass. The primitive first stock screen has one positive-margin
greedy difference; separate plain-norm and quantized-GeGLU diagnostics select
610 and 35 steps without changing those heads. D256 norm/RoPE alone selects
203 steps but preserves the miss. These are bound-plan selection counts,
excluding Setup probes and graph replay.

The [checked-chain C1 screen](experiments/gemma3-execution/README.md#checked-norm-chains-exact-bounded-c1-quality)
extends the norm/ADD approved-width gate to 2560 with FP64, both-order,
fresh-capture and refusal controls, using the unchanged upstream launcher.
Combined norm/RoPE and norm/ADD select 203/202 steps and restore all 33 stock
heads byte for byte. Adding eligible generic norm and quantized GeGLU selects
205/35 more steps and preserves exact heads. One full-host-head RNNR screen
has exact generated IDs/final heads and +2.47% native paid latency; all policies
remain diagnostic and default off. Broader quality, performance and optimized
batching remain open.

The [device-greedy C1 screen](experiments/gemma3-execution/README.md#device-greedy-exact-choices-and-backend-sampler-comparison)
transfers the kept device argmax to explicit `Work::token` publication, with a
separate shape/cache key and funded output. All 32 choices, final heads and
initialized state remain exact; two allocated slots prove alias/mixed-output
refusal before mutation, while only one executes. A short RNNR against stock's
original public backend greedy sampler retains exact histories/final heads
and +2.46% native paid latency. Stock reports full 262208-element sampled rows;
this is no zero-copy claim. Broader quality/performance and optimized batching
remain open. At this C1 snapshot, the H16/32 owner-attention gate excluded
Gemma3's H8 shape; the explicit C2 transfer below closes only its two-owner
D256 case. Lookahead was open at that C1 snapshot; its later transfer is recorded below. No optimization transfers automatically.
The [measured public-binding check](experiments/gemma3-execution/README.md#allocation-free-binding-validation-measured-host-cost)
now validates all 444 fixed typed descriptors and distinct resource indices
without reconstructing role/resource vectors or rebinding the model. Public
mutable graph/source checks remain per call. The duplicated source-validation
pair falls from 213.776 to 16.5198 µs at scalar259/read512; the same bounded
backend-greedy RNNR retains exact heads/choices/state and narrows native paid
latency to +0.56%. All 17 focused tests pass, including mutations of every
binding descriptor. Wider contexts, broader batching and sustained
qualification remain open.
The [independent-prefill C2 screen](experiments/gemma3-execution/README.md#independent-prefill-c2-decode-screen)
reuses owner attention for D256/H8/GQA2 only with two actual owners, logical
cohort2 and offset0. Packed Q is a view, masks join once per wave and K/V keep
independent roots. Existing H16/32 gates and the upstream kernel are unchanged.
Packed/owner byte identity, FP64, actual occupancy/grid/workspace and fresh
replay pass at cells256/512/1024, with H8/D512 and wider-cohort refusal controls.
The explicit model recipe selects 68 owner steps across its full-head and
greedy plans; these are bound-plan counts, excluding replay and Setup probes.
Its own initialized states/64 choices/final heads remain exact through Clear,
refusal and spill/restore. The stock screen has zero greedy differences,
64/66 byte-identical heads and −0.005323% relative conditional-loss delta;
one short RNNR retains exact histories/final heads at +2.08% paid latency.
The one-column quantized GeGLU fusion applies to independent prefill/frontiers,
not the joined two-column decode. The option defaults off internally; the
[bounded serving recipe](experiments/gemma3-execution/README.md#bounded-serving-unequal-widths-and-wrapped-rings)
selects it explicitly at context<=4096/rows<=128/two owners, with actual
unequal-width/ring/departure and checkpoint/adoption/HTTP controls. At that
snapshot unequal padded widths retained ordinary segmented attention and
passed strict greedy/loss screens, without full-head equality. Serving now reuses an unchanged held
cohort after validation, as DeepSeek/Qwen do; a native HTTP old/new bookend
improves cached C1/C2 latency 3.62%/3.18% with exact responses/usage (n2).
Independent-prefill state-only-overlap runner screens retain +0.96% C1/+2.36% C2
paid latency versus stock; stock's unchanged sampler copies full sampled-logit
rows. These are distinct boundaries, not universal parity.
The [compatible-prefill transfer](experiments/gemma3-execution/README.md#compatible-joint-prefill-and-common-attention-reads)
now joins equal 2–128-row plain chunks through the shared prompt seam, with
explicit total-wave256/per-owner128 funding and scalar checkpoint/scoring
fallback. Packed real K/V activations restore stock multirow MMA geometry;
funded zero K/V and invisible mask tails give unequal decode owners the common
stock read width while preserving their actual state/source descriptors. All
216 strict transitions pass; unequal/ring/short heads are 73/74, 70/74 and
74/74 exact. The short matched C2 cycle remains 1.49% above stock. Actual
HTTP joined-prefill/restart controls pass; a native cold C2 endpoint bookend
improves 14.03% with exact IDs/usage. The endpoint and runner comparisons
measure different boundaries.

The [internal H8 C4 foundation](experiments/gemma-h8-c4/README.md) reuses the
existing four-bank D256/GQA2 owner specialization with a closed no-softcap host
admission. Packed original-MMA operands and captured replays are bitwise exact;
four states/heads and every unequal-padding split have explicit funding checks.
One equal-width model screen has zero native/stock strict differences and
146/148 exact heads, with native solo 148/148 exact to stock solo. Both engines
show the same 12 positive solo/C4 choice changes, so concurrency stays open.
Short C4 RNNR is +3.29938% versus stock (n2). The
[actual H8 C3 transfer](experiments/gemma-h8-c3/README.md) now reuses that same
launcher with canonical three-root admission and both mixed-padding funding
splits. Original packed-C3 operands/replays are exact; a pause/catch-up/C4-rejoin
model schedule retains exact own state and zero stock strict differences
(147/148 exact heads). This qualifies that internal schedule, with no new timing
or solo/batch allowance. The [grouped H8 wide transfer](experiments/gemma-h8-wide/README.md)
now reuses existing whole-C8/C12 and canonical partial C5..7/C9..11 carriers,
with one common read maximum across groups and unsplit whole-wave products.
Every padding multiplicity is funded. One unequal/continuous twelve-state
schedule passes zero strict differences over 472 heads / 468 targets (276 exact),
with exact own device/state/peer/restore controls. Public slots remain at two;
cap50 wider cohorts and concurrency/public adoption stay open. A separate C12 RNNR preserves exact 384 natural choices/cursors and own
final-head repeats, but fails its original cross-engine final-head byte gate
(maximum delta 1.90735e-6, zero argmax differences). Descriptive n2 wall is
+11.3219% total / +23.5760% decode. All 32 paid decode paths replay; capture does
not explain that gap. Derived short-root materialization is 408 K/V Concat
outputs / 816 MiB writes per wave, a source-backed causal lead rather than
measured copy latency. The subsequent
[whole-C12 bounded factor](experiments/gemma-h8-wide-bounded/README.md)
selects the existing bounded D256/H8 kernel for canonical four-root/logical12
carriers, with a deliberate all-short-group contract under the global mask
maximum. It removes those 408 CONCAT nodes without changing logical partitions
or floating kernels. Operand/FP64/fresh replay and a same-binary native bookend
preserve all choices/cursors/final heads; n=2 decode falls 21.0667%, total paid
latency 8.26029%. The option defaults false, all partial bounded shapes stay
closed, and the earlier stock final-head-byte FAIL remains. Other store/grouping
costs remain unmeasured leads; prior Gemma31 store grouping was end-to-end
neutral. No retrospective allowance or fresh stock parity claim follows.

Both Gemma4 profiles' [common-read repair](experiments/gemma4-common-width/README.md)
recovers their unequal-prefix strict failure. The
[bounded-root transfer](experiments/gemma4-bounded-owner-roots/README.md) removes
temporary K/V zero-tail copies while retaining exact actual writers, common
logical grid/mask/partition/fixup arithmetic and neutral empty physical
partitions. Equal widths keep the legacy path. H16/H32 D256/GQA2 and D512/GQA8
operator controls, exact short/physical-ring stock heads and initialized-state
restore/replay pass. Same-binary paid latency falls 6.01% / 5.24% (26B / 31B),
within 0.1% of current stock on short n2 screens. The ordinary factory selects
context<=4096/exactly-two-slot configurations after checked HTTP joined-wave,
selected-plan and cached restart controls. Internal flags remain default-off;
configured-four C2, wider/partial geometry and broader serving performance remain
open. Transfer to H8/no-cap Gemma3 and H8/cap50 Gemma2 retains each family's
separate admission/model evidence; merely widening a cache view remains invalid.
Gemma4 multirow prefill also needs a new transform because the current
attention transform admits one query and its packed mode requires at least
four owners. Gemma2 now reuses the shared prompt seam after its distinct cap50
operand and representative model controls below. Gemma2 GPU masks and funded
lookahead/capture now have focused adoption controls; wider cohorts, remaining
memory/swap work and sustained qualification remain open.
The exact stock Gemma3 graph gathers final attention and residual rows before
post-norm/FFN, matching this native frontier. Both ordinary bounded Gemma4
profiles instead retain the full final FFN before frontier publication, matching
stock's row shape. Their small same-geometry heads are byte-exact and paired
C1/C4 cost screens preserve all emitted tokens and histories. This requirement
does not transfer to Gemma3. See the [matched controls](experiments/gemma26-production/README.md#http-lifecycle-screen).

Gemma4 [unchanged held-cohort selection](experiments/gemma-held-cohort/README.md)
transfers the existing Qwen/DeepSeek scheduler-call guard to the actual HTTP
per-unit selection path. This changes no graph arithmetic or batching policy.
Its endpoint A/B is separate from the serving-driver reference below, which
selects its cohort once per cycle.

The [current corrected Gemma4 reference](experiments/gemma-current-backend-greedy/README.md)
adds 8K C1/C4 ordinary d812 backend-greedy quality and short paid cycles for
both profiles. All 1,290 complete heads and natural histories agree exactly.
The native timing path chooses device tokens; ordinary stock greedy retains
full sampled-logit transfers. This closes those representative quality screens,
without treating the token API as proof of stock token-only host traffic or
engine-cycle results as actual HTTP per-unit cost.

The [Gemma2 C1 slice](experiments/gemma2-execution/README.md) reuses the
held-request runner, ring state, retained Clear and graph machinery. Its
width2304 norm/ADD operand control passes both ADD orders, scalar/128 rows and
fresh capture inputs. Explicit norm/Mul, quantized GeGLU and norm/ADD selection
reproduces all 33 bounded stock full heads byte for byte; replay, initialized
state restore and device-greedy own controls also pass. No Q/K norm/RoPE fusion
is assumed; runner fusion defaults remain off. The separate opt-in
[Gemma2 C2 owner transfer](experiments/gemma2-owner2/README.md) qualifies
D256/H8/GQA2 cap50 with actual true-specialization occupancy, original stream-K
partitions and exact scratch funding. Operand packed/owner results are
byte-identical; bounded small/ring quality has zero strict differences and
65/66 plus 66/66 exact heads. Ring restore-next and eager/capture controls
pass. Short n=2 native paid latency remains 1.49% above original stock, with
exact natural histories/final heads. Independent prefill, equal-width one-row
C2 decode only in that earlier screen.
The [Gemma2 serving transfer](experiments/gemma2-serving/README.md) now qualifies
real F16 packed prefill and common-width decode padding with cap50 physical-
stream/FP64/fresh capture controls. It preserves per-owner 128/local 4,352 and
funds total wave 256. All 76 representative 256/768-prefix stock heads are exact;
five ordinary HTTP cases include actual joined groups, system-role refusal and
kept restart replay. The short C2 RNNR retains a 5.78% native latency gap (n=2)
with exact natural histories/final heads. One matched node-level timeline
binds all 32 paid steps by vocabulary projections and graph/eager correlations:
52 full-cache padding concatenations per native step sum to 23.42 ms over
32 steps, while stock has none. Native owner attention is faster; equal-count
product timing differences have no established cause. The trace is attribution,
not a new latency ratio or predicted saving. The separate
[bounded-root causal screen](experiments/gemma2-serving/README.md#copy-free-bounded-owner-reads-2026-10-07)
now removes full-cache materialization for cap50 D256/H8/C2 while preserving
logical partitions and original tile arithmetic. Actual aligned widths bound
nonempty reads; absent partitions publish neutral metadata/numerators without
preloading a missing tile. Four poisoned operands remain byte exact to padded
original MMA, with FP64 and fresh replay controls. All 76 small native/stock heads
are exact; representative wrapped 4,352/4,864 roots preserve exact native state
and padded/bounded heads, with 73/76 exact stock heads and zero strict choices.
One same-binary padded/bounded BNNB plus original stock bookends lowers native
paid latency by 5.2588%, to +0.09665% versus stock (n=2, short C2). The existing
bounded serving recipe selects it and repeats all five HTTP cases/two clean
restart epochs with actual bounded selections. Internal defaults and
zero-softcap/D512 paths retain their original contracts. This includes storage/launch effects,
not a promise to recover the earlier summed copy duration. Broader context,
ring/chunk geometries, cohorts, memory/swap and sustained qualification remain
open; no endpoint timing was made.

The [Gemma3 copy-free transfer](experiments/gemma3-execution/README.md#copy-free-bounded-owner-reads--2026-10-07)
admits no-softcap D256/H8/C2 under the same checked actual-root, mask, stride
and common logical partition contract. Exact bounded occupancy is queried;
legacy/equal-width paths and internal defaults remain unchanged. Four poisoned
operand configurations match the padded original MMA byte for byte, with FP64
and fresh replay controls. Native small/wrapped ring policies retain exact
heads/state; stock has 73/74 and 70/74 exact heads and zero strict differences.
One same-binary n=2 native bookend lowers short paid latency by 5.77372%, to
−0.29466% versus original stock, with identical natural choices/final heads.
The existing bounded serving recipe selects the policy; four HTTP aggregate
cases/two clean epochs pass with actual bounded selections. No per-family
floating kernel arithmetic or quantized storage format changes; broader cohorts,
context/memory/swap and sustained gates remain open. These wall measurements
include policy storage/launch effects and do not convert an earlier summed
copy-kernel duration into predicted latency savings.

An available implementation is not necessarily selected by a model's plan.
Transfer a technique only after checking its actual call sites, operand
types and strides, shapes, arithmetic, scratch accounting and lifetime.
Measure the eligible shape and the whole model. A lower register count or
fewer launches alone is not a speed measurement. D-085 permits different
reduction order at the same quality; our own rollback, repeat and restored
continuation remain exact. Changes that trade quality for speed need an
explicit per-alias quality/performance mode, off by default.

Before closing a model's qualification, review its learnings against the
previously implemented models, particularly Gemma 26B (owner, 2026-10-05).
Apply eligible improvements and verify matched correctness, performance,
batching and memory on each recipient. Record ineligible shapes or formats
and measured negative results; availability alone does not establish a
transfer.

The complete literal ds4 path was a temporary benchmark reference for
matching the configured end-to-end performance and restoring native stages
individually to isolate the causes; the mechanisms adopted from it are
recorded in this inventory and the M3 record. Its unused reference code left the
tree on 2026-10-04 (commit `ec8af04` is the last that holds it); only the
original output-A and F16-Q token-tile HCA cores that production selects
remain. [Matched-pipeline study](experiments/ds4-complete-plan/README.md).

The matched 8K reference's [paid-chain profile](experiments/ds4-restoration-profile/README.md)
puts routed FFN at 35.55% and attention output at 17.94% of measured GPU
time, with all eight full heads byte-identical to original ds4. The first
[native output-B restoration](experiments/ds4-native-outputb/README.md)
retains the paid D4 producer and sanitizer: rate ratio 0.9983, all twelve
full heads and three complete original-input operator outputs byte-identical.
The measured output chain also includes output-A and HC expansion.
Separate FFN weight layout, consumer and fusion controls before interactions.
The native consumer remains available in the private benchmark; production
dispatch is unchanged. The first [routed-FFN factor](experiments/ds4-routed-ffn-first-axis/README.md)
compares paid producer/gather + fusion/storage: Materialized is 2.35% slower
than Direct at 8K, with twelve full heads and complete captured D2S6/down
outputs byte-identical. Keep Direct; no new gather adapter is justified by
that bounded gap. The matched 32K pipeline reproduces every original final
logit byte at 0.993× its throughput. The [captured native IQ2 restoration](experiments/ds4-native-iq2/README.md)
combines current compact products with the original suffix and runs at
0.866× Direct. The [preparation capture](experiments/ds4-native-iq2-prepared/README.md)
now proves every native/original D4 payload byte equal; borrowing either
payload reproduces native gate/up exactly. Producer removal saves about
4–6% of this resident pair's time. The [same-D4 standalone consumer control](experiments/ds4-native-iq2-consumer/README.md)
measures native at 0.880357× original resident rate. Its [J128/J64 follow-up](experiments/ds4-native-iq2-j64/README.md)
keeps all outputs exact but reduces rate by 4.92%; retain J128. Weight
loading, paired-launch structure and remaining arithmetic/compiler factors
still need separate causal controls; historic compound times cannot isolate them.
The [query-B consumer factor](experiments/ds4-query-b/README.md) keeps paid
original D4 and every other literal stage, including output-B: native
borrowed-D4 Q8 MMQ is 3.110% slower at T4096/K1024/M32768, with 0.430%
bookend movement. Original full heads remain golden; native repeats exactly
with the same final argmax but different logits. This closes one consumer
screen, not Q/KV producers or a quality gate; no cross-family gain is claimed.

The [M3.5 legacy primitive screen](experiments/m35-legacy-quants/README.md)
extends Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL row-invariant and joined VecQ mechanics,
with shared input preparation and original per-column arithmetic. Q5_1 at
Gemma's K704/N2816/128-expert/top8 shape shows a P1 gain only for synthetic
disjoint four-row routes; two/eight shared experts favor ordinary MMVQ, and
P4 loses in all measured patterns. No universal Gemma dispatch or format/
model supported status follows. Ordinary partial output-row blocks are
explicitly refused where pinned MMVQ would over-read (RE-045); the own
row-invariant kernel guards them.

The [bounded dense31 serving bridge](experiments/gemma31-serving-bridge/README.md)
now selects the checked ordinary recipe only at resolved context<=8192/slots<=4,
with current-pin quality/corpus and HTTP/default-selection controls. Broader
contexts/cohorts preserve their prior recipe, and Gemma26 has its own
[bounded recipe](experiments/gemma26-production/README.md); sustained
performance and broader qualification remain open. The historical SOURCE14 row/attention
proposal remains unadopted. Its
[first31 C2 comparison](experiments/gemma31-production-c2/README.md) retains eight
strict differences, and the [private local-MMA factor](experiments/gemma31-c2-local-mma/README.md)
retains nine despite passing separate conditional-loss bounds. The
[real two-owner adapter](experiments/gemma-small-owner-attention/README.md) now uses
actual whole-stream reduction geometry: all 64 paid 31B heads match FIRST stock,
and both approved C2 profiles pass strict zero-margin choices and independent
64-target conditional-loss bounds. Gemma26 has 34/66 exact full heads. The bounded
adapter supports whole2/3 with checked active roots and funded scratch while
preserving C1 and existing quad/tail fallbacks. The 31B C3 short screen passes
strict choices; C3 transfer and broader cohort qualification remain open. Short matched walls are +1.47% for31B (stock spread exceeds
the mean gap) and −1.064% for26B. SOURCE14 runtime/default changes remain separate.
Whole-C8/C12 geometry evidence and grouped-store rejection retain their scopes.

The [equal-width partial owner adapter](experiments/gemma-partial-owner-attention/README.md)
retains the full original logical5/6/7/9/10/11 grid in each real-root group and
filters unowned sequences without changing tile or fixup arithmetic. N5/N6
heads16/32 proofs cover general, uniform and metadata-free branches with exact
eager/captured output. Gemma31 C5 now has zero strict differences,160 paid exact
heads and −0.20935% conditional loss against retained FIRST stock; its old eight
strict differences/ +3.8918% loss remain failed evidence. Unequal widths retain
unqualified fallback. The [expanded primitive/26B transfer](experiments/gemma-partial-owner-transfer/README.md)
passes N7 tail3/N9 third-group operators, but Gemma26 C5 retains two strict
differences /165 heads with an independent 160-target loss PASS. Other model
counts and sustained timing remain open. The [private prefix-only keep diagnostic](experiments/gemma26-c5-prefix-keep/README.md)
changes only eligible26B multi-row prefix planning: all160 paid heads now match
retained FIRST stock, while one strict frontier difference remains. Conditional
loss is +0.08119% and passes independently. Native prefix route29/decode route30
is observed; actual stock992 selection is not. This does not select a production
layer whitelist or adopt defaults. The later bounded
[Gemma26 recipe](experiments/gemma26-production/README.md) selects all-layer
routing at 1024-row prefill, not this diagnostic layer policy; the dense31
bridge does not inherit it either.

The [new-release Gemma31 C2 screen](experiments/gemma-release-c2/README.md)
independently freezes native before FIRST v0.6.0/d812 stock: zero strict
choices/ties, 64/66 byte-exact heads and −0.148562% conditional loss over 64
targets. Complete timing outputs match their own proofs; short native walls
are 1.71513% slower. The actual model process proves initialized sm_121/48 SM
and its loaded driver closure. This is a current-pin representative result,
not sustained parity, scalar/other-cohort/26B qualification or default adoption.
Historical pins/results remain separate.

The [current-pin Gemma26 C2 transfer](experiments/gemma-release-c2-26/README.md)
also passes independent own repeats and the unchanged strict0/64-target
conditional gates: 64/66 complete heads exact and +0.040572% relative loss.
Matched 992-column prefill, actual all30 routing/reduction and F16 normal
rings are admitted; no Keep28 or inherited bound applies. Short native
elapsed is 2.153583% slower, with complete bookend outputs exact to own.
This does not qualify scalar/other cohorts, depth, serving defaults or
sustained parity; stock's internal prefix routing selection is not measured.

## Coverage

The [Gemma26 late-prefill common-input controls](experiments/gemma26-late-moe/README.md)
match native and original primitive/fused bytes for 128-expert/top-eight routing
and width-2,816 scaled reduction at 64 rows. Captured stock uses primitive
routing and fused reduction; switching recipes changes weights/sums by at most
1.19e-7/5.96e-8 without changing selected IDs. This is operator fidelity on actual
inputs, not the cause of the remaining model misses or a production selection.
Final-layer native prefill uses one frontier row versus the captured 64 rows;
Qwen/DeepSeek shapes, scaling and contraction contracts require separate proof.

| Implementation family | Current consumer and source | Techniques to compare |
| --- | --- | --- |
| GGML float primitives and structural fusions | [Registry declarations](../src/kernels/ggml/implementations.cc), [fusion gates](../src/kernels/ggml/fusion.cc), [step planner](../src/kernels/ggml/plan_step.h); Qwen2, DeepSeek, Qwen3.8 and the EXL3 plan's non-linear operations | Vector versus tiled/cuBLAS products; RMSNorm/scale, bias/product, gate/up/SwiGLU and RoPE/cache-store fusions; activation lifetime placement |
| Ordinary GGUF products | [Quantized products](../src/kernels/ggml/mul_mat_q.cu), [row products](../src/kernels/ggml/mmvq_rows.cu), [llmp.vecq](../src/kernels/ggml/vecq.cu) (every GGML encoding's decode products; [GB10 MMVQ/VecQ ranks](experiments/vecq-columns/README.md)); DeepSeek target and DSpark | Raw expert strides, Q8 input preparation reuse, adjacent gate/up preparation, vector rows that share expert reads, compact expert-major prefill scheduling |
| NVFP4/MXFP8 products | [GGML lowering](../src/kernels/ggml/lower.cc), [NVFP4 GEMV](../src/kernels/ggml/llmp_moe.cu), [grouped GEMM](../src/kernels/ggml/moe_cutlass.cu), [MXFP8](../src/kernels/ggml/mxfp8_cutlass.cu), [decode templates](../src/kernels/decode/templates.cuh), [float formats](../src/kernels/device/float_formats.cuh) | Cached input conversions, quantized tensor-core prefill, fused activation/quantization, one-row kernels and shape-specific product choices; declared W4A4 matrices stored as scale atoms at import for the GEMM and the staged decode vectors (four output rows a warp over a 128-byte atom line at 1-16 rows, halved to the default shared memory: 1.0-1.4x the split vector at 1-4 rows, 2.1-3.0x at 8-16); the E2M1 decode in one `cvt.rn.f16x2.e2m1x2` an element pair on the Blackwell targets (bit-identical; the vector kernels were issue-bound at 10 instructions an element: [F7f](experiments/m35-f7f-llama4-nvfp4-atoms/README.md)) |
| Block-FP8 prefill (declared W8A8) | [FP8 GEMM](../src/kernels/decode/fp8_gemm.cu), [products](../src/kernels/decode/products.cc) | `fp8_inputs` weights (HF FineGrainedFP8 `activation_scheme: dynamic`) at 32+ rows on sm_121a: per-row 128-group E4M3 input quantization, then CUTLASS's SM120 blockwise FP8 GEMM (tile and L2 swizzle by measured rules since XM5: vLLM's 64/128-row bound and swizzle 8 confirmed, the 64-row tile up to 384 rows where the 128-row grid fills at most half the SMs (1.23-1.29x), swizzle 2 at 897-1,024 rows for K >= 4,096 (1.03-1.16x); bit-identical; [report](experiments/m35-xm5/README.md)). Operator 1.6-11x the BF16 tiles on 14 shapes, 138-145 TFLOPS at 4,096 rows; Qwen3.8-27B-FP8 8K prefill 4.86x, 0.682 of vLLM. The alias's `fp8_activation_encoding = "bf16"` keeps W8A16. SwiGLU folded into the quantization and the residual add into the epilogue from 1,024 rows (XM4: operator 1.08-1.76x, bit-equal; 8K prefill 1.105x, 0.748 of vLLM). Block-FP8 sibling products of one input share one quantization (XM1: operator 1.005-1.215x, bit-equal; [report](experiments/m35-xm1/README.md)). Unported: the GGUF GLU into `quantize_mmq_q8_1` ([FP8P](experiments/m35-fp8p/README.md), [XM4](experiments/m35-xm4/README.md)) |
| Declared-W4A4 NVFP4 prefill | [FP4 GEMM](../src/kernels/decode/fp4_gemm.cu), [quantization](../src/kernels/decode/fp4_quant.cu), [products](../src/kernels/decode/products.cc) | `fp4_inputs` NVFP4 weights on scale atoms over `llmp.nvfp4.gemm.cutlass`'s row band (Nvfp4GemmMinRows) on sm_121a: `llmp.nvfp4.gemm.cutlass`'s quantization and CUTLASS configuration bit for bit (its own kernel type: a shared one made `cudaLaunchKernel` fail, RE-085), the residual add into the epilogue from 512 rows, one quantization per shared input (`shared_fp4_inputs`). ModelOpt per-tensor FP8 modules with a static `input_scale` declare W8A8 and take the block-FP8 row above. Qwen3.8-27B NVFP4 8K prefill 2.08x main (0.536 of vLLM); Llama 3.3 70B NVFP4 1.016x ([report](experiments/m35-nv4p/README.md)). nv4bias: a row of 16,384-32,768 values quantized in one read (four blocks a thread in registers; the two-pass kernel stays below, where the one-pass form ran 0.80-0.93x), the GLU form declared from 128 rows at that K (1.13-1.49x the separate GLU, GEMM and add), plain long-K products from 512 rows; 27B 8K prefill 1.114x, same bits ([report](experiments/m35-nv4bias/README.md)) |
| Attention and selection | [GGML attention](../src/kernels/ggml/fattn_mma.cu), [MQA sparse path](../src/kernels/ggml/mqa_sparse.cu), [QSA](../src/kernels/ggml/qsa_sparse.cu), [image attention](../src/kernels/ggml/llmp_ops.cu) | Selected-cell gathers, sparse query unions, cached block keys, deterministic index ties, live cell counts, fused normalization/rotation; the vector flash attention skips, per warp, 32 cells the mask hides from every query (GGML patch 0025, bit-identical for finite K/V: a sliding ring read at depth; D2f-1d: Muse at 8K 2.29 to 1.07 ms a step, decode 1.015-1.018x; [report](experiments/m35-d2f1d/README.md)) |
| Hyper-connections, routing and recurrence | [MQA/HC fast path](../src/kernels/ggml/mqa_fast.cu), [Qwen fusions](../src/kernels/ggml/llmp_fused.cu), [GGML lowering](../src/kernels/ggml/lower.cc) | Clustered reductions, PDL, fused small operations, in-place state and commit of accepted verify rows |
| EXL3 packed and reconstruction products | [Registry](../src/kernels/exl3/implementations.cc), [linears](../src/kernels/exl3/linear.cc), [pointer tables](../src/kernels/exl3/pointer_table.cu), [selected source](../src/kernels/exl3/selected_source.cc) | Packed GEMV/GEMM, fused gate/up, routed MoE (`kMatMulId` over device-prepared expert pointer tables), shared transforms, bounded reconstruction slices, fused reconstruction, pinned cuBLASLt algorithms and, for unpinned shapes, a cached heuristic choice within a 16 MiB workspace; the generic source ranks reconstruction above the packed GEMM past the device's measured crossover (`validate.cc` `DeviceCrossover`; unmeasured devices and sizes keep upstream's 144/1,024 rows; D2f-1: Muse prefill 2.6-4.5x, Qwen 0.5B 512 rows 5.3x), on the GB10 and sm_86 from 64, 192 or 768 rows by K·N class within the measured span, fused except the GB10's 896×896 class to 128 rows ([DevThresh](experiments/m35-devthresh/README.md)); at decode and other 16-row passes the GB10 takes the largest 16-row tile with at least 16 column tiles (more columns on a tie, except at 2-3 bpw where 16x16x512 against 16x32x256 takes the wider tile from 24 column tiles, n >= 12,288, ExLlamaV3's own pick; X3K2: the 3.0 bpw K3 products, Qwen3.8-27B C1-C4 and 8K 1.02-1.03x, Gemma 4 31B 2.0 bpw 1.11-1.15x, 0.985-1.03 of ExLlamaV3), the multi-GEMM the same, and the generic source declines upstream's narrow GEMV past one co-resident wave and its 2 bpw wide GEMV from k 5,120 (`DeviceDeclinesGemv`; 152 screened product cells all faster, [report](experiments/m35-x3k2/README.md)), other devices the smallest-work tile (D2f-1c: products 1.05-1.43x over 16x16x128, decode 1.11x Muse, 1.20-1.24x Gemma 4 31B; [report](experiments/m35-d2f1c/README.md)); the grid stays full: D2f-1d screened every 16-row tile at every even grid and no grid or 16x16x512 is 1.05x across products (the "up to 1.11x" was a minimum of noisy plans); an F32-input GEMM/GEMV (ExLlamaV3 patch, built and reverted in D2f-1d) never ran because `trellis_products` already shares one F16 conversion per input (Muse: 209 conversions, 0.43 ms of a 70 ms step; [report](experiments/m35-d2f1d/README.md)); Gemma 4 26B-A4B EXL3 routed products read multi-part expert slabs and, at 1-8 rows, run as one fused routed-experts node (D2f-2: decode 1.29-2.40x over per projection, 0.85-0.94x of ExLlamaV3), captured with the rest of the decode step since D2f-2c (1.04-1.09x over eager, 0.95-1.04x of ExLlamaV3; a one-expert coop shared expert and an o_proj GEMV measured no win on the GB10; [report](experiments/m35-d2f2c/README.md)); routed prefill from 4 pairs an expert groups the pairs by expert on the device, reconstructs each expert once (upstream's `reconstruct_had_batch_kernel`, batches of at most 512 MiB) and multiplies it with all its rows by CUTLASS 2.x `GemmGrouped` (sm80 64x128x32, device-only scheduling; [grouped_moe.cu](../src/kernels/exl3/grouped_moe.cu)), GB10 only, not row-invariant (D2f-2b: 1.56-1.62x at 64-row chunks, 0.85-0.87x at 32, 8.8-9.1x at 512; [report](experiments/m35-d2f2b-moe-prefill/README.md)); Gemma 4 prefill outside its qualified envelopes takes the engine's 4,096-row chunk, not the retired runner's 128 (D2f-2d: 26B-A4B EXL3 1.28-1.66x, at least 0.95x of ExLlamaV3 at 512-32,768 tokens; inside the envelope 1,024 rows are as fast; census lead: ExLlamaV3 sends heavy experts through batched reconstruction + GEMM, 0.65 s kernel-busy against our 0.82 s at 2,048 tokens; [report](experiments/m35-d2f2d/README.md)); the fused prefill MoE hands experts above a measured per-codebook bound to a heavy-expert tier (rotated-basis reconstruction to F16 and CUTLASS grouped GEMMs, [heavy_moe.cu](../src/kernels/exl3/heavy_moe.cu)): MCG 256 rows (D2f-2e: Gemma 4 26B-A4B EXL3 prefill 1.16-1.27x from 2,048 tokens, 1.04-1.05x at 512), mul1 off (no bound gained on Mistral Small 4; [report](experiments/m35-d2f2e/README.md)). Unported: upstream's m-tiled fused kernel for mid-sized experts |
| Image BF16 pipeline | [Image GGML operations](../src/kernels/ggml/llmp_ops.cu), [component image build](../src/runtime/component_image_build.cc), [serving adapter](../src/runtime/engine_image.cc) | Per-shape GEMM pins, residual/next-norm fusion, implicit GEMM, prefix KV reuse and norm/rotation inside attention |
| Paging and shared engine | [Paging kernels](../src/kernels/paging/), [runner skeleton](engine.md), [serving](runtime-serving.md) | Stable-address graphs, one request lease, sleeping lanes, bounded staging, initialized state extents, sparse spill and turn checkpoints |
| Sampling and draft control | [Sampling](../src/execution/sampling.cc), [draft-head study](experiments/qwen38-draft-head/README.md) | Validated top-k-one greedy shortcut; optional confidence computation; selected head with original IDs; observed acceptance, depth and avoiding unused draft passes |

Qwen2's GGML graph is the FP16 backend fixture, and the native EXL3 Qwen2
plan is its separate packed-format companion. Neither is an M3 serving
model. The image includes its text encoder, denoiser and VAE; convolution
and iterative denoising optimizations are part of the inventory even when
they have no text-model equivalent.

## Transfers and gaps

**Frozen 2026-10-08 (D-107).** The per-family transfer rule this table
served is withdrawn: each technique now lands once in the shared engine, and
[engine-components.md](engine-components.md#retired-transfer-items) maps
every cell that was open to where it lands. The table stays as the catalog
of techniques, their measurements and their limits, which the components,
patterns and implementations build on; its consumer columns describe the
per-family code as it was at `cc70d69`.

This table was the record the 2026-10-07 transfer rule asked for: every
technique names its consumers, and every other family is adopted, not
adopted (measured), not applicable (with the contract that rules it out) or
open. The 2026-10-07 source audit below covers the full table and material
later runtime mechanisms, including rejected kernels' reusable pieces.

| Technique | Already used | Missing or conditional consumer | Action and evidence |
| --- | --- | --- | --- |
| **T01** Select the pinned attention arm by head grouping and query shape | Gemma local D256/F16 primitive: GB10 solo vector, group2 MMA for multiple rows/sequences | Gemma graph and whole-model solo/batched execution | Tile4/8/16/32 and paid mask/fixup scratch follow the pinned selector. Independent 16/32-head ring controls and original/capture comparison are [bounded primitive evidence](experiments/gemma-local-attention/README.md); model quality and optimized batching remain owed. Checked per-segment device masks have [separate bounded controls](experiments/gemma-device-masks/README.md). Existing D64 vector and D256/D512 group8 routes retain their identities. |
| **T02** Keep only selected attention cells | DeepSeek's window plus indexer selection; Qwen3.8's kept QSA cells | A dense-attention family has no equivalent sparse selection | Shared principle is adopted. Model selection semantics remain authoritative; do not invent sparsity for another architecture. [Long context](experiments/long-context/README.md) |
| **T03** Reuse a sparse query tile's union of KV rows | DeepSeek fast CSA/window attention through shared `mma_wide` | Generic D256/D512 attention; Qwen's separate QSA implementation | Unknown/reference defaults stay off. Count-based HCA retains ordinary MMA after a faithful-floor all-wide 32K oracle failure; this semantic split passes fresh 32K/128K repeats and matched PPL. D256 overlap/disjoint gains 4.58×/2.20×; D512 gains 1.50× overlapping but 0.556× disjoint. Fresh sampled top16-plus-other TV passes at 0.0034 / 0.0098 / 0.0186 / 0.0112; subsequent maximum-context timing, neutral retrieval and exact continuing-context swaps are recorded in the final-context report. The real Qwen paired-query transfer regresses despite passing operator bounds; see the rejected-kernel entry. [ds4 study](experiments/ds4-study/README.md), [diagnosis](experiments/dsv4-frontier-head/README.md#head-arithmetic-and-quality), [final context](experiments/m3-final-context/README.md), [QSA transfer](experiments/qwen38-qsa-pair/README.md) |
| **T04** Prepare an input once for adjacent products | Shared default in `ProductPolicy` (`dense_pair = true`, `pair_experts = true`, `pair_glu = true`, `pair_glu_q8 = true`); Qwen prefill reuses BF16/MXFP8 input forms; ordinary GGUF gate/up and adjacent dense projections share Q8 and route preparation | Raw NVFP4 has a different contract | Enabled by capability in `ProductPolicy` after the [U7c cross-family screen](experiments/m35-u7c-schedule-products/README.md) (`dense_pair` 0.738x–0.983x across Qwen3.8, Gemma 4 26B/31B and Gemma 2/3; `pair_experts` 0.882x–0.997x on Qwen3.8 GGUF; 100% bit-identical). Check conversions and map identity before sharing. [ds4 study](experiments/ds4-study/README.md) |
| **T05** Capture preparation and borrow the unchanged consumer | Private 4,096-row IQ2_XXS compact pair | Other compact GGML products after separate shape/type qualification | Full native/original D4 bytes match, and either borrowed payload reproduces native gate/up exactly. Removing preparation changes resident pair time by about 4–6%; it does not measure original standalone consumer speed. Keep source-map audit representations distinct: native token-slot inverse versus original pair-to-token forward. Full operand guards, retained ownership and paid adaptation are reusable controls. [Prepared IQ2 factor](experiments/ds4-native-iq2-prepared/README.md) |
| **T06** Describe the actual selected quantized-product tile | Private same-D4 native/original IQ2 pair | Other compact types/shapes after separate qualification | Match the real selected tile and defining numerical object rather than infer it from guard capacity. Native runs at 0.880357× original resident rate with complete G/U errors below 1.44e−6; loading, scheduling, launch structure and arithmetic/compiler choices remain combined. Fixed full-byte operands, complete repeats, paid worklists and actual defining-TU attributes provide reusable controls. [Standalone IQ2](experiments/ds4-native-iq2-consumer/README.md) |
| **T07** Compact expert-major tile scheduling | Shared default in `ProductPolicy` (`compact_experts = true`, `compact_expert_min_rows = 256`; `64` on Gemma 4 26B-A4B MoE rules) | Qwen NVFP4 uses its separate grouped tensor-core path | Compact scheduling preserves raw weights, route maps and the full-K arithmetic. Enabled by capability in [U7c](experiments/m35-u7c-schedule-products/README.md): Qwen3.8 GGUF 8K TTFT −12.14% (`6.8336 -> 5.9987 s`, wall +11.83% tok/s) and Gemma 4 26B-A4B 8K TTFT −5.27% (`2.3742 -> 2.2414 s`, wall +4.38% tok/s) with bit-identical greedy tokens. Lowering the default crossover to `256` (matching `kDsv4StagePairMinRows`) also unlocks fused routed `pair_glu_q8` + `compact_prequant` on `256..2047`-row chunks (such as `2047`-row default prefill chunks). [ds4 study](experiments/ds4-study/README.md) |
| **T08** Direct original quantized product with a raw-layout loader | Community DeepSeek Q2_K down on GB10, every prefill chunk of 64–4,096 rows (fast-plan default) | Other Q2 consumers/shapes; IQ2 products need a separate format-specific loader | The MIT ds4 D2R kernel reads original raw blocks without a persistent SoA replica. Charged real-input latency falls about 26%, with 2.13e−7 NMSE versus compact MMQ; same-source 8K ABBA gives 3.68% mean prefill throughput gain and identical 128 IDs. Now a fast-plan default: its 32K PPL is within 0.04% of ds4 ([stage mechanisms](experiments/ds4-prefill-stages/README.md)). Keep maps/activation format/route weighting/cache/stage settings fixed when measuring a new piece. [Direct Q2 study](experiments/ds4-q2-d2r/README.md) |
| **T09** Write the routed activation from the up product | DeepSeek IQ2_XXS (occupancy-two J64) and IQ2_XS (GGML's J128) compact gate/up pairs, 256–4,096 rows; the Q8 form beside the community's Q2_K down | Other compact pairs once their launch is matched; the Q8 form for other down layouts (D4 for IQ3_XXS) | Byte-exact against the pair and SwiGLU. IQ2_XS's occupancy-two J64 launch measured 29.8 vs 23.6 ms for J128, so each type keeps its own launch. [stage mechanisms](experiments/ds4-prefill-stages/README.md#partial-chunks-and-other-quant-types) |
| **T10** Fuse the HC norm and expert sum into the post for any mix type | DeepSeek F16 (community) and F32 (0731) HC mixing weights | Qwen3.8's HC, if its products read a normalized input | F32 rows are rms_norm's own output, so the 0731 GGUF stays byte-exact. |
| **T11** Reuse decode input quantization | DeepSeek `Q8Of` shares Q8_1 conversions across compatible attention/shared/routed/head inputs | Gemma2/Gemma3 share selected original-MMVQ preparations through eight columns; broader quant/column/recipient routes remain open | Already adopted for DeepSeek decode; Gemma sharing preserves original consumers and C1 GLU. This is separate from paired-MMQ prefill work. EXL3 trellis/Hadamard, MXFP8 and NVFP4 per-16-value Q8 have different representations. |
| **T12** Read one expert's weights for several verify rows | DeepSeek fast vector products | Qwen NVFP4 expert GEMV | Qwen tried the grouping already; current paired replication is neutral. Preserve the format-specific choices. [Qwen MTP](experiments/qwen38-mtp/README.md#judgement-calls) |
| **T13** Join one-row quantized products across requests | DeepSeek plain waves and Qwen3.8 GGUF plain waves, dense and routed products plus the full head | Other VecQ families after input/route/state qualification; multirow Qwen GGUF products stay separate | Qwen packs F32 inputs and pays Q8 preparation, preserving one-token sums with `SetVecQOneToken`. Ten experts per row limit joined groups to twelve slots under the 128-pair bound. Full heads and final state are exact against unjoined waves at production alignment, including capture/replay. [GGUF waves](experiments/qwen38-gguf/README.md#one-row-gguf-waves-2026-10-03) |
| **T14** Find a routed block's (token, slot) pairs with one warp's ballots | `llmp.vecq` routed products: DeepSeek waves and verifies, Qwen3.8's GGUF experts | None found: the other routed kernels take expert-major lists or GGML's own ID handling | A serial one-thread scan cost more than short routed rows' products in four-request waves; the ballot scan keeps pair order and every sum. [Wave step](experiments/deepseek-batching/README.md#four-request-wave-step-and-scheduling) |
| **T15** Run each request's own operations of a wave on concurrent streams in one graph | DeepSeek and Qwen3.8 waves: each slot's attention, recurrence, compressors, indexer and cache writes (`AssignLanes`, `BoundGraph::Run`, `LaunchContext::ConfigureLanes`) | Qwen waves below four requests stay on one stream; unjoined library products stay on the owning stream | The executor orders every cross-lane read/write hazard (`LaneOrder`), and cuBLAS work stays on the owning stream. Separate lane scratch is charged to the budget. DeepSeek four-request step 86.5 → 82.8 ms, 124-token C4 +4.7–5.1%. Qwen NVFP4 verify 112.299 → 107.196 ms short, 114.020 → 105.141 ms long, with complete logits and state exact; GGUF short HTTP C4 +7.65%. [DeepSeek](experiments/deepseek-batching/README.md#wave-lanes), [Qwen](experiments/qwen38-four-request-waves/README.md#wave-lanes) |
| **T16** Join several requests' draft passes into one graph | DeepSeek DSpark waves (`BuildDsparkWaveGraph`); native Qwen MTP composes complete per-owner graphs in bounded two-request draft waves | Gemma assistants have an unselected C2 component screen. Wider native Qwen grouping was 3.6% slower at C4; compatible product sharing is tracked separately | Bit-exact by the same column-invariant products as a joined verify. A four-request DSpark wave 240.9 → 231.2 ms (end to end level within noise at C4 and C5); the drafts were 13% of it. Measure a family's draft share first. [Joined draft blocks](experiments/deepseek-batching/README.md#joined-draft-blocks) |
| **T17** DeepSeek prefill chunks 8,192 | Rejected current output-A/HCA C1 screen: 10.663s versus6.992/6.999s through first output (+52.43% wall); keep4,096 | Shape-specific calibration needs a measured win | Same7,043 literal IDs, zero cache, one returned output with matching text digest; no kernel attribution or expanded quality/state claim. [Prefill chunks](experiments/deepseek-prefill-chunks/README.md) |
| **T18** Qwen shared draft caps one and three | Both C4 served screens rejected: cap one −9.75%; cap three 27.86 versus 32.63/31.98 completed tok/s, −13.75%; production keeps cap two | The existing configurable cap permits other workload-specific screens | Each screen completes twelve uncached 8K inputs and 256-output replies; draft-wave limit stays two. Adaptive branch depth can still vary. No kernel/acceptance attribution or cross-arm quality/state claim. [Cap one](experiments/qwen38-shared-depth/README.md), [cap three](experiments/qwen38-shared-depth-three/README.md) |
| **T19** Join selected draft heads through per-product MMVF selection | Qwen3.8 MTP BF16 heads (K2560, N16K–65K), immutable prefix views or selected leaves | Other draft-head widths/types require their own arithmetic and model qualification; full target heads retain MMF | Paid C2 HTTP +1.77%; short/8K complete target rows, tokens and initialized target/drafter state exact. Columns1–8 match ordinary MMVF bit for bit. Wider C4 drafting stays unadopted. [Head sharing](experiments/qwen38-draft-head-waves/README.md) |
| **T20** Group a wide wave's float products by whole requests up to the column-invariant count | DeepSeek waves and joined drafts (`FloatMm`: eight columns, two four-row verifies a product) | Qwen GGUF F32 routers: rejected four-request screen; native multirow BF16 routers need separate arithmetic qualification | GGML's vector float kernel keeps each column's sums up to eight columns, so grouping whole requests is exact; it halves the router and head-mix launches of a 16-row DeepSeek verify. The private Qwen GGUF one-row C4 transfer preserves all measured histories, IDs, full logits and initialized state, but its captured paid-wave rate gains only 0.245% while bookends change −0.269%; it stays unadopted. [GGUF router screen](experiments/qwen38-gguf-router-wave/README.md) |
| **T21** Cluster a small reduction and prefetch the next weights | Qwen3.8's hyper-connection preparation, up to eight tokens | DeepSeek's hyper-connection pre-projection | Source-compatible principle, not the same formula or weight layout. A remaining DeepSeek lead is about 1% of a step; measure only after the larger product gap. sm_86 has no clusters. [TensorFold techniques](experiments/tensorfold-techniques/README.md#limits-and-what-remains) |
| **T22** Build attention masks on the GPU from checked positions | Gemma 4, both profiles (default since 2026-10-04); Gemma3, Gemma2 and DeepSeek target raw masks (2026-10-07) | DSpark noncausal block masks: implemented, exact and measured neutral/not adopted (joined call −0.108%, whole diagnostic +0.224%, n=2); host default remains. Optional compressed visible-count masks stay open. Qwen native/GGUF causal F16/F32 producers and native MTP are adopted; fast device QSA retains its existing sparse producer. Image uses implicit causality, no staged mask | Device and host masks give identical full-model heads. Gemma3 removes host mask construction, scanning and staging from ordinary serving: trained-maximum first-traversal prefill −18.7% (43.40 → 35.30 s), exact heads. [Device masks](experiments/gemma-device-masks/README.md), [Gemma3](experiments/gemma3-execution/README.md) |
| **T23** Plan the next prefill chunk beside the current one, and capture its graph ahead | Lookahead: Gemma4, Gemma2/Gemma3, DS/DSpark and native/GGUF Qwen; capture ahead: Gemma2/Gemma3 | Gemma26 diagnostic plain prefill 8192/context 16384/chunk 1024 capture ahead: measured neutral, not adopted (−0.0922%, inside −0.5348% bookend drift). Gemma31 plain capture remains measured neutral. Explicit Gemma26 retained-frontier capture is now checked (−0.484% prefill, exact feature/state and assistant proposals); ordinary and assistant setup retain one future/capture off. Broader context/cohort/default-policy qualification stays open, including unmeasured compatible Gemma31 retained features. Joined Gemma2/Gemma3 hints are adopted; Gemma26/31 joined prompt admission/funding is open. DS/DSpark and native/MTP/GGUF Qwen now select shared scalar two-stage CPU lookahead and fresh backing; capture ahead remains open. Qwen GGUF has no MTP; production wide joined prefill needs new admission/funding. Qwen-Image has no prefill chunks: not applicable | Lookahead: Gemma26/31 8K state-only prefill −1.55%/−2.36%, exact. Lookahead with capture ahead: Gemma2 first traversal −5.252%, corrected warm +0.604% (short n=2 comparison, no warm gain); Gemma3 trained-maximum first traversal −9.40%, exact heads; Gemma31 8K prefill with every chunk replayed 10.893/11.172 s against eager 10.926/11.029 s. [Gemma26 capture factor](experiments/gemma26-capture-ahead/README.md), [Lookahead](experiments/gemma-prefill-lookahead/README.md), [Gemma3](experiments/gemma3-execution/README.md#prefill-lookahead-and-graphs-captured-ahead-2026-10-07) |
| **T97** Decode lookahead: plan and record the next decode/verify shapes beside each step (XM3) | Tried on every family through `DecodingOrchestrator` (StepAhead); not landed | Measured no win and a steady cost, not adopted: builds run in the driver's `meanwhile` (still on the token path), verify widths are unpredictable, and the per-step check costs ~3% on a 2-5 ms step. Next: an off-driver builder or cheaper lowering, prediction only at composition changes | Llama 3.2 1B Q4_K_M varied rounds B/A 0.98-1.035 (plain C4 best); spec steady 0.970/0.971 at C1/C4. [XM3](experiments/m35-xm3/README.md#decode-lookahead-attempt-1-2026-11-18-no-win-not-landed) |
| **T24** Lazy handoff, a bounded handle reserve and device zero-fill of new state | The node's pager: every family | None: node-level | Swaps DeepSeek ↔ Qwen3.8 7.9–9.7 → 6.1–8.4 s; Gemma3 131K cold state growth 0.46–0.48 → 0.29 s; exact. [VMM batching and the pager](experiments/vmm-batching/README.md) |
| **T25** Reuse a cleared conversation's state backing | Gemma, DeepSeek V4 and Qwen3.8 `Clear` within a request (`LiveState::ZeroForReuse`, kept discarded backing revived by growth) | Idle clears, spilled or partly reclaimed slots, and Qwen-Image (no growing state) still discard | Gemma31 C1 paid cycle −200 ms, C4 −1.0 s; DeepSeek/Qwen3.8 8K swap table exact. [Gap closing](experiments/gemma-gap-closing/README.md) |
| **T26** Capture a graph beside its shape's eager run | Every LLM runner through `GraphRuns::Queue` | Qwen n-gram gather keeps capture-first. Image denoising has a separate capture-first implementation; eager/capture overlap is open | Gemma31 C1 −180 ms and C4 −0.6 s per paid cycle with first-time prefill captures; replay benefit kept. [Gap closing](experiments/gemma-gap-closing/README.md) |
| **T27** Choose a greedy plain step's token on the device | Shared prepared/scalar plain dispatch and authenticated kept I32 outputs; Gemma, DeepSeek target/adaptive joined plain waves and native/GGUF Qwen target scalar/joined paths copy 4 bytes per owner | DeepSeek adaptive plain waves preserve feature injection and drafter-ring updates; scoring/sampling intentionally retain rows; shared prompt-completion publication now uses the owned prompt-session contract, with row/anchor fallbacks and bounded family controls ([prompt results](experiments/prompt-gpu-tokens/README.md)) | Exact initialized states, histories and complete continuation heads. Bounded own decode means: native Qwen C1/C2 −0.65%/−0.83%, GGUF C2 −1.24%, DeepSeek target/injected C2 −0.44%/−0.37%, n2; paid effects/drift disclosed. Plain Gemma also adopts host-compatible NaN/tie behavior. [Controls](experiments/plain-gpu-tokens/README.md); [original Gemma factor](experiments/decode-hot-path/README.md) |
| **T28** Run a request's steps on its driver, with no scheduler call per step | Every model's held request (`PagedNode::DirectStep`, D-106); every LLM runner's place check skipped while the scheduler's placement count is unchanged; Gemma's host inputs no longer charged per wave | Qwen-Image steps also run directly, unmeasured | Decode round trip 85–188 → 6–11 µs; Gemma26 C1 decode −2.8% with the greedy tokens; DeepSeek V4 / Qwen3.8 speculative chat decode shows no regression (about +0.5% / +0.8%, two runs each, within noise) with identical text, and their swap table stays exact. Direct steps alone were slower until the per-step scheduler calls went: a sleeping scheduler costs a full wake each (RE-017). Look for any other per-step `Call` first. [Decode hot path](experiments/decode-hot-path/README.md) |
| **T29** Join owners' operands by view instead of copy | Gemma owner attention: packed Q as a view of the roped Q rows, masks joined once per wave, output read as a reshape | DeepSeek/Qwen per-slot joins, if any use `ggml_concat` on a decode path | Gemma31 C4 decode −1.5 ms per wave, tokens unchanged. Batching the per-request K/V stores was rejected (see the method note). [Gap closing](experiments/gemma-gap-closing/README.md) |
| **T30** Match the reference's prefill geometry and routing arithmetic | Bounded Gemma26: 1024-row prefill with MoE route/reduce and joined owner attention reproduces stock's greedy tokens and byte-identical corpus heads | Other MoE families against their references; Gemma beyond 8K/4 slots | The 128-row cap alone doubled 8K prefill; without route/reduce or owner attention, tokens diverge from stock's. [Gemma26 recipe](experiments/gemma26-production/README.md) |
| **T31** Upstream's fused one-column quantized gate/up/GLU (MMVQ) | Bounded Gemma2/Gemma3/dense31 decode; DeepSeek and GGUF Qwen use their selected VecQ SwiGLU counterpart | Gemma26 separate shared Q8 gate/up remains open; merged routed gate/up is not the two-product pattern. Never force upstream fusion into row-invariant plans | Bit-identical to separate products plus GLU; Gemma31 C1 decode −2.2 ms GPU per token. Four-column waves are not fused upstream either. [Gap closing](experiments/gemma-gap-closing/README.md) |
| **T32** Fuse a small operation chain | Qwen short convolution/history, norm/gate and verify alpha/beta planes; DeepSeek routing/hyper-connections; image residual/next norm; shared RMSNorm/scale | Other phases/shapes and adjacent operations with matching rounding | Qwen fast verify F32 [48, 1..16] replaces four pointwise launches with one while retaining both Linear products, recurrence and commit. GPU chain/save views, full wave heads/states and owed-restore swap remain exact; matched 8K C4 HTTP gains 1.34%. Prefill/exact retain primitives. The shared gate now accepts representable positive heads/rows; its registered 48×1 captured-kernel screen has median candidate/baseline 0.979066, without a new model-speed claim. [Alpha/beta fusion](experiments/qwen38-gdn-gates/README.md), [generic gate shape](experiments/gdn-gates/RESULTS.md) |
| **T33** Fuse per-head normalization and rotation | Qwen `QsaPrep`; shared packed F32 unweighted RMS-norm/normal-suffix Q heads | Other layouts/rotation types after qualification; EXL3 Qwen2 currently has no matching per-head norm | DeepSeek's corrected 8K screen gains 3.17% with all six full heads byte-identical. Preserve the native RMS reduction, the normalization store's F32 rounding, and actual RoPE FMA operand order; equivalent source expressions contracted differently before correction. Direct input dependencies remove the norm intermediate while preserving lifetime placement. [Q-head study](experiments/dsv4-qhead/README.md). U7a adds checked generic geometry with native-equivalent controls and passing bounded legacy screens; the nonzero ideal-scalar limit remains explicit ([results](experiments/qhead-capability/RESULTS.md)). |
| **T34** Share a full target head across requests | Qwen3.8 equal three/four-row BF16 heads, with independent state and adaptive policy | Other families after representation, shape and state qualification | Paid adaptive C2 HTTP gains 2.53%/1.33% in opposite orders, pooled 1.93%, with byte-exact native full heads and exact replies. This head-only factor does not establish shared-versus-serial or cross-engine parity; the preceding adaptive whole-driver screen was neutral and delayed first completion. [Request batching](experiments/qwen38-request-batching/README.md#three-row-heads-under-unchanged-adaptive-depth) |
| **T35** Admit literal requests to native cohorts | All current LLM generation-wave serving backends, alongside same-model chat requests | Image has no literal-token generation route; bounded slots/context retain each model's qualification limits | Prompt likelihoods remain one-row target work interleaved with peers; generated rows use the existing waves. Shared continuation output owns its decoders, scores and host-memory charge, without borrowing a retired exchange. Scored partial prompts and generated scores survive model switches exactly against uninterrupted C1 controls. [Literal cohorts](experiments/literal-batching/README.md) |
| **T36** Compute only the head rows the caller needs | Qwen3.8 fast prefill and measured DeepSeek Q4_K production prefill | Fixture/EXL3 output envelopes need separate work | The [frontier study](experiments/dsv4-frontier-head/README.md) narrows only the target head suffix after all recurrent/state work and DSpark feature capture. Fresh 32K/128K head repeats pass the unchanged oracle bound; 24 direct-runner arms preserve full state and common continuation exactly, with forced rejection and swap controls exact. PPL, scoring and verify keep all requested rows; community Q8 stays opt-in. The 1M planned peak is unchanged. |
| **T37** Pin library product algorithms by shape | Image BF16 and EXL3 reconstructed GEMM | Qwen BF16 multi-row products and other library products | Qwen's three/four/five-column HC products and full head were tuned with their actual types; gains stayed around 2% or less per product, with a slower router. No production pin was adopted. Share tuning/provenance discipline rather than another shape's pin; preserve output types and captured addresses. [Qwen tuning](experiments/qwen38-gemm-tuning/README.md) |
| **T38** Tune vector rows and warps for small output counts | Split MXFP8 narrow products on GB10; named schedules prefer CTA and column classes | Other devices and vector product formats | The measured schedule retains per-lane FMA/reduction order and PDL. Fixed-depth-three 128K decode gains 0.8% prefix / 1.3% curated with identical 512-token trajectories. Large products stay original; 512/640-output columns 2/6/8 showed no gain or regressions. U7a removes the exact K/N selector with a passing thirteen-shape [capability screen](experiments/mxfp8-schedule-capability/README.md). [MXFP8 scheduling](experiments/qwen38-mxfp8-scheduling/README.md) |
| **T39** Return device argmax verdicts for greedy verify | Qwen target verify copies IDs; full logits are optional | DeepSeek target verify still copies every full logit row | A bounded lean-greedy candidate; preserve lower-index ties and non-finite policy, plus sampled and diagnostic rows. No isolated DeepSeek speed gain measured. |
| **T40** Tensor-core attention for eligible dense shapes | Generic D128/D256/D512 kernels and image BF16 attention | Current Qwen2/EXL3 fixture: masked D64, GQA 14:2 | Existing D128 MMA and image kernels do not satisfy this mask/GQA contract. A new eligible D64 path belongs to the M3.5 comparison, not an unchecked dispatch change. |
| **T41** Fuse residual-add with the next norm | Image's fast denoiser | Future eligible dense-text graph | Shared RMSNorm/scale fusion does not already fuse the residual add. Image BF16 intermediates differ from GGML F32 and EXL3 casts; preserve each model's rounding. Unmeasured outside image. |
| **T42** State updates in place | Qwen one-row Gated DeltaNet; DeepSeek window ring; image prefix cache | A new recurrent family or verify implementation | Share lifecycle/accounting helpers. Recurrence formulas and rejected-row restoration are family-specific; no in-place update without its rollback proof. |
| **T43** Stable-address graphs and request leases | Every current LLM runner and image steps | M2 fixtures are outside this served-family audit; later families inherit completion-aware ownership | Engine skeleton is shared. M3.5 integrations should reuse it instead of adding a parallel execution lifecycle. |
| **T44** Growing state and turn-boundary reuse | Every current LLM serving adapter through LiveState and turn checkpoints | Image has fixed generation buffers rather than growing conversation state | The shared helpers already exist; each adapter supplies its footprint/checkpoint semantics. Prefix matching still does not identify a conversation's lifetime. |
| **T45** Selected head and confidence-based draft control | Qwen optional externally supplied selected BF16 head; adaptive depth 2–3 | Other learned drafters with their own vocabulary/state contracts | Curated head and depth choices are measured independently; curated is not uniformly faster. Fixed depths 3–5 and confidence windows, including actual incremental draft stopping, did not close the 128K speed gap. Sampled policy stays fixed; the final selected head passes the fresh distribution check. [Calibration and rejected prototypes](experiments/qwen38-mtp-speed/README.md) |
| **T46** Match a draft head's input rounding | Qwen's bounded retained-input diagnostic and external replay; serving remains F32 input | Learned draft heads with a proved rounding difference | On 12 real inputs per head, BF16 RN/widen plus the original vector product changed no choices and added 2–3 µs; the charged BF16 library product was about 40% slower. Neither arm was integrated or tested for full-model acceptance. Selected IDs/depth remain separate factors. [Draft-input experiment](experiments/qwen38-draft-input/README.md) |
| **T47** Portable text seeds and local draft-vocabulary adaptation | No implementation; deferred by the owner to later optimization passes | Models with a selectable draft head and full target verification | Tokenize curated prose/code/output-format strings with each model's tokenizer, including boundary variants and actual output/stop delimiters; do not share token IDs or match decoded labels alone. Combine seeds with representative answer frequencies, then separately test bounded local output/verifier counts and charged between-request updates. Keep frozen held-out data independent, a broad fallback and unchanged target/distribution gates. [Study and follow-up](experiments/qwen38-own-draft-vocab/protocol.md) |

### Complete cross-family dispositions — 2026-10-07

Frozen 2026-10-08 with the table above; open cells are retired to the
[component engine](engine-components.md#retired-transfer-items).

This is the per-consumer record; the preceding table and later experiment
paragraphs retain detailed measurements and historical choices. **A** means
adopted for the explicit current shape/phase below, **R** means not adopted
with a measured negative or unresolved result, **N-code** means not applicable
under the concrete contract in the key, and **O** means open. Availability in
a registry, a default-off diagnostic flag, or a target's optimization does not
qualify another shape, a drafter or an image component. No A cell alone claims
that family's speed was measured or its whole qualification passed.

Columns are DeepSeek V4 target with DSpark (**DS**), Qwen3.8 native
NVFP4/MXFP8 target with MTP (**QN**), Qwen3.8 GGUF target without MTP
(**QG**), Qwen-Image-2.1 (**Image**: text encoder T, denoiser D, VAE V),
Gemma2 2B (**G2**), Gemma3 4B QAT (**G3**), and Gemma4 26B/31B (**G26/G31**).
Specific assistant gaps are T16/T19/T39/T45–47/T58/T71/T95; target A cells do not
adopt those assistant policies. M2 Qwen2/EXL3 fixtures remain excluded.

| ID / technique | DS | QN | QG | Image | G2 | G3 | G26 | G31 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **T01** Pinned vector/MMA attention selection | A | A | A | A | A | A | A | A |
| **T02** Authoritative sparse-cell selection | A | A | A | N-s | N-s | N-s | N-s | N-s |
| **T03** Sparse query-union KV reuse | A | R | O | N-s | N-s | N-s | N-s | N-s |
| **T04** Share adjacent-product input preparation | A | A | O | N-round | O | O | O | O |
| **T05** Borrow unchanged prepared IQ2 consumer | N-tool | N-tool | N-tool | N-tool | N-tool | N-tool | N-tool | N-tool |
| **T06** Authenticate the selected product tile | N-tool | N-tool | N-tool | N-tool | N-tool | N-tool | N-tool | N-tool |
| **T07** Compact expert-major MMQ scheduling | A | N-q | O | N-m | N-m | N-m | O | N-m |
| **T08** Raw-layout Q2_K D2R down product | A | N-q | N-q | N-q | N-q | N-q | N-q | N-q |
| **T09** Write activation in routed gate/up consumer | A | A | A | N-m | N-m | N-m | O | N-m |
| **T10** HC-normalized expert sum in post | A | O | O | N-h | N-h | N-h | N-h | N-h |
| **T11** Reuse decode Q8 quantization | A | N-q | A | N-q | O | O | O | O |
| **T12** Share expert reads across verify rows | A | R | O | N-m | N-m | N-m | O | N-m |
| **T13** Join one-row quantized products | A | A | A | N-q | A | A | A | A |
| **T14** Warp-ballot routed pair lookup | A | N-q | A | N-m | N-m | N-m | O | N-m |
| **T15** Concurrent per-owner graph lanes | A | A | A | O | O | O | O | O |
| **T16** Join draft blocks across requests | A | A | N-d | N-d | N-d | N-d | O | O |
| **T17** Increase DeepSeek prefill chunk to8192 | R | N-specific | N-specific | N-specific | N-specific | N-specific | N-specific | N-specific |
| **T18** Change Qwen shared draft caps to1/3 | N-specific | R | N-d | N-d | N-d | N-d | N-specific | N-specific |
| **T19** Selective draft-head MMVF | O | A | N-d | N-d | N-d | N-d | O | O |
| **T20** Column-invariant grouped float products | A | O | R | N-round | N-q | N-q | O | N-q |
| **T21** Clustered small reduction/prefetch | O | A | O | N-h | N-h | N-h | N-h | N-h |
| **T22** Graph-owned GPU attention masks | O | A | A | N-mask | A | A | A | A |
| **T23** Single-request prefill lookahead/capture ahead | O | O | O | N-prefill | A | A | O | O |
| **T24** Lazy backing handoff/reserve/device zero | A | A | A | A | A | A | A | A |
| **T25** Retain cleared state backing | A | A | A | N-state | A | A | A | A |
| **T26** Capture beside eager execution | A | A | A | O | A | A | A | A |
| **T27** Plain greedy token on GPU | A | A | A | N-token | A | A | A | A |
| **T28** Held direct steps/no per-step scheduler call | A | A | A | A | A | A | A | A |
| **T29** Operand joins by view | O | O | O | A | A | A | A | A |
| **T30** Match reference chunk/routing geometry | A | A | A | A | A | A | A | A |
| **T31** One-column fused quantized gate/up GLU | A | N-q | A | N-q | A | A | O | A |
| **T32** Fuse family-specific pointwise chains | A | A | A | A | A | A | A | A |
| **T33** Per-head norm/rotation fusion | A | A | A | A | N-headnorm | A | A | A |
| **T34** Share full target head across requests | A | A | A | N-head | A | A | A | A |
| **T35** Literal requests in native cohorts | A | A | A | N-token | A | A | A | A |
| **T36** Only requested head rows | A | A | A | N-head | A | A | A | A |
| **T37** Shape-pinned library GEMM algorithms | O | R | O | A | N-q | N-q | O | N-q |
| **T38** Small-output MXFP8 rows/warps | N-q | A | N-q | N-q | N-q | N-q | N-q | N-q |
| **T39** Device greedy verify verdicts | O | A | N-d | N-d | N-d | N-d | O | O |
| **T40** Tensor-core dense attention | A | A | A | A | A | A | A | A |
| **T41** Residual-add plus next normalization | O | O | O | A | O | O | O | O |
| **T42** In-place bounded state update | A | A | A | A | A | A | A | A |
| **T43** Stable graphs and request leases | A | A | A | A | A | A | A | A |
| **T44** Growing state/turn reuse | A | A | A | N-state | A | A | A | A |
| **T45** Selected learned head/adaptive draft depth | O | A | N-d | N-d | N-d | N-d | O | O |
| **T46** Match draft-head input rounding | N-tool | R | N-d | N-d | N-d | N-d | N-tool | N-tool |
| **T47** Tokenizer-portable seed/adapted draft vocabulary | N-tool | N-tool | N-d | N-d | N-d | N-d | N-tool | N-tool |
| **T48** Bounded DFS graph traversal | A | A | A | N-exec | A | A | A | A |
| **T49** Fusion reader/root/exact-use index | A | A | A | N-exec | A | A | A | A |
| **T50** Per-bind immutable implementation wrapper cache | A | A | A | N-exec | A | A | A | A |
| **T51** Successful weight/state placement stamps | A | A | A | N-place | A | A | A | A |
| **T52** Unchanged held-cohort selection | A | A | A | N-cohort | A | A | A | A |
| **T53** Measure direct-step gain on image phases | N-specific | N-specific | N-specific | O | N-specific | N-specific | N-specific | N-specific |
| **T54** State-only nonfinal prompt dependency cut | O | O | A | N-prefill | A | A | A | A |
| **T55** Joined prefill lookahead/capture hints | O | O | O | N-prefill | A | A | O | O |
| **T56** Gemma checked norm/ADD arithmetic | O | O | O | N-round | A | A | A | A |
| **T57** RoPE directly into KV cache stores | O | O | O | N-round | O | O | R | O |
| **T58** Shared Q8 GeGLU assistant/target preparation | N-d | N-d | N-d | N-d | N-d | N-d | O | O |
| **T59** Whole-wave products and exact partial cohorts | A | A | A | O | O | O | O | O |
| **T60** Bounded actual-owner attention roots | N-root | N-root | N-root | N-root | A | A | A | A |
| **T61** Wider/partial bounded owner-root variants | N-root | N-root | N-root | N-root | O | O | O | O |
| **T62** Freeze head publication capacity at owner slots | A | A | A | N-head | A | A | A | A |
| **T63** Fast exact host causal-mask fill/check | A | A | A | N-mask | A | A | A | A |
| **T64** Batch compatible image phases/requests | N-specific | N-specific | N-specific | O | N-specific | N-specific | N-specific | N-specific |
| **T65** Image attention prefix/query-norm fusion | N-prefix | N-prefix | N-prefix | A | N-prefix | N-prefix | N-prefix | N-prefix |
| **T66** Image implicit-GEMM/KRSC convolution | N-conv | N-conv | N-conv | A | N-conv | N-conv | N-conv | N-conv |
| **T67** Prepare next chunk state beside current work | O | O | O | N-state | O | O | O | O |
| **T68** Partial weight eviction, the default (M6 P2) | O | A | O | O | O | O | A | A |
| **T69** Shared GPU-mask construction contract | O | A | A | N-mask | A | A | A | A |
| **T70** Shared lookahead/capture hook | A | A | A | N-prefill | A | A | A | A |
| **T71** Assistant-specific optimized execution | A | A | N-d | N-d | N-d | N-d | O | O |
| **T72** Expert worklist sharing across vector products | R | O | O | N-m | N-m | N-m | O | N-m |
| **T73** IQ2 shared builder / MXFP8 exact16 rejection | R | R | N-q | N-q | N-q | N-q | N-q | N-q |
| **T74** DeepSeek multi-token IQ2 expert passes | R | N-q | N-q | N-q | N-q | N-q | N-q | N-q |
| **T75** NVFP4 tile/grouped-consumer variants | N-q | R | N-q | N-q | N-q | N-q | N-q | N-q |
| **T76** NVFP4 precomputed/producer-export Q8 | N-q | R | N-q | N-q | N-q | N-q | N-q | N-q |
| **T77** NVFP4 vector rows/warps | N-q | R | N-q | N-q | N-q | N-q | N-q | N-q |
| **T78** BF16 multirow vector alternative | O | R | N-q | O | N-q | N-q | N-q | N-q |
| **T79** MXFP8 alternate load/CTA/crossover/sharedGLU | N-q | R | N-q | N-q | N-q | N-q | N-q | N-q |
| **T80** Qwen lower cache-read alignment | N-specific | R | O | N-specific | N-specific | N-specific | N-specific | N-specific |
| **T81** Paired-prefix/incremental adaptive stopping | O | R | N-d | N-d | N-d | N-d | O | O |
| **T82** ds4 direct-to-residual/quantized-cache layout | N-tool | N-q | N-q | N-q | N-q | N-q | N-q | N-q |
| **T83** Captured IQ2/native output-B/query-B replacements | R | N-q | N-q | N-q | N-q | N-q | N-q | N-q |
| **T84** Image batched QKV/gate-up and extra attention stage | N-specific | N-specific | N-specific | R | N-specific | N-specific | N-specific | N-specific |
| **T85** Packed expert GeGLU vector/floating variants | N-glu | N-glu | N-glu | N-glu | N-q | N-q | N-q | N-q |
| **T86** Grouped physical KV stores | O | O | R | N-round | R | A | R | R |
| **T87** Alternative image encoder/VAE attention | N-specific | N-specific | N-specific | O | N-specific | N-specific | N-specific | N-specific |
| **T88** Share compatible HC matrix products | O | A | A | N-h | N-h | N-h | N-h | N-h |
| **T89** Independent-state recurrent cohort kernel | N-gdn | R | O | N-gdn | N-gdn | N-gdn | N-gdn | N-gdn |
| **T90** IQ2 occupancy-two compact product | A | N-q | N-q | N-q | N-q | N-q | N-q | N-q |
| **T91** Inverse-RoPE/output-A/layout producer fusion | A | N-mla | N-mla | N-mla | N-mla | N-mla | N-mla | N-mla |
| **T92** Multirow actual-root K/V packing removal | O | N-copy | N-copy | N-copy | A | A | N-copy | N-copy |
| **T93** Flexible multirow/query-tile and tail extension | N-specific | N-specific | N-specific | N-specific | O | O | N-specific | N-specific |
| **T94** Shared wake handshake and bounded completion-news removal | A | A | A | A | A | A | A | A |
| **T95** Prepared quantized selected draft head with scalar-equivalent joined prefixes | O | A | N-d | N-head | N-d | N-d | O | O |
| **T96** Skip redundant startup activation placement under an exact maximum | A | A | A | N-planner | A | A | A | A |

The N contracts are deliberately current-artifact constraints, not permanent
architecture exclusions:

| Code | Current contract that has no matching consumer |
| --- | --- |
| N-s | Dense attention has no authoritative indexer-selected sparse rows; inventing selection changes model math. |
| N-m | No routed expert matrix/route list in this component; dense FFNs are separate consumers. |
| N-h | No learned hyper-connection mixture; ordinary residual addition is T41/T56. |
| N-q | The required weight block/scale/input-quantization layout is absent (Q2_K, IQ2, NVFP4, MXFP8 or BF16 library matrices as specified per row). A different loader is a different port, never a reinterpretation. |
| N-glu | Current expert activation is SwiGLU, or image uses BF16 SwiGLU; the Gemma GeGLU/GGUF writer arithmetic is not the same epilogue. |
| N-d | No approved learned drafter/target verifier; new speculative architectures are not implied by a target runtime transfer. |
| N-gdn | No Gated DeltaNet recurrent state/body; a KV ring or fixed image prefix is not this recurrence. |
| N-mla | No DeepSeek MLA grouped output-A/inverse-RoPE chain and raw Q8 layout. |
| N-headnorm | Gemma2 has no learned Q/K per-head RMS normalization immediately before RoPE. |
| N-mask | Image attention takes implicit geometry/causality, not a host-built F16/F32 mask buffer. |
| N-prefill | Image Encode runs one full prompt before iterative denoising; no token-chunk lookahead/dependency-cut loop. |
| N-token / N-head | Image output is continuous embeddings/noise/pixels, with no vocabulary-token decision or trailing vocabulary projection. |
| N-state | Image fixed-generation workspace/prefix is not growing conversational LiveState or turn KV. |
| N-exec | Image uses bound imperative pipeline roles, not GGML graph traversal, structural matcher or BoundGraph wrapper binding. |
| N-planner | Image Setup takes maxima of fixed TextLayout/DiTLayout/VaeLayout workspace sizes, without GGML greedy activation-lifetime placement to skip. |
| N-place / N-cohort | Image does not perform the LLM per-wave CheckPlaces/SelectSlots operation; component pin/lease checks remain required. |
| N-round | Image BF16 materialization/gated LayerNorm/complex RoPE is not the F32 GGML norm/add or SET_ROWS contract. |
| N-root | Current selected Dsv4 sparse/Qwen QSA attention reads cache banks in place, and image attention reads a fixed prefix directly; no independent-owner K/V packing is removed. Dsv4 reference bank concatenation is separately open under T29/T92. |
| N-copy | No joined-owner K/V packing copy in the current attention graph: Qwen uses direct cache views/QSA gathers, Gemma4 uses per-segment real cache views, and image T/D/V uses direct prefix/spatial operands. Source contracts are detailed under T92. |
| N-prefix | Current text graphs lack the denoiser's fixed text-prefix/iterated image-row split and BF16 complex-RoPE consumer. |
| N-conv | No VAE spatial3×3/KRSC convolution; Qwen causal1D history convolution has a different state/tap layout. |
| N-specific | This measured factor's explicit model/configuration/phase is absent; use the separately named generic transfer rather than copying its constants. |
| N-tool | A diagnostic measurement protocol contributes no runtime operation or acceleration to port; its operand/provenance controls remain reusable. |

#### Selection, evidence and remaining bounds

- **T01** Actual graph selectors and head/GQA contracts are retained; image uses its own BF16 attention, not the Gemma D256 selector. Gemma evidence is bounded to the checked solo/owner/read shapes, not all contexts.
- **T02** DeepSeek CSA/window/indexer and both Qwen QSA formats select cells. Dense Gemma and image attention have no model-defined sparse selector; dropping cells changes the model.
- **T03** DeepSeek CSA/window uses mma_wide, while count-based HCA retains ordinary MMA. Native Qwen paired-QSA transfer regresses to 0.524–0.668× warm / 0.548–0.641× displaced native speed. The GGUF target also uses QSA but has not had that recipient screen; keep it open rather than transfer a native whole-model verdict.
- **T04** Dsv4 pair_experts/shared F16 producer inputs and native Qwen Input BF16/MXFP8 conversions are selected. Qwen GGUF decode Q8 reuse is T11, but its multirow pair_experts is not selected. Gemma2/Gemma3 selected QKV and eligible unfused multirow FFN products now share their original Q8 preparation, with exact consumers through eight selected columns/nine formats. Broader quant/MMQ-adjacent chains stay OPEN. Gemma26/31 now have a separately qualified optional original-MMVQ cache; modest native decode changes and material startup cost keep it default false. Assistant/wider-serving and additional routes remain OPEN. Image T/D products already read their materialized BF16 input views, with no duplicate quantization/cast to share; V converts each weight once. Its rejected batched product factor is T84.
- **T05** Preparation/borrow is a diagnostic factor protocol, not a production operation to port. The captured DeepSeek pair saves 4–6% with preparation removed, but this is not an end-to-end adoption; apply its operand/authentication method to eligible experiments.
- **T06** The same-D4 original/native IQ2 comparison is measurement discipline, not a new runtime tile. Actual native rate 0.880357× original is recorded; no model receives a faster implementation from this row.
- **T07** DeepSeek compact_experts is selected at >=2048 rows with measured type limits. Native Qwen uses NVFP4 expert-major tensor-core products, not ordinary-MMQ worklists. Qwen GGUF and Gemma26 have routed ordinary quantized products; their types/chunks need their own compact scheduler screen (DeepSeek 8K +11.1% community / +9.8% original is not their result).
- **T08** Only approved DeepSeek community routed down has this Q2_K raw-loader contract. Qwen UD-IQ3_XXS routed products are IQ2_S gate/up and IQ4_NL down; Gemma26 Q5_1/Q4_K/Q8_0 products do not have the Q2_K block layout; other current families have no eligible Q2_K consumer. DeepSeek charged latency ~−26%, model prefill +3.68%.
- **T09** DeepSeek compact pair_glu and Qwen native MoeGemvSwiglu / GGUF VecQ Swiglu write activation directly. Gemma26 has merged quantized GeGLU experts, so transfer is a GeGLU-specific product/epilogue screen rather than toggling SwiGLU. Primitive VecQ GeGLU availability alone is not adoption.
- **T10** DeepSeek HcPost/HcPre handles F16/F32 mix types. Qwen uses four HC streams with its own products/post contract; verify normalized-input and store rounding before a recipient fusion. Image and Gemma have ordinary residuals, no HC mixture.
- **T11** Dsv4/Qwen GGUF Q8Of caches by the exact input tensor. Native Qwen NVFP4 uses per-16-value Q8 and MXFP8 conversions instead, not Q8_1. Gemma2/3 now select the shared exact-pointer cache with original MMVQ consumers, preserving C1 GeGLU and MMQ fallback. All nine ordinary Q8_1-input formats/selected columns 1–8 pass exact primitive controls; actual approved G2 Q8_0/G3 Q4_0 models pass complete head/state controls; compatible other formats and larger-column routes keep these composite cells OPEN. Gemma4 original-consumer sharing now passes target full-head/state controls for both approved profiles, separately from the unchanged old VecQOneToken diagnostic. Bounded C2 decode takes 0.310%/0.087% less time at n=2, but startup costs and neutral 31 whole paid keep the new option off by default; assistant and wider ordinary-serving adoption remain OPEN. [Qualification and native factors](experiments/gemma-shared-q8/README.md). The existing Dsv4/Qwen caches include target heads and compatible shared/routed inputs, separately from multirow MMQ T04; Gemma single-consumer head/down products stay ordinary.
- **T12** DeepSeek VecQ multi-token products are selected. Native Qwen grouped verify measured 21.5–21.9 vs18.7 ms and later 128K neutral, so no wider grouping adopted. Qwen GGUF and Gemma26 expert formats remain eligible for an independent schedule; do not copy NVFP4 conclusions across formats.
- **T13** Dsv4/Qwen GGUF and the optional native selected Q4_1 MTP head use joined VecQ; Gemma uses ordinary whole-wave products and checked invariant diagnostics, not mandatory VecQ. Gemma ordinary joined recipes cover bounded public slot counts; internal wider/assistant policies remain separately open. Native Qwen joined MXFP8/NVFP4 products are covered by T34/T59; selected Q4_1 prefix/OneToken qualification is T95.
- **T14** Selected VecQ routed products in Dsv4 and Qwen GGUF use the ballot worklist. Native NVFP4 expert-major lists have a different map. Gemma26 can consume VecQ only under its unselected shared_q8/routed policy: screen that recipient rather than assuming helper availability reaches it.
- **T15** Dsv4 lanes give C4 +4.7–5.1%, Qwen native short/long verify 112.299→107.196 /114.020→105.141 ms and GGUF HTTP C4 +7.65%. Gemma plans pass no LaneTags to PlaceAndPlan. Image phases are currently serial; compatible independent phase/request work needs its own lifetime/budgeted-lane screen, not a cross-phase race.
- **T16** Dsv4 BuildDsparkWaveGraph joins draft blocks (240.9→231.2 ms component, whole cycle neutral). Native Qwen Draft→Finish composes complete per-owner MTP graphs and joins eligible products for bounded two-request draft waves; wider grouping is not adopted after a 3.6% C4 regression. GGUF Qwen refuses MTP. Gemma assistants have a bounded C2 component diagnostic but no selected joined serving policy; acceptance and feature/state ownership remain exact.
- **T17** This is an architecture/configuration-specific 8192-row factor, not a universal chunk size. DeepSeek 10.663 vs6.992/6.999 s (+52.43% wall), rejected; other families retain their independently checked chunk maxima/geometry (T30).
- **T18** Native Qwen MTP serving caps one and three lose 9.75% / 13.75%; cap two stays selected. The GGUF target refuses speculation/MTP (Qwen38Runner::Setup requires binding.cutlass()). Gemma assistant and DSpark state/depth contracts differ and need their own policy screen, T45, rather than importing these constants.
- **T19** Qwen BF16 MTP heads K2560/N16K–65K select eligible per-product MMVF, C2 HTTP +1.77%. DSpark and Gemma Q8 assistant heads have different representations/widths; an equivalent narrow head/per-product selection needs an independent quality and all-cost comparison.
- **T20** Dsv4 FloatMm groups whole requests within eight columns. Qwen GGUF C4 F32 router gain 0.245% versus 0.269% bookend change is not adopted. Native Qwen BF16 routers and Gemma26 F32 router are open typed recipients. Dense Gemma target/assistant matrices are quantized, not float matrix products. Image uses BF16 materialized inputs/outputs, so F32 MMVF grouping cannot be substituted without a different rounding contract.
- **T21** Native Qwen fast HcPrep uses clustered reduction on GB10; sm_86 has no clusters. GGUF uses reference-form HcNorm/HcMix/HcCombine over quantized mix matrices, so clustered preparation is open under its distinct source/weight contract. Dsv4 HC pre is also open with different mix layout/formula. Gemma/image have no HC mixture; ordinary residual/norm chains are separate techniques.
- **T22** Gemma4 default !reference_masks and Gemma3 serving device_masks select the same Gemma4Mask producer. G3 maximum-context prefill 43.40→35.30 s (−18.7%), heads exact. G2 ordinary runners now use GPU masks under unchanged cap50/window4096/capacity4352/per-owner128/wave256 bounds. Exact heads/state and focused serving/restart controls pass; same-native wrapped C2 prefill 1.377650→1.286505 s (−6.616%, n=2); native paid-cycle latency remains 4.586% above fresh stock. [G2 transfer](experiments/gemma2-serving/README.md#shared-gpu-masks-2026-10-07). Dsv4 target raw causal-ring F16 masks now use the shared exact-row GPU producer by default; the repeated C2 ring screen cuts prefill 0.689% and paid latency 0.652% (n=2), with exact complete heads/state. The initial drift-dominated screen is retained separately, not pooled. DSpark noncausal blocks now have an authenticated shared producer/source opt-in, checked across rows 1/3/5 and actual C2 draft/verify/discard/replay with exact full heads/state. Its first n=2 factor is neutral in joined calls (−0.108%, overlapping ranges) and +0.224% in the whole diagnostic; it is not adopted and host masks remain default. Optional CSA/HCA/LID visible-count masks stay open under distinct descriptors, so the composite matrix cell remains O. [Block screen](experiments/dspark-device-masks/README.md). [DeepSeek transfer](experiments/deepseek-device-masks/README.md). Qwen native/GGUF runners now default to exact-row F16/F32 causal GPU producers; native MTP uses each actual headed pass's own positions. Short plain/MTP full heads and initialized states are exact off/on; C2 native draft/verify graphs, spill/restore and protected peers pass. Native F32 fallback and GGUF F32/F16 producer/source/placement contracts use checked planned graphs plus the executed shared F32 primitive; no fallback-model speed claim follows. Fast device QSA retains its existing sparse producer; GGUF has no MTP. [Qwen transfer](experiments/qwen-device-masks/README.md). Image derives causality from kernel geometry, with no staged mask to replace.
- **T23** G2/G3 WavePrefill carries next/after hints and GraphRuns::CaptureAhead; G3 trained-maximum first traversal improves 9.40%. G2 combined lookahead/capture is selected after a weight-warm/plan-cold C2 screen (−5.252%, exact choices/full heads); corrected warm +0.604% at n=2 is no warm benefit. G26/31 lookahead is already selected (−1.55%/−2.36%); G26 plain 8K/1024 capture ahead now has a neutral, not-adopted sub-result; its composite cell stays open for retained-feature policy adoption and broader contracts. G31 replay10.893/11.172 vs eager10.926/11.029 s is neutral, not adopted. G2/G3 now select two distinct funded futures: configured 256-row cold prefill changes −0.545% for G2, neutral on short G3 and −0.257% on longer compatible G3; ordinary 128-row retained-plan controls show no meaningful paid regression, with exact heads/state. G26 explicit two-future/capture comparison actually replays six of eight chunks with exact heads/32 choices/592445440 state bytes, but −0.0922% prefill is inside −0.5348% off-bookend movement (n=2); ordinary off/one-future stays selected. The [retained-frontier opt-in](experiments/gemma26-feature-capture/README.md) now gives −0.484% prefill/−0.379% paid at n=2 with nonoverlapping prefill ranges, exact heads/features/state and three endogenous assistant proposals. Global capture and SetupAssistant remain off/one; G26 T23 remains OPEN for policy adoption, joined target and broader contracts. G31 preserves its plain measured-neutral rejection, but composite T23 is OPEN for the same compatible, unmeasured retained-feature/assistant consumer. [G26 factor](experiments/gemma26-capture-ahead/README.md). DS/DSpark and native/MTP/GGUF Qwen now select the shared scalar CPU next/after lifecycle; compatible prefill capture ahead remains OPEN. Image has no token-chunk prefill loop; its repeated denoising capture is T26.
- **T24** PagedNode/settings, pagein and LiveState are shared. Lazy handoff full32swap peak8.532s; reserve/zero G3 coldgrowth0.46–0.48→0.29s. Adoption is node-level, not a claim of measured speed per family; fresh state only, kept restart bytes excluded. Image uses pager handoff/reserve, but has no growing LiveState zero source.
- **T25** LiveState::ZeroForReuse is reached by every LLM runner Clear while held; idle/spilled/partly reclaimed state still discards. Image has fixed per-generation work/prefix buffers, not cleared conversational KV extents. G31 C1 −200ms /C4 −1.0s paidcycle is historical family evidence, not a measured gain everywhere.
- **T26** Every LLM uses GraphRuns::Queue; Qwen n-gram between-work retains capture-first. Image Step has its own BeginRecording→pipeline→Replay after step2 and does not use GraphRuns: overlap/first-replay transfer is open for repeated denoising, not the once-per-generation encoder or VAE.
- **T27** Shared `Llm::RunPlainGenerationUnit` serves prepared scalar and scalar fallback, with optional device hook/nullopt row fallback and success-only publication. Every Gemma plain token graph and DeepSeek/native/GGUF Qwen non-spec target scalar/joined route uses host-compatible argmax (lowest-index ties; first-element NaN selects zero), kept/authenticated I32 output, pre-funded setup and post-completion whole-batch ID validation. Actual native/GGUF/DS scalar/joined/unequal-owner/mixed/scoring/spill controls preserve complete state, endogenous history and full continuation heads; G2/G3 actual runtime generation and Gemma26 scalar/joined controls cover shared dispatch. Own decode n2 means improve0.44–1.24%, with small/within-movement paid effects disclosed. DS adaptive-spec `PlainWave` now publishes one kept device ID per owner without dropping feature injection or drafter-ring writes. Actual forced-plain serving, unequal departure, spill/restore, joined endogenous verify and settled state controls pass; injected C2 decode mean improves 0.37% with nonoverlapping n2 samples, while whole paid is neutral within bookend movement. Its T27 composite is A; scalar speculation and verify keep their existing contracts. Native Qwen speculative scalar/joined generation already uses lean Draft/Verify IDs and has no separate plain-decode fallback; native and GGUF target decode consumers are A. Eligible greedy prompt completions now publish a device token through one owned prompt-session handoff, preserving injected writes, retained assistant features, catch-up/export/carry and pending anchors. Requested heads, sampling, tools and resume retain rows or their existing anchor; short state/head and recovery controls pass across the served LLM families. Two paid C1 factors remain small relative to bookend movement, so no broad first-token speed claim follows ([prompt results](experiments/prompt-gpu-tokens/README.md)). Sampling/scoring retain required rows; image has no vocabulary token. [Source, factors and limits](experiments/plain-gpu-tokens/README.md).
- **T28** PagedNode::Job enters DirectStep under the held request; all LLM CheckPlaces skip when placement count unchanged and held-cohort guards avoid SelectSlots calls. Image reaches the same node path. Gemma host roundtrip85–188→6–11µs, Dsv4/Qwen means +0.5%/+0.8% atn2 within noise. Image isolated benefit remains T53, not proof of a missing code path.
- **T29** Gemma Q/outputs are reshape views and masks join once; bounded K/V roots are T60. Dsv4/Qwen attention/state joins still contain ggml_concat and require source-specific inspection for removable copies (some are semantic layout gathers). Image prefix K/V is read in place, T/D BF16 layouts remain explicit; V has no owner-KV join.
- **T30** Selected family recipes retain their own matrix arithmetic, chunk geometry, KV/ring and route/reduce order. Gemma26 bounded1024/finalFFN differs deliberately from G3 early frontier128; DS output-A/HCA and Qwen recurrence have separate current-quality gates. Adopted comparison/recipe discipline is not a blanket speed-parity pass.
- **T31** Dsv4/Qwen GGUF VecQ SwiGLU is selected; G2/G3/G31 serving request fuse_quant_glu=true and generic eligibility limits it to one column. G26 separate shared Q8 gate/up is eligible but production candidate26 does not set fuse_quant_glu; merged routed gate/up is not the two-product pattern. Native Qwen uses a different packed expert fusion (T09); image weights are BF16.
- **T32** Actual selected consumers: Dsv4 routing/HC, Qwen conv/GDN gates/norm, image D residual and V norm/Silu, Gemma plain norm/Mul and bounded norm/ADD. These are matching-chain adoptions, not permission for every future fusion; specific missing chains are T10/T33/T41/T56/T57 and rejected fragments below.
- **T33** Shared checked packed F32 suffix-RoPE Dsv4QHead and Qwen QsaPrep are selected; the qualified512+tail64 body remains unchanged. Gemma3/4 bounded policies select full D256/512 NormRope. G2 has no learned Q/K per-head RMS norm to fuse. Image T HeadNormRopeNeox and D HeadNormRopeComplex are selected BF16 kernels; V single-head spatial attention has no matching per-head RoPE.
- **T34** Dsv4 joined VecQ heads, Qwen native BF16 equal3/4-row head groups and GGUF VecQ, Gemma whole-wave heads all read shared weights once per joined group. Qwen native C2 pooled +1.93%. Image TE exports all embeddings to denoising, D/V project continuous image channels rather than a target vocabulary head; compatible image request batching is T64.
- **T35** Current serving classes all implement RunPreparedGenerationWave over owned native cursors; scoring still interleaves target rows. Image has an image generation request pipeline, not literal token generation or token likelihoods. Public slot/context qualification remains bounded by model-support.md.
- **T36** Dsv4 shape.outputs/Qwen outputs retain requested suffix rows; all Gemma frontier_head/outputs paths exist. Bounded G4 selects frontier_head=false through the finalFFN then narrows the head to match stock; G2/G3 narrow earlier. Image TE/D/V outputs are required downstream, no unused vocab-row projection to cut. Omitting whole nonfinal downstream blocks is separate T54.
- **T37** Image BF16 products use pinned algorithms. Native Qwen BF16 shapes were neutral (HC), slower (router), or only 1.3–1.6% faster at the head (~0.1–0.2% verify); no production pin. Dsv4 float products, Qwen GGUF F32 router and Gemma26 F32 ffn_gate_inp router are open library-product recipients. GGUF Qwen has no MTP, so it does not inherit the native BF16 head result. Dense Gemma target/assistant matrices are quantized.
- **T38** Split MXFP8 codes/scales products meet the loader contract. Named narrow schedules now select by GB10 CTA count and column class without a K/N whitelist; the [U7a screen](experiments/mxfp8-schedule-capability/README.md) covers non-reference K/N and preserves exact output. The historical K2560,N48/512/640 model result remains +0.8% prefix/+1.3% curated at fixeddepth3; no fresh whole-model speed claim. No same-schedule transfer to other formats.
- **T39** Qwen target verify exports IDs with optional rows. Dsv4 target verify still exports rows (DSpark draft IDs are different). Gemma target verifier/GreedyUnit exists diagnostic-only with full rows; lean canonical verdict publication needs state/acceptance proof. G2/G3 have no approved learned drafter/verifier.
- **T40** Dsv4/Qwen tensor-core sparse/dense consumers, Gemma pinned MMA and image D FlashAttention are actual selected implementations. This does not assert image short encoder attention or VAE single-head attention uses FlashAttention; those have separate layout and small-row products, with alternative attention screens T65.
- **T41** Image D GatedResidualNorm is selected and V NormSilu is distinct. Gemma NormMulAdd normalizes before adding and is not this next-norm fusion. Dsv4/Qwen HC recurrence/state and F32 text stores require actual post-add-rounding proof; no transfer is selected merely because residual/norm operations are adjacent.
- **T42** Qwen recurrence/commit, Dsv4 ring/compressors, Gemma SetRows KV writes and image prefix/latents update their owned state/workspace in place. Rejected verify rollback remains exact; image fixed prefix is not a conversation-state reuse claim.
- **T43** All current runners own graphs and reuse held-request resources/completion-aware releases. LLMs share PlanCache/GraphRuns; image has its own bounded denoising graph/account charge. Prior M2 fixture/EXL3 plans are excluded from the current served-family audit.
- **T44** Every LLM uses LiveState initialized footprints plus serving continuation/turn checkpoint seams. Image allocates fixed prompt/noise/prefix/work buffers for a generation, not a growing conversation; it has no turn-prefix-to-KV reuse adapter.
- **T45** Qwen selected BF16 head/adaptive depth2–3 is selected (curated is not uniformly faster). DSpark and Gemma assistants have different vocabulary/feature/recurrence contracts and no equivalent qualified adaptive selected-head policy. This is scoped to existing learned drafters; new drafting for G2/G3 is outside this transfer.
- **T46** Native Qwen retained-input RN/widen changed no choices and added 2–3 µs; charged BF16 library input/output matching was about 40% slower, not adopted. The retained-operand/rounding protocol is reusable diagnostic discipline, with no faster runtime implementation to port to DSpark or Gemma assistants. Qwen GGUF has no approved MTP drafter.
- **T47** Portable seeds and local draft-vocabulary adaptation are unimplemented proposals. There is no selected optimization or implemented rejected fragment to transfer. Their original owner deferral remains; new eligible kernels/fusions that actually exist are worked in M3.5. Existing selected-head/adaptive-depth transfer is T45, not a claim that this proposal is implemented.
- **T48** All current GGML graph builders call GraphOrder(expanded,arena); pointer-table scratch is arena-owned and charged. Image pipeline is imperative bound role calls, with no GGML graph-order traversal to replace. Historical G26/31 prefill −1.93%/−0.99%; source integration does not imply identical measured gain elsewhere.
- **T49** Shared PlaceAndPlan→PlanGraph builds GraphReadIndex only when choices need it; exact-use counts avoid repeated scans in generic gates. Primitive/no-fusion plans intentionally skip. Image pipeline has no structural GGML fusion matcher. G26 root/read factor −27.3% prefill; exact-use factor G26/G31 −2.80%/−2.31%.
- **T50** GGML BoundGraph::Bind caches resolved registry-wrapper validation per binding while checking every actual operand/lane. All LLM Plan paths call BindPlanned. Image binds its role registry/pipeline once, not the repeated GGML wrapper loop; same cache has no consumer. G31/26 bindtime −73.98%/−69.29%.
- **T51** PagedWeights/LiveState successful-check memos plus placement-count guard are shared; each LLM CheckPlaces uses them. Image pins component weights during registration/bind and performs no per-wave CheckPlaces validation loop to memoize; do not omit its component lease. G31 checks23.50→2.92ms (weight) and G26 statefactor −1.7661% paid are measured narrower controls.
- **T52** All current LLM serving classes retain validated held native slots/cohorts; image has one fixed generation driver and no LLM SelectSlots cohort operation. G3 cached endpoint C1/C2 −3.62%/−3.18%, G4 same lifecycle guard; no public capacity expansion follows.
- **T53** T28 is already adopted image code. This is the outstanding old/new image all-cost comparison across encoder/denoiser/VAE, with exact predictions/images and phase reporting; no reason to implement DirectStep again.
- **T54** Gemma graph state-only exits immediately after final required KV stores, omitting unused final-layer Q/attention/FFN/head (G26/31 gains3.04%/2.42%). Ordinary non-speculative DS and native/GGUF Qwen now select independent scalar cuts after final required raw/compressed KV or recurrent/QSA state writes; plain DS/native Qwen prefill takes1.928%/2.282% less time at n=2 with exact heads, initialized state, checkpoint/scoring and continuation. DSpark required final features and MTP exports retain the full trunk and only omit the head; those checked n=1 opt-ins remain unselected, so DS/native composite cells stay OPEN. GGUF target-only closes A without an individual n=1 speed claim. Both intent envelopes are funded explicitly; extra Setup probes/construction cost is recorded rather than assumed free. [Batch evidence](experiments/ds-qwen-state-only/README.md).
- **T55** Gemma2/Gemma3 joined adapters now forward `PreparedPrefill::next`, from the same checkpoint/scoring-aware `PromptSession::NextPrefillHint` used by scalar advancement. Current funding precedes hint publication; each future stage filters ended owners and qualifies head intent independently. Actual serving-adapter controls prove joined dispatch, future construction/capture, exact full heads and initialized state. Generic scalar fallback forwards hints, including Gemma4, whose production prefill capacity remains one. Gemma26/31 joined admission still needs per-owner chunk sizing, a funded total-row envelope, and capture/state/failure qualification; direct runner hints alone do not close those consumers. DS/Qwen scalar per-slot hints now carry the shared descriptor, but production wide joined prefill remains compatible OPEN: DS decode is one-row, Qwen target waves cap at four, and wider wrappers require explicit admission, output/matcher and funding qualification. [Scalar controls](experiments/ds-qwen-prefill-prediction/README.md). [Focused transfer controls](experiments/prefill-transfer/README.md#gemma2-capture-and-joined-gemma-hints-2026-10-07).
- **T56** G2/G3/G4 serving selects approved2304/2560/2816/5376 chains. Dsv4/Qwen HC/residual products require a new actual-layout and store-rounding eligibility proof; matching width2560 alone does not adopt it. Image BF16 gated residual/LayerNorm uses a different reduction and materialized-store contract, handled by its own T41.
- **T57** Gemma4 rope_store has an explicit checked operator/control but remains unselected. Only Gemma26 synthetic complete layers had a paid screen (captured global solo 584.023 µs versus 568.210/572.063; C4 765.371 versus 761.589/762.538), with no decisive gain; Gemma31 has operand controls but no recipient model timing, so stays open. Dsv4/Qwen/Gemma2/Gemma3 stores are potential recipients under distinct tails/rotations/state layouts. Image BF16 transformed heads/prefix construction do not meet the F32 GGML SET_ROWS contract.
- **T58** Gemma4 Q8 assistants at widths 1024/8192 and target shared-Q8/GeGLU pairs retain ordinary products; target norm policies do not qualify assistant rounding. Gemma26 merged routed gate/up needs its own writer (T09), rather than a false separate-product match. DSpark SwiGLU and native Qwen BF16 MTP use their distinct T04/T11 mechanisms; GGUF Qwen has no drafter.
- **T59** Dsv4/Qwen joined wave machinery includes bounded whole requests and departed slots. Gemma3 internal C2..12 and Gemma4 C8/C12/partial proofs exist, but public wider/partial adoption and arbitrary slot maxima remain unqualified. Gemma2 cap50 C2 cannot simply widen. Image requests still serialize; compatible phase batching is T64.
- **T60** Gemma C2 policies read actual roots under common logical masks, grids and stream-K partitions; missing physical partitions are neutral. Gemma3 internal whole-C12 default-off factor removes 408 CONCAT outputs (816 MiB derived writes) and cuts decode 21.0667%. Wider/partial variants remain T61. Current selected Dsv4 sparse and Qwen QSA paths already read their banks in place; image fixed-prefix/spatial attention has no owner-bank packing. Dsv4 reference raw/compressed bank joins remain an explicit T29/T92 port, not a selector-bound exclusion. Multirow Gemma packing removal is T92, remaining compatible row/tile shapes T93.
- **T61** Existing Gemma3 whole-C12 four-root/logical12 and Gemma4 whole/partial geometry are narrow controls. Screen Gemma2 cap50 wider cohorts, Gemma3 remaining partial/device-mask combinations, and Gemma26/31 bounded roots beyond the ordinary exactly-two-slot policy. Primitive availability does not increase public slots or context.
- **T62** Gemma max_head_rows is set to configured slots by ordinary serving factories; pinned output storage no longer scales as maximum input rows times vocabulary. Dsv4/Qwen solo/output/verify envelopes were already bounded and retain required features/rows. Image continuous output is sized by grid/channels, with no vocabulary publication matrix.
- **T63** Shared checked prefix/ring intervals now fill Gemma2/3 and both Gemma4 host masks; exact bit reductions replace their existing per-cell validators. DeepSeek raw/compressed construction shares the helper without adding a content-validation pass. Native/GGUF Qwen dense F16/F32 already uses fill_n; QSA bias now fills its exact three runs and finite dead sentinel. One combined old-formula full-buffer oracle and existing source-poison controls pass. CPU helper bookends reduce ring fill/check 93.3%/95.8% and QSA fill 75.9%; compressed-prefix change is small (2.8%). These are n=2 helper-only results, not ordinary GPU/model gains. Gemma3's historical maximum host-reference prefill gain remains separate. Image has no causal mask. [Controls, scope and replay](experiments/host-mask-intervals/README.md).
- **T64** Image text encoding, denoising/conditioning and VAE decode currently bind one generation geometry. Batch compatible phases with explicit rows/layouts, timestep/size compatibility, separate outputs and charged completion-aware ownership. Tensor-core availability alone supplies none of this request isolation.
- **T65** Image denoiser FlashAttentionNormQ reads fixed text-prefix K/V in place and fuses query normalization under BF16 complex RoPE. Its encoder uses HeadNormRopeNeox; VAE uses single-head spatial attention. Text-model caches have no fixed-prefix/iterated-image partition. Their per-head normalization is T33; a different typed attention/norm epilogue is an independent port, not this consumer.
- **T66** Only the image VAE has spatial 3×3 convolutions with F32 source weights converted to BF16 KRSC. Qwen linear attention has a causal 1D history convolution with different taps/state and already uses fused SsmConv. No VAE convolution loader consumer exists in the other approved artifacts.
- **T67** Gemma2, Gemma3 and both Gemma4 profiles adopt the shared owned no-victim ticket/scoped page-in drain for eligible fresh zero backing beside current prefill, without future publication or useful-cache eviction. Gemma2 ordinary 8K/128-row C2 improves prefill 4.126% / paid 2.905%; Gemma3 4K/128-row C2 improves 2.617% / 1.941%. Its admitted 8448 scalar control additionally matches full prompt/continuation at 8192/8193 without a timing claim. Gemma26/Gemma31 ordinary 8K/C1 improve prefill 1.162%/1.050% and paid 0.902%/0.847%, n=2, with no decode gain. Actual default 8K/C4 scalar-prefill PromptSession, wrapped feature/checkpoint/peer/kept-restart and all-owner failure quarantine controls qualify both G4 adapters; shared cancellation/reclaim/failstop proofs are reused. The composite remains OPEN for kept restart/fresh sparse-file preparation, broader context/output/cohort performance. DS/DSpark and native/MTP/GGUF Qwen now select eligible scalar fresh backing with exact complete target/drafter states; DS context 16384 and Qwen 2048 each exercise two fresh target extents. The short MTP carrier has no fresh drafter extent. Their broader context/cohort/output/kept-source composite remains OPEN. [Actual scalar batch](experiments/ds-qwen-prefill-prediction/README.md). Image buffers have no increasing token-bound extent set. [Shared protocol](experiments/gemma-state-prepare-ahead/README.md), [G4 factors, drift and exact controls](experiments/gemma4-state-prepare/README.md).
- **T68** Partial eviction is the shared default since M6 P2 (2026-12-16); the whole-model control stays as a measurement arm (`whole_model_control`, `llmp_swap_pager full`). A switch displaces only the inactive weights the GreedyDual order selects and reloads only missing extents. Its one losing cell (re-planning after a switch: one model's weight extents each counted as a reclaim, aging every plan to near-free) is fixed by counting a model's weights taken together as one reclaim. Gate on `spark` at 50%/90% displacement against the control, 5 interleaved runs per arm, `parity_gate.py --equiv-bound 0.01` QUALIFIED: cold first arrival 1.0173x–1.1025x faster in four cells and parity at gg 90% (1.0135x, CI [0.9966, 1.0306]); cold return 1.2191x–4.8218x, prepared switches 1.0438x–6.6996x faster; never slower (ratios as `parity_gate.py` printed them). Measured on Qwen3.8 native with Gemma 4 31B GGUF, on Gemma 4 31B/26B-A4B GGUF and on the same pair as safetensors (QN, G31, G26 A). Every other family runs the same shared path without its own measurement (O). [Evidence](experiments/partial-weight-eviction/README.md#m6-p2-default-on-the-re-planning-cause-the-gate-2026-12-16).
- **T95** Native Qwen explicitly accepts a separate same-47,172-ID Q4_1 drafter, with complete scalar/OneToken outputs for whole and 1/31/32/33/16,385/47,171 prefixes, two/three columns, changed capture/replay, remapping and protected peers. Actual full/prefix C2 heads, proposals, confidence, state and spill/restore are exact versus same-quant separate products. C1 generation −4.064%, C2 +1.482% versus BF16; own-Q4 C2 draft interval −5.049%, whole endpoint −0.143% within +0.229% off drift, n=2. This optional A does not change the BF16 default. Fresh public TF C1 generation −1.999%, while target Teacher32 remains 31/32 with row29 outside the original 1.0 bound. DSpark currently borrows the target output: independent quantized head binding/closure is compatible work still open. Gemma26/31 assistants tie Q8_0/F32 head to embedding: independent or tied quantization, funding and quality remain open, rather than refusing by current type selectors. QG/G2/G3 have no approved learned drafter; image has no autoregressive draft-vocabulary projection in T/D/V. [Compression and replay](experiments/qwen38-quantized-draft-head/README.md).
- **T96** Shared Setup measurement retains exact endpoints and all configured small compositions. A checked disjoint storage sum skips greedy placement only when no larger than the current exact maximum; otherwise the same graph receives exact placement. Measurement-only plans cannot bind. Transferred fully to the component engine (`experiments/m35-setup-graph-reuse`): `PrepareComponentPlacement` elides redundant graph constructions via `VisitWeightBindings`, `SharedCompilerAllowance` shares a persistent `InferenceCache` across consecutive setup probe shapes with $O(1)$ generation resets, `PlaceActivations` assigns disjoint offsets in $O(N)$ when bounded by the running activation floor (`skip_if_disjoint_at_most`), and `Lowering::PlacePhysical` reuses physical placement across unchanged calls. G26 and G31 adopt the transferred optimization with exact high-water marks and non-binding measurement plans. [Setup graph reuse](experiments/m35-setup-graph-reuse/README.md). Earlier device four-profile oracle checks 3,098 compositions (G2 193/92 skip/fallback; G3 18/267; G26 1,264/0; G31 288/976), preserving final activation maxima and other charges. [Startup transfer](experiments/startup-placement-transfer/README.md). [Funding proof and replay](experiments/gemma4-original-q8/README.md).
- **T94** Shared WakeFlag notifies after releasing its handshake mutex; bounded CompletionBoard removal takes at most 64 already queued news indices under one lock and releases it before mailbox observation. All current families inherit these shared mechanisms, with no family-specific adapter or port needed. Eight earlier wake/concurrency/lifetime controls and 26 focused board/wake/lane/scheduler/teardown controls pass, including three bounded-harvest cases and actual joined teardown snapshot semantics. Actual DeepSeek/Qwen whole-node lock work falls 11.51–13.12%, and cold first-arrival eviction falls 17.26% in a PARTIAL old/new factor; prepared/all-paid endpoints remain neutral. Earlier Wake publication time falls 59.43% with instrumented-path limits. No unmeasured family speedup or historical-tail repair is claimed. [Evidence](experiments/partial-weight-eviction/README.md).
- **T69** Gemma2/Gemma3/Gemma4 source plans now share `engine/graph_mask_inputs.h` producer/descriptor authentication and padded host-reference staging, using the unchanged `Gemma4Mask` kernel. Every adapter retains checked tokens/positions/indices and its own context, per-owner rows, capacity/window and activation funding; G2 cap50/window4096/ring4352, G3 window1024/ring1280 at rows128, and both G4 profile layouts remain distinct. G2/G3/G4 plan cases and complete-buffer GPU controls pass, including extra-parent/view/missing-or-duplicate-node refusals. This is shared causal/ring source plumbing, not a new visibility formula or a new G3/G4 speed claim. Dsv4 target raw masks now share the exact-row source/funding adapter with Gemma padded masks; scalar/joined malformed-source refusals and production target verify controls apply. DSpark noncausal block producers/sources now use the shared policy-authenticated contract, with complete tiny-F16 staging and actual C2 heads/state/replay controls. The measured-neutral opt-in remains off; this closes its sub-investigation as not adopted. Compressed visible-count adapters remain open, so the family composite stays O. [Block source controls and factor](experiments/dspark-device-masks/README.md). Qwen native/GGUF dense F16/F32 masks now use authenticated exact-row descriptors while preserving selection metadata and the existing device-QSA producer. Native headed MTP passes use independent position sources; headless passes omit the unused producer. Every source collector excludes only authenticated computed masks, with activation and scratch still charged. [Qwen controls](experiments/qwen-device-masks/README.md). [DeepSeek adapter](experiments/deepseek-device-masks/README.md). Image has no staged mask. [Shared transfer controls](experiments/gemma2-serving/README.md#shared-gpu-masks-2026-10-07).
- **T70** Gemma2, Gemma3 and both Gemma4 profiles use `engine/prefill_lookahead.h` for the funded CPU-only next-plan lifecycle: optional allowance before allocation, CPU-only construction beside the current device job, post-success binding/coverage/cache insertion, exact charge transfer and destruction before unused-grant release. G2/G3 now compose two independent slots in a fixed-capacity group, deduplicate complete current/next/after keys and protect cached futures before optional graph charges; near-to-far insertion preserves first-slot success when the second refuses. Both G4 profiles now compose the same fixed group; ordinary policy keeps one future/capture off. The explicit G26 plain 8K/1024 two-future/capture screen is exact and neutral, not adopted. Actual three-wave 256-row packed/root state, checkpoint/peer and kept restart controls pass alongside ordinary 128-row/warm and unchanged G4 policy controls. Family adapters retain shape prediction, choices and capture policy; `GraphRuns::CaptureAhead` remains shared. The original policy-neutral extraction did not change capture policy; the subsequent Gemma2 transfer selects capture ahead and Gemma2/Gemma3 joined hints (T55). Gemma31 and the measured G26 plain 8K/1024 capture ahead remain not adopted; the explicit G26 retained-frontier opt-in is now checked with a bounded gain and exact assistant consumption, while policy adoption, G31 retained features and broader context/cohort qualification remain open. DS/DSpark and native/MTP/GGUF Qwen now select the same two-stage CPU lifecycle through actual scalar PromptSession hints, with independently funded target/MTP groups, protected complete cache keys, CPU-only construction and post-fence installation. Five recipient controls preserve 224 complete heads, initialized target/drafter state, histories, active-owner departure and checkpoint/spill continuation; DSpark and MTP short repeated prefill take 0.562%/0.936% less time, while the three plain pairs are n=1 diagnostics. Capture policy and wide joined admission remain separate T23/T55 work. [Batch controls](experiments/ds-qwen-prefill-prediction/README.md). The CPU plan lifecycle does not initialize future logical state; T67 separately prepares eligible fresh backing without publication. [Focused lifecycle controls](experiments/prefill-transfer/README.md).
- **T71** DSpark and native Qwen MTP use their selected graph/fusion/wave/state policies; GGUF Qwen refuses MTP. Gemma26/31 assistant diagnostics still use primitive Q8 products, full host heads/masks and separate recurrence. Transfer eligible width1024 norm/add, shared Q8, frozen-prefix device masks and lean heads only with assistant state/feature/arithmetic controls. Target defaults do not qualify assistant work.
- **T72** DeepSeek per-product prepared routed lists improve median 0.544% while ordinary controls move −0.984%, so no stable gain; retain inline ballot scan. A graph worklist shared across adjacent products is a different factor. Native Qwen packed lists, ordinary GGUF Qwen and Gemma26 maps remain open recipients with their actual route/preparation identity and cost. T73 records the separate IQ2 shared-builder rejection.
- **T73** DeepSeek IQ2 J128 shared builder gains only 0.202% versus 0.34% ordinary bookend movement. The historical native Qwen exact16 MXFP8 factor is 7.469× slower and spills 1744 local bytes on larger shapes. These are separate layout-specific rejected factors; the later selected paired Qwen wave implementation does not adopt exact16. Other current formats lack the corresponding IQ2 or MXFP8 consumer.
- **T74** Actual DeepSeek IQ2_XXS four/two-token passes raise C4 wave latency 0.512% / 1.400%. Other current routed expert weights are IQ2_S/IQ4_NL, NVFP4, Q4_K or Q5_1, without this IQ2 loader. DSpark Q8 uses its distinct joined draft-block consumer T16.
- **T75** Native Qwen only: alternate output tile counts lose 1.501% / 0.326%; grouped FP4/BF16 chain loses 19.0–19.2% (Mia tile/stage pair 33.3–33.6%). Actual FlashInfer complete consumer is 2.32% slower cold / neutral warm, or ordered 1.75% / 1.73% slower. Static-a2/private-quantizer layouts cannot read ordinary GGUF blocks.
- **T76** Native Qwen per-16-value Q8 layout only. Precomputed verify inputs add 96 preparation launches and yield no model gain. Producer-export complete pair gains 2.4–2.9% with overlapping routes but disjoint latency rises 0.64–1.02%; no adoption. Ordinary Q8_1 input sharing is T11 and must retain its own quantizer.
- **T77** Native Qwen only: rows8/warps4 improves isolated speed ratio 11.4–11.5%, but adaptive 128K prefix is neutral and curated loses about 0.8–0.9%. Retain the selected schedule; no equivalent packed weight loader exists in other current families.
- **T78** Native Qwen multirow BF16 vector verify is slower than cuBLAS and two tokens fail the prior near-tie bound; its one-row plain product remains selected. Dsv4 float mix and image BF16 matrices are potential typed vector/tiled crossover recipients. GGUF Qwen has no BF16 MTP, and Gemma target/assistant matrices are quantized.
- **T79** Native Qwen MXFP8 only: twelve-column CTA latency changes −0.116% versus controls −2.417%; tensor-core C12 costs 1.493% more; paired shared-expert GLU operator improves 28.64% but model latency rises 0.091% versus controls −0.447%. Per-column input loading cuts registers 91→56 without best speed. Adopted small-output schedules T38 retain original input order.
- **T80** Native Qwen 2048→1024 wave read alignment improves fixed-history verify 0.851%, but apparent HTTP gain 6.845% occurs against controls moving −14.693%; keep 2048. GGUF uses QSA too but has no corresponding recipient performance control, so remains open. Other families have different padded-read contracts, covered by T30 rather than importing 1024.
- **T81** Native Qwen paired-prefix adaptive estimator regresses 3.75–4.23%. Actual incremental stopping reaches 45.00 / 45.56 tok/s versus fixed-depth-four 45.61 / 45.76, neutral; prototypes were removed. DSpark/Gemma assistant acceptance and state contracts differ and are open recipients of useful bounded confidence/stopping controls. GGUF Qwen has no drafter. Confidence after all draft work cannot recover that work.
- **T82** The ds4 SoA/direct-residual and FP8-KV/FP4-indexer paths are reference layouts with different route-weight and precision contracts, not implemented native optimizations. Existing useful loader/scheduling/input-reuse fragments are explicitly T04/T07/T08/T09/T11; the remaining accepted DeepSeek speed-gap/layout leads retain their prior milestone status. This audit does not silently authorize a new artifact replica or state precision.
- **T83** Actual DeepSeek same-D4 native IQ2 pair runs at 0.880357× original rate; J64 at 0.950775× J128; native query-B adds 3.110% latency; output-B rate is 0.9983×. Negative component factors do not select production ports. Other current families lack that IQ2_XXS/expert-map and MLA output chain; generic shared preparation remains T04/T11.
- **T84** Measured image shapes retain single products and two attention stages: QKV 4.40 ms versus 3×1.47; gate/up 8.52 versus 2×4.12. A third attention stage improves isolated 3.49→3.43 ms, but generation 32.58→32.56 s is neutral. Other families require their actual typed shape costs, not these image constants.
- **T85** Floating GeGLU at F16 K2816/N704 wins and N2112 loses, but approved Gemma target/assistant matrices are quantized GGUF and cannot select that MMVF contract. Quantized GeGLU sharing/writer recipients remain T09/T11/T31/T58, not a reason to enable the floating callback. Non-Gemma expert activations are SwiGLU.
- **T86** [Shared checked physical store groups](experiments/grouped-kv-stores/README.md) preserve independent F32→F16 SET_ROWS arithmetic and all source/index/destination spans, producer/read dependencies, lane boundaries, coverage and funding. Gemma3 selects the measured true branch: bounded C2 prefill/decode/paid means change −0.517%/−0.313%/−0.454%, n=2 with nonoverlapping ranges. Gemma2/Gemma26/native-Qwen/GGUF-Qwen whole paid factors are neutral (−0.024%/+0.228%/+0.045%/+0.053%), so stay off. Dense31 prior C4 kernel sums improve 1.8→0.34 ms but whole decode is neutral; no repeat. Native Qwen MTP remains compatible OPEN and unselected, not qualified by target-only factors. Actual DeepSeek raw/compressed graphs have zero groups with producer/read barriers preserved; safe ordering opportunities remain OPEN. Image has no matching GGML store consumer. All nine focused controls and five own-engine factors preserve complete outputs/state; no reference-parity or broad-context claim.
- **T87** Image encoder AttentionShort computes BF16 causal attention in its own kernel; VAE single-head spatial attention materializes scores/probabilities and uses GEMM. Denoiser FlashAttention is selected, but does not qualify either recipient. Screen matched shapes/types/masks and complete generation before transplanting an attention implementation.
- **T88** Native Qwen shares eligible BF16 HC matrices across independent requests, including ragged verification heads: alone C2 HTTP +1.60%, combined with ragged heads +2.76%, exact rows/state/HC. Ordinary GGUF one-row Q8 HC products join through its VecQ wave composer; no MTP is implied. Dsv4 multirow F16 HC products need a distinct layout/arithmetic comparison beyond its existing F32 column-invariant T20 grouping.
- **T89** Native Qwen F32 GDN cohort operator improves 26.51%, but integrated lane-enabled verify is neutral: 107.399 ms versus 107.228/107.018 ms. It stays unselected. GGUF uses the same recurrence family with plain-row shapes and different product envelopes, so an actual recipient comparison remains open. Other approved models have no Gated DeltaNet recurrence/state update to batch with this body.
- **T90** DeepSeek GB10 IQ2_XXS compact gate/up selects a separately compiled occupancy-two J64 specialization: captured pair +28.05% speed and whole prefill +4.15%, all six heads exact. Other current expert formats lack this exact IQ2_XXS decoder/tile (Qwen GGUF uses IQ2_S/IQ4_NL) contract. This does not assert measured hardware occupancy or justify applying its launch bound to a different format.
- **T91** DeepSeek selected output-A/HCA prefill inserts its fused inverse-RoPE/grouped projection/layout consumer under checked raw Q8 weights, YaRN and chunk eligibility. Operator latency falls 45.63%, community 8K throughput +4.08%; current default selection has its later quality gates. Qwen, Gemma and image have no MLA grouped output-A/inverse-RoPE chain; ordinary output products cannot consume this layout.

- **T92** Gemma2/Gemma3 ordinary C2/2–128-row joined prefill now reads actual
  F16 cache roots with the original selected MMA body and GQA2 geometry,
  mask semantics and cap50/cap0 reduction arithmetic. Mask concatenation
  remains. Same-native wrapped prefill improves 8.662%/2.932% (n=2), exact
  choices/heads/state; actual adapters, kept restart and continuation pass.
  Fresh final Gemma2 stock bookends are level within their short movement
  (native −0.293% prefill / −0.202% paid sum). Cap0 operands/graph qualify
  aligned widths through 131072; cap50/one-query bounds are unchanged.
  [Attribution and qualification](experiments/gemma-prefill-copies/README.md).
  DeepSeek selected sparse attention already reads raw/compressed banks in
  place, but reference CSA/HCA `dsv4_graph.cc` raw/compressed concatenation
  remains OPEN: investigate actual multi-bank roots while preserving sink,
  sparse selection, visibility and reduction geometry. Both Qwen artifacts
  use direct cache views (`qwen38_graph.cc`, `Attention`) or QSA gathers;
  their wave planner joins products/attention outputs, not owner K/V banks.
  Both Gemma4 profiles use per-segment real K/V views (`gemma4_graph.cc` at
  `cc70d69`, now the components')
  and concatenate attention outputs; ordinary prefill capacity remains one.
  Their future joined admission is T55, without this missing packing copy.
  Qwen-Image text encoder and denoiser read BF16 inputs/prefixes directly;
  VAE spatial attention has no independent-owner F16 KV bank or packing.
  These no-copy dispositions concern this eliminated work, not a permanent
  exclusion from other shared attention kernels.
- **T93** Gemma2/Gemma3 now select equal-width C2 query tiles/tails through
  512 rows in explicitly funded configured runners; ordinary chunks remain
  128. Original Columns4/8/16/32 selection and padded masks are retained.
  Same-native 64-row prefill improves 10.474%/2.789% (n=2); 52 focused
  controls include exact eager/changed replay, actual five-row serving tails,
  initialized state, kept restart and scalar continuation. Fresh 64-row
  stock comparisons are level for Gemma2 (+0.059% prefill / −0.038% paid),
  while Gemma3's host-mask/no-hint diagnostic recipe retains +2.290%
  prefill / +1.813% paid; no universal parity. One matched timeline finds
  distributed intra-wave gaps with nearly equal active work; it establishes
  no fix. Subsequent GPU-mask/hinted bounded runner-policy prefill is
  +0.188% to stock (within 1.136% stock drift), decode +0.992%, paid +0.548%,
  n=2/exact. Full HTTP reference remains open; prompt publication differs.
  The configured 256-row factor improves native prefill 5.096%/0.838%;
  20 focused controls include the full 256×131072 cap0 boundary and exact
  packed/root per-owner identical-input/restart proof. Cross-owner baseline
  differences remain unexplained and are identical in packed controls.
  Matching stock's legitimate SWA capacities (4608/1536) gives exact full
  logits/choices, with fresh n=2 prefill/paid gaps +1.242%/+0.797% and
  +3.552%/+2.195%; no parity or public 256-row admission claim.
  The configured 512-row extension improves native prefill 2.706%/1.180%
  (n=2), with exact heads/choices/state. Ten focused controls include partial
  511/full 512 and maximum cap0 operands, wrapped model replay, checkpoint,
  protected peer and kept restart. Fresh matched-ring 512-row stock comparisons
  retain +0.786%/+0.284% prefill/paid for Gemma2 and +1.102%/+0.728% for
  Gemma3, with exact complete outputs; these are measured gaps, not parity.
  [512-row bounds and evidence](experiments/gemma-prefill-copies/README.md#configured-257512-row-equal-owner-extension).
  Compatible >512 rows, mixed-width roots and other cohorts/layouts remain
  OPEN, with checked fallback. Cold changing-key capture now uses the shared two-future funded pipeline
  for G2/G3, with one actual paired build/cache and later capture/replay.
  Short n=2 gains are modest; T93 remains open for the other recipients above.
  The 8192-total-row foundation has a plausible
  larger equal-C2 recipient, requiring explicit expanded mask/parent bounds,
  funding, index/workspace and performance qualification. Production
  1285/1541 tails currently run scalar because padded read widths differ;
  that historical admission bound does not rule out a shared-max-width
  extension. T61 separately owns wider/partial one-query policies, T55
  Gemma4 joined-prefill admission, and T92 DeepSeek bank-root exploration.
  [Flexible qualification](experiments/gemma-prefill-copies/README.md#flexible-query-tiles-and-partial-tails),
  [configured larger rows and current references](experiments/gemma-prefill-copies/README.md#configured-129256-row-equal-owner-extension).



Source cross-checks at `3ab8d5c` (retired per-family paths noted inline alongside their M3.6 homes):

- DeepSeek's M3 graph, planner and runner (`src/kernels/ggml/dsv4_graph.cc`,
  `src/engine/dsv4_plan.cc`, `src/engine/dsv4_runner.cc`, retired in M3.6
  slice G4d in favor of [GGML lowering](../src/kernels/ggml/lower.cc),
  [planner fusions](../src/planner/fusions.cc),
  [wave composer](../src/engine/wave_composer.cc) and
  [model runner](../src/engine/model_runner.cc)) authenticate Q8Of, compact
  expert/preparation stages, HC/Q-head and DSpark graph selection.
- Qwen3.8's M3 graph, wave planner and runner
  (`src/kernels/ggml/qwen38_graph.cc`, `src/engine/qwen38_wave_plan.cc`,
  `src/engine/qwen38_runner.cc`, retired in M3.6 slice G3d in favor of
  [GGML lowering](../src/kernels/ggml/lower.cc),
  [planner fusions](../src/planner/fusions.cc),
  [wave composer](../src/engine/wave_composer.cc) and
  [model runner](../src/engine/model_runner.cc)) separate native packed
  products, ordinary GGUF VecQ, BF16 drafter/head groups and lane/argmax
  consumers.
- Gemma2's, Gemma3's and Gemma4's runners, graph/plan builders and serving
  classes (at `cc70d69`: `src/engine/gemma{2,3,4}_runner.cc`,
  `src/kernels/ggml/gemma4_graph.cc`) were retired in M3.6 (slices G1d and
  G2d): their techniques are the shared components', patterns' and
  runner's, and the recipes are the mappings' policy rules.
  Internal options alone never establish ordinary selection.
- [Image serving adapter](../src/runtime/engine_image.cc),
  [component image build](../src/runtime/component_image_build.cc) and
  [image GGML kernels](../src/kernels/ggml/llmp_ops.cu) (replacing the
  retired M3 `src/engine/qwen_image_runner.cc` and `src/kernels/image/`)
  distinguish Encode, repeated Step and Decode;
  [image evidence](experiments/qwen-image-native/README.md) qualifies its BF16
  kernels and rejects the neutral batched/stage factors.
- [PlanCache](../src/engine/plan_cache.h),
  [GGML binding](../src/kernels/ggml/executor.cc),
  [StepRuns](../src/engine/step_runs.cc) (replacing M3's `src/engine/planned.cc`
  and `src/engine/graph_runs.cc`),
  [LiveState](../src/engine/live_state.cc), and
  [paged node](../src/engine/paged_node.cc) identify inherited mechanisms.
  Pager evidence is [VMM batching](experiments/vmm-batching/README.md),
  with direct-step evidence in [decode hot path](experiments/decode-hot-path/README.md).

Open checkpoints retain the existing oracle, exact own-repeat/restore,
completion, finite memory and paid-work requirements. A matched comparison
that finds no useful gain can close its recipient as R. This audit adds no
kernel selection, experiment result, public slot/context increase or full
regression-suite claim.


Gemma's [Q8 assistant component](experiments/gemma-assistant-execution/README.md)
reuses the target stream/cohort/catalog, stable PlanCache/GraphRuns, pinned
staging and dedicated recurrence storage. Ordinary primitive C1 and independent
C2 execution exist; one frozen original-input C1 chain has complete arithmetic
byte identity. Same-slot cache/feature protection is explicit, with peer
progress and completed payload witnesses. No optimized assistant join is
selected. Width1,024 norm/residual fusion needs a new checked eligibility
contract; Q8 joins/shared preparation/row-invariant products require actual
1,024/8,192 and projection/head qualification. Device frozen-prefix masks,
lean canonical heads and adaptive depth remain measured transfer work, not
inherited target defaults. The default-off
[engine-only target verifier](experiments/gemma-target-verify/README.md) now
shares LiveState row snapshots/accept/rollback, explicit host metadata funding
and separate retained-feature storage. Both profiles pass focused C1
transaction controls, including ring wrap and rejected bytes. The optional
[engine C1 greedy unit](experiments/gemma-assistant-greedy-unit/README.md) now
composes actual assistant drafts with retired target-prefix acceptance on both
profiles, preserving selected full head/feature and an uncommitted next anchor.
Its 11 focused controls use same-four-query target arithmetic; scalar-prefix
parity, whole-chain quality, serving, sampling and performance remain unqualified.
Full heads and funded host masks remain the diagnostic baseline.
The [Gemma31 matched greedy transaction](experiments/gemma-assistant-greedy-reference/README.md)
shows the existing target norm/RoPE and norm/add flags remain compatible with
retained postnorm features at query64/query4: full heads/features and retired
acceptance match the same first original byte-for-byte. Plain fused norms alone
fail strict3, acceptance and conditional loss on that unit. This is a bounded
recipe transfer; assistant arithmetic is unchanged, and no serving, 26B or
competitive repeated-unit performance claim follows from that one-unit control.

The [Gemma31 fixed32 all-cost screen](experiments/gemma-assistant-throughput/README.md)
now measures actual GreedyUnit drafts/target verify/rejection/acceptance and
completed publication. All 32 committed tokens/pending anchors match both
plain controls and the pinned original; native assistant elapsed improves 55.24%
versus native plain (2.2342× rate) and remains 1.25% above original assistant.
Actual 12 units/46 verify rows/34 drafts retain full heads and paid finite scans.
This establishes one resident C1/P64 suffix, ignoring EOG; removing full heads,
26 policy transfer, serving, terminal behavior and sustained gains need evidence.

The [Gemma26 assistant C2 screen](experiments/gemma-assistant-c2/README.md)
checks ordinary joined products and per-segment attention on distinct frozen
histories. Native serial and joined policies reproduce all six original
serial-reference heads/features exactly. Both retain the measured differences
from original physical batch two, with all six greedy IDs agreeing.
For 32 two-owner waves, native joined takes 0.09927 s against original serial
0.18207/0.18429 s, and 0.10118 s against original batch two
0.12050/0.11940 s. These paid component screens include full host publication;
they do not select a serving policy or establish full-model qualification.
Larger batches, device recurrence/masks and other widths/formats still need
their own transfer checks.

The [Gemma31 frozen assistant C1 transfer](experiments/gemma31-assistant-reference/README.md)
adds full original-image head/5,376-feature byte identity for one/three-step
P64 recurrence and exact protected original/native caches. It preserves 26
default invocations and adds no optimized join, serving/speculation policy or
performance claim. Different histories/endpoints and assistant batching require
separate controls.

Gemma's native GELU-tanh and split GeGLU now have primitive fallbacks.
The [floating GeGLU screen](experiments/gemma-activations/README.md) checks
matched F32 accumulation at K2816 with F16 weights: N704 gains while N2112
loses. GeGLU fusion has its own eligibility callback, off by default;
neither approved Gemma GGUF's quantized FFN weights take this MMVF path.
The explicit quantized `VecQGlu::kGeGlu` writer now calls the pinned GELU
helper at Q4_K expert704 and Q8_0 shared2112 widths. Its [paid complete expert
chain](experiments/gemma-quant-geglu/README.md) separates input-preparation
reuse from writer fusion; no universal writer default is justified. It keeps
full runtime slab strides and canonical tails, including pitches not aligned
to 256. Standard activation/Q8 writeback remains separate; no Q4_K shared
block decode rewrite or paired-MMQ transfer is adopted.

Gemma's [standalone routing and scaled-reduction contracts](experiments/gemma-moe-primitives/README.md)
expose the unchanged pinned GGML launchers with checked 128-expert/top-eight
routing and width-2,816 three-input ordered reduction. The existing full
ARGSORT-root backing remains charged; only its first eight IDs are written.
This availability closes an operator gap without selecting a graph policy.
Readability of kept intermediates, whole-model reference arithmetic and paid
solo/joined execution still govern any later adoption. The DeepSeek strict
rounded two-input reducer is a different contract and cannot substitute.

The [structural matchers](gemma-moe-matchers.md) recognize the exact routing
chain and contiguous ordered reduction, preserving all descriptors for
placement and refusing kept or externally read elided values. The
[native default-off dispatch](experiments/gemma-native-moe/README.md) expands
the ordered raw routed sum before its post-norm, yielding all 30 routing and
30 reduction matches on actual 1/2/4-segment graphs. All descriptors/full-sort
backing remain funded. Compound norm/MoE has nine out-of-noise representative
argmax differences; a 3.03% short native timer gain does not select a default.
Whole-model/reference, optimized joining and long-context gates remain owed.

Gemma's historical default-off [joined runtime diagnostic](experiments/gemma-joined-serving/README.md)
reuses independent completed-unit ownership and one-row invariant products,
bounded to eight owners per shared group. Its C12 uses ordered8+4 with funded full
heads and per-group refusal isolation. Solo/joined heads and state agree, while
natural-prefix stock quality and C12 competitive performance fail; no default
is selected. Its [transfer audit](experiments/gemma-joined-serving/transfer-audit.md)
records the eligible Qwen/DeepSeek mechanisms and unselected math contracts.

Gemma's [checked norm chains](experiments/gemma-native-norm/README.md) reuse the
original D256/D512 F32 norm/NEOX and 2560/2816/5376 residual-add launchers through
separate default-off policies. Kept/view-read intermediates retain primitives;
final residual GET_ROWS stays paid before a deferred norm/add step. Dense31's
measured 128-row complete heads match stock, but its paid 8K comparison against
reference ubatch256 still differs and gives no stable speed winner. This does
not select a default or qualify routed26, optimized batching or long context.
The [natural C4 norm/row first screen](experiments/gemma-joined-norm/README.md)
selects both checked norm chains during prefill and decode and keeps native
scalar/joined heads exact. Fresh stock has 33/128 strict positive-margin
differences; candidate latency is 1.7523% above the fresh stock bookends.
This negative candidate remains unselected; the earlier 128-row proof does not
transfer to this shape.
The [ordinary-product norm C4 screen](experiments/gemma-joined-norm-ordinary/README.md)
restores column-dependent product selection with both norm chains. Fresh
recipe-aligned stock ubatch128 still has 15/128 strict positive-margin
differences; candidate latency is 1.1161% higher. Own C4 repeats remain exact,
but no C1=C4 equivalence or selected optimization follows.

The [identical-operand C4 attention replay](experiments/gemma-attention-c4/README.md)
isolates two differences on dense31's actual first-local inputs: native
segmented vector attention differs from MMA, and segmented MMA differs from
four-stream MMA. Native four-stream MMA matches the unchanged original
backend byte-for-byte across all 32,768 attention values, with its original
launch family and geometry observed separately. This establishes kernel
fidelity on these inputs, not the full-logit cause or a selected model policy.
Gemma26's D256/GQA2 local attention is the first backward-transfer candidate;
its different head counts and stream geometry require measured controls.
Audit other models' actual dispatch and reduction shapes before transfer.

The [packed C4 full-head screen](experiments/gemma-packed-attention-c4/README.md)
then joins local and global attention streams in a benchmark-only dense31 graph.
All 128 complete heads match both fresh original bookends byte-for-byte;
the unchanged norm/ordinary-product control retains 15 positive-margin misses.
This closes the tested joint dispatch/stream geometry explanation, without
isolating local query precision from reduction geometry. Paid packing raises
latency 12.2774% above the reference mean. Avoiding those copies is the next
performance lead; no production policy is selected. Gemma26's independent
first transfer screen below fails. Other contexts, query shapes, assistants
and representative quality remain unqualified.

The [Gemma26 packed-attention transfer](experiments/gemma26-packed-attention-c4/README.md)
uses its actual 16-head/local-KV8/global-KV2 profile and unchanged routed
Q4_K/Q5_1/Q8_0 products. Complete heads and initialized states repeat exactly,
but 68/128 choices retain positive reference margins and latency rises 9.1881%.
The unchanged segmented control has 77 misses; candidate early-wave misses
increase, so fewer total misses do not qualify the transfer. Both optional
routing/reduction policies are off. The older layer-28 allocation eligibility
observation does not explain this result. No production policy is selected.

The [actual Gemma26 stock dispatch observation](experiments/gemma26-dispatch-observation/README.md)
preserves all 128 complete stock heads while logging routing/reduction gates.
Stock selects all 30 routing and scaled-reduction fusions in four-row decode;
each 64/65/66/67-row prefill refuses routing in layers 28 and 29 at the memory
gate, while scaled reduction stays fused. The packed native screen above
leaves both families off. These phase-specific observations identify another
recipe difference, not its complete numerical cause or a production policy.
Do not infer eligibility from the older 128-row observation, imitate incidental
aliases, or adopt a layer whitelist. Future compound tests must account for
the mixed prefill history. Routed products select MMVQ at decode and MMQ at
prefill for the actual Q4_K/Q5_1/Q8_0 weights.

The [packed Gemma26 compound screen](experiments/gemma26-compound-packed-c4/README.md)
adds the existing checked routing and reduction to that packed norm control.
Positive-margin disagreements fall from 68 to 2 of 128 heads, and 92 complete
heads become byte-exact. Paid latency remains 7.15% above the reference mean.
Native selects all 30 routing fusions during prefill, so the stock late-layer
memory refusals remain a recipe difference. The residual misses require a
common-input probe; neither a specific cause nor a production policy is selected.

The [actual-input scalar FFN replay](experiments/gemma-dense-ffn/README.md)
checks dense31's layer-zero Q4_K gate/up and Q6_K down products at width 5,376.
Observed original quantized GeGLU fusion, separate original products/GeGLU
and native primitives match all 21,504 activation and 5,376 down-output values
byte-for-byte. This input rejects that arithmetic-gap lead; it does not qualify
other FFN inputs, select fusion or explain the whole C1 gap. The short component
timing differences are within reference bookend movement. Standalone binders
must preserve the checked readable-tail marker for these padded Q4_K rows.

The private [ordinary C2 MMVQ preparation screen](experiments/gemma31-mmvq-shared-prep/README.md)
shares only original Q8_1 input preparation while preserving both original
TWO-column gate/up consumers and separate GeGLU/Q6_K down. Complete synthetic
chain bytes, changed-input poisoned capture and refusal controls pass; graph
nodes fall from 7 to 6. The short mean improves 1.0361% with overlapping arm ranges,
so no model benefit or production path is selected. The tested Q4_K gate/up
geometry occurs in 54 dense31 layers; the whole-chain down control is Q6_K only.
Gemma26's separate shared Q8_0 pair may transfer only
under independent proof; its routed merged gate/up already uses one product.

The [C1 state/phase diagnostic](experiments/gemma-state-phase-attribution/README.md)
records paid Clear 57.45 ms, state growth 162.18 ms and required planning 0.286 ms
with 160 plan hits/no misses; complete paid outputs/state match the fixed own
proof. Existing execution wall dominates this cycle but includes host gaps.
Nested counters are not summed or subtracted to identify a cause. This adds
only optional Clear accounting; it selects no residency policy, provider
instrumentation or production recipe.

The [solo checked-norm screen](experiments/gemma-dense31-c1-norm/README.md)
then matches all 32 dense31 full heads to both fresh C1/u128 original bookends
byte-for-byte, using ordinary products and both checked norm chains. Ordinary
control has nine strict differences, with its own noise unmeasured. Candidate
latency is 1.9202% higher, so the short math result selects no production policy
and supplies no broader state, context or performance qualification. The
unchanged reference uses its C-API full sliding-window cache default; this
short prefix never wraps. Other models need independent transfer controls.

The [8K ring-cache reference screen](experiments/gemma-swa-ring-h1/README.md)
then explicitly matches the original CLI/server sliding-window policy to
native's bounded cache, leaving native math unchanged. All 32 incoming-head
choices agree and the final complete head is byte-exact, while the prefill
head still differs. Native prefill/decode take 16.1957%/2.0504% more time.
Historical full-cache ratios do not establish representative ring-cache
speed or memory parity. Match effective cache topology, capacity and read
policy in other families' comparisons. No policy is selected.

The independent [Gemma26 ring-cache transfer](experiments/gemma26-swa-ring-transfer/README.md)
uses its actual 1,024-row compound policy and 2,048-cell local ring. All 32
incoming-head choices agree, but both retained complete heads still differ;
dense31's byte-exact final head did not transfer. Native prefill/decode take
57.6433%/0.4880% more time. Native repeats and the bookend preserve exact own
initialized state. The remaining full-head and prefill-speed gaps need their
own diagnosis; this screen selects no policy or full quality/performance pass.

The [matched Gemma26 prefill profile](experiments/gemma26-prefill-profile/README.md)
retains the earlier complete heads/choices and initialized native state.
Instrumented GPU activity unions are close (2.469 s native, 2.364 s stock),
while wall time outside recorded GPU activity is 1.361 s versus 0.085 s.
Extra head-shaped kernels account for about 26 ms; VMM API bodies total about
49 ms. Neither establishes critical-path cost or explains the residual interval.
CPU and wait attribution must precede changes to planning, staging or residency;
no optimization or cross-family transfer is selected from this profile.

The [coarse Gemma26 diagnosis](experiments/gemma26-prefill-coarse/README.md)
measures about 1.093 s of charged caller CPU in the ordered first/second
graph-plan passes, with no recorded GPU overlap and exact prior head/state
fidelity. The [call-local root/read index](experiments/gemma-plan-index/README.md) now
removes repeated whole-graph reader scans while retaining both passes, SamePlan,
primitive fallback, malformed-view, keep/readability and post-placement guards.
Gemma26 prefill is 27.3% faster than its retained baseline; matched Gemma26/31
initial prefill gaps were 15.10%/13.83%. Both preserve exact prior native heads/state.
Qwen/DeepSeek planner regressions pass; unchanged primitive policies skip the
index. Full quality/performance qualification remains open; no CPU stack or
matcher-specific attribution is claimed.

The [exact source-use extension](experiments/gemma-use-index/README.md) also
removes repeated full-graph edge counts from generic fusion gates. It preserves
exact pointer, duplicate/self-edge, local-subgraph and standalone semantics.
Fresh Gemma26/31 prefill improves 2.80%/2.31% against unchanged controls; remaining
reference gaps are 12.38%/11.40%. Prior-family planner controls pass; no kernel
math, selected policy or full qualification changes.

The [cold/retained-plan diagnostic](experiments/gemma-retained-plan/README.md)
verifies all 8/32 Gemma26/31 prefill cache hits with capture disabled and identical
state reset. Full cold planning costs 126/526 ms; state growth costs 64/164 ms.
Retained prefill improves 7.12%/4.77% in one pair, while execution also changes.
Planning is material but does not explain the whole remaining gap. Existing
plan retention helps repeated shapes; no new production reuse mechanism or
competitive batching/quality pass is established. Its intermediate-head lead
was addressed by the state-only path below, which preserves final KV writes
while pruning downstream work, rather than only disabling the head.

The [plain RMSNorm/Mul screen](experiments/gemma-normmul-screen/README.md)
selects 121 existing fusions on Gemma31 while preserving exact native heads,
state and choices. Two candidate runs show no resolved end-to-end gain against
the fresh off control; the benchmark flag defaults off and production keeps
the selector unselected. No Gemma26 transfer or broader ladder was run.

The [current Gemma31 timeline](experiments/gemma31-current-timeline/README.md)
measures 592 ms in 32 internal GPU-idle gaps over 10 ms and 145 ms of extra
vocabulary projections. Product and attention duration sums are close to stock.
Native also executes 3,872 extra standalone MUL kernels, while final-block FFN
row shapes differ because native narrows earlier. Those differences prevent
an equal-work kernel-parity claim; gaps alone do not identify caller CPU work.
This strengthens the state-only prefill lead and motivates further planning
work. It does not override the unresolved plain-norm screen or establish a
Gemma26 transfer result.

The [state-only prefill path](experiments/gemma-state-only-prefill/README.md)
omits unused final-layer query/attention/output/FFN/head work only from
non-final, non-scoring Gemma prompt chunks, preserving all KV stores. Both
approved Gemmas retain exact initialized state and continuation under ordinary
and optional policies, including captured scalar and unequal-row waves. The
measured all1024/both256 recipes improve 3.04%/2.42%; the 26B reference drift
prevents a resolved competitive gap. Qwen/DeepSeek retain the default full-head
hook: their MTP/features, hyper-connections and recurrent state need separate
dependency-cut qualification before this transfer. No batching or quality gate
is inferred from head omission.

The [bounded graph traversal](experiments/ggml-graph-order/README.md) replaces
quadratic visited-vector membership in all nine Qwen/DeepSeek/Gemma graph
factories with an arena-owned pointer table. DFS order, cycles, PARAM leaves,
capacity refusal and explicit scratch/retained-host charges remain checked.
Standalone callers keep the original overload. Exact Gemma26/31 head/state
controls pass; fresh state-only prefill improves 1.93%/0.99%, leaving
8.19%/7.54% reference latency gaps. Previous-family graph/plan controls pass;
no previous-family model speed or planning-only gain is claimed.

The [bounded Gemma lookahead](experiments/gemma-prefill-lookahead/README.md)
builds only the next structural CPU plan during current execution. Host funding
precedes submission; binding, coverage and cache insertion follow proven
completion. Optional refusal, an abandoned hint and inline execution retain
normal behavior. Same-binary state-only prefill improves 1.55%/2.36% on
Gemma26/31 with exact native heads/state. This transfers the overlap opportunity
from the earlier runners without changing future KV ownership. Previous-family
default prompt hooks ignore the hint; no additional Qwen/DeepSeek speed claim
is made. Scoring, features and final prompt heads retain their full paths.

[Gemma3's lookahead and graphs captured ahead](experiments/gemma3-execution/README.md#prefill-lookahead-and-graphs-captured-ahead-2026-10-07)
transfer that lookahead and add a capture policy for prefill whose read width
grows every 256 positions: with 128-row chunks each shape runs exactly twice,
so D-090's second-run capture never replays. A two-ahead hint lets the runner
capture a repeated shape on its first run and the next planned shape's graph
beside a replay (`GraphRuns::CaptureAhead`). Gemma3's trained-maximum first
traversal falls 9.40% (1.31% above stock) with exact heads. The replay gain is
a small-model effect: Gemma3's 128-row chunks take about 26–37 ms, so launch
gaps between eager kernels cost about 7% of device time. On Gemma31 (256-row
chunks, 8K state-only prefill, plans cached, same binary, temporary harness
switch) every chunk replayed takes 10.893/11.172 s against 10.926/11.029 s
eager, with identical heads: replay removes about 8 s of host submission per
prefill but the device is the bottleneck. Capture ahead is not adopted on Gemma31 from this neutral screen. The subsequent
[Gemma26 diagnostic prefill 8192/context 16384 transfer](experiments/gemma26-capture-ahead/README.md)
actually captures/replays six chunks but is also neutral (−0.0922% prefill,
inside −0.5348% off-bookend drift, n=2), with exact heads/choices/state.
Both keep ordinary capture off/one-future. The later
[retained-frontier extension](experiments/gemma26-feature-capture/README.md)
gives a bounded Gemma26 opt-in gain and exact assistant consumption; broader
context/cohort/default adoption and Gemma31 feature qualification remain open. The [Gemma2 transfer](experiments/prefill-transfer/README.md#gemma2-capture-and-joined-gemma-hints-2026-10-07) adopts lookahead/capture after a first-traversal −5.252% screen; the corrected warm +0.604% result is no warm gain. Joined Gemma2/Gemma3 prompts now carry checked hints; Gemma26/31 production joined admission remains open. Native Qwen3.8 and DeepSeek capture decode/verify shapes; GGUF Qwen has
plain decode graphs and no approved MTP drafter.

The remaining host-serial prefill costs are each about 0.5–1.6% of a prefill.
Timed on Spark A inside the same day's binaries (temporary timers, not
retained): `BindPlanned` costs 0.66 ms a plan on Gemma3 (337 ms over 514 plans,
about 1% of a 32 s trained-maximum traversal; scratch sizing 106 ms, registry
build 121 ms, descriptor checks 86 ms) and 1.5 ms a plan on Gemma31 (52 ms over
34 plans, about 0.5% of an 8K prefill), down from the earlier 175 ms after the
per-bind wrapper cache. State growth costs about 1.3–1.6% of a cold prefill on
both (Gemma3 0.44 s over 1,396 new extents; Gemma31 0.15–0.18 s over 960),
mostly in acquiring each new 2 MiB extent (0.15–0.3 ms each; on Gemma31 the VMM
create, map and access calls take about 150 µs of it, against about 90 µs in
D-033's idle microbenchmark); closure descriptions, rebuilds and holds take about 0.04 s (Gemma31) to 0.12 s (Gemma3). A
warm conversation reuses its cleared backing (Gemma31 state 0.03 s). The
[handle reserve and device zero-fill](experiments/vmm-batching/README.md#handle-reserve-and-device-zero-fill)
(D-033 amended; the node's, so every family's live state takes it) cut
Gemma3's cold growth from 0.46–0.48 to 0.29 s; batching and larger extents
were measured and not adopted. What remains runs before each chunk's
dispatch. The shared [next-chunk preparation](experiments/gemma-state-prepare-ahead/README.md)
now overlaps eligible fresh zero backing on Gemma2 and Gemma3: ordinary
128-row C2 prefill improves 4.126% / 2.617%, and combined paid work
2.905% / 1.941%, at configured context 8K / 4K with exact state and
completion-aware ownership. Other adapters, kept/sparse-file sources and
larger-context qualification remain open. On Gemma31 cold 8K
prefill, execution is 97.8% of wall time; its remaining prefill levers are on
the device.

The [plain norm adoption](experiments/gemma-state-only-norm-policy/README.md)
now selects existing checked RMSNorm/Mul by default for both approved Gemmas.
Ordinary off/on controls preserve complete heads, initialized state and choices;
new default scalar/unequal-wave continuation and capture controls pass. Research
state-only/lookahead comparisons favor fusion at both profiles, with noisy 31B
effect magnitude. This supersedes the earlier unresolved full-head screen for
default selection, while broader corpus quality and batching remain owed.
Other arithmetic experiment defaults remain off.

The [current post-lookahead accounting](experiments/gemma-current-phases/README.md)
finds 31/32 required plans cached and about 12 ms synchronous planning. Nested
binding costs about 175 ms across 32 insertions, versus 17 ms coverage and
5 ms insertion; state growth costs 162–185 ms. These nested elapsed spans
are not additive with the outer phases or evidence of active GPU arithmetic.
Attention occupancy queries and execution-plan identity construction remain
unmeasured binding subcomponents; no new optimization is selected here.

The [per-bind wrapper cache](experiments/gemma-binding-wrapper-cache/README.md)
removes repeated declaration validation within the shared GGML executor. Keys
are immutable resolved registry pointers, values are prior bound step indices;
every occurrence still validates current operands, arity and lanes. Temporary
metadata is bounded within the existing per-node binding allowance. Measured
Gemma31/26 binding falls 73.98%/69.29%, with exact heads/state and focused
late-failure, stale-identity and capture controls. Qwen/DeepSeek share this
executor change; their model speed is unmeasured here. Wall timing favors the
candidate but has material spread, and competitive/quality gates stay open.

The [grouped state diagnostic](experiments/gemma-state-preparation/README.md)
uses the existing LiveState-backed preparation API once for the known 8K prompt,
inside the paid timer. Later chunk calls still occur and find initialized cells.
Gemma31 state time falls 61.1245 ms / 33.45%, combining closure/acquire and
materialization grouping; execution spread prevents a wall-speed conclusion.
Exact heads/state/choices remain. This is a transferable state-path lead, not
an adopted policy: pressure, partial refusal and continuation lifetime need
qualification before earlier full-prompt backing is selected. The [26B transfer](experiments/gemma26-state-preparation/README.md)
reduces paid prefill by 20.375 ms / 0.822% and state preparation by 18.345 ms,
with exact heads/state/choices. Neither diagnostic establishes a fresh
competitive comparison or production adoption.

The [independent C4 attention owner-root proof](experiments/gemma-owner-root-attention/README.md)
reuses the pinned MMA tile/fixup arithmetic with eight checked K/V addresses,
keeping the packed kernel's grid and reduction partitions. All 32,768 real
D25631 outputs, fresh/restored controls and captured repeats match byte for byte.
The operator timer excludes packing, so it establishes no copy-removal gain.
The [first-global D512 proof](experiments/gemma-owner-root-global/README.md)
adds all 65,536 native-origin output values, fresh/restored controls and captured
repeats, preserving the original 96-block grid. The [closed C4 consumer](experiments/gemma-owner-root-c4/README.md)
uses a checked ten-source operation over the exact cache writers, removing only
K/V CONCAT while retaining Q/mask packing and original grid/partitions. Paid
latency falls 8.93%; all 128 heads/four initialized states match packed repeats.
Plain-norm-on remains 2.10% slower than fresh original bookends with all 128 heads
byte-exact. The [Gemma26 backward transfer](experiments/gemma26-owner-root-c4/README.md)
uses 30 layers / 16 query heads at context/read 256, preserving measured local
48-block and global 64-block geometry. K/V copy removal lowers paid latency
7.13%, with all 128 native heads/four states unchanged; the fresh stock gap is
0.265%, but two positive-margin choices still fail strict quality. Other read
widths/window crossings and assistant transfer need actual controls. The
[variable-width native owner option](experiments/gemma-owner-variable/README.md)
now defaults off and supports checked C4/query1/real-parent spans through 16384
read cells, retaining original compiled grid/partitions and whole-graph fallback
for unequal widths or unsupported shapes. At 8K, eliminating K/V CONCAT lowers
paid C4 latency 53.95%/43.71% for 31B/26B with exact native heads/four states/choices.
Fresh reference timing is +2.31%/−5.59%, but strict quality fails 4/128 and 25/128
positive-margin choices. Native 128-row untimed prefill differs from stock 256/1024;
26B ring capacities also differ 1280/2048. This evidence does not qualify defaults,
wider cohorts, assistants or corpus quality.

The [current C4 phase split](experiments/gemma-owner-c4-phases/README.md)
records 32 plan hits, 24.74 ms of checks and 78.73 ms outside execution,
with exact native heads/state/choices. The latter includes 43.57 ms outside
all runner phases. Repeated immutable-weight placement scans are a lead;
this diagnostic establishes neither their share of the checks phase nor
active GPU time or a fresh competitive gap.

The [successful weight placement memo](experiments/weights-placement-memo/README.md)
reuses an immutable-weight check under the same scheduler lifetime and
source/pin epoch. Its original control kept mutable-state checks fresh; every
scheduler Call remains.
Current 31B C4 checks fall 23.50→2.92 ms and paid elapsed falls 0.77%, with exact
heads/state/choices and 17 focused lifetime/mutation controls. The shared caller
optimization applies to earlier runners, but their speed is not measured here.
Token/epoch saturation refuses caching; no persistent per-extent cache or math
policy changes. The full suite remains owner-deferred.

The [successful live-state memo](experiments/gemma-state-placement-memo/README.md)
extends that stamp to the existing Gemma/Qwen3.8/DeepSeek state checks, with
invalidation before mutable source/binding/growth/restore/clear/release changes,
including refusals. Only successful local source/pin validation is cached;
residency, leases and every scheduler Call remain independent. Nineteen focused
controls prove hits, invalidations, saturation and actual eviction/restore;
complete C8 heads/states/layouts/choices are exact for both Gemmas. The short
26B same-host factor falls 29.195 ms/1.7661%; 31B latency gain is unestablished
within spread. No other-family speed, phase or fresh-reference claim. Sixteen
inline bytes per state are included in pre-probe occupancy; the manual helper
funds its 192-byte maximum increment inside its existing metadata envelope.

The [bounded dense31 production bridge](experiments/gemma31-serving-bridge/README.md)
selects ordinary joined serving, both norm chains and eligible owner attention for
approved 31B artifacts with resolved context at most 8,192 and at most four slots.
Its uncalibrated prefill fallback is 256; smaller explicit overrides remain intact.
Gemma26 has its own [bounded recipe](experiments/gemma26-production/README.md);
larger configurations retain the prior scalar recipe and 128-row cap. Dense31's
current-pin C1/C4 8K continuations have zero predicted-ID differences and
128/129 and 512/516 byte-exact complete heads; the 1,024-row corpus has
complete head parity. Its original serving bridge measured cycles 3.15%/3.51%
slower than the reference; later [gap closing](experiments/gemma-gap-closing/README.md)
reduced those matched gaps to 0.73%/1.36%. The
[direct-step follow-up](experiments/decode-hot-path/README.md) compares recorded
reference cycles, not fresh bookends. Natural HTTP continuation, stop and departed-client peer
progress pass. These are bounded controls, not sustained performance, broad semantic
quality, assistant admission or long-context qualification.

The [immutable Gemma head capacity](experiments/gemma-head-capacity/README.md)
separates pinned publication from input capacity: serving uses owner slots,
manual teacher-forcing keeps its full-row default. Eighteen focused controls
cover both profiles and validate at least 124 MiB less pinned staging for cap4
versus max128. Input-row policy stays unchanged. Earlier Qwen/DeepSeek runners
already bound ordinary solo head storage and retain their existing output
envelopes; any further reduction needs separate feature, scoring and MTP
publication accounting rather than automatic transfer.

The [fresh input qualification](experiments/gemma-input-preparation/README.md)
independently checks both checkpoint tokenizers on twelve fixed prose slices
and four natural prompts. All supplied 1,024-token prefixes and complete chat
IDs agree with the public tokenizer; actual native/Jinja renders agree, with
one BOS each. The checkpoint-specific manifests bind the inputs even though
their carrier bytes match. Corpus scoring and cohort frontier targets remain
separate: 1,023 within-history transitions, no target beyond position 1,023.
This reusable input harness changes no arithmetic policy or quality allowance
and establishes no model quality, assistant or batching gate.

The [current corpus screen](experiments/gemma-current-quality/README.md)
checks the actually measured solo research policies with plain norm fusion:
31B both256 matches all 1,024 complete fresh ring-reference heads byte for byte;
26B all1024 has nine positive reference-margin choice differences and only
15 exact heads, failing strict quality. Its +0.0528% relative PPL change does not
waive that gate. Each model freezes complete same-policy own repeats before
stock. These new shapes use no inherited 128-row allowance and do not qualify
frontier-only 8K work, whole contexts or optimized batching.

The [current 1,024-row Gemma26 dispatch observation](experiments/gemma-current-dispatch/README.md)
reuses an existing stock-policy controller without changing floating math.
All 1,024 complete heads match the frozen reference. Actual stock routing is
selected in layers 0–27 and 29, versus native's 30 layers; norm and reduction
counts match. The logger gives no layer-28 refusal reason. This is a concrete
recipe difference to isolate, without attributing the nine failed quality choices
or selecting a production layer policy.

The [Gemma26 routing keep factor](experiments/gemma-keep28-routing/README.md)
resolves the fixed 1,024-row corpus difference: retaining only layer 28's
routing probabilities makes all complete heads byte-identical to stock.
This establishes the routing-policy cause of the earlier nine disagreements
for that recipe. The diagnostic does not select a production layer whitelist;
the [actual refusal observation](experiments/gemma26-routing-gate/README.md)
identifies 32,768 bytes of weights/logits overlap at 1,024 rows. The original
memory gate refuses that allocation, while all structure/shape gates pass.
A general native policy still requires qualification; no static layer rule follows.

The [opt-in owner cohorts](experiments/gemma-owner-cohorts/README.md) preserve
real cache roots while matching the whole-eight stream-K partition for eligible
C8 waves. Dense31's 256 paid heads become byte-exact; 26B passes its unchanged
prior margin/conditional-score gates. The checked parent-storage bound is now
1 GiB while executed operands remain 64 MiB and reads at most 16K, admitting
short reads with configured 262K backing. Packed attention keeps its previous
limits. General serving selection, C12, depth and other family transfers remain
unqualified; no shader arithmetic or model default changes follow.

The [ordinary whole-C12 factor](experiments/gemma-c12-single-wave/README.md)
uses one twelve-column product group and three real-root attention quads,
matching whole-twelve stream-K partitions when divisible and otherwise retaining
four-owner geometry. Invariant product waves retain their eight-row limit.
Dense31 matches all 384 paid stock heads; 26B passes its unchanged prior bound
and conditional-score gates with three strict differences. Both own repeats
retain full initialized states and finite heads. Short before/after means fall
30.98%/28.03%, with landed memo/parent-validation source changes and timing
spread disclosed. Original 8+4 failures and broader gates remain open; owner and
joining defaults stay off. Other families need their own product/attention rules.

The [fresh fixed-capacity schedule control](experiments/gemma-fresh-quality-validation/README.md)
keeps Gemma26 maximum rows 1,024 and F16 capacities 2,048/4,096 identical while
changing only supported host chunk schedules. History 13 freezes genuine
operational p99 margin movement 9.5026, with 209 differing native choices;
exact own repeats remain a separate zero requirement. Independent history 14
has 17 strict disagreements, none outside that unchanged bound, and +0.1970%
PPL. The declared gates pass while strict zero-difference fails. This manual
control adopts no arithmetic policy, layer whitelist or runtime default and
supplies no allowance for batching or other histories.

The [fresh current reference bookends](experiments/gemma-current-reference/README.md)
measure the accumulated solo recipe: stable 26B latency gaps are 2.43% prefill
and 0.92% decode. Native 31B prefill is stable while stock moves 1.3355 s;
native is 2.08% slower than the closing stock arm, so no parity or gain follows
from the reference mean. Native execution spans fit within reference whole
prefill times; remaining state/host spans are a lead, not proof of a particular
allocation subcallee or GPU arithmetic cost. Complete retained native
heads/state/choices stay exact. Corpus and C4 gates remain independent.

Gemma 4's [foundation transfer checklist](gemma4.md#required-execution-and-optimization-qualification)
maps these selected techniques to its actual GGUF operand contracts and
independent request segments. It records the checked Q5_1 primitive controls
and GELU/GeGLU primitive controls, including the explicit quantized writer.
Model selection and model-execution gaps remain; solo/batched execution
qualification remains owed before either checkpoint is supported.

Gemma's graph-owned causal/ring mask producer replaces mandatory
host O(rows × context) mask construction/staging with fresh I32 positions.
One global/local mask pair per independent segment is reused across layers;
all query/cell padding is initialized to negative infinity. The funded host
reference path remains available, and source checks still authenticate tokens,
positions and cache indices. [Bounded mask controls](experiments/gemma-device-masks/README.md)
compare complete paid layers and captured execution. This transfer closes a
primitive/input staging gap, not whole-model serving or batching qualification.
Gemma3 now adopts this producer in ordinary bounded serving after
[full-buffer and model controls](experiments/gemma3-execution/README.md#graph-owned-gpu-masks-2026-10-07),
including actual ring capacity 1280/window1024, nonzero segment offsets,
128-row chunks and the 131K endpoint. All 65 frozen model heads remain exact;
one native first-traversal bookend reduces prefill by 18.66%. The host-reference
path retains the earlier exact global-mask reductions, eligible for Gemma2
and Gemma4 reference fallback. Device outputs and their graph lifetimes remain
funded; smaller host staging is not an overall-memory reduction claim. The
internal whole-C12/device-mask combination remains unqualified.

Gemma's explicit default-off per-segment RoPE/cache-store policy transfers the
existing checked factor-aware fused launcher without enabling generic fusion.
Joined learned K normalization, Q rotation and global raw-K-as-V remain intact.
Complete zero-offset flattening views make each independent store eligible;
unsupported geometry and diagnostic keeps retain the ordinary producer.
Current activation placement still funds rotated intermediate storage, so the
transfer saves writes/launches rather than claiming physical memory elision.
[Actual-width complete-layer and cache controls](experiments/gemma-rope-store/README.md)
show byte agreement and no decisive paid solo/four-segment gain. This is
conditional primitive availability; whole-model adoption and optimized-batch
performance qualification remain separate.

## Rejected kernels: pieces worth retaining

Gemma26's [normalized scaled expert combine](experiments/gemma26-normalized-combine/README.md)
was rejected on Spark B (2026-10-18): actual width 2,816/top8, rows 1–4,
complete incumbent dense-normalization cost included, zero scratch in both
paths. Candidate means were 0.097–2.213% slower than the incumbent bookend
means, with no cell meeting the preregistered 5% benefit screen. Independent
FP64, changed-capture, guard/refusal and original row-3 VecQ/GeGLU controls
passed. The unselected candidate source was removed; no serving adoption,
numerical grant or broader MoE verdict follows.

Gemma's [grouped independent cache-write experiment](experiments/gemma-grouped-cache-writes/README.md)
was rejected without adopting its source or defaults. Both six-control proofs
retain four original outputs/dependencies and exact full padded destinations;
31B C12 original/fast-divider means increased 7.18%/3.22% with complete native
heads/state/choices exact. Timing movement prevents a divider-cause claim.
Compiled kernels have zero local/stack memory and direct parameter loads,
rejecting the per-thread argument-copy hypothesis. Zero extra scratch does not
establish unchanged peak; delayed activation lifetimes and untimed prefill
matching cost remain caveats. Qwen/DeepSeek views, formats, consumer ordering
and lane tags exclude a claimed current quartet transfer. No 26B model transfer
or new reference/quality allowance was introduced.

A rejection applies to its tested shape, precision and surrounding work.
An isolated component remains a candidate until measured with a compatible
consumer. Raw prototypes and traces stay in external scratch; durable
aggregate results and upstream source identities belong in the linked reports.

| Whole implementation or choice | Why it was not adopted | Piece that may transfer | Required next proof |
| --- | --- | --- | --- |
| Qwen four-request GDN recurrence in native waves | The exact captured operator gained 26.51% against four serial launches, but the integrated lane-enabled verify is neutral: 107.399 ms versus 107.228 / 107.018 ms disabled bookends | Unchanged F32 recurrence body, bounded by-value per-slot records and independent state/output checks; full target-row/state authentication with capture/replay | A different shape or schedule needs its own paid model gain. Fewer launches alone do not justify adoption; HTTP, swap and memory gates were not run. [Integration screen](experiments/qwen38-gdn-cohort/README.md#native-wave-integration-screen--2026-10-04) |
| DeepSeek routed expert lists prepared once per product | Representative C4 DSpark median falls 0.544% while controls move −0.984%; no stable gain or adoption | Same first owner and pair order, charged stream scratch, original sums, complete solo/wave and discard/departure controls | Keep the inline ballot scan. This does not reject a shared graph node amortized across adjacent products or other schedules. [List screen](experiments/deepseek-expert-worklists/README.md) |
| DeepSeek wide IQ2_XXS gate/up with multi-token passes | Four-token and two-token passes raise representative C4 DSpark wave median latency by 0.512% / 1.400% versus their bookend means; neither is selected | Exact shared sign/grid/scale decoding, unchanged R2/W4 warp-row reduction and bounded token tails; existing scalar/wave, discard and departed-slot controls | A different consumer or schedule needs a paid model gain. This does not reject routed-down or worklist factors. [Expert-pass screens](experiments/deepseek-expert-passes/README.md) |
| Qwen NVFP4 expert output-tile counts | Doubling gate/up/down output tiles from 4/8 to 8/16 raises representative C4 verify latency 1.501%; halving to 2/4 raises it 0.326%, so neither is selected | Exact per-output arithmetic, fixed routing and sharing cap; full verify-row/final-state checks with capture/replay | Retain 4/8. A different shape or layout needs its own model screen; this does not reject a separate worklist factor. [Tile screens](experiments/qwen38-expert-tiles/README.md) |
| Qwen grouped NVFP4 verify products | Earlier four-row test: 21.5–21.9 ms versus 18.7 ms; current 128K paired model test also neutral | Matching expert/row scheduling and leader selection; L2 already serves repeated weights | Isolate scheduling overhead or a new shape with demonstrably poor cache reuse. Do not repeat the same grouping as a new idea. [Qwen MTP](experiments/qwen38-mtp/README.md) |
| Qwen FP4/BF16 grouped chain in small verify | Existing chain loses19.0–19.2% on fixed3/curated128K; the actual Mia cooperative tile/stage pair loses33.3–33.6%. Prototypes removed | Existing FP4 preparation, BF16 product/GLU contracts, shape-bounded grouped schedules and common-input controls | Mia's static a1/a2 scaling and fused row-expansion/scatter still differ. A literal consumer piece needs charged preparation/product/combine costs, same-history quality and model gain; a tile name alone does not establish equivalence. [Grouped factor](experiments/qwen38-grouped-verify/README.md) |
| Literal FlashInfer static-a2 G2 consumer | Complete captured-input cold latency rises20.95–27.64%, warm28.77–29.27%; no model candidate | Bounded native operand capture, source-visible BF16/static-FP4 conversion, per-expert pre-BF16 alpha and actual CUDA scalar-bit proof | Preparation alone costs47.4µs versus the complete original151.96–160.48µs. This standalone factor does not reject the actual fused whole consumer or establish model quality loss. Initial private vLLM quantization and fused preparation/finalization remain separate pieces. [Literal G2 study](experiments/qwen38-fi-down-stage/README.md) |
| Actual FlashInfer complete routed consumer | Traced fused T4 pair is2.32% slower cold/effectively neutral warm; ordered is1.75%/1.73% slower, so no native port or model candidate | Existing-view first-product capture; authenticated ModelOpt row/SF permutations; actual private-quantizer and source/trace tactic proof; charged complete-chain graph controls | All24 native T4/T3 byte controls pass. Native/ordered/default graph outputs match12/12 each; fused12/12 vary from eager despite matching private operands and finite output. Traced atomic finalization also fails exact own repeat on23/24 inputs; ordered repeats pass but do not gain speed. Operator relative L2 is not model quality loss. These controls are reusable across packed-expert consumers when actual loader/scale contracts match. [Complete consumer](experiments/qwen38-fi-down-stage/README.md#complete-consumer-follow-up) |
| Qwen draft-head BF16 operand/output matching | RN plus original MMVF is neutral; cuBLAS F32 and actual BF16-output arms are about41% slower on12real rows per head | Completion-aware kept operands, original-logit byte checks, full-vector ranking/TV and charged widening controls | Captured dtypes alone do not reproduce Mia's MTP state or whole library path. No speculative acceptance batch follows a slower head; reuse identical operands for a new source-backed piece. [Draft input](experiments/qwen38-draft-input/README.md) |
| Qwen precomputed Q8 activations for multi-row verify experts | Current paired 128K model test neutral after 96 added preparation launches per verify; one-token products stayed inline | Exact per-16-value Q8 conversion outside the 2–8-token products; product register counts fall from 98/106 to 78/74 | A register reduction is not measured speed. Try the preparation only where a producer can fuse it or enough products reuse it; include transient scratch and the original quantization order. [Calibration](experiments/qwen38-mtp-speed/README.md) |
| Qwen NVFP4 expert rows/warps | Rows8/warps4 improves isolated overlapping down products by 11.4–11.5% in speed ratio, but adaptive128K prefix is neutral and curated loses about 0.8–0.9% | Six exact schedules, actual routed working-set rotation, packed512-expert controls and unchanged per-slot arithmetic/PDL | Lower registers alone did not win. Real3/4-row launches enter the attempted selector; it remains unadopted. [NVFP4 scheduling](experiments/qwen38-nvfp4-scheduling/README.md) |
| Qwen GLU-producer down-Q8 export | Complete pair gains only 2.4–2.9% in speed ratio with overlapping routes; disjoint latency rises 0.64–1.02%, so no production fusion or model trial | Exact per-16-value producer export without an extra launch; stored-F32/Q8-byte controls and complete-pair graph accounting | A different consumer needs its own complete-pair and model gain, plus explicit planned scratch and captured pool-reuse lifetime proof. Registers fall 106→98 for GLU and 98→78 for down, with one new barrier; those counts alone are not speed evidence. [Producer study](experiments/qwen38-nvfp4-scheduling/README.md#producer-fused-down-input-q8) |
| Qwen BF16 vector kernel for multi-row verify | Slower than cuBLAS at that shape and two tokens exceeded the existing speculation near-tie bound | Its one-row product/reduction remains adopted for plain decode | New multi-row shape must pass the original quality bound and win end to end; do not widen the bound to accept a kernel. [TensorFold techniques](experiments/tensorfold-techniques/README.md) |
| Qwen cuBLASLt small-column products | HC products were neutral; router conversion plus Lt was slower; full-head gain was 1.3–1.6%, about 0.1–0.2% of verify | Bounded candidate search, original F32-to-BF16 rounding, full working-set rotation and actual F32/BF16 output contracts | A new product shape needs its own isolated and model gain. Direct BF16-weight/F32-input Lt was unsupported on the measured head/router shapes by the pinned library. Production stays unchanged. [Qwen tuning](experiments/qwen38-gemm-tuning/README.md) |
| MXFP8 vector input columns loaded one at a time | Lower registers did not produce the best small-output timing | Changed input/decoded-weight liveness without new quantization, scratch or launches | At columns 4 / rows 1 / warps 8, registers fall from 91 to 56, but the measured production transfer retains the original load order. A new consumer needs isolated and model evidence. [MXFP8 scheduling](experiments/qwen38-mxfp8-scheduling/README.md) |
| Qwen twelve-column QKV MXFP8 CTA size | Representative C4 verify latency −0.116% while controls move −2.417%; keep 16 warps | Existing staged two-row kernel, unchanged per-lane FMA/scale/XOR sums and PDL, actual twelve-column dispatch proof | The GB10 K2560/N10240 16→8-warps factor is inconclusive and rejected. Complete operand outputs, wave target rows/tokens and initialized states remain exact. This does not reject other shapes or tensor-core crossover. [Twelve-column screen](experiments/qwen38-mxfp8-twelve/README.md) |
| Qwen wave read alignment 1024 | Fixed-history C4 verify latency −0.851% with exact full verify rows/token histories; HTTP apparent rate +6.845% versus controls’ −14.693% wall movement; keep 2048 | Existing bounded cache/indexer padding, literal-history/geometry metadata and resolved/registered setting proof | The small phase benefit does not establish serving benefit. HTTP text differs between controls; this rung crosses no alignment boundary, and no cross-alignment logical-state/swap quality claim follows. [Read-alignment screen](experiments/qwen38-wave-read-align/README.md) |
| Qwen paired shared-expert MXFP8 plus SwiGLU | Complete C12/K2560/N640 operator latency −28.64%, but representative C4 verify latency +0.091% with controls moving −0.447%; no adoption | Exact independent lane sums/reductions, pinned fast unary epilogue, complete operator byte controls and bounded post-join fusion with both input concat trees paid | Keep the original chain. All native wave histories/full rows/initialized states match; the isolated gain does not establish a model or serving gain. Device/contract expansion was not qualified. [Paired shared-expert screen](experiments/qwen38-shared-mxfp8/README.md) |
| MXFP8 tensor-core crossover | All 24 three/four/five-column products and the C4 twelve-column K2560/N10240 shape are slower after charging F32 quantization, scale swizzle and GEMM; twelve columns +1.493% latency | Existing quantize/swizzle/GEMM wrappers, passing padded/tail controls and generated working sets larger than L2 | Measure pieces separately before attributing the slowdown. A new consumer must include every conversion/storage cost and pass original quality gates; the input rounding differs. Global threshold unchanged. [Depth and crossover](experiments/qwen38-depth-crossover/README.md) |
| Paired-prefix adaptive-depth estimator | Prefix 128K regresses 3.75–4.23%; curated gains only 0.62–1.76% | Shared recent-prefix prediction; independent policy traces and measured phase costs | Different verify widths need not give exact counterfactual rewards. A new estimator must win on both measured heads and preserve deterministic checkpoint choices. Prototype removed; telemetry retained. [Depth and crossover](experiments/qwen38-depth-crossover/README.md) |
| Confidence window that only shortens verify | No model gain; every draft pass has already run | Candidate confidence and deterministic stopping criterion | Avoid subsequent draft work itself. Compare against the unchanged whole-prefix draft and check state, repeats, swaps and rejection. |
| Incremental confidence stopping after at least two drafts | Actual early stopping remained neutral at 128K: prefix 45.00 and curated 45.56 tok/s versus fixed-depth-four controls 45.61 and 45.76 | Bounded continuation graphs and explicit draft-state catch-up | Short forced-rejection control passed; direct parity with the monolithic draft was not established. Any new consumer needs that proof plus a measured gain. Prototype removed. [Calibration](experiments/qwen38-mtp-speed/README.md) |
| ds4 direct-to-residual products | Different SoA weight layout and earlier route-weight multiplication around input quantization; not a drop-in raw GGUF product | Compact expert-major scheduling, paired gate/up preparation, fused activation, integer-dot/correction techniques | Keep raw artifact strides and current route weighting. Measure each piece before considering a layout change or extra weight replica. [ds4 study](experiments/ds4-study/README.md) |
| Current native compact IQ2 pair plus original suffix | Captured 4,096-row layer: 0.865911× Direct / 0.920092× Materialized resident speed; no full-model candidate | Full data-only aligned/raw inverse, complete original-map and suffix calibration, paid native-map adapter, full output/FP64 controls and actual compiler/static-link proof | Gate/up maximum errors are 1.19e−6 / 1.43e−6; D2S6 changes amplify summed maximum error to 0.001705 with NMSE 8.12e−9. Full D4 capture excludes activation preparation as the arithmetic cause; the matched standalone consumer is 0.880357× original rate, while native J64 also regresses. Remaining loader/launch/arithmetic factors need separate controls. Preparation and duplicate mapping remain paid in this compound arm. Operator errors establish no model-quality gate. [Captured IQ2 study](experiments/ds4-native-iq2/README.md), [prepared factor](experiments/ds4-native-iq2-prepared/README.md), [standalone consumer](experiments/ds4-native-iq2-consumer/README.md) |
| Native IQ2 J64 instead of selected J128 | Same captured pair: 0.950775× J128 resident rate, all complete output bytes equal | Full-byte matched inputs, actual O3 defining-TU runtime attributes and explicit source-override proof | J64 reduces registers 254→244 and dynamic shared bytes 57,856→48,384 but raises live work items 358→533. Occupancy was not measured. Keep J128; resource counts alone do not choose a faster schedule. The benchmark bridge is external, uses a truthful unofficial override and changes no default. [J64 control](experiments/ds4-native-iq2-j64/README.md) |
| ds4 FP8 KV/FP4 indexer caches | Different transforms/storage; native M3 keeps its F16 state contract | Scheduling, gathered-cell bounds and attention tiling independent of compression | The ds4 F32-storage control retains FP8/FP4-rounded values; it is not an unrounded oracle. Quantization-aware-training transforms exist in the official model too. Establish same-quality evidence before choosing a default; a quality sacrifice needs per-alias opt-in. [Precision clarification](experiments/ds4-study/README.md#cold-context-results) |
| ds4 token-tile attention arithmetic | Default-off native benchmark HCA transfer, with original numerical helpers/core verbatim | Other compressed extents and shapes need separate qualification | Charged first-4K/2K latency is 7.056/3.557 ms versus ordinary 89.030/46.560 ms. Fresh 8K ABBAs gain 17.88%/15.76%, with identical 128 IDs and exact own repeats. Late real 2K chunks gain about 2.5× at 32K and 3.9× near 128K; strict selected-row FP64 controls pass. Selection admits GB10 T2048/raw2304 with 256/1,024 compressed cells and T4096/raw4352 with 256, off by default; since 2026-10-03 also any chunk of 64 rows or more whose ring holds rows + 256 cells ([partial chunks](experiments/ds4-prefill-stages/README.md#partial-chunks-and-other-quant-types)). Two original-GGUF 32K repeats still fail step 249: oracle margin 2.616249 versus fixed 0.947 nats. Mixed eligible 128K PPL passes at −0.1435%, without reversing the greedy failure. The original core does not eliminate the prior failure; operator accuracy is not model quality. With output-A it is now serving's default on every prefill chunk of 64 rows or more, plans keyed by shape with the position set each run, never captured; HCA alone stays off. Under the owner's tie-aware rule (2026-10-03) step 249 is a tie flip ([tie-aware re-scoring](experiments/ds4-output-prefix/README.md#tie-aware-re-scoring-and-partial-chunks)). [Literal HCA study](experiments/ds4-hca-tokentile/README.md) |
| Qwen two-query shared-KV QSA union | All six real-input 32K/near128K cases regress: 0.524–0.668× native speed warm, 0.548–0.641× displaced, charging preparation; prototype removed | Completion-aware native operand capture, full native/separate byte controls, fixed FP64 probes, current-operand graph checks, bounded integer union records and charged prep/cache controls | Native and separate controls are byte-exact; shared NMSE 2.82e−11–1.64e−10 and fixed rounded-query FP64 probes pass. Median overlap is 1,147–1,339, union 2,763–2,956 versus about 2,051 cells per query; added masked MMA work is an inference from the source, not profiler attribution. QSA already has F32 weighted-value accumulation. No model trial or decode/MTP gain is claimed. [Real-QSA transfer](experiments/qwen38-qsa-pair/README.md) |
| Wider sparse attention everywhere | Disjoint D512 synthetic case regressed; faithful-floor all-wide 32K fails one oracle row | Query-union construction and semantic tile policy | Count-based HCA uses ordinary MMA uniformly; CSA/window retain sharing. Both 32K/128K fresh controls and matched PPL pass without context/oracle-dependent selection. Experimental all-narrow compact-tail 128K also failed, so it is not evidence for a blanket rollback. |
| DeepSeek grouped multi-matrix launches | Existing decode study found no gain | Shared input staging or an eligible adjacent-product preparation | Isolate useful shared work; retain the measured per-product path until an end-to-end comparison supports another choice. [DeepSeek decode](experiments/dsv4-decode/README.md) |
| Image batched QKV/gate-up products | Pinned single products were as fast or faster: 4.40 ms versus 3 × 1.47 for QKV, 8.52 versus 2 × 4.12 for gate/up | Shape-specific product tuning and shared inputs | A different batch or layout needs its own measured algorithm and model result. [Image study](experiments/qwen-image-native/README.md) |
| Image third KV attention stage | 3.43 versus 3.49 ms isolated, but 32.56 versus 32.58 seconds for generation; neutral | Pipeline-stage tuning with matched shared-memory occupancy | The 96 KiB stage is a measured isolated gain, not an end-to-end adoption. A new consumer must account for its shared-memory and occupancy cost. [Image study](experiments/qwen-image-native/README.md) |
| Image prefix cache read in place, alone | Full generation did not move measurably | Stable prefix views became the base of the adopted query-norm fusion | A concrete useful piece of a neutral change; keep combined and isolated outcomes distinct. [Image study](experiments/qwen-image-native/README.md) |

## Measurement order

The compact ordinary-expert experiment is complete and its measured
DeepSeek selection is retained. Qwen's library-product sweep was neutral;
its measured small-output MXFP8 schedules give a modest incremental gain.
The complete small-row tensor-core crossover is slower on every measured
shape, and the paired-prefix depth estimator regresses the default prefix
head. Both remain unadopted; the existing kernels and deterministic policy
stay in production. Measure an inventory candidate that can materially
help the open M3 speed or maximum
memory gate. Small unmeasured leads remain named here instead of becoming
automatic model defaults or an unbounded benchmark queue.

For each candidate, record the current plan and the exact missing consumer,
the fragment being transferred, its precision/layout requirements, isolated
timing, whole-model timing and peak memory, correctness/rejection controls,
and the resulting selection policy. Update this inventory and its source
report when the outcome changes.

M3.5 applies the same comparison to its new EXL3 and legacy families.
The owner requires every new family and quantization to adopt the applicable
optimizations selected by the Qwen and DeepSeek paths and to support optimized
batching (2026-10-04). Each bring-up records which techniques apply, where
its plan selects them, any shape or format limits, and its solo and batched
correctness, speed and memory evidence. A supported status includes that
batching qualification; a serial bring-up is an intermediate control.
Use TensorFold, at the milestone's recorded upstream pin (refreshed at milestone entry and exit only; see
[reference comparisons](reference-comparisons.md)), wherever it supports a
family's single-Spark path in M3.5. M4's
[Kindling and TensorFold references](m4-references.md) add multi-node
techniques after their recipes and measured two-Spark behavior are
re-pinned; TensorFold applicability is rechecked at milestone boundaries. Their claimed
rankings are not local measurements.

### Finding a gap against the reference — method (2026-10-06)

The [Gemma31 gap closing](experiments/gemma-gap-closing/README.md) closed most
of a 3% whole-serving gap only after the work moved from whole cycles to
kernels, and every win came from a structural difference visible in a matched
trace. Apply the same order to any family with a same-format reference:

1. Whole cycles in fresh processes, run more than once. A third cycle
   separates steady state from first-time costs (graph capture, state
   growth) that land in a second "paid" cycle.
2. Each engine's own phase timers (prefill, decode). Do not subtract nested
   counters to invent a residual.
3. Back-to-back node-level traces of both engines (`nsys profile -t cuda
   --cuda-graph-trace=node`, then `nsys export --type sqlite`), compared with
   [`tools/nsys_steps.py`](../tools/nsys_steps.py). Traces taken hours apart
   differ by the GPU's clock state: identical kernels drifted 2–5%. To profile
   llama.cpp's helper, use a diagnostic copy without its LD_PRELOAD refusal,
   kept outside the repository.
4. Read the comparison in this order:
   - **Launch counts per key** (name, first template argument, grid). A
     reference with fewer launches of the same kernel is applying an
     upstream fusion we skip (Gemma's gate/up/GeGLU MMVQ). Check
     `ggml_cuda_try_fuse`'s patterns against the native plan for every family.
   - **Copies and memsets inside steps.** Graph copy nodes show in no kernel
     table. Joins built from `ggml_concat` are copies, and a view usually
     serves. They also leave idle holes, which the tool lists.
   - **Span and inter-step gap.** Host turnaround is the gap; the device's
     work is the span.
   - **Per-kernel time at equal counts.** Before blaming a kernel, check that
     the SASS is identical (`cuobjdump -sass -fun` against the reference's
     sm_121a cubin) and time it in isolation; context (lanes, L2) explains
     what neither does.
5. Expect less than the kernel-time sum when removing small launch-bound
   kernels. They overlap their neighbours: batching Gemma C4's 480 per-request
   K/V stores into 62 launches cut their kernel time from 1.8 to 0.34 ms per
   wave, but decode showed no consistent change. Copies that sat in idle
   holes paid off in full. Only a bookended A/B decides.
6. First-time and lifecycle costs count: freeing and re-materializing state,
   capture and instantiation, and plan building inside a paid request. Move
   them off the device's critical path, or reuse instead of rebuilding.

### Qwen expert-major group cap — 2026-10-04

The private NVFP4/MTP C4 reduction from eight to four matching slots is
neutral/slower: 106.947 ms versus 106.667 / 106.060 ms original verify
bookends, +0.549% against their mean. All per-slot tokens, full verify rows
and initialized final state hashes match. Keep the production cap eight;
this is no measured register/occupancy result. See the
[screen](experiments/qwen38-four-request-waves/README.md#smaller-expert-sharing-groups--2026-10-04).

### Humming qualification screen — 2026-10-31

A coarse D-085 qualification screen of vLLM's Humming `5b500b4` on GB10 (`sm_121a`, 48 SMs) screened three operator classes under cold-L2 working set rotation ([report](experiments/m35-humming-screen/README.md)):
- NVFP4 W4A4 grouped GEMM (Qwen3.8 prefill shapes): won by +6.2% to +8.3% over CUTLASS 79d, below the pre-registered $\ge 10.0\%$ threshold;
- MXFP4 expert products (DSpark decode/verify shapes): lost by 1.5x to 288x compared to native decode;
- W4A16 grouped decode: lost by 6x to 57x compared to `llmp.decode.grouped.nvfp4.scale_atoms`.

All passed CPU FP32 reference verification (0.0000e+00 error, 1.00000 cosine similarity on unit-scale normalized operands). Under D-085 and `docs/plan.md` line 1424, Humming is rejected and not integrated into `src/kernels/`.

### Stream-k MMQ tiles in column groups — 2026-11-05 (K1)

GGML's stream-k `mul_mat_q` visits output tiles with the column tile
fastest under each row tile, so one wave of blocks re-reads every Q8_1
activation tile from DRAM once a row tile's sweep exceeds about half the
L2 (the per-row cost rises between 3,072 and 4,096 rows at K = 5,120 on a
GB10). Patch 0014 decodes the same
index in column groups for dense products whose sweep exceeds half the L2:
groups of a third of the SM count in tiles (16 on a GB10, so at most 2,048
rows keep upstream's order exactly; batched products always do, and
expert products take one expert per group since G6b, below). A fixed 8 and an L2-sized group both lost to upstream's order on
Q6_K ffn_down (K = 17,408) at 1,024–4,096 rows; groups of 12–17 were flat
across shapes. Ten dense Q4_K / Q6_K / Q8_0 shapes take 0.85–0.95 of
upstream's time at 4,096 rows and 0.61–0.86 at 8,192, and none is slower
at any width. Qwen3.8-27B and Muse prefill at chunk 4,096 runs 8.7% and
9.8% faster (917 → 997 and 924 → 1,015 tok/s), at the 2,048-row rate;
8,192-row joined steps take 0.75 of the time; gpt-oss is neutral.
Splitting a wide step into 1,024-row launches recovers slightly less. The
rule was measured only on a GB10
([report](experiments/m35-k1-mmq-width/README.md)).

### MXFP8 activations into the E2M1 × E4M3 block-scaled MMA — 2026-11-06 (G6a)

GGML patch 0015's `GGML_PREC_F8`: MXFP4 weights' MMQ tile products pack
their activations to MXFP8 (E4M3, E8M0 per 32) for
`mma.sync.kind::mxf8f6f4.block_scale` E2M1 × E4M3. The MMA applies both
scales, so there is no INT8 widening and no per-32-value scale epilogue.
Adopted as MXFP4's default (D-130 amended).

- **MMA rate.** The atom runs at about the INT8 rate on a GB10: 226
  against 236 TFLOP/s, with W4A4's MXF4 at 452 (the committed probe).
- **Product time.** Against Q8_1 MMQ: 0.85 at 512 rows and 0.97–0.98 at
  4,096 (gpt-oss experts, DSv4 down, dense 0.90). FP4 is 0.70.
- **Model.** gpt-oss-120b GGUF prefill is +3.1% at 8K/32K, still
  −17%/−16% against FP4. Quality against the truth is within the
  registered 0.05 noise of Q8_1's (0.2096 against 0.2069, slightly worse).
- **Remaining gap.** The nsys trace (gate/up, 4,096 rows) puts the
  quantization at 0.51 against 0.39 ms and the tile kernel at 10.4 against
  7.2 ms. So the gap is the kernel's main loop: 256 values per load round
  against FP4's 512, twice the activation bytes and half the MMA rate, at
  246–255 registers (occupancy 1). Removing the scale epilogue bought 3%.
  The next lead is fewer load rounds per K: packed FP4 weights in shared
  memory unpacked after `ldmatrix`, K 512 per round, or cp.async double
  buffering.
- **NVFP4.** No atom takes E4M3 scales per 16 with 8-bit activations.
- [Report](experiments/m35-g6a-mxfp8-mma/README.md).

### Whole flash-attention tiles for one-stage kernels' causal chunks — 2026-11-20 (GLM-MX)

GGML's stream-K split ignores the mask scan, so a causal 4,096-row chunk takes its full rectangle's
time; upstream prefers whole tiles on a DGX Spark only for two-stage kernels. GLM-4.7-Flash MXFP4_MOE
(nsys, 8K): attention 2,158 ms against llama.cpp's 1,281 was the whole prefill gap; expert MMQ at
4,096 rows was already 0.37 of llama.cpp's 512-row total. Patch 0026 gives MLA's one-stage D576/512
at `ncols2 == 4` whole tiles when 4 rows >= cells: 8K prefill 1.275x, 32K 1.035x (disjoint) (3 runs an arm). Limits: on
`ncols2 == 1` (Mistral Small 4's expanded prefill) whole tiles measured 1.000x, so it keeps stream-K;
D512, D320/256 and D576 at `ncols2 == 16` are unmeasured and keep it; 32K stays 0.89x of llama.cpp
(MLA layout copies and small-K k_b/v_b products, not attention). MXFP4 k_b/v_b now decode to F16, so
GLM MXFP4's chunks reach the expanded bands (1.25-1.42x absorbed, re-measured with the patch)
([report](experiments/m35-glm-mx/README.md)).

### Expert MMQ products in one-expert column groups — 2026-11-06 (G6b)

GGML patch 0016 extends K1's column groups to expert (`ids`) products on
the stream-k path, every weight type. A group is one expert's column
tiles, so that expert's row tiles run together and share its activations
through L2. Each tile's arithmetic is unchanged.

- **Cause, measured** (Nsight Compute as root). Upstream's order made
  every row tile sweep every expert's activations. gpt-oss's gate/up
  kernel at 4,096 rows read 1,876 MB from DRAM for 564 MB of weights and
  53 MB of Q8_1 activations, with L2 hitting 40-52% against dense's 93%.
  Occupancy is 1 (254-255 registers), long scoreboard leads the stalls,
  and bank conflicts are 8-12% of shared wavefronts.
- **Product time.** 0.65-0.75 of main's at 4,096 rows on gpt-oss's two
  expert shapes, under Q8_1, MXFP8 and FP4. 0.73-0.83 on DSv4 down; 0.73
  and 0.77 on Gemma 4 26B's Q4_K gate and Q8_0 down. Every expert row at
  512-8,192 is 0.65-0.96; dense controls are unchanged.
- **Model.** gpt-oss-120b GGUF prefill +20.7% / +18.8% at 8K / 32K with
  the default MXFP8 (2,091 → 2,525, 1,888 → 2,243 tok/s). Q8_1 is
  +19.1% / +16.8% and FP4 +12.7% / +11.2%. The default is now −10.0% /
  −9.2% against FP4 on the same binary. Gate scores are unchanged
  (whole-tile launches give the same bits), and so is DeepSeek V4's
  passage.
- **Other models** (matched A/B on the final tree). DSv4 GGUF C1 prefill
  is −0.3%, and its C4 speculative decode +1.1% slower. Qwen3.8 GGUF C1
  prefill at chunk 1,024 is 1.7% faster. gpt-oss C12 decode is −1.1%,
  within noise, and its joined 12K-row prefill 11% faster.
  GLM-4.7-Flash's Q-gate passes at 512-row chunks. Split launches
  (below 90% wave efficiency) move split points, so their bits are not
  upstream's.
- **Loop pipeline: tried, not adopted.** `cp.async` double buffering of
  src1 and staged MXFP4 src0 did not help experts on upstream's order.
  On top of the grouping it gave another 0.80-0.99 for Q8_1 / MXFP8, but
  0.92-1.08 for FP4. It is the next lead for the remaining gap.
- [Report](experiments/m35-g6b-mmq-loop/README.md).

### owner_attention's two-owner prompt form against each owner's own attention — 2026-11-06 (J2)

The planner's `owner_attention` pattern has a prompt form (`src/planner/pattern.cc`, `OwnerPlan`)
for a joined prompt step of exactly two owners with equal rows and reads. It fuses both owners'
attention into `llmp.flash_attn.owner_roots.mma_common`. With three or more owners, or with
unequal reads, the step keeps each owner's own `ggml.flash_attn_ext.mma_gqa2` / `mma`.

**Measured on Gemma 4** (slice J2, `--debug-plans`, jobs `j2-diag-31` and `j2-diag3`; one binary,
two runs each). These are 2 × 1,024-ID waves with warm plans:

| Model | Prompts alone | Joined, prompt form | Joined, each owner's own |
| --- | --- | --- | --- |
| 31B (256-row chunks) | 2.60 s | 2.80 s (1.08) | 2.68 s (1.03) |
| 26B-A4B (1,024-row chunks) | 0.543 s | — | 0.519 s (0.955) |

For 26B-A4B there is no same-binary prompt-form number at this width. With the prompt form, the
earlier bench's two-prompt 1-token wall was 1.063 of alone.

The product choices were identical, so the loss is the fused attention. Gemma 4's envelope rules
now enable the opt-in `owner_solo_prompts`, which turns the form off.

**Lead, not measured elsewhere.** The prompt form applies wherever the components join prompt
chunks and the step has two owners of equal rows and reads:
- Gemma 2 and Gemma 3 (packed equal-row owner prefill, `equal_prefill`, and the chained owner
  masks);
- qwen35 and Clef wherever their attention layers match the pattern (J1c joins their chunks);
- any other mapping that admits joined prompts.

For each family, a same-binary A/B: the family's rule text with and without
`enable owner_solo_prompts`. If no switch is wanted, use LLMP_DIAGNOSTIC_TARGET_POLICY with the
paid startup tuple. Run 2 × L prompt waves (L at one and at several chunks) with
`docs/experiments/m35-j2-gemma4-joined/arms.py` and J1b's `prefill.py`. Then check the
`installed_plan` records of the 2-owner prefill plan for `owner_roots.mma_common` against
`mma_gqa2`. Where each owner's own attention wins, enable the option in that family's rule. Where
the form wins, record it. Either way, the form's kernel (`fattn_owner_common.h`) at prompt widths
is the thing to improve.

### Implicit-GEMM and polyphase 1-D convolutions — 2026-11-14 (P6a-1)

The Qwen3-TTS codec decoder ran 4.0–5.4x slower than upstream's cuDNN F32
forward. Its kernel split (nsys `cuda_gpu_kern_sum`, one `DecodeTimes` run on
spark): the gather transposed convolution (`llmp.conv_transpose_1d`, a thread
an output) 56.5%, the direct convolution on the 1x1 residual convolutions
(F ≤ 224, so `llmp.conv1d.direct`) 19.5%, the per-tap decomposition's adds and
products (`k_bin_bcast`, cuBLAS/CUTLASS SGEMM) about 15%, SnakeBeta's
elementwise chain the rest. Two implementations now coexist with those
(`media_ops.cu`, `capabilities.cc`, rules in `measured_ranks.h`):

- `llmp.conv1d.gemm`: an implicit GEMM, never forming im2col. A block a
  64-channel × 128-position output tile; each 16-wide reduction slice (the
  group's channels × taps) gathered into shared memory with the next one
  prefetched into registers; a thread a 4 × 8 micro-tile read as float4s;
  weights read in place in F32/F16/BF16; F32 FMA. Selected (priority 1)
  over the direct kernel when a group has ≥ 16 inputs and outputs, within
  the device's gate (`kConvGemmGates`, [DevThresh](experiments/m35-devthresh/README.md)):
  on the GB10 fields to 896 at any tile count (was two output tiles an
  SM); on sm_86 fields to 896 with 32 to 384 channels a group (cuBLAS's
  per-tap GEMMs win from field 1,792 on both); other devices keep the
  decomposition.
  Timed against the decomposition (media_ops_gpu_test's timing case, run
  `p6a1-gemm2` on spark): 0.17 (codec C96 K7, T 157,440), 0.19–0.53
  (Whisper, Kokoro, small dense), 0.87 (Whisper conv2), 0.99 (codec C768
  K7); with few tiles cuBLAS still wins (Kokoro text C512 K5 T 200, 16
  tiles: 2.31; the codec's pre-convolution, 72 tiles: 1.12), so the
  decomposition keeps those. Against the direct
  kernel: 0.03–0.8 wherever both accept.
- `llmp.conv_transpose_1d.gemm`: polyphase. Output t = q·s + f − p only
  receives the taps with k·d ≡ f (mod s), each from input q − (k·d − f)/s,
  so each phase f is one implicit GEMM over the group's inputs × that
  phase's taps (K/s of them for K = 2s) instead of a gather over every tap.
  The tap table rides in the kernel's parameters (K, s ≤ 64). Selected over
  the gather when a group has ≥ 16 inputs and outputs (the iSTFT's
  overlap-add, OC 1, and Kokoro's depthwise ones stay on the gather).

The direct kernel also keeps a group with < 16 outputs up to F 896
(`kConv1dDirectNarrowField`): the codec's final 96 → 1 K 7 convolution ran at
0.05 of the decomposition's time. Further leads: a smaller-tile variant (or
split-K) for few-tile shapes so cuBLAS's per-tap decomposition is no longer
needed there; the GEMM's weight loads are strided for the transposed form
([K, OC/g, IC] puts IC outermost), which an import relayout could fix; a
fused SnakeBeta (five elementwise passes today).

### Chunk-aware attention reads and the GQA-5 decode kernel — 2026-11-15 (F7a)

Llama 4 Scout's decode matched llama.cpp's through 6,144 positions, then fell to 12.7 tok/s at 8,192
against 17.7. Ordinary counters found the cause: per-token time grew five times faster per cell past
8,192. Two fixes landed in shared components.

- **Chunked rings read one chunk.** In a chunked-attention layer a position sees only its chunk. The
  ring (`StateTensorContract::chunked`) holds two chunks, so chunk c is contiguous from cell
  (c mod 2) * W. A segment within one chunk past the first reads only that chunk's positions, from
  its first cell at the step's read alignment (`model::ChunkReadOf`, `StepContext::ReadFirst`, an
  `attention.dense` plan-key fact, `model::ChunkReadClass` for D-092's exact verify).
  - Chunk 0 and rows that cross a chunk boundary read the step's cells as before.
  - Cost: about 1.05 GiB more state per long Scout conversation (16,384 cells instead of 8,704).
  - Consumers: every `chunked_attention` layer (Llama 4 today).
  - Not applicable to sliding windows: their live window wraps the ring, so it is not contiguous.
- **The vector decode kernel past 8,192 cells for GQA ratios that are not multiples of 8**
  (`PrefersVectorDecode128`). Upstream switches to an 8-head grouped tensor-core tile. Ours forms
  only at multiples of 8, so a ratio of 5 got the group-one tile, which reads every cell once per
  head. An 8-head tile padded for ratios like 5, as upstream builds it, is an unmeasured lead.
- **Result:** Scout 8K/32K decode is 20.0/18.0 tok/s against llama.cpp's 17.6/16.2. The two fixes
  were measured together. [Report](experiments/m35-f7-llama4-scout/README.md#3b-decode-at-depth-chunk-aware-reads-and-the-vector-decode-rule).

### Affine decode products' input prepared once a product — 2026-11-15 (F11-2d)

F11-2b's tensor-core affine vector kernel prepared its input (the per-row F16 prescale and the
F16/BF16 parts) in every block, so input work grew with rows x blocks (896 blocks for Llama 3.3
70B's gate/up GLU) while the weight bytes did not. Llama's products are now nearly flat from 1 to 4
rows on the GB10.

- **One preparation a product.** `AffinePrepareKernel` writes each row's prescale, its F16 parts
  in fragment order and (MLX) each group's input sum to the call's scratch; the product kernel
  copies each stage's share into a 2-stage `cp.async` ring beside the codes, or reads it from L2
  where the ring would lower residency. The bits equal each block's own preparation. It is a
  speed-only feature: `AffinePreparedRule` (per device, groups, offset form, kind and rows) runs it
  only where the 3-pass sweep showed it winning (GB10 AWQ down_proj at 4 rows 699 to 609 us, v_proj
  43 to 31); elsewhere each block prepares its own.
- **F16 tiles for BF16 models too.** Codes minus the zero point are exact in F16, and the exact
  power-of-two prescale keeps two F16 parts within 2^-22 of the F32 input: two thirds of BF16's
  columns, so 4 rows fit one n-tile.
- **Act-order two-input GLUs on tiles from 2 rows** (GB10 at 4 rows 2,559 to 1,106 us).
- **Result:** Llama 3.3 70B C4 decode 19.16 to 20.07 tok/s (AWQ), 11.90 to 19.63 (GPTQ); C1/C2
  within D-085 of vLLM, C4 0.87 to 0.88 of it. What remains at C4 is outside the products:
  decode attention runs one launch per row (+9.2 ms a step at C4 with its combine and stores) and
  the host's step gap grows 3.3 ms. [Report](experiments/m35-f11-2d/README.md).

### Owner-scoped numerical grants at any slot count — 2026-11-20 (ORN-DEC)

Ornith NVFP4's 12-slot C1 decode ran 15% under the 1-slot one (70.3 against 83.0 tok/s, prefill 1.85x
slower), Q4_K_M not at all. Counter: the startup's `max_missing_numerical_qualifications`, 0 at one slot,
40 at twelve. `AdmittedNumerics` dropped an owner-scoped evidence record (four owners' 4,096-row chunks)
whole when the server had more slots, so every step lost the `moe_experts` fusion (`llmp.moe.gemv` at
decode, the grouped CUTLASS GEMM in prefill; nsys: 3.0 against 5.7 ms of routed experts a step) and the
other ModelOpt grants. Such a record now grants its measured rows (`rows_per_owner x min(slots, owners)`)
at any slot count; its changes are row-local.

- **Result (spark, 3 rounds, disjoint ranges):** NVFP4 C1/C2/C4 1.185x/1.236x/1.302x (81.7/122.1/167.4
  tok/s, 1.05x/1.04x/0.94x of vLLM v0.33.0); 8K decode/prefill and Q4_K_M within old's spread; 12-slot
  solo outputs equal to 1-slot ones (old: all four differed). [Report](experiments/m35-orn-dec/README.md).
- **Lesson:** a slot-count-dependent speed gap on one format is a numerics-admission question first; read
  the startup plan report's qualification counts before profiling.

### NVFP4 dp4a decode products over int8 and FP4 activations — 2026-11-19 (XM8c, built, not selected)

The XM8 census found NVFP4 decode products at 2-8 rows paying F32 activation loads and FMAs per row.
`nvfp4_w4a8.cu` expands E2M1 codes to int8 2 x value (three `__byte_perm`) and runs four `__dp4a` a
16-value block against int8 activations (per-block scale max |x| / 127), a warp to four output rows,
GLU form over one quantized input, staged scale atoms (a block takes its 128-byte line of every atom).
`nvfp4_w4a8_fp4.cu` takes the declared-W4A4 FP4 input instead (the GEMM's `QuantizeDenseRows`
arithmetic, exact to the declared quantization).

- **Operator (cold weights, relative RMS <= 0.006):** split 1.3-3.1x from 2 rows; atoms at parity at
  1-2 rows and 1.2-4x from 5 rows (the row time stays about the one-row time). The FP4 input loses on
  atoms at 1-3 rows (quantization 5-27 us; a float4 row amax did not move it) and wins on split
  from 3 rows.
- **Why nothing ships:** every served NVFP4 checkpoint is declared W4A4 on scale atoms, where the
  declared GEMM takes rows from 4 (N >= 5120) and the verify-plan form needs `exact_verify`
  (Gemma GGUF only). Qwen3.8 27B speculative C1 with MTP: 21.43-21.98 tok/s on main, 21.28-22.12 with
  int8, 21.37-21.88 with the FP4 input, 21.33-21.88 at the tree's default: no cell moves. The depth
  truth gate at chunk 8 is bit-identical with the mode on (it never acted), so no setting selects the
  lossy int8 products (the per-alias key was withdrawn); `product declared_fp4_decode` stays off.
- **For a later slice:** weight-only (split) NVFP4 checkpoints would take these kernels; they need a
  served checkpoint and a truth gate. [Report](experiments/m35-xm8c/README.md).

### Affine decode products at 5-8 rows: 32-row tiles, per-row prepared table — 2026-11-19 (XM8b)

The XM8 census put Llama 3.3 70B's down_proj (K 28672) at 128-136 GB/s at 5-8 rows against 217 at
4. Past 4 rows (over 8 input columns) the prepared input's ring no longer fits beside the codes
at two blocks an SM, and a row-block's input (0.6-0.9 MB) does not stay in L1, so every warp
re-reads it from L2. The cost is input-side: a forced second n-tile with one input part ran as
fast as one part.

- **32 output rows a warp** (`kMt`; two m-tiles share each input fragment, one block an SM):
  exact, 588-609 us against 766-990 (AWQ) at 5-8 rows. `AffineWideRule` uses it on GB10 for plain
  groups 1 and 2 at K >= 28672; it loses on GLUs, MLX g32, and K <= 17408 (within 1.05x or slower).
  The 32-row form uses the 16-row form's split-K and cluster (row invariance, D-092; a form that
  would pick others, or cannot hold them, runs 16 rows); plain products only.
- **Prepared-input table measured at every row 1-8 on GB10** instead of the larger of the
  neighbouring rows' thresholds, for the groups-1 forms (the end-to-end A/B covered up to 8 slots);
  MLX's forms, sm_86 (no end-to-end A/B there) and rows 9-15 keep their previous values (the
  re-measured MLX ones lost 0.5% at C4/C8 on Qwen3.8 Flash Next).
- **Result:** Llama 3.3 70B AWQ/GPTQ C8 decode 1.138x/1.139x, C1-C4 equal, greedy tokens identical;
  Qwen3.8 Flash Next MLX C1-C8 0.989/1.002/0.999/1.000 (overlapping ranges, 3 pairs). Not built: one F16 input part (213-217 GB/s
  on down at 5-8 rows, a numerics change). [Report](experiments/m35-xm8b/README.md).

### Affine decode products split K over thread-block clusters — 2026-11-17 (F11-3)

nsys against vLLM v0.33's C4 step: each Marlin product is one balanced 48-block launch (one a
GB10 SM); ours are 128-thread tile blocks, two an SM (96 slots), so q, o and down launched 128
blocks (1.33 waves, the last third on 32 SMs at about half the bandwidth) and k, v 32. A warp
split inside the block did not help (its input ring halves residency: down 617 to 764 us).

- **K split over a cluster.** `AffineVectorKernel` splits each tile group's K over a cluster of
  1, 2 or 4 blocks (sm_90 on, grid y); block 0 adds the blocks' row sums in block order through
  distributed shared memory, so the result is reproducible and row-invariant. Block shared
  memory and residency are unchanged. `AffineClusterOf` (N, K, format, warp split, device;
  never rows) takes the power of two whose last wave wastes the fewest resident-block slots
  (0.03 margin, smaller on ties). Clusters of 3 fill waves exactly but measured slower than 2
  and 4 (q_proj 167 vs 159 us); a GLU over groups of 32 keeps 1 (no gain).
- **Products (GB10, rows 4):** q_proj 1.07x to 1.13x, v_proj 1.29x to 1.37x, gate/up GLU 1.05x to
  1.09x, down_proj 1.11x to 1.21x over AWQ, GPTQ (act-order too) and MLX; rows 1 1.02x to 1.12x.
- **Result:** Llama 3.3 70B C4 decode 20.36 to 21.34 tok/s (AWQ), 19.87 to 20.78 (GPTQ), 19.92
  to 20.83 (compressed-tensors), 0.92 to 0.94 of vLLM, past D-085; every decode cell 1.01x to
  1.05x. Left against vLLM: q/k/v as one product (vLLM merges them; before the split ours took 21.6 ms a step to its 16.8)
  and decode attention (8.5 vs 5.9 ms). [Report](experiments/m35-f11-3/README.md).

### Scaled decode attention as owner roots — 2026-11-16 (AttnSeg)

The `owner_attention` pattern already joined a decode step's per-request attention into
owner-root nodes over each request's own cache (base and width a request, four a node),
but only at score scale 1, so `attention.dense` with `scale_scores` (Llama, Qwen2.5) kept
one vector-kernel launch per request and layer. The common recipe now takes the scale
(not with a softcap), admitted by `OwnerCommonScaledPays` only where it measured a win:
the grouped D128 decode tile (GQA a multiple of 8), reads to 4,096 cells, cohorts to 8.
GB10, Llama 3.3 70B's shape: 4.02x (2 x 1,152 cells), 3.45x (4 x 1,152), 1.11x (4 x 4,096),
1.00x to 1.02x from 8,192 cells (where each request's own attention is already the grouped
tensor-core kernel). One query head a column (GQA 4, 7) loses on the RTX 3080 Ti (0.25x to
0.61x), so those shapes keep their own attention. End to end, C4 +2.1% (AWQ) and +2.2%
(GPTQ). Open lever: a 4-head owner tile for GQA 4 (Llama 3.x 8B, Llama 3.2). [Report](experiments/m35-attnseg/README.md)

### Owner-root decode attention reads only the visible range — 2026-11-17 (D2f-1e)

Gemma 4 31B EXL3's batched decode was 0.89-0.91x of ExLlamaV3 at C2/C4 after two rounds of
screens. ExLlamaV3's per-kernel census (torch.profiler inside its container works where nsys
drops its records on the GB10; `exl3_ops.py`) put the C4 gap in attention (4.1 ms of 8.6 ms a
step), small kernels (1.5), products (1.5) and host gaps (1.3). The owner MMA kernel took 363 us
a sliding layer at C4 against 283 us on the bench at the same 1,024 visible cells: it read the
whole 1,280-cell aligned mask span, because GGML's `flash_attn_mask_to_KV_max` trims only the
tail at 256-cell granularity while the live window at position 1,024 + g is [g, 1,024 + g).

- **A one-warp pre-pass finds each (owner, query tile)'s first and last live KV batch**
  (`owner_mask_range`, 64 cells for D256/D512 at 8 columns, 32 granules a round by ballot),
  packed into the one int a tile the original case already drew; the owner kernel starts each
  tile at the first live batch and stops after the last; a block whose whole share is hidden
  writes the all-masked partial, except the block that writes dst with sinks, which scores one
  hidden batch so its sink term is kept. Generic: every owner-root launch (sliding windows,
  chunked rings, global layers' padded tails). Hidden cells add exp(-inf) = 0: outputs unchanged.
- **Result (GB10, g31, after 1,024 tokens):** sliding owner kernel 184 to 159 us (C2) and 365 to
  312 us (C4) a layer; global 104 to 88 and 199 to 173; step 1.016x (C2) and 1.039x (C4); g31
  C2 0.919-0.922x and C4 0.921-0.929x of ExLlamaV3 (gate 0.909; 3 jobs an arm); Gemma 4 E4B Q8_0
  C2 0.99-1.00x. The pre-pass itself costs 7.8 us a layer (0.46 ms a step): a paper cut left open.
- **Open:** ExLlamaV3's attention is still about 2 ms a step ahead at C4 (its Triton split
  kernel reads [w_lo, total) at 32-cell granularity at about 250 GB/s); per-shape EXL3 product
  plans (`d2f1e-screen2`: 16x16x512 at 42-46 blocks 1.04-1.15x on gate/up, 42-44 blocks
  1.02-1.07x on down, about 2 ms a step); the norm converts (1.2 ms); product graphs (1.3 ms).
  [Report](experiments/m35-d2f1e/README.md)

### FlashAttention-2's forward as the prefill attention, chosen by measured band — 2026-11-18 (XM2)

A port of FA2's forward kernel (vLLM's build, `llmp.flash_attn_ext.fa2`, fa2_prefill_kernels.cu)
takes a prompt's attention where it measured at least 1.05x GGML's selected kernel
(`Fa2MeasuredBand`): F32 Q rounded into FA2's Q tile, the F16 mask classified per tile pair by a
pre-pass (hidden tiles skipped, open ones read no mask), sinks in the normalizer. On GB10 the
group-one shapes (expanded MLA, Phi-3.5, GLM D256) run 45-80 TFLOP/s against GGML's 10-13
(4-6.5x), D256 grouped 1.45-1.7x, Gemma's 1,024 window 1.45-4.5x, gpt-oss's D64 over 8
1.10-1.24x from 1,024 rows; GGML's D128 grouped tile holds (0.93-1.03x) and keeps those shapes.
The port reaches 80-85% of vLLM's own FA2 on the same shapes (the classification pre-pass and
mask reads are part of the rest). End to end: Mistral Small 4 MXFP4 1.23x at 3,144 and 7,680 tokens; gpt-oss-120b 1.46x at 3,144 (an unaligned chunk: the relaxation and the port) and 1.01x at 8,192; Qwen3.8-27B 1.02x / 1.005x; Gemma 4 26B-A4B and Muse Glimmer 30B unchanged (0.995-1.00, inside main's run range).
[Report](experiments/m35-xm2/README.md)

### FA2 port: the per-kernel diff against vLLM's FA2 — 2026-11-19 (XM2b)

Upstream FA2 built by our SDK runs as vLLM's binary (92 TFLOP/s at D128 by 8 on GB10), so the
port's gap was its own: no `--use_fast_math` (FA2's flag; IEEE `exp2f` in the softmax), mask code
live in every step, causal/window edges read from the F16 mask. Fixed by FA2's flags, FA2's
unmasked steps for open tiles (and a no-mask instance), a pre-pass that recognizes band tiles
(0/-inf by diagonal, masked by FA2's `apply_mask_local`) and half2 / shared-memory mixed reads
where occupancy allows: D128 by 8 72 -> 80.5 (open 78 -> 88), D64 by 8 84 -> 90.5 on GB10, sm_86
D64 55.6 -> 65.7, SWA 128 up to 2x. Limits: a shared-memory mask stage that halves D64's or
D96's two blocks a multiprocessor costs 7%; the per-layer classification is 4-8% at 8K (30% on
SWA). Bands re-screened to 128-row chunks. [m35-xm2b](experiments/m35-xm2b/README.md).

### Chunked Gated DeltaNet prefill on BF16-pair tensor cores — 2026-11-19/20 (GDNP)

`llmp.gated_delta_net.chunked` runs GGML's `gated_delta_net` node from 64 rows in 64-token chunks
(WY/UT form; S^T K^T folded into the residual so W and U are never formed), `mma.sync` with F32
accumulation, the F32 state in the accumulators, one CTA a value head. Precision: BF16 operands
(part 1) cost NMSE 4e-6 against FP64 on real Qwen3.8-27B activations, spread over a dozen
comparable roundings (no single operand to fix; TF32 everywhere would give 6e-8); BF16 pairs
(hi + lo, three MMAs a product) on every operand and v in F32 give 4e-11, and fit 99 KB of shared
memory by reusing q's pair for T and P after the state's products. The pairs cost 10-25% of the
operator (half a chunk is its loads). Operator (GB10, Qwen3.8-27B shape) 1.7-2.0x over the
token-recurrent `lanes` kernel at 64-4,096 tokens; 0.49x of FlashInfer's SM120 kernel at 4,096
(BF16 inputs over TMA, warp-specialized). End to end 8K prefill FP8 1.015x, EXL3
4.0 1.009x (a paper cut; part 1's BF16 operands gave 1.026x and 1.015x but failed one
quality cell, EXL3 depth hard mismatches), decode unchanged; F17's quality cells all within main's. Next in the same layer (census at 8K FP8): the
conv (140 ms) and key-grouped q/k repeats (115 ms) went into the kernel's load (GDNP2, above); the
norm-gate (130 ms) remains.
[Report](experiments/m35-gdnp/README.md)

### The GDN convolution in the chunked recurrence's loads — 2026-11-20 (GDNP2)

Planner fusion `gdn_chunk` (round 1): one owner's prefill `llmp.gdn.conv` + q/k/v views + key-grouped
Cont/Repeat/Reshape + `gated_delta_net` becomes `llmp.gdn.chunk`, the chunked kernel whose load phase
computes the convolution's arithmetic (a warp eight tokens, a lane four channels, the 11-row window in
registers, the L2 norm in rms_norm's float4 order) and reads key heads in place; the history store
moves after it. v's convolution is staged in the chunk's rows of the head's own output (read back with
`__ldcg`, then overwritten by the same thread): reading v's taps per element in the MMA layout cost 80
serialized loads a thread (0.84x on sm_86), hoisting them spilled (0.69x). Bit for bit the unfused
pair. Operator (GB10, Qwen3.8-27B shape) 1.35-1.84x over conv + chunked at 64-8,192 rows without the
repeats; 8K prefill FP8 1.088x, EXL3 4.0 1.050x; decode unchanged. GB10 only (sm_86 unscreened). The
kernel sits at 253 registers, so further load overlap needs another staging scheme.
[Report](experiments/m35-gdnp/README.md)

### The GDN gated norm in the recurrence, the gate products as one kernel — 2026-11-20 (GDNP3)

Planner fusions `gdn_chunk_gate` (round 2) and `gdn_gate_products` (round 0). The gated output norm
(RMS norm, weight, sigmoid/SiLU of z) moves into `llmp.gdn.chunk`'s epilogue: the sum of squares comes
from the O accumulators (shuffles over a warp's 16 columns, 2 KB of shared memory over the 8 warps),
z is read in place (F32 or BF16), and BF16 z's rows are prefetched into L2 a chunk ahead (1.16x ->
1.32x at 4,096 rows; the same prefetch for F32 z lost, 1.25x -> 1.17x). The alpha/beta products and
their gate chains become one `mma.sync` kernel (32 rows a CTA, both products' columns). Operator (GB10,
Qwen3.8-27B shape): gated chunk 1.08-1.25x over chunk + norm-gate at 64-8,192 rows (ranges overlap
below 1,024), gate products 0.2-0.6x below 1,024 rows (a 0.08 ms floor) and 1.25-1.73x from 1,024, so
both select from 1,024 rows. Census 8K: FP8 chunk + norm-gate 289.8 -> 239.9 ms; EXL3 4.0 289.0 ->
241.5 ms and F16 converts + GEMMs + gates 146.2 -> 59.0 ms. 8K prefill FP8 1.013x, EXL3 4.0 1.016x
(paper cut: the operators win, prefill gains are disjoint). Limit: BF16 gate products (FP8
checkpoints) failed one quality cell (depth |PPL delta| 0.267 against main's 0.072 + 0.0909 at chunk
512, but 0.160 against main's 0.314 at chunk 4,096, and main's own cell has moved 0.07-0.31 between
sessions), so they are declined until a prereg takes main's chunk arms as the variance.
[Report](experiments/m35-gdnp/README.md)

### The GDNP fusions on sm_86 — 2026-11-20 (GDN86)

Screened on the RTX 3080 Ti (3 x 7 samples, 64-8,192 rows, Qwen3.8-27B shape): `gdn_chunk` over F32
rows 1.04-1.07x (disjoint from 2,048 rows; BF16 rows 0.94-0.98x), `gdn_chunk_gate` 0.88-0.99x, F16
`gdn_gate_products` 0.21-0.89x below 2,048 rows and 1.38-2.54x from there (BF16 products 2.0x at 4,096
but 1.03x at 2,048 and quality-declined). Selected on sm_86: `gdn_chunk` F32 and F16 products from 2,048
rows. Limit: 91,648 B of shared memory means one 8-warp CTA a SM, and one CTA a value head leaves 32 of
80 SMs idle at 48 heads (head split open). [Report](experiments/m35-gdn86/README.md)

### One mask classification a step for FA2 prefill — 2026-11-20 (XM2c)

The FA2 port's per-node mask classification (XM2b: 4-8% of the attention at 8K on GB10, 30% on
SWA 128) runs once per distinct mask a step. Steps with equal keys (the mask's storage, view,
rows, cells and tile) share one buffer through a generic executor mechanism (`PlanStepScoped`): a
step-scoped region above the pool scratch, the first node writes it and the rest read it. Per
node over a step's layers it is GB10 1.02x (Llama 70B, 80 layers) to 1.40x (gpt-oss SWA 128), and
sm_86 1.00-1.21x. End to end at 8K: 1.00-1.01x, a paper cut. Limits: the classification is
bandwidth-bound and small beside D128/D256 compute, so dense full-attention models gain little.
Plans with selected-source calls bind those calls below the region; lane, prologue and
cross-segment steps keep their own. [m35-xm2c](experiments/m35-xm2c/README.md).

### FA2 D256: two blocks a multiprocessor and a ballot tile search — 2026-11-20 (XM2d)

At D256 the port ran FA2's 64 x 64 tile, one 64 KiB block a multiprocessor, at 76-82 TFLOP/s on
GB10 against vLLM's FA2 at 88. Dropping the F32 Q reads or the output writes (diagnostic arms)
gave +20-22% on Gemma's local layers: the blocks run in lockstep, so those transfers serialize
with the products. FA2's own `Is_Q_in_regs` + `Share_Q_K_smem` traits at 64 x 32 (32 KiB,
`__launch_bounds__(128, 2)`) put two blocks on a multiprocessor so one block's transfers overlap
the other's products. It runs only on masked nodes whose grid holds more 64-row tiles than the
device has multiprocessors (unmasked, 1,024 rows measured 1.01x on GB10): with fewer, the narrower tile's extra steps cost 0.95x on sm_86. That tile also
finds each query tile's visible key tiles by warp ballot, one load per 32 classes, instead of one
dependent load per hidden tile above a causal diagonal or below a window. On D64, D128 and D256's
64 x 64 tile the ballot measured 0.98-0.995x, so those kernels stay PTX-identical to main.
Operator (median ratio against main, 3 alternated runs): GB10 1.03-1.37x (Gemma local 8K 1.32-1.37x,
Qwen3.8-27B 1.06-1.15x, GLM MLA 1.07x); sm_86 1.04-1.21x. Limits: ptxas is fragile on the
two-block tile: without the minimum-blocks bound its masked instance spilled 6 KB. Check
`-Xptxas -v` after any edit. Mask prefetch to registers is off for Q-in-registers tiles.
End to end at 8K (n=9): Gemma 4 26B-A4B 1.002x, Qwen3.8-27B 1.003x, Gemma 4 31B 1.001x, a paper
cut: attention is a small share of these prefills. [m35-xm2d](experiments/m35-xm2d/README.md).
Accuracy on real inputs (M6 F74, 2026-12-19): on Clef Q4_K_M's 16 D256 attention layers (885 rows), the
64 x 32 tile's NMSE against an FP64 reference of the same node was 0.92-0.97x the 64 x 64 tile's in all 160
evaluations ([DSF-3 README](experiments/m35-dsf3-fresh/README.md#f74-m6-2026-12-19-image-2s-miss-is-rounding-amplification-not-the-tile)).

### Pipelined grouped prefill tiles (landed) and GGML NVFP4's dequant GEMM (landed by Q35-DQ) — 2026-11-21 (Q35PF, Q35-DQ)
### Fused grouped gate+up SwiGLU at prefill (landed) — 2026-11-21 (Q35FUSE)

Planner pattern `grouped_glu` -> `fused.mul_mat_id_glu` on the resident grouped source:
`GroupedPipeKernel<D, true>` puts 64 gate and the same 64 up outputs in a block (interleaved by warp
column, so each thread holds both sums of an output), each sum the grouped pipe's bit for bit, and stores
GGML's CUDA SwiGLU under `-use_fast_math` (inline PTX of nvcc's own instructions); one route preparation
fills both weights' expert tables. Operator 1.15-1.46x over the two pipes alone (the GLU pass not
counted), 64-4,096 tokens, uniform and skewed (spark-b); 35B MLX 8K census gate/up+GLU 787 -> 637 ms,
8K prefill 1.071x main, dumps identical. Declared for affine split on the GB10 only (other decoders
unscreened; act-order refused). Not tried: BF16 input once for the dense dequant GEMMs (180 ms of
2,280), the GLU output in BF16 for the down product, larger row tiles or a cp.async code stage
(TensorFold's fused kernel: 235 ms). [m35-q35fuse](experiments/m35-q35fuse/README.md).

### Pipelined grouped prefill tiles (landed) and GGML NVFP4's dequant GEMM (gated off) — 2026-11-21 (Q35PF)

Census at 8K (nsys, spark): the 35B's MLX routed experts cost 1,777 ms of a 2,946 ms prefill on
`TileKernel<AffineSplit, 64, grouped>` (TensorFold's fused gate+up SwiGLU kernel: 379 ms); the 4B's
GGML NVFP4 dense products 1,587 of 2,005 ms (llama-server, W4A4 MMQ: 645). `GroupedPipeKernel` keeps
the tile's sums bit for bit and adds ldmatrix fragments, register prefetch into two shared-memory
stages, packed stores and an expert's tiles over grid z (`GroupedPipeSplit`: four times the mean tiles
an expert, so a hot expert does not serialize): operator 1.08-1.45x at 64-4,096 tokens, uniform and
skewed routing (spark-b); 35B 8K 1.336x main, MLX affine split on the GB10 only (act-order experts and
other decoders unscreened). A dense pipe form on GGML NVFP4 measured 0.62-1.24x and was dropped for
F11-2a's dequant GEMM (BF16 decode + cuBLAS): 1.04-1.70x from 512 rows (loses at 256), 4B 8K 1.321x
main, but its different summation order failed a narrow quality bound (main's c512/c2048 spread) on
the BF16 truth by 1e-4 mean |dNLL| while staying far closer than llama-server; Q35-DQ re-gated it on
main's own spread over seven chunk sizes (fresh rows, bound = worst + spread): inside every bound, now
on (8K 1.327x main, 1.048 of llama-server). [m35-q35dq](experiments/m35-q35dq/README.md). Not tried: the fused gate+up+SwiGLU epilogue (TensorFold's main lever), BF16
input converted once per shared input. [m35-q35pf](experiments/m35-q35pf/README.md).
the BF16 truth by 1e-4 mean |dNLL| while staying far closer than llama-server; gated off pending a
wider-variance re-gate. The fused gate+up+SwiGLU epilogue landed in Q35FUSE (the section above); not
tried: BF16 input converted once per shared input. [m35-q35pf](experiments/m35-q35pf/README.md).

### GGML NVFP4 output rows (landed) and the grouped vector expert product (gated off) — 2026-11-20 (Q35-C9)

Two decode-module changes for C4. `Nvfp4GgmlBlocks::Load` takes the hardware E2M1 pair conversion
(bit-identical; the arithmetic decode cost 10 instructions an element), and `VectorOutsOf<Nvfp4GgmlBlocks>`
takes {4 outs, depth 1} below K 8,192 and {4, 2} from it (operator screen on spark-b, 4 rows: 1.36-1.79x;
2 rows no form reached 1.05x on every shape, so 2 rows and 1/3 rows are unchanged). MLX MoE experts at 1-4
tokens each hold one or two pairs, so a 16-row tile computes 1-2 rows and stages the weight through shared
memory (107-134 GB/s): `GroupedVectorKernel` gives a warp an output row of an expert over its pairs with F32
inputs. Screened 1.09-1.46x at K 2,048 (gate/up), 0.28-0.79x at K 512/768 (down; a lane gets one segment and
the bench's worklist covers all experts), so only K 2,048 takes it (equality, no wider band). Census at C4: 4B step 23.5 ->
19.7 ms (gate/up 108.7 -> 79.6 us, down 142.0 -> 61.7 us a launch; llama.cpp 63.6/50.1); 35B 31.4 -> 26.6 ms.
Gate (3 rounds, new/main): 4B C1/C2/C4/8K 1.023/1.022/1.183/1.011 (4B C4 1.037 of llama-server). The
grouped form's 35B C1/C2/C4 1.324/1.211/1.177x failed the first pre-registered quality gate against the BF16
truth (new <= main exactly: mean |dNLL| +0.0003 depth, +0.0001 short; short PPL delta +2.896% vs +2.630%), which
ignored main's own variance. Q35-C9b (2026-11-21) re-gated on twelve fresh documents with a bound from main's own
spread over five prefill geometries and repeats (worst + spread: 0.3423 / 1,547 / 6.523%; new at chunks 512, 4, 2, 1
0.33728-0.33942 / 1,523-1,530 / +6.09..+6.20%, the 512 control equal to main's): PASS, so `GroupedVectorRows` admits the
affine split at K 2,048 up to 4 tokens (re-timed on a402bbb2, 3 runs, new/main C1/C2/C4 1.329/1.204/1.156, 8K prefill 1.002). 8K prefill is untouched (GGML NVFP4 0.79, MLX MoE 0.36). [Report](experiments/m35-q35c9/README.md)

### FP16 GDN recurrent state, a per-alias mode — 2026-11-19 (Q35-C8)

`attention.gdn`'s `state_encoding = "f16"` (per-alias `recurrent_state_encoding`) stores the
recurrent state in FP16, as ExLlamaV3's `Cache(recurrent_dtype)` does. Every kernel still computes
in F32 and rounds the state once a pass. `llmp.gdn.step` and the owners' cohort step load and store
F16, `GdnStepMatch` takes the widening convert, and prefill runs on a widened F32 copy. The step is
bandwidth-bound: on Qwen3.8-27B EXL3 4.0 at C4, `GdnOwnersStepKernel` goes from 4.40 to 2.05 ms a
step (2.14x) and the step wall from 71.7 to 69.0 ms. Decode cand/main is 1.008-1.039 (EXL3 4.0),
1.011-1.048 (3.0) and 1.018-1.035 (Qwen3.5-4B NVFP4 GGUF), 3 rounds each, with no cell regressing.
Quality at 9,216 tokens is mixed. NVFP4, FP8 and GGUF stay within their references' spread and are
sometimes closer to the truth. EXL3 4.0 PPL at chunk 512 (0.644 against F32 0.632 + 0.0069 spread; ExLlamaV3 0.630)
lands further from the BF16 truth than F32 by more than the spread, so the mode is off by default
(D-108). The MLX keys and exl3-4 C1 hard mismatches have a reference self-pair spread of 0, so the
bound degenerates; against the reference they pass (q38-mlx mean 0.23301 vs 0.23406; q36-mlx mean
0.34494 vs 0.34574, PPL 5.3176 vs 5.3658; exl3-4 C1 hard 65 vs 65). ExLlamaV3's own F16 state reaches 0.630 on 4.0, so the remaining loss is in how
native rounds, not in FP16 storage itself. [Report](experiments/m35-q35c8/README.md)

### The norm writes the trellis product's F16 input — 2026-11-18 (Q35-C7)

Lowering joins a `ggml.rms_norm_mul.fused` step and the `ggml.convert` of its F32 rows that
follows it (trellis_products' input staging) into one launch, `llmp.rms_norm_mul_f16`, which
writes both the F32 rows (GGML's reduction order) and their RN F16 copy, bit for bit the pair's.
It never joins across lanes, lane regions or the prologue's edge. On Qwen3.8-27B EXL3 4.0 at C4
the 129 pairs a step take 0.62 ms instead of 1.48 (2.38x), but the step does not move:
candidate/main 0.995-1.003 at C1/C2/C4 on EXL3 4.0 and 3.0 (3 rounds each). The conversion it removes ran under the next product's programmatic launch, so
little of it was on the critical path. ExLlamaV3's census puts the real difference elsewhere:
its GDN state is FP16 (recurrence 1.7 against 4.4 ms a step; F32 state is bandwidth-bound at
1.2 GB a step) and, on 3.0, its K2 products run as multi-GEMMs where native runs the upstream
GEMV (2.9 ms). [Report](experiments/m35-q35c7/README.md)

### MLA strided absorbed layout and GLM's deep expanded band — 2026-11-21 (GLM32K)

`attention.mla`'s absorbed form now reads the query's nope columns and the attention output through
their strides (W_kb and W_vb take Permute views; one concatenation writes the latent query), as
llama.cpp's deepseek2 graph does: copies 1,538 -> 240 ms a GLM-4.7-Flash 32K prefill, bit-preserving,
1.02x on Mistral Small 4 MXFP4 at 4,096 and 7,680 tokens. With the FA2 port under the expanded form
(XM2), GLM's 4,096-row chunks reading 8,192-32,768 cells take the expanded form too (the absorbed D576
kernel stays about 1.25x llama.cpp's per pair under D-134's F32 P·V), and the expanded byte budget is
1.5x the absorbed form's (at 1x the deepest chunks stayed absorbed or ran one or two heads a group;
whole-process peak within 1.01x of main). GB10, 3 runs an arm: 32K prefill 1.679x / 1.670x / 1.640x
main on MXFP4_MOE / Q4_K_M / Q8_0 (1.491x / 1.587x / 1.697x llama.cpp v0.6.0), 8K 1.39-1.41x, decode
unchanged. Measured and dropped: F16-decoded k_b/v_b with cuBLAS batched products for the absorbed
chunks left (1,024 rows reading 9,216, 4,096 reading 36,864): 0.999x / 1.000x of strided MMQ.
[Report](experiments/m35-glm32k/README.md)

### Expanded multi-head MLA prefill, chosen by measured cost — 2026-11-18 (MLA-MHA)

`attention.mla` prefills a prompt segment in the expanded form (kv_b over the read cells' latents
into per-head K/V, then multi-head attention at K qk_nope + rope, V v_dim) where the measured table
`kExpandedPrefill` (components/mla.cc) holds its device, geometry, rows and read cells, and in the
absorbed form elsewhere; decode stays absorbed. The expansion costs the read cells times the
heads' kv_b columns a chunk, so it wins only from enough rows: on GB10 at the default 4,096-row
chunk, Mistral Small 4 MXFP4 gains 1.08x at 1,024 tokens to 1.13x at 2,048-4,096 and 1.10x at 7,680,
but only 1.04x at 512 (absorbed). EXL3 2.03 gains the same (1.09-1.14x at 1,024-7,680, 1.02x at 16,384: absorbed). GLM-4.7-Flash gains 1.08-1.16x at 512-2,048 and 4,096 (3,144 and 8,192 stay absorbed) after its quality re-gate against an FP32 truth passed (MLA-MHA2); GLM32K later extended it to 4,096-row chunks reading up to 32,768 cells. The group-one MMA flash attention takes 32-row tiles where the mask ends inside a 64-row tile (cost about 7% against 64-row tiles), which doubled prefill at unaligned chunks (3,144 rows) that had fallen to cuBLAS + soft_max. The remaining gap to ExLlamaV3's prefill is the
D128 MMA's efficiency: GGML's MMA flash attention at K 128 / V 128 reaches about 15 TFLOP/s on GB10,
so closing it needs an FA2-class prefill kernel. [Report](experiments/m35-mla-mha/README.md), [MLA-MHA2](experiments/m35-mla-mha2/README.md)

### Absorbed MLA at K 320 / V 256 on the fused kernel — 2026-11-17 (MLA320)

`ggml.flash_attn_ext.mma_mla` now takes head 320 / value 256 as well as 576/512, as the pinned
GGML's `fattn.cu` `case 320` does: 32 query heads to a tile, a GQA ratio that is a multiple of 32,
cells padded to 256, and V read through its own strides. Before this, Mistral Small 4's attention
ran decomposed in every layer. The device test passes on sm_86 and GB10 at NMSE at most 1.13e-7
(bound 5e-4). End to end on spark-b (MXFP4 GGUF, 4 runs an arm), prefill gains 1.02x at depth 256,
1.32x at 1,024, 2.51x at 3,072 and 3.61x at 7,680. Decode gains 1.07x, 1.18x, 1.44x and 1.99x, so
decode at 7,680 goes from 18-19 to 39-40 tok/s. The quality gate is unchanged. The 256-token
prefill cell is below 1.05x but has disjoint ranges. [Report](experiments/m35-mla320/README.md)

### lm_head and sampling — 2026-11-18 (XM6)

A census of the decode step's tail on seven models and formats (GB10; Llama
3.2 1B, gpt-oss-20b, GLM-4.7-Flash, Gemma 4 26B-A4B, Qwen3.8-27B Q4_K_M,
NVFP4 and EXL3) found the vocabulary products already at 212-252 GB/s (88-104%
of the measured scan rate) at 1 and 4 rows on every format, and no full-logit
row copied to the host. The time after the product was the gap: a one-block
argmax (60-129 us) and a one-block sampler (324-654 us sampled, 148-262 us with
logprobs). The argmax now reads with 1,024 threads and vector loads (9-16 us,
same answer); the sampler splits a row over a thread-block cluster of 8, 4 or
2 blocks on sm_90+ (0.16 ms instead of 0.69 ms at 248,320 logits, top-p 0.95;
same tokens, ranks and top pairs; sm_86 keeps one block). Open: NVFP4 W4A4
products at 2-4 rows relayout their weight scales every step
(`SplitScalesToAtoms`, about 6.1 ms of a 108 ms Qwen3.8-27B C4 step), Q6_K
heads at 212-220 GB/s, Gemma's softcap (11-36 us).
[Report](experiments/m35-xm6/README.md)

### Prefill chunks mixed into decode waves — 2026-11-18 (XM9)

Running an arriving request's prompt chunks in the same step as the decoding
requests' rows (vLLM/SGLang-style mixed batches; `Llm::RunCausalWave`) is
measured, not adopted ([report](experiments/m35-xm9/README.md)). A mixed
step saves at most one decode wave per chunk, D(G), against a compute-bound
chunk, P(R): at the GB10's default chunks that bounds the whole-run gain to a
few percent, and on Qwen3.8-27B the riding rows cost more than the wave they
replace (open loop 0.991-0.997x in every cell). Gemma 4 26B-A4B's 1,024-row
chunk was neutral at C2 (1.001-1.008x, within noise) and slower at C4 (0.895x
at 1K, 0.972x at 250, 0.988x at 8K); a closed-loop 1.044x at C2 8K did not
reproduce. It buys decode-stall latency (the
longest gap fell from 5.6-8.7 s to one chunk), which rule 11 ranks below
throughput. Revisit where chunks are small next to wide decode waves or
prefill is cheap relative to decode (sm_86), with a measured-cost policy
through `execution::SpeedPolicy`.

### Cheaper plan lowering and EXL3 decode capture — 2026-11-19 (XM3b)

A first-use step shape stalls the host for its plan build. Profiled on Llama
3.2 1B speculative (about 200 builds): 8.3 ms a plan, of which GGML's
`EmitSchedule` dense-pair partner scan took about 2.9 ms (window x steps) and
`ApplyPatterns` 2.8 ms (every pattern visited every node; round 2 matched
nothing in 197 of 197 builds). An index built once per schedule and anchor
sets per pattern cut the plan to 4.2 ms on the A/B (6.9 before; 1.65x,
disjoint ranges, identical `--debug-plans`); on plain Llama (cheaper plans) the
gain is inside the noise, and on EXL3 models the plan is dominated by other
stages (18 to 80 ms; 1.0-1.04x). What remains of a plan: component graph
build 1.2 ms, SHA-256 digests 0.5, `Select`/`MakeNode` 0.75, the empty
round-1 rebuild 0.5.

EXL3 dense decode opted into capture (packed GEMM, GEMV, multi-GEMM, bias add
and the F32-input companions; the lock area's one-time zeroing is never
recorded: the first eager run or the first replay queues it, XM3c):
Qwen3.8-27B decode drops from 1,384 eager launches a workload to 102 eager
plus 1,242 graph replays. The gain is the host launch stage: Qwen2.5 0.5B
(kernels of microseconds) 1.088x at C1 and 1.056x at C2, Qwen3.8-27B 1.01-1.02x
(its kernels dominate), no cell slower. Routed, cooperative MoE, grouped and
reconstruction calls stay eager, so Mistral Small 4 EXL3 is unchanged: the
open piece for it ([report](experiments/m35-xm3b/README.md)).
XM3c made that coverage independent of bind order (before it, a plan bound
before the first EXL3 run was marked positioned and never recorded); the
served workloads already ran each plan eagerly first, so their counts
(about 100-117 eager, 37-45 captured, 1,232-1,248 replayed) and speed are
unchanged ([report](experiments/m35-xm3c/README.md)).

### The 1-step-ahead pipelined decode step in serving — 2026-12-18 (F48)

The pipelined plain decode step (`33d7ea1a`) launches step t+1 behind step
t, before step t is awaited. Its value on GB10, with history copies off
and every unit plain, measured through the serving cohort on Llama 3.2 1B
(ABBA n = 4): Q8_0 1.003x C1 and 1.005x C4 decode; Q4_K_M 1.013x C1 and
1.014x C4. The replayed graph leaves little host time between steps, so
the gain is largest where the step is shortest. In the default
configuration it does not run at all: `Llm::RunPlain` refuses it on any
model that speculates, and history copies make nearly every model
speculate. Letting history-only plain waves pipeline anyway (a mismatch
drains the pre-launched step) did not qualify. Cross-model overlap needs
a unit split at `Queue`/`Settle`, not this step (RE-129,
[report](experiments/pipelined-decode-serving/README.md)).

### Overlapped lanes across two co-resident models — 2026-12-19 (P4c-P4e, off by default)

Two co-resident models' decode steps in flight together (one model's
step queued, the other's from its step hook), prompts alone, in a
cohort's order across lanes. GB10, four pairs, ABBA n = 6: wall
1.015-1.087x, mean TTFT 1.28-2.44x faster; the first model's own TTFT
level but not resolved at 1% in several cells, so it stays off. Limit,
measured with nsys on the Llama 3.2 1B Q8_0 + Q4_K_M pair: both arms are
host-bound (GPU idle 43-47% of each cell), and co-running kernels slow
(summed kernel time +17% at C2 and C4; `mul_mat_q` 68-70 against 62-64
us), so at C2 the union of GPU busy time is level and overlap gains only
the host gaps it hides (about 2%, wall `parity`). Per step host time
common to both arms (graph exec destroys as the batch's composition
changes, event polling) is the larger lever
([P4e](experiments/concurrent-cohorts/README.md#an-order-that-keeps-the-first-models-ttft-m6-p4e)).
P4f batched `SetAccess` in `CarryRegion`'s grow path (one call per
contiguous range instead of one per 2 MiB extent; GB10 ABBA n = 12,
0 `slower` cells, Qwen2.5 C1/C2 time-sliced `1.010x`/`1.011x` `faster`),
corrected P4e's nsys attribution (steady-state decode is 92.2-97.7% GPU
busy; 96-97% of `cuEventQuery` runs while the GPU is busy; 85-95% of
idle time is 8-10 `> 5 ms` stalls from `MoveOffHeld`/`RebindPlansOf` and
plan lowering), and traced Gemma C1's 0.966x to pre-kernel host variance
([P4f](experiments/concurrent-cohorts/README.md#batched-setaccess-nsys-gap-attribution-and-gemma-c1-m6-p4f)).
P4g landed three shared-pipeline host fixes: `kSpinQueryInterval = 5 µs`
in `DirectStep`/`AwaitDirectJob` (capping queries to `<= ~200` per 1 ms
spin window vs 5,650–10,320 `QueryStep` calls/step, 1.3–2.7 ms CPU/step
measured on base), lazy `RebindPlansOf` (`SlotProgram::needs_rebind_`,
avoiding eager `Ensure`+`BindPrepared` thrashing across all cached plans
on every region move), and fence-gated deferred `cudaGraphExecDestroy`
(`DirectStepPending()`, retired graphs offered as `restore_seconds = 0`
`kGraph` reclaim candidates, `before_charge_refuse`, resolving P4f's
RE-159 revert under the combined change). On GB10 ABBA `n = 12`:
Qwen2.5 C1/C2/C4 time-sliced wall `1.011x`/`1.010x`/`1.026x` `faster`
(`a_ttft` `1.048x`/`1.138x`), overlapped `1.008x`/`1.008x`/`1.029x`
(`a_ttft` `1.044x`/`1.164x`); Gemma `a_ttft` `1.084x–1.144x` `faster` at
C2/C4; warm ~2000-tok `TimingFirstModelTtft` `QUALIFIED` on Gemma (`1.005x–1.010x`
`parity`). Overlapped lanes stay off by default pending small-model C2
crossover (`Llama 1B C2` `1.011x` `unresolved`)
([P4g](experiments/concurrent-cohorts/README.md#spin-interval-lazy-rebindplansof-fence-gated-graph-destroy-and-warm-a_ttft-m6-p4g)).

### Selected-expert Q8_1 products for K-quants at 2-8 rows — 2026-11-19 (XM7)

Routed Q4_K/Q5_K products at 2-8 rows read each expert once through `llmp.vecq.experts(_glu)`
(Q8_1 activations, the arithmetic class of GGML's MMVQ), where `mul_mat_vec_q_moe` reads per
(token, slot) (2.1x the C1 time at C2, 4.1x at C4 on the census). Measured on GB10 against main
(3 alternated pairs): Mistral Small 4 UD-Q4_K_XL 1.06x / 1.12x / 1.22x at C2 / C4 / C8; MXFP4_MOE
(its Q5_K down and one Q5_K gate_up layer) 1.02x / 1.045x / 1.07x, its C2 a paper cut (the Q5_K products 1.09x on the
census); Ornith Q4_K 1.02-1.04x with disjoint ranges (operator 1.05x at C2, 1.08x at C4); C1
unchanged (row 1 not granted). Gemma 4 26B's Q4_K gate_up (2816 x 1408) showed no win beyond its
bimodal step times (the assistant's C2 swings 0.84-0.85x even with main's own plans), so a measured routed rank cell
(`MeasuredRoutedMmvqRanks`: device, encoding, weight shape, rows) keeps it on MMVQ. Limit: the
selection is opt-out (a routed Q4_K/Q5_K product takes vecq at 2-8 rows unless a rank cell
names MMVQ), so a new checkpoint's routed K-quant shapes need their own A/B (Gemma 4 26B
MXFP4_MOE's one Q5_K gate_up layer, not approved, is untimed). Details:
[XM7](experiments/m35-xm7/README.md).

### A heavy-expert tier in the fused EXL3 MoE prefill — 2026-11-19 (D2f-2e)

The fused prefill MoE (F8b, upstream's `exl3_moe_kernel`) multiplies each expert's rows inside one
expert group in 16-row tiles (MCG) or 16/32/64-row tiles (mul1), so a heavily routed expert holds
its group while the device idles at the call's tail. As ExLlamaV3's caller does above its
`fused_rows`, the experts above a bound now leave the fused launch (its row tiers clamped) for a
tier that reconstructs their weights to F16 and runs grouped GEMMs, all decided on the device.
Two measured choices: the rotated-basis reconstruction with the fused kernel's activation
rotations, not upstream's default folded weights (folding doubled the product's error to
1.4-1.8e-3 relative RMS; rotated 5-7e-4, below the fused kernel's), and the bound per codebook
from a sweep (32 to 1,024 rows): MCG 256 (Gemma 4 26B-A4B EXL3 prefill 1.16-1.27x
from 2,048 tokens, 1.04-1.05x at 512, decode unchanged, +0.25 GiB), mul1 and 3INST none (mul1 measured: Mistral Small 4
2.03: 0.54-0.99x at every bound; its 64-row tiles are already efficient and each reconstructed
expert is 4x Gemma's). Limit: the tier's batches are sized for the most heavy experts a call's
assignments allow (empty ones cost a few launches). Details: [D2f-2e](experiments/m35-d2f2e/README.md).

## M3.7 Hardware-Roofline Optimizations (2026-12-01 – 2026-12-04)

Guided by the GB10 roofline baseline ([gb10-roofline-baseline-2026-11-28.md](experiments/m35-perf-audit/gb10-roofline-baseline-2026-11-28.md)), the SM functional-unit overlap audit ([gb10-sm-unit-overlap-m37-2026-11-29.md](experiments/m35-perf-audit/gb10-sm-unit-overlap-m37-2026-11-29.md)), and the `ncu` SM pipe-overlap audit ([ncu-sm-pipe-overlap-audit.md](experiments/m37-roofline/ncu-sm-pipe-overlap-audit.md)), M3.7 reached **100/101 `kQualified`** (`1 kUnresolved`: `mtp-gemma-4-26b-a4b-it`, `0 kSlower`, `0 kUnmeasured`) across all four `src/runtime/approvals.cc` tables and audited rooflines across GB10 (`sm_121a`), RTX 3080 Ti (`sm_86`), and RTX 4080 Super (`sm_89`).

### Measured GB10 Wins (Waves 1–23, 2026-12-01 – 2026-12-02)

| Commit | Workstream | Change | Measured GB10 Result (before → after) |
| --- | --- | --- | --- |
| `d2a3e3c2` | W7 | Event-driven speech HTTP micro-batch coalesce (50 ms window, zero C1 wait) + native Humming Cases 2a/2b/3 baselines | `qwen3-tts-12hz-1.7b-base`: `c2_wall_s` `0.9425×` → **`1.4624×`**, **`QUALIFIED`** (`6/6 faster`, `c1/c2/c4_inv_rtf` `1.9151×`/`1.5591×`/`1.5307×`; [report](experiments/m37-roofline/qwen3-tts-17b-abba-qualify.md)) |
| `798a8bd5` | W4 | Persistent FP4 `Residual` (`PersistentScheduler`), BF16 `ElementC`, lowered `MatMulAdd` row bounds (`kFp4AddMinRows=4`, `kFp8AddMinRows=512`) | `fp4_gemm_add` 4–64 rows `1.044×–1.194×`, 512–8192 rows `1.278×–1.394×`; `fp8_gemm_add` 512 rows `1.048×–1.131×`; `gemma-4-31b-it-nvfp4` 8K prefill neutral (`1783.65 -> 1784.40 tok/s`) |
| `c30ad441` | W1 | Vectorize NVFP4 MoE `QuantizeRows` (`float4` amax) & `GluQuantizeRows` (`uint2` 4×BF16 loads, inline amax) | Eliminates second SMEM pass in `llmp_moe.cu` (`qwen38_moe_test` 10/10) |
| `3f2b6d74`, `37c5f309` | W1 | Unlock GGUF `MXFP4`/`NVFP4` MoE `Compact` (`T07`), `Pair` (`T04`), `Mxfp4PairGluUpKernel<kMxfp8>` (`<=47.25 KiB`, 2 CTAs/SM), and F8 `occ=2` (`0028-llmp-mxfp4-f8-occ2.patch`) | `glm-4.7-flash-mxfp4_moe` `prefill_8k` **`+8.99%`** (`3101.60 -> 3380.38 tok/s`, `48.2 -> 52.5 TFLOPS`), `decode_8k` `1.0013×`; `llmp_fp4_activation_bench` `+9.5–9.7%` at `M=512` |
| `66599fd4` | W5 | Unify MLX group=32/64 `M=1` onto 32B `LoadAffine256NoAlloc` (4 CTAs/SM), add `AffineGroupedVector256Kernel`, keep MoE prefill at 2 CTAs/SM | `qwen3.8-flash-next-mlx` decode **`+18.5%–21.6%`** (`c1 32.90->39.41`, `c2 45.47->55.28`, `c4 61.83->73.67`, `dec8k 31.02->36.77 tok/s`), `prefill_8k` **`+5.3%`** (`1962->2066`); `qwen3.8-27b-mlx` `14.75 tok/s` (`213.7 GB/s`, `88.3%` sustained BW) |
| `acbc8c8b` | W1+W2 | EXL3 MoE MCG `M_TILE=32/64`, vectorized `MoeFusedGather`, parallel `PrepareMoeFusedKernel`, `128×128×32` 3-stage grouped GEMM (2 CTAs/SM), PDL decode chain, Blackwell 0-SMEM wide-GEMV for 2/3-bit `k<=4096` | `gemma-4-26b-a4b-exl3-2.54bpw` pf **`+8.42%`** / dec `+0.74%`; `4.10bpw` pf **`+10.84%`** / dec `+0.87%`; `mistral-small-4-119b-exl3-2.03bpw` dec **`+1.69%`** / pf `+0.43%` |
| `75de59bf` | W3 | Parallel 128-thread SMEM expert grouping in wave 0, `GemvExperts` 2-stage `b_next` prefetch + full `kRows=4`, 0-SMEM `Nvfp4GroupedVectorKernel<kAtoms, 1..4>` | Humming Case 3 **`1.53×–1.74×`** over prior baseline and **`1.10×–1.71×`** faster than Humming (all 4 Case 3 points flipped to `Reject`); `nemotron-3-super-120b` C4 **`+3.29%`** (`44.10->45.55`); `nemotron-3.5-lightning-30b` C2 **`+4.99%`** (`123.44->129.60`), C4 **`+1.68%`** (`178.10->181.09`) |
| `98b587b6` | W3 | Zero-`__syncthreads()` multi-row `uint4` `Q1_0`/`PQ2_0` decode (`rows=2..4`), INT8 MMA (`m16n8k32`) for `rows>=5`, `Q8PdlWait()` hoisted (23 → 0 PDL violations) | `bonsai-27b-q1_0` C2 **`+3.3%`** (`95.11->98.25`), C4 **`+2.0%`** (`150.87->153.86`); `ternary-bonsai-27b-pq2_0` C4 **`+1.0%`** (`102.32->103.39`); `rows=8` microbench **`1.4×–3.3×`** |
| `e758723b` | W4 | GGUF MMQ `MatMulAdd` residual epilogue + direct `Q8_1` GLU epilogue (`0029-llmp-mmq-add-glu-q8.patch`, SMEM `<=34 KiB`) | `qwen3.8-27b-q4_k_m` `prefill_8k` **`+4.1%`** (`1140.4->1187.0 tok/s`); `gemma-4-12b-it-q8_0` `prefill_8k` **`+6.4%`** (`2187.2->2328.0 tok/s`, bit-identical greedy) |
| `606e41e8` | W6 | Opt-in `kv_cache_encoding = 'fp8'` (OCP E4M3, strictly OFF by default) + prune degenerate single-lane regions + single-segment branch overlap (`<=16` rows) for state-commit `CacheStore` | `llama-3.2-1b-instruct-q8_0` (`kv=fp8` vs `f16`): `-50%` KV footprint, `decode_8k` **`+31.7%`** (`444.62->585.43 tok/s`); concurrent lanes on `nemotron-3.5-lightning-30b`: `c1_decode` `+0.8%`, `decode_8k` `+0.3%` |
| `31d30871` | W1/W4/W3 | Lift stale Gemma-4 `.prefill_chunk` caps (`256`/`1024` → default `4096`) and raise `kPleOwnersMax` `3 -> 4` | `gemma-4-31b-it-nvfp4` 8K prefill **`+37.1%`** (`1106.8->1517.0 tok/s`); `gemma-4-26b-a4b-nvfp4` **`+9.2%`** (`5199.2->5675.8 tok/s`); C4 PLE single-node without 3+1 split |
| `95c498f0` | W7 | Replace 191 pre-`ACQBULK` weight loads with `prefetch.global.L2` + post-`ACQBULK` coherent loads + compiler fence (RE-069) | `tools/pdl_audit.py` **191 → 0** violations across 894 audited functions |
| `e4bad1ec` | W1/W4 | Inkling-2-Mini `.prefill_rows` `4096 -> 8192`, `DualGateProjTanhMixTiledKernel` (`rows<=65535`, 14 KiB SMEM), multi-owner `biased_attn` `fit_5x` | `inkling-2-mini` `prefill_8k` **`+9.36%`** (`3123.9->3416.3 tok/s`), `c1/c2/c4_wall` `+0.55%–0.85%` |
| `c026befd` | W1/W3 | Extend GGUF `VecQ` `P=4`/prefetch (`IQ2_XS/S`, `IQ3_XXS/S`) and `GluPair`/`CompactPrequant` up to `E=1024` | `glm-4.7-flash-q4_k_m` `prefill_8k` **`+6.50%`** (`2794.3->2976.1 tok/s`); `qwen3.8-flash-next-ud-iq3_xxs` pf `+1.00%`, C1 `+1.04%` |
| `c6fad5d2` | W7 | Q/K-split `RopeEmit`, constant-rooted CSE + `HoistContAfterRope`, 4-warp `kBq=64` `FlashForwardTf32Kernel` (`~82%` TF32 peak), fused `ScaleAddLayerNormAffineBf16`, `CUBLASLT_EPILOGUE_GELU_BIAS`, `TryUpdatePortInitials` | `inkling2-mini-vision-bf16` `23.92 ms` (`0.6426×`) → `14.29–15.04 ms` (**`1.3700×` `QUALIFIED`**, `1.076×` vs unspiked `15.37 ms`; [report](experiments/m37-roofline/inkling2-mini-vision-abba-qualify.md)) |
| `a38d7df8` | W1/W5 | Remove `kStages=4` (84 KiB, 1 CTA/SM) shadowing `kStages=2` (42–44 KiB, 2 CTAs/SM) in `decode_affine.cu` | `qwen3.8-flash-next-mlx` `prefill_8k` **`+1.4%`** (`2065->2094 tok/s`, narrow dense launches halved `66.8->34.3 ms/chunk`) |
| `7205c0db` | W4/W3 | Fuse multi-owner `llmp.mla.kv_prep` (1–4 owners) + Tensor-Core warp-grouped split-KV absorbed MLA decode (`2 CTAs/SM`, 1× KV reads for up to 32 heads) | `glm-4.7-flash-mxfp4_moe`: C1 **`+7.92%`** (`64.75->69.87`, `81.1%` sust BW), C2 **`+8.02%`** (`97.00->104.78`), C4 **`+8.37%`** (`133.42->144.59`, `80.5%` sust BW), `decode_8k` `+1.65%`, `prefill_8k` `+1.47%` |
| `569a9b8a` | W1 | Cap prefill CUDA Graph capture at `max_prefill_capture_rows = 512` | `qwen3.8-flash-next-mlx`: prefill graphs `4 -> 0` (**`-2.435 s`** `cudaGraphInstantiate`, **`-180.7 MiB`** `graph_bytes`), `prefill_8k` `1.0015×` |
| `27d32518` | W1/W4 | Uniform W8A8 CUTLASS FP8 `ScaleGranularityN=16` (`ScaleConfig16` for `n % 128 != 0`, RE-085 safe) + per-pointer cuBLASLt alignment | `nemotron-3.5-lightning-30b-a3b-nvfp4`: `prefill_8k` **`+48.85%`** (`4842.4 -> 7208.0 tok/s`, `1.0625×` vs vLLM), `c1/c2/c4_wall` `+4.05%`/`+5.12%`/`+8.01%` |
| `d26015f3` | W3 | Shared Mamba-2 `q16_0` `ssm_state` (`state_size == 128`, 260 B/row, 0 extra SMEM, 0 re-import, 0 `pdl_audit` violations) | Matched `q16_0` vs `f32`: Lightning-30B decode **`+1.65%–3.00%`** (`c4 174.67->179.06`), Super-120B C4 **`+2.37%`** (`41.61->42.60`); flips `nemotron-3-super-120b-a12b-nvfp4` to **`QUALIFIED`** (`6 faster`, `2 parity`, `c4_decode 1.0399×`, [requal](experiments/m37-roofline/nemotron-nvfp4-requal.md)) and brings Lightning-30B to `5/5` prefill/decode phase pass |
| `3931d4a6` | IC2 | Fix all 8 IC2 failures: OCP FP8 E4M3 `ref::EncodeRows`, replicated `kMlaKvPrep` in `planner/partition.cc`, and 2-lane/routed unit tests | `138/138` PASS across `format_test`, `reference_decode_test`, `planner_partition_test`, `qwen38_fast_test`, `routed_component_gpu_test`, `glm_mla_gpu_test` (0 skipped) |
| `a8e24ad3` | W1/W2 | EXL3 MoE prefill `MOE_TILESIZE_K=16` (2 CTAs/SM, 4-stage `FSTAGE_1BAR`, exact `TierSmemBytes` ~10–18 KiB), fused gate+up coop decode (`exl3_moe_coop_a_kernel`), `HALF=true` 0-SMEM wide GEMV | `mistral-small-4-119b-exl3-2.03bpw`: `4k_c1_prefill` **`+6.08%`** (`2165->2296 tok/s`), `1k_c4_decode` **`+8.35%`** (`180->195 tok/s`); `gemma-4-26b-a4b-exl3-2.54bpw`: C1 `+0.49%`, C4 `+0.09%` |
| `20c7f8d0` | W6 | Opt-in split-precision FP8 KV cache for `attention.mla` (`c_kv` OCP E4M3 + per-128-ch F32 scales, exact F16 `k_rope`; `llmp.flash_attn_ext.mla_fp8`, strictly OFF by default) | `glm-4.7-flash-mxfp4_moe`: **`-43.1%`** KV footprint, `decode_8k` **`+2.73%`** (`61.31->62.99`), `decode_32k` **`+9.53%`** (`42.79->46.87 tok/s`), `prefill_8k` `+0.21%` |
| `0abdf4af` | W1 | Unlock GGUF `GluPair`+`CompactPrequant` for all 9 remaining MMQ types (`E>=16`, `nbytes_shared <= smpbo`) and generalized routing-skew `ExpertColumnsOpt` (keeping `PairListJ=64`, 2 CTAs/SM) | `glm-4.7-flash-q8_0` `prefill_8k` **`+3.89%`** (`2949.8->3064.4 tok/s`); `kimi-linear-48b-q8_0` `prefill_8k` **`+2.04%`** (`2441.5->2491.3 tok/s`) |
| `5d7df2d1` | W3/W6 | Cooperative HTTP micro-batch coalescing (`CoopInflightGuard`, 5 ms window, zero C1 wait), balanced binary-tree Mamba-2 joined-prefill `Concat` + zero-copy `dt`/`gate` slices, fused NVFP4 MoE GEMV `prequant_out`/`prequant_in` | Qualifies 3 models (`n=3`/`n=4` ABBA): `nemotron-3.5-lightning-30b-a3b-nvfp4` (**`QUALIFIED`** `7 faster`/`1 parity`, `c4_decode 1.0282×`, `c2/c4_wall 1.0124×`/`1.0186×`), `qwen3.8-flash-next-modelopt` (**`QUALIFIED`** `8/8 faster`, `1.0437–1.3124×`), `qwen2.5-0.5b-instruct-exl3-4.0bpw` (**`QUALIFIED`** `7 faster`/`1 parity`, `1k_c4_decode 1.0262×`) |
| `7fc8fe00` | W1/W5 | `GdnChunkedKernel` coalesced gated-norm epilogue via `o_smem`, L2 `state_out` staging, precomputed `gam`/`dlast`, on-the-fly `Split()` (255→238 regs); `HcLoadInject4`/`HcMixBf16` fast paths | `chunk_gate` microbench **`-9.1%`** (`1.977->1.797 ms`); `prefill_8k`: `qwen3.8-flash-next-mlx` `+0.72%`, `qwen3.8-27b-nvfp4` `+0.86%` |
| `b30c60c0` | W1/W4 | Custom Blackwell `sm_121a` `cp.async` INT8 MMA kernels for `Q4_K` & `Q8_0` | Microbench vs GGML `mul_mat_q`: `Q4_K` up/down `+32.3%–45.6%`, `Q8_0` `+18.4%–24.6%`; `prefill_8k`: `qwen3.8-27b-q4_k_m` **`+8.8%`** (`1196.8->1301.7`), `glm-4.7-flash-q4_k_m` **`+4.4%`** (`3159.8->3299.4`), `gemma-4-12b-it-q8_0` **`+1.9%`** (`2486.3->2535.2`) |
| `3f65dfa5` | W1/W4 | Fuse MXFP8 MoE experts (`llmp.mxfp8.moe.experts`, 6-kernel prefill & fused GEMV decode) + import-time `kGateUp` scale-atoms relayout (`kInkling2MiniRelayouts` 88→96) | `inkling-2-mini`: `prefill_8k` **`+2.51%`** (`3408.5->3494.1 tok/s`), `decode_8k` `+0.90%`, `c1/c2/c4_wall` `+0.57%–0.85%` |
| `e3cce838` | W3/W6 | Scope Q8_0 8-row I16/vector override to `Phase::kScore`, cap `ffn.moe` parallel-branch overlap at `rows <= 4`, remove dead `MmvqPreparedExtended`, lift stale `qwen4exp` MTP wave caps | `mtp-gemma-4-26b-a4b-it` C2 **`+88.4%`** (6-cell decode screen `6/6 faster`; full 8-cell ABBA `w40d-mtp-gemma4-abba3b`: `prefill_8k 1.5387×`, `decode_8k 1.2759×`, `kUnresolved` on C1/C2/C4 decode), `mtp-gemma-4-31b-it` C4 **`+3.99%`** (full 8-cell ABBA **`QUALIFIED`** `7/8 faster`, `1/8 parity`), `qwen3.8-flash-next-modelopt-mtp-mia47172` C2 `+3.21%` / C4 **`+7.67%`** |
| `d05af4b7` | W1/W6 | State-aware `RowTableFitsResident` + 512 MiB PLE cache + resident `side.ngram`, `qwen4exp` default `.prefill_rows` 4096→8192, `HcMixBf16Kernel` rounded-only path (skips 2.08 GB dead MXFP8 writes/8K prefill), stage-local `RunChainedDraft` guard | `qwen3.8-flash-next-mlx` `prefill_8k` **`+17.5%`** mean (`2011->2364 tok/s`, peak `2438 tok/s` = `+21.2%`, GPU util `77%->90%`) |

### Measured Negative Findings & Rejected Directions (M3.7)

1. **Narrow-M adaptive NVFP4 MoE tiles (`Config32`/`Config64` transposed in `moe_cutlass.cu`, evaluated in `c30ad441`):** Isolated GEMMs measured `1.02×–1.08×`, but end-to-end `prefill_1k` dipped to `0.9898×–0.9948×` under power-law routing skew at `78%–89%` LPDDR5X weight-BW saturation (`Config128` already streams each expert's weights once for `m <= 128`). Dropped per Rule 11.
2. **1-shot UE4M3 quantization in `fp4_quant.cu` (evaluated in `31d30871`):** `0%` speed gain with a `10%` relative-RMS quality regression. Reverted.
3. **Early PDL on CUTLASS 4.8.1 `Sm120` Ping-Pong (evaluated in `798a8bd5`):** `Sm120` Ping-Pong disables `PREEXIT`, and manual `GDC` violates `tools/pdl_audit.py` ordering. Kept clean (0 findings).
4. **Prefill dual-lane branch overlap (evaluated in `606e41e8`):** Overlapping independent branches during large-row prefill regressed `-6.6%` due to GB10 L2 and SM contention; branch overlap is kept gated to `rows <= 16` (`kMaxBranchOverlapRows = 16`).
5. **Humming Case 3 W4A16 grouped decode (evaluated in `d2a3e3c2` and `75de59bf`):** After wiring the native `scale_atoms` baseline (`d2a3e3c2`), Humming initially won at `M=20..160` (`+25.4%` to `+34.1%`), but `75de59bf`'s 0-SMEM `Nvfp4GroupedVectorKernel<kAtoms, 1..4>` accelerated the native path `1.53×–1.74×` and beat Humming by **`1.10×–1.71×`** at every batch size, flipping all 4 Case 3 `Adopt` points to `Reject` ([m35-humming-screen](experiments/m35-humming-screen/README.md)).
6. **D-126 `bf16_rows` on `qwen3.8-flash-next-mlx` (evaluated in `7fc8fe00`):** Measured `mean_abs_dnll = 0.116` (`3.3×` over F12 bound); rejected and not applied.
7. **`PairListJ=128` (1 CTA/SM) for GGUF Q8_1 MoE pairs (evaluated in `0abdf4af`):** Regressed `-0.7%` to `-2.1%` on GB10 ABBA vs `PairListJ=64` (2 CTAs/SM); kept `PairListJ=64`.

### M3.7 Final Roofline & Self-Tuning Summary (2026-12-04)

#### Measured Hardware Ceilings & Final Rooflines Across All 3 NVIDIA Architectures

- **GB10 (`sm_121a` — `234.99 GB/s` pure read / `215.29 GB/s` copy, `85.4 TF` BF16-F32):**
  - **Decode rooflines (`90–98.8%` across all major formats):** `BF16` **`97.9%`**, `FP8` **`95.3%`**, `NVFP4` **`93.6%`**, `EXL3` **`93.3–98.6%`**, `PQ2_0` **`94.0%`**, `Q8_0` **`~96%`**, `Q4_K` **`93.0%`**, `AWQ` **`95.2%`**, `GPTQ` **`95.3%`**, `MXFP8/MXFP4` **`89–92%`**, and `IQ2/IQ3` weight kernels **`93–100%`**.
  - **Waves 24A–38 prefill, MoE, attention & recurrence wins:**
    - `gemma-4-e4b-it-q8_0`: **`+11.82%`** PF8K
    - `ornith-1.5-35b-a3b-q4km`: **`+9.74%`** PF8K / **`+5.0%`** C4
    - `gemma-4-26b-a4b-nvfp4`: **`+7.30%`** PF2K / **`+6.25%`** PF8K
    - `qwen3.8-flash-next-ud-iq3xxs`: **`+6.72%`** PF2K / **`+10.34%`** C4
    - `qwen3.8-flash-next-modelopt`: **`+6.10%`** PF8K
    - `qwen3.8-flash-next-mlx`: **`QUALIFIED`** in paired `n=3` ABBA (`PF8K 1.0772×`, `DEC8K 1.1589×`, `PPL 4.1761`; fleet total **`100/101 kQualified`**, `1 kUnresolved`, `0 kSlower`, `0 kUnmeasured`)
    - `inkling-2-mini`: **`+3.52%`** PF8K
    - `FA2 K128w`: **35/35** wins + analytical position masks + half-width `F16 Q` / `BF16 O`
    - `GdnChunkedKernel` & `SsmChunkedKernel`: zero-spill `TileMt`/`TileNp` (`0` local stack spills)
  - Round 16 audit confirmed genuine diminishing returns (`< ~1–2%` remaining recoverable headroom) with `0` production PDL violations across `13,617` functions.

- **RTX 3080 Ti (`sm_86` — `849.74 GB/s` pure read, 12 GB VRAM):**
  - **Final 6-model fitting-format scorecard (`MLX`, `GGUF`, `AWQ`, `NVFP4`, `GPTQ`, `FP8`; `EXL3`/`MXFP8`/large-MoE rooflines measured on GB10):** `C1` decode reaches `80.0%–85.1%` of pure-read BW (GDDR6X launch/reduction & software-FP4 floor):

| Model | Prefill (`PF2048`) | Decode `C1` | Decode `C4` | Notes |
| --- | --- | --- | --- | --- |
| `qwen35-4b-mlx4` | — | — | **`651.1 tok/s`** | **`+71.1%`** gain |
| `nemotron-9b-gguf` | — | **`110.9 tok/s`** (`85.1%` BW) | **`349.3 tok/s`** | Saturated GGUF hybrid |
| `qwen25-7b-awq` | — | **`126.3 tok/s`** (`82.8%` BW) | **`406.7 tok/s`** | Saturated AWQ |
| `llama31-8b-nvfp4` | — | **`112.8 tok/s`** (`80.0%` BW) | **`348.9 tok/s`** | Software FP4 fallback on `sm_86` |
| `mistral-7b-gptq` | **`3,892 tok/s`** | — | **`503.9 tok/s`** | GPTQ fast path |
| `qwen35-4b-fp8` | **`5,358 tok/s`** | — | **`387.1 tok/s`** | FP8 fast path |

- **RTX 4080 Super (`sm_89` — `714.29 GB/s` pure read, 16 GB VRAM):**
  - **Blind Step 1 → Step 2 → Step 3 progression:**
    - **Step 1 → Step 2:** Core capability-driven auto-adaptation brought `sm_89` online without SKU hardcoding.
    - **Step 3:** Added `kHwFp8` non-TMA FP8 `m16n8k32` (**`+29.0%`** `PF2048`), GPTQ/NVFP4 GLU fusion, `q8_0` KV (**`+31.4%`** `PF2048`, beating `f16` KV by **`+4.4%`**), and `fp8` KV (**`+52.36%`** `DEC8K C1`).
  - **Final 6-model fitting-format scorecard (`FP8`, `NVFP4`, `AWQ`, `GPTQ`, `MLX`, `GGUF`):**

| Model | Prefill (`PF2048`) | Decode `C1` | Decode `C2` | Decode `C4` |
| --- | --- | --- | --- | --- |
| `qwen35-4b-fp8` | **`8,542 tok/s`** | — | — | **`433.7 tok/s`** |
| `llama31-8b-nvfp4` | **`5,821 tok/s`** | **`92.1%`** BW | **`93.6%`** BW | **`89.9%`** BW |
| `qwen25-7b-awq` | **`5,048 tok/s`** | — | **`95.4%`** BW | **`91.7%`** BW |
| `mistral-7b-gptq` | **`4,492 tok/s`** | **`86.0%`** BW | — | — |
| `qwen35-4b-mlx4` | **`7,536 tok/s`** | **`213.3 tok/s`** | — | **`685.4 tok/s`** |
| `nemotron-9b-gguf` | **`4,043 tok/s`** | **`90.5%`** BW | — | — |

#### Cross-Platform Capability-Gated Dispatch

- Planner, selection, and capability dispatch flow through queried `execution::Feature` / `DeviceCapabilities` flags rather than hardcoded architecture numbers or SKU whitelists outside the central capability probe.
- Guarded permanently by the `(rung, priority)` monotonicity unit test and the `ARCH_GATING` lint rule in `tools/llmp_boundaries.py` (which enforces a strict downward-ratcheting `ARCH_GATING_ALLOWLIST` over remaining legacy launch-site guards in `sm86_kernels.cu`, `ggml/`, and `exl3/`, preventing any new runtime arch gating).

#### Adaptive Lossless Speculative Decoding & Unified Live Self-Tuning

- **Adaptive lossless speculative decoding (`AdaptiveDraftController`):** Dynamic draft-horizon control with overshoot probing beyond `K=5` and `C×K` concurrency/horizon harmonization delivers **`4.500×`** speedup on code/JSON workloads with **`0.0%`** overhead on prose.
- **Unified live self-tuning:** `RuntimeTuningStore` + expanded `kernel_autotune` unify bounded runtime micro-tuning and device/shape-derived tuning parameters across kernels and architectures.

## M3.8 Qwen4-35B-A3B Roofline & Shared Kernel Summary (2026-12-09, `HEAD 52d11ae8`)

All M3.8 Wave 1 (15 slices through `30887869`), Wave 2 (`03b885a3..ba7746a5`), Wave 3 (`2a74b3cc..1eb8c5e1`), Wave 4 (`43c47ef6..603c9c27`), and Wave 5 (`c9f674a7..52d11ae8`) slices landed in shared components, patterns, and capability-gated kernels (D-107). Verification at `52d11ae8`: `0` `ARCH_GATING` / boundary violations (`tools/llmp_boundaries.py`), `0` PDL violations across `14,973` functions in `llmp-runtime` (`tools/pdl_audit.py -arch sm_121a`), full `spark-b` `-LE 'models|timing'` green (**`5,872` passed [`4,901` CPU + `971` GPU], `0` failed, `5` verified skips**), and fresh `52d11ae8` `nsys` sanity re-profiles across all 6 Qwen4-35B-A3B formats on both Sparks (**`0`** `*Synchronize`, **`0`** `cudaFuncSetAttribute`, **`0`** `RouteDescriptorsOnlyKernel`, **`0`** `op_silu`, **`0`** `exl3_mgemm<8>`/`exl3_gemm<8>` on decode) — **jointly signed off as hardware-roofline complete**.

### Shared Kernel & Scheduling Wins (M3.8)

| Commit | Change (shared, capability-gated) | Measured Impact |
| --- | --- | --- |
| `e71a56ac` | `TapPoint::kLayerMixed` (`attn_mix` output at `tap_layer + 1`) for HC drafters + `1207` MTP fold fixes | `RadixArk NVFP4 + DFlash2` code AL `2.54 → 4.506` (`+52%` tok/s vs `kStreamMean`); native/GGUF `1207` MTP enabled |
| `5ba9a132` | Fuse BF16 `hc_up+hc_mix` (`Bf16GemmHcFoldKernel`, `GemvBf16HcFoldKernel`), decode `hc_down+hc_lo` (`GemvBf16Split kHcLo`), vectorized `HcPrepFast8` (`kBf16Mma`) | `Kenwaylabs` ABBA 8K prefill `5,610 → 5,917.5 tok/s` (**`+5.48%`**), 24-tok prefill **`+30.0%`**, `0` `HcMixBf16Kernel`/`HcLoKernel` launches |
| `96cc2e25` | Shared Block-FP8 MoE W8A8 TC prefill (`Fp8MmaGroupedPipeKernel`) & streaming GEMV decode (`Fp8GroupedVectorKernel`, `kHwFp8` / `kDeclaredFp8Inputs`) | `Official FP8` 8K prefill `2,331.5 → 3,986.2 tok/s` (**`1.71×`**), C1 decode `32.31 → 39.24 tok/s` (**`1.21×`**, `~91.5%` sust BW) |
| `019d81be` | `M=1..8` BF16 streaming GEMV/siblings (`Float16Vec256WarpPdlSiblingsKernel`, `STACK:0`) + NVFP4 MoE W4A16→W4A4 batch crossover (`kHwFp4 \| kBlockScaledMma`) | `RadixArk NVFP4 + DFlash2` C1 prose `47.67 → 54.47 tok/s` (**`+14.3%`**); HTTP C8 `163.2 → 173.77 agg tok/s` (**`+5.6–6.5%`**) |
| `ef984238` | Exact FP32 2×16 Schur-complement WY `GdnChunkedKernel` (`kC=32`, `40.4 KiB` SMEM, `0 B` spills, NMSE `3.3e-11`) + 4-way `QsaAttnPrefill4Kernel` (`F16`/`FP8`/`Q8_0`) + streaming `QsaSelectStreamKernel` | QSA prefill `141.83 → 106.68 ms` (**`1.33×`**), GDN `113.80 → 108.15 ms` (`1.05×`), `Kenwaylabs` ABBA 8K prefill `5,077.0 → 5,237.7 tok/s` (**`+3.17%`**) |
| `ecf2f050` | Shared `VerifyWidthSelector` decoupling block drafter (`B=8`) from bucketed target verify width `{0,1,2,3,5,7}` via `AcceptanceProfile` + OLS verify-cost fit | `Kenwaylabs + DFlash2` C1 prose `52.51 → 65.08 tok/s` (**`+23.9%`** vs fixed `K=7`, **`+17.6%`** vs plain), C1 code `74.57 → 75.03–84.19`, warm C4 `108.02 → 112.78` (`+4.4%`) |
| `04fbc48d` | General `{2,3,4,5,6,8}`-bit affine decode + `qwen4_moe` MLX norm fold + multi-part `HeadEmit` slicing | `MLX-4bit` zero-override end-to-end on GB10 (`3,606.7` 8K pf, `46.59` plain C1, `65.69` 8K dec / `61.27` C1 code `+MTP`) |
| `30887869` | Generalize Hyper-Connection prefill/decode fusion corridor to `F16` weights (`kF16Mma`) | `EXL3 4.17 bpw` 8K prefill `2,583 → 3,339.0 tok/s` (**`+29.3%`** @ `chunk=4096`) / `3,942 tok/s` (@ `chunk=2048`), C1 decode `57.6 → 59.62 tok/s` |
| `03b885a3` (W2-5) | Overlapped paged-PLE prefetch across chunks + discrete-GPU `StartupBudgetCap` | `wsl` RTX 4080 Super (`sm_89`, 16 GB) `EXL3 2.65 bpw` (`budget_gib=0`) auto-pages 20.8 GB PLE to `0 B` VRAM: 4K pf `4,037.8 → 5,486.2 tok/s` (**`+35.9%`**), C1 dec `88.89 → 96.6–98.0 tok/s` (**`+8.7–10.2%`**) |
| `52a7eca6`, `e2211b60`, `d52ce415` (W2-1/1b) | L2-resident HC corridor strip-mining + 8-wide `MoeCombineSortedHcPrepFast8` + tiled `physical_steps` merging & F16 `HcNormPost` guard | Cuts HC/MoE DRAM traffic across all Qwen4 formats (contributes to `Kenwaylabs` `6,148`, `RadixArk` `5,772`, `Official FP8` `5,262` warm 8K pf) |
| `a51d2214`, `cb3a5e64` (W2-2/9) | Block-FP8 MoE 2-CTA/SM pipelining + sorted inline-quant corridor + `bf16_moe_down` numerical evidence for `kFp8Scaled`/`kQ8_0` | `Official FP8` (100% lossless FP16 KV) 8K pf `4,866 cold / 5,262 warm tok/s` (beats Mia TensorFold Zig's lossy `5,198`), C1 `39.5 tok/s` (**`92.1%`** BW) |
| `97f33fcd`, `02acbd19` (W2-3/11) | EXL3 MoE prefill L2 sub-chunking, descending `order`, F16 scratch + disable mul1 heavy MoE tier & high-bit EXL3 decode dispatch tuning | `EXL3 4.17 bpw` default `chunk=4096` 8K pf `3,065 cold / 3,875–3,896 warm tok/s` (**`1.044×` `[1.024, 1.065]` QUALIFIED `faster`** vs ExLlamaV3 v1.7.1 `3,712`), C1 `60.34 tok/s` (`0.995×`) |
| `608eb073` (W2-4) | GDN chunked SMEM staging (**`1.16×`**) + capability-gated 2-CTA cluster split | Shared `1.16×` GDN chunked prefill speedup across all Qwen4 formats (`0 B` spills) |
| `d230aea0` (W2-6) | NVFP4 `BM=64` fused GLU+quant with CUTLASS-swizzled scales + L2 gate | `Kenwaylabs` 8K pf `5,541 cold / 6,148 warm` (**`1.54×`** Ferrite v6), C1 `56.5` (`88.8%` BW); `RadixArk` `5,187 cold / 5,772 warm` (**`1.45×`** Ferrite v6), C1 `41.7` (`89.7%` BW) |
| `e2b41a29`, `730b3468` (W2-7/10) | Generalize `AffineGroupedPipeKernel` + `AffineGroupedVector` / `AffineBf16OffsetM1` decode to `{4,5,6,8}`-bit | `MLX-4bit` 8K pf `3,607 → 4,498 cold / 4,959 warm tok/s` (**`+37.5%`**), C4 Agg **`103.7 tok/s`** (`+6.5%` from W2-10) |
| `d334f38e` (W2-8) | Qwen4 multimodal `side.ngram` media rows, multi-part typed encoders, and F16 `conv.spatial` | End-to-end GB10 ViT GPU parity verified vs `llmp-llamacpp-reference:20261207` across GGUF (`mmproj`), Official FP8, and EXL3 Trellis |
| `ba7746a5` (W2-12) | Mixed-quant `hc_attn` fusion (`-339 ms`) + `Q80Int8MmaKernel` tuning + `kPreparedI16ProductGlu` | `GGUF Q4_K_M` 8K pf `3,297 cold / 3,605 warm` (**`2.42×`** `llama.cpp`), C4 Agg `168.9`; `GGUF Q8_0` 8K pf `3,435 cold / 3,737 warm` (**`+19.0%`** vs pre-W2-12 `3,140`, **`+34.1%`** vs pre-W2 `2,786`), C1 `55.7` (`89.6%` BW) |
| `2a74b3cc` (W3-1) | Lower `ProductPolicy::compact_expert_min_rows` `2048 → 256` + register `Q5_K` `bf16_moe_down` numerical evidence | `UD-Q4_K_XL` 8K warm prefill `2,994 → 3,195 tok/s` (**`+6.7%`**, `40/40` fused GLU, `0` standalone `ggml.swiglu`) |
| `3781a01b` (W3-2) | Separate discrete-GPU `"host"` catalog domain for host-pinned PLE landing/cache buffers + capability-gated Ada `sm_89` FP8 corridor tolerance | `wsl` RTX 4080 Super (`sm_89`, `budget_gib=0`): `ModelRunner::Setup()` succeeds at all chunks `4096/2048/1024` (`max_slots=4`); `fp8_moe_gpu_test` **`9/9 PASS`** on `sm_89` |
| `82a878ae` (W3-5) | 4-deep HC decode prefetch, 128-thread `GemvBf16HcFoldKernel`, vectorized `HcLoadInject8<kGeneric>` | `hc_down` **`233.4 GB/s`** (**`99.3%`** GB10 ceiling); `GemvBf16HcFoldKernel` **`235.8 GB/s`** at `t=1`, **`+5.4%`** at `t=4` |
| `b4f21648` (W3-3) | Non-coop PDL `128`-col `K=8` `exl3_gemv_128_pdl` + wave-balanced `CTA_WK=4` `exl3_moe_coop` | **`EXL3 4.17 bpw` formally D-142 `QUALIFIED`** (`n=3` ABBA `tools/parity_gate.py --equiv-bound 0.01`, `rc=0` vs `ExLlamaV3 v1.7.1`): `prefill_8k_warm` **`1.0359×`** (`3,844–3,882` vs `3,683–3,754`), `decode_c1_vs_ctx0` **`1.0250×`** (`62.11–62.29` vs `59.62–61.26`), `decode_c1_vs_ctx256` **`1.0238×`**, `C4 Agg` `167.82 tok/s` |
| `1eb8c5e1` (W3-4) | Zero-SMEM streaming warp + intra-CTA Warp-K-Reduce 8-bit affine decode | **`MLX-4bit` C1 plain decode jumped `+31.1%`** (`45.0 → 58.98 tok/s`, **`77.7–79.0%`** of 235 GB/s overall; 8-bit dense kernels **`~92–94%`** of 235 GB/s), 8K warm pf `4,608 tok/s`, `C4 Agg` `103.89 tok/s` |
| `43c47ef6` (W4-3) | Pre-draft `VerifyWidthSelector` + separate `plain_ms` cost model | `Kenwaylabs + DFlash2` warm C4 Agg jumped `100.4 →` **`130.46 tok/s`** (**`99.4%`** of plain `131.2`, eliminating the `-23.5%` C4 regression) |
| `7c418142` (W4-4) | PDL on all 5 grouped routing kernels (`0` violations) + fused `down_proj` descriptor emission in `RouteKernel` | Eliminates `40` `RouteDescriptorsOnlyKernel` launches/tok across MLX and Official FP8 |
| `c1dfea09` (W4-2) | Capability-gated `PairListJ = 128` for custom `STACK:0` `128×128` INT8 MMA `Q4K`/`Q5K`/`Q6K`/`Q80` routed MoE GLU | ABBA **`+0.67%`** `Q4_K_M`, **`+0.97%`** `UD-Q4_K_XL`, **`+1.69%`** `Q8_0` |
| `ba8b9dae` (W4-1) | Extend zero-SMEM 8-bit streaming warp + Warp-K-Reduce decode to `M = 2..8` + `kWidth = 8` for 5-bit MoE (`K <= 512`) | `MLX-4bit` C4 Agg jumped **`+39.0%`** (`103.9 →` **`135.9` cold / `144.41 tok/s` warm**); `+MTP` code jumped **`+19.4%`** (`63.0 →` **`75.21 tok/s`**, prose `66.33`, 8K decode `83.38`) |
| `603c9c27` (W4-5) | Generalize `exl3_gemv_128_pdl` to `K = 6/8` and narrow `M = 1..8` + `fused_gu` `ksplit_a >= 1` + 3× faster partial `rotate_chunk` | `EXL3 4.17 bpw` C1 decode **`62.51–62.58 tok/s`** (**`1.032×`** `ExLlamaV3 v1.7.1`), **C4 Agg `170.59 tok/s`** (`162.01` wall) |
| `c9f674a7` (W5-1) | EXL3 partial-K slice rotation in `exl3_gemv_128_pdl` (`0022-llmp-m38-exl3-pdl-partial-k-rot.patch`), compact per-CTA `sh_A`, full `M <= 8` gate (`190/190` 8-bit projs at `M = 4`, `0` `exl3_mgemm<8>`/`exl3_gemm<8>`) | `EXL3 4.17 bpw` ABBA C1 `62.36 →` **`63.17 tok/s`** (**`+1.30%`**, `62.68` single-run), C4 Agg `169.88 →` **`172.92 tok/s`** (**`+1.79%`**, wall `+2.19%`, **`176.17`** decode-only) |
| `fd525c0f` (W5-2) | Memoize `cudaFuncSetAttribute` via `PerDeviceMaxSmem` (`src/kernels/device/cuda_smem_cache.cuh`) across 23 sites including all 5 CUTLASS 3.x adapters | **`cudaFuncSetAttribute = 0` calls / `0 ms`** across all warm 8K runs |
| `52d11ae8` (W5-3) | L2-tiled HC corridor prefill for quantized GGUF and affine weights (`llmp.gemm.bf16_q`, `llmp.gemm.bf16_q.hc_fold`, `HcInjectKind::kQ8_0`, `DequantAffineToHalfKernel<HalfT>`) | `GGUF UD-Q4_K_XL` warm 8K pf (`7,903–7,904`-tok ABBA) `3,163.6 →` **`3,864.5 tok/s`** (**`1.222×`**, **`+22.2%`**, `-453 ms` TTFT; **`4,039.3`** final `52d11ae8` run vs `3,293.9` at `603c9c27`, `+22.6%`; `HcMixVec+HcNormBf16In` `275.4 → 2.15 ms`); `GGUF Q4_K_M` (`7,903–7,904`-tok ABBA) `3,761.8 →` **`4,203.1 tok/s`** (**`1.117×`**, **`+11.7%`**, `-221 ms` TTFT; **`4,336.7`** final `52d11ae8` run vs `3,912.3` at `603c9c27`, `+10.8%`; `HcMixVec+HcNormBf16In` `133.9 → 1.11 ms`); `MLX-4bit` (`7,904`-tok ABBA) `4,213.9 →` **`4,278.7 tok/s`** (**`+1.5%`**; **`4,451.4`** median on `8,108`-tok bench prompt; `HcMixBf16` `158` calls `106.8 ms` → `4` calls `1.21 ms` final-norm head only) |

### Measured GB10 Throughput & Layer-1 Roofline Across All 7 Qwen4-35B-A3B Checkpoint Formats

All runs below are 100% lossless, zero-override native `llmp-runtime` executions on GB10 (`spark` / `spark-b`, `cb3a5e64`..`52d11ae8`, FP16 KV, 7,903–7,911-token 8K prefill with `reused=0` unless explicitly noted as the `8,108`-tok bench prompt, 256-token C1 prose/code, 4×128-token C4 HTTP batch). Both **`GGUF Q4_K_M`** (`llama.cpp b13043`) and **`EXL3 4.17 bpw`** (`ExLlamaV3 v1.7.1`) are formally D-142 `QUALIFIED` (`n=3` interleaved ABBA, `tools/parity_gate.py --equiv-bound 0.01`, `rc=0`); fresh `52d11ae8` `nsys` sanity re-profiles across all 6 GPU-profiled formats on both Sparks are **jointly signed off as hardware-roofline complete**. Formal `n >= 3` ABBA reports for the remaining formats and `src/runtime/approvals.cc` registration (once v1 artifacts are published to the standing store) remain open.

| Checkpoint Format & Mode | Commit / Host | 8K Prefill Cold / Warm (tok/s) | C1 Prose (tok/s, BW %) | C1 Code (tok/s) | C4 HTTP Agg (tok/s) | Notes / Matched Reference Delta |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **GGUF `Q4_K_M`** (plain) | `52d11ae8` / `spark` | `3,297` (`ba7746a5`) / **4,203.1** ABBA (**4,336.7** final `52d11ae8`) | **62.8** (`1.13×`) | **62.8** | **168.9** | **QUALIFIED** (`n=3` ABBA `rc=0` vs `llama.cpp b13043`: `2.05×` `[2.01, 2.09]` pre-W2-12, `2.42×` pf post-W2-12); W5 `52d11ae8` lifts `7,903–7,904`-tok ABBA `3,761.8 → 4,203.1` (**`1.117×`**, `+11.7%`, `-221 ms` TTFT; `4,336.7` final `52d11ae8` run vs `3,912.3` at `603c9c27`, `+10.8%`; `HcMixVec+HcNormBf16In` `133.9 → 1.11 ms`) |
| **GGUF `Q4_K_M` + `mtp-Q8_0`** | `ba7746a5` / `spark` | — | `94.65` (W1) | **104.7** | — | **`1.94×`** vs `llama.cpp` plain code |
| **GGUF `Q8_0`** (plain) | `ba7746a5` / `spark-b` | **3,435 / 3,737** | **55.7** (`89.6%`) | **55.7** | **110.1–113.5** | **`+19.0%`** over pre-W2-12 (`3,140`) / **`+34.1%`** over pre-W2 (`2,786`); `+1.69%` in `c1dfea09` |
| **GGUF `UD-Q4_K_XL`** (plain) | `52d11ae8` / `spark` | `2,786` (W2) / **3,864.5** ABBA (**4,039.3** final `52d11ae8`) | **61.2** | **61.2** | **152.4–152.9** | W5 `52d11ae8` lifts `7,903–7,904`-tok ABBA `3,163.6 → 3,864.5` (**`1.222×`**, **`+22.2%`**, `-453 ms` TTFT; `4,039.3` final `52d11ae8` run vs `3,293.9` at `603c9c27`, `+22.6%`; `HcMixVec+HcNormBf16In` `275.4 → 2.15 ms`); `40/40` fused GLU (`0` standalone `ggml.swiglu`) |
| **Official FP8** (plain, lossless FP16 KV) | `cb3a5e64` / `spark` | **4,866 / 5,262** | **39.5** (`92.1%`) | **39.5** | **107.2–108.7** | **Beats Mia TensorFold Zig's lossy `5,198` pf**; matches Mia C4 (`100.3–109.2`) |
| **Official FP8 + `1207` MTP** | `cb3a5e64` / `spark` | — | **64.4** | **66.0** | — | Beats Mia TensorFold Zig prose (`48.1–54.2`) |
| **Official FP8 + `DFlash2`** (`kLayerMixed`) | `cb3a5e64` / `spark` | — | **51.0** | **62.4** | `126.1` (W1) | Lossless FP16 KV |
| **RadixArk NVFP4** (plain) | `cb3a5e64` / `spark-b` | **5,187 / 5,772** | **41.7** (`89.7%`) | **41.7** | **114.6** | **`1.45×`** Ferrite-Qwen4 v6 (`3,982`) pf |
| **RadixArk NVFP4 + `1207` MTP** | `cb3a5e64` / `spark-b` | — | **65.0** | **66.9** | **123.3** | `89.7%` plain BW base |
| **Kenwaylabs NVFP4+FP8-Attn** (plain) | `cb3a5e64` / `spark-b` | **5,541 / 6,148** | **56.5** (`88.8%`) | **56.5** | **131.2** | **`1.54×`** Ferrite-Qwen4 v6 (`3,982`) pf; beats Ferrite plain C1 (`54.9`) |
| **Kenwaylabs + `DFlash2`** (adaptive) | `43c47ef6` / `spark-b` | — | **64.8** | **81.9** | **130.46** | Pre-draft `VerifyWidthSelector` + `plain_ms` (`+14.7%` prose / `+45.0%` code vs plain; C4 **`99.4%`** of plain `131.2`) |
| **EXL3 `4.17 bpw`** (plain, `chunk=4096`) | `c9f674a7` / `spark` | `3,065` (W2) / **3,844–3,882** (`b4f21648`) | **63.17** ABBA (`62.68` single) | **63.17** | **172.92** ABBA (**176.17** dec-only) | **QUALIFIED** at `b4f21648` (`n=3` ABBA `rc=0` vs ExLlamaV3 v1.7.1: `prefill_8k_warm` **`1.0359×`**, `decode_c1_vs_ctx0` **`1.0250×`**, `decode_c1_vs_ctx256` **`1.0238×`**); W5 `c9f674a7` lifts ABBA C1 `62.36 → 63.17` (**`+1.30%`**) and C4 Agg `169.88 → 172.92` (**`+1.79%`**, wall `+2.19%`, `190/190` 8-bit projs at `M=4`, `0` `exl3_mgemm<8>`/`exl3_gemm<8>`) |
| **MLX-4bit** (plain / `+MTP`) | `52d11ae8` / `spark-b` | `4,498` (W2) / **4,278.7** (`7,904`-tok ABBA) · **4,451.4** (`8,108`-tok bench) | **58.98** (`77.7–79.0%`) / **66.33** (`+MTP`) | **58.98** / **75.21** (`+MTP`) | **135.9 cold / 144.41 warm** | W5 `52d11ae8` lifts `7,904`-tok ABBA warm 8K pf `4,213.9 → 4,278.7` (**`+1.5%`**, `HcMixBf16` `158` calls `106.8 ms` → `4` calls `1.21 ms`); **`+31.1%`** C1 plain (`45.0 → 58.98`, 8-bit dense **`~92–94%`** BW); **`+39.0%`** C4 Agg (`103.9 → 135.9/144.41`); **`+19.4%`** `+MTP` code (`63.0 → 75.21`, 8K dec `83.38`) |

### Cross-GPU Validation (`wsl` RTX 4080 Super `sm_89`, 16 GB, `3781a01b`) & Resolved Wave 2 Follow-Ups

- **`EXL3 2.65 bpw` (`budget_gib = 0`):** `StartupBudgetCap` auto-paged the 20.8 GB PLE to `0 B` VRAM on the 16 GB discrete GPU, lifting 4K prefill **`4,037.8 → 5,486.2 tok/s` (`+35.9%`)** and C1 decode **`88.89 → 96.6–98.0 tok/s` (`+8.7–10.2%`)**. In `3781a01b`, separating host-pinned PLE landing/cache buffers into a dedicated `"host"` catalog domain resolved the discrete-GPU startup cap issue so `ModelRunner::Setup()` succeeds at all chunks (`4096/2048/1024`, `max_slots=4`, `budget_gib=0`).
- **Focused `sm_89` GPU unit tests:** `decode_gpu_test --gtest_filter="*AffineGrouped*"` **`8/8 PASS`**; `fp8_moe_gpu_test` **`9/9 PASS`** (`3781a01b` capability-gated Ada `sm_89` FP8 corridor tolerance).
- **All 4 Wave 2 follow-ups closed in Wave 3:** (1) `EXL3 4.17 bpw` C1 decode (`b4f21648`, formally D-142 `QUALIFIED` at `1.0250×`); (2) `MLX-4bit` C1 plain decode (`1eb8c5e1`, `+31.1%` to `58.98 tok/s`, `77.7–79.0%` BW overall / `~92–94%` on 8-bit dense); (3) `UD-Q4_K_XL` `Q5_K` `bf16_moe_down` evidence + routed `gate+up` GLU (`2a74b3cc`, `+6.7%` warm pf, `40/40` fused GLU); (4) discrete-GPU `SetupRowTables()` host-pinned PLE domain (`3781a01b`).

### Matched GB10 Reference Baselines (`spark`, same ~7,904-token prompt + 256-tok prose/code)

| Reference Engine | Checkpoint | 8K Prefill | C1 Prose | C1 Code | C4 Decode |
| --- | --- | ---: | ---: | ---: | ---: |
| **Ferrite-Qwen4 v6** (plain) | `RadixArk NVFP4` | 3,982 tok/s | 54.9 tok/s | 54.9 tok/s | 136.9 tok/s |
| **Ferrite-Qwen4 v6** (`+DFlash2`) | `RadixArk NVFP4` | 3,975 tok/s | 77.2–83.4 tok/s | 109.0–111.4 tok/s | 180.3–184.6 tok/s |
| **Mia TensorFold Zig** (`+DFlash2`) | `Official FP8` | 5,198 tok/s | 48.1–54.2 tok/s | 66.9–73.2 tok/s | 100.3–109.2 tok/s |
| **llama.cpp b13043** (plain) | `GGUF Q4_K_M` | 1,552 tok/s | 53.7 tok/s | 53.9 tok/s | — |
| **ExLlamaV3 v1.7.1** (plain) | `EXL3 4.17 bpw` | 3,712 tok/s (ABBA; 3,659 W1) | 60.63 tok/s (ABBA; 58.7–60.0 W1) | — | — |

## M3.10 Text LLM & Drafter Fleet — Waves 4A–4H & Untied Embedding Paging (2026-12-10 – 2026-12-11)

Shared kernel, scheduler, and memory-paging improvements landed across M3.10 Waves 4A–4H (`14075e61..67cb55f0`), qualifying 22 new checkpoints/drafters plus `mtp-gemma-4-26b-a4b-it` (`kUnresolved -> kQualified`) on GB10 (`spark`, `spark-b`) and lifting discrete-GPU (`sm_86`, `sm_89`) utilization:

| Wave / Commit | Shared Mechanism | Measured Impact |
| --- | --- | --- |
| **Wave 4A** (`14075e61`) | Fix sampled `fill_verify` storm, batched `shortconv` commit, and DSpark `adaptive_verify`; `kVerify` `lane_scratch` probing + 256-aligned ring cells (`cae5171c`) | Qualifies `LFM2.5-8B-A1B`, `MiniCPM5-15B-A2.5B + DSpark`, `Gemma-4-26B Q8_0`, and `Ternary-Bonsai-27B PQ2_0 + DSpark` (`7.336×` C1 / `2.284×` C4) |
| **Wave 4B** (`6ebe614d`) | Fix FA2 OOB NaN, Clef C4 retention/coalescing, and `sm_86`/`sm_89` `PQ2`/`Q8` decode roofline; YaRN RoPE magnitude cancellation for `plain_softmax` MLA (`9963d20a`) | Qualifies `Clef-Flash Q8_0` (`1.179×/1.115×/1.083×` C1/C2/C4) & `MiniCPM5-15B-A2.5B Q8_0`; `sm_86` `Granite-4.2-8B` `85.5%` BW (`81.4` C1), `Bonsai PQ2 + DSpark` `158.2` C1, `LFM2.5 + DSpark` `442.0` C1 / `891.9` C4 |
| **Wave 4C** (`5d805959`, `98cc8ae2`) | NVFP4/MoE/BF16/VecQ occupancy tuning + MLA split-KV; 8K long-context prewarm bucket, hybrid suffix-chaining, eager `steady_mark`, and drafterless `history_only` plain calibration (`66baa06f`) | Qualifies **`mtp-gemma-4-26b-a4b-it`** (`5/5` blocks, `8/8` `faster`: `1.778×` pf8k, `1.067×` dec8k, `1.680×/1.564×/1.138×` C1/C2/C4) and **`Mistral-Small-4-119B NVFP4 + EAGLE`** (`1.145×` pf8k, `1.285×` dec8k, `1.400×/1.384×/1.176×` C1/C2/C4) |
| **Wave 4D** (`734dd46b`) | Fix `LiLiCorr` 131K `SoftMax`/`TopK`, Mamba-2 verify `Cont`, and `history_only` plain calibration | Unblocks `Bolt + LiLiCorr` 131K vocabulary correctness and stabilizes hybrid Mamba-2 verification |
| **Wave 4E** (`f1f3aa24`) | `Q16_0` `ScanColumns`, BF16 split-K/`HcFold`, `Fp8Scaled`/NVFP4 MoE tuning, and prewarm/uniform verify | Re-qualifies `Gemma-4-26B/31B NVFP4` and `Gemma-4-12B Q8_0` on GB10 |
| **Wave 4F** (`8f129ce4`, `64ecd113`) | Gate conditional graphs, fix prewarm/hybrid/history scheduling & Clef SMEM zero-fills; fuse Mamba-2 verify/commit `dt+gate`, fix `RunMoeGemv` `pair_tokens` & `Fp8`/`Nvfp4` row thresholds | Qualifies `Gemma-4-E2B/E4B Q8_0`, `MTP-12B`, and `MTP-E2B` |
| **Wave 4G** (`7d540168`) | Fix GGML `flash_attn_ext_f16_process_tile` tile-end `__syncthreads()` WAR race (`RE-096`, patch 0030), `target_history` verify padding, and Stage-1 catch-up chunking | Eliminates intermittent `Clef-Q8_0` non-finite logits and qualifies **`Clef-Q8_0`** (`n=5` ABBA, `1.025×/1.093×/1.086×`), **`MTP-31B`**, and **`MTP-E4B`** (Gemma 4 fleet `13/13` `QUALIFIED`) |
| **Untied `embedding.token` `rows_on_demand`** (`882c0771`) | Budget-aware `rows_on_demand` host-VMM paging for untied `embedding.token` tables (generalizing the PLE row-table pager) | Keeps large untied embedding tables off VRAM when GPU budget is tight (`0 B` VRAM for paged rows) without affecting resident-budget performance |
| **Wave 4H** (`579ff62e`, `ec520575`) | Restrict `Predict` verify widths, prewarm doubled prefill/catch-up, 8K cold-start & `uses_side_rows` conditional guard; fix greedy `fill_verify` kept-filler & prewarm priority | Qualifies **`Qwen4-35B-A3B Q8_0` (`h=15`)** (`3.454×` pf8k, `1.215×/1.377×/1.169×` C1/C2/C4), **`Q8_0 + MTP`** (`3.556×` pf8k, `1.132×/1.535×/1.830×`), and **`NVFP4 + DFlash2`** (`1.133×` pf8k, `1.622×/1.280×/1.088×`) |

### M3.10 Closeout Roofline & Multi-Slot Speculation Entries (2026-12-12)

| Commit(s) | Shared Mechanism (capability-gated) | Measured Impact |
| --- | --- | --- |
| `f0f23a0b` | `Q4_0–Q5_1` on-chip 3-stage `cp.async` INT8 MMA prefill (`Q40Q51Int8MmaKernel`), expanded fused MMQ GLU, `MmqGluProduct` & prefill cap fixes | **`1.84×–2.07×`** vs `ml-drift` on `sm_86`, **`113–117 TFLOPS`** on `sm_89` |
| `998c483a`, `0d6b53bc` | Capability-gated `PrefersVectorDecode128` + `FlashAttnVec256Selected` and SM-scaled `Float16Vec256` | Closes small-model & mid-N decode headroom across `sm_86`, `sm_89`, and GB10 without architecture hardcoding |
| `9c8f1519` | `Encoding::kQ4_0` `kQ8VectorReduction` numerical evidence receipt | **`+10.3%`** on `qwen3-0.6b-q4_0` (`sm_86`), **`+6.5–7.8%`** on GB10 |
| `10ab77fb` | Multi-owner absorbed MLA decode attention (`MlaMmaSplit` + `Combine`) | **`-252`** kernel launches/step, **`-1.34 ms/step`** on `Mistral-4` C4 |
| `0d6b53bc`, `4e08256c`, `cde0c15a`, `804a1df7`, `fdb5da83` | NVFP4 `vector_glu` `Regions=2`, `Nvfp4SplitOutsSafeKernel` `STACK:0`, all-zero row bitmask (skipping false FP64 fallback), `8` CTAs/SM (`6` CTAs/SM for `Cols=4` `STACK:0`), `Fp8PerTensorSplitOutsKernel` `8` CTAs/SM, and `GemvExperts` 2-pass `3` CTAs/SM | Qualifies **`Mistral-Small-4-119B-NVFP4` (`h=0`)** (`1.002×` C4 at **`222.7 GB/s`**, `1.190×` pf8k, `1.105×` dec8k, `1.109×/1.029×` C1/C2, C4 wall `1.003×`) |
| `8b59720e`, `4b696ba2` | `VerifyWidthSelector` nearest-band fallback, multi-slot plain-first calibration, C2/C4 compact cold-start, and `ResetProbeState` backoff preservation | Qualifies **`Nemotron-3.5-Bolt-24GB + LiLiCorr`** (`1.074×` pf8k, `2.797×` dec8k, `3.601×/1.576×/1.084×` C1/C2/C4, C4 wall `1.024×`) and lifts `Lightning + DSpark` to `faster` on `pf8k`/`dec8k`/`c1`/`c2` (`c4 0.940×` `kSlower` isolated to `0.84 ms/step` tap injection) |

## GLM-5.3-Flash EXL3 + DFlash2 GB10 Roofline Waves (2026-12-13 – 2026-12-14, `HEAD bc76bbbb`)

Shared capability-gated kernels, planner fusions, D-126 numerical qualifications, opt-in import transcoding, and speculative-scheduling improvements landed across Waves W7.5–W15.1 (`7faa7376..bc76bbbb`) for `glm5_next` (`attention.kda`, NoPE `attention.mla` + lightning indexer, `hc.mix` Sinkhorn Hyper-Connections, `ffn.moe` EXL3 Trellis) and `dflash2` block drafting:

| Commit(s) | Shared Mechanism (capability-gated) | Measured Impact |
| --- | --- | --- |
| `7faa7376`, `8aa44299`, `31a703c6`, `d6b7a067`, `0714ebf8` (W7.5) | EXL3 `ReconMxfp8` + CUTLASS MXFP8 dense prefill (`product.mxfp8_input`, 90 sites / 258 matmuls), `PromptMoE` FP8 E4M3 `m16n8k32` 1-wave prefill (`product.selected_mxfp8_input`, 42 MoE layers), coalesced 8-lane `QuantizeInputMxfp8` + sibling MXFP8 sharing | D-126 Q-gate PASS ([glm53-w75](experiments/glm53-w75-exl3-fp8-prefill-qgate.md): `-0.393%` ΔPPL on `8K_natural`, `90.53%` argmax matching Mia `90.93%`); `PromptMoE` `-27%` (1-wave); clean 8K uncached prefill `6.424 s → 5.623 s` (`1,275.2 → 1,456.8 tok/s`, **`1.142×`**) |
| `618862ee`, `18214ff8`, `482cb79a`, `e0b46cf2`, `81ebf5ee` (W10) | Sinkhorn HC BF16 residual carry (`hc.sinkhorn_bf16_residual_carry`, 88 sites, compacted corridor placement) + F16/BF16 router `CUBLAS_COMPUTE_32F_FAST_TF32` at `M >= 17` (`product.tf32`, 42 sites) | D-126 Q-gate PASS ([glm53-w10](experiments/glm53-w10-bf16-corridor-tf32-router-qgate.md): `+0.253%` ΔPPL on `8K_natural`, `90.19%` argmax); `CorridorPrefillVec4Kernel` `627.94 → 412.71 ms` (**`-215.2 ms`**), `+0.50 GiB` room; router `72.58 → 32.75 ms` (**`-39.8 ms`**, `2.1×`); clean 8K prefill **`5.021 s` (`1,631.6 tok/s`)** |
| `9b7ec457`, `63408546`, `b2fc7618`, `c9d3fa75` | EXL3 5-bit `uint4` and 6-bit zero-SMEM 4-CTA `Gemv128Pdl` + `T=2` `MoeCoop ks=1` + `M=1` 12288 sibling PDL GEMV + fused `IndexerSparseMask` (`6×`) + `TransposedW` 256T + EXL3 F16 PPL-cliff fix + PromptMoE PDL `__syncthreads()` fix | Eliminates EXL3 F16 PPL cliff and PDL race; accelerates C1/C2 decode and sparse indexer masking |
| `8f9eea18` | `PromptMoE` in-place accumulate-out (`y_init` zero-memset elimination) | Skips `28 ms` of `cudaMemsetAsync` + `y_add` on 8K prefill |
| `3a96e62e`, `89dd9cef`, `1f6b1ea0`, `6972404d` | Fused `GdnConv+KdaDecayChunkNormGate` + `KdaOwnersStepFused` + zero-copy strided `w_vb` | `KdaDecayChunkNormGate` **`-90 ms`**, fused `GdnConv+KdaDecayChunkNormGate` **`-232 ms`**, zero-copy strided `w_vb` **`-53 ms`** on 8K prefill |
| `3e68c222`, `f45b0af2`, `dfa93608` | Fused `SwiGluClamp→MXFP8` (`-45 ms`) + direct MXFP8 emission from `KdaConvDecayChunkNormGate` (`34` sites) and `CorridorPrefillVec4Kernel` (`modes 1–4`, `f16_normed` & `dual_normed`, `87` sites) via `x_already_quantized` | Eliminates `119 + 87 = 206` `QuantizeInputMxfp8Kernel` launches per 8K prefill step with bit-exact `mxfp8_from_f16` conversion |
| `88879d96` | Capability-gated 2-CTA CUDA-Graph L2 side-stream prefetch for C1 | Overlaps next-layer weight residency into L2 on GB10 without architecture hardcoding |
| `1b012a8b` (W13) | Position-invariant `CompressorBlockParameter` across `past % ratio` + `CompressedReadCellPad` alignment, default-on `capture_first_phases` (`kVerify\|kDraft\|kDecode`) + C1 `b=5` / `w=3` prewarm, disable per-slot history preemption for parallel block drafters at `C >= 2`, and cuBLAS routing for strided-batched F16 `w_vb` (`M >= 2`) | Eliminates `~6.2 s` of live CPU plan lowering and eager verify/draft thrashing in DFlash2 Arm B and accelerates batched `w_vb` |
| `574710c1`, `f66bb0d7` (W14) | Lift `mla_fp8` to `M <= 64`, enable sparse DSA absorbed `mma_mla` (`D=576/512`) with `CpAsync16Pred`, and enable `kVerify` L2 prefetch | Brings 8K prefill to `1,819–1,835 tok/s` (`0.9969×` vs Mia `1,816–1,837 tok/s`, beating Mia `r1` in 2/3 blocks) and accelerates sparse MLA verify/decode |
| `215c0219`, `87a95daf` (W14) | GLM-5 `--no-thinking` (`enable_thinking: false`) support + opt-in `--transcode q4_k` / `q4_0` selective 4-bit DFlash2 import transcode + tail prefill split elimination | Matches Mia's `--no-thinking` evaluation contract and cuts DFlash2 draft weight bandwidth via selective `Q4_K` transcoding (`902e0427`) |
| `fb27d283`, `2f7de20c` (W14) | Multi-owner `kVerify` KDA fusion (`GdnOwnersMatch`) + deferred zero-stall `JoinL2Prefetch` (`L2PrefetchKernel`) with `4 MiB` EXL3 prefetch cap | Eliminates stall overhead from side-stream L2 prefetch and fuses multi-owner KDA verify passes |
| `579bbd73`, `fc3bc64d`, `bc76bbbb` (W15–W15.1) | Simplify W14.6B speculative heuristics (`-487` net lines), natural `1.0F` conditioned `SelectorWalk` softmax + `width == 1U` `live_moe_budget`, and unit test hygiene | Final `n=3` D-142 ABBA (`glm53-w151-abba2` @ `bc76bbbb`, [report](experiments/glm53-d142-abba-20261214.md)): `prefill_8k` `0.9881×` (`r1` beat Mia **3/3** blocks), `decode_8k_c1` `0.8312×` (TTFT `4.492–4.514 s` beat Mia **3/3** blocks), `decode_c2` `0.8048×`, `decode_c4` `0.7625×` (4/4 unserialized TTFTs `1.65–1.67 s`), `decode_c1` `0.7350×`; `11.6 s` prewarm (`240` plans / `226` graphs, `0` skipped), **`captured = 0` on all 3 blocks**, `unsteady = 0`, `0` HTTP 500s, `8K_natural` PPL `14.270`; open speculative decode gap vs Mia `DFlash2 + copies` honestly recorded as `NOT_QUALIFIED` |
| `2c188803`, `4b030ca9`, `8510062c`, `f8889a67` (W16A–W16D) | Opt-in `--transcode q4_1` affine group-32 drafter (`W16A`); wider `L2PrefetchKernel` coverage + cross-model `decode::BoundCall::PrefetchSpans` (`W16B`); EXL3 `K=6` `M=2..8` 4-CTA occupancy (`+1.5%..+4.4%`), bit-exact inline `x_is_f32` (`1.07×..1.39×`, `-3.4..-14.2 us`/proj), `exl3_moe_coop_rot_kernel` block-0 split + inline pointers (`-0.16..-0.59 ms`/42 layers) & `!TO_SMEM` fix (`W16C`); cross-model `IsDirectMxfp8Consumer` elision & FP4/FP8 `kSwiGluSoftcap` (`W16D`) | GB10 `n=3` ABBA (`glm53-w16-abba2` @ `f8889a67` with `Q4_1` DFlash2 `bb8cf288`): `prefill_8k` **`0.9919×`** (spread tightened `0.0402 -> 0.0187`), `decode_c4` **`0.7952×`** (beat W15.1 3/3 blocks: `67.83 / 64.61 / 74.43`), plain C1 wave **`47.61 ms`** (`21.00 tok/s`), `captured = 0`, `unsteady = 0`; `Q4_1` drafter showed `5` missing `kFinalProduct` D-126 quals and lower acceptance (`58–62%`) than `Q4_K` (`902e0427`, `0/0` missing quals). Negative finding in `W16C`: `a_fused_kernel` on 2.5-bpw spilled `STACK:32` (`0.90×–0.98×`) and `K=5` 4-CTA `M_MODE=1` spilled `STACK:40` (`0.88×–0.98×`) — both kept off. |

### Measured Negative / Abandoned Results (GLM-5.3 Waves)

- **`mxf8f6f4` block-scale MMA in `PromptMoE` (abandoned):** Replaced by plain FP8 E4M3 `m16n8k32` (`8aa44299`), which achieves 1-wave occupancy and `-27%` `PromptMoE` latency without block-scale metadata/swizzle overhead in the small-`M` routed-expert tile.


