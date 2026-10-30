<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Shared RMS-norm and suffix-RoPE Q heads

This bounded U7a change admits packed F32 heads by the actual unweighted
RMS-norm and normal suffix-RoPE operation. The shared primitive matcher,
`rms_norm_rope_tail`, selects the existing operation identity; its historical
`llmp.dsv4.qhead` name does not restrict model ownership. Head width, head
count and token count no longer select a model whitelist.

The suffix is positive and even, begins at an even offset, and ends at the
head boundary. Consequently valid heads are even: this follows from the
existing primitive pair semantics, rather than a separate model restriction.
The rotation dimension and original context fit the signed I32 GGML YaRN
helper ABI; suffix offsets use the IR's U32 ABI. All positive shape products
and each packed byte extent fit signed I64. Generic row/column indexing uses
U64; the 65,535-block launch iterates over larger logical row counts. One
packed I32 position is consumed per token. Parameters are finite, epsilon is
nonnegative, base/scale positive, and active YaRN requires positive context
and betas and a base other than one.

Physical selection requires concrete dense encoding, exact packed strides
(including unit axes), whole-element offsets and compatible known alignment.
Binding checks current, contained parent views, checked address ends and an
output disjoint from either input. Lowering separately proves and funds the
root allocation extents. The node borrows its input, positions and output
through the existing completion/capture owner; it allocates no scratch and
never owns a stream or completion. Replaying uses current contents at those
stable addresses.

The qualified `[512,64,16..8192]` tail-64 body and launch are preserved. Its
existing F16 output and downstream attention folding remain in that corridor.
The generic production path emits F32 with the native RMS block selection
(256 threads below width 1024, otherwise 1024), explicit F32 normalization
rounding, and the native rotation's multiply/FMA order. Other rotation modes, tables, frequency factors, inverse rotation,
Llama-3 scaling, partial rotated dimensions, weighted normalization and
nonpacked inputs retain their existing alternatives. New shapes have no
throughput qualification from this change.

## Prospective regression protocol (before any timing)

Compare the exact legacy operation, not a copied CUDA comparator. Build
`llmp_qhead_bench` against committed base `21e36ca3` with only this same
benchmark/CMake harness added, and against the candidate. Use separate source
and build directories; preserve the baseline executable and libraries for
bookends. Record both source identities, toolchain/source-lock hashes, GPU,
driver, CUDA runtime, registry digest, output SHA-256 and allocation sizes.

Run on one idle Spark, each arm supervised with `spark-job --gpu`, at most
600 seconds. For each `(rows,type)` in `(16,f32)`, `(65,f32)`, `(2048,f32)`,
`(8192,f32)`, `(65,f16)` and `(2048,f16)`, run baseline/candidate/baseline.
There are 16 captured identical kernels, 8 graph replays per sample, 3 warmup
samples and 7 paid samples. Every arm verifies capture node count, poisons
and verifies the replay output, checks finite direct output and checks every
sample's output against that direct output. Inputs, all copies, capture and
validation are outside the device-event clock; the clock covers the same
captured kernels in both builds. Every fence is positively retired before
owners are released. Raw JSON stays outside the repository.

Use each arm's median ns/kernel. Candidate divided by the mean of the two
baseline medians must be at most 1.10, and baseline bookend movement must be
at most 5% of their mean. A noisy bookend is inconclusive; diagnose before
one bounded repeat, keeping the original evidence. Any output hash mismatch,
nonfinite output, missing sample, failed fence or incomplete process fails
the comparison. A failure blocks adoption pending explanation, not a changed
threshold. Report all six triplets, even failures, and retain compact
aggregate results here. These are ordinary coarse legacy operator regression
checks, not a new-shape or whole-model speed claim.

## Numerical criterion and investigation (before further runs)

The first focused native run passed eight of nine checks, including existing
long-position bitwise/F16 controls and the new selection/funding and physical
metadata controls. The new generic reference/replay test failed its `3e-5`
absolute scalar-reference bound at width 1026, suffix 1024, three token rows.
That failed bound is retained; it has not been raised.

A diagnostic rerun preserved every original fixture and compared the unfused
native primitives independently. At the failing nonzero position, candidate
and native primitives have the same maximum scalar-reference discrepancy:
`3.0502677e-5`. In this fixture the independent scalar executor uses rounded
double `pow` and double `cos`/`sin`; native RoPE uses CUDA `powf`/`cosf`/`sinf`.
The scalar oracle is correct. The IR RoPE contract (`src/ir/op.h`) explicitly
permits CUDA fast-math approximations to its rounded-F32 ideal. This is an
observed existing-primitive discrepancy from that ideal, not evidence that
the original scalar check passed.

The first generic kernel also differed from native by at most `3.57627869e-7`
at width 1026 because it always used 256 RMS threads. Native uses 1024 threads
from width 1024. The implementation now follows that native block selection;
its rebuild and subsequent native-equivalence controls pass; see the
[results](RESULTS.md). The earlier kernel, test, failed output and original
protocol are retained outside Git.

The distinct fusion qualification, declared before its verification, is exact
candidate/native F32 output at every original nonzero fixture, plus independent zero-position/RMS
controls with the original `3e-5` scalar bound. All original nonzero fixtures
and their raw scalar discrepancies remain part of the evidence. Independent
review accepted the distinction under the IR contract before verification.
This does not qualify nonzero scalar-reference agreement at `3e-5`.

Q-head's 40-byte graph-owned parameters now occupy bytes 24..63 of the custom
node's parameter storage, with static assertions proving that GGML's custom
header fits before them. The common 32-byte accessor is not used. The first
candidate compile exposed the incorrect assumption that the larger structure
still fit after byte 32; that failure and the corrected build are preserved.
No pointer-backed parameter lifetime or global custom-op layout changes were
introduced.

The [results](RESULTS.md) record the completed timing screen and retained noisy
bookends. Focused controls cover primitive-to-fusion selection and
funding; malformed shape, parameter, stride, alias and view metadata; scalar
reference and primitive numerics; zero-valued heads; non-reference
widths/head counts; row-grid iteration; joined owner views; and stable-address
replay after changing inputs and positions. Review additionally required a
nonzero singleton head at zero position and a poisoned-output replay witness,
so a no-op capture cannot inherit the preceding direct result. Those controls
were added before verification.
The distinct native-equivalence and zero-position criteria pass. All six
legacy timing cases pass, two after the sole registered repeat. Main's merged
native/shared/model gate also passes; see [integrated verification](RESULTS.md#integrated-verification).

## Additional C1 production-operation screen

Read-only adoption review identified a newly active existing-model corridor:
DeepSeek's shared MQA query component emits the same RMS → normal suffix-RoPE
chain at one token, and the default structural pattern now selects the generic
Q-head implementation where the original capability rejected rows below 16.
The six-case legacy screen above does not cover that change.

Before execution, a separate two-case C1 protocol was frozen in scratch
(SHA-256 `16f3ab6bc7a13ebcc55ca61ebff416bf3c8a688b5c5c35f057ef84c348fdbac5`).
It specifies packed F32 `[512,64,1]`, suffix 64/offset 448, position 4096 and
input `(int(i % 113) - 56) / 64.0F`. Window layers use base 10000 and plain
RoPE; compressed layers use base 160000, YaRN factor 16, context 65536,
betas 32/1 and the component's inverse attention scaling. The collector calls
production `MakeRopeParams` and `EmitHeadNormRope`, then `Plan`, `LowerStep` and
`BoundGraph`. Both arms use the DeepSeek serving policy; only the primitive arm
disables `rms_norm_rope_tail`. Exact selected/lowered work is asserted.

Both arms use one collector and the same frozen current native libraries.
Before timing, require finite bitwise-identical primitive/generic outputs,
NaN-poisoned capture replay, preserved input bytes, exact kernel counts and
positive completion. Capture 16 complete operations (32 primitive kernels or
16 fused kernels); each sample replays eight times, with three warmups and
seven paid samples. Run window A/B/A then compressed A/B/A. For each case,
use the arithmetic mean of the two baseline medians: candidate ratio must be
≤1.10 and baseline bookend drift ≤5%. At most one unchanged repeat is allowed
for an inconclusive drift case; a conclusive slowdown cannot be erased by a
repeat. These bounds were frozen before data. All six initial arms passed;
see [results](RESULTS.md#additional-c1-production-operation-screen).

This adds C1 operation evidence only. It does not replace the original
six-case gate, expand its claims to other shapes, or alter the retained
nonzero ideal-scalar failure and separately declared native-exact criterion.
