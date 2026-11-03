<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MXFP8 import-time scale atoms

## Current status (2026-10-30)

The separately preregistered [whole-workload experiment](whole-workload-results.md)
passed all six cells and twelve phase bounds. This is evidence for its distinct
D-085 product tradeoff only; the original operator transfer and repair failure
and its “repair before adoption” conclusion remain in force for that original
operator test. Adoption uses the separate prospective product tradeoff:
both integrated native builds, exact 4,060 shared coverage and all 80
affected-model checks pass. The original failed operator result is preserved;
no general speedup or physical-peak reduction is claimed.

## Scope and predeclared screen (2026-10-30)

Dense split MXFP8 matrices whose K and N are multiples of 128 are relaid out
at import into the existing `scale_atoms` layout, excluding declared row
lookup tables and their tied aliases so row paging stays executable. E4M3 codes and E8M0 scales
retain exactly their source encoding, numerical values and total byte count.
A head permutation runs before this lossless relayout. Source authentication,
part hashes and the `relayout` record use the existing publication contract.
The vector product reads atoms directly; prefill binds their plane without a
swizzle launch or its transient scale workspace. Mixed MXFP8/BF16 GLU and
primitive decoders remain executable with the layout.

Partial atoms remain split, including the Qwen 48-row gate products; this
slice does not claim to close that residual part of U7d. They continue to
pay the established prefill swizzle. Padding is not relabeled as over-read.

Before timing, require exact decoded-value equivalence for ordinary and
row-/column-permuted non-reference matrices, unchanged native vector and
GEMM outputs, malformed-part rejection, native/primitive execution and a
lowered plan with fewer swizzles. Ordinary routing buffers two scale bands;
permuted routing buffers one complete E8M0 scale plane plus one band, all
charged to the import publication's checked workspace. Code planes are
streamed, never widened or buffered for the relayout.

The first speed screen on an idle GB10 is `llmp_mxfp8_layout` at K=2560,
N=640, columns 1 and 64, plus the historical C1 K=2560/N=10240
split control and its atom counterpart, with split→atoms→split bookends. Each arm reports
the median of three event batches over rotating approximately 256 MiB weight
banks. GEMM includes paid activation preparation and baseline scale swizzle;
atoms includes the same preparation and direct product. Acceptance: exact
output equivalence and no more than 10% regression against the mean of the
bookends. If passing, cover columns 4 and 16, K=6144/N=512, and a non-reference
K=384/N=384 control. Do not expand a losing screen before diagnosing it.

Then import only the affected Qwen native target and MTP artifacts, report
elapsed import time, total payload/storage change and peak route workspace,
and use one fixed short production prompt for same-token quality and paid
prefill/decode comparison with an equivalent split-artifact baseline. The
same 10% coarse speed bound applies. Reuse untouched-family evidence.
Record source/artifact identities, device and driver, build identity, actual
paid work, successful completion and limitations with the results.

## Operator results

Measured on spark-b (GB10, SM121, 48 SMs, L2 25,165,824 bytes),
Ubuntu 24.04.5, NVIDIA 580.178.04, 2026-10-30. Each cell used 512
repetitions, 20 ms warmup and three event batches per arm. Times below
are each arm's median, in milliseconds. Delta is atoms divided by the
mean of the split bookends minus one; negative is faster.

| Columns | N | K | Split before | Atoms | Split after | Delta | Scale scratch removed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 640 | 2560 | .00809922 | .00862657 | .00878626 | +2.18% | 0 |
| 64 | 640 | 2560 | .02696116 | .02387562 | .02576272 | −9.43% | 51,200 B |
| 1 | 10240 | 2560 | .11845975 | .11453862 | .11728550 | −2.83% | 0 |
| 4 | 640 | 2560 | .00985424 | .01059185 | .00958787 | +8.96% | 0 |
| 16 | 640 | 2560 | .02177625 | .02208106 | .02113233 | +2.92% | 0 |
| 1 | 512 | 6144 | .01564029 | .01560377 | .01563726 | −0.22% | 0 |
| 64 | 512 | 6144 | .05318670 | .04922746 | .05183950 | −6.26% | 98,304 B |
| 1 | 384 | 384 | .00180156 | .00179219 | .00179562 | −0.36% | 0 |
| 64 | 384 | 384 | .00939916 | .00825119 | .00964622 | −13.35% | 4,608 B |

Every cell had zero bit differences and zero nonfinite outputs. Each passed
the predeclared 10% guard; C4 is closest to the bound. The rotating bank is
approximately 256 MiB, except the small control reaches the 1024-copy cap
at 155,713,536 bytes. These are operator measurements, not end-to-end model
speed. The historical C1 shape is a fresh split/atoms comparison; it does
not refresh any historical measured dispatch rank.

The native touched-target build and initial 76 focused tests passed on B
(no skips). Checks cover malformed input, funded routing, ordinary and
row/column permutation equivalence, mixed GLU, direct GEMM F32/BF16 output,
native vector columns 1/4/8/9/12/16 and lowering's swizzle removal.
Review additionally protects copied/tied lookup tables and split row paging,
and checks a non-self-inverse 2×3 head permutation against independent bytes.
The review recheck passed 33/33 tests in 11.35s with no skips
(`mxlayout-review-tests-01`); the required touched rebuilds passed.

Jobs: `mxlayout-build-02`, `mxlayout-focused-01`, and
`mxlayout-screen-{01,02}`. Raw supervised receipts remain outside the
repository under `~/.local/share/llmp/jobs/` on B. Initial operator executable
SHA-256: `9844386b8116da6f36ace670de768739627ad8acc78ee7acda7e9d4e55f603c8`.
The measured source predates only the review's lookup-table guard and its
regressions; those changes do not affect these native operator shapes.

Compiled local base: `d3277d79b9e7726b8933e9834b04f67ff2c7a28a` plus
this uncommitted slice. The 25-file non-document importer/operator source manifest
(SHA-256 per changed file, including the new benchmark, sorted by path)
has SHA-256 `7c62961101a6421772dbab07e4e453c330ae53a4e6c9d578eb07a67aba140511`.
Reviewed-candidate CLI SHA-256:
`efc25c1428d6c26c2d105727c41acbf6fef581190a05a3b3c533e155ec8ebeac`.
The warm remote `.git` was deliberately unsynchronized; its reported build
name is not authoritative for the compiled sources. Parent integration also
combines the concurrent named MXFP8 schedules: update their versions and
recheck each layout without treating historical ranking provenance as a
fresh measurement.

## Real-artifact publication

The real target and MTP were imported through the native CLI and passed
the bounded shared-runtime equivalence and paid-step screen below. Only these affected artifacts
were regenerated. Target publication took 497.76s (8m17.76), max RSS
380,660 KiB, no swaps, within the unchanged 600-second cap
(`mxlayout-target-import-02`). The first attempt refused metadata admission
in 4.48s, with no payload writes; explicit `--metadata-mib 8192` funded the
normalizer and conservative publication bound. That is a funding envelope,
not the observed host allocation.
The ordinary native CLI has no reusable per-tensor Qwen publication path:
`--reuse-component` is an explicitly authenticated image-component facility.
Reusing an existing ID does not avoid processing the candidate payload.
Do not rewrite artifact JSON or payloads to bypass the native importer.

Staged input on B:
`/home/pmeenan/.local/share/llmp/models/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6`,
revision `925d7be6c14c6c9442ef83e8f05b5a3c39304f69`, with `llmp-archive.json`.
Output store:
`/home/pmeenan/.local/share/llmp/m35-u7d-mxfp8-layout-artifacts`.
New target:
`0bab44e2dbf6d8b8456ef0593ff277759ef3683ef22de01b576fe2de2443692b`.
New MTP: `00b56ad1f8f10cb5962e301b44296891572f71ec5b4ce20f1d032f1b3399e3c4`,
16.03s, max RSS 329,804 KiB, no swaps (`mxlayout-mtp-import-01`). Its complete
index and payload are identical to the split companion: no owned MXFP8
matrix needs relayout. It binds the new target and uses the same authenticated
head-list bytes under the newly recorded basename. Shard bytes remain
1,838,751,744; listed files change from 1,885,211,920 to 1,885,214,562 bytes
through metadata/spec. Its serving guard exercises borrowed target atoms
and speculation, not a changed MTP encoding.

Exactly 312 MXFP8 matrices (624 encoded parts) changed from split to atoms;
72 N48 matrices remain split. All 1597 ordinary resource names and byte
counts match the old target; their payload is 35,851,415,684 bytes in both.
Expert array records are identical. Total payload remains 103,799,140,484
bytes, and shard storage remains 103,810,203,648 bytes. Listed-file storage
grew from 103,851,897,912 to 103,864,742,595 bytes: the newer importer also
retains four authenticated metadata documents (template, generation config,
tokenizer, tokenizer config); every preexisting source receipt matches.
This metadata retention is independent of the zero-growth scale relayout.

The split comparison target is
`02354af162f30b6ec6a117d5311da7d642c5be3128867750be55eeb7b6cd38b9`
and MTP is
`bb49b7da7edb78202a64f1f9ab049412a10f2a9f73eb4eef66608e81b011f263`
in `/home/pmeenan/.local/share/llmp/u2-v1-artifacts`. Compare source receipts,
selected-head IDs and stored specs explicitly before model timing.

The [historical target import](../m35-generic-import/original-parity.md)
processed 103,799,140,484 payload bytes in 31m46s. That predates F9
(`5061c346`, 2026-10-26): one parallel post-write hashing pass replaced
repeated full verification; its similar-size Qwen MLX import fell from
about 1016s to 276s. Based on that newer evidence, the pre-run estimate was 4–8 minutes
for this ModelOpt target under the ordinary 600-second cap. Actual time was
497.76s as reported above; no cap extension was needed.
The [stored MTP publication](../m35-stored-drafter/RESULTS.md) measured 25.808s
for 1,838,518,544 payload bytes, authenticating source shards 33 and 34
(6,618,818,636 bytes together). The pre-run MTP estimate was 30–120s under a separate
600-second job; actual time was 16.03s. The target's largest route workspace is derived from its recorded permuted
K2560/N10240 matrix: 819,200 scale bytes plus one 10,240-byte atom band =
829,440 bytes; the shared publication buffer uses that maximum. This is
checked planner accounting, distinct from measured process RSS. Whole-atom relayout itself adds zero bytes;
that invariant does not substitute for the full publication's size receipt.

The matching MTP uses the original 47,172-ID `mia-47172.txt` selection,
274,622 bytes, SHA-256
`ee819d2560b52ba1351acdd1c4a0244b77bb60694a7660c6363097a482b0afb5`.
The authentic retained file is present on both Sparks at
`/home/pmeenan/.local/share/mia-load-study/mia-perf/files/draft_vocab_en_code_47k.txt`;
its SHA-256 matches the receipt above. The input basename differs from the
historical `mia-47172.txt`, so record the new source/options name explicitly.
A different/default head is not the matching baseline.

Commands to put in separate supervised 600-second step files after review
(MTP after substituting the newly printed target ID and
verified original head-list path):

```sh
~/.local/bin/mise exec -- build/spark-native/src/cli/llmp import /home/pmeenan/.local/share/llmp/models/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6 --store /home/pmeenan/.local/share/llmp/m35-u7d-mxfp8-layout-artifacts --metadata-mib 8192
~/.local/bin/mise exec -- build/spark-native/src/cli/llmp import /home/pmeenan/.local/share/llmp/models/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6 --store /home/pmeenan/.local/share/llmp/m35-u7d-mxfp8-layout-artifacts --metadata-mib 8192 --component mtp --target NEW_TARGET_ID --draft-head /home/pmeenan/.local/share/mia-load-study/mia-perf/files/draft_vocab_en_code_47k.txt
```

Use installed `spark-job start --gpu`, positive `spark-job wait`, and separate
bounded jobs for model checks. `llmp_model_layout_bench` uses the shared runtime for a deterministic
64-token prompt (`100 + (i*13)%200`), context 512, chunk 64 and 32 greedy
outputs, with one warm round and three measured fresh rounds. Each includes
paid prompt preparation and generation completion with no prefix reuse.
Run split→atoms→split as separate jobs; compare emitted IDs across artifacts,
median prefill and decode times separately and the predeclared 10% speed guard.
Each arm requires a new scratch directory: persisted startup calibrations from
a previous arm must not alter the bookend policy. The executable refuses
existing scratch and prints store/artifact/drafter/scratch identities.
The same executable supports the matching MTP companion and records drafted,
accepted and completed-step counters; compare those work counts between arms. Startup/activation and warmup are
outside the paid-step clocks; cold import is reported separately.
Partial atoms, including N48 gates, still pay the existing swizzle; no padding
is called an over-read and the residual U7d tail work stays open.

## Shared-runtime model results

Every arm completed and retired cleanly. All four rounds per arm (one warm,
three measured) produced exactly 32 tokens and identical full finite F32
prompt heads and completed 95-token histories across split and atoms, both
with and without MTP. The hashes are:

- Prompt head: `18da4fc21b60340a4750ff30147f0520d66afff4b62a76a23774948cea90dd24`.
- Completed history: `e3f113a1e7e8a0ea5df969cebd0637c5fb30ac6c05d36b412659f76a8cd508dc`.

Times are medians of three paid rounds, in seconds. Delta compares atoms
against the mean of the split bookend medians. All four comparisons pass
the predeclared 10% bound.

| Mode | Paid phase | Split before | Atoms | Split after | Delta |
| --- | --- | ---: | ---: | ---: | ---: |
| Plain | Prefill64 | .127186970 | .120106075 | .120077513 | −2.85% |
| Plain | Generate32 | 1.122693610 | 1.116196454 | 1.104937313 | +0.21% |
| MTP | Prefill64 | .123019023 | .120960402 | .124503975 | −2.26% |
| MTP | Generate32 | 1.076753563 | 1.069011055 | 1.080711292 | −0.90% |

Plain execution used 31 decode steps, no drafts or accepted drafts. MTP used
21 steps, 43 drafts and 10 accepted drafts in every round of every arm. The
same 32 output IDs were two 220 IDs followed by thirty 221 IDs. This synthetic
fixed-token prompt is a lossless-layout execution/equivalence control, not a
broad language-quality benchmark or independent numerical oracle. The
predeclared scope needs no expansion after this passing screen.

Jobs: `mxlayout-model-{split-before-02,atoms,split-after}` and
`mxlayout-mtp-{split-before,atoms,split-after}`, each exclusive with 600s cap.
These results belong to the builder branch's original default MXFP8 schedule.
Main's concurrent named schedules and prompt-token changes require their
integrated atom/split operator checks and merged new-artifact model guard;
these observations must not be relabeled as measurements of that later tree.
The full shared suite and union of affected model suites remain main's
single integrated check, not an implied result of this bounded screen.

## Model replay

Model-harness executable SHA-256:
`75b8e10c57927ea16d73b419da2140584cf2f5f3f602f0516f2f244cebac95d5`.
The shared serving receipts identify CUDA 13.0 and NVIDIA 580.178.04 on GB10.

The harness requires identical archived assets and a fresh scratch path in
every arm. Its additional source is diagnostic only; final 26-file changed
non-document source manifest SHA-256:
`fbacaf12bffa3faa02c0e7e70fd18c9a72f1107f5c791a9781d229a79e0d5d70`.
Run the following under installed `spark-job start --gpu --timeout 600`,
then positively wait; substitute explicit store, artifact and fresh path
for the split-before/atoms/split-after arms:

```sh
~/.local/bin/mise exec -- build/spark-native/benchmarks/llmp_model_layout_bench STORE TARGET DRAFTER_OR_DASH NEW_SCRATCH /home/pmeenan/.local/share/llmp/models/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6
```

The initial split attempt refused before inference because its historical
artifact omits tokenizer documents. Supplying identical explicit assets to
both arms corrects that configuration; the failed startup is not a model
quality result. No production source changed for this diagnostic repair.

## Operator replay

After the native `llmp_mxfp8_layout` target is built, run each of these as a
separate `spark-job start --gpu --timeout 600` command and positively wait:

```sh
~/.local/bin/mise exec -- build/spark-native/benchmarks/llmp_mxfp8_layout --shape 1,640,2560 --shape 64,640,2560 --shape 1,10240,2560 --reps 512 --warmup-ms 20
~/.local/bin/mise exec -- build/spark-native/benchmarks/llmp_mxfp8_layout --shape 4,640,2560 --shape 16,640,2560 --shape 1,512,6144 --shape 64,512,6144 --shape 1,384,384 --shape 64,384,384 --reps 512 --warmup-ms 20
```

## Integrated named-schedule screen declared before timing

Main combines this slice with the U7a named schedules and F32 HC / 3inst
changes. Vector identities become default v3 and named R1/R2/R4 v2; GEMM is
v2. The prior C1 v2 speed rank is retired from active selection because
the new device load path changes its implementation; the historical result
is not relabeled as a new measurement. Default capability preference remains.

The merged diagnostic binds the actual registry-selected vector separately
for split and atom weights, printing each implementation. Before timing,
all named schedules must produce bit-identical split/atom outputs, with the
existing wide controls retained. Run C4/N512/K6144 and C4/N384/K384 as the
non-reference medium-grid interactions, plus C4/N640/K2560, C1/N10240/K2560
and C64/N640/K2560 controls. Keep 512 repetitions, 20 ms warmup, three event
batches, rotating banks and split/atoms/split bookends. Require zero bit and
nonfinite differences, each atom median <=1.10 times the split bookend mean,
and bookend movement `abs(after - before) / ((before + after) / 2) <= 0.10`.
A failed or unstable cell stays recorded;
diagnose before any redesign or repeat. No new dispatch rank is published.

### First integrated screen: rejected

On `spark`, job `m35-wave4-selected-layout` (2026-10-30, about 19:20 UTC),
all 26 focused checks and every bit/nonfinite comparison pass. Two stable
C4 cells exceed the declared 1.10 time ratio. The failed source is main
`7e34a9e3` plus the integrated candidate snapshot; the frozen patch hashes
to `f31a20ee585bc2a1fabe379de7f8185f8c06aae2a4e3038555219a75a3d4a309`.
This rejects the layout-aware vector performance transfer for those classes;
the implementation needs repair before adoption. No bound is relaxed.

| C/N/K | Selected vector | Split before ms | Atoms ms | Split after ms | Ratio | Symmetric bookend movement |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4/512/6144 | `llmp.mxfp8.mul_mat_vec.r2_w4` | 0.01672465 | 0.01927816 | 0.01641264 | 1.163533 | 1.883% |
| 4/384/384 | `llmp.mxfp8.mul_mat_vec.r2_w4` | 0.00226356 | 0.00233231 | 0.00225906 | 1.031398 | 0.199% |
| 4/640/2560 | `llmp.mxfp8.mul_mat_vec.r2_w4` | 0.00969072 | 0.01057213 | 0.00949494 | 1.102087 | 2.041% |
| 1/10240/2560 | `llmp.mxfp8.mul_mat_vec` | 0.11653762 | 0.11504844 | 0.11555350 | 0.991408 | 0.848% |
| 64/640/2560 | `llmp.mxfp8.gemm.cutlass` | 0.02715839 | 0.02405454 | 0.02589016 | 0.906888 | 4.781% |

### Rejected repair experiments

On `spark-b`, the worst selected cell (C4/N512/K6144, `r2_w4`)
remains the first repair screen, using the same 512 repetitions and 20 ms
warmup. The saved original executable has SHA-256
`bdd7aa517d30bbfce105cceabb60aa4b03b305c4d5cf6c3fb4ef89377da416fe`.
Every comparison below has zero bit and nonfinite differences.

| Variant / process | Split before ms | Atoms ms | Split after ms | Outcome |
| --- | ---: | ---: | ---: | --- |
| Original before candidate 01 | 0.01658916 | 0.01936308 | 0.01662998 | Stable original regression |
| Candidate 01: layout specialization and hoisted row pointers | 0.02053188 | 0.01957375 | 0.01940599 | Reject: split slowed, atoms did not improve |
| Original after candidate 01 | 0.01654125 | 0.01937382 | 0.01656427 | Original regression repeats |
| Candidate 03: specialization and physical row traversal | 0.01929925 | 0.01980668 | 0.01939563 | Reject: split slowed, atoms did not improve |

Candidate 02 was an unmeasured intermediate before the padded-tail mapping
fix. Candidate 01 and the original use 115 registers per thread, without
spills or shared memory; candidate 03's atom specialization uses 125
registers, also without spills or shared memory. The resource inventory
uses the active `llmp_ggml_objects` object; an initially consulted stale
object directory is excluded. Raw logs are the installed job records
`mxlayout-fix-matched-01` and `mxlayout-fix-screen-03` on Spark B.
These candidates do not qualify a transfer or a speedup.

Further bounded repairs were rejected on the same worst cell:

| Variant | Split before ms | Atoms ms | Split after ms | Outcome |
| --- | ---: | ---: | ---: | --- |
| Candidate 04: original split expression, atom row traversal | 0.01698071 | 0.02391182 | 0.01726447 | Split recovered; atoms worsened |
| Candidate 05: explicit float-scale preloads | 0.024591 | 0.022330 | 0.023104 | Both branches regressed |
| Candidate 06: early atom-sector L2 prefetch | 0.01669056 | 0.01934204 | 0.01744198 | No sufficient atom improvement |

Candidate 05's original executable bookends were
`0.017356/0.020495/0.016668` and `0.017835/0.019901/0.016741` ms;
candidate 06's were `0.01717453/0.01940483/0.01677588` and
`0.01730715/0.01945159/0.01756783` ms (split/atoms/split). Candidate 04
uses 123 registers for the atom path without spills. The installed raw
receipts are `mxlayout-fix-matched-04`, `mxlayout-fix-matched-05` and
`mxlayout-fix-matched-06` on Spark B. All output comparisons remain exact.
The original integrated kernel was restored after these experiments.

A production-kernel geometry sweep also rejects a simple policy repair:

| Atom schedule | Selected split before ms | Atoms ms | Selected split after ms |
| --- | ---: | ---: | ---: |
| Default | 0.01660464 | 0.02787932 | 0.01662783 |
| R1/W4 | 0.01832311 | 0.02051982 | 0.01681889 |
| R2/W4 | 0.01718918 | 0.01959501 | 0.01702273 |
| R4/W4 | 0.01748329 | 0.02580682 | 0.01671733 |

The split arm always retains the registry-selected R2/W4 implementation;
only the atom arm is overridden. Job `mxlayout-policy-worst-01` records
zero bit/nonfinite differences. R2 remains the fastest atom schedule in
this cell, and none clears the registered bound. No broader policy screen
or dispatch change follows.

### Targeted profiling after the measured gap

An unprivileged Nsight Compute 2025.3.1 attempt refused GPU counter access
(`ERR_NVGPUCTRPERM`, `mxlayout-profile-r2-01`). Two subsequent scoped
`sudo -n` captures, under the installed exclusive job lock, collected only
the first split and atom correctness launches. No driver, module, sysctl,
or host setting changed. Both jobs completed and were positively waited:
`mxlayout-profile-r2-root-01` and `mxlayout-profile-sectors-01`.

| Counter | Split | Atoms |
| --- | ---: | ---: |
| Registers/thread; grid; block | 115; 64; 128 | 115; 64; 128 |
| Executed instructions | 775,936 | 784,896 |
| Issue-active cycles (% of peak sustained active) | 10.43% | 8.09% |
| Cycles/issued instruction | 12.78 | 17.60 |
| L1 hit rate | 84.34% | 83.97% |
| L2 hit rate | 60.84% | 62.14% |
| Global-load requests | 61,440 | 61,440 |
| L1 global-load sectors | 1,677,312 | 1,695,744 |
| TEX-to-L2 read sectors | 248,843 | 258,136 |

These diagnostic replay launches have no spills. Their cache-controlled
single-launch times (26.08/35.264 microseconds) are not acceptance timing.
The 1.15% instruction and 1.10% L1-sector increases, alongside lower issue
activity, support investigating load overlap before a shared-memory scale
tile. They do not establish a sector-only cause. The requested DRAM metric
was not emitted; short replay warp samples were inconsistent, so neither is
used for a conclusion. Raw reports remain outside Git, including
`mxlayout-r2-root-profile.ncu-rep` on Spark B. No successful repair or
performance transfer is claimed at this checkpoint.

Candidate 04's original process bookends are
`0.01752267/0.01941612/0.01670246` and
`0.01720570/0.01961176/0.01701260` ms (split/atoms/split). The successful
13-pass counter job is `mxlayout-profile-r2-root-01`, 15:46:17–15:46:20
local time, rc 0. Raw report provenance:

| Raw report (Spark B, outside Git) | Bytes | SHA-256 |
| --- | ---: | --- |
| `mxlayout-r2-root-profile.ncu-rep` | 1,331,764 | `d002e0dccda40ca6b866b0717014856fad5a49bff2f450d7451e5f7fed72bd2f` |
| `mxlayout-r2-sectors.ncu-rep` | 1,274,872 | `f1f0228991fd0f8a4742d410ef9a19de2b8c567540be1744cb997d446dbce33f` |

The diagnostic-only benchmark override and expanded partial-band controls
are frozen in patch SHA-256
`d6b331df0a07b99becba34b3843e587af665a5c649cfe15d43d6c67bc545f96a`.
They do not alter the restored production kernel or policy. The next
prospective design investigates atom-only raw-scale software pipelining,
preserving the original split body and each output's arithmetic order.
Subsequent pipeline experiments below test that design without qualifying it.

## Rejected atom raw-byte pipelines (2026-10-30, Spark A)

The prospective worst-cell guard retained C4/N512/K6144, actual r2_w4
selection, 512 repetitions, 20 ms warmup, rotating banks and three event batches.
The candidate still needed atom/split <=1.10, split-bookend movement <=10%,
and an actual atom gain against saved original/candidate/original controls
without slowing split. Both candidates failed; no five-cell or model expansion
followed. All reported products were bit-identical and finite.

Before synchronization, A saved its original production benchmark
(`build/spark-native/benchmarks/llmp_mxfp8_layout_before_pipeline`, SHA256
`f85bf978059acaac06b4e5b8061cb2a4cad76ca7c89914fc3348aab1aec979f9`) and native
object (`mxlayout-before-pipeline-ops.o`, SHA256
`694924c4eabd87b8d1b2bf163a74b818ebecc7e7190442c5e5eafef8b447309d`). Kernel
source matched the integrated baseline SHA256
`3ae618ca850dc2b081d400728d32f4715401a264e9cdb70db88bf0c41fc958af`.
The save receipt is `mxlayout-pipeline-save-original`.

Each table entry is split / atoms / split milliseconds:

| Candidate | Original before | Candidate | Original after |
| --- | --- | --- | --- |
| 01: raw-byte lookahead | .01654675 / .01944697 / .01804023 | .01748180 / .02110579 / .01734207 | .01653029 / .01939106 / .01759868 |
| 02: guarded pointer induction | .01738101 / .01963517 / .01673765 | .01774849 / .02073749 / .01657517 | .01715839 / .01938963 / .01658316 |

Candidate 01 carried each row/lane's raw scale byte one K iteration ahead,
converting E8M0 only when consumed. It used a separate atom entrypoint,
preserving the original split body/signature/launch text, per-output K order,
FMA/reduction order and PDL contract. It allocated no workspace or persistent
scale duplicate. Its atom C4/r2 used 113 registers versus split 115, with no
spills/shared allocation. However, SASS recomputed full 64-bit SfOffset addresses
inside every K iteration. Candidate atom/split was 1.2121 with 0.803% split
movement, and atoms were about 8.7% slower than original atoms. Source SHA256
`cf1f0199ee46923b7c191de18eeb9d8266880833a143233ec5a86be46274068f`, executable
SHA256 `094aa0f225df7e7ddfb83f1f6112dfa2fab841aca5e9738d3f5c16416619be34`.
Receipts: `mxlayout-pipeline-matched-01`, `mxlayout-pipeline-resource-01`,
`mxlayout-pipeline-sass-01` (SASS `mxlayout-pipeline-r2.sass` on A, outside Git).

Candidate 02 initialized a scale cursor only for lanes with an initial vector,
then advanced it 2048 bytes only when the next vector existed. Thirty-two code
vectors advance 16 scale blocks, or four 512-byte atoms. SASS confirmed the full
SfOffset math outside the K loop and predicated +0x800 cursor/load addressing
inside. Atom registers 118, split 115, no spills/shared allocation. The original
split C4/r2 SASS remained byte-identical, both before/current dumps SHA256
`95f29f15541f4b17afd2b8db38e1aca71279a884c40313af6cf8e3a926b34b87`.
Nevertheless atom/split was 1.20839 with 6.837% split movement; atoms were 6.28%
slower than original atoms. Source SHA256
`973675b34cd872486fda1788df9aa140d0d51378251933fe4b5f9453459f1b27`, executable
SHA256 `b21151f64824bf23c14b5ae07825046b72294f697d7455efbb13d9009f624da4`.
Receipts: `mxlayout-pipeline-matched-02`, `mxlayout-pipeline-sass-02` (SASS
`mxlayout-pipeline-r2-02.sass` on A, outside Git). Pointer induction fixed the identified
code-generation problem but did not make the raw-byte pipeline competitive.

Both native candidates passed the six focused MXFP8 tests before timing,
including all narrow column counts 1..8, named r1/r2/r4 and default-wide 9/12/16,
K128/512/640/1024/1152 and N5/48/127/128/129/193/255/256/257/384. The cases
cover inactive initial lanes, partial next iterations, a third partial iteration,
row tails and padded atom bands; assertions compare uint32 output bits. A
per-K/N arena capacity is derived from three weight tensors plus four tensors
per column case. Test receipts `mxlayout-pipeline-tests-01` and `-02` passed in
5.39 and 5.56 seconds. The initial test compile failed a signedness warning when
K became a runtime loop variable; an explicit uint64 cast corrected it before
any timing. Kernel compilation itself succeeded.

The frozen rejected candidate 02 code delta relative to the alternate baseline
(`mxlayout-pipeline-02.patch`, outside Git) has SHA256
`014e6f9dc54c903db132ceb7e8a1a25e4593a27fdf30f0d72ae5d39912f92d22`.
It is experiment evidence, not a qualified production change. The unchanged
import-layout performance gap remains open.
