<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# State-block sharing: extent aliasing

M6 slice R0 (2026-12-15): how branches share state a contract marks immutable
once written, generic over every family (owner, 2026-12-15), chosen by
measurement. Requirement: [plan.md](plan.md#m6--first-useful-product-abba-with-partial-retention)
"Retention", [retention-policy.md](retention-policy.md#hits-branches-and-sharing),
[DeepInfer §7](deepinfer-assessment.md#7-shared-prefix-cache-generic-over-state-contracts),
[Foundry Local §1](foundry-local-assessment.md#1-hybrid-prefix-checkpoints-with-a-separate-physical-history),
[FlashStates §1](flashstates-assessment.md#1-arbitrary-state-checkpointing-asc-over-state-contracts).
Decision: [D-146](decisions.md). Implementation: M6 R3 (slicing at the end).

## Decision in brief

**Share state by aliasing physical extents, not by block tables.** A
slot's state region is already backed extent by extent (D-033), and
`ExtentLayout` (`model/state_contract.h`) lays out each tensor that grows
with positions a cell per position (or per block), position-major, most on
their own extent boundary. A 2 MiB extent of the region whose every byte is
committed, immutable per-position or per-block cells therefore holds only
shared positions. A fork maps those extents' existing backing into the new
branch's own virtual region at the same offsets, copies the rest of the
initialized state it needs, and runs. Attention and every other kernel keep
contiguous addressing: **no kernel, layout or artifact changes**, no
measured read-bandwidth cost through an aliased mapping, and none of the
9–52% prefill penalty block tables cost the best reference kernels on GB10.
The price is a sharing grain of one extent (a dense model's fork copies at
most one extent per growing tensor: 96 MiB for Qwen2.5-0.5B, 128 MiB for an
8B GQA model; hybrid and compressed layouts also copy every extent holding
mutable bytes) and 34 µs of VMM work per shared extent at fork and again at
release, on the VMM lane, never inside a step: about 1.8× a device copy's
time, for none of its memory.

## Where we are (verified 2026-12-15)

- **No paged KV.** Each branch is one request slot; each slot holds one
  `LiveState` per stage (`engine/slot_lifecycle.cc`), a growing VMM
  reservation laid out by `ExtentLayout` and backed extent by extent on use.
- **Reuse copies.** Turn checkpoints and shared-prefix checkpoints
  (`Llm::TurnCheckpoint`, `Llm::SharedPrefixCheckpoint`, `runtime/serving.h`)
  are direct-I/O `CheckpointFile`s; restoring one, or reusing an idle peer's
  state (`last_reuse_ = "peer pages"`, `runtime/llm.cc`), copies the state
  through pinned staging into the slot. Concurrent forks from one parent
  each copy, or re-prefill when the parent is busy
  ([FlashStates](flashstates-assessment.md#where-llmpalooza-stands-today)).
- **Kernels have no block-table path.** The attention kernels (GGML's
  `fattn*`, the owner kernels, the FA2 port, MLA decode, DeepSeek's
  `ds4_attention`, QSA/MQA sparse, the KV stores) address state as base
  plus position times row stride.
- **`Map` refuses a second mapping** of one backing
  (`providers/device_memory.cc`: "the backing is already mapped");
  `MapAlias` and `MapAliases` add places (R3a).
- **The contract already knows the cut.** `CheckpointWrites(layout, n)`
  gives, for any token count, the byte ranges later positions may still
  write (rings, fixed and per-row state, partial blocks, dummy rows); the
  complement is immutable.

## Options

| | (a) Block tables | (b) Position-major across layers + aliasing | (c) Per-tensor extent aliasing (chosen) |
| --- | --- | --- | --- |
| Layout | A per-model pool of B-position blocks; a table per branch | One page holds a position range for every layer and head | Today's `ExtentLayout`, unchanged |
| Kernels | Every state reader and writer reads through the table | Contiguous, but a row stride of L × 2 rows | Unchanged |
| Sharing grain | B positions (16–256) | 2 MiB / (all layers' bytes a position): ~170 positions for Qwen2.5-0.5B | 2 MiB / cell bytes, per tensor (table below) |
| Fork cost | Table copy + ref counts; tail block copied | Map shared pages; tail page copied | Map shared extents; ≤ 1 extent per growing tensor copied |
| Measured kernel cost (GB10) | Prefill +9–31% (FA2), +12–52% (FlashInfer); decode 0–4% | Decode +4–48%; prefill 0–1% | None: same addresses; aliased reads at 235.5 GB/s against 235.2 before any alias |
| Engineering | Every attention/state kernel, CPU references, fake backend, plans, D-142 re-qualification of every attention cell | Every layout, the importer's state identity, every kernel's stride | Provider, catalog, `LiveState`, slot lifecycle; no kernels |

Rejected alternatives:

- **Block tables only for decode, contiguous for prefill.** Prefill writes
  the same state decode reads; two layouts mean a relayout copy, which is the
  cost sharing exists to avoid.
- **Larger extents for big models** (8–32 MiB handles). Cuts the per-extent
  VMM cost (access and unmap carry ~20 µs a handle, D-033's evidence) but
  coarsens the grain and the reclaim unit; a provider capability to revisit
  only if fork latency on a large model matters (below).
- **Content-addressed dedup of independently computed blocks.** Two prefills
  of one prompt need not produce identical bits (batch composition, chunking);
  sharing is by ancestry (a fork from an entry), never by content match.

## Measurements

All on `spark` (GB10, sm_121, driver 580.196.07, CUDA 13.0 driver API,
kernel 7.0.0-1027-nvidia), 2026-12-15, `spark-job --gpu` (exclusive, page
cache dropped), one job (`m6-r0-time1`) running in order
`llmp_state_alias_bench ops 7`, `fork 7`, `interfere 5` and
`docs/experiments/state-block-sharing/ref_layouts.sh 15 OUT`, after a
functional probe (`m6-r0-probe1`) and a one-round warm-up of the reference
image (`m6-r0-ref-warm`). Raw CSVs stay outside the tree (rule 8). These
are operator measurements (D-142's first step); no end-to-end run was made,
since the chosen mechanism changes no kernel and its fork cost is measured
directly.

### Attention cost by layout (reference kernels)

[`ref_layouts.py`](experiments/state-block-sharing/ref_layouts.py) in the
pinned vLLM image (`llmp-vllm-reference:20261207`: vLLM 0.35.0rc1.dev376,
FlashInfer 0.7.6.post1, torch 2.14), script `02934129…`. Each arm is a CUDA
graph over distinct per-layer buffers (at least 256 MiB, at most the model's
layers) after a 512 MiB L2-displacing write; 15 ABBA rounds a case. Ratios
are medians against the engine's own contiguous kernel (FA2's unpaged path;
FlashInfer's `single_*` where it has one). The median cell's min-to-max
spread is 3.7%; the few wide ones are single slow outliers in 2K-cell Qwen
decode. `stride` is option (b), `pB` option (a) with B-position blocks
scattered by a random permutation, `pwhole` one block per sequence through
the same paged kernel.

| Case | FA2 contig µs/layer | stride | p16 | p64 | p256 | pwhole | FlashInfer p16 / p64 / p256 vs its contig |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen2.5-0.5B decode C1 2K | 14 | 1.056 | 1.006 | 1.011 | 1.014 | 1.002 | (no GQA-7 single decode) |
| Qwen2.5-0.5B decode C1 32K | 85 | 1.095 | 1.035 | 1.028 | 0.996 | 1.006 | |
| Qwen2.5-0.5B decode C4 8K | 85 | 1.085 | 1.034 | 1.027 | 0.995 | 1.002 | |
| Qwen2.5-0.5B decode C4 32K | 307 | 1.141 | 1.041 | 1.038 | 1.002 | 1.016 | |
| Llama-8B decode C1 8K | 157 | 1.045 | 1.024 | 0.997 | 0.998 | 0.995 | 1.033 / 1.016 / 1.009 |
| Llama-8B decode C1 32K | 603 | 1.110 | 1.022 | 1.005 | 1.001 | 0.997 | 0.999 / 0.995 / 0.993 |
| Llama-8B decode C4 8K | 604 | 1.051 | 1.013 | 1.003 | 0.995 | 0.993 | |
| Llama-8B decode C4 32K | 2,277 | **1.479** | 1.039 | 0.993 | 0.998 | 1.000 | |
| Qwen2.5-0.5B prefill 2K over 2K | 140 | 1.000 | **1.111** | 1.101 | 1.090 | 1.111 | 1.300 / 1.289 / 1.295 |
| Qwen2.5-0.5B prefill 8K over 8K | 1,470 | 1.009 | **1.306** | 1.281 | 1.266 | 1.265 | 1.204 / 1.201 / 1.208 |
| Qwen2.5-0.5B prefill 2K after 6K | 654 | 0.993 | **1.259** | 1.245 | 1.234 | 1.232 | 1.143 / 1.143 / 1.132 |
| Llama-8B prefill 2K over 2K | 511 | 0.996 | **1.138** | 1.128 | 1.098 | 1.095 | 1.518 / 1.520 / 1.523 |
| Llama-8B prefill 8K over 8K | 6,679 | 1.003 | **1.210** | 1.177 | 1.164 | 1.164 | 1.193 / 1.192 / 1.195 |
| Llama-8B prefill 2K after 6K | 2,940 | 1.000 | **1.194** | 1.160 | 1.150 | 1.148 | 1.134 / 1.127 / 1.129 |

MLA decode (DeepSeek-V2-Lite shape, FlashInfer's paged MLA only, ratio to
one page per sequence): pages of 16 and 64 positions 0.96–1.00, pages of 1
position 1.06–1.11, at C1 and C4 over 2K–32K cells.

Readings:

- **Block tables cost prefill in both reference engines, 9–31% (FA2) and
  12–52% (FlashInfer), whatever the block size**: `pwhole` (one contiguous
  block) costs as much as 256-position blocks. The cost is the paged code
  path (per-thread address resolution instead of tiled copies), not the
  scatter. A kernel of our own could narrow it, but every attention kernel
  we run would need that work and a D-142 requalification, and decode, where
  tables are nearly free, is not where the cost is.
- **Position-major across layers costs decode 4–48%**, growing with cells
  and concurrency (row reads 2·L rows apart defeat DRAM locality); prefill,
  compute-bound, does not notice.
- **Within each engine, contiguous per-layer rows (today's layout) never
  lost prefill and matched the paged path in decode within noise**;
  extent aliasing keeps them. Across engines the paths differ: FlashInfer's
  batch paged decode beats FA2 contiguous at Qwen2.5-0.5B C1 (13.0 against
  14.4 µs at 2K) and its own `paged-whole` is slow at long decode (one page
  gives its splitter nothing to divide), so its decode ratios are not a
  layout cost; FlashInfer's single (contiguous) and batch (paged) kernels
  are different implementations.

### VMM costs and fork by aliasing

[`state_alias_bench.cu`](../benchmarks/state_alias_bench.cu) (binary
`8bd1267b…`, source `71c5b3bb…`, built `spark-native`), driver API
directly. Minimum and recommended granularity: 2 MiB. Per 2 MiB extent,
medians of 7 rounds over 256 extents (µs):

| create | map | access (per call / one call) | second mapping of a backing | its access | unmap (per call / one call) | release |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 77.1 | 0.60 | 33.9 / 34.1 | 0.52 | 33.1 | 33.7 / 33.6 | 35.2 |

Mapping a backing a second time costs what the first mapping costs; access
and unmap dominate at ~34 µs an extent and batching does not help
(matching [vmm-batching](experiments/vmm-batching/README.md) on the older
driver).

Fork at a 32K context, per geometry and prefix: every whole shared extent
aliased, each tensor's partial tail extent mapped from a reserve handle and
its bytes copied, one access call per tensor; against today's reuse as a
device copy of the prefix into an already backed region (the real path,
through a checkpoint file and pinned staging, is slower). Medians of 7.
A rerun (`m6-r0-time2`, binary `2e348e20…`, source `60a7d7bc…`) checked
every round's fork byte for byte against the source and a write to its tail
private (63 of 63 rounds; the bench exits non-zero on a mismatch) and
reproduced every time below within 4%.

| Geometry | Prefix | Shared extents | Shared MiB | Alias fork ms | Alias release ms | Device copy ms (GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B (48 × 256 B) | 2K | 0 | 0 | 2.08 | 1.66 | 0.41 (61) |
| | 8K | 48 | 96 | 1.55 | 1.58 | 1.10 (91) |
| | 32K | 192 | 384 | 6.17 | 6.19 | 3.85 (105) |
| Llama-8B (64 × 2,048 B) | 2K | 128 | 256 | 4.22 | 4.19 | 2.76 (97) |
| | 8K | 512 | 1,024 | 16.7 | 17.1 | 9.93 (108) |
| | 32K | 2,048 | 4,096 | 69.2 | 70.0 | 38.4 (112) |
| DeepSeek-V2-Lite MLA (27 × 1,152 B) | 2K | 27 | 54 | 2.11 | 1.84 | 0.70 (91) |
| | 8K | 108 | 216 | 4.97 | 4.52 | 2.45 (104) |
| | 32K | 486 | 972 | 15.9 | 16.0 | 9.40 (109) |

An alias fork costs 33.8 µs a shared extent (Llama-8B 32K: 69.2 ms for
2,048) plus the tails' copy, about 1.8× a device copy of the same bytes,
and duplicates none of them; release costs the same again, off the request's
path.

### VMM work beside a running kernel

A memory-bound kernel reading 1 GiB, alone and while another thread maps,
grants access to and unmaps 64 aliased extents in a loop (5 rounds,
medians):

| | Alone | Beside the other |
| --- | ---: | ---: |
| Kernel read of 1 GiB | 4.53 ms (238 GB/s) | 4.76 ms (+5.2%) |
| VMM cycle of 64 extents | 4.00 ms | 12.8 ms (3.2×) |

Read bandwidth through the backing before any second mapping existed was
235.2 GB/s; after it, 235.5 through the original mapping and 235.5 through
the alias (rerun, 9 reads of 1 GiB each; the first run, without the
baseline, gave 238.4 and 238.2).

VMM work does not wait for running kernels (D-033's observation holds), but
each side slows the other: a fork's mapping beside decode stretches about 3×
and costs the decode a few percent while it runs. So fork work belongs on
the VMM lane between or beside chunks as today's growth does, bounded per
step if the decode cost shows end to end (R3e measures it).

## Sharing grain

One extent holds 2 MiB / cell bytes cells of a tensor (fractional cells
straddle extents; byte-wise sharing handles them). In a dense or MLA
layout every growing tensor starts on its own extent and nothing is packed
beside it, so a fork copies at most one extent per growing tensor
(tensors × 2 MiB, the last column). A layout with packed, banked or
mutable tensors also copies every extent holding any of their bytes (the
next section's rule).

| Family, tensor (encoding) | Cell bytes | Positions per extent | Growing tensors | Most a fork copies |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B K or V (F16; FP16 and EXL3 alike) | 256 | 8,192 | 48 | 96 MiB |
| Qwen2.5-7B K or V (F16) | 1,024 | 2,048 | 56 | 112 MiB |
| Llama-3.1-8B, Qwen3-8B K or V (F16) | 2,048 | 1,024 | 64 / 72 | 128 / 144 MiB |
| Llama-3.1-8B K or V (Q8_0 state) | 1,088 | 1,927.5 | 64 | 128 MiB |
| Gemma 3 27B global-layer K or V (F16) | 4,096 | 512 | 2 a global layer | rings snapshotted whole |
| MLA latent 512 + rope 64 (F16) | 1,152 | 1,820.4 | 1 a layer | 54 MiB (27 layers) |
| Compressed KV, ratio r (`kPerBlock`) | c | 2 MiB × r / c positions | 1 a layer | 2 MiB a layer |
| Recurrent, convolution, rings (`kFixed`, `kRing`, `kPositionRing`) | | not shared | | snapshot, whole |

The grain is physical only: lookup and reuse stay at exact token positions
(retention-policy.md), and entries need no block alignment (Publish below).

## Design

### Terms

- **State block:** one 2 MiB extent of a stage's region, identified by
  (state identity, stage, extent index) and a **lineage**: an ID assigned
  when the block is sealed (first shared), plus its generation. It has at
  most one physical backing at a time (occupancy, counted once: pager
  invariant 5) and zero or more **places** (branch region, offset) mapping
  it. Its offset is the same in every branch, so an alias never moves a
  position. Lineage is not backing: a spill and restore gives a block new
  backing with the same lineage and generation.
- **Shareable at n:** every byte of the extent a tensor owns lies in
  committed cells of non-replayable `kPerPosition` or `kPerBlock` items at
  `n` (cells below `n`, completed blocks below `n / ratio`; padding no
  tensor owns neither blocks nor counts, and a `replayable` tensor, which
  may recompute cells below `n`, always stays private), and the extent
  intersects no
  `CheckpointWrites(layout, n)` range of **any** item. Extent-level, not
  item-level: `ExtentLayout` starts a bank's continuation (DeepSeek V4's
  compressed cache after its ring) inside its predecessor's extent and packs
  small tensors (compressor rings, `kFixed`, `kPerRow`) at 256 bytes after a
  growing tensor's end, so extents mixing committed cells with uncommitted
  or mutable bytes are never shareable (a bank's fully committed interior
  extents are). Every
  other initialized extent is **private**.
- **Logical identity** (R1) is the lookup key: the token hash chain within
  retention-policy.md's identity components. **Physical identity** is the
  ordered list of block lineages and generations, plus the private
  snapshot's own identity; an entry adopts only its exact chain (never
  blocks of another history with matching tokens, Foundry Local), and a
  mutable snapshot records the lineages it pairs with.
- **Holders:** a retained entry holds a **claim** on each block it covers;
  an admitted request holds a **lease** (D-007's separation). A block is
  freed only when no claim, lease, outstanding consumer or alias place
  remains.
- **Branch region:** a slot's `LiveState` region becomes a virtual
  reservation a branch maps blocks into. Reservations cost no memory, so
  serving may hold more regions than slots, and an idle entry may keep its
  places mapped until its region is needed (lazy unmap, as D-033's handoff
  parks backing still mapped).

### Catalog accounting and recovery

- A block counts once in occupancy, whatever its holders. It is
  `kRetainedState` (against `M_state`) while only claims hold it and
  `kLiveState` while any lease does: leased blocks count in `R(G)`
  (retention-policy.md, invariant 7), and each admitted request's capacity
  grant covers the blocks it leases (D-050), so a sharer's retirement never
  strands another. The last lease ending returns it to `kRetainedState`, or
  frees it with no claim.
- Until R5's durable block store, a block's recovery is: unleased (claims
  only), a reclaim victim that is **dropped**, invalidating every claim on
  it (those entries miss); leased, preserved like today's live state, so a
  spilled slot writes back the blocks it leases into its own spill file and
  restores them as private backing (sharing lost on restore, contents
  exact; invariant 4). R5 replaces both with block-granular spill.

**As built (R3c, 2026-12-16).** A block is a catalog extent
(`catalog/catalog.h`): `ExtentView::places` counts its alias places
(`AddPlace` under a live lease naming the block, before the VMM lane maps
it; `RemovePlace` after the lane unmapped it), its home place being the one
its load maps; `ExtentView::lineage` is assigned by its first claim and
cleared with its last claim or any change of contents (an unclaimed
block's writer may append in place, unseen by the catalog, so neither
generation nor lineage would record it: a fork leases in its lookup's
transaction, and pre-R5 a write-back restore is private, unsealed).
R5's spill of a claimed block keeps both. While any alias place remains, the
catalog refuses eviction, invalidation and in-place replacement (`kHeld`)
and the block is not `Evictable`, so it never asks the provider to release
a backing the provider would refuse (R3a); a block left with places but no
holder counts as held (its unmap pending), never idle. Recovery's drop is
`DropClaimsOn` (refused `kHeld` for a leased or registered block); the
leased path's write-back into the leasing slot's spill file and its private
restore are `LiveState`'s (R3d, `SpillTrack`). The lease, the claim and the
place are separate (D-007): an entry's expiry between a fork's lease and its
mapping leaves the lease to hold the block, and a place outlives both.

**Completion-aware release (decided in R3c).** The catalog keeps the
structural guard and its holders bring the proof, since the catalog never
waits (D-007, D-048): a block's backing is released only through an
eviction ticket, which the catalog refuses while any lease, claim,
registration or alias place remains. A lease ends only once the scheduler
has seen every operation under it retire (its fences, as today); a claim
holds no consumer; a place is removed only after the VMM lane's unmap,
which `LiveState` (R3d) issues only after the leases of the work through
that place ended, and never removed after an unknown unmap outcome (the
block stays charged, invariant 8). R3d's tests cover a cancelled
adoption's unwind in that order; R3c's cover the catalog's refusals while
a place outlives its lease.

**As built (R3d, 2026-12-16): `LiveState`** (`engine/live_state.h`,
`live_state_sharing.cc`). A branch's region records, per extent, the
block mapped there from another branch (its place, and the block's home
address, the copy-on-write source); its own extent there stays
nonresident, and `extents()` names the block, so the branch's closures
lease it. Everything below runs between jobs with no request open on the
stream it names (R3e wires it into requests).

- `Adopt` follows the fork order: one `Call` resolves the blocks (an
  entry's `ClaimClosure`, whose chain they must be, sealed: another
  history's blocks with matching tokens are refused; or an idle peer's
  current contents), leases them with the copies' source extents, checks
  each place free and adds the places; the VMM lane maps a region's
  blocks in one command (`RegionWork::kAlias` with `places`: each run of
  adjacent places by `MapAliases`, all or nothing, after moving a lazily
  parked handoff backing off the place; since R3e2a, one wait on the lane,
  which refills its handle reserve between commands); `Use` grows the
  private extents from the zero source; one job copies `ForkCopies`
  device to device; the lease ends last. A known failure unwinds in
  reverse (unmapped, places removed, private extents discarded, lease
  ended: a miss); a copy whose end is unproven quarantines the branch
  with its places kept until a fence and `Clear`. An unknown map or unmap
  outcome quarantines it for good (its places never removed, the blocks
  charged, the reservation and their backing undetermined; teardown leaves
  them). The VMM lane concludes such an operation (`no_further_access`:
  the call returned, and it leases nothing), so the node serves on; region
  work's unknown outcomes, which stay unproven, would hold the caller's
  wait until the node gave up.
- `Publish` claims whole used extents (own or mapped) for an entry (R4).
  It and `Adopt` mark the owner's extents shared, a host hint: `Guard`
  checks hinted extents in the catalog (a claim, a registration, a place,
  or a lease but the writer's request's, counted only where that
  request's closure holds the extent: `PagedNode::RequestLeases`, the
  driver's books) and refuses the owner's write in place, since shareable blocks lie below the cut and only a rewind
  meets one (R3e3: no product path does; the refusal is the answer); a
  mapped extent is copied on write (lease the block, unmap
  the place, remove it, grow the own extent, copy from home). A restore
  `Copy` into a mapped extent is refused, and into a hinted one while the
  catalog shows another holder (the guard's check; a hint outlives an
  expired entry). Promotion maps fresh
  backing at the branch's own place, never re-grants access on an alias
  (R3a's poison note). The owner cannot rehome a block others hold, since
  its catalog identity is the region's extent at that offset; since R3e2a
  it moves to another region instead (below). Since R5b2b a
  per-position continuation's `Publish` also claims its private part in
  place (below).
- Slot recycling: `Clear`/`DiscardGrowingState` and `Retain` unmap the
  branch's places (`kUnalias`, then `RemovePlace`) and leave an own block
  others hold (a claim or place) to them, **detached**: out of the state,
  its saved spill generation forgotten. Growth over a detached offset is
  refused while any holder remains (so a clear moves the branch to a
  fresh region first, R3e2a); `CollectDetached` (also run by that growth) invalidates and evicts
  it once the last holder ended, and the offset grows from zeros again.
  A detached block keeps its write-back place (a clear resets only the
  state's own sources), so an eviction once its holders let it writes it
  back, and teardown evicts detached blocks with the state
  (`SlotLifecycle::detached_state`, in `ModelRunner::managed_extents`).
  `DropAliases` clears an unmapped place's alias and used flag together,
  so a partly failed unmap leaves the books consistent.
  This is the pre-R5 recovery's unmap path: `DropClaimsOn` frees nothing
  while a branch maps the block, and that branch's trim or clear (its
  entry missed) is what releases it, bounded by one unmap per run.
- Spill (pre-R5, `SlotLifecycle::Spill`): `Unshare` makes every mapped
  block private first (the cohort's held request ended first, as a
  `Clear` ends it; recorded as written in its `SpillTrack`, so it is
  written back; sharing lost on restore, contents exact), and
  `LeaveShared` drops from the evictions the own blocks a claim or place
  holds (not a lease: the spilling slot's held request leases all of
  them), which stay resident and in the state (a later eviction writes
  them back like any other). Unshare grows each mapped block's private
  extent before the spill frees anything, 2 MiB a block beyond the
  state's own; a growth refused for room after the places were unmapped
  quarantines the branch, its state lost: recovery discards such a slot
  (one holding no extent is kept only with no positions), never keeps it
  (R5's block-granular spill, written from the block's home, has no such
  transient). A block left from what the spill would write is not in the
  file: a write in place advances no content generation, so its saved
  generation, which the catalog would still call current, is forgotten
  (`ForgetSaved`: no eviction skips writing it), and its range is
  recorded as written in the `SpillTrack` after the spill marked the file
  current, so `kept_whole` never vouches for the file and the next spill
  writes the block. R5 replaces both.
- Audits: `CheckResidency` checks a mapped extent's block is resident live
  state at a place and its own extent nonresident, and lets a spilled
  slot's block that others hold stay resident; `CheckAliases`
  (`SlotLifecycle::CheckResidency`) matches every catalog place on a
  model's extents to a branch's recorded one, so a leaked place is caught,
  and refuses an own extent a claim, place or registration holds that is
  neither marked shared nor detached (a holder the guard would miss).

For R4, R3e and R5: R4's entries publish through `Publish` (only shareable
extents) and R4 drops their claims; R3e forks them through `Adopt` with the
entry's claim and runs `Retain`/`Clear` on idle branches whose entries
missed; R5's block store replaces `Unshare`/`LeaveShared` and the
write-back of detached blocks.

**As built (R4, 2026-12-16).** Entries publish through `Publish` at
retirement (target stage only); before a branch's state is cleared,
rewound or spilled, its entries' claims drop (lost state also ends them)
and `Guard` clears the marks, so `LeaveShared` and detachment never meet
an R4 claim. `Adopt` is not yet called: it needs no request open on the
model's stream, which a cohort holds while any member runs, and a
slot-level adoption that sets the slot's positions and drafters; R3e wires
it (with `Guard` in chunk planning) once branch regions leave slots.

**As built (R3e1, 2026-12-17): forks between slots.** `SlotLifecycle::Fork`
(`engine/slot_lifecycle.h`) is the slot-level adoption: an active,
unborrowed destination takes a resident, settled source slot's whole state
at the source's positions. Per stage it maps the extents
`ShareableExtents` gives at the stage's own count (the target's
positions; a catch-up drafter's `min(positions, cursor)`,
`DecodingOrchestrator::Settled`, the positions while its reset is
pending; so a drafter's stale rows below the positions are copied, never
shared) intersected with the source's initialized extents, and copies the
rest device to device (`ForkCopies` at the positions, a replayable
tensor's bytes always among them); a layout without the extent grain
copies its whole footprint. The destination is byte for byte the source's
(the fake backend's `ForkSlotTest`). The adoption leases and copies on
its own, so the cohort's held request ends first (as a spill's copy on
write ends it) and opens again once it is done; the private extents grow under
the budget, and a capacity refusal is `state_refused` with the
destination empty. Serving (`Llm::ForkPeerFor`) forks an idle peer's
pages and a shared-prefix leader's restored state this way, replacing the
pinned-staging copy through the host; a fork cuts only at a peer's whole
history (a prefix of the prompt and media-safe, as before), never inside
a bidirectional span. In R3e1 the owner could not move off a block, so a
slot that cleared, or restored over its own state, first had every slot
mapping its blocks copy them on write; R3e2a's branch regions (below)
replaced that. A slot restoring into its own mapped blocks first
unmaps them (a whole snapshot) or copies them (one reaching below a
stage's share bound); and a swap, paged (`EvictPaged`) or whole
(`PrepareOutgoing`, before it sizes room or snapshots generations),
first makes every branch's mapped blocks its own
(`SlotLifecycle::Unshare`, `Llm::UnshareState`; the catalog refuses to
evict a block mapped elsewhere); a branch whose copy fails is released.
A slot's mapped blocks becoming its own first drops its branch's
published entry (`SlotLifecycleOptions::before_unshare`): that entry's
claims name the source's backing, which the copy no longer is (since
R3e2a only a swap's copy and a cleared source's refused move, whose
fallback is this copy, reach this; since R5b2b that fallback first ends
every entry claiming the blocks, `release_claims`, and an entry that
claims its whole state outlives its branch's loss instead of ending). The copy-on-write guard runs in `RecordWrite`
for a slot whose state shares (`LiveState::may_share`), and only for a
stage whose write starts below the highest count it shared at
(`LiveState::share_bound`, Publish's and Adopt's count; a block
shareable at n is one no write from n on changes), so an append, an
entry's owner's included, is one compare: the
stage's `CheckpointWrites` from the write's position (the step's own
stage; the others, which a step writes only from the positions on, from
there, so a lagging drafter's catch-up never meets the target's blocks)
against its mapped and marked extents (a mapped one is copied when no request is open,
refused inside one; a marked one another holder keeps is refused), so
only a rewind into shared blocks ever meets it. R4's source-change hook
now clears marks only (`LiveState::Unhint`), never copying a mapped block.
Measured on GB10 (`DenseForkGpu`, exclusive, 21 rounds, 2026-12-17): the
fork continues bit-identically to its source continuing its own state
(heads, tokens, logits; Qwen2.5 0.5B FP16 and EXL3 4.0). EXL3 at a 32K
context with a 9,000-token peer maps one extent of each of its 48 K and V
tensors: median 7.65 ms and 96 MiB private against 12.60 ms and 192 MiB
copying everything device to device. The FP16 artifact admits 8,192
positions, one extent a tensor, never whole below a fork's count: nothing
maps (6.36 ms against 6.34 ms, 96 MiB either way).

**As built (R3e2a, 2026-12-17): the owner moves off.** Branch regions
are decoupled from slots: per stage, `SlotLifecycle` keeps a pool of
region holders (`LiveState`s no slot uses), and a slot's stage whose own
blocks others hold (detached after a clear, or shared below the stage's
share bound when a restore reaches under it) moves to a free region
(`LiveState::SwapRegions`: regions, spill file, sharing marks, detached
and zeroed sets trade places; the snapshot and commit stay with the slot)
instead of every sharer copying. The old region, with the blocks its
holders keep, becomes a retired holder; `CollectRetired` (run before each
move) evicts what no holder keeps once the last claim or place ends, and
a holder with nothing left is reused. A new holder is a growing region
with an unnamed spill file, its places pinned like a slot's; one that
cannot be registered or pinned is released at once (`Retire`: its
reservation, catalog extents and host charge; kept for teardown only
where the node refuses), so repeated refusals accumulate nothing. A named
spill file (D-105's per-slot name, `KeepBranch`) follows the slot
(`LiveState::ReplaceSpill`: the new file made under a temporary name and
renamed over the name once registered, so a failure leaves the name's
file, still the source's, as it was). Moving changes the slot's addresses: the
runner first settles what binds them (`region_moving`,
`ModelRunner::PrepareMoveOf`: between jobs only, no batch or unproven
flight, any pipelined step drained; a refusal moves nothing), and after
all its stages swapped rebinds the slot's plans to the new addresses once
(`region_moved`, `ModelRunner::RebindPlansOf`, `PlanCache::RebindIf`;
like `DropPlans` it forgets the completed route and any prepared commit
binding the slot):
a shared plan (J1c's `SlotProgram`) takes the new region's `RebindTable`
in place (`SlotProgram::Retable`, its tensor uses and coverage checked
again, host bytes unchanged), as another assignment's would; a plan that
is not shared (routed, not rebindable, another residue) is dropped and
planned again; every recording of the slot's plans is dropped (a graph
holds the old addresses), its next use launch by launch as a new plan's
first. Where it runs: `Clear` and `ClearIdle`, a fork's destination, and
`PrepareRestore`
(a whole snapshot, or one reaching below a stage's share bound: the slot
moves off and self-forks the footprint's shareable extents through
`Adopt`, copying the rest; it has no copy fallback. As first built, the
old region's remainder was discarded at once, so any failure once a
stage moved, a growth refused for room included, lost the state; since
R3e2b the old region stays whole until the restore's growth is granted
and a failure moves the slot back (below). A clear
always moves (`SlotLifecycle::MoveOffHeld`); R3e1's copy
(`ReleaseSharers`: the sharers copy the detached blocks on write) runs
only where a move is refused (the runner mid-batch, a borrowed or
verifying stage, no region to be had), so a source's next growth is
never refused while forks live (`release_stats` counts both). Rule 11's
reasoning (owner's decision, 2026-12-18): the move measured faster in
every cell timed (below: clear plus the next prompt about 0.6x R3e1's on
dense EXL3, and on the MoE as R3e2b measured it below); the copy costs a
block of memory per sharer (N sharers, N copies) and drops each fork's
published entry (`before_unshare`), which a move keeps; and the measured
choice this slice first built (each side measured once, then the
cheaper by estimate) was not sound: its move estimate summed every
cached plan that ever bound the slot, stale shapes included, so it grew
until the copy won for good and the warm move was never measured again,
while re-planning is lazy (only the shapes used again pay it). A free
region beyond one for each slot whose state shares is released at once
(`CollectRetired`, run by every clear and move: `LiveState::ReleaseRegions`,
`PagedNode::ReleaseState` forgets its places, catalog extents and
reservation; no fixed count, D-102). A
published fork whose source clears and moves keeps its entry and its
mapping (`ForkSlotTest`). Catalog accounting is unchanged: a moved block keeps its
identity in the retired region and counts once; holders' extents join
`CheckResidency`'s owner set and `managed_extents`. Entries outliving
their source and forks from entries are R5b2b's (below); an in-request
owner rewind into shared blocks stays refused by the guard (no product
path makes one, R3e3 below), and DeepSeek's compressed contract is
verified under forks (R3e3); a swap still copies
mapped blocks (`Unshare`) until R5b2's block-granular spill lets claimed
blocks leave residence.
Measured on GB10 (`DenseForkGpu`, one exclusive job on `spark-b`, ABBA
against R3e1, 21 rounds an arm, 2026-12-17; bounds written before the
run): Qwen2.5 0.5B EXL3 4.0 at a 9,000-token peer clears a forked source
in a median 6.6 and 7.2 ms against R3e1's 17.5 and 20.2 ms (its fork
copying 96 MiB; 14 to 42 ms a round), 20 of 21 clears moving and the
exploratory second copying. The source's next 16-token prompt takes 8.4
and 8.9 ms against 8.4 and 8.4 ms: the moved slot's shared plan rebinds
(0.9 ms over 21 rounds); the only planning on either arm is round 0's
first (37 ms), and nothing captures again (before the rebind, a move
planned again: 46.8 and 47.4 ms).
Clear plus that step is about 15 and 16 ms against 26 and 29 ms. The
shared fork had read bimodal on both arms (R3e1 7.6 to 39.2 ms a round,
medians 9.6 and 13.9 ms): `Adopt` submitted one alias command for each
run of adjacent places, and each waited behind the backing lane's
handle-reserve refill (at most one create per command, 48 scattered runs
a fork). One command a region (`RegionWork::places`, mapped run by run
all or nothing) makes it unimodal and faster: medians 5.5 and 7.4 ms,
rounds 4.9 to 9.4 ms, faster than R3e1 beyond its +-10% bound. Verdict
(orchestrator, 2026-12-18): accepted; that bound guarded against a
regression, and the fork is faster because a cause that predates R3e2a
(one alias command a run) was fixed. The fork
copying everything reads 11.5 and 13.5 ms against 13.6 and 12.4 ms. FP16
maps nothing at that context and moves nothing: every cell within its
bound (clear 1.26 ms either arm; next 7.7 and 7.5 ms against 7.3 and 7.5).
Measured again with every clear moving (the copy only a refused move's
fallback; `spark`, one exclusive job, two runs of 21 rounds of this build,
2026-12-18; not interleaved with R3e1, whose numbers above are the
comparison): all 21 clears moved in each run, none copied. EXL3 clears in
a median 7.35 and 7.65 ms (6.5 to 8.5 ms a round); the next 16-token
prompt takes 9.13 and 9.16 ms (rebinding 0.9 ms over 21 rounds, nothing
planned again after round 0's first, nothing captured), so clear plus
that step is about 16.5 and 16.8 ms against R3e1's 26 and 29 ms (0.6x).
The shared fork reads 7.17 ms either run; FP16 moves nothing (clear 1.28
and 1.26 ms, next 7.46 ms either run).

As built (R3e2b, 2026-12-18). *The MoE, timed.* Qwen3.8 35B-A3B
(`Qwen38*ForkGpu.TimesTheClearOfAForkedSource`, every staged format; one
exclusive job on `spark`, bounds written before the run: the move at most
1.00x the copy on clear plus the next prompt, per format), a source forked
at a 5,000-token peer cleared, then a 16-token prompt and the peer's
5,000-token re-prefill, against R3e1's copy (the never-in-product
diagnostic `SlotLifecycle::set_refuse_moves`), ABBA blocks of 5 rounds
in-process after a warm round (10 rounds an arm), medians in ms:

| Format | Clear move / copy | Next prompt move / copy | Sum move / copy | Ratio |
| --- | --- | --- | --- | --- |
| GGUF | 17.3 / 35.2 | 101.1 / 100.9 | 118.4 / 136.1 | 0.87x |
| ModelOpt NVFP4 | 17.8 / 43.3 | 98.8 / 99.6 | 116.5 / 142.9 | 0.82x |
| NVFP4 + MTP drafter | 29.6 / 50.1 | 110.7 / 111.3 | 140.3 / 161.4 | 0.87x |

Every move-arm clear moved and every copy-arm clear copied; the peer's
re-prefill is the same on both arms (GGUF 2,825 / 2,820, NVFP4 1,454 /
1,452, MTP 1,476 / 1,475). Nothing was planned again after a move: the
moved slot's programs rebound (31, 44 and 78 ms over the 10 rounds), and
the drafter captured 20 graphs again (6.3 ms in all). Qwen3.8's experts
are resident, so its programs are shared ones; a routed program (experts
on demand, `lowered_.routing`) is still planned again after its slot
moves, untimed, so no rebind of routed plans was built.
*A refused restore moves back.* `PrepareRestore`'s moves
(`MoveForRestore`) stay pending (`PendingMove`: the stage, its old
holder, a named place's temporary name) until the restore's growth is
granted; the old region is kept whole (no discard) until then, and the
growth protects it (`KeepFor` with the pending moves: never its victim),
so a restore's peak is the old state plus the new footprint's own extents.
Granted, `CommitMoves` names the new spill files (`NameSpill`, the
`.moving` name over the slot's) and discards the old holder's remainder.
Any failure before then (a stage's move refused, the self-fork refused,
the peers' closures, the growth) undoes them (`UndoMoves`): each stage
swapped back in reverse, its temporary file removed
(`ForgetSpillName`), its spill record (`SpillTrack`, what a spill would
write) back as it was, the holder's growth discarded, the plans rebound
back if they had moved; the state is as it was, and a refusal for room
(the self-fork's `Adopt` or the growth over budget) is one to retry
(`state_refused`), any other failure one the caller recomputes from.
The undo cannot be refused by the runner (it is still settled from the
move, so `region_moving` is not asked again); a stage that cannot swap
back loses the state (quarantined, invalidated). A whole restore keeps
nothing of the old state, so a growth refused for room beside it commits
the moves (the old remainder released) and grows once more, as a restore
that never kept it would; refused again, the state is lost and
recomputed, as before (`release_stats().committed_to_fit` counts these).
Tests: `RestoreMoveTest` (a refused self-fork, a later stage's refused
move, a rewind refused for room and retried, a
growth refused after the plans moved, which rebinds them back, a
whole restore that fits once its old state goes, one that never fits)
and `NamedRestoreMoveTest` (a spilled and restored source's named
files kept under their names and still current, the retry naming the
new ones); on GB10, `DenseForkGpu` rewinds a forked
source with the budget filled and finds its region, state and fork as
they were.

**As built (R3e3, 2026-12-19): the in-request rewind traced; DeepSeek's
compressed contract under forks.** *No product path rewinds into shared
blocks inside a request.* The target's steps never write below the
positions: `ModelRunner::CheckAdmission` requires a target segment's
`past` to equal the slot's positions, and a verify writes from the
positions on; a target rewind is always a restore between steps
(`PrepareRestore`: turn, shared-prefix and peer restores, which move
since R3e2a/b) or a clear (which moves), and `ReusePrompt` reuses live
history only whole. A catch-up (MTP) drafter rewrites its own rows from
its cursor, but at or above its own share bound by construction (its
stage is shared at `min(n, cursor)`, a fork's destination resets its
drafters to the positions, a chunk restart begins at or above the fork
point, and a drafter model publishes no entries). So `RecordWrite`'s
guard refusal stays the answer: clean, retryable and state-preserving
(`ForkSlotTest.TheGuardRefusesARewindIntoSharedBlocksOnEitherSide`: both
states as they were, the owner usable, an append still running). An
in-request move was built and dropped in review: run before admission,
it moved state for steps later refused, and it ended the held request
before pipelined work drained. **Requirement for any future feature that
rewinds inside a request** (a re-rendered prompt rewinding live history,
a draft rollback below a share): move off first, with the step validated
(shape, admission) before any move, the pipeline drained and completed
pipelined results dropped before the request ends, and the plans rebound
before the step plans.
*DeepSeek V4.* The generic rule is its compressed contract (Hybrid and
compressed contracts above): its CSA, indexer and HCA caches share the
extents wholly within completed blocks; the raw window (a ring, or the
full window's uncommitted cells), the compressor rings with their overlap
carry, the block under construction and the dummy row stay private and
are copied (`ForkCopies`). No contract, layout or artifact change.
`StateContractTest.DeepSeekSharesOnlyCompletedCompressedBlocks` checks,
at the models test's shape, that every shared byte is a completed
compressed block (or a committed full-window cell); on GB10,
`Dsv4EngineTarget.AForkedPeerSharesItsCompressedBlocksAndContinuesExactly`
and its DSpark twin (32,768 cells, a 20,005-token peer; one exclusive job
on `spark-b`, 2026-12-19) pass: the fork maps blocks, its head, four
tokens' logits and every stage's settled state are bit-identical to the
source's own continuation, and the source's clear moves off with the
fork's mapping kept and the moved slot's head an unmoved slot's. DeepSeek's entries are adopted since R5b3
(snapshot entries, below): its rings' snapshot is kept with the entry.

**As built (R5b2b, 2026-12-18): entries outlive their source and are
forked from.** *The private part, claimed in place.* For a stage whose
every item holds non-replayable cells per position
(`SlotLifecycle::PerPositionOnly`: full-attention KV, MLA latents), a
retiring branch's `Llm::PublishBlocks` claims every used extent at its
positions (`UsedThrough`): the whole blocks `ShareableExtents` gives and
the extents past the last of them, the entry's **private part** (its
tail rows), with no copy (`PublishedBlocks::own`). Those rows below the
entry's count are written by nothing later: the branch appends from its
positions on (above `share_bound`, the guard's one compare), and a rewind
below them moves it off (R3e2a/b); bytes past the count in a private
extent are not the entry's, and a fork copies only its rows below it
(`ForkCopies`), so two entries claiming one tail extent at different
counts each read their own rows. The claim counts in `M_state` like any
other (`retained_bytes`, the catalog's distinct extents): the entry's
private part is counted, once, beside its branch's live use of the same
extent. A model with drafter stages, or a stage with any snapshot item
(rings, recurrent, compressed), publishes as before (whole blocks only,
none with drafters): a snapshot contract has no validated restore from an
entry, so its entries are never adopted and still end with their branch's
state (until R5b3's snapshot entries, below; drafter stages still). *Outliving.* The branch's loss (`SourceChange::kLost`: a clear, a
release, a restore's rewind, a fork over it) no longer ends such an
entry: it leaves the branch (`ServingRetention`'s `attached` cleared; the
lookup then names no source) with its claim, and the branch's clear or
restore moves off the claimed extents (R3e2), which stay in the retired
region until the retention policy ends the entry (R6's victim order,
`M_state` cap, sweep, or the reclaim order's `kRetainedEntry` take, which
now credits a retired region's blocks its claim alone holds, or those
only it and the entries it contains claim (an earlier turn's entry whose
blocks all lie in its claim, ended with it; entries that only share a
prefix stay apart):
`Llm::DetachedState` includes `SlotLifecycle::retired_extents`, and
`Llm::CollectDetached` runs `CollectRetiredState`). The branch's later
spill or refused write-back concerns only entries still resting on it; a
drop of its idle state (`ReleaseIdleState`), a fault's recovery, and a
copy on write that takes the branch off blocks it
mapped (`before_unshare`), end even an own entry (`SourceChange::kEnded`). A
clear whose move is refused first ends every entry claiming the blocks it
must take back (`SlotLifecycleOptions::release_claims`,
`ServingRetention::EndClaiming`), so its next growth is never refused; a
swap or eviction of the model ends the entries that outlived their
branches (`ServingRetention::Departs`; since R5b2c those that own their state are first spilled onto the entry store when the value gate and budgets admit them, `ServingRetention::Outlived`) and
evicts the blocks only they held (`Llm::CollectDetached`: a retired
region's blocks are in no state list the write-back takes).
*Forks from entries.* `SlotLifecycle::ForkEntry(slot, claim, m)` takes
the claim, not a source slot: it finds each claimed extent's region and
index (`LiveState::Locate`, over the slots' states and the retired
holders), maps the extents shareable at `m` (the claim's blocks, wherever
they live: `Adoption::blocks`), grows the rest of the footprint at `m`
zeroed and copies `ForkCopies(m)` from the region holding the private
part, whose extents may be detached there (`Adopt` allows that with an
entry, and checks in its one transaction that every block it maps is the
claim's, and every extent it reads that the claim holds is at its sealed
generation, a detached one only if claimed: a gone or changed entry is a
miss). Any `m` up to the entry's count is exact for per-position
state; `ForkEntry` takes that sealed count and refuses an `m` past it
(the private extent's later rows are a later turn's). A fork whose
private copies rest in more than one region (a shorter fork of an
already-forked entry whose tensors' cells differ in size) is refused and
recomputes (until R5b3, below: each copy from where it lies). Serving offers a hit whose claim holds its whole state to the
request's prompt (`Llm::OfferEntry`, the prefix's XXH3-128 checked again
at use); `ReusePrompt` forks from it (`ForkEntryFor`, reuse `retained
entry`) only when it reuses more of the prompt than every other source
would (the live history, a turn checkpoint, a shared-prefix checkpoint,
a peer's pages; a tie goes to them), before trying them; a miss after
the fork's clear falls through to the shared-prefix and peer paths. *Lineage across a
restore.* An entry is named by its claim, so its blocks keep their
lineage and generation across its branch's moves and restores (a
restore's self-fork maps the same extents). *Entries on the store
(R5b2c).* A spilled entry's blocks are keyed (incarnation, lineage,
content generation), its shareable blocks as its shared part (written
once for every entry claiming them unchanged), the rest private
(`SlotLifecycle::EntryExtents`, `CopyEntryExtent`). A hit restores into
the request's own region, not a fork: the footprint at the reused
prefix (`SlotLifecycle::EntryRestorePlan`) is read from the store, each
slot digest-checked in host memory, the rows a fork would not keep
zeroed, and completed as a checkpoint restore
(`Llm::RestoreEntryFor`). The restored extents get the branch's new
lineage when a later turn publishes them; each remembers the store slot
it came from at its content generation (`Llm::restored_blocks_`), and a
spill of an entry claiming it unchanged (its bytes, copied to host memory,
hashing to the slot's digest: a generation does not see an unclaimed
block's in-place writes) binds its new key to that slot
(`SpillStore::Bind`), so the store copy is the re-bound lineage's and
re-eviction writes only new blocks.
Tests: `EntryForkTest` (fake backend: an entry outliving its cleared
source and forked exactly at its count and at a shorter prefix, its
retired region collected once it ends; a fork from a live source's entry
reading none of the source's later rows; a gone entry a miss and a count
past it refused; a refused move ending the claims so the source grows; a
rewound source leaving its entry whole); `ServingRetentionTest
.AnEntryOwningItsStateOutlivesItsBranch`; on GB10, `EntryForkGpu`
(Llama 3.2 1B, Qwen2.5 FP16 and EXL3 4.0, GLM-4.7-Flash where staged: a
new conversation after its branch cleared forks from the entry and
continues exactly as the source did, no leak into an unrelated turn;
on Qwen3.8 35B-A3B GGUF, a hybrid MoE, nothing outlives the branch's
clear, though R4 publishes none of its turns here: a snapshot contract
needs a snapshot at the input's end, which its turn checkpoints, taken
at the stable boundary, are not). TTFT of the next turn as a new
conversation on GB10 (`--gpu`, 10 runs an arm, ABBA, narrowed sm_121
build): forked from the entry against recomputed, Llama 3.2 1B Q4_K_M
(3,348 tokens reused) 24.90 ms [22.75, 36.17] against 134.85 ms
[133.88, 145.14] (5.4x); Qwen2.5 0.5B FP16 (5,542) 26.81 ms [26.18,
70.39] against 183.04 ms [182.03, 211.27] (6.8x); EXL3 4.0 (5,542)
24.55 ms [22.78, 59.92] against 128.85 ms [127.38, 183.18] (5.2x).

**As built (R5b3, 2026-12-19): snapshot entries; nested forks across
regions.** *Snapshot entries.* A snapshot contract (one stage of state
blocks whose items are not all per-position cells: Qwen3.8's recurrent
and convolution state beside its full attention, DeepSeek V4's raw
window, compressor rings and blocks under construction beside its
compressed caches; `Llm::SnapshotEntries`) publishes its entry as a
snapshot at the input's end. Admission asks for one when the turn would
publish (`TurnRetention::snapshot_room`: the retained-state cap the
entry must fit, re-derived each time the turn's fresh generation begins,
after a preemption or a yield before it too; `Llm::WantEntrySnapshot`).
The snapshot stays off the first token's path: once that token is out,
before the first decode step changes the state (`Llm::
CaptureEntrySnapshot` at the head of a scalar step, a generation wave
and a mixed wave; at retirement for a one-token turn that never steps),
`Llm::SnapshotEntryFor` takes it, and `SlotLifecycle::
SnapshotEntry` takes one claim over the extents shareable at that count,
left in place and sealed (the branch's guard raised to it, as `Publish`
does), and the rest of the footprint there (`ForkCopies`: the committed
cells of tail extents and the mutable snapshot, the rest zero), copied
device to device into a region holder of its own (`FreeHolder`, `Adopt`
with no block mapped); `LiveState::Publish` over two states makes the one
claim, and the holder's discard leaves its extents detached to it (a
retired region, collected once the entry ends). The branch is unchanged
and generates on. At retirement the snapshot of exactly the input
(position and XXH3-128 checked) is the entry's state
(`Llm::TakeEntrySnapshot`): `own`, its `count` the input's end, its one
restore point; any other path drops it (a non-publishing turn, a new
prompt on the branch, an idle branch's collection, a preemption, a yield,
a request freed unretired, teardown). A client gone at the first token
copies nothing; one past the cap is never taken (`SnapshotEntry`'s
`max_bytes`, before any copy); and unpublished snapshots, every model's,
are dropped when the reclaim order falls short, before active work waits,
is set aside, borrows the budget back or is refused
(`Server::RelieveRefusedState`, which every refused path asks:
`Server::DropHeldEntrySnapshots`). Such an entry rests
on no branch from its publication (`ServingRetention`'s `attached` false:
the branch's spill, refusal or end never concerns it; a swap or eviction
ends it, `Departs`), and a hit offers it at its count, where `ForkEntry`
forks it (a snapshot contract only at exactly its count; a shorter one is
refused: no state of it). The entry store does not take one yet
(`EntryExtents` refuses: dropped under pressure; R5b2e's store format
covers per-position state). *Nested forks across regions.* A fork from
an entry resolves each copy's source from the extent it reads
(`ForkEntry` splits copies at extents; `Adoption::sources`, every source
leased in `Adopt`'s one transaction; named sources read only extents
the entry claims, at the contents it sealed, so a live state of another
history laid out alike is refused), so
a shorter fork of an already-forked entry whose tensors' cells differ in
size, its private part resting partly in the first branch's blocks and
partly in the second's own copies, forks instead of recomputing.
Tests: `SnapshotEntryTest` (fake backend: a KV-plus-recurrent layout's
snapshot forks byte-exact at its count after its source appended and
rewrote its recurrent state, and after the source cleared; a shorter
fork refused; the region collected once the entry ends; a snapshot of
a branch forked from another snapshot, both sources run on and cleared;
a snapshot through its source's spill and restore);
`NestedEntryForkTest` (two tensors of 512- and 1,024-byte cells: a fork at
5,000 of an entry forked at 7,000 copies one tensor's tail from each
region, byte-exact); `ServingRetentionTest
.ASnapshotEntryRestsOnNoBranchAndOffersItsCount`; on GB10,
`Qwen38ForkGpu.AnEntrySnapshotAtTheInputsEndForksExactly` and
`Dsv4EngineTarget.AnEntrySnapshotOfItsCompressedStateForksExactly` (the
fork's head, four tokens' logits and, for DeepSeek, every stage's
settled state bit-identical to the source's own continuation after the
source ran another conversation), and `EntryForkGpu` on Qwen3.8 (the
next turn as a new conversation forks from the snapshot; its greedy
tokens are a recompute's; no leak into an unrelated turn; eviction leaves
nothing; `ASnapshotOfATurnCutShortEndsWithIt`: a turn whose client
leaves after its first token, on the cohort and the serial path, leaves
no claim; `ASnapshotFollowsTheFirstTokenAndGivesWayToItsTurn`: a
preemption after the capture drops its claim at once and the turn
publishes no snapshot entry, one mid-prompt takes it once when the turn
begins again, a one-token turn takes it at retirement, a client gone at
its first token copies nothing, and none is taken past the cap);
`ForkStateTest.NamedCopySourcesReadOnlyTheEntrysClaim`. A snapshot no
turn retires is dropped by the next prompt on its branch, the idle
branch's collection, a serial turn's early return and the server's
teardown (`Llm::DropEntrySnapshots`). Where its cost lands, on GB10
(`Qwen38ForkGpu.TimesWhereAnEntrySnapshotsCostLands`,
`Dsv4EngineTarget.TimesWhereAnEntrySnapshotsCostLands`: interleaved ABBA
publishing and non-publishing turns, medians, n = 6 and 4 per arm): the
first token is not delayed (Qwen3.8 GGUF at 5,000 tokens 2,822.7 against
2,820.1 ms; DeepSeek V4 at 20,005 18,052.9 against 18,036.4 ms); the
first inter-token interval takes it (47.1 against 30.1 ms, +17.1; 70.6
against 47.6 ms, +23.0) and the whole turn grows by 26.8 and 47.3 ms; a
short follow-up turn, itself publishing, shows the same interval cost
(+15.6, +22.5 ms) and a first token 4.9 and 4.7 ms later. The snapshot
call itself averages 12.1 ms (Qwen3.8) and 18.2 ms (DeepSeek). Its private part was
whole 2 MiB extents per tensor tail (146 MiB a Qwen3.8 entry at 5,000
tokens, 342 MiB a DeepSeek V4 one at 20,005) until R5b4, below.

**As built (R5b4, 2026-12-19): packed snapshot entries; swap and scoring
room drop held snapshots.** *Packed.* A snapshot entry's private part is
its used cells, not whole extents: `SlotLifecycle::PackSnapshot` lays
`ForkCopies`' ranges at the entry's count end to end in pack space (each
from a 256-byte boundary, split where pack space crosses an extent), and
`SnapshotEntry` copies them into that many free whole extents of a *pack*,
a region holder marked `LiveState::snapshot_pack` that several entries
share (`LiveState::FreeWholeExtents`; `Adopt` with `beside_detached`,
its earlier entries' extents left detached to their claims, and
`from_offsets`: each copy read at its layout offset and written at its
pack place). The claim holds the shared blocks and the pack extents;
the retained-state cap counts those. `ForkEntry` tells a pack's extents
from blocks laid out by the stage (a claimed extent `Locate`d in a
pack), derives the same packing from the count (nothing records it; an
entry whose pack extents are not its count's is refused, as is a fork at
any other count, even of a per-position layout) and copies each piece
back from its pack place (`from_offsets`) beside the mapped blocks. A pack is made only when none has room, ended entries' extents
collected first (`FreeHolder`, then marked; `FreeHolder` handing an empty pack out for other use clears the
mark); one emptied pack stays besides the free regions `CollectRetired`
keeps, so the next snapshot does not reserve, register and pin a region
on its turn's first step. An ended entry's pack extents are collected
as any detached block (`CollectDetached`) and taken by the next. A pack
quarantined by a failed copy into it stays in the pool while it holds
other entries' parts (skipped until a collection discards the new
extents), never retired with them. *Room.*
A swap's room (`Server::MakeRoomForSwap`) and a scoring batch's
(`Server::RelieveRoom`) drop every model's unpublished entry snapshots
once the reclaim order (or the idle conversations' spill) falls short,
as `RelieveRefusedState` does, before the swap is refused or the batch
short: a swap could answer 503 while another model's turn held one. What
the drop freed counts as made (`RelieveRoom`), and the swap sizes again.
Tests: `SnapshotEntryTest.SnapshotsPackTheirUsedCellsIntoOneSharedRegion`
(fake backend: the packing's offsets and splits; two entries' tails and
recurrent states one pack extent each in one pack, each forked back
byte-exact after both sources ran on and cleared; an ended entry's pack
extent taken by a third snapshot, the pack never grown);
`EntryForkGpu.ASnapshotGivesWayToMemoryPressure` (a scoring batch's
room with no idle conversation drops the held snapshot and counts it
made) and `EntrySwapRoomGpu.ASwapsRoomDropsAHeldSnapshotBeforeItRefuses`
(Qwen3.8 beside Llama 3.2 1B: the swap's room drops the turn's snapshot
before refusing); from the adversarial review:
`APackedPartAcrossScatteredPackExtentsForksBackExactly` (a packed part
split across non-adjacent pack extents forks back exactly), and, each
failing without its fix, `EntryForkTest.APackedSnapshotEntryForksOnlyAtItsOwnCount`
(a shorter fork refused, never read at the shorter count's offsets) and
`AFullPackTakesAnEndedEntrysExtentBeforeAnotherRegion` (a full pack's
ended entry collected before another region is made). Measured on GB10 (the same tests as R5b3's, ABBA,
medians): the private part is 90 MiB (45 extents) for Qwen3.8 GGUF at
5,000 tokens and 244 MiB (122) for DeepSeek V4 at 20,005, against 146 and
342 MiB; the snapshot call averages 9.4 and 16.2 ms (12.1, 18.2); the
first inter-token interval's cost is +13.5 ms on Qwen3.8 (43.8 against
30.3 ms; R5b3 +17.1) and unchanged on DeepSeek V4 (+22.8 ms: 70.5
against 47.7; R5b3 +23.0). What is left of it there is not the copy's
bytes (244 MiB device to device is about a millisecond on GB10) nor the
region (pooled); where it goes (the drained pipelined step, the
request's end and reopening, the closures' refresh) is unmeasured.

**As built (R5b5, 2026-12-19): snapshot entries on the entry store.**
A snapshot entry's packed private part and shared whole blocks now spill
onto the entry store (`spill::SpillStore`) under memory pressure under
the same D-055 gates as per-position entries (value gate on new bytes,
write budget, `S_spill`, shared blocks written once and re-bound on
unchanged re-eviction) instead of being dropped.
`SlotLifecycle::EntryExtents` accepts one-stage snapshot contracts:
shared whole blocks in layout order (`whole = true`, `packed = false`),
followed by the pack extents in ascending pack order (`packed = true`,
`bytes` the used bytes in that extent, unused tail zeroed when written).
`EntryMeta::packed` records the format (allowing `count <= tokens.size()`,
the input's end rather than the full turn length), and
`EntryVictim::count` carries the sealed count from `ServingRetention`
(`Victims`, `Outlived`, `Resting`, `AdoptSpilled`) to
`Server::SpillEntry`. `SlotLifecycle::EntryRestorePlan` computes
`is_packed`, `packed` (`PackSnapshot(copies)`), and `pack_extents`.
`Llm::RestoreEntryFor` restores a snapshot entry digest-checked at its
exact count only (refusing shorter prefixes), passing the shared whole
blocks and packed copy slices as `PrepareRestore`'s `needed_override`
(clearing any leftover state first so gaps remain freshly zeroed),
copying shared blocks whole (recording `restored_blocks_` provenance for
re-eviction dedup) and unpacking each `PackedCopy` slice directly from
its verified staging slot. `Server::AdoptSpilledEntries` validates
`Rule::kSnapshots` and `count <= tokens.size()` for packed entries and
adopts them with their sealed count. Drafter stages and shared-prefix
checkpoints as entries (`PublishPrefix`, with R5b2f1's review note)
split to R5b6.

**As built (R5b6, 2026-12-19): drafter stages and shared-prefix entries
over blocks.** *Drafter stages.* `LiveState::Publish` takes a span of
`PublishPart{state, blocks, count}`, raising each stage's `share_bound()`
to its own settled count under one `catalog::ClaimId` (duplicate states
refused, empty parts skipped). `SlotLifecycle::SnapshotEntry(index,
settled, max_bytes)` claims and packs every active stage (`layout.bytes != 0`,
`extent == kPagedExtent`, `settled[s] > 0`) into its own `pool_[s]` pack
region (`snapshot_packs()` and `snapshot_pack_extents()` sum across all
stages); `SlotLifecycle::ForkEntry` takes `stage_sealed`, resolving each
stage's claimed extents from `slots_[*].stages[s]` and `pool_[s]`, forking
each drafter stage at `min(positions, stage_sealed[s])` (skipped when 0, or
when a packed/snapshot drafter cannot fork shorter than its sealed count),
and `Llm::ForkEntryFor` resets drafters as `ForkPeerFor` does.
`Llm::PublishBlocks`, `RestorePointsFor`, `SnapshotEntries`,
`SnapshotEntryBlocks`, `OfferEntry`, `PublishedBlocks`, `Admitted`,
`EntryOffer`, and `EntrySnapshot` carry per-stage `stage_counts` (from
`EntrySettledCounts`: stage 0 at `positions`, drafters at
`min(positions, speculative_->Settled(slot, s))`, 0 when a drafter reset is
pending). Multi-stage `EntryExtents`/`EntryRestorePlan` stay refused until
R5b2f2 extends the entry store format to multi-stage entries.
*Shared-prefix entries (`PublishPrefix`).* For text requests tracked by
`ServingRetention` that did not continue a branch (`CanPublishPrefix`,
re-armed on `resume != nullptr` in `AdmitRetention`) and have
`prefix_boundary >= min_prefix_tokens`, `AdmitRetention` calls
`Llm::WantPrefixEntry` regardless of `prefix_checkpoints_` (so nodes with
`spill_budget_ == 0` still publish in-memory `kPrefix` entries under
`RetainedCap()`); at `Phase::kCheckpoint`, `PromptSession` calls
`Llm::CapturePrefixEntry` -> `Server::PublishPrefixEntry` instead of
capturing a host-file checkpoint, falling back to
`CaptureSharedPrefixCheckpoint` (under its original gating) if the hook
returns `false` (for example `RetainedCap() == 0`, over cap, or refused
`MakeRoom`/`SnapshotEntry`). Host-file checkpoints remain for media,
literal, `Llm`-only, and `< min_prefix_tokens` prefixes.
`RetentionIndex::RefreshPrefix` / `ServingRetention::RefreshPrefix`
refresh an equal unexpired prefix without copying; otherwise
`SnapshotEntryBlocks` snapshots all stages at `boundary` and
`ServingRetention::PublishPrefix` publishes a detached `own` `kPrefix`
entry (`attached = false`, `restore = {kSnapshots, 0, {boundary}}`) that
outlives its source conversation's move onto the entry store automatically
and spills/evicts independently under reclaim (`ConversationOntoStore`
touches only the branch's `kContinuation` entry). `RetentionIndex::Lookup`
returns all refreshed prefix IDs (`refreshed_prefixes`) so
`ServingRetention::Admit` updates reclaim stamps and `touch_spilled_` for
shorter spilled prefixes covered by a longer hit. Because a
`kPrefix` entry on a `PerPositionOnly` model packs its private tail,
`EntryExtents` now accepts pack extents on any layout,
`PrepareEntrySpill` detects `is_packed` from `EntryExtent::packed`,
`EntryRestorePlan(positions, force_packed)` computes packed slices, and
`RestoreEntryFor` allows packed entries on `PerPositionOnly` layouts.
*Tests:* `MultiStageSnapshotEntryTest.SnapshotsAndForksEveryStageAtItsOwnSettledCount`,
`MultiStagePerPositionForkEntryTest.ForksAtShorterPrefixAcrossBothStages`,
`ServingRetentionTest.PublishPrefixRefreshesAndSurvivesBranchEnd`,
`ServingRetentionTest.LongerHitRefreshesShorterSpilledPrefix`,
`EntrySpillTest.APackedPerPositionPrefixEntrySpillsAndRestoresExactly`,
`EntrySpillTest.DetachedPrefixSnapshotSurvivesConversationMoveOntoStore`,
`EntrySpillTest.PrefixEntryIgnoresDisabledFileCheckpointsAndFallsBackOnFalse`; on GB10,
`Qwen38MtpForkGpu.AnEntrySnapshotAtTheInputsEndForksExactly` (32.03 ms,
207 extents / 414 MiB private, 60 extents mapped, bit-identical head,
tokens, and logits) and
`DenseDecoderRetentionGpu.SharedPrefixPublishedOverBlocksCrossesScopesAndSurvivesClear`.

### Operations

- **Fork,** in this order:
  1. One catalog transaction (D-048's single writer): longest-prefix
     lookup, generation check of every block and the snapshot, a lease on
     each shared block and the snapshot, and admission of the private bytes'
     capacity (D-050). Any failure is a miss with nothing mapped or copied.
  2. Off the lock, on the VMM lane: map each shared block at its offset
     (one access call per contiguous run), and map private backing from the
     handle reserve for each private extent the request will use.
  3. On the job's stream: zero each new private extent whole (the reserve
     holds another conversation's bytes; `cuMemsetD8Async`, ~8 µs an extent,
     vmm-batching), then copy `ForkCopies`: the initialized, required ranges
     (the footprint the entry recorded, `UsedThrough` at `m`) minus the
     shared extents. Committed cells below `m` of per-position and
     per-block items, and the mutable ranges (`CheckpointWrites(layout, m)`
     intersected with that footprint, as `SlotLifecycle`'s checkpoint
     ranges do today), so partial compressor and block state is kept and
     cells from `m` on are zero (restore boundaries). Nothing is read from
     absent backing (invariant 1).
  4. The leases stay until the copies retire (D-048). A failed or cancelled
     adoption unmaps the places it made, returns its reserve handles and
     drops its leases only after its work is proven retired; an unknown
     outcome quarantines the region.
- **Publish.** A continuation entry (a request retires) claims its state in
  place: shareable blocks sealed, the rest claimed as the entry's private
  part, no copy. A shared-prefix entry (at most four per new branch) lies
  inside state its request is still writing, so it copies its private part
  at creation where the prefill chunk ends at the boundary: the mixed and
  tail extents with cells from the boundary on zeroed, and the mutable
  snapshot at that exact endpoint. It needs no block alignment and never
  holds tokens past its boundary.
- **Continue** (the branch's next turn, its region still mapped): the
  request leases the entry's blocks in place. If the entry still claims the
  private part (a superseded entry stays two turns, retention-policy.md),
  the first write copies the private extents: per extent an unmap of the
  claimed place, a map and access of reserve backing (~68 µs of VMM work)
  and the copy; ~3.3 ms a turn for Qwen2.5-0.5B's 48 tail extents, ~4.4 ms
  for an 8B model's 64, plus hybrid models' mutable extents (R3e budgets
  it). Otherwise it appends in place with no copy.
- **Copy on write:** a step may write only extents its own lease holds
  alone. Chunk planning intersects `ChunkWrites(layout, past, rows)` with
  the region's shared places; a hit copies that extent first. Shareable
  blocks lie wholly below the cut, so the check is a guard (and an
  invariant-pass check), not a path.
- **Release:** a lease or claim ends. Unmapping is VMM-lane work, done
  lazily and never under the catalog lock (D-007); the backing is released,
  or handed to the reserve, when its last holder and place are gone.
- **Spill (R5):** the block is the spill unit: 2 MiB and a digest, written
  once however many entries claim it, into one durable store (re-adopted
  under D-105). Restore creates backing with the same lineage, checks the
  digest and maps it where admission needs it. An entry's private part
  spills with it, one recovery unit with its mutable snapshot (FlashStates).
- **Partial eviction:** blocks are ordinary reclaim candidates
  (`memory/reclaim.h`); a leased block is not one, and dropping an entry is
  credited only with blocks no other holder keeps (retention-policy.md).

### Hybrid and compressed contracts

The rule above is the whole generic form; families differ only in their
contracts:

- **Full KV, indexer keys** (`kKv` per position, `kIndex`): every extent
  wholly within committed cells is shareable.
- **Compressed KV, pooled block keys** (`kPerBlock`): extents wholly within
  completed cells are shareable; the cell under construction
  (`partial_blocks`), the `dummy_last` row, a bank's extent shared with its
  ring, and the compressor rings packed after it (`kPositionRing`, where
  DeepSeek V4's overlap carry lives) are private.
- **Windows** (`kRing`): mutable (positions wrap); snapshotted whole, which
  the ring's size bounds. A shared prefix on a windowed layer resumes only
  if the snapshot holds every position its first query reads
  (retention-policy.md restore boundaries).
- **Recurrent, convolution, GDN, Mamba, KDA state** (`kFixed`): snapshotted
  per boundary, paired with the exact block chain (backing identities) that
  produced it; never mixed with blocks of another history (Foundry Local).
- **Drafters:** a drafter stage's state follows the same rules; borrowed and
  in-stage shared tensors have no bytes of their own and follow their
  owner. A stage's `n` is its own position count: a catch-up (MTP) drafter
  rewrites its rows from its cursor, which can lag the target, so its stage
  is published and forked at `min(n, cursor)` (R3c's
  `ACatchUpDraftersStageIsSharedAtItsCursorNotTheTargets`: nothing
  shareable at `min(n, cursor)` is written by the catch-up or the next
  step, while the target's `n` would share extents the catch-up rewrites;
  R3d's `Publish` and `Adopt` pass that count).

A prefill chunk may end at a shared prefix's end so the mutable snapshot can
be taken there: the chunk planner splits at declared boundaries (R4);
extent aliasing itself needs no alignment.

### State-contract and engine API changes

- `model/state_contract.h`: `ShareableExtents(layout, n)`, the region's
  extents shareable at `n` (rule above), and `ForkCopies(layout, n,
  footprint, shared)`, the initialized, required ranges minus the `shared`
  extents (a subset of the shareable ones; empty for a provider that cannot
  alias), with mutable writes intersected with the footprint; cells holding
  no position below `n` are left to the zeroed fresh extents. Pure; no new contract
  fields, no artifact or `KeptLayoutId` change. Required tests include
  `ExtentLayoutPlacesLargeTensorsOnExtentsAndPacksTheRest`'s unaligned
  ring-plus-compressed bank and packed small tensors.
- `providers/device_memory.*`: a backing may be mapped at several places
  (a mapping count instead of `mapped`); `Release` refused while any place
  maps it; the fake backend models it.
- `catalog/`: a state block's occupancy counted once with its places,
  holders, lineage and class transitions (above); the invariant passes
  (`Catalog::CheckInvariants`, `LiveState::CheckResidency`) learn that two
  regions share an extent only through one block.
- `engine/live_state.*`: `Adopt` (map blocks at their offsets, copy the
  private ranges), `Publish` (claim shareable blocks, copy the private part),
  the copy-on-write guard in `Use`/chunk planning, and `SpillTrack` that
  never writes back a block it shares.
- `engine/slot_lifecycle.*`, `runtime/llm.cc`: branch regions decoupled
  from slots; turn checkpoints, shared-prefix checkpoints and "peer pages"
  become entries over blocks (their files remain the spill form until R5).

## Kernel changes

None. Kernels see the same addresses and strides as today.

For the record, block tables (a) would have changed every reader and writer
of state: GGML's `fattn` (vec, tile, wmma) and the `fattn_mma*` family
(D64–D512, group, Q16, MLA), the owner kernels (`fattn_owner*`),
`fattn_vec_quant`, `fattn_mla_decode`, the FA2 port (`fa2_prefill*`),
`ds4_attention`, `attention_f32`, `biased_attn`, `hca_tokentile`,
`mqa_fast`/`mqa_sparse`, `qsa_sparse` and its indexer, the KV stores
(`kv_quant_store`, `kv_quant_rope`, `kv_fp8`, `set_rows_group`,
`mla_kv_prep`), the history-copy kernels, the CPU reference kernels and
the fake backend, then re-qualified every attention cell under D-142.

## Migration order

1. Provider and catalog (multiple places, counted once), fake backend first.
2. Contract derivations (`ShareableExtents`, `ForkCopies`) with byte-exact
   tests on every family's layout (Gemma rings, Qwen3.8 GDN and QSA,
   DeepSeek V4 compressed caches and rings, MLA, dense GQA, drafters).
3. `LiveState` adopt/publish/copy-on-write on the fake backend, then GB10.
4. Serving: peer pages and shared-prefix checkpoints first (concurrent
   subagent forks, the M6 gap), then turn checkpoints and continuations
   (R4 owns the entry wiring).
5. Spill of blocks (R5) and victim order (R6) on top.

Families need no individual work: every family's sharing comes from its
existing contract (D-107). A family whose restore has not been shown exact
keeps no reuse (retention-policy.md, unvalidated representations) until its
models test passes.

## Risks

- **Fork latency on large models.** Aliasing costs 34 µs per shared
  extent on the VMM lane; an 80K-token fork of an 8B-class model shares
  ~5,100 extents (~173 ms by the measured rate, against ~96 ms to copy its
  10 GiB). Far below re-prefill (seconds to tens of
  seconds) but above a device copy's time; the gain is memory. Levers if it
  matters: map on the VMM lane while the first chunk's other work runs,
  keep idle entries mapped (continuations pay nothing), or larger extents
  for state of large models (D-033's provider capability).
- **Grain on small-cell models.** Qwen2.5-0.5B shares in 8,192-position
  extents: a fork below 8K positions shares nothing and copies up to 96 MiB.
  Hybrid layouts copy every mixed extent too.
  Acceptable for a 0.5B model (its whole 32K state is 384 MiB); every
  larger cell shares finer.
- **Driver semantics.** Multiple mappings of one handle are documented CUDA
  VMM behaviour and verified here byte for byte, including a private tail;
  each new driver is checked by the alias tests (R3's GPU tests).
- **Catalog complexity.** One block with many places is new to the catalog
  and scheduler; the invariant passes must cover it before serving uses it.
- **Discrete GPUs and other platforms.** Any VMM provider with multiple
  mappings supports this; one without falls back to copying the shareable
  ranges (today's behaviour), never to a different layout.

## R3 slicing

R3 (state blocks in `LiveState`) in builder-sized slices, in order:

| Slice | Content | Groups | Depends |
| --- | --- | --- | --- |
| R3a | Provider: several mappings of one backing (count, release guard), fake backend, GPU test of aliasing (bytes equal, private tail, unmap order) | — (providers) | R0 |
| R3b | Contract: `ShareableExtents`, `ForkCopies`, byte-exact over every family's layout, including the unaligned bank and packed-tensor fixture | — (model) | R0 |
| R3c | Catalog: state blocks counted once with places and lineage, holders being R2's claims and leases (R2 already accounts a claimed unleased extent as `kRetainedState`, `AccountedClass`); pre-R5 recovery (drop unleased, preserve leased); invariant passes; adversarial tests of expiry, eviction and drop racing a fork between lookup and mapping | CAT | R3a, R2 |
| R3d | `LiveState`: adopt in the fork order above (zeroed private extents, no read of absent backing), publish, copy-on-write guard (in-place writes only to an extent the writer's lease holds alone: no other lease, no `ExtentView::claims`, `ExtentView::registrations` or `ExtentView::places`; `Clear`/trim invalidation and spill leave claimed blocks to their claims, since the catalog refuses both with `kHeld`), `SpillTrack` for shared blocks; tests of a failed or cancelled adoption's unwind, two independently computed histories with matching tokens (never mixed), a restored hybrid snapshot | LLM | R3a–R3c |
| R3e1 | Serving: slot-level forks (`SlotLifecycle::Fork`, each stage at its own settled count), peer pages and the shared-prefix leader's state forked instead of copied through the host, the guard in `RecordWrite`, sharers copied on write before a source clears or restores and before a swap; models tests (Qwen2.5 FP16/EXL3 exact against copy, Qwen3.8 hybrid); fork latency and memory against copy | LLM, CORE | R3d, R4's entries |
| R3e2a | Branch regions decoupled from slots (a pool of region holders per stage, the owner moving off blocks others hold on clear, idle clear, a fork's destination and a restore below the share bound, instead of its sharers copying; a moved slot's plans rebound, the copy only where a move is refused, free regions released) | LLM | R3e1 |
| R3e2b | A MoE (Qwen3.8, every staged format) fork's clear and next prompt timed under the move against R3e1's copy (the move 0.82 to 0.87x; plans rebound, nothing planned again); a restore's moves pending until its growth is granted, any refusal moving the slot back (its state kept, a refusal for room one to retry), a whole restore committing its move to fit | LLM | R3e2a |
| R5b2b | Entries outliving their source with an entry-owned private part (per-position state: the tail claimed in place), forks from entries at any restore point through `Adopt` with the entry's claim, lineage kept across restore (claims name the state; R5b2c's interface); snapshot contracts (rings, recurrent, compressed) are not adopted from entries; per-stage claims for drafter models and shared-prefix checkpoints as entries over blocks follow; in-request owner rewinds moving off and DeepSeek's compressed contract are R3e3's | LLM, CORE | R3e2b, R5b2 |
| R5b2c | Entries on the entry store: the reclaim take and a departing model's outlived entries spill their own state block by block (shared blocks once, by key; write budget, value gate and `S_spill` with LRU room-making across store entries and slot files), a hit restores the reused prefix's blocks digest-checked into the request's region (partial prefixes read only theirs), restored blocks bound to their slots so re-eviction writes only new ones, adopted entries registered at startup | LLM, CORE | R5b2b |
| R5b2d | An entry's spill gated on the blocks it newly writes (value gate, write budget, `S_spill` room), the blocks it claims on the store held while room is made (`SpillStore::Hold`); adoption checks the layout; fake-backend refusal and corruption tests | LLM, CORE | R5b2c |
| R5b2e | Entry spill and restore I/O on the storage lane (`TaskContext::SubmitStorage`, `engine::FileTransfers`: pinned staging slots, transfers pipelined, the claim held until every write retires, unproven ranges quarantined to restart), `spill::Holding` for the plan's holds; the R5b2a residuals' fork half (a spilled source's blocks its last fork's spill leaves with no holder credited and released) | LLM, CORE | R5b2d |
| R5b2f1 | An idle conversation whose whole state is the entry resting on it moves onto the store in its slot file's place (the entry spilled under its gates, the branch dropped, its next turn restored from the store, kept across a restart by the store's record) on the reclaim, cohort-room, release-all and graceful-stop paths; the non-blocking take recorded as not needed | LLM, CORE | R5b2e |
| R5b2f2 | Multi-stage (drafter) entries on the entry store (`EntryMeta::stages`, multi-stage `EntryExtents`/`EntryRestorePlan`/`RestoreEntryFor`, `AdoptSpilledEntries`); R5b2f1 review residuals (forks of file-spilled sources with `orphaned_writes` charge + `ReleaseOrphanedHomes`, `view.spilling = &branch`, `may_delete = false` for cohort room, file-restored move GPU test); plan-time shared-block group credit (`memory::SharedBlockRef`, `Reclamation::AddSharedBlockGroups`). Final retirement of per-slot files, `StateKeeper`, D-105's record, non-entry/paused/snapshot-past-entry conversations, and `serving_swap.cc` commit-point write-backs split to R5b2f3 | LLM, CORE | R5b2f1, R5b3, R5b6 |
| R5b2f3 | Rest of R5: snapshot-contract, past-/no-entry, and paused-request conversations onto the store; swap and eviction write-backs moved onto the store at their commit points (`serving_swap.cc`) with charges refunded; retire per-slot spill files, `StateKeeper`, and D-105's kept record (one durable format, amending D-105) | LLM, CORE | R5b2f2, P5c2 |
| R3e3 | In-request owner rewinds traced (no product path writes below the share bound; the guard's refusal stays the answer, the requirements for a future in-request move recorded); DeepSeek V4's compressed contract verified under peer forks and moves (its models test); its entries' adoption (snapshot contracts) follows | LLM | R3e2b |
| R5b3 | Snapshot entries: a one-stage snapshot contract's (Qwen3.8 hybrid, DeepSeek V4's compressed ring) turn snapshots its state at the input's end (`SlotLifecycle::SnapshotEntry`: shared blocks claimed in place, `ForkCopies` copied once into a region holder, one claim over both), published `own` with its count and forked at exactly that count; nested forks across regions (`Adoption::sources`) | LLM, CORE | R5b2b, R3e3 |
| R5b4 | Snapshot entries' private part packed as used cells into shared pack regions (`PackSnapshot`, `Adoption::from_offsets`/`beside_detached`), one empty pack kept; a swap's and a scoring batch's room drop held entry snapshots | LLM, CORE | R5b3, R5b2e |
| R5b5 | Snapshot entries on the entry store (spill and digest-checked restore of the packed private part, shared blocks written once, `EntryMeta::packed`, `EntryVictim::count`) | LLM, CORE | R5b4 |
| R5b6 | Drafter stages (per-stage claims), shared-prefix checkpoints as entries over blocks (`PublishPrefix`, with R5b2f1's review note) | LLM, CORE | R5b5 |
