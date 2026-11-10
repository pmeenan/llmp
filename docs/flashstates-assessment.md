<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FlashStates assessment

On 2026-11-10 the owner asked whether
[FlashStates](https://github.com/FutureMLS-Lab/FlashStates) (announced
2026-11-09; paper *FlashStates: Unlocking Flexible Hybrid State Management
for Agentic LLM Inference*) has ideas worth adding to llmpalooza's plan,
particularly for agentic workloads where spawned subagents inherit a
parent's context.

This page is a source and paper review of commit
[`e2ea9a7`](https://github.com/FutureMLS-Lab/FlashStates/tree/e2ea9a7864b41081a0147a3968e73bd5c6875a7d)
(2026-11-09), its bundled paper (`docs/FlashStates_Release.pdf`), and its
two submodule forks (`FutureMLS-Lab/vllm` on branch `flashstate`, forked
from vLLM v0.33.0, and `FutureMLS-Lab/Mooncake` from v0.3.13.post1).
Nothing was built or run. Every FlashStates throughput, hit-rate or latency
figure below is author-reported on B200 or GB300 GPUs, never a llmpalooza
measurement. The plan items this review produced are listed
[at the end](#what-the-plan-takes).

## What it is

- **Target workload:** multi-turn coding and math agents that pause on
  multi-minute tool calls, rewrite or compact context on a subset of turns,
  and spawn parallel or sequential subagents that inherit the parent's full
  conversation prefix up to the spawn turn before diverging on separate
  tasks.
- **Target models:** hybrid architectures pairing linear attention or SSM
  layers with sparse, compressed or grouped attention:
  - GLM-5.3-Flash (NVFP4, Kimi Delta Attention + DSA sparse MLA; vLLM KV
    block size 4,352 tokens, 1M context);
  - Qwen3.8-Flash-Next (FP8, Gated DeltaNet + QSA; vLLM block size 3,136,
    512K context);
  - Nemotron 3 Super (FP8, Mamba-2 + GQA; vLLM block size 8,320, 1M
    context);
  - Kimi-K3.1-Pro (evaluated on GB300).
- **Evaluation:** closed-loop trace replay of 393 SemiAnalysis Claude Code
  sessions with subagent trees (`semianalysisai/cc-traces-weka-062126`,
  author-reported mean prompt 219K tokens, median 142K) and 100 PutnamBench
  `mini-SWE-agent` traces against vLLM `ec8a372` and SGLang v0.5.22/v0.5.23.
- **Author-reported headline numbers (2× B200 TP2, 48 concurrent sessions,
  GPU-only):** up to 3.14× (GLM), 2.27× (Nemotron) and 1.54× (Qwen3.8) vLLM
  prefill token throughput per GPU; 3.02× decode token throughput on GLM;
  96% fewer median uncached tokens and 88.4% lower p90 TTFT on GLM.
- **License:** Apache-2.0 (`LICENSE`, copyright FutureMLS-Lab; both vLLM and
  Mooncake forks are Apache-2.0). Nothing is vendored; the adopted
  mechanisms are reimplemented generically over llmpalooza's state contracts
  and shared components (D-107, AGENTS.md rule 12).

## Why hybrid models miss on agent and subagent trees

For full-attention KV caches, any prefix $m \le n$ of cached blocks is
directly resumable by masking positions $\ge m$. Hybrid models add
fixed-size recurrent, convolution, window or compressor state ($R_t$) that
cannot be sliced or rolled back to an uncheckpointed token position
(RE-007; [retention-policy.md](retention-policy.md#restore-boundaries)): a
branch can resume at position $m$ only if both every required KV block below
$m$ and an exact recurrent/mutable snapshot at $m$ survive.

FlashStates decomposes the resulting extra prefill into three miss classes
(paper §2.2, Eq. 5):

1. **Placement misses:** the engine has resident KV through the common
   prefix, but never recorded a recurrent snapshot at that token position.
   vLLM only checkpoints recurrent state at padded KV-block boundaries
   (3,136–8,320 tokens) inside prefill prompts and never at turn/decode
   completion. Both normal turn continuations and subagents forked off a
   completed parent turn must re-prefill from the last interior block
   boundary.
2. **Dependency misses:** KV blocks survive, but the recurrent snapshot
   required to use them was evicted independently. SGLang checkpoints every
   256 tokens into a fixed-slot LRU recurrent pool separate from its radix
   KV tree; at 24–32 concurrent sessions on B200, recurrent slots turn over
   before KV blocks do, turning apparent KV hits into 66K–68K-token
   re-prefills (author-reported, paper §2.2).
3. **Capacity misses:** storing fine-grained checkpoints without value-aware
   admission or eviction exhausts cache capacity while parent sessions sit
   idle on tool calls. In the paper's §5.5 ablation (Table 3, B200, 32
   sessions), enabling exact turn-end checkpoints alone under plain LRU
   *reduced* Qwen3.8 decode throughput by 14% relative to vLLM because
   newly minted turn checkpoints displaced sessions waiting >60 s on tools;
   adding dependency-aware GreedyDual-Size (GDS) admission and eviction
   recovered +8.5% and +7.8% sequentially.

## Where llmpalooza stands today

Checking the subagent fan-out workload against `src/runtime/` and `src/model/`
shows one piece already ready and two structural gaps that M6's retention
work needs to close:

- **Already generic in `StateContract`:** `CheckpointWrites`
  (`src/model/state_contract.cc`) already computes exact-position immutable
  versus mutable byte ranges for any token count `positions` across every
  contract rule (`kPerPosition`, `kPerBlock` with `block_ratio`,
  `partial_blocks` and `dummy_last`, `kFixed`, `kRing`, `kPerRow`,
  `kPositionRing`). Nothing in the contract layer ties checkpoints to KV block
  boundaries.
- **Gap 1 — subagent fan-out steals or copies whole slots in M3.5:**
  - `SharedPrefixCheckpoint` (`src/runtime/llm.cc`, `src/runtime/prefix_key.h`)
    only captures `BoundaryKind::kPrefixEnd` (the leading system and
    tool-definition segment), never completed conversation turns.
  - When a parent agent finishes turn $t$ (say at 80K tokens) and spawns $k$
    concurrent subagents inheriting that 80K prefix plus per-subagent task
    instructions:
    - Subagent 1 claims the idle parent's branch slot
      (`NodeBackend::Start` via `Llm::ReusablePrefix` in
      `src/runtime/service_cohort.cc`) and mutates its live KV and recurrent
      state in place.
    - Concurrent subagents $2 \dots k$ see the parent's slot busy
      (`!BranchIdle`), cannot use its branch-private `turn_checkpoints_`,
      and fail `peer pages` copy-on-fork (`src/runtime/llm.cc`), which
      requires both `BranchIdle(candidate)` and
      `CommonPrefix == candidate.history_.size()` (an exact match to the
      peer's live tip, already advanced by Subagent 1). Each falls back to
      `SharedPrefixCheckpoint` (~2K tokens when `kPrefixEnd` aligns to every
      `block_ratio > 1` tensor, or 0 reused tokens when unaligned) and
      re-prefills ~78K–80K tokens.
    - Even when `peer pages` triggers on an idle peer, it copies every KV
      extent device→host→device into a private slot allocation, multiplying
      physical KV memory by $k$ and failing `RoomFor` admission on large
      models.
    - When the parent later resumes at $L_p$ with the subagents' results,
      Subagent 1 has overwritten the slot's live tip, forcing a
      `TurnCheckpoint` restore even when memory had room.
- **Gap 2 — sequential unmarked subagents and context edits on hybrid
  models:** under [retention-policy.md](retention-policy.md)'s current
  continuation rule, an unmarked subagent (standard OpenAI clients send no
  `auxiliary` hint) whose prompt reaches the parent's turn end $L_p$
  continues and *supersedes* the parent's continuation entry at retirement.
  On a hybrid model, once $E_p$'s recurrent/window snapshot at $L_p$ is
  dropped in favor of Subagent 1's snapshot at $L_{\text{sub1}}$, neither
  Subagent 2 nor the returning parent can truncate $L_{\text{sub1}}$ back to
  $L_p$. Also, M6's Foundry Local note in [plan.md](plan.md) currently
  restricts hybrid shared-block checkpoints to block-aligned boundaries,
  which would reintroduce placement misses at every unaligned turn end.

## Takeaways

Each item states how it lands in the shared engine (D-107), selected by
state contract or operator capability rather than model family.

### 1. Arbitrary State Checkpointing (ASC) over state contracts

**Source:** FlashStates §3.1 and Appendix G (`FutureMLS-Lab/vllm` hybrid
allocator / request-completion checkpointing). At request completion length
$L$, FlashStates retains full KV blocks $< \lfloor L / B \rfloor$ as shared
immutable blocks, retains the partial terminal block $\lfloor L / B \rfloor$
with only positions $< L$ marked valid (copied-on-write before any resuming
request appends into it), and attaches an immutable snapshot of recurrent
and auxiliary state (conv buffers, indexer state) at exact $L$. Capture does
zero KV copying.

**Generic form in llmpalooza (M6, amends Foundry Local item 1):**
- Amend Foundry Local's M6 rule
  ([foundry-local-assessment.md](foundry-local-assessment.md#1-hybrid-prefix-checkpoints-with-a-separate-physical-history)):
  keep separate physical ancestry (a hybrid entry is adoptable only with its
  exact physical KV block chain; never mix blocks from two histories), but
  **do not** restrict hybrid checkpoints to KV-block-aligned boundaries.
- Drive hybrid continuation checkpoints from `CheckpointWrites(layout, L)`
  at any committed token endpoint $L$:
  - whole blocks strictly below the mutable cut (`positions` for
    `kPerPosition`, `positions / block_ratio` for `kPerBlock`) stay
    immutable and reference-counted across branches;
  - any partial tail block spanning the cut preserves committed cell contents
    through $L$ (including an in-progress `partial_blocks` cell at
    `L / block_ratio`) with later cells zeroed, and is copied-on-write into a
    private block when an admitted successor or subagent appends;
  - all fixed, ring, per-row and scratch ranges (`kFixed`, `kRing`, `kPerRow`,
    `kPositionRing`, `dummy_last`) are saved in an immutable snapshot paired
    with that exact endpoint $L$ and its physical block chain.
- Shared-prefix entries (`kPrefixEnd` and leading `cache_control`
  breakpoints, at least the minimum prefix length `L_prefix`) continue to
  align down to whole blocks claimed in place — with hybrid adapters taking
  their prefill snapshot at that aligned boundary — so shared prefixes never
  hold conversation tokens past their boundary
  ([retention-policy.md](retention-policy.md#hits-branches-and-sharing)),
  while continuation entries preserve exact unaligned endpoints via CoW
  partial tail blocks.

**Effort/benefit:** low incremental effort over M6's planned contract-driven
block sharing (`CheckpointWrites` already defines the cut). High benefit on
Qwen3.8, GLM-5.3, DeepSeek V4 and Nemotron-H: zero placement misses at turn
ends and subagent spawn points.

### 2. Cross-branch CoW fork from retained continuation entries

**Source:** FlashStates §3.1 / §5.2 subagent prefix-tree sharing.

**Generic form in llmpalooza (M6, `retention-policy.md`):**
- Retained continuation entries are immutable, reference-counted catalog
  entries, not branch-slot-private buffers. Any number of concurrent
  requests ($1 \dots k$ parallel subagents) matching a parent's continuation
  entry $E_p$ at $L_p$ within identity and caller scope adopt $E_p$
  simultaneously in the catalog:
  - all whole blocks below the mutable cut are leased/claimed once with zero
    copy;
  - each admitted request allocates private backing only for any copied
    partial tail block, its cloned mutable-state snapshot, and its new
    suffix tokens.
- None of the subagents steals or mutates $E_p$ in place, and $k$ parallel
  subagents pay $1\times$ for the parent's shared KV blocks instead of
  $k\times$.
- Requests marked `auxiliary` or `no-retain` (such as Claude Code subagent
  side calls) adopt $E_p$ read-only without refreshing or superseding it
  (already specified in [retention-policy.md](retention-policy.md), now
  backed by block-level CoW sharing instead of whole-slot claiming).

**Effort/benefit:** part of M6's move from slot-owned buffers to
catalog-claimed blocks. Directly unlocks concurrent subagent fan-out within
Spark's 128 GB unified memory budget.

### 3. Two-turn supersession grace window across forks and context edits

**Source:** FlashStates Appendix E. In the 393 Claude Code traces, 3.85% of
requests shorten or rewrite earlier context (compaction, message edits,
tool-output pruning). Delaying preferential eviction of superseded turn-end
checkpoints by 2 continuation turns cut extra-prefill incidence on
shortened-context requests from 55.1–58.7% to 16.2–18.2% and reduced overall
p90 TTFT by 18.1–19.4% (author-reported, B200).

**Why it matters even more for unmodified subagent clients (D-031):**
- Standard OpenAI API clients send subagents as ordinary chat completions
  without an `auxiliary` hint. When Subagent 1 matches $E_p$ at $L_p$ and
  retires first, it supersedes $E_p$ on that branch.
- Keeping a superseded continuation entry alive as a retained ancestor
  checkpoint in its lineage for **2 subsequent continuation turns** (still
  subject to capacity reclaim, entry/snapshot caps, explicit close,
  compaction signal and idle expiry, and starting a new branch in the same
  lineage if another request forks from that already-superseded ancestor)
  means sequential unmarked subagents $2 \dots k$ and the returning parent all
  still find $E_p$'s exact hybrid snapshot at $L_p$, and 1–2-turn context
  edits/rewrites resume without re-prefilling from the system prompt.
- Under ASC block sharing, each retained ancestor within those 2 turns costs
  only any unshared partial tail block plus its fixed/mutable snapshot,
  because all earlier whole KV blocks are already shared with the
  superseding tip.

**Lands in:** M6's continuation lifecycle ([retention-policy.md](retention-policy.md),
[plan.md](plan.md)).

### 4. Atomic hybrid-state dependency and ancestor-aware marginal GDS cost density

**Source:** FlashStates §4 and Appendices I–J. FlashStates defines each
recoverable hybrid state $u$ at position $p(u)$ with nearest surviving
usable ancestor $f(u)$ and uniquely required allocations $F(u)$ (excluding
blocks shared with ancestors, siblings or active requests). Its watermark
GDS priority is
$$H(u) = \text{stamp}(u) + \frac{C(f(u), p(u))}{|F(u)|}$$
where $C(a, b)$ is the calibrated quadratic prefill time from $a$ to $b$.
Evicting $u$ releases $F(u)$ atomically and updates surviving descendants'
$f$, $g = C(f, p)$ and $|F|$ without refreshing their `stamp`. Under a full
cache, admission rejects a newly retired state when
$H(u_{\text{new}}) < \min H(\text{eligible})$, preventing a burst of cheap
one-shot completions from evicting deep parent sessions paused on tools.

**How this maps to llmpalooza (M6 invariant + M9 victim policy):**
- **Spill remains primary (D-055, AGENTS.md rule 11):** unlike FlashStates'
  GPU-only mode, llmpalooza spills demoted resident state to NVMe
  (`src/memory/reclaim.h` already runs watermark GDS over measured
  spill/restore cost per GiB freed: ~0.07–0.17 s/GiB to restore vs. ~64 s/GiB
  to recompute on GB10).
- **M6 invariant — atomic hybrid recovery units, no dead KV:** for hybrid
  and recurrent contracts, KV blocks past the deepest surviving (resident or
  valid-spilled) snapshot in a lineage cannot be resumed from and must never
  be retained alone. Dropping an entry releases its mutable snapshot and its
  uniquely claimed blocks $F(u)$ together, crediting victim selection with
  $|F(u)|$ only.
- **M9 victim policy — ancestor-aware marginal GDS for state drop and
  admission:** when spill capacity or the spill write budget is exhausted
  (or `spill_budget_gib = 0`), and when comparing victim policies on recorded
  traces in M9, score state drop and full-cache admission by calibrated
  recompute work saved per uniquely freed byte $C(f(u), p(u)) / |F(u)|$
  (using llmpalooza's calibrated depth-aware prefill cost, never online
  wall-clock reads):
  - shared branch points (such as $E_p$ while subagents share its whole KV
    blocks) have tiny $|F(u)|$ and large $C(f(u), p(u))$, automatically
    outlasting leaf completions and subsuming Foundry Local's qualitative
    "prefer reclaiming intermediate checkpoints over separate deep
    endpoints" rule;
  - dropping an ancestor updates surviving descendants' $f(v)$ and $|F(v)|$
    without refreshing their GDS watermark stamp.

### 5. In-chunk recurrent state export (`PrefillExport`)

**Source:** FlashStates §3.2 and Appendix H. Exporting an interior recurrent
checkpoint normally requires splitting a prefill chunk at the checkpoint
offset. FlashStates adds `PrefillExport(X, S_0, c) -> (O, S_final, R_c)` to
export one interior recurrent state $R_c$ at offset $c$ inside a single
fused prefill launch:
- **KDA (16-token tiles):** writes $S_{\text{next}}$ to $R_c$ at the
  matching tile boundary ($\Theta(d_S)$ memory write, zero extra matmuls).
- **GDN (64-token tiles, 16-token sub-offsets):** applies one local
  intra-tile `PrefixState` update from already-computed tile intermediates
  to write $R_c$ while $S_{\text{next}}$ advances unmodified.
- *Caveat in paper:* in §5's end-to-end serving benchmarks, in-chunk export
  was active on GLM's KDA (and upstream Mamba-2 in Fig. 11); Qwen3.8's GDN
  path had kernel-level validation only and used exact request-completion
  capture in end-to-end runs.

**How this maps to llmpalooza (M9 optimization pass, measure first):**
- Today `Llm::PromptSession::NextUnit` (`src/runtime/llm_prompt.cc`) splits
  prefill chunks at `prefix_boundary_` and `stable_boundary_`, which adds
  extra graph launches and prevents `CanJoin` from batching prefill waves
  across concurrent requests whose checkpoint offsets differ.
- Under ASC, turn-end continuation checkpoints are captured at request/decode
  completion (or prefill completion when zero decode steps run) and need no
  interior prefill split; interior splits remain at `prefix_boundary_`
  (`kPrefixEnd`), leading `cache_control` breakpoints, `stable_boundary_`
  (`kGenerationPrompt` / reply-divergence offset before template-stripped
  thinking spans), or any intermediate snapshot nominated inside a prompt.
- **Measure first in M9:** measure how much prefill throughput and
  joined-wave batching boundary splits actually cost on Qwen3.8 (GDN),
  GLM-5.3 (KDA) and Nemotron-H (Mamba-2). Only if material, extend the
  shared linear-attention/SSM operator contract with an optional interior
  export offset so boundary snapshots export mid-chunk without splitting
  waves.

## As a reference or comparator

**Verdict: do not adopt FlashStates as a reference or comparator engine.**

- Its fork targets B200/GB300 (SM100) multi-GPU servers (evaluated at TP2 on
  2× 192 GB B200) and builds on vLLM + FlashInfer/Triton, whereas we already
  track pinned vLLM (Mia's recipe), Flare and TensorFold on the Sparks
  ([m4-references.md](m4-references.md)).
- Its public trace (`semianalysisai/cc-traces-weka-062126`, Apache/open dataset
  on Hugging Face) is a useful candidate input for M9's recorded-trace
  victim-policy replay (kept outside Git per [workflow.md](workflow.md)),
  because it exercises real Claude Code subagent fan-out and context
  compaction.

## Not adopted

| Item | Why |
| --- | --- |
| FlashStates / vLLM fork as a comparator | Datacenter SM100 focus; vLLM, Flare and TensorFold already cover our Spark comparators |
| Mooncake host-DRAM cache tier (Appendix D) | CPU and GPU share one 128 GB physical pool on Spark (D-004), and host RAM is not a tier on discrete GPUs (D-082); llmpalooza spills to NVMe |
| Dropping evicted GPU checkpoints instead of spilling | Recomputing state costs orders of magnitude more than NVMe direct-I/O spill/restore on Spark (D-055); drop applies only past spill or write budgets |
| Padded cross-layer KV block sizes (3,136–8,320 tokens) | Artifact of vLLM's uniform-byte cross-layer cache groups; `StateContract` sizes each tensor at its own representation grain |
| Python cache manager in the serving loop | Native C++23 hot path with no interpreter (D-010) |

## What the plan takes

| Item | Shared home | Plan placement |
| --- | --- | --- |
| 1. Arbitrary State Checkpointing (ASC) over `CheckpointWrites` | State contract adapter, prefix/continuation store | M6's **Retention** item (amends Foundry Local's block-alignment restriction; keeps separate physical ancestry) |
| 2. Cross-branch CoW fork from retained continuation entries | Catalog block claims, continuation store | M6's **Retention** item and [retention-policy.md](retention-policy.md) |
| 3. Two-turn supersession grace window across forks and edits | Continuation lifecycle | M6's **Retention** item and [retention-policy.md](retention-policy.md) |
| 4a. Atomic hybrid recovery units (`snapshot + F(u)`, no dead KV) | Retention and reclaim invariants | M6's **Retention** item and [retention-policy.md](retention-policy.md) |
| 4b. Ancestor-aware marginal GDS (`C(f(u), p(u)) / \|F(u)\|`) for state drop and full-cache admission | Reclaim / victim policy, recorded-trace replay | M9's **Victim policy** item (with `cc-traces-weka-062126` as a candidate replay trace) |
| 5. In-chunk recurrent state export (`PrefillExport`) | Shared linear-attention/SSM op contract, prompt chunking | M9's **Full-engine optimization pass**, measure first |
