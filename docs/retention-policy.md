<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Conversation-state retention and the M6 acceptance trace

D-055 defines the bounded retention policy that D-024 and D-031 require
before M6, and names M6's A→B→A acceptance workload under D-036. It says how
reusable state outlives the request that produced it, who may reuse it, what
ends it, how it is bounded and what M6 must demonstrate. It does not
implement a cache, choose a durable spill format or report measurements.
M3 spills and restores one model's state across a full swap through M2's
write-back path, and (D-055 as amended 2026-10-02) an idle conversation's
state under memory pressure, with a configured retention and spill budget
([below](#victims-spill-and-exhaustion)); the rest of the policy here
arrives in M6.
D-050's [reservation policy](reservation-policy.md) remains the authority for
admitted work, and D-048's [completion protocol](async-model.md) for
lifetimes.

## Admitted state and retained entries

**Admitted state** belongs to an admitted request and lives inside its
retained-state allowance `R(G)` (D-050). It stays protected while the request
waits for the slot, runs, pauses at a completed boundary, stalls on output or
unwinds. Nothing in this document can expire, release, drop or evict it.

A **retained entry** is revocable cache that outlives its request. At the
D-050 handoff, a retiring request's state moves atomically from its
allowance into the idle cache as:

- a **continuation entry:** immutable state for the tokens the request
  actually processed into state, valued by reuse of that conversation
  branch. For autoregressive decoding that is the prompt and all but the
  final generated token; with speculative decoding (D-068), the same after
  rejected drafts are truncated; with block diffusion, the prompt and every
  committed block. Working state never published, such as a canvas or a
  drafter's state, is not part of it; and
- **shared-prefix entries:** immutable state at declared prefix boundaries
  the request covered, valued by reuse across conversations. Only a request
  that starts a new branch creates or refreshes them (below).

Entries are not capacity grants. They occupy otherwise unused capacity as
revocable cache (D-050) and end whenever this policy allows. A request that
retires successfully publishes its entries. A cancelled request may publish
only the longest prefix, at an adapter-valid boundary, whose producing
operations all retired successfully under D-048, and nothing if there is
none. A failed operation, contract excess or uncertain completion publishes
nothing, and its backing follows D-048's quarantine rules. Final, no-retain
and auxiliary requests publish no continuation entry (below); like any
request, they still use shared prefixes and, when they start a new branch,
create or refresh them.

## Identity

An entry is usable only when every component matches exactly:

| Component | Content |
| --- | --- |
| Artifact | The prepared artifact's content identity (D-035, D-054), never an alias, model name or source checkpoint name. For a context composed of several artifacts, such as a target and its drafter (D-068), every component artifact the state depends on |
| Execution | The state-producing numerical plan: selected kernel implementations (D-053), data types, state representation and layout version, position/attention configuration and context profile. FP16 and EXL3 contexts of one base model never share entries (D-052) |
| Tokens | The exact rendered token sequence from the context origin, after documented client stripping such as Claude Code's attribution block (D-045). Entries keep token IDs and chained block digests for longest-prefix lookup |
| Other inputs | Non-text input identity once a modality is supported. Until then, a request with non-text input neither creates nor uses entries |
| Caller scope | Continuation entries only: the request's authorized inference scope (D-042); anonymous loopback is one scope. A shared-prefix entry is node-wide per model and crosses caller scopes, API keys included (owner, 2026-11-13; D-055). The owner accepts the side channel this leaves: a faster first token, and exactly the reused-token usage counts (D-046), show that a prefix was sent elsewhere, so a short guessable part of an otherwise known prompt can be tested one request per guess. A hit is only at a recorded boundary, needs the exact tokens up to it, and returns nothing but state for tokens the request supplied, so no unknown content can be extracted |

Sampling parameters, request IDs, message labels, session or agent IDs and
all hints are not identity (D-031). Matching system-prompt text is never a
hit by itself: the same text after different preceding tokens is a different
prefix. A tokenizer, template, plan or artifact change produces misses,
never an incompatible hit.

## Restore boundaries

Each state representation's adapter declares where state can resume and what
coverage a resume needs; entries record enough to check it.

- **Full-attention KV** (both M6 models): state for positions below `n`
  supports resuming at any `m ≤ n`. Positions from `m` on are never attended;
  the partly reused block is copied before appending, with only positions
  below `m` kept and the rest zeroed.
- **Sliding-window attention:** resume at `m` only if the entry holds every
  position the first resumed query attends to. Deserializing and trimming a
  snapshot does not establish that (RE-007); use an earlier valid checkpoint
  or recompute.
- **Recurrent, compressed or hybrid state**
  ([Foundry Local](foundry-local-assessment.md#1-hybrid-prefix-checkpoints-with-a-separate-physical-history),
  [FlashStates](flashstates-assessment.md#1-arbitrary-state-checkpointing-asc-over-state-contracts)):
  resume only at recorded snapshot endpoints paired with the exact physical
  block chain that produced them (never mixing blocks from two histories, and
  with no truncation of recurrent or window state). Snapshot endpoints are
  not restricted to whole state-block boundaries: whole blocks strictly below
  the contract's mutable cut (`CheckpointWrites`) are shared immutable
  blocks, while any partial tail block spanning the cut (committed cells
  through the endpoint kept, later cells zeroed) is copied before appending,
  alongside a private copy of the fixed/ring/per-row/scratch snapshot at that
  endpoint. The adapter bounds how many snapshots a branch keeps.
- **Unvalidated representations:** no reuse. An adapter earns reuse with
  evidence that restored state continues exactly as resident state does under
  the same plan; byte-identical round trips are not that evidence (RE-007,
  RE-008).

Reuse always leaves at least the final prompt token to process, so the first
output token comes from logits computed in this request.

## Hits, branches and sharing

Lookup, protection and promotion happen in one catalog transaction (D-048's
single writer). The lookup takes the longest valid match across both classes
within identity, and for continuations within scope. The reuse length is the largest valid boundary at
or below the common prefix. Before reuse, the adapter's coverage check passes
at that boundary, every block (and any paired mutable snapshot) the reuse
needs has a valid resident or spilled copy of the recorded generation, and the
request's admission covers its full state, reused blocks included (D-050). A
merely queued request pins nothing; it repeats the lookup when admitted, and
an entry lost meanwhile is a miss.

Retained blocks are immutable. An admitted request appends into private
blocks, so two branches from one entry never see each other's suffix
(D-031); any number of concurrent requests (such as parallel subagents
inheriting a parent's turn-end context) may fork from one retained entry at
once, sharing its whole blocks by lease and copying only any partial tail
block and mutable snapshot into each request's private admitted state.
Entries hold **retention claims** on the blocks they cover, and
admitted requests hold leases. Physical blocks are charged once and freed
only when no claim, lease or outstanding consumer remains (pager invariants
2 and 5). The bytes that dropping or demoting an entry frees are its blocks
with no other claim, lease or outstanding consumer; victim selection credits
only those, never the entry's logical size. Blocks leased by admitted work
count in `R(G)`, not against `M_state`, so a request can never wait on the
reclamation of its own leased blocks (pager invariant 7).

**Shared-prefix boundaries.** At retirement, a request that did not continue
a continuation entry creates a shared-prefix entry at each boundary it
covered, at the largest adapter-valid position at or below it (adapters
that need snapshots take one there during prefill), at least the minimum
prefix length `L_prefix`, and either:

- the end of the leading system, developer and tool-definition segment, as
  the template renderer reports it; or
- a client cache breakpoint, such as Anthropic `cache_control`, inside that
  leading segment; at most four per request, Anthropic's own limit.

The entry claims the request's existing whole blocks (2 MiB state extents,
D-146, [state-block-sharing.md](state-block-sharing.md)) rather than
copying them, and keeps a private copy of every other extent it needs
(partly covered or mixed with mutable state) with the cells from its
boundary on zeroed, so it needs no block alignment and never
holds a conversation's tokens past its boundary.
Other positions create no shared-prefix entries, so edits and per-turn
breakpoints do not multiply them. Clients such as Claude Code also mark
their latest messages; those breakpoints concern one conversation and at
most nominate snapshot positions for representations that need them.

**Continuing, branching and refreshing.** Each continuation entry records
where its request's input ended.

- If a later request's reuse reaches that point, it continues that branch.
  The hit refreshes the entry, unless the request is final, no-retain or
  auxiliary, and the new request's continuation entry supersedes it at a
  successful retirement if the entry is still an active tip and its generation
  is unchanged since the lookup. Otherwise, as when forking from an
  already-superseded ancestor or racing another successor, the later request's
  entry starts a new branch in the same lineage. Superseding a continuation
  entry does not release it immediately: it stays retained as a forkable
  ancestor checkpoint in that lineage for two subsequent continuation turns
  along the superseding branch (still subject to capacity reclaim,
  entry/snapshot caps, explicit close, compaction and idle expiry) before
  becoming eligible for preferential demotion ahead of active branch tips
  ([FlashStates](flashstates-assessment.md#3-two-turn-supersession-grace-window-across-forks-and-context-edits)),
  preserving exact hybrid snapshots across unmarked subagent forks, parent
  resumption and recent context edits while costing only any unshared partial
  tail block and mutable snapshot. Only the generated tail, which a template
  may rewrite, can need recomputation.
- If reuse stops earlier, because of an edited message or a new conversation
  sharing the same system prompt, the request starts a different branch. It
  may reuse the matching blocks but neither refreshes nor supersedes that
  entry.
- A request that does not continue a continuation entry, and whose reuse
  covers a shared-prefix entry, refreshes it. Continuing a branch refreshes
  only that branch and neither creates nor refreshes shared prefixes.

Hits on a system prompt therefore never refresh unrelated continuations
(D-031), each class keeps its own reuse statistics, and a conversation stays
retained only through its own use. A shared prefix that expires while a
conversation still claims its blocks remains reusable through those blocks
and is recreated by the next new conversation that covers it.

## Retention, release and expiry

The owner chose capacity-driven retention with a long idle cap (2026-09-22).
An entry lasts until one of these ends it:

1. **Capacity:** victim selection drops or spills it (below).
2. **Idle cap:** it goes unrefreshed for longer than its class's maximum idle
   age: `T_cont` for continuations, `T_prefix` for shared prefixes. Both
   default to 7 days (owner, 2026-10-20: state survives an idle weekend;
   24 hours before), are configured separately, may be lowered and apply
   to resident and spilled copies alike. Bounded maintenance processes expiry
   within a pinned interval, so spilled prompts do not linger until the next
   pressure event, and deallocates spill ranges no other entry claims.
   Lookup treats an entry
   past its cap, or released, as ended whether or not maintenance has run.
   The idle clock keeps running through system suspend.
3. **Release:** an explicit close, a final request, or a compaction signal
   (below). No-retain suppresses only the current request's publication.
4. **Invalidation:** the artifact is removed or replaced (after D-054's
   quiescence), a plan or configuration change alters identity, or a restore
   fails its integrity or coverage check.
5. **Restart:** the M6 design's retention is same-process: startup
   deletes every spill file and no entry survives a restart. M3's runtime
   keeps a conversation whose whole state is on disk across a restart, by
   a validated record (D-105, below); M6's entry classes decide theirs
   when they arrive.

Ending an entry drops its claims. It never frees blocks that other entries
claim or admitted work uses, and ending one class's entries never ends the
other's.

**Release** (D-041, D-045; wire names in D-148):

- At admission, a request that may leave a continuation entry receives an
  opaque, server-issued handle for the lineage it continues or starts, bound
  to the caller's scope. Return it in a namespaced response header on the
  protocol's normal schedule: at admission for SSE, before publication is
  known (D-045), but only once the outcome is known for non-streaming
  requests (D-047). Assigning a handle does not send headers early. A lineage
  is a branch plus any branches forked from its entries (racing successors and
  forks from retained ancestors).
- Closing a handle releases every continuation entry published by requests
  that received it. The close record also covers every request admitted or
  queued at close time that received the handle or whose input reaches a
  released entry's recorded end or the whole input of a request that
  received the handle (a retry of a turn still in flight, before it has
  published anything; an expired entry and a request already covered by
  an earlier close of the handle count for neither): none of them publishes a continuation
  entry, so a late completion or a turn queued before the close cannot
  recreate one. Admitted work completes or cancels normally. The record
  sets an idempotent publication-suppression flag on each matched request
  until it retires or leaves the queue without admission; suppression
  survives a queued request's admission. Repeated closes coalesce in the
  bounded request and queue records. Requests arriving after the close start
  a new branch.
- Close is idempotent. An unknown, expired, released or foreign handle gets
  the same success result, which reveals nothing about other scopes.
- A final request publishes no continuation entry and, if it continues an
  active branch tip, releases that tip at retirement (never an
  already-superseded fork ancestor or its superseding tip). A
  request-scoped no-retain hint withholds only the request's own entry and
  names no older continuation.
- `x-claude-code-context-compacted` releases every continuation entry
  published before the signalled request whose recorded session and agent
  affinity matches, within the caller's scope. It also suppresses continuation
  publication by every matching request already admitted or queued when the
  signal arrives, even if no matching entry has been published or survives.
  Suppression follows those requests through admission and retirement as for
  close. An absent agent ID matches only entries and requests without one.
  With no matching entry or request it is a no-op (D-045).
- Release never touches shared-prefix entries, other branches, admitted work
  or weight residency. It is release, not secure erasure, and promises no
  immediate physical reclamation.

**Hints** only lower retention or nominate boundaries (D-045, D-046).
`cache_control` breakpoints nominate boundaries as above. Their TTL values
describe a hosted cache's pricing tiers, not a request to discard state, and
are ignored rather than shortening the owner's idle cap. `prompt_cache_key`,
`session_id` and Claude Code's session and agent IDs are recorded on
continuation entries only as fixed-size keyed hashes, counted in the
metadata bound: for release lookup now and for placement in M6a. `user` and
`metadata` are not stored. Claude Code's `auxiliary` request class publishes no
continuation entry by default: such side requests are typically one-shot and
would displace conversations that continue. Ollama's `keep_alive` governs
weight residency leases only and neither creates nor extends state
retention. No hint pins an entry, raises a cap or changes identity.

## Victims, spill and exhaustion

The idle cache holds clean idle weight extents, restorable from artifacts,
and retained entries, resident, spilled or both. When an admitted phase needs
capacity (D-050) or a cap is exceeded, the initial rule is:

1. Released and expired entries go first.
2. Evict clean idle weight extents under the global extent policy (D-008)
   while resident retained state is within its cap `M_state`.
3. When resident state exceeds `M_state`, or no eligible weight extent
   remains, demote the least recently refreshed resident entry. Spill it only
   if spill is enabled, its adapter has a validated restore path, spill space
   and the write budget allow it, and its cleanup resources are already
   budgeted (D-050); otherwise drop it.
4. When spill space or the write budget runs out, drop the least recently
   refreshed spilled entry, or drop instead of spilling.

Candidates are ordered by their own refresh times (with superseded
continuation entries past their two-turn grace window demoted ahead of active
branch tips within the continuation class), so the class-specific refresh
rules carry through, and each is credited only with the bytes it actually
frees. For hybrid and recurrent contracts, an entry's mutable snapshot and
its uniquely claimed blocks form one atomic recovery unit: dropping or
invalidating an entry releases both together so no unresumable blocks remain
past the deepest surviving resident or valid-spilled snapshot in a lineage
([FlashStates](flashstates-assessment.md#4-atomic-hybrid-state-dependency-and-ancestor-aware-marginal-gds-cost-density)).
This is a baseline to measure in M6, not a tuned policy; cost-aware
alternatives — including ancestor-aware marginal GDS over calibrated
recompute work per uniquely freed byte when spill is full or disabled — are
compared on recorded traces in M9 before replacing it (features.md).

**As built in M3 (D-055 as amended 2026-10-02).** The runtime replaced the
baseline with the owner's cost-aware order before M6, for what M3 holds:
one conversation branch per request slot and no shared-prefix entries. One
order (`memory/reclaim.h`) covers everything reclaimable, whoever holds it:
captured graphs, plans and idle conversation state, and since M6 P2 the
idle weights partial eviction keeps. It is GreedyDual-Size over measured
costs: a candidate's priority is the inflation value at its last use plus
its kind's cost to restore a GiB freed, the lowest goes first, and each
reclaim raises the inflation to what it took. So a costly kind outlasts a
cheap one while both are used, one left unused falls behind fresher cheap
ones, and within a kind the order is strict least recent use (never
largest first), the running model's last and never its in-use floor. A
candidate's cost is measured, not assumed: a plan's planning time, a
graph's capture, idle state's spill (of what changed) and restore at the
node's measured rates, weights' page-in. On a GB10: idle weights (0.08 s a
GiB), idle state (0.17 written whole, 0.07 unchanged), graphs (0.2–0.4),
plans (2–15); recomputing state costs 64 s a GiB, so idle state is
spilled, not dropped
([memory-pressure](experiments/memory-pressure/README.md)). Spill is the
swap's write-back path for one slot: the slot's state leaves every
closure, the initialized extents written since its spill file last held
it are written there (the rest released with the file's copy kept) and
their backing released, and its next turn's first unit restores them
at the generation they were written at before the state is reused (a
refusal for capacity is typed and retried after a reclaim). A cohort
member set aside for its peers is spilled the same way and resumes from
its restored state. State is dropped instead only when its contents are
not exactly known, past the spill budget, or with a budget of 0. The
spill write budget below (M6 R5a, `memory/spill_budget.h`) charges these
write-backs too since R5b ("The spill write budget in serving", below):
an idle conversation whose write is not worth it or not covered is
dropped instead, and `llmp_spill_write_bytes_total` counts them.
Retention is `[memory] retention_hours` (below), enforced by the driver
between units and while idle for resident and spilled state alike; the
spill budget is `[memory] spill_budget_gib`, past which the least
recently used spilled conversation, a swapped-out model's included, is
deleted first. A conversation whose whole state is on disk (spilled, or
written back by a swap, or spilled at a graceful stop) survives a
restart of the service: its slot's spill file is a named owner-only file
with a record the next process validates (build, model, layout, the
files' identity and SHA-256 digests) and adopts, with its turn
checkpoints; retention runs on from its recorded last use (each turn
checkpoint from its creation, enforced while the service runs as well as
at the next start), and the spill budget counts it (D-105,
[runtime-serving](runtime-serving.md#conversations-kept-across-a-restart)).
While the service is stopped nothing enforces retention until it starts
again; `[memory] keep_across_restart = false` keeps nothing past the
process, and purging the package removes the default spill directory's
kept conversations.
Plans and graphs are charged inside the budget past one
step's floor (D-090 as amended), so growing state reclaims them through
the same order. M6's state is small next to its weights, so it cannot show
whether idle state within a large `M_state` starves weight residency. M7
and M9 measure that on their larger workloads. Continuation entry caps also
bound each caller scope's share of metadata; shared-prefix entries are
node-wide, counted once against `N_prefix` and charged to no scope (owner,
2026-11-13). Neither isolates resident or spill capacity, whose global
pressure may evict another scope's entries.
Spill is lazy: an entry is written only when demoted, never merely because
it exists. Writing entries early, to take writes off the switch path, is a
candidate for later measurement, not the default.

**Spill storage.** Spill lives in a configured node-local directory owned by
the service user with mode 0700, on a filesystem that passes the D-034
direct-I/O probe. It never overlaps D-054's storage roles or uses a long-term
store. Llmpalooza creates that directory with a marker file. Startup refuses a
spill directory that is a link, has the wrong owner or mode, or is non-empty
without the marker, then deletes only runtime-named spill files in it, so a
misconfigured path cannot wipe unrelated data. Files get runtime-generated
names, are created exclusively and are never opened through links. Space is
allocated before writing, so concurrent spill or installs cannot exhaust it
mid-write, and D-054's install checks leave the spill budget free.

Spill writes and restore reads use the storage service's bounded queues and
D-034 direct I/O. Spill is block-granular: a block shared by several entries
is written and charged to `S_spill` once, and an entry is restorable only
while every block (and any paired mutable snapshot) it needs has a valid
resident or spilled copy. Demotion writes any paired mutable snapshot and
every block the entry needs that has no spilled copy, shared blocks included,
before dropping its resident claims. Spilled
blocks hold only positions below the entry's length, with the rest zeroed.
Source blocks stay charged until the write retires, and a failed, cancelled
or uncertain write never publishes a spilled copy (D-048); an uncertain
write's range stays charged until restart. A spill range is reused only
after every I/O touching it retires. Spill promises no crash durability, so
it needs no flush. The catalog holds each spilled block's or snapshot's
content identity, generation, length and content digest; restore verifies the
data against that record, not against a header in the file, before the state
reaches a request. A mismatch, short
read or I/O error invalidates the entry and falls back to recomputation,
with the reason reported. Because spill is deleted at startup and never read
by another process or version, its encoding is an internal implementation
detail, not an on-disk compatibility format; adopting crash durability would
need a versioned format decision. M3's runtime made that decision for its
conversations (D-105): named owner-only spill files with a versioned,
hashed record a slot, read back only by the same build
([runtime-serving](runtime-serving.md#conversations-kept-across-a-restart)).
M6 made it for retained entries (D-055 as amended 2026-12-17): one durable
format, the entry spill store's per-entry records, adopted by the same build with
`keep_across_restart` and removed at startup otherwise (below).

Spill and weight transfers share one drive and one memory bandwidth. Demand
from an admitted phase outranks retention writes, and a write that frees a
destination for admitted demand inherits that demand's priority (D-050).
On the storage lane (`providers/direct_reader.h`), a transfer marked
background (a spill write nothing waits for) starts only once no
foreground transfer is waiting to start, and background transfers hold at
most half the provider's depth, so a demand read arriving later finds room
at once. A background write that admitted demand comes to wait on inherits
its priority: a foreground waiter joining it promotes it to its arrival's
place among the foreground transfers.

**As built: the spill store (M6 R5a).** `runtime/spill_store.h` is the
store retained entries spill into, host-side (R5b moves entries' state onto
it). State is spilled in 2 MiB slots, one state block each, in slab files
of 512 slots (`entries/slab-<N>.spill` beneath the spill role; the
directory 0700, files 0600), each slab's space allocated when it is made,
at most `S_spill` in all (the last slab only as large as `S_spill`
leaves). A shared block is identified by its catalog
lineage and content generation: a spill that names a block already on disk,
or still being written, takes a reference and writes nothing; an entry's
private tail block and mutable snapshot take slots of their own, in order.
The store charges the spill write budget for the slot writes alone, all
or nothing, before reserving any space (a refused spill allocates
nothing), keeping the bucket's level first (`write-budget` beside
`entries/`, unsynced, rewritten at each charge, at a reservation's rollback
and at each `Persist`, so a restart refills only for the wall time since);
it hands its owner the writes, and the owner reports each once its I/O
retired, with the XXH3-128 of the bytes it wrote, or that it never started
(its charge refunded). Only writes retired whole count in
`llmp_spill_write_bytes_total`. A slot is
published then; an entry becomes restorable once every slot it needs is.
A known failure frees the slot and ends the entries that needed it; an
uncertain one quarantines it until the process ends (never reused or
published, counted against `S_spill`, its slab file kept open). A restore's
transfers carry each slot's digest, checked in host memory before any
device copy (`Verify`); a mismatch, a short read or a stale slot is an
integrity failure that ends every entry using the block (`Corrupt`), and
those recompute. A slot is freed when no entry uses it, and punched only
once every transfer touching it has retired. A restored block keeps its
slot: `Bind` adds the lineage it is claimed under again when the digest
of its bytes now is the slot's, so evicting it again writes nothing. With `keep_across_restart`, each spilled entry
is kept by a record of its own (`entries/entry-<N>.rec`): strict JSON
sealed with its own XXH3-128 (`runtime/durable_record.h`, the form D-105's
record has), written atomically, naming the build, the slab files its
blocks are in (their identities), the entry's artifact, layout, tokens and
last use, and its blocks with their digests. `Persist` (at idle, at most
once a minute, and at a graceful stop) syncs the slab files' data, then
writes only the records of entries spilled or touched since (one past
64 MiB, a very long entry's tokens, is not kept). An entry that ends has
its record removed, the directory synced, before any of its slots is
freed, so a closed entry never comes back, even after a power loss (a
reused slot is caught by the digests). The next start adopts each record
that validates on its own and is within retention (a last use past its
clock counts as now); one that does not (cut short, edited, another
build, a slab that is not the file it names, a block another record holds
otherwise) is removed alone. Slab files past the last an adopted entry
needs are removed, one below it no entry needs is reused (or made again,
sparse), slots no adopted entry uses are punched, and a crashed write's
`*.tmp` goes. A block adopted has no key: a shared block's key carries
the issuing catalog's incarnation, so a lineage a restarted catalog
reissues never dedupes onto it before `Bind`. Without keeping, startup
removes `entries/` whole. The service opens the store once at its start
(a serving command never does: it would adopt or wipe what the service
keeps), sizing `S_spill` with the store's own files counted as free and
restoring the bucket's kept level. A restore may read a partial prefix:
`BeginRestore` then holds only the shared blocks it reads. The
driver thread owns the store; its own file operations are short system
calls and never run under the catalog's or scheduler's lock.

**The spill write budget in serving (M6 R5b).** Every spill write is
charged to the one budget (`Server::ChargeSpillWrite`): a slot's
write-back (`Llm::Spill`: the reclaim order's, a graceful stop's, a
cohort member set aside), a swap's write-back of the outgoing model's
conversations and an eviction's (`Server::EvictPaged`: the working set's
release, a hung model's recovery, a first load after a failed undo), each
conversation's only what changed since its file last held it; and turn
and shared-prefix checkpoints' files. A slot's write-back is sized from
the catalog, block by block (M6 R5b2a, `Llm::SpillSizesOf`): charged for
the blocks it writes, none another holder keeps (left resident to it:
a fork's place, another branch's entry; its own entries' claims drop
first), a fork's mapped blocks counted since it copies and writes them;
the value gate's restore priced at what it reads back (every used
extent, one already out of residence too), the reclaim order credited
only with the blocks it frees, and the spill budget's fit asked of its
whole file (every used extent whole, as the budget counts it once
spilled). A swap's or eviction's write-backs still charge a model's
state as `SplitForSpill` splits it, having made every fork's blocks its
own first (`Llm::UnshareState`, before the charge). Whatever would delete something to
make room for a write (spilled conversations past the spill budget, older
checkpoints past the disk budget) asks the budget first
(`Server::SpillWriteAdmits`), so nothing is deleted for a write it
refuses; the reclaim order prices a conversation whose write it would
refuse as dropped (its recompute), and passes over a paused request's.
A swap charges its write-backs (dropping what is refused) only once its
room is made, so a swap refused keeps every state resident, and its
spill-budget preflight leaves out what the write budget will drop; what
its spill-budget deletions then take of the outgoing model's own is
given back, as is the whole charge of a swap or eviction that fails
before submitting any write (one that submitted some keeps it). An
eviction, like a swap, releases state unchanged since its spill files
last held it without writing it. A checkpoint is gated as the
conversation it is cut from (its history's recompute against writing and
restoring the file), a shared prefix's too. Memory pressure is set per residency: from the first persistable reclaim
after a model becomes resident (the server spilled, wrote back or dropped an
idle conversation's state to make room, a parked co-resident model's
write-back included) until it is swapped out or evicted, its next
residency starting without it. Memory is node-wide, so a reclaim of any
model's state marks every active (co-resident) model
(`ModelResidency::pressure`; owner, 2026-12-17).
Shared-prefix checkpoints, and turn checkpoints of conversations not
kept across a restart, are reuse caches written only then; a kept
conversation's turn checkpoints (`keep_across_restart`, D-105) are
durability writes the configuration opts into, exempt from the pressure
rule but still on the budget and its value gate. An idle
conversation's write, and a paused request's, passes the value gate first
(its recompute at the model's measured rate against writing and restoring
it at the pager's), then the bucket, all or nothing, its level kept before
the charge. Refused, the state is dropped, its entries ending with the
miss reason `write budget` (`SourceChange::kRefused`), or the checkpoint
not made. A paused request (a continuation holds its branch through a
switch) is no exception: its continuation keeps every token and input
(`ChatResume`: the rendered prompt with its media, the generation so far),
so when it resumes it prefills what was dropped and continues from its
anchor. A request whose session is still open on its branch (parked on
its client, or on a co-resident model that does not run, M6 P4) cannot be
recomputed under it: what would drop its state is refused instead (a
swap or eviction before anything moves, the parked model's reclaim never
offered), so it stays resident, never written past the budget. A member set
aside is cleared within its request and recomputed. So
`spill_write_gib_per_day = 0` stops every spill write.
`llmp_spill_write_bytes_total` counts each write once, through the
budget, when it retired whole (a checkpoint's once its file is complete;
one that fails keeps its charge, since it may have written some).

**As built: victim order, the sweep and M_state (M6 R6).** One victim
order ranks every entry, both classes (`RetentionIndex::Victims`): entries
past their idle cap first, then superseded continuations past their
two-turn grace window (however recently refreshed: their lineage goes on
through a newer tip), then the least recently refreshed, ids breaking
ties; the count caps (`N_prefix`, `N_cont` and each scope's share) evict
in it within their class. Three things take entries in it:

- *`M_state`* (`Server::RetainedCap`): the dynamic ceiling
  `max(0, B − F − J − max_m(R_m + E_m))`, `E_m` a model's active footprint
  (its weights alone with a resident workspace, which is fixed memory),
  `R_m` its largest supported request's state (one request through its
  whole context, `Llm::StateBytesThrough`; a layout that cannot be
  measured reserves everything, so no entry is retained), `J` inside `F`
  here (the spill zone and the turn checkpoints' staging are reserved for
  the node's life), within the soft cap `[memory] retained_state_gib`
  (default 16 GiB; 0 retains no resident state: every publication with
  state blocks is refused, while an entry whose state is shorter than one
  extent claims no blocks and is still published, metadata only, unless
  it owns its state: R5b2b's entries claim their partial extent too, so
  none is published). The distinct claimed bytes
  (`ServingRetentionStats::retained_bytes`, the catalog's own count) never
  pass it: a publication past it, and every sweep after the budget lowers
  it (a shared mode's shrink), end the shortest run of the victim order
  whose ending makes room, less each entry of it that frees nothing (every
  block it claims kept by an entry outside the run, or by the
  publication): a block a superseded entry and its successor both claim
  frees only with both. Only a publication larger than the whole cap is
  refused (`refused`); what the cap ended counts as `capped`, and its
  later misses report `evicted` (`expired` for one past its idle cap, as
  the count caps end it). Ending an entry drops its claim, never the
  state a branch still uses (D-007).
- *The reclaim order* (`memory/reclaim.h`, kind `retained entry`): an
  entry is a candidate for what ending it frees, the blocks its source
  model's usable idle branches let go (`LiveState`'s detached extents,
  only those `CollectDetached` collects) that its claim
  alone holds, resident and not protected by the reclaim, no lease,
  registration or alias place among them, so admitted and suspended state
  never is (D-050). An entry whose such blocks all lie in another's claim
  (an earlier turn of its conversation claims the same extents, R5b2b)
  frees nothing alone, so it goes with that one: one candidate per entry
  no other contains, credited once with the blocks only its members
  claim, ended together, stamped as the newest of them and stale only if
  all are. Entries that only share a prefix's blocks (new conversations
  forked from one entry) stay separate candidates, each freeing its own
  blocks, the shared ones with the last of them, so a fresh conversation
  never keeps an old one alive or ends with it. Taken, it ends and those
  blocks are evicted (`Llm::CollectDetached`), credited by the measured
  occupancy drop, and marks memory pressure like an idle conversation's
  drop (R5b). Its cost is its tokens' recompute at the model's
  measured rate, so at equal recency it goes after idle weights, spilled
  idle state, graphs and plans; its stamp is its publication's or last
  refreshing hit's. The take keeps the victim order: an entry past its
  idle cap or a superseded one past its grace is stale
  (`ReclaimCandidate::stale`: no chance of reuse, so before any candidate
  with one, never passed over for a smaller entry), and the order's rank
  breaks ties (`EntryReclaimCandidate`). An
  entry whose blocks its branch still maps is no candidate: it goes with
  that branch's idle-state candidate, whose spill drops its claim and
  keeps it (restorable with the branch), and whose drop ends it
  (`evicted`, or `write budget` when the write budget refused the spill).
  An entry that owns its state and outlived its branch (R5b2b, below) is
  a candidate on its own: its blocks rest in the regions its branch moved
  off (`SlotLifecycle::retired_extents`), and taking it evicts those its
  claim alone held. Other entries reach pressure through their branches;
  R5b2c makes the take spill (below).
- *The sweep* (`Server::SweepRetention`): entries past their idle caps
  end (`expired`, before the branches they rest on, which would end them
  `evicted`), idle conversations past `retention_hours` are released, an
  entry resting on a gone snapshot ends, dead parked records drop and the
  entries are trimmed to `M_state` as the budget now sets it, and the
  blocks ended entries alone held that branches had let go are evicted
  (`CollectDetached` on the active models). A conversation past its
  retention is released whole first; the other idle branches' turn
  checkpoints past their retention are deleted, but not inside a reclaim
  (files free no memory, and the kept record their expiry rewrites could
  not fund its tokens there). The sweep never runs within itself (a kept
  record's rewrite funds its tokens through a reclaim). It runs with
  the driver's maintenance (between units and while idle, at most every
  250 ms, within the pinned 60 s; the spill store's expiry and spilled
  state past `S_spill`, least recently used first, follow in the same
  pass), and at once when a reclaim that may take state starts (admission
  pressure: what is past its retention goes before anything the order
  prices; under a native token admission it is credited, as a token
  history's take is, with the drop of the rounded prospective target,
  `TokenFundingCredit`); a close ends its entries at once. It never touches a branch a
  request holds or a continuation keeps (D-050), and its file and catalog
  calls are short, never under the scheduler's or catalog's lock across a
  wait (D-007). Each entry's end counts by reason
  (`ServingRetentionStats::ended`: expired, released, evicted, write
  budget, …), beside the index's misses by reason; D1 reports them.

**As built: entries on the entry store (M6 R5b2c).** A retained entry
that owns its whole state (R5b2b's: per-position state, one stage) moves
onto the entry store (`spill::SpillStore`) when memory pressure takes it:
the reclaim order's `kRetainedEntry` take spills the group's lead and ends
its other members (`evicted`: each is a prefix of the lead, served from it
by a partial restore), and a model leaving residence spills the entries
that outlived their branches before it ends the rest (`Server::SpillEntries`,
`ServingRetention::Outlived`). Each is priced first (M6 R5b2d: on the
bytes it newly writes, below): `WorthSpilling` with its tokens' recompute
against writing its new blocks and reading back every block at the
measured rates, else dropped `write budget` (with disk spill off,
`spill_budget_gib = 0`, `spill full`); a domain that no longer matches is
dropped `incompatible identity`; only an entry whose claim holds its
whole state is written. The spill
(`Llm::PrepareEntrySpill`, then `WriteEntrySpill`, `runtime/entry_spill.cc`) lists the claim's extents
(`SlotLifecycle::EntryExtents`): blocks shareable at the entry's length
with a lineage are its shared part, keyed (incarnation, lineage, content
generation) so another entry claiming the same block unchanged writes it
no more, the rest (its partial tail) its private part; `BeginSpill`
charges the new slots to the write budget all or nothing (`write budget`,
`spill full`), and each is copied device to host into a slot of the
entry transfers' pinned staging and written by the storage lane (M6
R5b2e, below), its XXH3-128 recorded (a private block's rows at or past the entry's length, which a
later turn of its branch may have written in place, zeroed first: only
what `ForkCopies` keeps at that length is written, as the restore keeps); the first failure ends the spill (`spill full`): no write starts after it, the slots never started refund their charge, and those that ran keep theirs. The entry's
description (`EntryMeta`, `runtime/entry_meta.h`: class, domain, restore
points, input end, scope, affinity, its blocks' region indices) rides in
the store's record (`meta`, record version 3). The retention entry then
drops its claim (its blocks evicted with nothing holding them) and stays,
found by the index as before (`ServingRetention::Spilled`).

A hit on a spilled entry restores instead of forking
(`Llm::RestoreEntryFor`): the footprint of the reused prefix
(`SlotLifecycle::EntryRestorePlan`) maps to the entry's store blocks, only
those are read (`RestoreScope::blocks`: a partial prefix reads its
blocks, never the rest), each slot's digest is checked in host memory
before its device copy, rows past what a fork would keep are zeroed (a
partial tail), and the branch completes the restore as a checkpoint
restore does. A digest mismatch, short read or I/O error ends every
entry using the slot (`integrity failure`, `SpillStore::Corrupt`), a
layout that is not the model's `incompatible identity`; the turn then
prefills from its start. The spilled entry stays on the store (its copy
there is clean): the restored blocks remember their slots
(`Llm::restored_blocks_`, by catalog extent and content generation), so
the next entry claiming them unchanged binds its keys to those slots
(`SpillStore::Bind`) and re-eviction writes only its new blocks. The
generation alone does not prove a block unchanged (an unclaimed block's
writer appends in place unseen by it, `catalog.h`, e.g. the branch
reused for another prompt before anything claimed the restored rows), so
the spill copies each such block to host memory and binds it only if its
XXH3-128 is the slot's; otherwise it is written again. Ending
the retention entry drops its store entry; the store's expiry
(`retention_hours`) ends it `expired`; a hit that refreshes the entry
(not a partial or no-retain one) refreshes its record too (`Touch`), so
its idle age survives a restart unchanged.
`S_spill` holds the slots' files and the store's slots together
(`Server::SpilledBytes`). An entry's spill is gated on the bytes it newly
writes (M6 R5b2d): its prepare binds the blocks restored unchanged to
their slots and holds the shared blocks already on the store
(`SpillStore::Hold`, `Held::new_bytes`: its distinct shared blocks not on
disk plus its private ones), so the value gate, the write budget and the
room asked of `S_spill` count only those, and a re-eviction mostly bound
to its slots is neither refused for nor deletes other spills for bytes it
never writes; a held slot frees for no one while room is made (the
entry that shares it ending credits nothing, `FreedInOrder`), and the
holds end once `BeginSpill` took its references or the plan is dropped
(M6 R5b2e: `spill::Holding`, a move-only guard in the plan, so no exit
path can leave a hold behind). It asks the write budget first, then makes
room as a conversation's spill does
(`KeepWithinSpillBudget` with the caller's view, so a swap's or an
eviction's write-backs to come count and the incoming model's spills are
kept: retained files first, then the least recently used of spilled
conversations and store entries, never one used after it; a store entry
counts only the slots no remaining entry also uses,
`SpillStore::FreedInOrder`), else it is dropped `spill full`; the budget's deletions end store
entries in that order (`spill full`, `Server::ForEachDeletableStoreEntry`),
priced at their tokens' recompute (`SpillRoomSeconds`). One that writes
nothing new (every block already on the store, e.g. a block-aligned
re-eviction bound to its slots) skips the value gate and asks no room,
as a conversation's write-back of no new bytes does (`SpillWriteAdmits`):
it is kept even with spill writes disabled. Room made by an entry's
spill during a swap or an eviction may delete an idle conversation of
the outgoing model whose write-back was already charged; that charge
goes back (`Server::RefundDeleted` after `SpillEntries`), so it is
neither spent nor counted written (`llmp_spill_write_bytes_total`).

At startup the store keeps what `keep_across_restart` asks (else deletes
it), and the server registers each kept entry whose description parses
and matches its record and whose artifact the node serves
(`Server::AdoptSpilledEntries`, `RetentionIndex::Adopt`, its idle age
kept) and whose layout (its record's and its description's plan) is the
one the model serving that artifact keeps now (M6 R5b2d: a changed plan,
alias mode or context is deleted at startup, not held in `S_spill` until
its restore refuses it); one that does not is deleted, and a slot whose
digest differs is refused at its restore as above. Spill files are 0600 in a 0700
directory; no token or state content is logged.

Tests: `EntrySpillGpu` (GB10 `models`, Llama 3.2 1B Q4_K_M and Qwen2.5
0.5B FP16 and EXL3: the take spills the entry; a partial prefix and the
next turn restore it with the output the resident entry's fork gave at
the same composition, an unrelated conversation unchanged, nothing
written; a restart adopts it and restores it the same; a corrupted slot
ends it `integrity failure` and the turn prefills; with no write budget
it is dropped `write budget`), `SpillStore` (a restore of named blocks,
an entry's description across a restart), `ServingRetention` (an entry
on the store found, ended once, adopted under its domain and scope),
`EntryMeta` (round trip and refusals).

Tests besides (M6 R5b2d): `EntrySpillTest` (fake backend, a real
store: the spill sized by its new blocks; a layout or description that
does not match refused and ended; a slot cut short or changed refused
before use; a write that fails, first or after others, publishes nothing,
keeps the charge of the writes that ran and refunds the rest; a
block-aligned re-spill that writes nothing kept with writes disabled),
`SpillStore` (`Hold`), `EntrySpillGpu` (a re-eviction gated on its new
blocks alone; an entry of another layout deleted at startup; an entry's
room-making during an eviction deleting an older charged conversation,
its charge given back and not counted written). M6 R5b2e:
`SchedulerTest` (a task's file transfer: its lease held while it runs,
an I/O error, a bad descriptor and a closed lane reported as such),
`EntrySpillTest` through one staging slot and several (a write failing
on a real descriptor, first or after others), `ForkSlotTest` (the last
fork's spill releases the spilled source's blocks).

**As built: entry I/O on the storage lane (M6 R5b2e).** An entry's
spill and restore move their bytes on the node's storage lane (D-034
direct I/O, D-048 completion) through `engine::FileTransfers`: eight
slots of pinned staging, each one store slot big (a judgement default,
set apart at the runtime's start beside the checkpoint staging and
cataloged `kStaging`, so a budget full of reclaimable state never
starves a spill made to relieve it). Each transfer is a task program
whose storage operation (`TaskContext::SubmitStorage`, operation kind
`kStorage`, a `StorageResult` the scheduler fills at its conclusion)
leases its slot until the lane proves its end. The driver copies a
block into a free slot, hashes it and starts its write, then the next,
waiting only for a slot it needs again (that write then retires: done
publishes on `FinishWrite`, failed or short punches, never started
refunds) and finally for every write still in flight; the entry's claim
(its source blocks) is held until the last one retired, and only then
does the entry publish. A restore issues its reads ahead, one a slot in
the reused prefix's footprint order, and checks each slot's digest
before its device copy. A transfer whose end is never proven keeps its
program, lease and slot to the process's end (the operation is
quarantined; the driver's wait is the hang ladder's, D-102), so its
range is never reused; a device copy into or out of a slot that did not
finish loses the slot (`Lose`, the node's quarantine). No wait runs
under the catalog's or scheduler's lock (D-007). The driver still waits
for the transfers inside the take (reclaim and a swap need the memory
at once, so nothing asks for the take to return earlier); the
pipelining overlaps each block's device copy and hash with the previous
writes. Measured on GB10 (`spark`, one exclusive job, Llama 3.2 1B
Q4_K_M at 63,048 tokens, 1,984 MiB written, two runs an arm
interleaved): the take stalls the driver 477–506 ms against 558–566 ms
before (about 4 GiB/s, the write bandwidth: only the copy and hash
overlap), and the next turn with its restore takes 326–342 ms against
544 ms (`EntryStallGpu`, disabled, run by hand).

Spill sizing (R5b2a residuals, R5b2e): a spilling slot's blocks whose
home is another, already spilled slot's own extent (any region), and
which nothing else holds but the slot's own entries' claims (dropped
before its spill, counted per block as its own blocks' are), are
credited to it (`SlotLifecycle::SizeSpill`), and its `Spill` releases
them (`ReleaseOrphanedHomes`), so the last fork of a spilled source no
longer leaves the source's blocks resident with no holder. One its
home's spill file holds (the catalog's saved generation is current: a
spilled branch writes nothing, and a fork copies a shared block before
writing it) is released unchanged, neither written nor charged; one its
home's spill left unsaved (changed since the file held it, `LeaveShared`)
is written back first and charged to the write budget (D-055: every
spill write on the budget, none twice).

**As built: conversations that are their entry, on the store (M6
R5b2f1).** An idle conversation whose whole state is the retained entry
resting on it at its full length (`Llm::MovesOntoStore`: idle, settled
and usable, one stage of per-position state only, its positions its
history, no turn checkpoint, no continuation holding it; the entry the
longest resting on its branch that owns its state and is within its idle
cap, its tokens the branch's history, `ServingRetention::Resting`) moves
onto the entry store instead of its slot's spill file
(`Llm::SpillOntoStore`, `Server::ConversationOntoStore`): the entry is
spilled as a taken entry is (`Server::SpillEntry`: the value gate on the
blocks it newly writes, the write budget, room in `S_spill`; its whole
blocks keyed, so a block another entry or fork already put on the store,
or one restored from it unchanged, is written no more; a conversation
that keeps its slot's file, restored from it after a swap's write-back
or an earlier spill, goes only if the store writes no more than its
file's spill would, its changed blocks: a block its file holds is never
written again), then the branch's state is dropped with nothing written to its file (its other
entries, prefixes of the one spilled, end `evicted`: a partial restore
serves them) and its conversation is the store's entry: its next turn's
admission finds the entry and restores it into whichever branch the
turn runs on (`RestoreEntryFor`), and a restart keeps it through the
store's record (`keep_across_restart`), not D-105's. A refusal changes
nothing, and the slot's own spill follows under its own gates. It runs
where a conversation is spilled for room or kept: the reclaim order's
take of idle state, `SpillIdle` (the room a cohort asks of idle
branches), the working set's release (`Server::ReleaseWorkingSet`), and a graceful stop's
kept conversations; each asks it before its file's gates. Counted in
`Llm::SpillStats::onto_store` and the store's entry stats.

What stays on the per-slot files and D-105's record (R5b2f2, named, not
retired): a conversation whose state no entry holds whole (drafter
stages, whose counts are their own; snapshot or recurrent state, which
resumes only at turn checkpoints, R5b3's entry forms), one with state
past its last entry or none at all (a turn that retains nothing: a
literal or media prompt, `retain` off, a cut-short turn), one a
continuation holds (a paused request) or with turn checkpoints, a set
aside cohort member (recomputed within its request), one whose kept
slot file makes its file's spill the smaller write (above), a fork
mapping blocks of a source spilled to its file (left resident to it,
`LeaveShared`: its file spill releases them, `ReleaseOrphanedHomes`, and
charges their write-back; an uncharged drop (`ClearIdle`/`Clear` with
`may_write = false`) releases only saved-current orphaned blocks
unwritten and leaves unsaved ones resident until a charged spill or
`may_write = true` release), and every
conversation a swap's or eviction's write-back moves (`EvictPaged`, the
swap's write-back: charged per model before anything moves, so a refused
swap keeps every state resident; moving its conversations onto the store
must happen at the swap's commit point with their write-back charges
given back). Until these move, the two durable formats stay side by
side: a conversation that goes to the store writes nothing to its file,
and one that goes to its file leaves its entries resting on the branch
(`kSpilled` drops their claims), writing nothing to the store. One block
can still be written to both: a conversation forked from an entry that
outlived its branch (R5b2b) and spilled to its file (one of those
above; one that is its own entry goes to the store, its shared blocks
keyed with the source's) writes the blocks it
maps from that entry, which the entry's own spill writes to the store
(or wrote already); that conversation moves onto the store with
R5b2f2's forms. The plan-time half of the first R5b2a
residual (a block shared by two resident holders is credited to neither
when both spill in one take: a group credit, as entry groups have) is
R5b2f2's too, as are these R5b2f1 review residuals: a cohort's room
(`SpillForRoom`) prices a victim's spill as deleting nothing, but its
move onto the store asks `KeepWithinSpillBudget`, which may delete older
spills or store entries (least recently used first, only ones used
before it); the move asks room with an empty `SpillView`, so the
mover's own kept file counts in `S_spill` and other branches' kept
files may be released before it (the drop frees it anyway); once
`RetentionIndex::PublishPrefix` is wired into serving (done in R5b6),
shared-prefix entries are published as detached snapshots (`attached =
false`), so they outlive a conversation's move onto the store automatically
and spill/evict independently under reclaim; dropping a fork whose source spilled to its
file (`ClearIdle`/`Clear`, `may_write = false`) now releases the
source's saved-current blocks it alone kept unwritten while leaving
unsaved ones resident until a charged spill or `may_write = true`
release (F79, `ReleaseOrphanedHomes`), and moving such a fork onto the
store still waits for R5b2f2's write-budget charge; and no GPU test yet covers a conversation restored from its
file (a swap's write-back) and then moved, the store-write bound proven
on the fake backend only (`EntrySpillTest`).

A caller whose store move was refused falls back to the slot's file
alone (`Llm::SpillIdle(branch, /*try_store=*/false)`: the reclaim take,
the working set's release, the graceful stop), never asking the store
again: a write that failed part way keeps its started writes' charge,
and a second attempt would spend it again (and its copies and hashing).

The take does not return before its writes retire (R5b2f, the fourth
item): every caller of an entry's or conversation's spill needs the
memory, or the durability, at once. The reclaim order's take and a
cohort's room are credited by the measured occupancy drop, which only a
retired write's release makes; a swap and an eviction free the model's
state before the incoming one loads; a graceful stop persists the
store's records after its spills. The source blocks stay held until the
last write retired (R5b2e), so a take returning early would free
nothing, and none of these has work to overlap with it. A non-blocking
take returns only if a caller appears that needs the memory later than
the take (prefetching room ahead of a known switch, M9's).

The `M_state` cap's victims are still dropped (`evicted`): the cap trims
resident state at publication, outside pressure, where the write budget
writes nothing.

## Bounds and defaults

The idle caps were fixed at M0; the five M5-exit capacity and maintenance
parameters below were pinned at M5 exit (`26918d1f`, `m5-w4-d055-bench3` on
`spark-b`), before M6 implementation, from llmpalooza's measured state bytes,
compact index metadata, and on-demand detail build timings. The spill
write budget is device-agnostic (owner, 2026-12-15; D-055 as amended
2026-12-17), not pinned from a drive's endurance.

| Parameter | Meaning | Rule / Pinned Value | Pinned |
| --- | --- | --- | --- |
| `T_cont`, `T_prefix` | Maximum idle age per class | 7 days each (owner decision, 2026-10-20; 24 hours before); configurable: M3's runtime has `[memory] retention_hours`, 1 to 8,760, for its conversations and their turn checkpoints, default 168 | M0 / M3.5 |
| `M_state` | Resident retained-state cap | Dynamic ceiling `max(0, B − F − J − max_m(R_m + E_m))` (hard invariant so idle state never stops the node from holding its largest supported request), default soft cap `min(ceiling, 16 GiB)`, `[memory] retained_state_gib` (0 to 1,048,576; M6 R6) — holds up to ~170 full 8K `96 MiB` fixture states (or ~22–36 large-model 451–712 MiB states) on GB10 without starving weights (`m5-w4-d055-bench3`, `spark-b`) | M5 exit (`26918d1f`) |
| `S_spill` | Spill capacity | `min(spill_budget_gib, max(0, fs_free − 16 GiB))` — default `[memory] spill_budget_gib = 128 GiB` with a `16 GiB` fixed filesystem reserve, held back from installs (D-054); least recently used deleted past it. Holds up to `1,365` full 8K `96 MiB` fixture states or ~184–290 large-model states (`m5-w4-d055-bench3`, `spark-b`) | M5 exit (`26918d1f`) |
| Spill write budget | Bytes newly written to spill | Writes only under pressure, never a block twice; a value gate (recompute > `1/fill` × (spill + restore) at measured rates, the margin at most 1,024) and a token bucket of burst `S_spill` refilled at 2% of the spill filesystem's capacity a day; `[memory] spill_write_gib_per_day` overrides the refill, 0 disables every spill write (the entry store's, the slots' write-backs, checkpoints, a paused request's write-back: dropped and prefilled again); past it, state is dropped instead of spilled (`write budget`); the level survives a restart; `llmp_spill_write_bytes_total` counts writes retired whole, each once (judgement defaults; the M6 acceptance reports the writes) | M6 R5a (owner, 2026-12-15) |
| `N_prefix`, `N_cont` | Entry-count caps per class, with a per-scope share of `N_cont` (shared-prefix entries are node-wide, 2026-11-13) | `N_prefix = 256` (node-wide), `N_cont = 1,024` total (`256` per caller scope). Worst-case index metadata (`<= 300 KiB/entry` at 64K context; `< 64 MiB` total at 8K context, plus `~841–1,053 B/artifact` model-index cache) stays well inside `F` (`m5-w4-d055-bench3`, `spark-b`) | M5 exit (`26918d1f`) |
| `L_prefix` | Minimum shared-prefix length | `256` tokens (aligned to KV block granularity). Below 256 tokens, recomputation costs less than lookup, hashing, and block-metadata maintenance relative to measured index-scan (`1.743–2.329 ms`) and on-demand detail-build (`3.865–6.204 ms`) overheads (`m5-w4-d055-bench3`, `spark-b`) | M5 exit (`26918d1f`) |
| Maintenance interval | Maximum delay before expiry and release are processed | `60 s` periodic background sweep, plus immediate trigger on admission pressure or explicit close/eviction. Independent of inference queues; warm index scans take `1.743–2.329 ms` (`< 0.01%` CPU duty cycle) (`m5-w4-d055-bench3`, `spark-b`) | M5 exit (`26918d1f`) |

**M5 exit measurement provenance (`m5-w4-d055-bench3`, `spark-b`, `26918d1f`).**
- **8K-context KV state:** `100,663,296 B` (`96 MiB`, 2 MiB-aligned, 48 state
  tensors) measured identically across all three M5 fixtures (`qwen2-fp16`,
  `qwen2-exl3-4.0`, `qwen2-exl3-4.5`), matching the analytical calculation
  below.
- **Compact model index metadata & warm startup scan:** `~841 B/artifact` on a
  synthetic 50-artifact store (`42,048 B` total, warm scan `1.743 ms`) and
  `~1,053 B/artifact` on the real 23-entry Spark store (`22,109 B` total, warm
  scan `2.329 ms`).
- **On-demand detail build (cold-switch metadata cost, median of 5):**
  `3.865 ms` (`qwen2-fp16`), `6.204 ms` (`qwen2-exl3-4.0`), and `6.142 ms`
  (`qwen2-exl3-4.5`).

**Seven-day capacity calculation (M3.5).** Keep the 128 GiB default.
[The pressure run](experiments/memory-pressure/README.md#idle-conversations-under-pressure-http-one-model)
spilled 451 MiB for a 20,014-token DeepSeek conversation;
[the capacity check](experiments/memory-pressure/README.md#review-round-2026-10-03)
wrote 710 of 712 MiB for a slot reserved through 63,488 positions. Using
451 and 712 MiB as representative retained footprints, 128 GiB holds about
290 or 184 states. Dividing across seven days gives about 41 or 26 new
idle states per day, assuming every state stays for the whole week, no
growth, and no other spill usage. These are calculated capacity scenarios,
not measured weekly arrivals or new count limits. Turn checkpoints share
the budget: one additional checkpoint of the same size per conversation
reduces those scenarios to about 20 or 13 conversations per day. Larger
contexts, different models and more checkpoints reduce capacity further.
No measured weekly demand establishes a need to increase the default;
capacity still expires the least recently used state before seven days
when necessary, so the idle cap does not guarantee a week of retention.

`B`, `F`, `J`, `R_m` and `E_m` follow D-050: the execution budget, fixed
overhead, non-revocable maintenance work such as spill writes and expiry,
and model `m`'s retained-state allowance and largest phase envelope, which
includes the weights the phase needs, for its supported request profile.

For scale, not measurement: Qwen2.5-0.5B's F16 KV state is 2 × 24 layers ×
2 KV heads × 64 dimensions × 2 bytes = 12,288 bytes per token, consistent
with the EXL3 reference's 50,331,648-byte cache at 4,096 tokens. A full
8,192-token context is 96 MiB. The published weight files are 1,266,425,696
bytes (FP16) and 588,951,098 bytes (EXL3 4.0 bpw); prepared artifacts will
differ by padding and deduplication. M6's pair therefore exercises the policy
with state small next to weights; state-dominated budgets arrive with longer
contexts and larger models. The paging study's 8 GiB spill ceiling was a
scenario allowance with replayed peaks of 551.75 MiB (small models) and
228.763 MiB (large); it is not a default.

## Misses, fallback and reporting

On a miss, or a hit shorter than the history, recompute from the request's
supplied history: from the longest valid shorter prefix, otherwise from the
start. Standard clients resend history, so a miss costs time, not
correctness. If a request lacks history needed for reconstruction, which
only a future extension that omits history could cause, fail explicitly;
never continue from partial or unrelated state (D-024).

Each request reports reused tokens, recomputed tail tokens (cached but not
reusable, such as a rewritten generated tail) and new tokens. Usage fields
such as `cached_tokens` and `cache_read_input_tokens` count actual reuse
only (D-046). Where a protocol reports cache writes, they count tokens
submitted for retention, which stays revocable. Diagnostics give the owner
miss reasons (none, expired, released, evicted, spill full, write budget,
incompatible identity, insufficient coverage, integrity failure), per-class
hits, resident and spilled bytes, spill traffic and demotions. Clients see
a continuation's scope mismatch as an ordinary miss. Token IDs, prompts and state contents
are never logged (D-014).

**As built: the retention index (M6).** `runtime/retention_index.h` holds
the host side of this policy, independent of how state is stored: entries
name their state by an opaque handle the catalog's retention claims
resolve, and every entry it ends is handed back so those claims drop. An
entry keeps its identity (`PrefixDomain`: artifact, plan and non-text
inputs), its tokens with `prefix_key.h`'s chained 64-token digests (which
only locate a match; reuse is confirmed token by token), its restore
points (any position from a lowest resumable one, or recorded snapshots
only) and, for continuations, where the request's input ended (its state
must resume there), scope, lineage, branch, tip or superseded with its
grace turns, and release affinity. A shared prefix is reused only through
its whole recorded end (falling back to a shorter one), never in part, so
another scope cannot probe it token by token; a continuation is continued
once reuse reaches its input end, so a rewritten generated tail still
continues it. Lookup is admission's: a queued request pins nothing, and the
ticket it returns lets retirement supersede (or a final request release)
only the same live tip, in the ticket's scope and lineage. Idle ages run on
the boot-time clock, so suspend counts. Miss reasons come from live entries
that could not serve (expired, insufficient coverage) and from digest-only
records of ended entries at their exact end (`ComputePrefixEndpointKey`),
bounded by the two entry caps; an ended entry under the same artifact but
another plan reports incompatible identity.

**As built: release (M6).** `runtime/retention_release.h`'s ledger keeps a
record for each in-flight request from arrival to retirement (its identity,
scope, input tokens, hashed affinity, mode and, once admitted, its ticket)
and is the only path that publishes continuations. A lineage handle is
stateless: an HMAC-SHA256 synthetic-IV encryption of the lineage under the
caller's scope and a process-ephemeral random key, so the global lineage
counter never leaves the process, a handle opens only in its own scope and
nothing needs bounding or expiring; a handle stays meaningful while its
lineage has entries or in-flight requests and is a no-op afterwards and
after a restart. Session and agent IDs are hashed under the same key. A
close or a compaction signal ends the matching entries (an entry already
past its idle cap as expired) and sets each matched record's suppression
flag. A close matches the requests that were issued the handle, and those
whose input reaches an unexpired entry of the lineage at its recorded end or
the whole input of a handle holder that no earlier close of the handle
covered; an expired entry covers nothing whether or not maintenance swept
it, and a request arriving after a close is not covered by a repeated one.
The suppression flag also withholds the record's handle and its lookup's
refresh at admission; final and no-retain requests (and `auxiliary`, mapped to
no-retain) never refresh or publish a continuation, and a final request's
retirement releases the tip it continued. On the wire (D-148): the handle
is the `llmp-continuation` response header, `llmp-retain: final|none` sets
the mode, `POST /llmp/v1/continuations/close` closes, and
`x-claude-code-context-compacted` signals compaction
([runtime-serving.md](runtime-serving.md#continuation-release)).

**As built: retention claims in the catalog (M6).** `catalog/catalog.h`'s
claims are the node-side half: `AddClaim` takes a closure of resident
live-state extents (`kLiveState`, `kPreserve`) of one domain at the content
generations it recorded, all or none, and its `ClaimId` encodes into the
index's opaque state handle (`ClaimHandle`, `ClaimFromHandle`). Claims,
leases and registrations combine: the catalog refuses to evict (with or
without write-back), invalidate or replace (`ReplaceContents`) a claimed
extent, so its backing is released only once no claim, lease or
registration remains. Writes the catalog never sees, such as a decode step
appending to the state it leases, are kept off claimed blocks by
`LiveState`'s copy-on-write guard (R3d, `LiveState::Guard`), which checks
`ExtentView::claims`, `places`, `registrations` and any lease but the
writer's own; the catalog's generation audit cannot detect such a write. `DropClaim`
changes eligibility, never residency, and a second drop is refused. A
claimed extent that no lease holds counts as `kRetainedState` (against
`M_state`), in the occupancy's own `retained` bucket unless a registration
also holds it (then `held`); any lease makes
it `kLiveState` (`R(G)`) again (`AccountedClass`), and the bytes move
without being counted twice. `ClaimClosure` resolves a claim to the closure
an adopting request leases, and `BytesFreedByDropping` is victim selection's
credit: only the claim's extents that no other claim, lease or registration
holds. Claimed bytes stay in the scheduler's budget floor
(`Scheduler::SetBudget`) like held ones; since R6 they are bounded by
`M_state`, which follows the budget, so a lower budget's next sweep ends
entries until their claims fit it, lowering the floor. The catalog's
invariant pass audits the claim counts, the `retained` bucket, that claimed
extents are resident live state, and that their contents are still the
recorded generation. Tests cover the catalog-level parts of D-050's M6 rows
([reservation-policy.md](reservation-policy.md#worked-cases-and-implementation-gates)): expiry
while an admitted request is suspended, a fork with divergent growth,
copy-on-write growth, and promotion racing expiry, retirement and
publication; `LiveState`'s adoption, copy on write and recycling with
places are R3d's (docs/state-block-sharing.md, "As built (R3d)"), and
admission grants follow in R3e and R4.

**As built: shared state blocks in the catalog (M6 R3c).** A shared state
block is one catalog extent (one backing, counted once). Besides its home
place (where its load maps it), the catalog records each **alias place**
another branch maps it at (`AddPlace`, under a live lease that names the
block, before the VMM lane maps it; `RemovePlace` once the lane has
unmapped it): while any remains, eviction, invalidation and in-place
replacement are refused (`kHeld`) and the block is not `Evictable`, so the
catalog never asks the provider to release a backing it would refuse
(R3a), and a block whose last lease and claim are gone but whose unmap is
pending counts in the `held` bucket, not as idle. A block is **sealed** by
its first claim: an `ExtentView::lineage` never reissued in the catalog's
lifetime, kept while a claim holds it and 0 again once its last claim ends
or its contents change (an unclaimed block's writer may append in place,
which the catalog cannot see, so a lineage never names two contents and a
fork leases in its lookup's transaction). Pre-R5 recovery: `DropClaimsOn` drops, whole, every
claim naming a block no lease or registration holds (those entries miss)
and leaves its contents and residency to its owner (write-back eviction if
its own state still uses it, or invalidation); a leased block is refused
(`kHeld`), preserved for its admitted work. `BytesFreedByDropping` credits
nothing for a block still mapped elsewhere. The invariant pass audits the
place counts, that aliased blocks are resident live state at current
contents, that blocks are sealed exactly while claimed and that no two
blocks share a lineage. The catalog tests cover expiry, a victim drop, eviction and reuse
racing a fork between its lookup and its lease, and between its lease and
its mapping, with the place outliving the lease, and the place count
against the fake provider's mapping count.

**As built: entries in serving (M6 R4).** `runtime/retention_serving.h`
puts the index and the release ledger on the node (`Server`, the driver
thread): a cooperative chat turn is tracked and looked up when it is
admitted (literal prompts and media prompts are not tracked; the request's
`llmp-retain` mode, compaction signal and Claude Code affinity go into its
record), and at a completed retirement publishes its continuation entry:
the branch's processed tokens, where its input ended, its restore points
(any position for state that is per-position and not replayable alone;
otherwise its current endpoint and its turn checkpoints', and nothing
without one at the input's end), and a claim on its whole shareable blocks (`Llm::PublishBlocks`, `LiveState::Publish`
at the target stage's positions; models with drafter stages publish
unclaimed entries until R3e passes each stage's own count). It publishes
only when the branch's history begins with the request's whole rendered
input, and never from an output-only resumption (its generation finished
before it yielded, so it ran no native work and its branch holds no state
of its own). A yield parks the record with its continuation (one
admission, one lookup counted, still covered by a close or compaction
while it waits); the resumption takes it back, and a continuation dropped
unresumed drops it at the next park, unpark or sweep. A completed turn
that publishes nothing (final, non-retaining, closed meanwhile, or with no
state of its own to publish) still retires its record, so a final turn
releases the tip it continued, and claims nothing. Every other end
(refused, failed, cancelled, or a frame freed unretired) drops the record;
a cancelled turn publishes nothing in R4. The admission
returns the request's lineage handle (`llmp-continuation`), and a close
(`POST /llmp/v1/continuations/close`) ends the lineage's entries and drops
their claims (D-148).
An entry rests on its source branch while the branch keeps it (R5b2b
lets one that owns its state outlive it, below): the branch
tells the entries (`Llm::SourceChanged`) before its state is lost
(cleared, released, rewound by any restore or adoption, or discarded by a
fault's recovery in place: its entries end,
`kEvicted`; R5b2b's own entries leave the branch instead, except on a
drop of the branch's idle state (`Llm::ReleaseIdleState`: the reclaim
order's, the sweep's), a fault or a copy on write off mapped blocks,
`SourceChange::kEnded`) or spilled (a branch's spill or a swap's write-back: their
claims drop, the entries stay), and clears the shared marks Publish left
(`LiveState::Guard`), so a claim never covers state its branch may
rewrite, claimed blocks never block a spill or a swap, and a restore never
meets a stale mark. A snapshot restore point rests on its turn
checkpoint, or on the branch's live state at its endpoint: before every
lookup and at maintenance, an entry one of whose checkpoints its branch no
longer holds (expired, trimmed for the spill budget, replaced), or whose
branch advanced past its live endpoint (snapshot-only state is rewritten
in place), ends (`ServingRetention::Verify`), so no lookup reports reuse
at a snapshot that is gone. The distinct bytes claims hold are bounded by
`M_state` (R6, below); teardown drops every claim before state is torn
down. Reuse itself still
runs the existing paths (live history, turn checkpoints, peer pages,
shared-prefix checkpoints; since R3e1 a peer's pages, and a shared-prefix
leader's restored state, are forked over blocks: `SlotLifecycle::Fork`,
[state-block-sharing.md](state-block-sharing.md#r3-slicing)): usage counts report that actual reuse, and
the lookup's hits and miss reasons are the index's statistics (a hit
on a shared chat-template preamble alone counts; `continued` counts the
admissions that reuse through an entry's recorded input end). Forks
from an entry (`LiveState::Adopt`) need no request open on the model's
stream, which a cohort holds while any member runs, and a slot-level
adoption (positions, drafters): branch regions are decoupled from slots
since R3e2a (a source that clears or restores below its fork point moves
to another region, so a fork's entry keeps its mapping; a clear's forks
copy the blocks only where that move is refused); a new conversation
forks from an entry that owns its state since R5b2b (below); shared-prefix
entries (`PublishPrefix`) over blocks follow. The wire contract
(header, close route, compaction signal) is B2's; since B2b a chat is
tracked from its arrival, before it is rendered: its
compaction signal applies then, and a close that arrives while it waits
keeps with its record the inputs it released or found held, which its
rendering is matched against at admission (`ReleaseLedger::Arrive`,
`Render`), so a close covers exactly the turns that arrived before it.
Since B2c the serial (non-cohort) chat path admits and retires its turns
with the cohort's code, from their arrival's record, so every chat turn
carries a handle and is covered alike. Teardown
leaves and reports a block a claim still holds instead of waiting for its
eviction.

**As built: entries outliving their branch (M6 R5b2b).** For state that
is per-position and not replayable alone in one stage (a dense or MoE
decoder's paged KV, `SlotLifecycle::PerPositionOnly`), `Llm::PublishBlocks`
claims every extent the entry's positions use, not only its whole
shareable blocks: the tail rows past the last whole block, the entry's
private part, are claimed in place, sealed with the rest, so the entry's
claim alone holds its whole state (`PublishedBlocks::own`). Those rows
are never written again where they are: the branch appends at or past
the entry's end, at or above the share bound the claim raised, and a
rewind or clear below it moves the branch off (R3e2a), the old region
retired with the claimed blocks in it. So an own entry outlives its
branch: the branch's clear, release, rewind or fork-over (`kLost`)
detaches it (it rests on no branch, a lookup's hit reports no source)
instead of ending it, and the retention policy ends it as any entry (the
victim order, `M_state`, the sweep, a close, the reclaim order above).
It also ends when a refused move hands its blocks back to the branch
(`SlotLifecycleOptions::release_claims`, `ServingRetention::EndClaiming`),
when its model's state leaves residence (a swap or eviction's write-back:
`ServingRetention::Departs`), when its branch's idle state is dropped
(the reclaim order prices that drop with its entries ending), on a
fault's recovery (nothing vouches for
blocks beside a faulted step) and when its branch copies blocks it mapped
to make them its own (a swap's write-back, a refused move's fallback):
`kEnded`. `M_state` counts the
private part: it is claimed bytes like any other. A conversation's
admission whose hit is an own entry is offered it (`Llm::OfferEntry`,
bound to the prompt prefix's hash and the entry's sealed count, which
`ForkEntry` never passes; the prompt session begun next on the branch,
the admitted request's own, takes it, and every admission clears what
another left, so no other request reaches it; a fork refused for room
keeps it for the retry); when it reuses more of the prompt
than the branch's own history, a turn checkpoint, a shared-prefix
checkpoint or a peer's pages would (a tie goes to them),
`SlotLifecycle::ForkEntry` adopts
it at the lookup's reuse, any prefix of the entry (per-position state is
exact at every position): `LiveState::Adopt` with the entry's claim maps
its whole blocks and copies the private rows from wherever they rest (a
live slot or a retired region, `LiveState::Locate`), checking each copied
extent the claim holds is at its sealed generation. An entry gone meanwhile
is a miss that falls through to the other reuse paths. Snapshot contracts
(recurrent or replayable state) and models with drafter stages still
publish entries that rest on their branch and end with it; nothing
re-binds a restored entry's lineage yet (R5b2c). (Snapshot contracts
since R5b3, below; drafter stages still.)

**As built: snapshot entries (M6 R5b3).** A one-stage snapshot contract
(Qwen3.8's recurrent and convolution state beside full attention,
DeepSeek V4's window, compressor rings and blocks under construction
beside its compressed caches) resumes only at a recorded snapshot
endpoint paired with its exact block chain (Restore boundaries, above).
A turn that would publish (`ServingRetention::Publishes` at admission)
now records that snapshot at its input's end, the continuation's restore
point, within the `M_state` cap (one larger is never taken): off the
first token's path, once that token is out and before the first decode
step (at retirement for a one-token turn), the extents shareable there
are claimed in place and the rest of the state
(tail cells below the endpoint, the mutable snapshot) copied once into a
region of its own, under one claim (`SlotLifecycle::SnapshotEntry`;
state-block-sharing.md "As built (R5b3)"). The entry is published with
that claim as its whole state (`PublishedBlocks::own`, `count` the
input's end, its one restore point), rests on no branch from the start
(the branch's spill, refusal or end never concerns it) and is forked at
exactly its count when a new conversation's prompt extends it
(`ForkEntry`; a shorter fork is no state of it, so the lookup's
snapshot rule offers only that point). The copy is the entry's private
part in `M_state`; it ends as any own entry (the victim order, `M_state`,
the sweep, a close, a refused move handing its blocks back, its model
leaving residence). A snapshot no turn publishes (a non-publishing or
failed turn, a new prompt on the branch, an idle branch's collection, a
preemption or a yield, which leave the turn no snapshot entry once its
input's end has passed) drops, and one not yet published (any model's)
is dropped when the reclaim order falls short, before active work waits
for capacity, is set aside, borrows the budget back or is refused
(`Server::RelieveRefusedState`; since R5b4 a swap's room,
`MakeRoomForSwap`, and a scoring batch's, `RelieveRoom`, too). Under memory pressure they were dropped until R5b5 (below), which
spills them onto the entry store.

Since R5b4 the copied part is the entry's used cells only, packed into
free extents of a pack region several entries share
(`SlotLifecycle::PackSnapshot`; state-block-sharing.md "As built
(R5b4)"), so an entry's `M_state` charge is its shared blocks plus its
packed cells rounded up to whole extents once, not one extent per
tensor tail: the retained-state cap a snapshot must fit counts that.
Since R5b5 snapshot entries spill onto the entry store under pressure
under the same D-055 gates (value gate on new bytes, write budget,
`S_spill`, shared whole blocks written once and re-bound on unchanged
re-eviction) instead of being dropped: `SlotLifecycle::EntryExtents`
returns the shared whole blocks followed by the packed private extents
(`EntryExtent::packed`, unused tail of the last pack extent zeroed),
`EntryMeta::packed` records the format (allowing `count <= tokens.size()`,
the input's end rather than the full turn length),
`EntryVictim::count` carries the sealed count from `ServingRetention` to
`Server::SpillEntry`, and `RestoreEntryFor` restores digest-checked at
that exact count only (passing the shared whole blocks and packed copy
slices as `PrepareRestore`'s `needed_override`, leaving gaps freshly
zeroed; `AdoptSpilledEntries` adopts snapshot entries with their sealed
count and checks `Rule::kSnapshots`). The value gate and the reclaim
order price a snapshot entry's recompute at its count
(`EntryVictim::restores`), not its length: its generated tail is
prefilled after a restore either way. Drafter stages and shared-prefix
checkpoints as entries (`PublishPrefix`) move to R5b6.

**As built: drafter stages and shared-prefix entries (M6 R5b6).** Drafted
models claim and fork every stage at its own settled count (a catch-up
drafter's `min(n, cursor)`, 0 while a reset is pending) under one claim
([state-block-sharing.md](state-block-sharing.md#as-built-r5b6-2026-12-19-drafter-stages-and-shared-prefix-entries-over-blocks));
multi-stage store spill stays with R5b2f2. Shared-prefix boundaries of at
least `min_prefix_tokens` on tracked text requests that did not continue a
branch publish at the prefix boundary (like the host-file prefix checkpoint
they replace, so concurrent requests can reuse the shared prompt prefix
during a long generation) as detached `own` `kPrefix` entries over blocks
(`PublishPrefix`, refreshing an equal unexpired prefix without copying,
offered through the prefix index across caller scopes and spillable onto
the entry store as packed entries even on per-position models; allowed even
when `spill_budget_ == 0`, falling back to the host-file checkpoint when
capture cannot publish). Because `PublishPrefix` entries are detached
snapshots (`attached = false`), they outlive a conversation's move onto the
store automatically and spill/evict independently under reclaim;
`ServingRetention::Resting` selects only `kContinuation` entries.
`RetentionIndex::Lookup` propagates all refreshed prefix IDs so
`ServingRetention::Admit` updates reclaim stamps and `touch_spilled_` for
shorter spilled prefixes covered by a longer hit. R5b5 review
cleanups: `ForEachDeletableStoreEntry` prices packed entries at
`min(count, tokens.size())`, and `AdoptSpilledEntries` requires
`snapshots == {count}` for packed records.

## M6 acceptance workload

### Models, orientations and budgets

The owner named the pair on 2026-09-22: Qwen2.5-0.5B-Instruct FP16 GGUF
(D-051) and its EXL3 4.0 bpw quant (D-052), both contexts M5 must support.
Every measurement runs in both orientations: **o1**, A = FP16 and B = EXL3;
**o2**, A = EXL3 and B = FP16. The mixed-rate 4.5 bpw fixture, also in M2/M5
scope, is not part of this workload.

At these sizes, a physical pressure holder cannot safely force displacement,
so pressure is policy-forced on both sides, as in the reference cycle's
zero-pressure arms. The reference keeps one model loaded at a time, plus
whatever page cache the OS keeps; llmpalooza gets a configured execution budget,
less memory than the reference can use. Budgets use M6-entry measurements
of `F`, `J`, `R_m` and `E_m` for the pinned plans and trace, with `W_m` the
weight part of `E_m` and `S_m` the retained-entry bytes at the switch points,
all rounded up to whole extents:

- **`B_all = F + J + R_A + R_B + E_A + E_B`**: both complete requests fit as
  one concurrent cohort, so nothing is displaced.
- **`B_half = F + J + max_m(R_m + E_m) + S_A + S_B + ⌈½ · min_m W_m⌉`**:
  either model's request fits beside both retained entries, and part of the
  outgoing model's weights stays resident. Neither whole-model placement
  fits.

The M6-entry record shows, for each arm and direction, how many of the
outgoing model's weight bytes `B_half` displaces. Arms without resident
entries gain their bytes as weight headroom, and a returning request's own
entry already sits inside its `R_m`, so displacement differs by arm. An
extent-level arm and direction that displaces none or all of the outgoing
weights is not a partial-retention test; adjust the fraction and record it
before any acceptance run.

### Trace

A frozen, message-level transcript is fixed before any run, rendered
separately for each model with that model's authoritative tokenizer and
template, and pinned by hash per model. It uses synthetic text, like the
reference cycle's notebook. Let `C` be the smaller M5-validated context limit
of the two models.

1. **History (untimed):** three A turns under a system prompt that ends at a
   declared shared-prefix boundary. The user turns carry notebook records;
   the assistant turns are **synthetic replies fixed in the transcript**.
   A's rendered prompts reach about 40%, 55% and 70% of `C`.
2. **Outward switch (timed):** one B request with its own system prompt and
   a task of about 10% of `C`.
3. **Return (timed):** A's full history, the synthetic reply to turn 3 and a
   new user message, each about 2% of `C`.

Decoding is greedy with a pinned seed. Every response is capped at 128
tokens on A and 64 on B, and the prompts ask for more than the cap, so every
response ends at it. Pinning checks this for llmpalooza's plan and each reference
engine; a response that stops early needs a new transcript identity, not a
rejected trial. The fixed replies give every arm and engine identical token
arrays whatever it generated, and credit no engine for reusing its own
generated tail. A hit therefore processes the final synthetic reply and the
new message, less any leading tokens that reply shares with the generated
one. Reuse of a client-returned generated tail is covered by the functional
client case below.

### Arms

| Arm | Budget | Weight policy | State policy | Role |
| --- | --- | --- | --- | --- |
| J-all | `B_all` | — | Resident | Provenance control; concurrent cohort |
| J-partial | `B_half` | Extent-level (D-008) | Entries resident | Floor gate |
| J-spill | `B_half` | Extent-level | `M_state = 0`: spilled at publication, restored on return | Floor gate |
| J-whole | `B_half` | Whole-model control (D-036) | As J-partial | Whole-model comparator |
| J-whole-spill | `B_half` | Whole-model control | As J-spill | Whole-model comparator for spill |
| J-recompute | `B_half` | Extent-level | No retention of either class | Fallback control |

Reference arms are measured fresh and interleaved with these (D-025, D-036).
The pinned llama.cpp runs the FP16 model and the pinned ExLlamaV3
environment runs EXL3, with one model loaded at a time. llama.cpp's router
starts a model child process on each load, so its arms include child
startup, as in the reference cycle. The EXL3 process starts without a model
before the timed switches and keeps its interpreter and CUDA context across
model loads, which excludes interpreter startup and makes it the stricter
comparator. Its compile and tuning caches are populated before the run with
pinned kernel grids, so no timed load pays compilation or tuning. Arms cover
restore and recompute, cold and warm page cache, and matched and normal
configurations. Restore uses llama.cpp slot files, or for ExLlamaV3 its own
disk page cache (the Generator's persistent tier since v1.7, written at the
switch and read back after the reload; slice M0a, 2026-12-15, in place of a
harness serialization). A restore arm must first match the same
engine's live-state continuation, and a recompute arm its own fresh-context
run; a path that fails is recorded as unsupported and cannot set the floor.
The harness adds no durability flush beyond what conditioning a saved state
file cold requires, and that write-back counts inside the reference's timer,
as llmpalooza's spill write counts inside its own.

### Timing protocol

- Interleave every arm in each repetition in a seeded random order recorded
  before the run.
- Every trial starts clean: a freshly started llmpalooza runtime, with its spill
  deleted and no entries, or fresh reference processes with no model state
  or prompt cache from earlier trials; pinned compile and tuning caches are
  not state. After a verified fresh start, a nonzero reused-token count on
  the outward request is a llmpalooza correctness failure.
- Cold means no page of the incoming model file resident by `mincore`; warm
  means at least 99.9%. Reference arms also condition their saved state files
  on return, as the reference cycle did. For llmpalooza, condition both model
  files before the cycle and recheck at each timer start. Direct I/O should
  leave cold files cold, so a llmpalooza file that gains cached pages is a
  defect, not a rejected trial.
- Issue requests back to back: each timed request is sent when the previous
  response's terminal event arrives. The trial trace must show llmpalooza
  emitting that event before the outgoing handoff completes and before any
  write of its entries starts, and llmpalooza's timer starts at the earlier of
  that emission and the timed request's send; otherwise the trial fails.
  Outgoing retirement work thus always falls inside the timed switch.
  Reference arms follow the reference cycle's protocol, with their state
  save inside the timer.
- Llmpalooza's timer runs from that start to the first nonempty token event at
  the client; the reference's runs from the switch decision to the
  same event.
- Record per trial: first-token time, decode inter-token gaps, bytes read and
  written by class (weights, spill) and whole-node block traffic, peak
  occupancy from llmpalooza's ledger and sampled node memory, spill occupancy,
  reused, recomputed and new tokens, OOM and swap counters, and output
  token IDs.
- Fix rejection criteria before the run: a cache condition not met for
  reasons outside llmpalooza, concurrent external load, or a harness failure.
  Decide them from timing-blind signals recorded the same way for every
  arm, reject the whole repetition, rerun it and report rejection counts per
  arm. A correctness failure is never a rejection.
- Gate the pressure itself, not just the ledger: llmpalooza's attributable
  sampled node memory stays within the arm's budget plus its measured
  baseline outside it, and whole-node reads are at least the ledger's weight
  and spill reads. J-spill and J-whole-spill returns hold no resident copy of
  A's entry at timer start and read every spilled block required by the
  validated reused prefix, with its physical byte count pinned at M6 entry.
  Blocks belonging only to the rewritten generated tail need not be read.
  J-partial reads nothing from spill.

### Statistics and pass rule

Run **72 accepted repetitions** per arm, orientation and cache condition,
with the count and a single analysis pinned at M6 entry; no trials are added
after looking at results. At n = 72, the sample maximum is a one-sided
97.5% distribution-free upper bound on the 95th percentile
(0.95^72 < 0.025).

The floor is checked for each orientation, direction, cache condition and
floor arm (J-partial, J-spill), separately at the median and at p95. A
comparison passes only if llmpalooza's one-sided 97.5% upper bound for the
statistic is at most the smallest one-sided 97.5% lower bound among all
valid reference arms: restore and recompute, matched and normal views. Both
bounds come from binomial order statistics with no distribution assumed.
Beating every arm's lower bound includes beating the truly fastest arm's, so
a single comparison passes falsely with probability at most 5%, and the
gate needs every comparison to pass. A comparison with no valid reference
arm is inconclusive. Anything else is a failure or inconclusive, and neither
passes (D-036).

Report every arm's median and p95 with their bounds, J-whole's and
J-whole-spill's differences from the retained arms (the baseline for M9's
benefit target), bytes moved, peaks and token counts. Inter-token gaps are
reported; D-036's generation limits start at M7.

### Correctness gates

- **Every arm's outputs are judged against independent truth, not against
  another arm** (AGENTS.md rule 11; D-055 as amended 2026-12-17). Each
  distinct B and R response is scored teacher-forced by the same-format
  reference engine on its own tokens, and the runtime's top-20
  log-probabilities must be within the bounds declared per model and request
  (mean and worst-position KL, mean NLL difference, no hard greedy mismatch).
  Resident, restored, reloaded and recomputed schedules take the same bounds,
  so reuse against recomputation needs no separate one. Any response over a
  bound is a correctness failure.
- **Two invariants compare runs with each other:** repeats of one arm,
  orientation and request, and A's return with B sent other content (no
  cross-request leak). Prompt and reused-token count are equal; greedy tokens
  are equal or first differ at a near tie; log-probabilities stay within the
  measured nondeterminism floor. Logits are not required to be bit-identical:
  the runtime's are not, across fresh processes of one build (RE-107).
- Method, measured floors, bounds and their known blind spot:
  [m6-acceptance/equivalence.md](experiments/m6-acceptance/equivalence.md);
  `tools/m6_equivalence.py`. The captures behind it are untimed: timed trials
  do not request log-probabilities.
- Reference arms must match their own frozen-output controls, or they cannot
  set the floor.
- J-partial and J-spill returns reuse exactly the longest common prefix of
  the return prompt and A's entry, recorded per model and plan at M6 entry,
  and process the rest; J-recompute reuses nothing. J-partial's return
  reads only the weight extents its outward switch displaced, and the ledger
  shows the rest of A's extents stayed resident throughout. J-whole reads
  A's full weights.

### Functional and adversarial cases

These run on the M6 pair unless marked; fake-backend cases also run
without a vendor SDK, as M2's did.

| Case | Required result |
| --- | --- |
| Conversations S+A and S+B on one model; B's first request | B reuses at least S and none of A's divergent suffix, and matches its uncached control; S is refreshed; A is neither refreshed nor superseded |
| Close A, start S+C, then resume A | C reuses S; A recomputes from its supplied history with reason "released"; B still hits; a repeated close is a no-op |
| New conversations keep hitting S past A's idle cap (test-shortened caps) | A expires on schedule and S does not; neither refreshes the other |
| S expires while B, which reused S, is admitted or suspended | B is unaffected; blocks stay charged once; S is recreated at the next new-branch retirement that covers it |
| A's continuation is evicted under capacity while S remains | A's next request reuses S and recomputes the rest, with reason "evicted" and counts reported |
| Edit an earlier A message | Reuse stops at the edit; the old branch is neither refreshed nor superseded; both branches match their uncached teacher-forced controls |
| Different content before the same system text; changed template, plan or artifact; FP16 versus EXL3 on the same text; other non-text input; another caller scope's continuation | Every case misses; no stale hit; identity changes invalidate affected entries |
| Another caller scope sends S+B after S+A (owner, 2026-11-13) | B reuses S from the one shared entry, refreshing it; its logits and output match its uncached control; A's continuation is not reused |
| Spill full, write budget exhausted, injected spill I/O error, corrupted, truncated or stale-generation spill object | Drop or recompute with the reason; no false hit; admitted work unaffected; bad data never reaches a request |
| Close racing an in-flight request, and a turn queued before the close, on its branch; late completion after close or compaction; compaction signal matching several entries by affinity; unknown or foreign handle | Nothing is published on a closed branch; admitted work completes or cancels normally; no resurrection; every earlier matching entry is released; identical no-op results |
| Compaction while a matching earlier request is admitted or queued, with no published entry (or after its entry expired); queued work admitted after close or compaction | Matching pre-signal requests publish no continuation even after admission; suppression lasts through retirement; later arrivals may start new branches |
| Concurrent successors of one entry (a retry or fork), then close of the handle both received | At most one supersedes it; the other starts a new branch in the same lineage; the close releases both |
| Final-request flag, no-retain hint, auxiliary request class | No continuation entry and no refresh of a reused continuation entry; a final request that continues a branch also releases that branch's entry; shared prefixes are still used, and created or refreshed when the request starts a new branch |
| Continuation handle on SSE and non-streaming requests, including a non-streaming deadline after admission | SSE receives the handle at admission; non-streaming headers wait for the outcome and still allow a protocol-shaped 504; handle assignment does not commit HTTP success |
| Shared-prefix boundary inside a state block; spill of an entry whose blocks were reused from freed backing; lookup of an entry past its cap before maintenance runs | The prefix entry keeps its exact endpoint with a private, zeroed-past-the-boundary copy of the partly covered extent (D-146) and holds no later tokens; spilled blocks carry no bytes past the entry length; the expired entry misses |
| Demotion while an admitted branch leases most of the victim's blocks | Only unleased, unclaimed blocks are credited; the admitted request never waits on its own blocks |
| Cancellation during decode with late I/O | Only a prefix confirmed by retirement is published; uncertain completion publishes nothing and quarantines (D-048) |
| Expiry, release or eviction aimed at an admitted or suspended request's state | Refused; admitted state is outside retention (D-050). One exception: a switch's write-back of a paused request's state that the spill write budget refuses drops it, and the request prefills it again when it resumes (D-055 as amended 2026-12-17) |
| Ten times more distinct conversations than the entry caps | Metadata stays within its bound; least recently refreshed entries go; no unbounded growth |
| Restart with spill present; a planted link or wrong owner in the spill directory | Startup deletes spill and refuses an unsafe directory; no entry survives (M3's runtime keeps a conversation only through a record it validates whole, D-105: a link, a wrong owner or mode, another build or a digest that differs is refused and removed) |
| Entry chosen for a queued request is evicted before admission | Lookup repeats at admission; a miss recomputes; nothing was pinned while queued |
| Fake backend: sliding-window coverage (RE-007's rollback), recurrent snapshot positions, unvalidated adapter | Resume only at valid boundaries, otherwise an earlier checkpoint or recomputation |
| Fake backend: unaligned hybrid continuation forked by concurrent and sequential subagents (marked `auxiliary` and unmarked), followed by parent resumption, a 1-turn context edit and a hybrid-entry drop | Parallel subagents share whole blocks once and copy only the partial tail block and mutable snapshot; the two-turn grace window keeps the parent's exact hybrid snapshot across an unmarked subagent retirement and a 1-turn edit; dropping a hybrid entry leaves no orphaned blocks past the deepest surviving snapshot |
| Concurrent A and B requests at `B_all` | Admitted as one cohort; both progress; outputs match serial controls |
| A request for B arrives while A is still generating, at a budget where they cannot run as a cohort; repeated under each D-069 policy with B interactive and A background, and with both interactive | Queue delay, paging/switch time and first-token compute are reported separately, with pause counts and reloaded bytes; a paused A keeps its admitted state and resumes correctly; outputs match serial controls. These results decide D-069's default |
| An unmodified named client builds a conversation on A, switches to B and resumes A, returning its own generated replies | Completes without session extensions; diagnostics show continuation reuse including the returned tail, less any template rewrite |

### What M6 entry pins

Before any acceptance run: the M5-exit capacity values above and the spill
write budget's settings (its policy is device-agnostic, D-055 as amended
2026-12-17); the transcript, per-model token-array hashes, output caps,
decoding mode and seed, the expected reuse and required spill-read bytes per
model and plan; `F`, `J`,
`R_m`, `E_m`, `S_m` and the resulting budgets with the per-arm displacement
record; llmpalooza's measured memory baseline outside its budget; each arm's
`M_state` and spill enablement (J-partial needs
`S_A + S_B ≤ M_state` and no spill); the reference engine pins,
configurations, validated state paths, kernel caches and cache conditioning;
the repetition count, arm order seed, rejection criteria and analysis; and
the equivalence bounds
([equivalence-bounds.json](experiments/m6-acceptance/equivalence-bounds.json)). Later changes need a new trace identity, not
an edited pin.

Crash durability, spill encryption (rejected), cross-node state transfer and
early spill writing are outside this policy. Physical-pressure and
state-dominated evidence waits for larger supported models: M7's named
Gemma/Ornith configuration and M9's larger-than-memory library.
