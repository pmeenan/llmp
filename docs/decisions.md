<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Decision log

Newest first. Every entry: what was decided, why, and what would reopen it.
Entries are for choices that are expensive to reverse or that a future agent
might silently undo — not routine implementation calls; a few per milestone is
the target. Existing entries are never edited into a different decision —
reversing or amending one gets a *new* entry that supersedes it (a status-line
annotation on the old entry is fine). When an entry hangs on a claim about
current technology state, check a current source or run a local experiment —
training knowledge is stale.

**Reading:** scan the D-NNN headings (or grep) and read only the entries your
task touches. Full read is for structural or cross-cutting work.

**Culling:** the log may be periodically pruned — superseded or moot entries
whose context no longer informs anything current are deleted outright; git
history is the archive. D-numbers are never reused.

Format:

```
## D-NNN: Title  (YYYY-MM-DD, status: accepted | proposed | superseded by D-MMM)
Decision / Context / Consequences / Reopen if
```

Seed entries D-001 through D-014 record the directions the owner stated in
[ideation.md](ideation.md) (§ references) at kickoff. D-015 onward record
the owner's M0 triage answers and review fixes (2026-09-20) and the
feature-matrix triage of 2026-09-21 (D-028 onward).

**Milestones renumbered (D-087, 2026-09-27).** Entries before D-087 use
the milestone numbers current when they were written, from 2026-09-23 on
those of that day's ladder: its M3 → M5, M4 → M6, M4a → M6a, M5 → M7,
M6 → M8, M7 → M9, M8 → M10. The new M3 and M4 are the fast full swap on
one Spark and on two.

---

## D-154: Chat candidate and prediction accounting (2026-12-24, status: proposed)

M4.1 A3 keeps a single request identity across indexed Chat Completions
choices. Charge prompt usage once and completion usage per choice. Compare
predicted IDs against final generated IDs at matching positions regardless
of verifier availability so switching decoding policies preserves accounting.
See [the API baseline](client-api-baseline.md#chat-candidates-and-predicted-output-m41-a3).

## D-153: Separate physical bands from execution placement (2026-12-24, status: proposed)

A single prepared index should describe two contiguous bands of each
cuttable part. Duplicate small replicated expert parts in both bands. Group the bands by layer
and expert half so TP and EP can omit different files. The manifest records
local coverage. A placement may activate only when its complete cell set is
present. Hash the placement schema tag, index digest, mode, ordered pins and
resolved partition digest for device 0. Planning uses static topology
capacities. Paired serving supplies unlimited planning capacities and
checks actual memory at admission.

Reassemble whole tensors at page-in, keeping the kernel layout unchanged.
A page can span several reads but becomes resident only after the last
copy fence. Distinguish whole and rank-local extents even when they come
from the same checkpoint. Keep 2 MiB as the preferred read size based on
the Spark comparison in artifact-format.md.

Default import and `--shard` use the same v2 index. Offline pruning links
covered files (copying when necessary) and preserves every receipt so a peer can compare the index
digest before activation. Explicit `--tp` retains its rank-local publisher.

## D-152: M3.11 public CLI, config, HTTPS `/mcp` parity, and release surface  (2026-12-21, status: accepted — M3.11 beta)

**Decision.** Standardize the single-node `0.x-beta` public surface across
configuration, role-scoped auth, HTTPS control/MCP parity, discovery, and
distribution:

- **Role-scoped front-door auth:** `[client] api_key_file` supports
  `inference` and `admin` roles (`admin` satisfies `inference`), checked in
  constant time; empty key files fail closed. Destructive
  `DELETE /llmp/v1/models/{id}` requires an `admin` key (`403` for anonymous or
  `inference`); `/llmp/v1/memory/release` remains loopback-only.
- **Separate-process Streamable HTTP `/mcp` with proxy-injected scope:** Keep
  MCP out of `llmp-runtime` (D-005) in `llmp-mcp` (runs on a supervised
  ephemeral loopback port, or `LLMP_MCP_UPSTREAM`),
  proxied at `/mcp` on the same HTTPS listener as `/v1/*`. The proxy strips
  client-supplied `X-Llmp-Auth-Scope` and injects the verified scope. Non-destructive
  introspection/lifecycle tools and `llmp://` resources are enabled by default;
  `remove_model` is exposed only under `admin` scope. Every `/mcp` capability
  mirrors an HTTPS route on `/v1/*` or `/llmp/v1/*`, complemented by
  `/.well-known/mcp/server-card.json`, `GET /llmp/v1/skill.md`, and
  `GET /llmp/v1/client-config`.
- **Client-aware discovery without hijacking names:** `GET /v1/models` emits
  truthful `claude-local-<id>` aliases for Claude Code (never impersonating real
  Anthropic IDs, D-045) and omits non-chat models for OpenCode or when
  `X-Llmp-Models-Filter: chat` / `?filter=chat` is set.
- **TLS & Tailscale ergonomics:** Expand `local_ca` SAN/`NameConstraints` to
  cover discovered hostnames, FQDNs, local IPs, and `[tls] extra_names`, serve
  only the public CA PEM at `/.well-known/llmp-ca.pem`, and verify exact SHA-256
  fingerprints in `llmp tls ca-install`. Support both `tailscale serve` (default)
  and direct `tailscale cert` modes via `[tailscale]`.
- **Release & updates:** Ship signed Debian/Ubuntu `apt` repositories (`beta` /
  `stable` suites, `arm64` + `amd64`), relocatable `.tar.gz` archives installed
  via `scripts/install.sh` (no `sudo` or CUDA Toolkit), and `.deb`-derived
  multi-arch OCI images with `llmp-seccomp.json` (D-098) from tag-triggered
  GitHub Actions (`.github/workflows/release.yml`). Idle-only daily updates run
  from a separate `llmp-update.timer` (`service.auto_update = true` default,
  no-op in containers) so `llmp-runtime` stays unprivileged.

**Context.** M5 and M6 delivered the single-node front door, concurrency, and
retention, but users still had to hand-edit TOML, wire clients manually, and
run local builds. M3.11 turns that runtime into an installable, self-describing
single-node CLI beta without weakening D-005, D-014, D-045, D-065, or D-098.

**Consequences.**
- New config keys (`[client]` `default_model`/`aliases`/`allowed_hosts`,
  `[models.<name>].enabled`, `[tls].extra_names`, `[tailscale]`, `[service]`)
  remain additive under schema version 2.
- Live `SIGHUP` reload updates TLS certs, API keys, CORS, `allowed_hosts`,
  `default_model`, and `client.aliases` without dropping in-flight requests.
- Release automation verifies the copyleft-disabled core profile (`--modules ''`,
  D-080) on every release run.

**Reopen if.** Multi-node conductor routing (M6a) replaces single-node
`[client.aliases]` or `/llmp/v1/*` proxy semantics, or client discovery
conventions change in a way that breaks `claude-local-` or
`X-Llmp-Models-Filter`.

---

## D-151: Universal reference-spread rule for quality and agreement gates  (2026-12-19, status: accepted — owner ruling 2026-12-19)

**Decision.** Across all quality and agreement gates — not only when explicitly
flagged — thresholds are evaluated against the reference engine's own
confidence/variance window. A candidate's error is measured *beyond* the
reference's own spread across its applicable geometries (batch/chunk sizes,
precision, or kernel toggles on the same weights and inputs) and must not
exceed the predeclared threshold beyond that variance in the reference.

- **Per-target / per-row interval:** When a reference produces a measured
  interval `[ref_min, ref_max]` over its applicable geometries for each target
  or row, a candidate value inside `[ref_min, ref_max]` carries zero excess
  error; a value outside it is charged only its distance to the nearest
  endpoint (`SpreadExcess(actual, ref_min, ref_max)` in
  `tests/support/reference_spread.h`). Aggregate and maximum checks (mean
  absolute excess, max absolute excess) apply the predeclared threshold to
  that excess while keeping raw deltas recorded as diagnostics.
- **Applies across the board:** This generalizes the earlier per-gate spread
  rules (vision encoder F32/BF16 spread bounds, DSF-3's closer-to-truth rule
  in F74b, and Mistral Small 4's geometry spread in F56/F66) into one binding
  default rule. Gates never loosen their threshold `T` post hoc; they
  measure the reference's own variance from the reference alone and require
  the candidate not to exceed `T` beyond it.

**Context.** Under M6 F76a (RE-156), `ComponentRunnerExl3Gpu.Corpus256Scores40O`
missed D2's paired mean `|dNLL| <= 0.0056` threshold at `0.00578` against a
single ExLlamaV3 geometry (`flash_attn_nc`, one pass) solely because target 0
— where ExLlamaV3's own chunk/GEMV geometries span `14.044` to `14.142`
(`0.098` nats) — sat at `14.1488` (`0.0066` above ExLlamaV3 1.6.6's 1-row GEMV
result, with the other 254 targets averaging `0.00543`). Judging a candidate
against one arbitrary geometry of a non-invariant reference conflates
reference variance with candidate error.

**Consequences.**
- New reference fixtures, and existing ones when their gate is touched, carry
  per-target (or per-row) spread intervals measured from the pinned reference
  across its applicable geometries, alongside the primary reference values.
  Note that when an existing raw-calibrated threshold (such as D2's `0.0056`
  on Corpus256, where the reference interval averages ~`0.011` wide) is
  applied to excess error, effective headroom increases (40O drops from
  `0.00578` raw to `0.00107` excess); raw deltas stay recorded in test output
  as diagnostics.
- `tests/support/reference_spread.h` provides the shared excess-error helper.
- Performance qualification (D-142) is unaffected: speed gates remain
  `>= 1.000×` ABBA paired-block parity with `--equiv-bound 0.01`.

**Reopen if.** A reference becomes bit-invariant across its geometries (in which
case its interval collapses to a point and the rule reduces cleanly to exact
comparison), or a gate needs a distributional confidence interval rather than
a min–max geometry envelope.

---

## D-150: Node diagnostics and controls through the management API: status, the admission what-if, eviction explanations, priority and `M_state`  (2026-12-18, status: proposed — orchestrator for M6 slice D1 under D-064's public-surface rules; implements plan.md's M6 diagnostics item; amended 2026-12-19 by M6 W2 with D-041's warm jobs)

**Decision.** The local management listener (D-064: its Host and browser
guards, optional bearer token, JSON content type on mutations) gains five
routes under `/llmp/v1/node/`: `GET status`, `POST what-if`, `GET
evictions`, `POST priority`, `POST memory` (runtime-serving.md "Node
diagnostics" has the bodies and fields).

- **One source of truth.** The management thread never reads serving state:
  each query is a bounded mailbox entry (16) the serving driver answers
  between units or when idle, however long the unit runs (D-102: no time
  cap); only the driver's side refuses (503: the bound, a stall that fails
  its requests, a stop), and a control it has taken up is always answered
  as it ran. Node queries run on management workers of their own (at most
  16), so the listener's other routes stay answered. The what-if runs the activation's own sizing and the reclaim
  order's own gather and selection, changing nothing (no sweep, rates
  folded into a copy); there is no parallel estimator to drift from the
  policy.
- **Explanations are recorded at reclaim time** from the selection the
  order actually made (a `RunReclaim` observer), aggregated by kind and
  model with fixed row bounds, into a ring of 64 records (only reclaims
  that chose a victim): memory is bounded whatever the reclaim rate, and
  the oldest are dropped and counted.
- **Controls are runtime overrides,** lost at exit and reset by `null`:
  `priority` sets a model's `max_request_class` (D-149) and `memory` sets
  `[memory] retained_state_gib` (D-055's `M_state`, swept at once). Writing
  them back to the configuration, weight pins and per-model quotas are not
  part of this surface (features.md defers quotas).
- **Privacy (D-014):** aliases, integers, rates and the code's own reason
  texts; no prompt, output, token or state content.

**Context.** plan.md's M6 diagnostics item asks for status, the admission
what-if, eviction explanations and management controls for priorities,
residency policies and trace capture (D-147 took the last). The reclaim
order (D-055, rule 11's cost-per-byte policy) is the hardest decision to
see from outside; its own selection is the only honest explanation of it.

**Consequences.** Additive management surface (D-062). A query waits for
the driver's next boundary, so a long unit delays its answer as long as the
unit runs (a client wanting less sets its own timeout); the driver's cost is
one mutex check per loop. The what-if models one reclaim
round and the budget as it stands (runtime-serving.md lists the gaps).

**Reopen if.** Controls need to persist (then they belong in the
configuration with `llmp config`), units grow long enough that node
answers need a path that does not wait for the driver, or M4's cluster
needs node queries through the conductor.

**Amended (M6 W2, 2026-12-19): D-041's warm jobs on the same surface.**
`POST /llmp/v1/node/warm` `{"model": NAME}` submits a warm job, `GET
/llmp/v1/node/warm` lists them, `GET /llmp/v1/node/warm/{id}` reads one,
`POST .../{id}/cancel` and `.../{id}/retry` (runtime-serving.md "Warm
jobs"). They are node routes, not `/llmp/v1/jobs` (M5's durable import jobs):
a warm job is the driver's residency work, answered and stepped on its
thread, and means nothing after a restart, so it is held in memory, one per
model (re-requests are idempotent: an active job comes back as it is, an
ended one starts again under its id). The driver steps a job only while idle,
a bounded chunk at a time, so a request waits at most for the step under
way; a step reads absent weight extents through the ordinary page-in path
only into the budget's free room, never evicting (D-007), and an alias that
is not registered is refused, never downloaded.

---

## D-149: Request control on the wire: `llmp-request-class`, `llmp-max-queue-wait`, `llmp-progress` and a model's `max_request_class`  (2026-12-17, status: accepted (owner, 2026-12-17) — M6 slice B3 under D-062's extension naming; fixes the wire names D-042 left to M6's API design within D-045, D-069 and D-102)

**Decision.** Every chat-shaped route takes three optional request headers,
each sent once with a valid value (otherwise 400 `invalid_header` before any
work), and a model may cap its requests' class:

- **`llmp-request-class: interactive | background`**: the request's D-042
  class for the switching policy (D-069), winning over Claude Code's
  `x-claude-code-request-class` hint. It sets the class alone: unlike
  `auxiliary`, `background` does not imply `llmp-retain: none`.
- **`[models.NAME] max_request_class = "interactive" | "background"`**
  (default `interactive`): D-069's cap on the hint. `background` makes every
  request for the model background, including OpenAI priority requests.
- **`llmp-max-queue-wait: <seconds>`** (1 to 2,592,000): the client's own
  bound on its wait for its turn, streaming or not. A request that never
  started and has waited that long is refused: a 429 with `Retry-After` and
  `x-should-retry: true` before its head; a stream whose head went out at
  D-045's keepalive start ends with its protocol's in-stream error
  (`rate_limit_error`) and no success marker. Nothing that ran is cut
  short: a request that started (and was yielded or paused since) is never
  refused. The owner's `[client] queue_wait_seconds` stays a non-streaming
  bound; the smaller of the two applies to a non-streaming request.
- **`llmp-progress: true | false`**: a stream that asks gets SSE comment
  lines `: llmp-progress {"state":…}` at each change of its state:
  `{"state":"queued","position":N}` (its place in the node's FIFO queue,
  1 first), `{"state":"loading"}` (taken up, its model being made
  resident), `{"state":"running"}` and `{"state":"paused"}` (set aside for
  another model's turn, D-069). Not before
  the stream's head, not while its output awaits its reader (as keepalives),
  never request content (D-014). Keepalives go on unchanged. A non-streaming
  response has no slot and gets none.

**Context.** D-042 accepted priorities, maximum queue waits, cancellation
and bounded progress events; D-069 made the class an input to switching and
named the per-alias cap; D-102 removed server-imposed time limits. A
client-requested bound refuses only work that never ran, so it is no time
cap on work. Comment lines are the one slot every SSE protocol here
(Chat Completions, Responses, Messages, Gemini) defines as ignored by its
parsers, so standard clients that do not ask, or ask, keep working; named
events would break the OpenAI SDK's Chat Completions stream parser, and
Messages' `ping` and Responses' `response.in_progress` carry no state.
Cancellation needs no new wire: a client that leaves cancels its request
(queued or running) as before.

**Consequences.** Additive API (D-062). The M4.1 Part D amendment
(2026-12-25) orders fresh requests by priority, interactive, then background,
preserving FIFO within each class and held continuation slots. The highest
member class governs a cohort under priority-aware switching (D-102).
Progress events report the queue and
residency, not prefill progress or an ETA (no fabricated ETA, the API
assessment).

**Reopen if.** A standard client defines a progress or priority signal of
its own; a protocol gains a progress event; or the queue's order changes.

## D-148: Continuation release on the wire: `llmp-continuation`, `llmp-retain`, the close route and the compaction signal  (2026-12-16, status: accepted — M6 slice B2 under D-062's extension naming; fixes the wire names D-041, D-045 and retention-policy.md left to M6's API design)

**Decision.** Every chat-shaped route (Chat Completions, Messages, Responses,
Gemini, FIM) carries the release machine of retention-policy.md ("Retention,
release and expiry") as follows:

- **`llmp-continuation: <handle>`** (response header): the opaque lineage
  handle (48 lowercase hex characters: an authenticated encryption of the
  lineage under the caller's scope and a process-ephemeral key) of the
  conversation the request continues or starts. SSE gets it in the head at
  admission, JSON with its outcome (D-047). Absent when the request may
  leave no continuation (`llmp-retain`, `auxiliary`, a closed lineage's
  suppressed turn), when the backend issues none, and on a stream whose head
  went out while it still waited in the queue (D-045's keepalive start).
  It is no conversation identity or retention grant: reuse stays prefix
  matching (D-031).
- **`llmp-retain`** (request header): `final` publishes no continuation and
  releases the tip the request continued; `none` keeps nothing of its own.
  Any other value, or the header twice: 400 `invalid_header`. Absent:
  retain, except Claude Code's `auxiliary` request class, which means `none`.
- **`POST /llmp/v1/continuations/close`** with `{"handle":"…"}` (JSON only,
  so a no-preflight browser request cannot release, D-045; at most 4 KiB):
  behind `[client]` API keys like every inference route, the scope the
  caller's key. Every well-formed close answers 200 `{"status":"ok"}`,
  whether the handle is live, already closed, expired, forged, malformed or
  another scope's, so a close is no oracle; a malformed body is 400. The
  driver applies it between units (never behind queued work) and answers
  after; 503 if the runtime stops first.
- **`x-claude-code-context-compacted`** (any value but empty, `0`, `false`)
  releases the continuations of the request's `x-claude-code-session-id`
  and `x-claude-code-agent-id` affinity within the caller's scope (D-045).

Release changes eligibility, never residency (D-007): it drops retention
claims, never evicts, and leaves shared prefixes, other lineages, admitted
work and weights alone.

**Context.** D-062 sets the `llmp-` header prefix and a `/llmp/v1/` route
namespace on the front door (discovery, memory release). Headers work on
every protocol, where a body field would need each protocol's tolerance of
unknown keys. A stateless handle (B1) needs no table, bound or expiry, and
opens only in its own scope. POST with a JSON body, not `DELETE
…/{handle}`, keeps the handle out of request lines and access logs.

**Consequences.** Additive: the inference surface stays version 1;
discovery lists the route; CORS allows `Llmp-Retain` and exposes
`llmp-continuation`. Clients that send none of this behave as before. The
handle reaches clients once serving tracks its requests in the ledger: M6
R4 tracks cooperative chat turns from admission (handles issued, closes
applied); B2b tracks them from arrival, so a close covers queued turns;
B2c does the same for the serial chat path, so every chat turn does.

**Reopen if.** A named client needs the handle in the body (a stream
started while queued), or M4's conductor needs handles valid across nodes
or restarts.

---

## D-147: Trace capture through the management API, exported as Chrome JSON for Perfetto  (2026-12-15, status: accepted — orchestrator for M6 slice D2 under D-064's public-surface rules; implements features.md's trace export and architecture.md's "Observability and privacy")

**Decision.** The node records a timeline only while the local management API
(D-064) asks it to, and writes each capture as one Chrome JSON trace-event file
that Perfetto (ui.perfetto.dev, `trace_processor`) and `chrome://tracing` open.

- **Routes** (management listener, its browser guards and optional bearer
  token): `GET /llmp/v1/trace` (status: recording, events held, drops, bound,
  and the captures written with their bytes and mtimes),
  `POST /llmp/v1/trace/start` (`{}` or `{"max_bytes": N}`), `POST
  /llmp/v1/trace/stop` (writes the file, answers its name, path, size and
  counts), `GET /llmp/v1/trace/files/{name}` (a written capture's bytes, for a
  client that cannot read the runtime's state directory), `DELETE
  /llmp/v1/trace/files/{name}` (removes one; 404 if absent). One capture at a
  time (409 otherwise); no time limit (D-102): it records until stopped.
- **Bound:** the capture's event memory, `max_bytes`, by default 1/64 of the
  host memory available at start and never more than 1/4 of it (the file,
  up to about twice the events' bytes, is read whole by a fetch, which
  copies it once more, within half the memory available); past it the
  oldest events are dropped and counted (`dropped`), never blocking a lane.
  A capture holds only spans that began after it started. The stop streams
  the JSON to the file in 1 MiB pieces (never whole in memory); a filesystem
  that fills meanwhile is a 507, the capture discarded.
- **Files:** `<state>/traces/trace-<UTC time>.json` (`-2` on when that name
  is taken: a stop never overwrites a capture), the directory 0700, the file
  0600, written to `<name>.tmp`, synced and renamed (D-073); listed oldest
  first by mtime; `llmp doctor` warns of open modes there as for the
  calibration records. Only the owner removes them (the delete
  route, or the file): no retention or count cap (D-102).
- **Events:** the driver's units per model (prefill chunks and their reuse,
  checkpoint and scoring units, decode and verify steps, joined waves, swaps,
  output drains, media waits), each swap with its evict, restore, page-in and
  setup parts and byte counts, every extent's page-in and write-back (from
  when it starts moving, so a row is a transfer in flight, not a queued one;
  an eviction that only drops backing is counted in its swap or reclaim, not
  drawn), reclaim decisions with bytes by kind and their purpose, conversation-state spills and
  restores, and chat requests queued then served with token counts and status.
- **Privacy (D-014):** an event holds static names, model aliases, a reason the
  code states and integers. It has no field for prompt or output text or token
  IDs; its two short text fields keep printable ASCII only.
- **Cost:** off, each hook is one relaxed atomic load and a branch; on, a
  fixed-size record copied into the capture's ring under a mutex.
- **Format:** the JSON object form (`traceEvents`, `otherData` with `format:
  "llmp-trace"`, `version: 1`, event and drop counts), every event a complete
  (`X`) slice; overlapping events of a track are spread over extra rows,
  nested ones share their parent's row. Timestamps are the steady clock's µs.

**Context.** features.md confirmed trace export in a standard viewer format
for M6's diagnostics (2026-09-21) so no timeline UI is built early;
architecture.md keeps telemetry in bounded buffers behind the management API.
Chrome's JSON is dependency-free and Perfetto reads it; Perfetto's protobuf
format would add a dependency or a hand-written encoder for no gain at these
event rates. No tracing existed before (no NVTX, no event ring), so the
recorder is new and process-wide in `base` (every lane, the scheduler's
included, records without plumbing).

**Consequences.** The management API gains five routes (surface version
unchanged: additive). The runtime writes into its state role's `traces/`.
A capture holds aliases and timings of the owner's own work, readable by
whoever may call the management API.

**Reopen if.** Captures need to run continuously (a flight recorder) or across
nodes (M4's cluster), event rates outgrow a mutex, or the JSON's size makes
Perfetto's protobuf format worth its encoder.

---

## D-146: Share immutable state by aliasing extents, not by block tables (2026-12-15, status: proposed — M6 slice R0; load-bearing: state layout and sharing; implements the owner's 2026-12-15 direction that sharing is generic across families; amends retention-policy.md's whole-block alignment of shared-prefix entries)

**Decision.** Branches share state a contract marks immutable once written by
mapping the same physical 2 MiB extents into each branch's own virtual
region at the same offsets (CUDA VMM aliasing), not by block tables. The
state layout stays `ExtentLayout`'s. A **state block** is one 2 MiB extent
of a stage's region (state identity, stage, extent index), with a lineage
and generation that survive spill and restore, counted once (invariant 5)
with its places (where it is mapped) and holders (entries' claims,
requests' leases). It is shareable at `n` positions only when every byte of
it a tensor owns lies in committed cells of non-replayable `kPerPosition` or
`kPerBlock` items (padding no tensor owns is neither) and it intersects no
item's `CheckpointWrites(layout, n)` range; extents mixing committed cells
with uncommitted or mutable bytes stay private. A fork leases the blocks and admits
its private capacity in one catalog transaction before any mapping, maps
the shareable blocks, zeroes fresh private extents and copies only the
initialized ranges it needs; a step writes only extents its lease holds
alone (copy on write). Kernels, artifacts and `KeptLayoutId` do not change.
The block is also the spill unit (R5). The sharing grain is physical only:
lookup (the token hash chain) and reuse stay at exact token positions, and
entries need no block alignment.

**Context.** [state-block-sharing.md](state-block-sharing.md), measured on
GB10 (2026-12-15). In vLLM's FA2 and FlashInfer, a block table costs prefill
9–31% and 12–52% even with one block per sequence, and decode 0–4%. A
layout position-major across layers costs decode 4–48%. Aliasing costs
nothing in kernels: reads through an alias run at 235.5 GB/s against
235.2 before any alias existed. A fork costs 34 µs of VMM work per shared extent, about 1.8× a device
copy of the same bytes, and duplicates none of them. The alternative would
have changed about 25 kernel sources, the CPU references and the fake
backend, and requalified every attention cell under D-142.

**Consequences.** The VMM provider allows several mappings of one backing
(a count; release refused while mapped). The catalog gains state blocks with
places and holders, and its invariant passes cover them. `LiveState` gains
adopt, publish and the copy-on-write guard. Branch regions become virtual
reservations decoupled from physical capacity and from the slot count. A
fork in a dense layout copies up to tensors × 2 MiB (96 MiB for
Qwen2.5-0.5B, 128 MiB for an 8B GQA model), plus every extent holding
mutable bytes in hybrid and compressed layouts; a Qwen2.5-0.5B fork below
8,192 positions shares nothing. A
provider without multiple mappings falls back to copying, never to another
layout.

**Reopen if.** Fork latency on a large model is measured to matter end to
end (levers first: overlap, keep idle entries mapped, larger state extents
for large models). Or a block-table attention kernel of our own is measured
at ≥1.000× our contiguous kernels in prefill and decode across the families,
and the grain becomes the binding cost.

## D-145: Unauthenticated `/healthz` and `/readyz` on the chat listener, fixed bodies (2026-12-15, status: accepted — M6 slice A1; extends D-044's health queries, D-045's unauthenticated liveness routes and D-014)

**Decision.** The chat listener serves two probes, `GET`/`HEAD` only (any
other method but the shared CORS `OPTIONS` answer: 405 with `Allow: GET, HEAD`):

- `/healthz`, liveness: 200 `{"status":"ok"}` whenever the I/O thread
  answers, even while the driver is busy, stalled or hung. A process whose
  I/O loop is gone does not answer at all.
- `/readyz`, readiness: 200 `{"status":"ok"}`, or 503
  `{"status":"not_ready","reason":R}` with R the first that holds of
  `stopping` (the runtime is shutting down or its backend failed),
  `stalled` (the watchdog's unhealthy state, until the next beat) and
  `registering` (the lifecycle registry still has models in
  `kPendingRegistration`, the uncached artifacts that finish registering
  after the listeners open). Failed and unsupported models are settled and
  do not hold readiness, or a broken artifact would hold it forever.

Both answer without credentials even when `[client]` API keys are
configured, like `/`, `/api/version` and the discovery document; the Host
and Origin guards still apply. They are rendered on the I/O thread from the
listener's own state (its mutex held briefly, as for every answer) and a
lock-free pending count the registry publishes: never a wait on the driver,
nor the registry's or the catalog's lock (D-007).

**Context.** Probes (systemd units, load balancers, `llmp service update`'s
post-upgrade check, M4's conductor) commonly carry no credential, and a
probe that needs one is usually configured wrong rather than secured. The
risk of an open probe is what it reveals, so the bodies are fixed strings
drawn from a three-word vocabulary: no model names, counts, paths, prompts
or error text (D-014). The management listener's `/llmp/v1/health` keeps
the detailed, authenticated view (phase, counts). Readiness waits for
background registration because a request for a pending model is answered
503 with `retry-after` (D-045): until the library settles, not every
installed model can be served; systemd's `READY=1` still marks the earlier
point where the listeners open (architecture.md, startup step 10).

**Consequences.** A public route: listed in the discovery document's
`routes`, runtime-serving.md and the CHANGELOG. Readiness after an upgrade
(every cached index entry keyed to the old build) waits for the whole
installed library's registration pass.

**Reopen if.** A large library makes post-upgrade readiness too slow for
its users (then readiness could wait for the configured `[models]` only),
or a deployment needs authenticated probes or a detailed unauthenticated
body.

## D-144: Single-Spark beta ahead of two-Spark M4; split M3.10 text fleet from universal modalities (2026-12-09, status: accepted — owner direction 2026-12-09; amends D-087)

**Decision.** Re-sequence the milestone ladder so a usable single-Spark beta
ships ahead of two-Spark sharding (`M4`) without renumbering existing milestone
IDs:

1. **Single-Spark beta track:** `M3.8` (Qwen4) → `M3.9` (hybrid drafter +
   history-copy) → `M3.10` (narrowed to the 37-checkpoint project-validated
   text LLM & drafter fleet) → `M5` (single-node front door, importer/verifier,
   Gemini `v1beta`, FIM, read-only Ollama discovery, protocol reasoning & basic
   JSON-schema constrained output, TLS, service hardening, unmodified client
   acceptance) → `M6` (single-node multi-model concurrency lifting
   `Server::resident_` and shared-workspace limits, partial eviction, bounded
   spill/restore, switching policies, `/healthz`/`/readyz`/`/metrics`) →
   `M3.11` (single-node CLI beta release, `llmp init`/`config`/`service`/`top`,
   signed Debian/Ubuntu `apt` repository for `arm64` + `amd64`, clean-machine
   install verification).
2. **Pre-beta API pulls into `M5`:** Keep Gemini `v1beta` and FIM (`/infill`,
   `/v1/fim/completions`, `suffix` on `/v1/completions`) in `M5`; pull
   read-only Ollama discovery (`GET /api/tags`, `POST /api/show`,
   `GET /api/version`, `GET`/`HEAD /`) from `M10` into `M5` so Ollama-aware
   clients (Zed, Continue, Cline, Roo Code) auto-discover models; and pull
   baseline protocol reasoning fields/streaming and basic `response_format`
   JSON-schema / strict-tool constrained output (`xgrammar`) from `M7` into
   `M5` (leaving speculative draft-step grammar rollback, budget-aware masking,
   jump-forward forced spans, and demand-paged MoE validation in `M7`).
3. **Post-beta track:** `M4` (two-Spark fast swap) moves behind `M3.11`,
   followed by `M6a` → `M7` → `M8` → `M9`, with universal modalities, 3D
   generation, Ideogram 4.6 dev, diffusion LLMs, and the FITQ audit split from
   `M3.10` into `M9.5` (independent of the two-Spark track, required before
   `M10` GA).

**Context.** Under D-087, `M4` (two-Spark fast swap) sat ahead of `M5` and
`M6`, even though `M5` and `M6` are entirely single-node and required for real
client usage (e.g., Codex requires `M5`'s `POST /v1/responses`, multi-model
concurrent serving and `/metrics` live in `M6`, and `M3.11` was duplicating
their scope). Meanwhile, `M3.10` bundled daily-driver text LLMs with 3D
generation and long-tail modalities that do not need to gate a single-Spark
beta.

**Consequences.**
- Existing milestone IDs (`M4`, `M5`, `M6`, `M6a`, `M7`–`M10`) stay intact, so
  cross-references across `docs/` remain valid.
- `M3.11` sheds its duplicated runtime/front-door scope and becomes a clean
  CLI, `apt` packaging, and clean-machine verification milestone on top of
  `M5` + `M6`.
- Every daily-driver text LLM/drafter checkpoint from `M3.10` ships in the
  beta; non-text universal modalities and 3D generation move cleanly to `M9.5`.

**Reopen if.** Two-Spark sharding becomes urgent before the single-Spark beta
completes, or a specific `M9.5` modality is needed before beta.

---

## D-143: CPU-specific, GPU-agnostic default builds with optional narrow dev override (2026-12-04, status: accepted — owner direction 2026-12-04; amends D-011, D-032, D-082)

**Decision.** Every release and default build is **CPU-architecture-specific**
(`x86_64` or `aarch64`, explicit `-march`, never `-march=native`) and
**GPU-agnostic**: one binary per CPU architecture runs on any supported GPU
without rebuilding.

1. **Universal NVIDIA CUDA default.** On both x86-64 (`native`) and AArch64
   (`cross`, `spark-native`), CUDA builds default to embedding compressed
   (`--compress-mode size`, D-140) native SASS for all major Ampere+ CUDA 13.5
   generations (`80;86;89;90;100;120;121`, using architecture-accelerated
   `90a-real;100a-real;120a-real;121a-real` on kernel targets and
   `120a-real;121a-real` on SM120-family CUTLASS block-scaled MMA targets) plus
   forward-compatible PTX (`90-virtual`, non-`a`, since non-`a` `compute_120+`
   PTX triggers `sm_120a`-only `block_scale` MMA asm in GGML) so intermediate
   and future NVIDIA GPUs (`sm_103`, `sm_110`, `sm_122+`, `sm_130+`) JIT
   automatically via the driver. Turing (`sm_75`) is excluded from the default
   because llmpalooza's shared CUDA kernels (`decode`, `ggml`, `exl3`, `fa2`)
   require Ampere (`sm_80+`) primitives (`cp.async`, `mma.sync.m16n8k16`,
   native BF16, CUTLASS Sm80 grouped GEMM).
2. **Optional narrow dev override.** Developers may pass
   `-DLLMP_CUDA_ARCHITECTURES="86"` or `-DLLMP_CUDA_ARCHITECTURES="121"` (and
   optionally `-DLLMP_CUDA_PTX=OFF`) for fast local inner-loop compiles.
   SM120-family CUTLASS targets automatically filter the active architecture
   list and compile stubs cleanly when neither `120` nor `121` is selected.
3. **Runtime & planner support.** `CompiledFor` across kernel modules,
   `cuda_report` (`llmp doctor`), and `cuda_contract_test` recognize both
   native SASS (exact for `a`-suffixed targets, same-major `minor >= compiled`
   otherwise) and `-virtual` PTX (`device_arch >= ptx_arch`).
4. **Non-NVIDIA backends.** Future GPU backends (Intel, AMD, Apple) follow the
   same rule: CPU-specific, GPU-agnostic defaults with runtime capability
   dispatch rather than per-SKU builds.

**Context.** D-011, D-032, and D-082 originally restricted AArch64 builds to
`sm_121` SASS only (no PTX) and x86-64 builds to `sm_121` + `sm_86`. With
capability-driven runtime dispatch (owner, 2026-12-04) and `--compress-mode
size` (D-140) keeping multi-arch fatbins compact and lazy-loaded, a single
GPU-agnostic binary per CPU architecture eliminates per-GPU rebuilds and
supports Ampere through Blackwell and future GPUs out of the box.

**Consequences.** Default CUDA builds take longer on a cold cache and produce a
larger (still compressed and lazy-loaded) fatbin, offset by ccache sharing and
the `LLMP_CUDA_ARCHITECTURES` dev override. `LLMP_CUDA_DISCRETE_ARCHITECTURES`
is retained only as a fallback alias.

**Reopen if.** Fatbin size approaches toolchain/linker limits or a future CUDA
toolkit drops a legacy generation from the default list (drop the retired arch
when upgrading the toolkit pin).

## D-142: Performance qualification requires >= 1.000x parity on prefill and decode separately against the fastest reference (2026-11-23, status: accepted — owner direction 2026-11-23; supersedes D-085's 0.909x / 1.10x floor for performance qualification; quality/agreement reference-spread rule recorded in D-151)

**Decision.** For every supported model, quantization, and mode — existing and
new — performance qualification requires matching or beating (`>= 1.000×`) the
fastest applicable reference engine on **prefill and decode separately** at
equivalent quality and precision.

1. **No offsetting.** Faster prefill never offsets slower decode, faster decode
   never offsets slower prefill, faster `C4` never offsets slower `C2`, and
   faster whole-request wall time never excuses a slower phase. Keep
   whole-request wall timing as a cross-check so work pushed outside a phase
   window is still caught, never as a substitute for phase parity.
2. **Matched comparison conditions.** Compare on the same hardware and current
   OS/driver stack, same checkpoint and quantization, same activation and KV
   precision, same cache state, same prompt and output lengths, same context
   depth, and same concurrency (`C1`/`C2`/`C4` where applicable). Compare plain
   decoding and speculative decoding separately. Name the fastest applicable
   reference explicitly for each phase and workload point (for example, current
   `llama.cpp`, `ExLlamaV3`, `vLLM`, `SGLang`, `TensorFold`, or upstream
   modality reference).
3. **Statistical rigor and uncertainty.** Use repeated, interleaved runs (ABBA
   or balanced paired blocks) on an idle host (`--gpu`) and record uncertainty
   (paired block ratios, 95% confidence interval, and spread; `tools/parity_gate.py`).
   - Any reproducible loss (`< 1.000×`) is an open performance gap, however
     small.
   - Inconclusive results near `1.000×` are classified `unresolved` and must be
     rerun with sufficient repeats/blocks.
   - Declaring `parity` within measurement resolution requires a predeclared,
     justified equivalence bound (one-sided non-inferiority within that bound).
     Overlapping min–max ranges alone never establish equivalence or parity.
   - **Standard 1% parity bound (owner direction, 2026-11-26):** Predeclare
     `--equiv-bound 0.01` as the standard D-142 parity bound in
     `tools/parity_gate.py` and `tools/fast_abba.py` (with `n >= 3` paired
     blocks): a cell passes as `parity` when it is not reproducibly slower
     (`ci_high >= 1.000`) and its 95% one-sided lower bound is `>= 0.990×`
     (within 1% of the reference). Any reproducible loss (`ci_high < 1.000`)
     still fails as `slower`, and noisy runs whose one-sided lower bound dips
     below `0.990×` remain `unresolved`.
   - **Greedy batch-invariance is diagnostic-only (owner direction, 2026-11-26):**
     4-slot cross-request contamination is gated by the quality gate; per D-085
     (speed over bit-exactness at the same quality), `greedy_ok=false` in
     concurrent speed benchmarks is logged as a diagnostic and does not block
     D-142 performance qualification on Q-gated models.
4. **Separate serving approval from performance qualification.** Track
   **approved for serving** (`approvals.cc` serving admission, quality-gated
   working models) separately from **performance-qualified** (`PerformanceStatus`:
   `kUnmeasured`, `kUnresolved`, `kSlower`, `kQualified`). Keep working models
   available for serving while their performance gaps are closed; never claim
   performance qualification until every required cell passes under this rule.
5. **Engineering discipline and fast iteration.** Treat every parity gap as a
   debugging task: inspect the reference engine's source and binaries, compare
   the expensive operations and the time between them (launch gaps, graph
   capture, host overhead, workspace/layout choices), and fix the shared
   implementation (D-107). **Run targeted kernel/operator measurements for just
   the parts of the pipeline being worked on before running full end-to-end
   comparisons**, so iteration stays fast on limited exclusive measurement
   resources; run the full interleaved ABBA end-to-end comparison once the
   targeted change closes the gap. If a cost is genuinely unavoidable due to
   required llmpalooza behaviour (such as residency/catalog accounting or
   paging invariants), measure that cost in isolation and bring it to the owner
   before treating it as an exception.

**Context.** Under D-085's coarse ~10% (`0.909×`–`1.10×`) floor, 53 of 94
approved entries in `approvals.cc` landed with at least one cell `< 1.000×`
(many at `0.91–0.99×` on prefill or `C2`/`C4` decode), and 40 more were
unmeasured, stale, or non-interleaved ([audit scorecard](experiments/m35-perf-audit/scorecard.md)).
On 2026-11-23 the owner tightened performance qualification to strict
`>= 1.000×` per phase against the fastest applicable reference so no model is
called performance-qualified while leaving reproducible speed on the table.

**Consequences.**
- D-085's 10-minute operational rule, memory-as-tradeoff rule, and
  speed-before-bit-exactness rule remain in force; only its ~10% (`0.909×`/
  `1.10×`) coarse floor for performance qualification is superseded.
- `src/runtime/approvals.h` and `approvals.cc` carry `PerformanceStatus`
  alongside serving approval; `docs/model-support.md` reports Serving and
  Performance (D-142) separately; `docs/plan.md` reopens items closed under
  the old `0.909×` floor; `tools/parity_gate.py` enforces ABBA paired-block
  classification and no-offsetting verdicts.

**Reopen if.** The owner explicitly relaxes the per-phase `>= 1.000×` floor or
grants a measured, isolated exception for a specific llmpalooza invariant.

## D-141: Architecture mappings schedule layer visits; a looped transformer unrolls into one stage layer a visit over shared stored layers  (2026-11-20, status: decided by the orchestrator for slice INK-2, owner review pending; extends D-109's mapping vocabulary and D-107's one engine of shared components)

**Decision.** A mapping may declare a layer schedule (`spec::LayerSchedule`):
the source's loop keys (first looped stored layer, the stored layer past the
last, the passes) or a list of each visit's stored layer. Synthesis unrolls
it: the spec's stage has one layer per visit (Inkling 2 Mini: 24 stored
layers, layers 6-17 three times, 48 visits), each binding its stored layer's
tensors by name. Tensor patterns, slot layer sets, layer types and per-layer
values are read at the stored layer; `visit`, `pass` and their counts are
indices parameters may read, and a slot may start at a later pass. No change
to the spec or artifact schema, nor to serving: a visit is an ordinary stage
layer, so state (`StateRef`) is per visit, weights (`WeightRef` to the named
resource) are shared, and the catalog charges an extent once (invariant 5).
The importer's writer keeps a tensor several visits bind in its first visit's
layer group (two stage layers are visits of one stored layer when one's bound
tensors include the other's), so a looped expert array keeps its unique layer
group instead of being refused or demoted to the global group; head-ordering
folds permute a shared output once.

**Why.** D-109 makes architectures declarative mappings; before this the
mapping layer used one layer count for source matching and stage layers, so
a looped checkpoint's later visits read as absent from the source. The
alternatives were worse: a loop construct in the spec or graph IR (a new
control-flow form every planner, lowering and partitioner pass would need,
for a fixed count known at import), a per-family synthesizer (D-107 forbids
Inkling-only code), or duplicating tensors at import (bulk weights would
double in the artifact and in memory, against D-008's one weight set per
model). Unrolling keeps every existing mechanism: per-layer state and
rollback, taps by layer (DSpark's `target_layer_ids` 5, 23, 41 and 48 are
visit indices), and the pager's
extent identity (INK-1's step-3 check). The list form covers any other
fixed schedule (Nanbeige 4.2-style repeated blocks, llama.cpp PR #25994)
without new vocabulary.

**Consequences.** Validation refuses an inconsistent schedule (partial loop
keys, empty or out-of-range loop, no pass, more than `kMaxLayers` visits, a
list beside a loop, a stored layer no visit reads). Compiled plans and state
grow with visits (48/24 for Inkling); the partitioner must later cut loops at
stored-layer granularity (M4). A scheduled target supplies a drafter no
`llmp.target.last_layer.*` facts (stage layers are visits, not the type
pattern's layers), and a scheduled mapping may not use `kLastOfTypeBefore`
(its result is a stored layer, not the stage layer a KV-sharing component
reads). Serving's step builder bounds a stage at 1,024 layers
(`kMaxStageLayers`), below the mapping's 4,096 visits: a schedule past it
synthesizes but is refused at serving. Inter-pass data flow (Inkling's restart from the pre-loop
stream, messages from the previous pass) is the components' and the graph's,
not the schedule's.

**Reopen if** a model needs a data-dependent loop count (the
`TML-d24-varloop-research` sibling: per-run passes) or the unrolled plan size
measures as a real cost; then a loop form in the IR is reconsidered.

## D-140: GPU fat binaries are compressed with `nvcc --compress-mode size`  (2026-11-17, status: accepted, slice FatbinCompress; owner, 2026-11-17: "Smaller binaries would be good if there's no runtime impact and minimal startup impact" and "we want to keep model swaps fast"; complements D-139)

**Decision.** `LLMP_CUDA_COMPRESS_MODE` (cmake/toolchains/sdk.cmake) defaults to
`size`, so every CUDA object, product and test, embeds compressed cubins. Empty
restores nvcc's own default.

**Why.** Measured on `spark` with the `cross` package profile, ABBA, 8 runs per
arm ([experiment](experiments/m35-fbcomp/README.md)): llmp-runtime 552 → 373 MB
(−32%), build tree 3.0 → 1.8 GB; steady state on Llama 3.2 1B and Gemma 4 31B
within run spread (ratios 0.999–1.001 on Gemma); 11 physical swaps per run
among Gemma 4 31B, Qwen3.8 27B and Muse NVFP4: swap-ready median 1.510 vs
1.505 s, first use of a new family 2.39 vs 2.35 s; process start to ready
within ±0.3 s. Lazy module loading (the default) decompresses only what runs.

**Reopen if** a swap or first-use measurement regresses beyond its run spread,
a deployment needs `CUDA_MODULE_LOADING=EAGER` (TestLink measured +6% startup
there), or a newer nvcc changes the trade.

## D-139: Test and benchmark executables link without debug sections; a test-only shared library was measured and rejected  (2026-11-17, status: accepted, slice TestLink; owner, 2026-11-17: "Shrink the test binaries" and "Keep shipped as static"; applies D-060 and D-064 unchanged)

**Decision.** `LLMP_TEST_LINK_DEBUG` (`strip` by default, `compress`, `full`) sets
the debug sections of the executables under `tests/unit` and `benchmarks`:
`strip` links with `--strip-debug`, `compress` with `--compress-debug-sections=zstd`,
`full` is the previous behaviour. Symbols stay in every mode, so crash traces
symbolize; the object files keep their DWARF, so debugging a test means
relinking it with `-DLLMP_TEST_LINK_DEBUG=compress` (or `full`). Product
executables, the shipped `cross` package and every library are untouched: only
link options of test and benchmark targets change, no compile flag, so ccache
keys and objects are unchanged. D-060's static libstdc++, libgcc and CUDA
runtime and D-064's "nothing builds a shared library" stand.

**Context.** A spark-native tree was 56 GB: objects 2.6 GB, 387 test and
benchmark executables the rest, because each statically links the product
(audio_serving_gpu_test: 564 MB = 313 MB DWARF, 212 MB fat binary of 177
cubins, 28 MB code). cuBLAS is not duplicated (`lib/llmp` and `cublas/` are
hard links of one file). Measured alternatives:

- *Test-only shared library of the product code.* Rejected for now. It needs
  every product library compiled `-fPIC` (today's objects are not, so the
  spark-native product binaries would change too), loses link-time
  `--wrap` of CUDA and cuBLAS calls (the launch recorder and eight more
  tests wrap calls made inside the code the library would hold), and puts a
  second static libstdc++ and CUDA runtime in each process unless their symbols
  are exported from the library (D-060 allows only the same-artifact form).
  The owner then decided that shipped binaries stay static. Reopen as a
  test-profile-only slice if stripping is not enough: opt out the wrapping tests,
  build the product libraries `-fPIC` in test profiles only and export the C++
  and CUDA runtime from one library.
- *Merging tests into a few executables.* Rejected: 315 sources share
  non-anonymous names and fixtures (ODR), `--wrap` options and fake-versus-real
  backend link sets differ per test, and ctest names, labels and `-R` selection
  would have to be rebuilt.
- *Fat binaries.* About 40% of a binary; they change with compile flags
  (`nvcc --compress-mode`), which would also change product objects. Not done.

**Consequences.** Numbers are in the slice's hand-back (workflow-reference.md,
"Test and benchmark link size"). Reopened if a test needs DWARF routinely
(then default `compress`).

**Kernel-object pruning measured, not done (TestLink-2, 2026-11-17).** Making the
GGML kernel objects a static archive instead of an OBJECT library changes
nothing: per-test cubin counts and the 28 GB tree were identical on spark-native
(56 tests carry 177 cubins, 88 carry 1-176, 218 none; llmp-runtime's 177-cubin
list identical). Every GPU test calls `LaunchContext`, `Implementations()` or
the executor, and `implementations.cc` (table `kKernels`) and `executor.cc`
(`Plan*` calls) reference every family's launcher, so the linker keeps all of
them. Pruning needs the table and executor split into per-family registrations
that the composition root (`llmp_kernel_set`) lists in full and a test lists in
part; that touches runtime kernel registration and was not attempted.

## D-138: Stable artifact IDs name the model and quant; the content digest is the version; a re-import replaces in place (2026-11-17, status: owner direction 2026-11-17 ("Switch [to stable artifact IDs] and fold [ImportReplace] into that slice"; AGENTS.md rule 14), slice StableID; amends D-054's and D-056's identity rule and D-120; replaces slice ImportReplace's name map)

**Decision.** An artifact's or composition's ID, its store directory's name
and what configurations, tests, catalogs and peers name, is the SHA-256 of
an *identity document* built from its manifest (`artifact/identity.h`):

- an artifact: `model.architecture`, `model.container`,
  `model.expert_count`, `layout.profile` and `profile_version`,
  `importer.mapping_architecture`, `importer.options_sha256` (a drafter's
  head, a component; any import option that selects what is published) and
  `importer.variant`, and the (name, SHA-256) set of the source's weight
  files (`.safetensors`, `.gguf`, `.bin`, `.pt`, `.pth`, `.ckpt`, `.npz`,
  `.exl3`; every source entry when none is one);
- a composition: `model.architecture`, `importer.options_sha256`,
  `importer.variant` and its (role, component ID) list. Its components'
  IDs are themselves stable, so they carry the weights.

The importer's version and build, the mapping version, the transformations
(relayouts, folds), the produced files' and chunks' digests and the kept
metadata files (configs, tokenizers, templates; a composition's kept files)
are not identity. The canonical-manifest digest of D-120 (build read as
`"unknown"`) stays as the **content digest**, the artifact's version. It is
recorded in the artifact's root as `content.sha256` (64 hex and a newline,
the one file beside `manifest.json` the manifest does not list), checked
on every open, offered to callers that hold it from elsewhere
(`OpenOptions::expected_content`), printed with every replacement and
recorded in the archive catalog's import event (`artifact.content`).

A publication of an ID that exists: the same content is verified and
reused as before; other content (an earlier importer's, a damaged one) is
replaced. The new directory is built and verified in `.staging/job-*`, then
swapped with the published one in one `renameat2(RENAME_EXCHANGE)`, so the
ID never disappears and never names a partial artifact; the previous
directory moves to `.staging/replaced-<id>-<job>` and is deleted at once
unless a process holds it (a `/proc/*/fd` and `/proc/*/maps` scan), in
which case the next import's lock sweep retries. A runtime that opened the
earlier artifact keeps reading it, since shards are reopened beneath its
directory descriptor. A filesystem without the exchange falls back to
rename aside, rename in (a crash between leaves the ID absent until a
re-import, never wrong). An import A/B tags one side with
`llmp import --variant TAG`, which enters the identity, so both coexist;
the loser is deleted afterwards. ImportReplace's `replaced.json` name map,
its manifest-scanning retirement and `--keep-previous` are not adopted.
A drafter's `--target` is not part of its identity (owner-side acceptance,
2026-11-17): harmless, since the runtime re-composes the drafter against
the real target it is served with.

**Why.** With the ID equal to the content digest, every importer change
(a relayout, one more kept file) gave the same model and quant a new ID:
duplicate artifacts on disk, IDs in configurations and tests going stale,
and old-to-new chains in `tests/unit/data/v1_frozen/v1-ids.json`. The owner's
rule is one artifact per model and quant per machine. Naming the identity
makes the ID survive re-imports, and replacement by the same name needs no
map and no store-wide manifest scan.

**Integrity.** Nothing a manifest records stops being verified: the reader
still checks the canonical manifest, every listed file's size, shard
headers and documents, and deep verification still checks every payload,
chunk and kept-file digest against the manifest (D-054). The name now
binds the identity rather than every byte; `content.sha256` binds the
manifest bytes, so an in-place edit of a manifest member outside the
identity fails the open. D-054's replication sends the ID *and* the content
digest over the authenticated session and verifies the received manifest
against both before the bytes against the manifest; its archive keys on
both. A configuration naming an ID now means "this model and quant, as
last imported", which is the intent; pinning exact bytes is the content
digest's job. The in-use scan sees the caller's processes and others' only
with privilege: the runtime and imports run as one service user (D-054), so
a runtime started as another user is not protected from losing a replaced
artifact's directory.

**Consequences.** Every published artifact and composition gets a new ID
and needs `content.sha256`. Rather than re-import about 1 TB per Spark,
`llmp store reseal` (slice StableID-2) renames each provably pre-D-138
directory to its stable ID in place, from hard links, and writes the
old-to-new map that `tools/reseal-apply-map` applies to the v1 ID tables;
what it cannot prove (draft-head drafters, an unprovable mapping) is listed
for re-import (docs/artifact-format.md, "Resealing a store"). The frozen v1
table's values become the stable IDs and stay put across later re-imports.
The serving reader no longer accepts a directory named by the content
digest; only reseal's own open (`Artifact::OpenLegacy`) reads one.

**Reopen if.** Two distinct models or quants share an identity (a weight
file format outside the extension list whose metadata alone differs, or
an import option that changes output without entering `options_sha256`),
or replication needs the content digest in the directory name.

## D-137: Artifacts are self-contained; configured tokenizer and template paths are overrides (2026-11-16, status: owner direction 2026-11-16 (AGENTS.md rule 14), slice SelfArt; extends D-009, D-056 and D-118)

**Decision.** An import keeps every input serving reads, so a source
checkpoint lives only on the NAS archive (or nowhere) once its artifacts are
published. The safetensors-family reader (safetensors, MLX, EXL3) keeps, by
role and never by model, the tokenizer files and maps (`tokenizer.json`,
`tokenizer.model`, `tokenizer_config.json`, `special_tokens_map.json`,
`added_tokens.json`, and `vocab.json`/`merges.txt` without a
`tokenizer.json`), `generation_config.json`, the chat templates
(`chat_template.jinja`, `chat_template.json`) and the processor and media
configurations (`preprocessor_config.json`, `processor_config.json`,
`image_processor_config.json`, `video_preprocessor_config.json`,
`feature_extractor_config.json`); GGUF keeps its `meta/<stem>.kv.gguf` and a
composition its `meta/<role>/<name>` as before. They are ordinary kept files
(`source-metadata`, verbatim, size and digest in the manifest, covered by the
source identity), so neither the format nor its version changes; a new import
of a checkpoint carrying the added files gets a new ID. The runtime reads its
tokenizer and chat template only from the artifact and refuses an artifact
that keeps no tokenizer, naming the re-import; the `[models.<name>]` keys
`tokenizer` and `chat_template` are optional overrides that win over the kept
files, no longer a fallback into a staged checkpoint. Reference engines and
the importer still read sources: they stage on demand from the NAS, each copy
its own `spark-job --shared` job queued before the GPU job, never a step of a
`--gpu` job (owner, 2026-11-16; `tools/require-staged`).

**Why.** The library outgrows the Sparks' disks; a staged copy that serving
silently depends on can never be deleted, and a fallback hides an incomplete
import until the day the source is gone. Keeping a few kilobytes of processor
configuration now costs nothing and lets later work read processor values as
data without a re-import from the archive.

**Consequences.** Artifacts imported before this (the Qwen3.8 ModelOpt target
`02354af1…` and MLX target `9d322a6d…`, which kept no tokenizer) were
re-imported as `64c47e5e…` and `a1cfd64e…` (slice SelfArt; v1-ids.json; they record the checkpoint's own model type, which approval lookup resolves through the mapping's source dialects and `/status` reports); a configuration naming a checkpoint's tokenizer for an artifact
that keeps its own now overrides it, so gate tools stopped writing those
paths. Reviewed by the slice's adversarial review.

## D-136: The media module: FFmpeg linked dynamically as the first default-shipped optional module  (2026-11-14, status: accepted, slice MediaIn; owner direction 2026-11-13 (plan.md "MediaIn"); first application of D-080's default shipping; amends D-064's "nothing builds a shared library" and D-060's static-everything stance for this module's third-party libraries only)

**Decision.** Source-lock module `media` holds FFmpeg 9.0.2 (LGPL-2.1-or-later
libavformat, libavcodec, libswresample, libswscale and libavutil, configured
`--disable-gpl --disable-version3 --disable-nonfree --disable-everything` with
an allowlist of decoders, demuxers and parsers) and dav1d 1.5.4 (BSD-2-Clause,
static inside libavcodec, for AV1). The module is marked `"default": true`:
llmpalooza's own builds ship it (D-080), and `LLMP_MODULES=default` (the CMake
default; `prepare`'s `--modules` default and `tools/build --locked` too) names
the lock's default modules, while an empty value is the copyleft-disabled core
profile, which the reference-container build keeps. FFmpeg's libraries are
built as shared libraries and linked dynamically, shipped unmodified in
`/usr/lib/llmp` beside cuBLAS (D-076) and found through the runtime's run path:
the LGPL's replaceable-library arrangement. Llmpalooza's own code and every
other component stay static. PNG and JPEG keep stb_image and libjpeg-turbo in
every profile, because their pixels define the image identity; the core
profile refuses WebP, HEIF, AVIF, GIF, TIFF, BMP and compressed audio with a
`400` that names the format.

**Context.** Media intake needs many container and codec decoders that no
permissive library covers; FFmpeg is the maintained implementation, and its
LGPL libraries meet D-080's shipping rule when linked dynamically. A static
link would put llmpalooza's binaries under LGPL section 6's relinking
obligation; separate shared files satisfy it with the files and the source
statement alone. The GPL-headed `libavutil/aarch64/crc.S` is excluded by
patch and `--disable-arm-crc`; the audit is in licensing.md and the lock.

**Consequences.** FFmpeg's configure and make need GNU make and pkg-config
(host prerequisites). x86-64 builds have no NASM kernels. The package adds
five libraries and their notices. Reopened if the LGPL arrangement is judged
insufficient, or if a build needs a static FFmpeg.

## D-135: TF32 products as a measured, per-role numerical change (2026-11-13, status: proposed, slice G5; extends D-126; applies AGENTS.md rule 11)

**Decision.** A float product may carry `ir::ProductArithmetic::kTf32F32`:
the cuBLAS F32 compute type with `CUBLAS_COMPUTE_32F_FAST_TF32` (both
multiplicands rounded to TF32, F32 accumulation and output). It is a sealed
product contract like `kBlock32I16F32`, reached only through D-126's join:
components declare `product.tf32` sites (`NumericalChange::kTf32ProductInput`)
on roles whose products the graph computes in F32, and an evidence record
grants a device,
component kinds, roles, weight shapes and an owner/row domain. The planner's
`tf32_product` pattern reseals a qualified product only where the float
product group's cuBLAS route claims it, today for F32 weights only (the
launcher also honours F16/BF16 weights under F32 accumulation, but
`float_route.cc`'s MMVF mirror is not refreshed for b12318); MMVF (1–3
columns), exact (row-invariant) steps and steps of several one-row owners
keep exact F32.
The cuBLAS handle stays default math (G1): TF32 is asked per call, never
globally, and every other launcher refuses a TF32 product. A role is
granted only when its TF32 product is within the exact-F32 forward's own
chunk-to-chunk spread on mean |ΔNLL|, NLL and late-context NLL, alone and
with the model's other granted roles, at a prefill chunk and at 16-row
steps, and when, on the tested axis, the products' real-activation TF32
error stays within its rounding bound (router selections within 0.1% of
float64's) and the TF32 forward is no further than the exact one from an
independent exact-F32 reference (llama.cpp with TF32 off) beyond that
reference's own geometry spread.

**Granted (GB10, 2026-11-13).** The Qwen3.8 Flash Next GGUF's F32 products:
`attention.gdn` alpha/beta (2,560 x 48), `hc.combine` inject (10,240 x 4) and
the `ffn.moe` router (2,560 x 512), F32 weights, 4,096 rows an owner over
four owners. DeepSeek V4 Flash's (router BF16 4,096 x 256 under F32 sums,
`hc.mix` fn 16,384 x 24, `attention.mqa` idx_proj 4,096 x 64) failed and stay
exact F32 ([report](experiments/m35-g5-tf32/README.md)).

**Context.** G1 made every F32 product exact, which cost 2.0–4.2% of prefill
(G1c); the HC inject products' cuBLAS F32 kernels are most of it. plan.md's
G5 text excluded routers and gates from testing; this slice measured them
under the same rule instead, since DeepSeek's only `PREC_F32` product is its
router and the Qwen3.8 roles are all router- or gate-like. The shape scope
keeps the grant from reaching gpt-oss's F32 router (2,880 x 128), where G1
found TF32 harmful.

**Consequences.** A new checkpoint whose same role has another shape, or
another device, gets exact F32 until measured. The Qwen3.8 GGUF's frozen
pins moved and were re-recorded after the quality measure passed.

**Reopen if.** A tighter truth than the engine's own chunk spread shows a
granted role's TF32 harmful, or a measured gain needs TF32 on a role that
failed here.

## D-134: Attention sums P·V in F32: the tensor-core kernels' F32 accumulators, retuned to keep their speed (2026-11-13, status: proposed by slices G4/G4b; the orchestrator ruled F32 lands only with G4b's speed recovery (2026-11-12); applies op.h's `Accumulate::kF32` and AGENTS.md rule 11)

**Context.** Every IR attention node asks for `Accumulate::kF32`, which op.h
defines as "sum in F32 or wider". GGML's tensor-core flash attention (every
Turing-class MMA kernel through `fattn-mma-f16.cuh`, and llmp's copies)
accumulated and rescaled P·V in F16 (RE-068), as upstream still does at
b12318. G4 measured both arms
([report](experiments/m35-g4-fa-accumulation/README.md)):
- **Against FP64:** F16's error grows with context, to 1.4e-2 relative RMS
  error at 262K cells, and 0.42 when values add up across cells.
- **Against the F32 forward's own chunk spread:** from 64K on, F16 fails for
  gpt-oss-120b, Gemma 4 E2B and Gemma 4 26B-A4B.

An untuned F32 path cost up to 12% of E2B's 32K prefill. On the GB10, F32
accumulation runs at the tensor cores' F16 rate (1.008×), so the cost was
register pressure, not throughput.

**Decision.**
- `kF32` keeps its meaning, and GGML patch 0022 implements it:
  - float VKQ tiles, F32 rescales, and a combine that keeps each warp's
    partial sums in F32 (its buffer sized by one helper,
    `llmp_fattn_mma_combine_bytes()`, at all four launch sites);
  - thin 8-column tiles for head sizes of 256 and up;
  - at D512 with 8 columns, the column's warps split DV (one shared running
    maximum, P published through shared memory).
- The default is F32 everywhere. No length- or shape-chosen F16 remains, and
  no per-alias F16 mode exists until one is asked for. If one were added, it
  would be off by default (rule 11).
- `LLMP_FATTN_VKQ_F32=0` rebuilds upstream's F16 accumulators, as a build
  diagnostic only.
- **No F16 rounding remains** between the P·V accumulators and the output
  on Turing-class GPUs: Q, K, V and P stay F16 MMA operands (the
  F16-operand floor), everything summed after them is F32. The F16
  combine's overflow bound (|Σ p·v| above 65,504 under nearly flat
  attention over very long rows) no longer applies there.

**Cost and coverage, as measured** (final tree, with the F32 combine, on
main c451c2bd; GGML b12318, CUDA 13.5; 32K; arms f16/f32/f32/f16 against
main's reference build; bound 10%):
- prefill: Llama 3.2 1B −0.1%, gpt-oss-120b −0.3%, Gemma 4 E2B −3.0%,
  DeepSeek V4 Flash −1.6%, Qwen3.8 Flash Next NVFP4 +0.1%, Gemma 4 26B-A4B
  −1.4%, Gemma 4 31B −2.2%, Gemma 3 4B +2.1%;
- plain decode (slope): within ±1% for all eight.

**Quality.**
- F16 fails against F32 at long context for gpt-oss, E2B and 26B-A4B.
- Kernel level, final tree: every shape tested within twice the F16-operand
  floor against FP64.
- Operator level at Gemma 4 31B's verify and decode shapes (synthetic
  N(0,1) data; real Q/K magnitudes not measured): the final tree is closer
  to FP64 than main in all 36 cells on relative RMS error and in 35 on the
  worst element. The one miss, D256 `mma_gqa2` verify below the window on
  sharp data with a partial last tile, is +4.5% on the worst element
  (2.82e-3 against 2.70e-3) with a better RMS error. Its pre-registered
  fallback (drop the F32 combine for the F16 head/remainder form) was
  overridden by the orchestrator, because that form is worse on every
  measure (6 worst-element misses, up to +37%); the override was written
  after the run (prereg-verify amendment 5).
- The moved frozen pins (Gemma 2/3/26/31, DeepSeek UD, IQ2_XXS and DSpark,
  Qwen3.8 GGUF, Qwen2 EXL3, the Gemma assistants) pass against llama.cpp
  or ExLlamaV3 on the final tree before being re-recorded.
- `VerifyEquivalenceGpu`'s gemma31 `below_window` bound was an agreement
  with llama.cpp's F16 arithmetic (zero reference spread). It is now in
  quality form: verify against decode within 1.25 × the F32 logit truth's
  own chunk-size spread (mean |ΔNLL| 0.304, bounds-v5.json), set after the
  pre-registered logit rule failed for lack of discriminating power.
- Two agreement-style checks against llama.cpp failed under the F32
  combine and passed on main. They were ruled on 2026-11-13 (prereg-verify
  amendments 6-8, written after the failures).
  - `VerifyEquivalenceGpu`'s two- against four-row largest |logit
    difference| is now a diagnostic; its mean KL stays asserted and halves.
  - `DecisionServingGpu`'s Clef Q4_K_M case 1 was traced at operator level.
    Clef's attention calls (D256, GQA 6, 169-440 rows, solo and joined, both
    orders) are bit-identical batched and solo. 0022 is 1.3-9.1× closer to
    FP64 than main there, at the F16-operand floor.
  - Re-gated on an F32-attention llama.cpp truth over the same Q4_K_M
    weights, case 1 is still farther from that truth than main: worst 0.0220
    against 0.0153 over the test's compositions; solo 0.0144 against 0.0102.
- That one case failed the pre-registered rule. It is an exception
  accepted by the orchestrator, not the owner (2026-11-13), at 0.0150 from
  llama.cpp batched (measured 0.01496, alone bound 0.0141). The reasons:
  - on Clef's exact attention calls, 0022 is at the F16-operand floor and
    main is 1.3-9.1× farther from FP64, with batched equal to solo;
  - T computes at about F16-operand precision, so it cannot rank the two;
  - both engines swing about 0.01 on case 1 across compositions.

  See the report, section 11.

Not measured:
- other head sizes' model-level speed (D80–D192, MLA's D576);
- Turing hardware (sm_75 builds the configuration; the host thins tiles on
  every architecture, which upstream needs fixed before a handoff,
  docs/upstream/ggml.md);
- the 1M DeepSeek profile.

## D-133: Act-order affine weights as `permuted_split`, permuted once at import (2026-11-12, status: proposed, slice F11b; extends D-108 and D-113; applies AGENTS.md rule 11)

**Decision.** A GPTQ (`desc_act: true`) or compressed-tensors (`actorder:
group`) weight whose `g_idx` is not static group order is stored in a new
layout of the affine encoding, `format::Layout::kPermutedSplit`
(`permuted_split`): `split`'s codes, scales and zero points (or biases) with
the K axis sorted stably by group, so every group's inputs are contiguous and
the scales and zero points keep their static shape, plus a fourth part,
`input_order` (K little-endian U32 a matrix, entry i the source input column
stored at position i). The importer chooses it from the `g_idx` it reads and
the encoding, never the architecture: it accepts a `g_idx` whose groups each
hold exactly `group` columns and refuses any other non-static one
(`quantization`). The `g_idx` is authoritative, as GPTQModel and transformers
apply it: a non-static `g_idx` under `desc_act: false` is applied and permuted
the same way, not refused (owner, 2026-11-12). The codes
route stores each row's codes in that order; the `input_order` part is
routed from the `g_idx` bytes and refused (`io`) if they no longer give the
order the codes were stored in. Bulk weights keep their size; the order adds
4 bytes an input column.

**Context.** Act-order quantizes columns in activation order and records each
column's group in `g_idx`. Reading such codes as `split` (group k / group)
silently mixes every group's scale; expanding scales to one per column widens
them by the group size. Sorting the columns once at import keeps every
decoder's group arithmetic and moves the permutation to the input side, where
a product reads input order[i] against stored column i (the arrangement
GPTQ's act-order kernels, such as ExLlama's and Marlin's, use; current vLLM
refuses `desc_act` checkpoints instead).

**Consequences.** An additive layout and part in experimental artifact v1;
existing formats and identities are unchanged, older readers refuse the
unknown layout. The CPU reference decodes it (each stored value placed at its
source column; an order that is not a permutation is refused). Import and
CPU decoding are checked bit-equal against GPTQModel on both archived
act-order checkpoints
([evidence](experiments/m35-f11b-actorder-decode/README.md)).

*Amended 2026-11-12/13 (slice F11b-2): products gather the input once per
call.* An act-order product gathers its input by the weight's input order
into the call's scratch (once per call; a GLU's gate and up each by their
own order; an expert product each routed pair by its expert's order), an
entry past K reading 0, then runs `affine.split`'s unchanged kernel over the
same stored bytes. The row gather writes stored value i at column
`input_order[i]` itself. There is no IR gather: a part of a weight is no IR
tensor, a view cannot re-type a parted weight as `split`, and the planner
cannot see order bytes, so an IR gather would need a weight-reference part
selector, a mandatory planner pass and an import-recorded order digest.
Reading the order inside the product kernels was measured first and
rejected: every block re-gathered the input, 1.4x to 14.6x `affine.split`'s
time ([timing](experiments/m35-f11b2-permuted-products/README.md)). Fusion
needs no order rule (each weight gathers by its own order). On the GB10 the
gather plus split product is within 10% of `affine.split` in 10 of 14
measured cells, and on the RTX 3080 Ti in 12 of 14. The misses are accepted
as a measured exception (orchestrator, 2026-11-12). On the GB10: v_proj at
512 rows 1.32x, a synthetic 64-expert shape 1.20x and 1.11x, the gate/up GLU
at 4 rows 1.10x. On the RTX 3080 Ti: v_proj at 512 rows 1.11x, the 64-expert
shape at 512 1.14x. They arise because
the gather is an extra rows x K pass, which matters only where the input
outweighs the weights. The deciding gate is F11's end-to-end serving
comparison against vLLM. Removing the pass is F11b-3: fold `down_proj`'s
order into gate/up's output rows at import, and share one gather per order
per step.

**Reopen if.** An act-order checkpoint's groups are not whole groups of the
group size, or a fused (stacked) weight's matrices need different orders.

## D-132: Builds compile through a pinned, host-wide, path-independent compiler cache (2026-11-12, status: proposed, slice tools3a; owner request 2026-11-12 to cut build cycle time)

**Decision.** The SDK carries ccache (4.14.3, the static musl release,
minisign-verified; `toolchains/`), and every preset's C, C++ and CUDA
compiles run through it by default (`LLMP_COMPILER_CACHE`, `OFF` or
`CCACHE_DISABLE=1` to skip). One cache per host outside every tree
(`<cache root>/ccache`, 20 GB, LRU). A hit must equal a cold compile of
the same sources in that tree, except for NVCC's path-derived internal-name
uniquifier: the key covers the
compilers' bytes and the SDK identity; inherited `CCACHE_*` settings and
configuration files are ignored, and a compile runs uncached while
`NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS` or `CCC_OVERRIDE_OPTIONS` is set
(ccache does not hash them; of the environment it hashes only the
include-path variables and the locale); ccache's base_dir is the tree's root and
debug information names the build directory `.`
(`-fdebug-compilation-dir=.`), so objects carry no tree path and trees of
the same sources share entries; NVCC's host-compiler script lives at a
content-addressed host path. Gates' old arms are reference builds kept
once per host by commit (`tools/refbuild`). Its retention keeps the three
most recently used entries and anything used within 14 days, then caps the
store at 150 GB, least recently used first (accepted by the orchestrator,
2026-11-12).

**Context.** Fresh builds took 6–10 minutes on a Spark and ran many times
per slice (new worktrees, old arms, quality bases). Measured on `spark-b`:
[tools3a-build-cache](experiments/tools3a-build-cache/README.md).

**Consequences.** Debug information is relative to `build/<preset>`
(debuggers resolve sources from there). A CUDA object from another tree's
compile keeps that tree's `_INTERNAL_<path hash>` symbol names (in cubins,
registration strings and symbol tables); its code is identical and its
names stay consistent and unique per file. NVCC's temporary file names in
host debug strings differ between any two compiles anyway. A build's receipt, version derivation and `--locked` checks
are unchanged.

**Reopen if** a hit is ever found to differ from a cold compile beyond
those names, or ccache cannot follow a toolchain change.

## D-131: CUDA Toolkit 13.5.0 and cuBLAS 13.10.0.20; the R580 driver floor holds  (2026-11-12, status: accepted under D-121 for plan item D5; amends D-032's and D-076's version pins)

**Decision.** The SDK pins CUDA Toolkit 13.5.0: NVCC, CRT, libNVVM,
libnvptxcompiler, cudart and the driver link stub at `13.5.37-1`, CCCL 3.5.0
(package `cccl-13-5` `13.3.5.0.6-1`), and cuBLAS/cuBLASLt `13.10.0.20-1`
(`libcublas-13-5`, `libcublas-dev-13-5`), the newest 13.5 packages in
NVIDIA's Ubuntu 24.04 repository for x86_64 and sbsa on 2026-11-12. They
replace Toolkit 13.4.2 (NVCC 13.4.92), CCCL 3.4.3 and cuBLAS 13.8.0.4. The
package's driver floor stays `libcuda.so.1 (>= 580)`
(`tools/llmp_package.py` `CUDA_DRIVER_FLOOR`).

**Provenance.** Both architectures' `InRelease` (dated 2026-11-11) verify
with `gpgv` against NVIDIA's CUDA repository key
`EB693B3035CD5710E231E123A4B469963BF863CC`; every package's SHA-256 and size
come from the `Packages.gz` that `InRelease` signs
(`toolchains/artifacts.lock.json` `sources.nvidia`). NVIDIA's CUDA 13.5
release notes list the same component versions (NVCC and cudart 13.5.37,
cuBLAS 13.10.0.20, CCCL/Thrust/CUB/libcu++ 3.5.0). The EULA in
`cuda-cudart-dev-13-5` keeps its 2026-01-26 date but its text changes: the
preamble says "NVIDIA CUDA toolkit", section 1.5's liability clause adds a
"(B)", and Attachment B adds an SQLite notice for the `ctadvisor` tool (not
in the SDK) and the LLVM Apache-2.0 text. The redistribution terms and the
extracted notices' anchors are unaffected. The new
`cuda-culibos-dev-13-5` dependency of `cuda-cudart-dev-13-5` holds only
`libculibos.a`, which nothing links, so the SDK leaves it out.

**Driver floor.** The release notes' minor-version compatibility table keeps
`>= 580` for every CUDA 13.x toolkit (13.5's own branch is R620, and the
toolkit no longer bundles a driver). On the Sparks (580.178.04, CUDA 13.0
driver API) and the workstation (595.99.02) the 13.5 builds run their GPU
tests under minor-version compatibility: the evidence is below. NVCC 13.5
still targets `sm_86` and `sm_121`, and its supported host compilers include
Clang 22 on x86_64 and arm64-sbsa.

**Evidence.** [D5's report](experiments/m35-d5-cuda135/README.md):
`doctor --deep` passes on a Spark and the workstation; the Spark's shared
set (toolchain contracts included) and `-L 'models|timing'` set and the
workstation's `native --gpu` pass, apart from compiler-specific records: five
ExLlamaV3 GEMM kernels' register counts and the Qwen2.5 EXL3 lifecycle pins,
which were re-recorded only after the independent same-format ExLlamaV3
quality controls passed. D-085's coarse speed check against the 13.4 build
passes on the four Gemma rows, DeepSeek V4 and Qwen3.8 NVFP4 (worst +2.4%,
Qwen3.8 C1 prefill), and on Qwen-Image at 1,024² after the pinned cuBLASLt
products' version check moved from cuBLAS 13.8's number to the build's
`CUBLAS_VERSION`.

**Reopen if.** A kernel needs a feature or PTX/JIT path that minor-version
compatibility does not cover on R580, NVIDIA raises the 13.x floor, or a
newer 13.x or cuBLAS release lands (D-121: pins track the latest release).

## D-130: FP4 weights' products take 8-bit activations by default (MXFP8 for MXFP4 weights, Q8_1 for NVFP4); FP4 activations are a per-alias opt-in (2026-11-06, status: the Q8_1 default accepted by the owner 2026-11-06; MXFP8 for MXFP4 weights accepted under the owner's G6 direction, 2026-11-06 ("Turn it on and follow up to regain speed"), slice G6a; the drafter clause accepted by the owner 2026-11-06 ("Keep drafter FP4"); slice G2; applies AGENTS.md rule 11)

**Decision.** Products of FP4 weights (MXFP4 and NVFP4 in GGML block
layouts) that GGML's tile kernel runs pack their activations to Q8_1, as
for every other block-quantized weight. Packing them to FP4, which uses
Blackwell's native W4A4 instructions, is a lossy mode that an alias selects
with `[models.NAME] fp4_activation_encoding = "fp4"`. It is off by
default, never calibrated, and no mapping may set it. It reaches the plan
as the policy's `product fp4_activations`, and the lowering then puts an
explicit `GGML_PREC_Q4` source request on those products. Under
`GGML_LLMP`, patch 0001 makes GGML's `ggml_cuda_mmq_get_prec_src1` take
FP4 only on that explicit request. An undefined request keeps Q8_1. The
choice is set only where it acts (a stage with FP4 weights on a device with
FP4 tensor cores), so elsewhere it is a no-op that leaves plan identity
alone, and the settings report says so.

**Amendment (G6a, 2026-11-06; adopted by the slice's pre-registered rule
under the owner's G6 direction, "Turn it on and follow up to regain
speed"; reviewed).** Products of MXFP4 weights pack their
activations to MXFP8 (E4M3, one E8M0 scale per 32) for sm_120/121's
E2M1 × E4M3 block-scaled MMA by default, in place of Q8_1. The lowering
puts an explicit `GGML_PREC_F8` request on them when the plan's
`product mxfp8_activations` is set; the runtime's settings set it on
target stages with MXFP4 weights while the key is unset (value `"mxfp8"`),
and no mapping may. NVFP4 weights keep Q8_1: the atom takes no E4M3 scales
per 16. `"q8_1"` restores Q8_1 for every stage, and the drafter clause
below is unchanged. Basis: on gpt-oss-120b GGUF at chunk 4,096 MXFP8
scores 0.2096 against the own-weights truth (Q8_1 0.2069, bound 0.250)
and passes the llama.cpp depth gate (0.481), with +3.1% prefill at 8K and
32K. DeepSeek V4 0731's passage improves (2.78305 against 2.78754 nats)
([report](experiments/m35-g6a-mxfp8-mma/README.md)).

**Drafter clause (proposed by the orchestrator; accepted by the owner
2026-11-06: "Keep drafter FP4").** While the alias
leaves the key unset, drafter stages keep FP4 packing: verification decides
every token, so a drafter's numerics change only acceptance and speed. An
explicit `"q8_1"` turns it off for the drafter too, so the alias's setting
governs every stage. The precedent, Qwen3.8's MTP block on the W4A4
grouped GEMM (engine-components.md), measured a different kernel on a
different model. For DSpark on MMQ, G2c measured the drafter's FP4 against
Q8_1 with the target on Q8_1 (DeepSeek V4 0731, speculative waves, four
runs a cell; [m35-g2](experiments/m35-g2-activation-precision/README.md#deepseek-v4-and-dspark-g2c)):
the same acceptance at C1 (0.651) and decode within noise (−0.9%); at C4
acceptance 0.622 against 0.617 and decode 66.80 against 65.58 tok/s
(+1.9%). The quality run's two greedy replies were bit-equal. The
exception buys about 2% of C4 decode.

**Why.** Upstream's default on Blackwell is FP4 activations
(`mmq.cu:193-207` at the v0.6.0 pin), and llmpalooza had copied it. For a
weight-only FP4 checkpoint such as gpt-oss's MXFP4, whose reference
activations are BF16, that rounding is a quality-for-speed trade. It was
on by default and recorded nowhere. Rule 11 says such a trade is a
per-alias mode, off by default.

Models whose behaviour changes: gpt-oss-120b GGUF (MXFP4 experts) and
DeepSeek V4 Flash 0731 UD-Q2_K_XL, whose `blk.26` and `blk.42`
`ffn_down_exps` are MXFP4 (prefill, and DSpark verify steps of 9 rows or
more). For DeepSeek V4 the scored passage improves with Q8_1 (2.78754
against 2.78936 nats over 966 targets), the FixedPrompt test against
llama.cpp passes, and its moved frozen pins were re-recorded on that
evidence. Prefill changes by 0.2% (two layers of 43) and C4 speculative
decode is 5.1% faster than with FP4 activations
([G2c](experiments/m35-g2-activation-precision/README.md#deepseek-v4-and-dspark-g2c)).

Measured on gpt-oss-120b GGUF against the GGUF-weights exact forward
([m35-g2](experiments/m35-g2-activation-precision/README.md); final tree,
main `f7e3f5d4` with G1's F32 products):
- **Quality.** At the production chunk of 4,096, native's mean |ΔNLL| is
  0.388 with FP4 activations, failing the 0.250 bound, and 0.207 with
  Q8_1, passing. G2's first measurement (TF32 router) gave 0.365–0.465
  against 0.197–0.224 at 512–4,096 rows. llama.cpp scores 0.483 with FP4
  and 0.350 with Q8_1.
- **Speed.** Prefill is 19.3% slower at 8K and 18.0% slower at 32K.
  Decode changes by 1% or less, since the vector kernels already pack
  Q8_1. Prefill is still 43–44% faster than llama.cpp's FP4 default.

**Owner decision (2026-11-06):** the prefill loss was past the
pre-registered 10% stop, so the trade went to the owner, who decided
verbatim: "On 8-bit activations, I agree. Turn it on and follow up to
regain speed." Q8_1 is the default; the prefill speed is owed to follow-up
G6 (plan.md, M3.5).

Checkpoint-declared W4A4 is the checkpoint's own arithmetic and is
unaffected: ModelOpt NVFP4 with `input_scale` runs on the W4A4 grouped
GEMM (Qwen3.8 Flash Next). So are llmpalooza's own FP4 kernels, and so are
the vector kernels, which always pack Q8_1.

*Amended 2026-11-16 (F7c).* "Checkpoint-declared" is per linear: the
weight format's `fp4_inputs` records a ModelOpt `<name>.input_scale` (or
stacked `<m>.<p>_input_scale`) beside an NVFP4 weight, and only such
weights take FP4 activations. Declared dense matrices now run the W4A4
GEMM `llmp.nvfp4.gemm.cutlass` from 5 rows, and the grouped GEMM takes
input-scaled routing and an ungated shared expert. Neither uses the
checkpoint's static `input_scale`: activations are quantized with a dynamic
per-row scale (row amax / (6 · 448)), so this is the checkpoint's declared
W4A4 arithmetic class, not its exact calibration, and each declared model
is qualified by truth before it is served (Scout passes: native 0.18/0.20
mean |dNLL| against vLLM's 0.28-0.30). The other declared checkpoints are
listed as changed, not re-gated, in model-support.md.

**Reopen if.** A measured FP4-activation cost lies within the truth's own
variance for a model, or the owner accepts the speed for the quality.

---


**Amendment (FP8P, 2026-11-18; proposed by the slice under rule 11's
checkpoint-declared carve-out; accepted by the owner 2026-11-18, "make
it the default like you suggested").** An `fp8_scaled`
weight whose checkpoint declares dynamic FP8 activations (HF
FineGrainedFP8's `activation_scheme: "dynamic"`, or none, recorded at import
as the format's `fp8_inputs`) takes, at 32 or more rows on sm_121a, its
input quantized per row and 128-value group to E4M3 (W8A8, the
checkpoint's own arithmetic, as vLLM and transformers run it) and CUTLASS's
blockwise FP8 GEMM; decode rows and other devices keep W8A16. Basis
(Qwen3.8-27B-FP8, [m35-fp8p](experiments/m35-fp8p/README.md)): within
vLLM's self-variance bounds on both phases, and closer to the BF16 truth
than vLLM (depth mean |dNLL| 0.0734 against 0.0754, hard 11 against 17),
but farther than the previous W8A16 path (0.0586, hard 5); 8K prefill 4.8x.
The opt-out exists: `[models.NAME] fp8_activation_encoding = "bf16"` keeps
W8A16 (`"fp8"` or unset is the declared default); the runtime sets
`product declared_fp8_inputs` from the artifact only where it acts (a GB10,
an artifact with declared FP8 activations, an alias not at `"bf16"`), no
mapping may set it, and the settings report says "no effect" elsewhere
([runtime-serving.md](runtime-serving.md)).

**Amendment (NV4P, 2026-11-19; proposed by the slice; accepted by the owner
2026-11-20: "Yes, allow fp8 checkpoints to quantize inputs dynamically").** A ModelOpt per-tensor FP8 module (`quant_algo` FP8 with a static
per-tensor `input_scale`, as in NVIDIA's `MIXED_PRECISION` NVFP4 checkpoints,
e.g. Qwen3.8-27B NVFP4's attention and GDN linears) declares FP8 activations
at import (`fp8_inputs`) and takes the same W8A8 path as the FineGrainedFP8
amendment above: at 32 or more rows on sm_121a, its input quantized to E4M3
per row and 128-value group by the dynamic scheme (finer than the checkpoint's
one static `input_scale`, and not that scale), CUTLASS's blockwise FP8 GEMM
over the per-tensor weight scale read as a 128 x 128 grid; decode rows and
other devices keep W8A16. The checkpoint's calibrated static scale is therefore not
applied to the activations: the arithmetic is the FP8P one, not ModelOpt's
calibrated per-tensor one; the owner accepted that (2026-11-20). Basis (Qwen3.8-27B NVFP4
against vLLM v0.33.0 with F17's bounds, [m35-nv4p](experiments/m35-nv4p/README.md)):
short PPL +0.175% (bound 2.0), mean |dNLL| 0.1665 (0.200), hard mismatches 35
(84); depth PPL -0.253%, mean |dNLL| 0.1941 (0.253), hard 415 (1,194); the
BF16 truth re-gate was not needed. 8K prefill 2.08x main (0.536 of vLLM,
from 0.254), decode unchanged; measured on Qwen3.8-27B NVFP4 only (Llama 3.3 70B's
logits are unchanged). Muse Glimmer 30B NVFP4 (also ModelOpt MIXED_PRECISION) took it on
re-import, gated 2026-11-20 (plan NV4P-GLIM, [m35-nv4p-glim](experiments/m35-nv4p-glim/README.md)):
vLLM short bounds pass (hard 0, mean |dNLL| 0.059-0.064 of 0.070, PPL within 0.27%), 8K prefill
1.30x, decode cells within range on both Sparks. The opt-out is the one above:
`fp8_activation_encoding = "bf16"` keeps W8A16.

## D-129: A vision LLM is one served model: `encoder` beside `drafter` (2026-11-04, status: decided by the orchestrator for slice P3a, owner review pending; extends D-089 and D-107)

**Decision.** A `[models.<name>]` entry with an `artifact` may name its
vision encoder's component artifact with `encoder = "<64 hex digits>"`
(an mmproj imported by the `clip` mapping: one encoder stage of shared
components). Serving composes the two as one model, as a drafter is
composed with its target: the Llm and a typed encoder stage (a
`StagedExecution`, the composite runner's typed half) on the same stream,
one adapter with `llm() == true`, paged, reclaimed, fenced and swapped as
one model. A chat request's images are decoded and fitted on the host
(`chat/image_decode.h`, `chat/image_preprocess.h`, the stage's
`image.input` contract), encoded by the typed stage, and injected into the
prompt (`Llm::Branch::BeginMediaPrompt`); the model then reports
`ModelInfo::vision`. A media prompt's prefill chunk is raised for that
request to hold its widest bidirectional span whole, rather than refused.

**Why.** The encoder belongs to one model's lifecycle (its weights are
paged and evicted with the LLM's, its rows feed one prompt), so serving it
as a second model would swap between them on every image request; a
composition file per LLM and encoder pair would duplicate what the
drafter binding already expresses.

**Status.** Served (slice P3a-2, 2026-11-04): `VisionLlm`
(`runtime/engine_vision.h`), the Llm's one subclass, with the composite
runner's typed half as its encoder. The text around an image's rows is
the encoder stage's stored data (`image.input`'s `media_begin` and
`media_end`), so the encoder artifact was re-imported. A vision model
that also names a drafter is refused at startup (media prompts run
without one). Configuration surface: a minor version bump (D-062).

**Amended (slice AUDIO-3, 2026-11-21).** `encoder` may be an array of
encoder IDs (at most four, none repeated, each serving this model alone),
one model taking each one's media kind: Gemma 4 E4B's image and audio
towers from one mmproj. `ModelEntry::encoders` is the list; `VisionLlm`
holds one typed half per encoder on the same stream, each kind at most
once (two encoders of one kind, or bidirectional encoders that disagree on
the LLM layers their rows attend on, are refused at setup). A request's
parts of both kinds render in prompt order, each in its own wrap, and a
part of a kind the model has no encoder for is a `400`. A single encoder
is configured, built and served as before.

---

## D-128: Real model execution, reference qualification, and no claim downgrading (2026-11-03, status: proposed; reinforces D-028, D-085, D-107 and D-121)

**Decision.**
1. **Shared IR and component execution across all pipelines.** Every pipeline
   (LLM, drafter, embedding, decision, multimodal encoder, speech,
   transcription, image, video) executes over llmpalooza's shared IR and
   components from declarative mappings (D-107), never per-family scalar CPU
   loops in production (`llmp_model`) and never synthetic or surrogate output
   (such as `tanh` of language-model logits as PCM audio or MP4 `mdat` bytes,
   modulo-indexed logits as decision scores, EOS tokens in place of media
   encoder embeddings, or generic MLP stand-ins and invented tensor names in
   place of real checkpoint architectures).
2. **Make the code meet the claims rather than downgrading the claims.** When an
   implemented path falls short of the architecture or specification, build the
   real model execution and verification rather than weakening the requirement
   or test bounds. Any route, component, mapping, or feature not yet wired to
   real model execution refuses honestly (`400` / `Rule::kUnsupported`).
3. **Reference qualification gate.** Every `[x]` plan item and every
   "served/qualified" row in `docs/model-support.md` requires an executed
   numerical comparison against an independent reference (`llama.cpp`, HF /
   PyTorch, upstream decoder) on real weights, or a recorded speed measurement
   against the named comparator (D-085), as the claim requires. Same-author
   FP64 formulas on synthetic fixtures or header/config parsing test internal
   consistency only and do not qualify a model family.

**Context.** The owner's review directions of 2026-11-02 on the M3.5 breadth
work: rebuild the non-LLM pipelines as components; fix the code to meet the
docs' claims rather than lowering the claims. The reviews found surrogate
output on served routes, standalone per-family CPU loops in `src/model/`, and
tests that checked headers or same-author formulas instead of an independent
reference on real weights. This entry proposes recording those directions as a
decision; until the owner accepts it, the directions themselves govern.

**Consequences.** Every pipeline is components in `src/components` with
mappings in `src/spec`, run by the engine on the device through one generic
runner per pipeline kind, chosen by `Server::Make` and started by
`Server::Start`. Per-family graph builders in `src/model/` do not meet
D-107, and production code never runs
`kernels::reference::Executor` (the test oracle). Expected values in a
qualification test come from a committed generator that runs the independent
reference.

**Reopen if.** Never for surrogate/fabricated outputs or unverified support
claims; if a new modality requires a primitive op not yet in `ir::Op`, extend
the shared IR and component layer (D-107, D-121).

## D-127: Explicit block geometry for scaled FP8 artifacts (2026-10-23, status: accepted; extends D-113)

**Decision.** `fp8_scaled` is a distinct split tensor encoding: E4M3FN codes
and F32 multiplicative scales, with positive uint32 `block_rows` and
`block_cols`. Each matrix and stacked projection starts its own scale grid;
partial edge blocks use ceiling division. Geometry participates in serialized
format validation and graph identity. Plain FP8 and the existing one-byte
block-scale encodings retain their semantics.

**Context.** HF FineGrainedFP8 stores two-dimensional F32 scale grids. Treating
these as ordinary FP8, reciprocal scales or per-row one-byte scales would
silently change values or addressing. Equal-byte reshapes can also move block
boundaries, so they require matching logical extents.

**Consequences.** This is an additive encoding in experimental artifact v1;
existing encoding descriptions and identities are unchanged. Older readers
refuse the unknown encoding rather than interpreting it as an existing format.
The new geometry fields are rejected on every other encoding. Import and CPU
reference decoding do not grant GPU execution or numerical qualification.
See the [format rules](artifact-format.md) and
[ingress evidence](experiments/m35-generic-import/block-fp8.md).

**Reopen if.** A source scale grid cannot be described without ambiguous
projection or matrix boundaries, or requires another physical scale encoding.

## D-126: Component arithmetic sites joined to explicit device evidence (2026-10-22, status: accepted at the owner's direction; amends D-123)

**Decision.** Components declare each changed-arithmetic site's semantic name,
operation anchor, exact weight roles or activation encoding, and semantic
conditions. These declarations establish applicability, not numerical permission.
A separate evidence table names the measured device class/model/architecture,
encoding and measured row/owner domain. Admission joins the two and binds grants
to the active source/spec identity, stage, component and concrete dimensions.
Pinned approvals, container names and component-kind proxies grant nothing.

Device facts come from the actual execution owner, including an owned backend.
Missing or different device evidence leaves the exact arithmetic path available;
the plan report states the unmet requirement. There is no implicit GB10 device.
Current accepted records name GB10 explicitly; synthetic sm86 refusal/report
controls do not constitute sm86 numerical qualification.

Image attention tuning uses the same explicit evidence/device match. An
algorithm-qualified positive-row class is distinct from a measured speed rank:
its class flag participates in selection and execution identity, and real head,
layout, ISA and resource limits still apply. U6's shape-class performance
measurements remain a separate obligation.

**Context.** Approval-dependent numerical lists and component/container proxies
made identical encodings receive different treatment, and could transfer an
unrelated algorithm's evidence. Moving declarations exposed two incorrect
transfer attempts: an absent owner device silently disabled evidence, and a
GDN declaration described output BF16 rather than its stored MXFP8 weight role.
The final join preserves semantic and encoding distinctions, including sigmoid
versus Sinkhorn HC and stored MXFP8 weights versus BF16 product outputs.

**Consequences.** New checkpoints with the same component semantics, encoding
and evidenced device receive the same numerical grants. Changed arithmetic
still requires independent numerical controls, affected state/quality checks
and matched workload speed; target likelihood does not qualify a drafter.
See the [U4 protocols and results](experiments/m35-component-numerics/README.md).
No new target-quality exception is established by this change.

**Reopen if.** A site's semantics or a device's arithmetic differ enough that
the current component/evidence join cannot express the necessary distinction.

**Amended (D3a-h, 2026-11-12).** Each evidence record also names its scope:
the component kinds and exact weight roles its report covers (an entry
without roles covers that component's activation-only sites). The join
requires the site's component and role in the record's scope, so declaring
an existing semantic on another component grants nothing until a record
names it (D3a-g's `attention.mqa`/`attention.qsa` extension had silently
borrowed the three I16 reports, whose named roles exclude them). Reports
written before role naming are scoped to the components that declared their
semantics at main `61eb6874`, which kept every captured plan identical
([D3a-h](experiments/m35-d3a-ggml-v090/README.md#d3a-h-role-scoped-evidence-and-i16-attention-2026-11-12)).
A product whose weight belongs to another stage (a block drafter's injection,
run in its target's steps) is qualified only by that stage's own admitted
facts, which the target's programs carry beside their own; neither stage's
facts ever qualify the other's weights
([D3a-h remainder](experiments/m35-d3a-ggml-v090/README.md#d3a-h-remainder-injected-products-re-gates-and-the-c2-trace-2026-11-12)).

**Amended (Track 2AW, 2026-11-28, at the owner's direction).** Proven
component-level numerical evidence generalizes across precision-equivalent CUDA
architectures (`arch >= 80` for BF16/TF32/F16/I16/Q8/GELU; `arch >= 120` for
Blackwell FP4/MXFP8 block-scaled MMA), any `owners >= 1` and
`rows_per_owner >= 1` for row-local owner-scoped records, and unseen
models/components declaring the same `(pipeline, change, semantic, encoding)`
site (`generalize_scope = true`). Original report digests, measured device
facts, and scopes stay recorded as provenance. Investigated numerical defects
(e.g. dense `Q8_0` requantization, `attention.mqa` compressor I16,
gpt-oss/DeepSeek V4 TF32) are enforced via explicit exclusions
(`excluded_scope`, `excluded_weight_shapes`, or non-generalized scope) rather
than blocking unseen models, GPUs, or concurrency levels by default. Hardware
capability/generation checks (`arch >= 80` / `arch >= 120` / feature bits and
capability-based default gates) replace exact `arch == 121` allowlists across
kernel dispatch.

## D-125: Architecture-owned normalization and stored execution semantics (2026-10-21, status: accepted at the owner's direction; amends D-109, D-113 and D-120)

**Decision.** An architecture mapping owns its source dialects as well as its
component structure. Container readers describe tensor encodings and their
parts; the normalization interpreter applies the selected mapping to metadata,
logical roles, expert and shard indices. Checkpoint names, pinned dimensions
and tensor counts do not select a separate normalization implementation.
Source semantic keys must be consumed or explicitly classified by the mapping.

Lossless permutations and relayouts, and small derived-parameter folds, are
planned at import from component roles and encoding descriptors. Every source
tensor is routed, read as an authenticated semantic input, or explicitly
excluded by the mapping. Quantized bulk weights retain their encoding. The
writer records the mapping architecture and version with its existing importer
version and source receipts.

Targets and drafters carry their execution structure in `spec.json`; a drafter's
stored target interface composes with the actual target's stored spec. Serving
validates stored structure and tensors without recreating model structure from
kept checkpoint metadata. Context and available sampling defaults travel in
the stored spec. Historical checkpoint approvals are optimization evidence and
measured exceptions, not an alternate structural-admission authority. Changed
semantics receive no stale numerical qualification; U4 supplies qualification
as component data scoped by device.

There is one artifact identity: the canonical manifest digest with only
`importer.build` normalized to `"unknown"` (D-120). Readers no longer accept a
raw-manifest digest as an alternate name. Experimental v1 artifacts may need
re-importing when their stored spec or provenance changes; source and payload
integrity checks remain mandatory (D-121).

**Context.** Separate source and architecture tables, checkpoint-specific
ModelOpt/MLX normalizers and pinned serving digests duplicated model knowledge
and prevented importing another valid checkpoint of a supported architecture.
Prepared artifacts already contain the structure serving needs.

**Consequences.** New source dialects and model geometries use the same
normalization, publication and stored-spec validation route. Re-import checks
compare tensor content independently from changed spec/provenance identities.
Import success alone is not a serving, quality or performance qualification.

**Reopen if.** A supported source cannot express its tensor relationships or
semantic metadata in these declarative mappings without checkpoint-specific
execution code.

*Amended 2026-10-26 (M3.5 review fix F9: classification by default).* A
transformers-style config (safetensors, MLX, EXL3) has no default
classification: a key its mapping neither reads nor lists in its auxiliary
namespaces is refused, unless it is one of one shared list of provenance keys
(`spec::HfProvenanceKeys`: framework and output options, tokenizer and media
token ids, generation defaults, training-only options), a model sub-config's
(`text_config.`, `vision_config.` or `audio_config.`; another
`<name>_config.` is its own namespace) included, so a math-bearing key a new dialect
adds is refused instead of dropped. GGUF keeps its rule: its own namespace
refuses, other unread keys are provenance with a warning. An image
component's `config.json` (a safetensors component's) is classified too: read
by its mapping (a parameter or requirement of its role, its recipe's source
keys), listed with its reason (`ImageComponentRule::auxiliary`, a configured
spatial mapping's `auxiliary`), required absent or null (`null_keys`,
`null_semantics`), or shared provenance (the HF list and the diffusers keys);
any other refuses. An image requirement may be optional (absent holds as its
value). The importer's role-driven transforms (head-ordering permutations,
singleton squeezes, row-interleaved tables, expert projections and their
stacking) are declared by the component catalog's roles
(`components::ImportTransform`, `ComponentDef::head_ordering`), as derived
parameter folds are, and expert tables are classified by the selected mapping
alone. Re-imports on `spark-b` reproduce the published artifacts byte for byte
(Gemma 4 31B GGUF, the Qwen3.8 ModelOpt target and its MTP drafter, the Qwen3.8
MLX target, both Qwen2.5 EXL3 fixtures, Ming's configured VAE and transformer);
Qwen-Image's components keep every file and change only by D-109's new
mapping record.

## D-124: Physical memory modes: dedicated node pool versus shared-machine mode (2026-10-21, status: accepted by the owner, 2026-10-25, as amended that day (below); implements memory pool preallocation and shared-workstation operational profiles; amends D-004, D-006, D-096, D-097)

**Decision.** Physical memory management operates in two explicit operational modes configured via `[memory] mode = "dedicated" | "shared"` (with optional `[memory] budget_gib = <int>`, defaulting to 0 for full detected capacity):

- **Dedicated mode (`mode = "dedicated"`, default on DGX Spark and dedicated nodes):**
  The runtime owns the host's physical memory budget. At `PagedNode::Start`, physical memory handles are pre-allocated synchronously up to the unmapped budget headroom into a physical backing pool (`BackingService`). In this mode:
  - Page-in operations acquire physical backing handles from the pool with zero driver-level allocation latency on the hot path (`startup_pool_creates > 0`, `post_init_creates == 0`).
  - Page-outs (eviction or release) return physical handles directly to the pool for fast recycling.
  - If physical handle allocation fails during startup pre-allocation, the creation cleanly rolls back all acquired handles and refuses startup without leaking driver state.
  - Catalog accounting separates virtual/logical extent residency from physical backing handles: only mapped extents are charged against the catalog; unmapped handles in the reserve pool do not create phantom catalog extents, preventing admission starvation.

- **Shared-machine mode (`mode = "shared"`, for workstations and multi-tenant nodes):**
  The runtime shares physical memory courteously with concurrent workloads (e.g. host builds, browser runs, test suites). In this mode:
  - Unmapped physical memory handles are neither pre-allocated nor hoarded at startup (`startup_pool_creates == 0`, `ReserveTarget() == 0`). Physical backing is allocated on demand when an extent is mapped and unmapped/released back to the OS and driver when evicted or idle.
  - Workspace memory is pageable by default (`pageable_workspace = true`), allowing full eviction of scratch and KV buffers when the engine is not actively decoding.
  - **Lever 1 (Idle Timeout):** When no requests have arrived for `[memory] idle_release_seconds` (defaulting to 300 s), the runtime automatically drops active execution plans, evicts idle conversation branches, unmaps and releases any resident model weights and workspace, drains all unused physical backing handles, and trims the process heap (`malloc_trim` / `platform::ReleaseFreeHeap()`).
  - **Lever 2 (Memory Pressure Trim):** When external system memory pressure is detected via `PressureTrim` (`pressure_trim.h`), the runtime drops execution plans, trims unneeded state, dynamically lowers `node_.SetBudget(budget - needed)`, and invokes working set release (`ReleaseWorkingSet("memory pressure")`) if free headroom remains insufficient, restoring the configured budget when external pressure subsides.
  - **Loopback HTTP Release Endpoint:** Local tooling (such as `hostlock`) can proactively command the runtime to immediately surrender its working set via `POST /llmp/v1/memory/release`. The route is strictly restricted to loopback connections (403 Forbidden for non-loopback, 405 Method Not Allowed for non-POST), returning a JSON report (`evicted_model`, `spilled_bytes`, `reclaimed_bytes`, `released_backings`) or 409 Conflict if active requests are currently executing (amended 2026-10-26, below: it waits at most for the running turn's end, then runs if the node is idle and is otherwise answered 409).

**Context.** On a dedicated DGX Spark, memory belongs entirely to the runtime, so preallocating backing eliminates kernel/driver allocation overhead and page faults during interactive turns. On a developer workstation or shared server, however, holding gigabytes of pinned or reserved physical memory starves compilers, linkers, and test suites (or trips `hostlock`). Operating in shared mode ensures zero idle footprint while preserving full execution performance when active.

**Consequences.** `[memory]` in `llmp.toml` gains `mode = "dedicated" | "shared"` and `budget_gib`. Telemetry and `swap-table` reports display `memory_mode`, `created_backings`, `released_backings`, `live_backings`, `reserve_available`, and `reserve_target`.

**Reopen if.** Dynamic paging performance in shared mode on unified memory (e.g. GB10) differs significantly from discrete GPUs, or if unified virtual memory primitives allow seamless kernel-level reclamation without explicit userland release hooks.

**Amended 2026-10-25 (owner acceptance, with the M3.5 review's fixes,
`m35-review` A2-A5, A10).** Accepted with these changes, which override
the text above where they differ:

- **The pool stays within the budget (invariant 5).** The pool's empty
  handles are not catalog occupancy, so they now never hold more than the
  budget leaves beside the occupancy: one live target,
  `max(0, B - occupancy) / extent`, at most the pool's ceiling. The
  scheduler gives the backing lane that headroom at the end of every turn
  (`BackingService::Rebalance`): the lane releases what lies past it, and
  creates only within it, between commands. Taking a handle for a charged
  load, or keeping an evicted extent's, moves backing between the pool and
  the occupancy and changes nothing, so the swap path is untouched; a
  charge outside the pool (plans and graphs past their floor, token and
  request memory, result payments, pinned staging, host-class backing) or a
  lower budget sheds that many handles, and the pool grows back, lazily, as
  they shrink. The handles are counted once: physical use is the
  occupancy plus the pool, within `B`. Handles released this way and made
  again later come from whatever the host's free memory is then, so
  RE-059's placement guarantee covers the handles made at the start only.
- **The modes differ in the pool, not in the mechanism.** Dedicated keeps a
  pool whose ceiling is what every model could page in at once, filled at
  the start; shared keeps none (its ceiling is 0, as above). One runtime
  policy object (`runtime/memory_policy.h`) holds every mode difference: the
  pool, the workspace's default, the idle release, the budget's shrink and
  the release under pressure.
- **Preallocation is best effort.** A device that cannot back the whole
  pool at the start gives a smaller one (the log says how many handles it
  made, and why it stopped); loads past it create their own. The start is
  never refused for it.
- **The default mode follows the device.** Unset, `mode` is dedicated where
  the device's memory is the host's (the GB10's) and shared on a discrete
  GPU, until M6 builds the device budget. On a discrete GPU the budget is
  also at most the device's free memory less a step's plans and a 1 GiB
  margin (a bound, not a measurement), never the host's MemAvailable alone.
- **Pressure and release free physical memory first.** Pressure from
  outside and `POST /llmp/v1/memory/release` drain the pool's empty handles
  first (they cost nothing to restore) and keep the pool from refilling
  (until the pressure ends, or until the next activation after a release),
  so the cache evicted for what remains is released to the system rather
  than pooled. `released_backings` reports the provider's own count. The
  route answers 409 only when work is in flight; any other failure is a
  500 (amended 2026-10-26, below: it waits at most for the running turn's
  end).
- **The shared budget shrinks to the right value and comes back in steps.**
  Under pressure the budget is `occupancy - (target - available)`, never
  below the fixed memory plus the largest active footprint, and never
  lowered while a turn's work runs (amended 2026-10-26, below: the floor
  holds the requests' live state instead); once the pressure ends it rises toward
  the configured budget by what is available past the target, a step at a
  time. A budget change is a scheduler command
  (`PagedNode::SetBudget`, applied on the scheduler's thread) that never
  drops below the domain's outstanding claims (D-050); a page-in decision
  reads one budget.
- **A quick follow-up switch waits for the last one's releases.** Backing
  an earlier swap is still releasing counts as occupancy until each release
  lands; a swap short of room waits for that tail while it moves (bounded by
  the node's quiet time, D-102) before it evicts any cache.
- `idle_release_seconds` applies in shared mode only (dedicated mode logs
  that it ignores it); `[memory]`'s times have no caps but what the clock
  represents (D-102).

*Amended 2026-10-26 (M3.5 foundation review fixes):*

- **A release waits at most for the running turn's end; the starvation
  bound comes first.** `POST /llmp/v1/memory/release` is not refused at once
  for work in flight, but it holds no request back either (D-102's
  starvation bound, AGENTS.md rule 11, takes priority over an operator's
  release): while one waits, cohorts admit, end turns and rotate models as
  they would without it, and a paused reader does not yield its place to it
  (its continuation would only keep the node busy). It waits at most until
  the running turn ends (`model_turn_seconds` of useful work, as for
  another model's request) or, sooner, the running cohort or serial
  request ends. There, if the node is idle (nothing runs, nothing queued
  would start), it runs and is answered with its report (several waiting
  together get one); otherwise it is answered 409. A 409 also answers a
  release the backend still finds busy at an idle point: a continuation
  parked until its client reads is not waited for (the release would wait
  on a client). A release whose client left is dropped unanswered; any
  other failure is a 500.
- **The shared budget's floor follows what the requests hold.** A shrink
  never goes below the fixed memory, the largest active footprint and the
  conversation state the requests hold now (the resident state of every
  branch in a session, leased by a request or held for a continuation),
  measured from the live state at each adjustment, never past the
  configured budget. It is not a slot's state through a whole context: a
  floor that can equal the budget would keep shared mode from giving
  anything back. A shrink no longer waits for a conversation turn to end
  (only for other work in a request, an image's, or a reclaim); instead a
  held request's state growth that the shrunk budget refuses, once the
  reclaim order has given what it has, is lent the budget back by the
  shortfall, up to the configured budget, so no admitted request waits or
  fails because of a shrink (D-050): a lift to the configured budget
  relieves the whole growth (whose refusal there then stands, as without
  the pressure), no shrink takes a lent budget back before the growth's
  retry, and the floor then holds what it grew into.

## D-123: Capability-driven optimization and normalization; no checkpoint or shape pins in runtime, planner, kernel or importer selection (2026-10-20, status: accepted at the owner's direction; amends D-107, D-109, D-118 and D-119)

**Decision.** Runtime admission, numerical qualifications, planning policies,
default settings, kernel capability gates, on-chip decode selection, EXL3
selection, and checkpoint normalization are driven by declared component,
format, encoding, and hardware capabilities—never by pinned checkpoint SHA-256
receipts, hardcoded benchmark prompt/image dimensions, or single-model shape
whitelists. Specifically:

- **Numerical qualifications and changed-arithmetic fusions are capability- and
  format-driven.** Changed-arithmetic rewrites (`hc_prep`, `mxfp8_inputs`,
  `prepared_head_gate`, `moe_experts`, `bf16_rows`, `bf16_glu`, `bf16_branch`,
  `qk_attention`, `bf16_residual`, `vecq_glu`, `grouped_vecq`, `vecq_inputs`)
  and `ProductPolicy` choices are selected from the model's component roles,
  tensor formats/encodings, step shapes, and mapping policy rules, not gated on
  matching `runtime/approvals.cc` source-file SHA-256 receipts, envelope bounds,
  or fixed image/prompt dimensions (`1024x1024`, `prompt_rows == 25`).
- **Policies and default settings come from the mapping and spec.** Pinned and
  unpinned checkpoints of the same architecture and format receive the same
  planning policy, default context bounds, and wide-context slot clamping from
  `spec::Mapping` and `ServingRecipe`.
- **Kernel and backend gates test real algorithmic and hardware limits.**
  `src/kernels/ggml/capabilities.cc`, `src/kernels/decode/`,
  `src/kernels/exl3/`, and `src/execution/measured_ranks.h` check actual head
  divisibility, alignment, shared-memory, encoding, and SM/ISA requirements
  rather than hardcoded family dimensions (such as Gemma 4's GQA ratio, Qwen3.8
  or DeepSeek V4 matrix dimensions, Qwen-Image VAE shapes, or the 5-shape Qwen2.5
  EXL3 table). Bit-for-bit output identity with a legacy un-fused path is not a
  reason to pin or disable a capability-valid optimization when quality and
  speed hold; differences are understood to rule out calculation bugs, then
  adopted generally.
- **Normalization and relayout are mapping-, role-, and encoding-driven.**
  Multipart split tensors, indexed expert/row assembly, head permutations,
  derived parameter folds, and expert scale-atom relayouts operate from
  `SourceMapping` and `spec::Model` component roles rather than single-checkpoint
  normalizers or hardcoded GGUF tensor names.

**Context.** A post-R13 review of M3.6 (`origin/main..29b61b0e`) found that
while the structural engine was unified, changed-arithmetic fusions in
`AdmittedNumerics` / `AdmittedImageNumerics` were still locked to exact
checkpoint SHA-256 receipts in `approvals.cc` (and exact 25-token / `1024x1024`
image benchmark geometry), kernel capabilities still checked exact family
dimensions, EXL3's generic source disabled GEMV and reconstruction outside 5
Qwen2.5 shapes, and Qwen3.8 ModelOpt/MLX import still relied on single-checkpoint
normalizers. Owner direction (2026-10-20): remove hard ties to specific models
or pins in favor of shared capability-based decisions across the engine.

**Consequences.** M3.6 review follow-up slices `R14`–`R19` in [plan.md](plan.md)
fix the concrete defects uncovered by the review and replace the remaining
checkpoint, geometry, kernel-shape, and importer pins with capability-driven
rules.

**State as built (review of 2026-10-20, ahead of M3.5).** The decision is the
direction; R14 to R19 landed part of it, and the bullets above overstate the
code in these places, each of which remains work under this decision
([m36-record](m36-record.md#retained-limitations), [plan.md](plan.md) M3.5):

- *Kernel gates:* `capabilities.cc`, `lower.cc` and the kernels still name
  checkpoint dimensions for the GDN gates (48 value heads), the DeepSeek V4
  Q-head, output-A, hyper-connection, weighted-reduce and QSA products, Gemma's
  owner-attention head counts and one MXFP8 GEMV width. They are not yet "real
  limits".
- *One policy for pinned and unpinned:* a pinned approval with an empty
  `numerical` list receives no qualifications, while an unpinned artifact
  derives them from container and component-kind proxies; every numerical
  evidence domain is `arch = 121`, so other devices (`sm_86`) get none.
  Schedule products (`compact_experts`, `pair_experts`, `pair_glu`,
  `dense_pair`, `vector_floats`, `d2r_experts`) are enabled by mapping policy
  for DeepSeek only.
- *Normalization:* the folds and expert relayouts are role-driven, but only
  the two Qwen3.8 normalizers (ModelOpt, MLX) reach them for HF-quantized
  sources, and both stay pinned to single checkpoints; other HF-quantized and
  HF MoE sources are refused.

**Reopen if.** A capability-selected fusion or kernel produces a verified
quality regression on a supported encoding/shape class that requires a narrower
format or shape guard.

## D-122: Optional stage graph links and exports in ModelSpec and token components in the image pipeline (2026-10-19, status: accepted; amends D-107 and D-109)

**Decision.** `spec::Stage` carries optional `links` (`std::vector<GraphLink>`)
and `exports` (`std::vector<std::uint16_t>`). When empty, a stage is sequential
and `ToJson` omits both keys, keeping existing LLM and composition family spec
JSON and SHA-256 digests unchanged. When non-empty, `links` has one entry per
layer component in execution order (1-based backward value IDs, `0` for the
stage input stream or a named input port, and optional `carry` or `carry_port`)
and `exports` lists distinct 1-based component value IDs as stage outputs.
Image text encoder layers and denoiser blocks compose higher-level token
components (`attention.dense` and `ffn.glu`) directly alongside row-wise 1D
token components (`embedding.token`, `norm.rms`, `norm.channel`,
`norm.adaptive`, `residual.gated`, `projection.spatial`, `residual.spatial`,
`condition.rows`, `concat.spatial`, `slice.spatial`, `residual.scaled`);
single-op surrogates `glu.spatial` and `norm.rope_axes` are removed.

**Amendment, 2026-10-22 (M3.5 U8, `180c2d2`).** Every component admitted to
spatial compilation supplies complete `ComponentDef::spatial` shape, emission
and reference hooks. Definitions also own their input encodings, carry shape,
stateless eligibility and temporary-storage requirements. Components that
support ordinary token streams retain paired `emit` and `reference` hooks;
a definition may support both domains. The spatial compiler selects the
spatial hooks uniformly and refuses missing or incomplete hooks. Shared
adapters let a definition reuse its token implementation with its declared
spatial layout; no kind-name fallback selects an implementation or layout.
This supersedes the original mutually exclusive spatial/token hook rule.

**Amendment, 2026-10-22 (M3.5 U8 stored image topology).** A stage may
carry `scalar_bindings`: sorted, unique `(component, parameter)` targets naming
checked external integer scalars. Component IDs are the same 1-based layer
component IDs as `links`; the target must already be an integer parameter.
Binding copies the immutable template, substitutes required values and removes
the bindings. Missing scalars refuse; compilers refuse unresolved bindings.
The optional key participates in the spec digest and is omitted when empty,
so existing specs without bindings keep their canonical bytes.

Image import writes flow and VAE topology with explicit geometry bindings.
Serving instantiates those stored graphs, preserving their components, weights,
links and exports; it never regenerates them from a family-specific builder.
Geometry scalars derive from the request and stored family profile, including
its VAE spatial factor. Inferred output shapes must match the request's stage
contract, even for equal-area rectangles. Static graphs need no bindings when
their actual geometry fits. Template parsing, retention and request copies are
paid from their stored inventory before allocation. Affected image artifacts
must be re-imported; source provenance and numerical admission remain in force.

*Amendment, 2026-10-25 (M3.5 review fix A1).* Binding sources come from one
closed vocabulary, `spec::kStageScalarNames` (`joint_rows`, `latent_height`,
`latent_rows`, `latent_width`, `text_rows`): `Validate` refuses any other
source, so a recipe naming a scalar nothing supplies fails at import and
admission rather than at a request. The runtime supplies the whole vocabulary
to every stage, and binding accepts scalars a stage does not use.

**Amendment, 2026-10-23 (M3.5 U8 import-time recipes).** Mapping-owned,
finite `StageRecipe` data expands flow and VAE wiring into the ordinary stored
stage before publication. Typed configuration values, checked scalar arithmetic,
bounded repeats and branches describe topology and expected tensor roles;
preflight pays expansion metadata and comparison work before allocation. These
instructions belong to the importer: artifacts and serving retain only the
expanded components, links, exports and scalar bindings. There is no runtime
recipe interpreter or additional serialized expression schema. The text encoder
retains its existing request construction.

*Amendment, 2026-10-26 (M3.5 review fix C8).* Recipe values, image family
parameters and LLM parameter rules share one import-time value language
(`spec/expr.h`): one expression AST over one environment (source keys, family
parameters as `<kind>.<param>`, bound indices, source tensor dimensions, folds)
with one evaluator; LLM `ParamRule` tables keep their syntax and lower into it.
Recipes may emit a parameter or a raw-dimension contract conditionally, and one
recipe may serve a composition and a standalone import. One VAE mapping covers
`AutoencoderKLQwenImage` and `AutoencoderKLQwenImage21` in two dialects the
checkpoint selects (kernel rank, `is_residual`). The stored-spec vocabulary
loses `conv.causal_first_frame`: a causal 3-D kernel's first frame is
`conv.spatial` with `temporal_kernel` (absent or 0: a 2-D kernel). Qwen-Image's
stored specs are unchanged; a standalone Ming VAE artifact must be re-imported.
Ignored tensors use one matcher on both import routes: whole names
(`{layer}` once) and explicit `ignored_tensor_prefixes`.

Every source tensor must either match the derived role inventory or an explicit
mapping omission. Formats and their physical extents determine retained encoded
payloads; topology does not imply BF16 weights. An optional exact raw source-axis
contract preserves container semantics when a component folds dimensions into a
physical role shape. It is checked before publication, without discarding or
rewriting unused taps of a causal convolution. A standalone configured spatial
component uses the same normalization and writer route as other model imports.

**Context.** M3.6 review follow-up R9.5: `SpatialComposition` held `links` and
`exports` beside `ModelSpec`, and the image pipeline decomposed attention and
GLU FFN into 17 op-level components per block/layer instead of reusing the
token catalog's `attention.dense` and `ffn.glu` components.

**Consequences.** `spec::Validate`, `spec::ToJson`, and `spec::FromJson`
validate and round-trip stage `links` and `exports`. `BuildSpatialStep` uses
the definition-owned spatial contracts, including adapters to the shared token
implementations. The higher-level components reduce each denoiser block from
17 to 6 components and each text encoder layer from 17 to 2 components
(`attention.dense` + `ffn.glu`).

**Reopen if.** Multi-dimensional spatial shape propagation is unified directly
into `Fragment` and `RefIO`.

## D-121: Choose the better architecture and do the work it requires (2026-10-17, status: accepted at the owner's direction; clarifies D-016's review criterion and amends D-018/D-062 before first shipment)

**Decision.** Choose the better architecture and do the work it requires.
Existing code, dependencies and pins, patch sets, interfaces and APIs, tooling,
design decisions, and artifact formats, IDs, or stores are revisable, not
immutable limits or reasons to defer. Pins record reproducibility; extend or
replace supporting implementation and inputs as needed. Artifacts get the same
treatment. As the owner put it: "We can always re-import and update the format
we use as needed as well. Artifacts get the same treatment." Re-import or
regenerate artifacts when required. Until the first version ships, migration
and backward compatibility are not requirements for interfaces, APIs, formats,
or artifacts.

Review and challenge passes assess the requested behavior and architecture,
and challenge workarounds or deferrals rooted only in current implementation.
Complete and validate the supporting work, and retain source provenance.
Explicit user instructions and license/provenance obligations remain binding.

**Context.** Owner clarification during the M3.6 review follow-up, 2026-10-17.

**Consequences.** Work includes the supporting dependency, code, tooling,
interface, importer, or artifact-format changes required by the chosen design,
plus re-import or regeneration and validation where needed.

**Reopen if.** The owner changes this direction.

## D-120: Stable import identity and scoped composition metadata (2026-10-17, status: accepted at the owner's direction for the M3.6 review follow-ups; amends D-113 and D-089; the artifact ID is the identity digest and this digest the content digest, by D-138)

**Decision.** Native artifact identity and native composition identity hash the
canonical manifest with only `importer.build` replaced by `"unknown"`.
The stored manifest retains the actual build as provenance. All source,
file, index, spec, chunk, transform, importer-version and options digests
remain in the identity and retain their existing verification. New writes
use this identity; readers also accept a legacy v1 raw-manifest digest.
Version 0 retains its original identity and strict ASCII JSON rules.
Native manifests admit safe UTF-8 plain source filenames with minimal JSON
quoting; identifier fields retain their narrower patterns.

**Context.** A checkout's commit formerly changed IDs despite identical
payload and semantics. Read-only inspection on spark-b found all 20
published M3.6 native manifests already have build `unknown`; hashing the
new canonical form reproduces every directory ID, so neither the published
stores nor the frozen ID table need renaming or reimporting. New imports
that retain additional source documents have different content and may
therefore have different IDs.

**Composition version 2.** A native composition that keeps role-scoped
files uses `format_version: 2`; paths may be `meta/<name>` or
`meta/<role>/<name>`, and its source receipts use the corresponding relative
name. Each role is a validated component identifier; each leaf is a safe
plain filename. There is one optional role level, no links inside the
composition, the same file/count/byte caps, and exactly the listed files.
Names and aggregate bounds are validated before publishing components.
File size, device, inode and any parsed-prefix receipt are rechecked while
copying a kept file; changes during streaming refuse publication.
A flat native composition continues to use version 1. Readers and serving
accept both native versions; old compositions and their IDs stay valid.
The image mapping names its tokenizer by scoped path, with the legacy
leaf-name lookup confined to compositions older than version 2.

**Consequences.** Different build strings reuse the same semantic artifact
without overwriting the stored build provenance. Archive catalog events
record that stored provenance and continue checking every source against
the archive manifest. A two-tokenizer pipeline can retain identically named
files under distinct roles. Older readers refuse version 2 instead of
flattening its names. No payload encoding or served numerical result changes.

**Reopen if.** A future importer has build-dependent semantics not described
by its importer version, options, transforms or produced files, or a future
pipeline needs a deeper metadata tree.

## D-119: Runtime admission validates v1 artifacts by stored spec and architecture mapping; approvals.cc pins the reference fleet, not admission  (2026-10-17, status: accepted at the owner's direction of 2026-10-17; amends D-118's lock-file admission requirement and restores D-109's rule that a new checkpoint or size of a known architecture requires no C++ edit or rebuild; amended by D-123, 2026-10-20, so numerical qualifications, policies and settings defaults derive from mapping and format capabilities rather than approval pins)

**Decision.** The runtime admits any format-v1 artifact or composition of a
supported architecture by structural and capability validation against its
stored `spec.json` (`spec::StoredSpec`), its native tensor inventory, and its
architecture's declarative mapping (`spec::Mapping` with a `ServingRecipe` or
`DraftRecipe`, or `spec::ImageMapping`), without requiring a compiled entry in
`runtime/approvals.cc`. Specifically:

- **Unpinned v1 artifacts of supported architectures are admitted directly.**
  When a v1 artifact's source receipts do not match an entry in
  `runtime/approvals.cc`, admission verifies that its architecture has a
  registered serving, drafter, or image mapping, that every tensor's format is
  admissible for its container (`InventoryForm`), that its applied folds are
  declared by the mapping, and that its stored `ModelSpec` passes
  `components::ValidateSpec` against its tensor inventory plus
  `CheckScaleAtomSlots` and `CheckStoredTables` (each component's stored-table
  hook). Its execution envelope and planning policy derive from the stored spec (`stage.context`), its mapping's
  `ServingRecipe`, `DraftRecipe`, and `PolicyRule`, and the three-layer model
  settings (`D-103`).
- **`runtime/approvals.cc` pins the qualified reference fleet.** When a v1
  artifact's source receipts match a pinned entry in `approvals.cc`
  (`FindApproval` or `FindImageApproval`), admission additionally verifies that
  the artifact matches that reference entry's inventory digest, transform
  records, and spec digest, and applies its qualified envelope defaults and
  policy gates (`max_context`, `max_slots`, `wide_context`, `gates`).

**Context.** D-118 made `runtime/approvals.cc` a mandatory gate for all v1
artifacts, refusing any checkpoint whose source-file SHA-256 receipts,
inventory digest, and spec digest were not compiled into C++. Because a spec
digest is only known after import, even testing or serving a new checkpoint,
quantization, or model size of an already-supported architecture required
`import → edit C++ → rebuild`, contradicting D-109 ("a new size of a known
architecture is not a code change; the runtime validates the spec against its
compiled component catalog and refuses what it cannot run").

**Consequences.** Users and developers can import any checkpoint of a
supported architecture with `llmp import` and serve it immediately without
editing C++ or rebuilding `llmp-runtime`. The qualified reference checkpoints
in `approvals.cc` retain their bit-level inventory and spec-digest protection.

**Reopen if** an unpinned checkpoint of a supported architecture can pass
`ValidateSpec` and capability selection yet violate a safety or memory
invariant that only a compiled approval row could catch.

*Amended 2026-10-17 (M3.6 review follow-up R1).* "Qualified envelope
defaults" is what admission now does: a pinned entry's `max_context`,
`max_slots` and `wide_context` set the settings' defaults (a default
context and slot count resolve within them, the basis naming the entry),
and an override past them is served with a warning in the log and in
`llmp-runtime settings` (its JSON gains `warnings`), never refused at
setup, so a pinned checkpoint is no more restricted than an unpinned
re-quant; past its envelope its mapping's rule applies where one holds,
else the engine's default. Real bounds still refuse (the stored spec's
context, a recipe's owner bounds). A pinned drafter beside a target other
than its approved one is pinned by its own inventory and its composition
checked structurally; beside its approved target, its composition is
still the pinned one.

## D-118: Serving is v1-only; v0 artifacts are re-imported, not migrated; approval is data  (2026-10-15, status: accepted by the owner, 2026-10-15 (v1-only serving); in effect since slice 4b (2026-10-16); amends D-113's "v0 stays readable" for serving; implements D-109's "the approved list is data, not a profile in code"; amended by D-119, 2026-10-17, so unpinned v1 artifacts of supported architectures are admitted by stored spec and mapping validation, and by D-123, 2026-10-20, removing checkpoint pins from numerical, policy and kernel selection)

**Decision.** The runtime serves format-v1 artifacts only, from slice 4b
(which deletes v0 synthesis, the binders and v0 serving; slice 4a, below,
makes approval and serving choices data while v0 still serves). A v0 artifact is
re-imported from its archived source with `llmp import` (D-109, D-114,
D-116), never migrated; its v1 ID differs, and a configuration names the
v1 ID. Every M3.6 family but Qwen3.8's native imports and the Qwen-Image
composition has a v1 artifact whose execution was proved bit for bit equal
to its v0 artifact's and frozen as digests; the Qwen-Image composition's
v1 import (2026-10-16) makes the v0 pipeline's pixels exactly, frozen as
its pixel pin
([v1 equivalence](experiments/m36-numerical-audit/v1-equivalence.md)); the
frozen-baseline arm of the migration gate keeps its own old binary and v0
artifacts. Admission is a table of data (`runtime/approvals.cc`, reviewed
as a lock file): an approved source identity (its files' receipts, as the
importer verified and declared them at import, which admission compares
but does not re-hash; and its native tensor inventory's digest over every
tensor's name, encoding, layout, part, stacking, parameters and shape)
maps to the SHA-256 of the spec it
executes (a target's stored `spec.json`; a stored drafter's composition
with its approved target, whose values come from the GGUF metadata the
drafter keeps, or for a drafter that keeps none, the native MTP import,
by its `DraftRecipe`'s declarative extraction from the target's stored spec
and the drafter's own tensors, all of which the pinned composition digest
covers), its envelope and its policy gates,
and where its import transforms tensors, the applied folds' and relayouts'
records and the mapping its spec was synthesized by. Nothing is synthesized
from a compiled profile to admit a v1 artifact. A model's default context is bounded by its approvals. What an architecture's
models serve with (default prompt chunks, owner bounds, the shared route,
lanes, a forced serving policy) is its mapping's `ServingRecipe`, and a
drafter's decoding shape its `DraftRecipe`; serving dispatches by the
stored spec's pipeline kind and names no architecture. An image pipeline
is the same as data (since the image slice, 2026-10-16;
[image pipelines](engine-components.md#image-pipelines)): its v1
composition stores the family spec its image mapping synthesizes at import
(`spec.json`), and `ImageApprovals` pins the composition's kept files and
family digest beside each component's sources, dense inventory and
component spec digest; the runtime builds every graph from the stored
family and reads its policy, tensor names, tokenizer and prompt renderer
(by name) from the mapping.

**Context.** M3.6's "one engine" exit forbids family-specific serving
classes and architecture-name dispatch; v0 needed compiled profiles and
binders to synthesize its spec, which v1 carries. Slice 4a (this entry)
makes approval and serving choices data; slice 4b deletes v0 synthesis, the
binders and v0 serving.

**Consequences.** A new checkpoint of a known architecture is an approvals
row and its evidence; a new architecture adds a mapping with its recipes.
Qwen3.8's ModelOpt and MLX rows, transitional at first (no pinned spec),
are pinned since 2026-10-15 from their native imports (the ModelOpt pair
with its MTP drafter, served bit for bit as the v0 pair); no row is
unpinned. A change that moves a spec's bytes changes its digest and refuses
the artifact until its approval is renewed.

Since slice 4b a v0 target or drafter is refused at registration ("re-import
its source checkpoint with `llmp import`"); `src/model/` holds no LLM family
code. A drafter import takes the actual target artifact (`--target` under
D-116), and compositions select the mapping by the artifact's architecture,
container and declared composition version. Mapping recipes contain no
function pointers or checkpoint-size profiles. The importer's closed native
readers of one family's safetensors forms (Qwen3.8's ModelOpt and MLX
normalizers, selected through the central normalizer registry) remain as
M3.5 debt: generalized when a second
ModelOpt model (Nemotron NVFP4) arrives. Re-imports of the staged
sources reproduce the published IDs. The artifact reader still reads v0, for
tools and tests; since the image slice the Qwen-Image composition is v1 too
(`2170db12…`), and a v0 composition is refused with the same hint.

**Reopen if** a checkpoint must serve that cannot be re-imported, or an
approval needs a condition a spec digest and envelope cannot state.

## D-117: Explicit per-alias Q8_0 dense KV cache (2026-10-12, accepted; implements D-108)

`[models.NAME] kv_cache_encoding = "q8_0"` opts an artifact alias into lossy Q8_0 K and V state. The absent setting and explicit `"f16"` preserve the existing F16 graph, bound spec digest and state layout. This additive key keeps configuration schema 2: existing configurations remain valid, following D-103/D-104 and D-062. The settings command reports the choice, its source and its lossy character; calibration does not select it.

The override is a checked transformation of the actual authenticated component spec, before layout, settings identity and source construction. The initial domain is one independent LLM target whose owned dense-attention contracts and existing store/reader kernels support Q8_0 at D64 or D256. Unsupported state consumers, borrowed state, drafters, compositions, D512 and specialized attention refuse; the key does not widen family serving admission. Unsupported source geometry cannot silently fall back to F16. Transient validation and retained parameter storage are paid before mutation. Artifact weights and their encoding stay unchanged.

The selected encoding changes the bound spec and state/kept layout identities. Checkpoint, spill and restart use that selected layout; records from another encoding cannot be adopted. Initial quality is measured against the same checkpoint with F16 cache using paired teacher-forced NLL/PPL. Exact cross-encoding logits are not required. Same-selected-state restoration remains exact. An original unquantized reference is optional unless a claim compares closeness to that original. Logical Q8_0 bytes are 34/64 of F16 for complete 32-element blocks; physical savings depend on page padding and are reported separately.

Qualification is the bounded D64/D256 slice documented with its actual evidence. It does not close all-model lossy state, long context, family migration or serving performance gates.

## D-116: Native import CLI and verified v1 publication  (2026-10-11, status: reviewed, pending N4 landing; implements D-109 and D-114)

**Decision.** `llmp import SOURCE --store DIRECTORY [--metadata-mib N]`
imports a source checkpoint into an explicitly selected local artifact store.
The command is additive; artifact and archive schemas remain version 1.
The metadata limit defaults to 4096 MiB and covers the newly requested
normalization and writer storage together; the container readers' separate
bounded input storage remains additional. This is a standalone importer,
not runtime/catalog memory admission. Exit 0 means publication or verified
reuse and, for an archive source, a recorded import event; 1 is a processing
failure and 2 a usage error. A catalog failure after publication explicitly
reports the published artifact instead of implying rollback.

**Context.** N3b supplies closed, owned normalization plans. The first writer
consumes their copy routes and model specs, derives groups from component
bindings, and splits expert arrays without changing their encodings.
Its current executable source domain is N3b's Gemma 2/3/4 target GGUFs;
other normalization domains and family admission remain separate work.

**Consequences.** Each source parser records a fixed-size digest receipt
for the exact prefix it interpreted. A bounded full-file stream checks that
receipt while hashing every input byte and copying selected ranges. Archive
sources additionally match their listed-present identities. The writer
validates the staged artifact and embedded spec, hashes payloads and chunks,
flushes files and directories, and publishes by one rename under a per-store
native import lock. Existing content is fully verified before reuse. A
failed source stream publishes nothing. Catalog events use D-114's independent
immutable event files; imports never take D-115's checkpoint-writer guard.

**Reopen if.** Runtime import-job admission replaces the standalone path,
additional writer transformations need options that affect artifact identity,
or a future CLI revision changes these arguments or exit meanings.

*Amended 2026-10-15 (owner decision: the selected draft head is an
optional import input).* `llmp import SOURCE --store DIRECTORY
[--metadata-mib N] [--component mtp [--draft-head IDS]]`: `--component mtp`
publishes the ModelOpt Qwen3.8 checkpoint's MTP drafter instead of its
target, reading only its configuration documents and the shards holding
what it publishes; `--draft-head` (only with it) adds a selected head from
a list of strictly ascending token IDs. Both options are additive and
usage errors exit 2 as before. The first import option that changes what
is published, the head, is recorded as the manifest importer's
`options_sha256` over `{"component":"mtp","draft_head":"<name>"}` (since
D-138 also `"draft_head_sha256"`, the list's digest, so the ID changes with
its bytes), beside
the list's own source identity; imports without it keep the SHA-256 of no
options. The writer derives the head's I32 token map from the list file
only after streaming that file against its whole-content receipt. An
archive source records the drafter's import event against the
checkpoint's variant, with the list as the caller's own source.

*Amended 2026-10-17 (M3.6 review R4).* A new standalone drafter import
requires `--target TARGET_ID`, a lowercase 64-digit artifact ID resolved
within the selected `--store`. The importer reads and validates that target's
stored version-1 spec and tensor inventory, checks the drafter's declared
target architecture and the complete composed component/weight/state
structure, then publishes. Missing, invalid, inconsistent or escaped target
inputs refuse before publication. `--target` is not accepted for a target or
image-pipeline import. `--component mtp` and optional `--draft-head IDS` select
a registered native normalizer; token IDs are bounded by the actual target
head's rows. The target is validation input, not a copied checkpoint or a
new serialized runtime object. Existing published drafter artifacts remain
readable: their retained GGUF values are used, or the mapping's data extracts
missing native MTP values from the actual target spec and the drafter's own
tensors. No reimport, ID change, artifact/spec/config schema bump, or fallback
to a compiled target size is required. Requiring the new argument changes the
CLI's semantics, so the next product MINOR becomes 0.2.0 under D-062; exit
meanings remain 0/1/2. Container-aware mapping lookup, declared folds and
derived policy gates are internal data-model changes, not new stored fields.

*Amended 2026-10-26 (M3.5 review fix F9: publication passes and the store
lock).* After the source streams the writer reads each written shard once,
computing its SHA-256 and its groups' chunk digests together, shards in
parallel (up to eight workers); the staged job is not deep-verified again
(that read is of the bytes just hashed). A worker thread the system cannot
create aborts the import (the build has no exceptions, and the owner accepts
this): nothing is published, and the next import's lock sweeps its staging
job. An existing artifact of the identity
the import computed is reused after structural verification (manifest
identity, listed sizes, shard headers, index, stored spec) without re-reading
its payload: its manifest lists exactly the digests this import computed, and
payload deep verification is install-time work (D-054). "Existing content is
fully verified before reuse" above is superseded: damage that keeps every
file's size is not found by a re-import. `llmp import` takes the store's
native import lock before planning (each path's first bound) and holds it
through every publication of the import, so a second import into the store
fails then, at once; argument and source checks before it leave the store
untouched, and a refusal after it leaves the store holding only its staging
lock. Measured on `spark-b` (main `66ba9fc2` against this change, wall
times): Gemma 4 31B UD-Q4_K_XL (18.8 GB GGUF) first import 86.8 s before,
21.1 s after, a re-import of its existing ID 94.9 s before, 21.3 s after
(warm source page cache), the same ID `090809981d…` both ways; the Qwen3.8
Flash Next MLX target (106 GB) 1,016 s before (beside a shared test run for
part of it), 276 s after, the same ID `44ef8f91…`; the Qwen-Image-2.1
pipeline (31 GB) 138 s before, 66 s after. Exit meanings and arguments are
unchanged.

## D-115: One archive checkpoint writer, enforced across hosts by atomic NAS directory ownership  (2026-10-10, status: accepted by the owner's single-writer requirement; supersedes D-114's lock-free checkpoint claims)

**Decision.** Checkpoint writer protocol version 2 serializes normal
`archive-model/2` runs by atomically creating `<root>/.llmp-writer/` and
publishing its `owner.json` (`llmp-archive-writer`, format version 2).
Ownership spans revision state reads, all file workers, manifest and
catalog publication. Other downloaders wait, or exit 3 with `--no-wait`.
Remove ownership on normal completion and handled failure after every
worker finishes. A repeated stop signal terminates the process without
releasing ownership; recovery must then prove the owner dead. Future native
install takes the same guard. Catalog events remain independently safe
for concurrent staging/import writers and compaction.

A host-local, per-user `flock` serializes local attempts and recovery,
including archive path aliases. Recover a guard only when its recorded
machine, boot, user, PID and mount namespaces and local mutex
device/inode match, and its PID is absent or its
process start time differs. Foreign, rebooted or incomplete ownership
fails closed until independently recovered; never steal a paused or
partitioned writer's guard merely because time passed. Linux CIFS file
locks are not used for cross-host exclusion.
*Amended 2026-12-19 (M6 F71):* the local `flock` is one file per archive,
named by the archive root's canonical path, so writers of different
archives on one host never contend; symlinked aliases still meet at one
file, and separate mounts of one share are excluded by the NAS guard alone,
recovery between them failing closed (the native installer now also records
and requires the mutex identity).

A holder can immediately adopt checkpoint partials left by a previous
writer. Remove periodic pathname identity queries while retaining inline
hashes, resumed-prefix hashing, length checks, flush and final identity
check. Local scratch staging retains its original timed claims. Stop all
old checkpoint writers before adoption: old tools ignore the new guard.

**Context.** The owner requested normal downloader locking: there must
never be more than one active archive writer. A 2026-10-10 capture
measured one periodic NAS pathname query at 19.59 s while HTTP bytes were
queued; 456 captured 4 MiB writes each took under 5 ms. An initial two-host
`flock` test showed exclusion, but a repeat against the active batch
allowed a Spark contender to acquire the same file while the workstation
still held it; other probes stalled in CIFS open. That primitive failed
validation. Atomic directory creation rejected a second host with
`EEXIST` while ownership existed; the final two-host test also confirmed
Spark acquisition after workstation release, then workstation acquisition
after Spark release. Brief stale metadata may yield a transient busy result;
waiting retries it. NAS operations can still stall, so a blocked request
does not imply permission to create another writer.

**Consequences.** Writer protocol and tool version become 2; root,
manifest, event, pack and catalog stored schemas stay at format version 1.
The additional ownership record has its own kind/version and is not part
of checkpoint identity. Readers require no changes; this separates writer
coordination versioning from stored-schema versioning in D-114. A crash
with unconfirmed ownership may require manual recovery. The batch's
frozen tools upgrade only after every prior child has exited, preserving
acquired files and interrupted partials.

**Reopen if** the storage provider lacks atomic directory creation, or
concurrent checkpoint downloaders become a required workload.

## D-114: The model archive: source checkpoints on the long-term store, one directory per commit with a manifest, an event-sourced catalog; import straight from it, install into it with libcurl  (2026-10-10, status: accepted by the owner, 2026-10-10 (requirements, the token in an ignored `.env`, and libcurl "is appropriate"); the formats are proposed for review with their slice; amends D-054's identity rule, its staging default and its artifact archive's use; uses D-063's `checkpoints` role; on-disk public interfaces under D-016 and D-062)

**Decision.** [model-archive.md](model-archive.md) is the specification.

- **The archive is the `checkpoints` role** (D-063), pointed at a
  long-term store when one is configured, else node-local with the same
  layout. Only import and install jobs and the archive tools touch it;
  the runtime never does (D-054).
- **Layout.** `<root>/hf/<org>/<repo>@<full commit>/` holds the
  repository's own files (no cache links: the NAS refuses symbolic
  links) and `llmp-archive.json`, the revision manifest, written last.
  A revision may hold a subset of its repository's files. Files arrive
  under `<path>.llmp-partial.<writer>`, are verified against the Hub
  while written, and are renamed into place; a partial's modification
  time is its writer's claim, and a claim idle for 15 minutes may be
  adopted by renaming it, then resumed with HTTP ranges. No file locks.
- **The manifest** (`llmp-archive-checkpoint`, version 1) lists every
  file of the commit with size, blob ID, SHA-256 and whether it is
  present; the Hub's license, gated flag and base-model relations; and
  each variant's container, scheme, encodings, bits and quantizer
  detected from the files' headers. It is the identity record that
  staging and import verify against.
- **The catalog** is derived: immutable events (`catalog/events/`),
  immutable content-addressed packs, and `catalog.json` and `catalog.md`
  folded from them. A file is deleted only after a pack holding all its
  events has been published, so concurrent writers on SMB lose nothing;
  it relates families, models, variants and revisions, records imports
  (artifact ID, format version, importer), stages and installs per host
  (owner environment, read by no runtime), and is rebuilt from the
  manifests if lost.
- **Import from the archive.** `llmp import` takes an archived or staged
  revision, verifies every file it reads against the manifest, and from
  the archive reads each needed byte once, hashing and copying in one
  pass; a mismatch publishes nothing. Staging on a Spark's NVMe (one NAS
  read, then the direct link to the peer, verified on each) is for
  repeated testing. The artifact format does not change: its `source`
  hashes tie an artifact to its revision.
- **Install into the archive.** `llmp install <org/repo>[@rev]` fetches
  missing files into the archive under the same protocol, writes the
  manifest and events, then imports. **libcurl** is its HTTPS client
  (license `curl`, permissive: an incorporated implementation in the
  core under D-017 and D-091), in the install job only, never the
  runtime; its provisioning (the locked source with an Apache-2.0 TLS
  library, or the platform's libcurl, which would extend D-017's platform
  exception) is chosen and recorded when M5 builds it. The token comes
  from `HF_TOKEN` or a credential file the configuration names by path;
  it is never logged, printed, stored in the archive or put on a command
  line, and goes only to the Hub's host.
- **Prepared artifacts are not archived** for now: an artifact is about
  as large as its source (D-108), so a copy from the NAS costs the same
  read as an import; the format is experimental (D-018); peer replication
  (D-054) serves a second node.
- **Versions.** Each file kind has its own `format_version`, 1 today;
  readers refuse others, ignore unknown keys and event kinds, and
  writers preserve them; a change of meaning, names, layout or claims is
  a new version and a decision.

**Context.** The owner (2026-10-10): a large collection will be
downloaded to the NAS ahead of use; imports outside our own testing are
rare and run straight from the archive; install stores the Hugging Face
assets in the archive; a meta-index on the NAS relates quantizations and
versions without asking the Hub or crawling directories. The share
([environment.md](environment.md#long-term-model-store-2026-09-22)) has
no symbolic links, working rename-over, unreliable locks and about
118 MB/s per client. Interim Python tools (`tools/archive-model`,
`archive-catalog`, `stage-model`, standard library only, speaking the
same two Hub requests as the native install) write exactly this format
so downloads start before M5.

**Consequences.** D-054 is amended in three places: an archive manifest
on the store is the identity recorded at download and is verified
against (trusting the environment, D-073 and D-105 as amended; D-054's
"never against hash files in the same store" no longer applies to it);
direct import from the store is allowed and is the default for one-off
imports, with staging for repeated testing; and its artifact archive role
stays unused. M3.6's importer slice N4 adds import from an archive; M5's
install fetches into it. AGENTS.md gains the download-once rule.

**Reopen if** the share gains reliable links or locks worth using, an
origin other than Hugging Face is needed, the artifact format gains
compatibility guarantees and an import is measured to cost much more than
a copy, or archived manifests need protection the environment does not
give.

## D-113: Prepared-artifact format version 1: tensor formats and parts in the index, the model spec as a hashed document of its own, applied folds and relayouts, the importer's identity; v0 stays readable and other versions are refused  (2026-10-09, status: proposed by M3.6's slice N1, for review with it; serving amended to v1-only by D-118; implements D-108's and D-109's new format version; amends D-056's manifest and index (descriptors, model block, converter, transformations) beside v0, keeping its profile, container, groups, chunks and page-in; adds version 1 of D-089's composition)

**Decision.** [artifact-format.md](artifact-format.md#version-1) holds the
schema and a worked example.

- **Version 1 beside version 0.** `llmp-artifact`, `llmp-index`,
  `llmp-shard` and `llmp-composition`, format version 1, with the
  `llmp-` names D-111 reserved. The reader takes both: the manifest's
  `format` says which, v0's names only ever with version 0. Any other
  version of either is refused as `unsupported-version`, with the
  version found as the error's item: a later version needs a later
  runtime, an earlier one a re-import, and nothing is migrated (D-018).
- **What stays.** Directory, identity and one-rename publication, the
  safetensors shards, the spark-v0 profile (4 KiB-aligned dependency
  groups, 2 MiB chunks, 256-byte members), tiling, over-read
  reservation, expert arrays and their uniform expert groups, chunk
  digests, kept metadata and every cap. The reader gives v1 the same
  groups, chunks, placements and read plans as v0, so nothing that pages
  an artifact in knows its version; the tests place v1 copies of the
  prototype's v0 goldens and compare every placement, row lookup and
  read plan.
- **Tensors: a format and a part.** Each resource and expert array names
  its tensor's format (D-108: encoding, layout, shape in GGML's order,
  the encoding's non-default parameters, stacked matrices) and the part
  of it the entry holds; its bytes and readable bytes are exactly what
  the size rule gives that part. A tensor stored in several parts (MXFP8
  codes and scales, NVFP4's tensor scale, an EXL3 trellis and its
  vectors) is one entry per part, each with the tensor's format; which
  entries make one tensor is the spec's weight binding (role, tensor,
  part), which the component catalog checks, so the index has no closure
  rule of its own and no library-named families. The container dtype is
  informational: a dense tensor keeps its dtype and shape, every other
  part is `U8` bytes.
- **The spec is a document of its own,** `spec.json` (file role `spec`),
  listed and hashed in the manifest, not a manifest member. The spec
  already uses all eight levels of the strict JSON's nesting cap, which
  bounds every document and stays as it is; the artifact module comes
  before the spec module in the layers, so the artifact reader checks
  `spec.json` as strict canonical JSON within its own cap (4 MiB, the
  spec's) and leaves its schema to `spec/stored.h`; since the spec's
  JSON is canonical, the file's SHA-256 is the spec's digest, which the
  manifest (and so the artifact ID) covers and from which kept-state
  layouts and plan keys derive; and the manifest keeps its 1 MiB cap.
- **Where the spec lives.** An artifact carries the spec of the model it
  holds alone, every stage running from it (artifact index 0). A model of
  several artifacts (a pipeline's components, a target and its drafter)
  carries it in its version 1 composition, the stages' indexes counting
  the composition's components in their role order. A component may carry
  none (a drafter that reads its target) or a spec of its own.
- **Applied folds and relayouts** join v0's two transformations
  (`dedupe-identical` for ties, `expert-slice`): `fold` names a fold
  catalog entry (spec.h's names) and the tensors the importer applied it
  to; `relayout` names the layout tensors were losslessly relaid out
  from. The reader checks their patterns, that every tensor named is a
  resource (by name, not alias) or an expert array, and that a relayout's
  source layout holds the tensor's format and is not its own; the spec
  module refuses a fold outside the catalog, one not among the folds of
  every stage that runs from the artifact, so a component never applies
  one twice, and one naming no tensor those stages bind.
- **Folds are a stage's.** Each stage of the spec lists the folds its
  own artifact's tensors carry: its source container converter's (the
  mapping's, per container) and its importer's records. Not the model's:
  a composition's stages may come from different containers (a GGUF
  target whose converter folded its norms beside a safetensors drafter),
  and a model-wide list would treat the drafter's norms as folded.
  Stages that run from one artifact list the same folds. A binding to
  another stage's tensor carries that stage's folds.
- **The importer's identity** replaces v0's converter: name, version,
  build and the SHA-256 of the options it ran with. The model block names
  the source container in place of v0's representation families.
- **Compositions.** Version 1 keeps version 0's rules, names its
  importer, may carry `spec.json`, and keeps whatever files its pipeline
  has, possibly none (a target and its drafter have no model_index.json).
- **Versions.** The format version changes for anything a reader of the
  previous version would misread: keys, meaning, order, caps, the
  container or the profile's rules. New vocabulary in a field the reader
  matches against its tables (an encoding, layout, part, codebook, source
  container, transformation kind; a fold, against the spec module's
  catalog) needs no new version: an older reader refuses the artifact
  naming the rule (`repr` or `schema`), never misreads it.

**Context.** D-108 and D-109 asked for a format version whose manifest
names encodings independently of any kernel library, records layouts,
the spec, the folds applied and the importer's identity; until now v0
artifacts were mapped to formats at read time (`format_map.h`) and their
specs synthesized from compiled profiles (`SynthesizeV0`). The owner's
directions of 2026-10-09 apply: describe whatever is unambiguous and
correct, refuse only ambiguous, inconsistent or unsafe input; harden
content, not the filesystem.

**Consequences.** N3's fold catalog extends spec.h's names; N4's writer
writes this format deterministically and publishes it with one rename;
N5 re-imports every artifact. The M3 per-family binders read v0's
representation descriptors only (a v1 resource's is empty), so a family
reads v1 artifacts once it runs on the component engine, through
`spec/stored.h`; until its migration it keeps its v0 artifacts, and each
binder refuses a v1 artifact, naming its version (`model/v0_artifact.h`).
Moving folds from the model to its stages changed the spec's canonical
JSON, so every spec digest changed (the spec's version stays 1: no
artifact stored one before this format); a kept conversation the shared
runner recorded before it (only under its diagnostic switch, no family
being served by it yet) no longer matches its layout (`KeptLayoutId`
derives from the bound digest) and is discarded, never misread. A public surface (D-062): the product stays in the 0.x line, a
minor change.

*Amended 2026-10-15 (the owner's rule 11, "platform-specific work happens
at import").* The NVFP4 scale-atom layout's name is `scale_atoms` (its
structure), not `cutlass_scale_atoms`: no artifact had recorded the old
name, which v1 readers now refuse as an unknown layout. The first applied
`relayout` records are the native ModelOpt Qwen3.8 target's and MTP
drafter's routed experts, `split` to `scale_atoms` (engine-components.md,
"The scale-atom layout and the importer's expert relayout"): a relaid
table may stack matrices (a MoE's gate and up) that the source held as
separate tensors, and its matrices' tensor scales move to F32 [experts]
resources of their own; the bytes stay the source's. The same imports
record the importer's parameter folds (`norm.plus_one`, `ssm.a_neg_exp`;
D-108 as amended), chosen by the role each tensor binds
(`components::WeightRole::derived`), never by architecture; a mapping's
flag rule names the fold that replaces it (`ParamRule::unless_fold`), so
a stage that carries the fold never derives the value again. A folded
tensor's bytes are attested by no digest of their own: their correctness
rests on the importer (its fold transforms, by their tests) and the source
receipts the artifact records, as a copied tensor's does. The rename changes
the decode implementations' names and so their identities: v0 Qwen
calibration records and kept conversations recorded before it are not
reused (acceptable while serving moves to v1 artifacts only).

*Implementation extension, 2026-10-30:* dense MXFP8 matrices of whole scale
atoms use the same `split`→`scale_atoms` relayout record, including when a
source head permutation precedes it. No schema, encoding or payload-size
change is needed. Partial-atom matrices retain `split`; the existing
no-growth requirement remains in force (U7d).

*Clarified 2026-10-22 (U3 stored preprocessing).* The new transformation
vocabulary item `source-fold` has the same `{kind, fold, tensors}` shape as
`fold`, and records converter work already present in the source rather than
work done by this importer. The selected import dialect establishes it;
publication authenticates it with the original source receipts. The origins
stay distinct, including approval checks. Their exact union supplies a stage's
folds; the component catalog checks complete bound role/part coverage.
Serving no longer infers source folds from import mappings. Older readers
reject the unknown kind under the vocabulary rule above; affected artifacts
need new authenticated manifests/IDs, with source and payload parity retained.
Empty-fold artifacts require no refresh. No numeric semantics or format-version
fallback is introduced.

**Reopen if** a tool must read a spec without the spec module, a cap must
rise, or a reader needs a tensor's parts grouped without a spec (then an
explicit tensor key in the index).

## D-112: Kept conversations of the shared runner: a spill file per stage, record format version 2; the other version is refused, not migrated  (2026-10-09, status: proposed by M3.6's serving-adapter slice, for review with it; amends D-105's record (format version 2 beside version 1) and its file names (`slot-N.stage-S.state`); implements engine-components.md's "old kept state discarded rather than migrated" for the shared runner)

**Decision.**

- **A file a stage.** The shared runner's slot (engine/slot_lifecycle.h)
  holds one live state per stage (the target, then each drafter), each a
  region of its own with its own spill file. A conversation kept across a
  restart (D-105) by an engine-backed model (runtime/engine_llm.h) names
  them all: stage 0's file keeps D-105's name `slot-N.state`, stage S's
  from 1 is `slot-N.stage-S.state`, in the model's directory beside the
  slot's record and turn checkpoints, under the same rules (D-105, as
  amended on 2026-10-09).
- **Record format version 2** (`runtime/kept_record.h`): version 1's
  fields but the one file and its regions, which become `"stages"`, an
  array of 1 to 16 objects of exactly `file`, `device`, `inode`,
  `generation` and `file_bytes` (a stage's region's bytes are its file's).
  An extent's and a checkpoint range's `region` is the stage; each extent
  lies in its stage's file from offset 0. Every other field, the digest
  and the strict reading are version 1's. The layout identity is
  `model::KeptLayoutId`: the spec bound to its artifacts
  (`spec::BoundDigest`) and every stage's layout.
- **One version per model.** The reader takes both versions. A model
  holds a record to the version it writes (`Llm::KeptVersion`): the M3
  serving classes keep writing and reading version 1 until their family
  migrates and they are deleted; the engine-backed adapter writes and reads
  version 2. A record of the other version is refused at start like any
  record that does not validate: logged, its files removed, the
  conversation prefilled on its next turn. Nothing is migrated: a family's
  migration changes its layout identity anyway (its state is then the
  shared runner's), and another build adopts nothing already (D-105).
- **The checks**, per file: the start hashes each stage's file at the
  extents the record lists in it and refuses the record when any file is
  not the one named (identity, size) or its digests differ; adoption
  empties each file's unlisted extents; the keeper syncs and hashes every
  file before it writes the record.

**Context.** D-105's record named one spill file a slot because each M3
runner kept a slot's regions (a target's and a drafter's) in one live
state. The shared slot lifecycle (M3.6, D-107) gives each stage its own
live state and spill file, and its layout identity already changed
(`llmp-state-v2:`), so the record had to name several files. A durable
on-disk format is a D-016 public surface (D-062): versioned, refused when
not understood.

**Consequences.** The kept format has two versions until the last M3
serving class is deleted; then version 1's reader can go with a version
note in the CHANGELOG. A conversation kept by an M3 serving class is not
adopted by its family's engine-backed adapter (and the reverse) across the
migration: one prefill each, as after any build change. The product stays
in the 0.x line, a minor change (D-062).

**Reopen if** an upgrade must keep conversations across a family's
migration (then a reader that maps version 1's regions to stages for that
family's layouts).

*Amended 2026-10-17 (M3.6 review follow-up R1).* The last M3 serving class
is gone, so version 1's reader and writer are removed: a record of version
1 is refused (and its files discarded at start) as any record that does not
validate. Version 2's reader is unchanged, so its version number stays 2
(the owner, 2026-10-15: no compatibility with old records is owed in early
development).

## D-111: The project is llmpalooza (`llmp`), formerly jitLLM  (2026-10-08, status: accepted by the owner, 2026-10-08; renames every name D-062, D-063 and D-074 fixed; keeps D-056's v0 format identifiers until D-109's format replaces them)

**Decision.** The project is renamed from jitLLM to llmpalooza, a nod to
Lollapalooza for "all models, all containers, all the time". Prose says
llmpalooza (Llmpalooza at a sentence start); code, commands, paths,
packages and identifiers say `llmp`. The rename covers the C++ namespace
and macros, the `llmp` and `llmp-runtime` commands, the package, the
`llmp.service` unit and its user and group, `/etc/llmp/llmp.toml`,
`/var/lib/llmp`, the `LLMP_*` environment variables, D-062's extension
naming (an `llmp-` header prefix, an `llmp` body object), the `/llmp/v1/`
routes, the durable records' `format` strings, the spill marker, the
reference containers' image tags, and the owner's working paths
(`~/.local/share/llmp`, `~/.cache/llmp`, `~/src/llmp`). The repository is
`github.com/pmeenan/llmp`, and the package maintainer is
`pmeenan@llmpalooza.com` (the owner holds `llmpalooza.com`).

Two things keep the old name:

- **v0 artifacts.** `jitllm-artifact`, `jitllm-index`, `jitllm-shard`
  and `jitllm-composition` stay, as do the v0 writer's files under
  `docs/experiments/artifact-layout/` byte for byte: an artifact's ID is
  the hash of its manifest and its converter version carries `layout.py`'s
  hash, so renaming them would change every artifact's identity and force a
  re-import. D-109's format, which M3.6 introduces with a new format version
  and a re-import anyway, uses `llmp-` identifiers, and the v0 names leave
  with v0's reader.
- **History.** Commit messages keep the old name. Experiment records were
  renamed with the tree, so their paths, symbols and pinned SHA-256s
  (with the byte counts beside them) name the renamed files rather than
  the bytes measured then; Git history holds the originals. BP-F1's
  pre-registered inputs (`fp16-plan.json` and `bpf1-cases.txt`) keep
  their bytes, so their registered hashes still hold.

No public-surface version is bumped: nothing has been released or packaged
for anyone but the owner, so no client or installation depends on the old
names. Durable records written under the old names are not migrated; a
runtime refuses them as unknown formats and rebuilds them (kept
conversations expire, calibration is measured again). A non-empty spill
directory with the old `.jitllm-spill` marker is refused until it is
emptied; the owner's hosts had theirs rewritten.

**Context.** The owner chose the name before M3.6 so the new engine starts
under it. Files that pin another file's SHA-256 (the source lock's patches,
the experiment harnesses' copies, test fixtures) carry the renamed files'
new hashes.

**Reopen if** the name collides with an existing project or mark in a way
that matters for distribution.

## D-110: Apple, then Intel, then AMD: Intel GPUs are back in scope as a later platform  (2026-10-08, status: accepted by the owner, 2026-10-08; amends D-082's "Intel is out for now", meeting its reopen condition; sharpens D-026's order of ports; nothing is built for these platforms in M3.6)

**Decision.** The owner, on 2026-10-08: "Intel is out" was "for now".
After the initial work (M3.6's component engine and M3.5's resumed families), the
ports come in this order:

1. **Apple silicon**, on `mac` (Apple M5 Max, 128 GB unified memory);
2. **Intel Arc**, on `plex` (Intel Arc Pro B50);
3. **AMD**, eventually; no hardware is available yet.

An NVIDIA host running Windows is available for the operating-system port.
Each port gets its own decisions when it starts (D-026).

**Context.** D-082 kept Intel out to keep the first discrete round small.
D-107's component engine makes a backend a set of operation
implementations and per-encoding decoders under a backend-neutral IR, and
D-108's format ladder keeps every model running on hardware that lacks a
format, so a later platform costs a backend rather than a redesign.

**Consequences.** The core, the IR, the component catalog and the artifact
name no vendor and no kernel library (D-107). Apple's unified memory has
the Spark's shape (one budget, D-004); the B50 is discrete like the 3080 Ti
and reuses D-082's design. GGML's Metal, SYCL and HIP backends are kernel
sources to adapt under llmpalooza's dispatch; llmpalooza's own CUDA kernels are
not portable, so each port starts from the primitive fallback and the
decoders. features.md's platform rows and environment.md's hosts follow.

**Reopen if** the owner reorders the ports, or a port proves to need
something D-107's backend seam cannot express.

## D-109: A native importer reads containers and formats by capability and architectures through declarative mappings; the model spec lives in the artifact  (2026-10-08, status: accepted by the owner, 2026-10-08; implements D-009's owned import pipeline in the distribution; amends D-056's manifest with the model spec, encodings, layouts and applied folds (a new artifact format version, re-import, no migration; version 1 in D-113, whose manifest lists and hashes the spec as a document of its own, spec.json); replaces the per-checkpoint Python importers; changes how checkpoints are approved, not who approves them)

**Amendment, 2026-10-22 (explicit image component reuse).** Image pipeline
import accepts repeatable `--reuse-component ROLE=ARTIFACT_ID`. Before any
component publication, each selected role must exist in the planned pipeline;
its artifact must pass ordinary header/spec/index authentication and exactly
match the planned stored spec, tensor inventory (including encodings and folds),
architecture, container and complete declared archive source identities.
Source receipts compare by name, independent of ordering, with duplicates
refused. Unknown/duplicate roles, malformed IDs, absent receipts and mismatches
refuse; there is no fallback to repacking a selected component.

This explicitly selects previously published prepared weights. It relies on
their content-addressed publication and authenticated metadata, and does not
claim newly hashed source or prepared payloads. Nonselected components use the
ordinary source import, and the composition keeps normal publication and archive
provenance checks. Without this option, ordinary import is unchanged. D-122's
stored-topology re-import can therefore replace only changed stages and their
composition while retaining an unchanged text component.

*Amended 2026-10-26 (M3.5 review fix F9).* The match set adds the planning
mapping: image component artifacts (a pipeline's components and configured
spatial components) record the mapping that planned them and its version in
the manifest's importer, and reuse requires the plan's mapping architecture
and version, the plan's options digest, and no recorded fold, source fold or
relayout (a component plan copies whole tensors). A route, permutation or
relayout fix that keeps names, formats and the spec bumps the mapping's
version and so refuses reuse. Image component artifacts published before
record no mapping: they still open and serve, but are not reusable until
re-imported (their IDs change; specs and tensor inventories do not). The
importer's own version is not compared, so reuse survives releases.

**Decision.**

- **Native, distributed, no Python.** The importer is C++ in the
  distribution. Build-time tools may still use Python (D-010); nothing a
  user runs to import a model does.
- **Containers and formats by capability.** One reader per container:
  GGUF; safetensors with `config.json` (Hugging Face, including AWQ, GPTQ,
  ModelOpt NVFP4/MXFP8 and compressed tensors); diffusers pipelines, whose
  components become a D-089 composition; MLX; EXL3. Each normalizes
  every tensor to an encoding, a layout and a shape (D-108) and exposes the
  source metadata. Nothing in a reader is family-specific.
- **Architectures as data.** What cannot be generic is an architecture's
  tensor names and the semantics no metadata states (Gemma's `(1 + w)`
  norms, which GGUF conversion folds and Hugging Face checkpoints leave
  implicit; Qwen3.8's `A = −exp(A_log)`). Each architecture is a declarative
  mapping: tensor-name patterns to component roles, configuration keys to
  component parameters, and folds chosen from a fixed catalog compiled into
  the importer. A mapping cannot run code. Mappings and checkpoints are
  untrusted input, bounds-checked and validated (D-009).
- **The spec lives in the artifact.** The manifest records the model spec
  (pipeline kind, residual stream, side inputs, per-layer components and
  parameters, feature taps, heads), every tensor's encoding and layout, the
  folds applied (each stage's, D-113) and the importer's identity. The runtime validates the spec
  against its compiled component catalog and refuses what it cannot run.
- **Admission is a standard gate.** A checkpoint of a known architecture is
  supported once it passes logits and perplexity against a reference
  engine on a fixed corpus plus the state, spill and swap controls; the
  approved list is data, not a profile in code. The owner still approves
  which checkpoints model-support.md claims (AGENTS.md).
- **Permissive, and it trusts the environment** (owner, 2026-10-09: "I'd
  rather be permissive as long as the result is 'correct'", and "we have to
  trust the environment we are running on at some level and let the user
  handle filesystem-level access controls"). A reader accepts any input whose
  tensors it can describe unambiguously (trailing bytes after a data
  section, unscaled weights described by their dtype, per-tensor mixed
  encodings such as dynamic GGUF quantizations) and refuses only what it
  cannot describe correctly: inconsistent sizes or extents, overlaps,
  unknown encodings, path escapes. D-009's protection is content hardening
  (bounds, caps, fuzzing, never executing checkpoint code), not a walk of
  ownership, permissions, FUSE or device and inode identity, which the
  importer does not do (D-073 and D-105 relaxed the same way for the
  runtime's files, which are still created 0600/0700).

**Context.** M3 and M3.5 import through per-checkpoint Python scripts under
`docs/experiments/` with family-specific folds, and each runner admits one
checkpoint by profile equality, so a new size of a known architecture is a
code change and the import path is not something users can run. llama.cpp
meets the same limit with per-architecture tables in C++; llmpalooza keeps the
tables as validated data.

**Consequences.** Adding a model of a known shape is a mapping entry; a new
shape adds components (D-107). Today's v0 artifacts are re-imported once the
new format version lands. The importer, a parser of external input and the
writer of an on-disk format, takes the heavy path (workflow.md). M5's
importer milestone item becomes the extension of this one rather than its
start.

**Reopen if** an architecture's mapping needs logic a fold catalog cannot
express safely, or a container cannot be normalized without
family-specific code.

## D-108: Weights stay resident in their source encoding and decode on-chip; encoding and layout are separate; a fixed ladder handles formats the hardware lacks  (2026-10-08, status: accepted by the owner, 2026-10-08; amends D-056's representation descriptors (encodings named independently of kernel libraries, layouts separate); generalizes D-052's preserved-representation and bounded-reconstruction rules to every format; makes D-026's "vendor layouts as optional alternatives" per-target prepared artifacts)

**Decision.**

- **Encoding and layout.** A tensor's encoding is its numeric content:
  codes, scales, their formats and block geometry (Q4_K, NVFP4, MXFP8,
  EXL3 trellis K=4, BF16). Its layout is the byte arrangement: block
  interleave, scale placement, tile swizzle, alignment. The artifact names
  encodings independently of any kernel library and records layouts
  separately; a model may mix encodings tensor by tensor.
- **Resident weights never grow** beyond their source encoding. For a
  format the hardware lacks:
  1. a native kernel;
  2. on-chip decode (registers, shared memory) to a supported
     lower-precision path;
  3. a lossless relayout at import, only if no larger than the source
     (page alignment and declared over-read excepted);
  4. a lossy transcode, only as an opt-in per-alias quality flag;
  5. at worst, on-chip decode to BF16, accepting slower execution.
- **Decode never expands into device memory.** A decode-shaped product
  reads each weight once, compressed, and expands it on-chip. For prefill,
  whatever measures fastest on the Spark: on-chip tile decode where it is
  competitive, a transient expansion into funded workspace where it is
  faster (D-052's bounded reconstruction). Neither is ever needed for
  correctness or fit.
- **Decoders compose.** Each backend has a block decoder per encoding under
  shared tiling templates (vector, matrix, grouped), and fused kernels take
  a decoder per input, so mixed per-tensor encodings are optimized, not
  only supported.
- **Transforms run at import**, never at page-in (D-081): a target layout is
  a prepared artifact of its own. A relayout during the device copy is
  adopted only if measured free.
- **State has encodings too.** Quantized KV and other state are in scope
  for every model; a lossy state encoding is a per-alias setting, offered
  through presets or set by the owner, off by default.

**Context.** The owner, 2026-10-08: compressed residency is "key to
fitting some of the models in memory and keeping memory bandwidth in
check"; expanding on-chip is fine, but "in VRAM is a problem because decode
is memory bandwidth constrained"; a 4-bit packing must not grow to 16 bits
and stop fitting, and "a slower execution is the tradeoff". For prefill,
"the real decision is whatever is fastest given the memory bandwidth
constraints of the Sparks". v0's representation families are named after
kernel libraries (`ggml`, `exl3`, `plain`), and formats are hard-wired into
family bindings (Gemma2's Q8_0 paths, Qwen3.8's `Qwen38Mxfp8`). GGML's
cuBLAS path already expands one weight into pool scratch per prefill
product and frees it.

**Consequences.** A new encoding is a decoder per backend plus a layout
descriptor and runs every product shape before any tuned kernel. The
discrete `sm_86` target, which has no FP4 or FP8 tensor cores, is the first
proof (Qwen3.8's native NVFP4/MXFP8 tensors, checked product by product
against CPU references; the whole model does not fit the 3080 Ti). The
registry's selection (D-053) learns each encoding's crossover between
on-chip decode and transient expansion by measurement. The artifact format version changes
with D-109's.

**Reopen if** an encoding cannot be decoded on-chip at usable speed on a
target, or a measured case shows per-target artifacts costing more than a
relayout at page-in.

**Amended by the owner, 2026-10-15 (growth rule clarified).** The rule's
intent is that the bulk weights (products, experts, embeddings) stay in their
source encoding: no import may widen them (e.g. a 100B NVFP4 model stored as
BF16), which would stop it fitting or cost decode bandwidth. Small
per-channel parameters (norm weights, gates, decay constants such as A) may
be folded at import into a wider, ready-to-use form (e.g. F32 `1 + w`,
`-exp(A)`) when that removes run-time work, provided the imported model still
fits its target device with reasonable context and the growth is a negligible
share of the weights (Qwen3.8's folds: about 2 MB of 97 GB). Each fold is
recorded in the artifact (D-113) and chosen by tensor role, never by
architecture.

## D-107: One engine of shared components over llmpalooza's own graph IR replaces the per-family runners; optimizations land once  (2026-10-08, status: accepted by the owner, 2026-10-08; amends D-096's engine structure (one runner, one serving adapter per pipeline kind), D-028's and D-053's role of GGML (a kernel source, not the graph); implements D-068's rule that shapes extend build-time contracts; withdraws the owner's per-family transfer directive of 2026-10-07 and workflow.md's transfer rule; its migration gate is stricter than D-085's coarse speed check for M3.6)

**Decision.** The owner, on 2026-10-08, stopped the per-family transfer
work and directed the refactor now, before more families, formats or
platforms: "take the architecture hit as early as possible to make adding
new models, families and quants as easy as possible".

- **Components.** A component declares its graph fragment, weight roles,
  state contract (size, ranges, spill/restore, snapshot or truncation for
  rollback, adoption), batching capability (joined across requests or per
  owner), partitioning options with their traffic, the fusion patterns it
  takes part in, and a CPU reference. A model is a spec of components
  (D-109); families have no code of their own.
- **Llmpalooza's own graph IR and planner**, modelled on GGML's graph and
  taking the best of other engines. The IR names operations, tensors,
  encodings and layouts, never a vendor or library type. Fusion is a
  pattern rewrite over the generic graph, and component boundaries never
  block it; implementation selection stays D-053's. GGML is one source of
  kernels.
- **One runner and execution layer**: slot and state lifecycle, wave
  composition, prefill orchestration and decoding-mode orchestration (any
  number of drafters, D-068) derived from the components' contracts; one
  serving adapter per pipeline kind. Every pipeline (LLMs, encoders, image
  diffusion and VAEs, embeddings, decision models, later speech) uses the
  same building blocks.
- **Partitioning**: tensor, pipeline and expert parallelism with any number
  of splits and mixed (TP=2 × PP=2), over configured or discovered topology
  (D-019); the planner chooses the assignment that minimizes cross-device
  traffic, usually whole experts per device for MoE.
- **Optimizations land once.** The per-family transfer rule and M3.5's
  open transfer item are retired; each technique lands in its component,
  pattern or lifecycle piece ([engine-components.md](engine-components.md#retired-transfer-items)).
  Kernel-level work behind the per-operation contract continues meanwhile.
- **Migration gate.** Each family moves with its current implementation as
  the baseline: no more than 1% slower at worst, preferably at least as
  fast, solo and at its qualified cohorts; quality equal or better against
  its oracle; memory, state and swap controls unchanged. Bit-identity with
  the old code is not required. New models afterwards target 1–2% of the
  best competing engine, faster where possible.

**Owner clarification, 2026-10-12.** The original unquantized model is the
primary quality reference for prospective numerical improvements. Compare
candidate and migrated baseline to the same original reference; quantized
outputs need not equal original logits. Another
library's quantized implementation is a secondary compatibility/diagnostic
control, not an obligation to reproduce its rounding. Select the fastest
qualified implementation; do not unfuse, serialize owner products, force a
legacy kernel or add rounding solely to recover its bits. Declared source
precision and IR semantics, actual selected-expert execution, memory and
same-implementation state/restore contracts still hold. Freeze new quality
coverage and bounds before qualification; missing original-reference evidence
is explicit, and historical references/results are not silently rebased.
The [retrospective audit](experiments/m36-numerical-audit/README.md) records
candidate improvements and evidence limits. The matched 1% speed gate stands.

**Owner clarification, 2026-10-13.** Small memory use is preferred, not a
reference-relative acceptance ceiling: a worthwhile speed or quality benefit
may use more memory as long as the complete workload fits the hardware with
normal admission and lifetime guarantees. This supersedes D-085's ~1.1×
reference bound and M3.6's 0.5GiB peak-difference rejection for prospective
qualification; historical measurements and completed gates remain history.
Image dimensions and generation counts derive from requests and hardware
capacity, subject to model geometry and checked arithmetic, not limits inherited
from reference implementations or fixed diagnostic samples. Tiling is an
implementation choice; compare larger workspaces when they may be worthwhile.
The matched 1% speed gate, quality, source-encoding and restoration contracts
remain in force.

**Planning policy extension, 2026-10-17.** The canonical planning policy
accepts `compact_expert_min_rows <n>` for 1–65,536 rows. Its historical
default, 2,048, is omitted from canonical text, preserving existing stored
policy bytes and digests. The planner resolves this bound against the step
shape before lowering. The crossover is alias policy data, rather than a
backend-wide threshold. The additive syntax preserves existing valid
policies and public-surface versions under D-062.

**Context.** On 2026-10-08, about 35.5k lines were family-specific against
8.3k of shared skeleton; Gemma2's and Gemma3's runners differed by about 100 lines
and had drifted apart; slot-lifecycle methods were 80–99% alike across
families with no common interface; hyper-connections existed twice and MoE
three ways; the open transfer item held 128 cells for 47 techniques. The
2026-10-07 directive existed because duplicate implementations kept missing
work already done; the owner: "The correct fix is … to not have duplicate
implementations in the first place so we can optimize once and benefit
everywhere."

**Consequences.** M3.6 builds this, and M3.5 resumes its open families,
formats and pipelines on it as its first test. The old runner, serving
class and graph builder of each family are deleted when it passes the gate.
Kept-state layout IDs are bumped and old kept state discarded (D-105);
settings and calibration are re-keyed from family to spec (D-103). The 1%
gate needs matched, bookended timing able to resolve 1%, fixed before the
first run.

**Reopen if** a family cannot meet the gate on the shared engine without
family-specific execution code, or the IR cannot express a pipeline the
plan requires.

## D-106: A request's steps run on its driver, under a lease that counts them  (2026-10-06, status: accepted under the owner's direction of 2026-10-06 to remove the hot path's thread handoffs; amends D-048's thread roles and D-094's step path for a held request's steps; the device-execution provider's calls are also made by the driver for its own stream)

**Decision.** Within a request that holds its lease (M3's lease per
request), the paged node's driver runs each step itself: it queues the
job on the request's stream, records the step's fence through the
provider, and waits for that fence, sleeping toward the step's likely
end and spinning around it. No other thread is on a step's path. The
request's task still materializes and holds the lease, and still ends it;
the lease counts the driver's steps in flight
(`RequestChannel::external`, shared by the channel and the lease so either
may go first; raised before anything is queued, lowered once the fence is
seen complete) and is never released while that count is not zero,
whatever ends it (the driver's end, the task finishing, a cancellation,
shutdown). Only the driver ends a request's task between its steps (its
end, its wait's cancellation, its teardown); a step checks that the task
has not ended before it runs, so anything else that ended one would have
to stop the driver's next step first. A step whose end cannot be proven (its fence
not recorded, a query that fails as unknown or keeps refusing) keeps the
lease for good, and the stop reports it unproven (`Fault::kUnproven`), as
a quarantined operation's does. `NodeSettings::direct_steps` (default on)
keeps the task-and-lane path for comparison. Steps outside a request,
page-ins, evictions and swaps are unchanged.

**Context.** A step through the task crossed four threads (driver →
scheduler → device submission lane; device completion lane → scheduler →
driver) and on the Spark a sleeping thread takes hundreds of microseconds
to wake (RE-017), which D-094's anticipation hid only partly: a decode
step's round trip was 85–188 µs on the Gemma controls. The lease, not the
per-step operation, is what keeps a step's memory resident and
unevictable, so a count of the driver's own steps under it preserves
D-048's rule that nothing is released before its completion is proven.
The provider's tables are locked and its calls touch distinct streams and
fences, so the driver may call it concurrently with the lanes. A blocking
wait or a host-function signal at the fence would put a thread wake back
on every step, so the driver predicts the end instead: from when the step
began plus the device's own measured span (never from when it noticed the
end, which would carry an oversleep forward), the last eight steps each a
likely end, and at most 1 ms asleep at a time.

**Consequences.** On `spark-b`, the round trip fell to 6–11 µs; with the
per-wave scheduler calls removed from the Gemma runner (its double-counted
host-input charge, and the place check now skipped while the scheduler's
placement change count is unchanged, in every LLM runner), Gemma26 C1
decode went from 2.665 s to 2.590 s with identical tokens
([decode hot path](experiments/decode-hot-path/README.md)). The scheduler
and the lanes now sleep through a decode. A job's host part runs on the
driver, so host-only lookahead (`meanwhile`) overlaps only the device's
run. The step's wait begins before its launch, so a launch that blocks on
a full stream (RE-029) blocks the driver inside a wait the hang ladder
watches from its other thread; it cannot be cancelled there, so such a
hang reaches only D-102's rung 3. A cancelled step's wait does not return
until its fence is seen: a device that truly hangs goes to rung 3 after
the grace. Scheduler statistics no longer count a direct step as an
operation under the lease.

**Reopen if** a model's step must interleave with other work on its
stream from another thread, the provider's calls stop being safe from two
threads, or a measured case shows the prediction leaving the device idle
for more than a few microseconds a step.

## D-105: Conversations kept across a restart: named owner-only spill files, a hashed record per request slot, adopted only when everything validates  (2026-10-03, status: accepted at the owner's direction of 2026-10-03 (D-102, "a genuine hang should be recovered … minimizing data loss"); amends D-055's "spill files stay unnamed, private and deleted at startup" and its "no durable spill format"; a durable on-disk format, a D-016 public surface, so it is versioned and refuses what it does not read; record format version 2, a spill file per stage for the shared runner, added by D-112)

**Decision.**

- **What survives.** A request slot's conversation survives a restart of
  the service (graceful, a crash, or a hang's restart) when its whole
  state is on disk: spilled by the reclaim order, written back by a swap,
  or spilled at a graceful stop. Its slot's spill file is a named
  owner-only file instead of an unnamed one, and beside it a **record**
  describes it. A new process adopts the conversation, with its turn
  checkpoints, and its next turn restores the state exactly from the file
  instead of prefilling it again. State resident at a crash or a hang's
  exit is lost (its next turn prefills), and so is anything a record does
  not describe exactly.
- **Where.** `conversations/<artifact ID>/` beneath the spill role (created
  mode 0700), each file created 0600, opened for direct I/O (as amended
  2026-10-09, below, an existing directory or file is used whoever owns it
  and whatever its modes and links): `slot-N.state` (the slot's spill file), `slot-N.record`,
  `slot-N.turn-K.state` (its turn checkpoints, each a file of whole state
  pages). A model's directory is named by its artifact's ID.
- **The record, format version 1** (`runtime/kept_record.h`;
  docs/runtime-serving.md#conversations-kept-across-a-restart): strict
  JSON with every field required and nothing else, written whole by a
  temporary file renamed over it, ending with the SHA-256 of everything
  before it. It names the build that wrote it (version, commit and the
  executable file's device, inode, generation, size and modification
  time), the artifact and drafter, the runner's state layout (format
  version, context, drafter, each region's name and bytes), the slot,
  the spill file's identity (device, inode, inode generation) and size,
  each used 2 MiB extent with the SHA-256 of its bytes in the file, the
  conversation's tokens, speculation cursor, adaptive draft depth and last
  use (wall-clock), and each turn checkpoint with its file's identity, its
  pages and their digests. A record cut short or edited fails its digest;
  one of another build, model, layout or slot, past its retention, with a
  token outside the vocabulary or an extent outside the layout is refused
  whole; a file that is not the one it names or does not hash as it says
  is refused; a checkpoint that fails alone is left out alone.
- **A record exists only while its slot's state is wholly on disk** and
  nothing has written its file since. The driver removes it before
  anything may change the file or make the state live again (a restore, a
  swap bringing the model in, a clear, a discard), and queues a new one
  after a spill or a swap's write-back completes with the state settled (a
  verify's owed restore run first where nothing holds the stream). A
  keeper thread then syncs the files, hashes them (four threads) and
  writes the record unless the slot was invalidated meanwhile (a sequence
  number a slot), off the driver's path. So a crash at any moment leaves a
  record that describes its files exactly, or none, or one whose unsynced
  removal outlived the crash: its listed extents are checked at start,
  and adopting it empties every extent of the spill file it does not
  list (2026-10-04). The hashing is
  background work: its threads run at the lowest CPU and I/O priority,
  wait between extents while a swap or a prefill runs (and briefly after),
  and stop at the next extent once their slot is invalidated.
- **At start** the service reads each slot's record, checks it, hashes the
  files it names, and adopts what validates; everything else in the
  directory (refused records and their files, unadopted slots' files,
  other models' directories, stale temporary files) is removed, and the
  start logs each refusal and adoption (counts, never content, D-014).
- **At a graceful stop** (SIGTERM) the resident model's idle conversations
  are settled and spilled, and the keeper writes every record queued,
  while it makes progress; the service manager's stop timeout is extended
  as it goes. **At a hang's exit** (D-102's rung 3) the records already
  queued get at most 10 s; nothing new is spilled, since the device may be
  what hangs.
- **Retention and exposure.** This widens D-014's exposure, and the owner
  can turn it off: the records hold each kept conversation's tokens (its
  prompt text, recoverable with the tokenizer) and its spill and
  checkpoint files hold its KV state, on disk under the runtime's user
  (0600 files, 0700 directories), where before D-105 spilled state lived
  only in unlinked files and nothing outlived the process. What the
  runtime enforces: `[memory] retention_hours` while it runs (an idle
  conversation, and each turn checkpoint, past it are deleted with their
  files and records) and at its next start (by each conversation's
  recorded last use and each checkpoint's creation); `spill_budget_gib`
  counts adopted state; a budget of 0, or `[memory] keep_across_restart =
  false`, keeps nothing, and the directory is removed at start. What it
  cannot: while the service is stopped, or after a crash, kept files stay
  until the next start enforces retention, however long that is; a
  graceful stop (SIGTERM) spills and records every idle conversation still
  resident, so it writes to disk what a stop before D-105 discarded; and
  removing the package keeps them (purging it removes the default spill
  directory's `conversations/`; a spill directory configured elsewhere is
  the owner's to empty). Only the service keeps conversations: the serving
  commands spill to unnamed files as before and leave what the service
  kept alone.

**Context.** D-102's recovery escalates to restarting the process when
nothing less frees a hang; the owner asked that data loss be minimal. Spill
files were unnamed (O_TMPFILE) and nothing survived a restart (D-055: "no
code, configuration schema, public API or durable spill format is
introduced"). Hashing: base::Sha256 hashes about 360 MB/s a core on a GB10
(`spark-b`, 2026-10-03), so digests are computed off the driver's path and
in parallel, never on a spill's: a graceful stop measured 1.85 GiB hashed
in 1.5 s, a start's adoption about 1.2 GB/s.

**Consequences.** The kept files' format is a compatibility surface:
another version refuses them (they cost a prefill), and a change to what a
region's bytes mean bumps the runner's state-format version in its layout.
Another build, or this one rebuilt or reinstalled, adopts nothing (its
executable's identity differs), so an upgrade starts cold. Conversations a
crash leaves resident, or with a verify's restore owed while a cohort held
the stream, are not kept. The digests detect a torn, truncated, mixed-up or
corrupted file and any edit; they do not stop someone with the runtime
user's access, who could rewrite the record too; that is D-014's
permission check's job.

**Amended 2026-10-09** (the owner, after D-073's relaxation: "Relax it -
if the machine owner consciously changes permissions, that's on them").
The runtime's own kept files are no longer refused for their owner,
modes or links, here and for D-103's calibration records. What it
**creates** stays private (D-014): `conversations/` and each model's
directory 0700 exactly (not through the umask), every file 0600, the
calling user's. What it **finds** is used: a directory or file of another
user, with looser modes, with more than one hard link, or reached through
a symbolic link (followed, as D-073's amendment follows links elsewhere);
a model's directory the runtime cannot write keeps nothing that start
(logged) and is left as it is.
Each directory found departing from owner-only (`conversations/`, each
model's directory counting the files in it, `<state>/calibration/`) is
said once per start (`warning: ... used as found`) and listed by
`llmp doctor` (`storage.spill: kept conversations ...`, `storage.state:
calibration ...`). The writes stay non-destructive: a record or
calibration file is replaced by a temporary file renamed over its name
(a link there is replaced, never written through); a spill or
checkpoint file the runtime opens empty is a new file, whatever its name
was (a link or a file with other names is unlinked, never emptied: a
name's link count cannot be read together with the name, so emptying in
place could empty a file linked there meanwhile), while a file it holds
open (one it made, or one adopted) is written and cleared in place, as
any other name for it shows; a file is
made with `O_EXCL`, so a link to nothing is never created through. A kept file is pinned
before it is opened for I/O (a FIFO or device is refused unopened, including
one substituted during selection); the later open uses that same object,
even if its name changes. Exclusive creation retries a name that appears
meanwhile. A link to nothing is refused by name (`ENOLINK`), as the
configuration refuses one.
An adopted spill file is written in place, through a link if its name is
one: adoption first checks that the file reached is the one the record
names (device, inode, generation, size), so a link leads only to the
runtime's own file. The reopens that adopt it (a slot's spill files, its
turn checkpoints) compare the file they reach with the record's identity
again: a file put in a name's place after the start's check is never
adopted, read or written (a spill file's name then gets a new empty file
and the slot's adoption is refused; a checkpoint is left out), and a slot
whose name cannot be given a file at all (the directory closed to writes
since the start looked) spills to an unnamed file that run, said once. Once
reopened, the runtime holds the file itself; what happens to the names
after that is the machine owner's access control. **Unchanged:** every
integrity check of a record (build and executable identity, artifact,
layout, slot, retention, digests, each file's device, inode, generation
and size, version) and the adoption rules, which never rested on the
files' owner. One cost, accepted: a kept directory that is itself a
link is removed as the link when conversations are no longer kept, and
what it led to is left, since removal never follows a link. The
permission check this replaces was the only defence D-105 relied on
against someone with the runtime user's access (above); that is now the
machine owner's filesystem access control.

**Amended 2026-10-31 (M3.5, XXH3 integrity digests).** Extent, checkpoint-page,
and record digests in `llmp-kept-conversation` (`src/runtime/kept_record.h`)
and turn-checkpoint staging verification (`src/engine/checkpoint_file.cc`) use
128-bit XXH3 (`base::Xxh3_128`, 32 lowercase hexadecimal characters) instead of
SHA-256, computed inline with turn-checkpoint writes and verified before branch
mutation on restore ([evidence](experiments/m35-xxh3-integrity/README.md)).
Prepared artifacts retain SHA-256 under D-054.

**Amended 2026-12-23 (feature drafter restart).** Whole-branch entries
must preserve the drafter cells through the target prefix and the cursor
independently. Prompt catch-up can skip an already written anchor when
its input feature has rolled out. Persisting only cells below the cursor
lost that row on restart. The strict stage record adds `lag` (cell count
minus cursor) and `taps` (current and previous feature spans). Older
records are recomputed. Reusable prefix claims still stop at each
stage's settled count. The durability exception to the pressure rule
applies to the whole-branch entry. Intermediate turn checkpoints are
pressure-driven reuse caches.

**Amended 2026-12-19 (M6 R5b2f3, retired into the unified entry spill store).**
The per-slot spill files (`conversations/<artifact>/slot-N.state`,
`slot-N.stage-S.state`), `StateKeeper` (`src/runtime/state_keeper.{h,cc}`), and
the `llmp-kept-conversation` record (`src/runtime/kept_record.{h,cc}`) are
retired. One durable spill format remains: the entry spill store (`entries/`,
`src/runtime/spill_store.{h,cc}`, `src/runtime/entry_meta.{h,cc}`), unified on
per-stage `EntryMeta::stages` with `conversation`, `slot`, and `decoding`
fields for whole-branch conversation spills (snapshot-contract, past-/no-entry,
paused-request, and swap/eviction write-backs). Every durable entry is
digest-checked on restore with XXH3-128, gated by the device-agnostic spill
write budget (D-055 as amended 2026-12-17: value gate and capacity-proportional
bucket, charged and refunded authoritatively by `SpillStore`), re-adopted at
startup when `keep_across_restart` is true, and deleted at startup otherwise.
`conversations/.reasoning_sig_key` remains solely for encrypted reasoning
signature continuity across restarts; `platform/kept_files.{h,cc}` and
`engine::LiveState::RegisterSpill` remain as generic private-file and
engine-level pager primitives; in-process fallback per-slot spills remain
only when `entry_store_` is absent (non-service commands or
`spill_budget_ == 0`). At startup, legacy `conversations/<artifact>/`
subdirectories are removed (symlinks skipped; `.reasoning_sig_key` preserved).

**Reopen if** adoption's hashing costs a start too much on large states
(then keep per-extent digests incrementally), an upgrade must keep
conversations (then a cross-version reader), or shared-prefix entries
(M6) need their own records.

## D-104: Request slots follow memory up to a per-model cap at the measured knee  (2026-10-03, status: accepted at the owner's direction of 2026-10-03; the request-slot cap is one of D-103's settings; replaces the fixed four request slots of the Qwen3.8 and DeepSeek chat backends; adds a public configuration key, D-016)

**Decision.**

- **The cap.** A model's request slots (requests it runs at once, each
  its own conversation branch and native state, and as many idle
  conversations kept for reuse) resolve as D-103's settings do:
  `[models.<name>] max_slots` (1 to 16, a key compatible with schema
  version 2) overrides; otherwise calibration on the machine once it is
  built; until then the fallback, each model's measured knee: 4 for
  DeepSeek V4 Flash and Qwen3.8 Flash Next. The start logs the value and
  its source.
- **The knee** is where another slot stops raising the completed-token
  rate enough to pay for slowing every request. With plans warm (a
  second burst in one service), past four DeepSeek DSpark gains 9.3%
  then 2.6% with short prompts and nothing with long ones while each
  request decodes 24% then 12% slower, Qwen3.8 gains nothing at any
  width while each request decodes 36–48% slower, and a burst's median
  request completes later with eight slots than with four on both models
  ([request slots](experiments/request-slots/README.md#warm-plans)).
- **The most slots: 16**, the joined products' sixteen rows (sixteen
  one-row decode steps). DeepSeek with DSpark takes at most 8, a verify
  of at least two rows a request; a larger cap is lowered and logged.
  Wider joined products raise it; on this evidence they would not move
  the knee (a wave's cost follows its rows) and are not built.
- **Memory decides below the cap.** While its model is resident, a
  request joins its model's running requests only when the execution
  budget holds its prompt's state and what its peers' prompts have yet to
  take, free or freed through D-055's reclaim order (all of it or nothing,
  never spilling the branch the request takes); otherwise it waits first
  in the queue until a peer retires. A lone request always starts, and one
  arriving while its model is made resident joins as before. Under
  pressure the cohort shrinks as D-055 as amended set out (idle state
  spilled first, a member set aside only when none can go on).
- **A slot's fixed buffers are set up at start for the cap**: its verify
  snapshot and output staging, 15.8 MiB for Qwen3.8 and 4.2 MiB for
  DeepSeek with DSpark, measured. Its state, the part that grows, is lazy
  and reclaimable already, so lazy funding of the buffers is not built.
  Shared workspace is sized by what the widest wave measures at setup,
  not as a multiple of the slots (Qwen3.8: 6.80 → 1.53 GiB at four).

**Context.** The owner's plan item of 2026-10-03 ("Request slots sized by
memory"). Four slots had been fixed since the batching work; Qwen3.8's
workspace was four times a prefill chunk's activations, so its slots were
expensive (7.45 GiB fixed) though waves run only few-row shapes.

**Consequences.** The cap's calibration on the machine is D-103's work:
it measures the same knee (completed rate against each request's) per
artifact and device. DeepSeek's wave-form choice is costed to width 8:
widths 5 to 8 from each form's measured wave time (fallbacks for that
calibration), and a width whose verify is cut below a full one counts its
acceptance against the cut and is plain where the cut cannot pay (widths
6 to 8). Under severe memory pressure admission keeps waiting out of the
cohort at about the same rate (a matched A/B with Qwen3.8, 1.45 GiB of
state room: 0.6% lower rate, the median request 5.8% sooner). D-055's
reclaim order now takes, among its selections over each set of kinds,
the cheapest total expected cost to restore that covers a need, so a
small need takes a few stale plans and graphs rather than a whole idle
conversation (least recent use within a kind stays, but that an entry
larger than what is still needed gives way to a later one of its kind
that fits). A large cap costs plan building and plan memory: every new
wave composition is planned when first met, and more slots meet far more
of them, so planning goes on through a service's life and grows steeply
with the cap (Qwen3.8 over two bursts: 1.8 s and 210 MiB of plans at four
slots, 68 s and 2.7 GiB at sixteen; against a single cold burst's, the
second burst alone still planned about 3.6 s at eight and 28 s at
sixteen).

**Reopen if** joined products or kernels change a wave's cost per row
(then measure the knee again), or admission's estimate costs throughput
outside severe pressure.

## D-103: A model's settings resolve in three layers: derived default, calibration on this machine, owner override  (2026-10-03, status: accepted at the owner's request of 2026-10-03; applies to every model setting; extends D-096's `[models]` tables)

**Decision.** Users bring any model, so no setting is chosen for a named
checkpoint (owner, 2026-10-03: "generalize the defaults and allow the
user to override each imported config"). Every model setting resolves, at
registration, through three layers, later ones winning:

1. **Derived default**, from the artifact itself: architecture, tensor
   shapes and types, quantization format, the drafter's metadata, the
   checkpoint's own generation and template metadata. Never from a
   checkpoint's name or hash.
2. **Calibration on this machine**, for anything whose best value is a
   measured speed trade: prefill chunk rows, request-slot cap (the knee),
   DSpark/plain wave costs per width, draft depth and draft rows, Qwen's
   depth cost ratio and shared-wave depth, read alignment, progress
   floors, recompute cost for the reclaim order, and kernel schedules
   now chosen by hand-tuned tables (D2R, IQ2 pair, output-A, MXFP8 tiers).
   Measured at registration or first use, recorded under `roles.state`
   keyed by (artifact, device and driver, build) and re-measured when
   any changes; the current constants are the fallback until measured.
3. **Owner override**: any setting may be set in its `[models.NAME]`
   table, validated by a table-driven schema; unknown keys are refused.

The effective value of every setting and its source (derived,
calibrated, override, fallback) is logged at registration and reported
by a command. Quality-affecting choices (for example a non-bit-identical
prefill mechanism) keep their qualification rules (D-085) and remain
owner-overridable for exactness.

**Context.** An inventory (2026-10-03) found that besides `context`,
`prefill_chunk`, `speculation`, the floors, tokenizer and template, the
runtime's model settings are constants measured on DeepSeek V4 Flash or
Qwen3.8 Flash Next on one GB10, spread through `serving.cc` and kernel
tables; sampling defaults ignore the checkpoint's generation config;
reasoning markers are literal. Admitting new architectures beyond the two
runners is M3.5's family work; this decision governs how their settings
resolve.

**Reopen if** calibration proves too slow or unstable to run at
registration (then ship measured tables per hardware class instead).

**Landed (the schema, the record, its listing and the first calibrations).**
`[models.<name>]` is one table-driven schema (`config::ModelKeys`: each
key's type, range, the models that take it and the architectures that use
it), replacing the hand-written key list and composition refusal; every
setting the runtime had fixed is a key (sampling defaults, reasoning
markers, draft rows, DeepSeek's wave costs and output-A/HCA switches,
Qwen3.8's draft vocabulary, depth cost ratio, shared-wave depth,
joined-draft width and read alignment, the recompute cost, the image's
size and steps). Each model's `ModelSettings` resolves once before the
device node opens (`runtime/model_settings.h`), each value tagged with its
source and what it came from; derived today: the context within the
trained context (GGUF `<arch>.context_length`, `config.json`
`max_position_embeddings`), speculation from the drafter, DSpark's draft
rows within its `dflash.block_size`, sampling defaults from
`generation_config.json` or GGUF `general.sampling.*`, and the reasoning
markers from the vocabulary (`do_sample: false` reads as temperature 0,
greedy). A request's own sampling field still wins; an absent one takes
the model's default. That changes what some requests sample with:
DeepSeek V4 Flash's GGUFs keep temperature 1 and top_p 1 and the Qwen3.8
NVFP4 artifact keeps none, as before, but Qwen3.8's GGUF quantizations
keep the checkpoint's top_k 20 and top_p 0.95 (the UD-IQ3_XXS), which
now apply to requests that send neither: the checkpoint's intent, as
vLLM's `--generation-config auto` reads it. Every request that was valid
stays valid and no field or encoding changes, so
`llmp-inference-version` stays 1 (D-062). The floors are
resolved once onto the model rather than looked up per request. The start
logs every value with its source; `llmp-runtime settings [--json]`
lists them without the process lock or a device. New keys only, every
earlier configuration still valid, so `schema_version` stays 2 (D-062).
The calibration record is a new on-disk format,
`llmp-model-calibration-v1` under `roles.state/calibration/<artifact>.json`,
keyed by the artifact, drafter, device and driver
(`providers::DeviceIdentity`), build (its version, and for an
uncommitted or untracked tree the executable's size and time) and the
settings the measurements depend on (speculation, draft rows, prefill
chunk, request slots, the output-A/HCA prefill, the wave form; Qwen's wave
lanes, effective draft vocabulary, shared draft cap, joined-draft limit,
read alignment and uncalibrated depth-cost ratio, including override presence
for the calibrated chunk, slot cap and depth ratio); a stale
record is not used, a corrupt or foreign one refused, both re-measured,
and deleting the file resets it
([calibration](runtime-serving.md#calibration)). Measured passively from
first uses, nothing at startup: the floors (a third of the short-context
prefill and decode speeds), the recompute cost a token (the slowest of
three whole prefills of 8,192 tokens or more, scaled by each idle
conversation's tokens), DeepSeek's wave costs per
width (from steady, matched waves only; an uncalibrated width's first
waves, at most 32, alternate the forms, with no measurable throughput
cost) and Qwen3.8's depth cost ratio. A value is in force from the next
registration, never mid-service, so schedules stay independent of wall
time within a service. Prefill chunk rows and the slot knee need
controlled runs and keep their fallbacks (the record takes them); kernel
schedule tables (D2R, IQ2 pair, output-A, MXFP8 tiers) are not yet
settings; their calibration is a later milestone.

*Amended 2026-10-17 (M3.6 review follow-up R1).* The record's file is
`roles.state/calibration/<artifact>-<configuration>.json`, the
configuration 16 hex digits of the SHA-256 of the drafter and the settings
measured with (`CalibrationName`): two aliases of one artifact (another
drafter, other settings) each keep their record instead of replacing each
other's on every measurement. The device and the build stay out of the
name, so a record measured for another replaces its stale one in place;
the record an earlier build kept as `<artifact>.json` is removed when one
is written. Its format (`llmp-model-calibration-v1`) is unchanged.

## D-102: Limits come from real resources, not time or abuse caps  (2026-10-03, status: accepted at the owner's direction of 2026-10-03; applies across the runtime; amends how D-067's interpreter bounds, D-097's intake bounds and deadlines, and D-101's starting bounds are chosen; each affected limit is changed in its own reviewed task; a scheduling starvation bound added by the owner, 2026-10-20)

**Decision.** Llmpalooza is run locally by the hardware's owner, not offered
as a service, so maximum flexibility and capability come before
protection against abuse (owner, 2026-10-03: "Where possible, we
shouldn't impose time-based hard limits. Just RAM or other actual hard
limits … DoS is less important than giving them maximum flexibility and
capability … across the board").

- A hard limit exists only where a real resource requires it: memory
  (host, device, staging), disk, descriptors, a model's context or
  position table, an artifact's or format's own bounds, or arithmetic
  overflow. Its value follows that resource, measured or derived, and
  scales with the hardware where it can.
- No time-based hard limit stops legitimate work: no wall-clock caps on a
  request, a render, a generation or a job, and no work budgets chosen to
  bound CPU time. Long work stays cancellable by the client and between
  units, and progress is reported.
- Count caps that exist only to bound abuse (messages a request, stop
  strings, questions, queue length and the like) are removed or raised to
  what memory actually allows.
- Detection is not a limit: watchdogs that notice a hung backend or a
  dead peer are not tuned to cut off slow, healthy work. A genuine hang
  is recovered (owner, 2026-10-03): escalating as far as needed —
  cancel the stuck work, evict or reset the model, and restart the
  whole process if nothing less frees it — keeping data loss minimal
  (conversation state spilled or checkpointed where it can be), but
  recovery comes first. Connection hygiene that frees idle resources
  (idle keep-alive) stays where it costs the user nothing.
- Where a bound remains, it is configurable, documented with the resource
  it protects, and refusal messages name it. Owners may configure
  stricter limits, abuse-style ones included (for example when binding
  beyond loopback), but every default is permissive (owner, 2026-10-03).

**Context.** Earlier choices bounded work by time or count for abuse
resistance: the template interpreter's step and work budgets (worst case
about 6 s, D-067), the chat route's intake table (1 to 1,024 messages, 4
stop strings, a 64-request queue, a non-streaming deadline capped at 4
hours, head and body arrival timeouts, D-097), and similar starting
bounds in D-101. Those suit a public service, not a local owner, whose
agents may send long histories, big batches or slow, huge generations.

**Consequences.** An audit lists every such limit with the resource it
protects (or none) and a proposed change; each change lands in its own
reviewed task, with docs and tests. Memory-derived bounds stay, made
configurable. The privacy defaults (D-014: loopback and tailnet binding)
are unchanged; an owner who binds the inference endpoint elsewhere may
want abuse limits back, which configuration can provide.

**Applied 2026-10-03** (main agent, from the owner's answers above,
after an audit of about 70 limits):

- **Stalls:** the watchdog reports (log, health status, systemd STATUS)
  and does not fail a running request or refuse queued and new ones on
  its estimate. A confirmed hang (no progress of any kind: fences,
  lanes, page-in bytes) escalates: cancel the stuck work, reset or evict
  the model in place, then restart the process under its supervisor.
  The engine's fixed 10-minute patience becomes progress-based and
  configurable. Before a restart, state is spilled where possible, and
  spilled conversation state and turn checkpoints survive a supervised
  restart in owner-only files that the new process validates and
  adopts (D-014's protection and retention still apply). A unit that
  fails to start is retried rather than given up on.
- **Deadlines:** no non-streaming deadline and no queue-wait limit by
  default; both are optional knobs. Head and body arrival become
  inactivity timeouts. A reader that stops reading gets backpressure (its
  request pauses at a completed boundary) instead of a 30 s cut-off;
  its buffer is memory-derived.
- **Sizes and counts:** message, content-part, stop-string and queue
  counts are removed; body, render, JSON-value and response limits are
  derived from memory and the model's context; JSON depth stays a stack
  bound. The template interpreter's step and work budgets become
  cancellation points, not caps; its memory and depth bounds stay.
  Node configuration drops the 16-model and generic 1M-context caps.
- **Kept:** retention expiry with its 24-hour default (7 days by D-055's 2026-10-20 amendment; the runtime's `retention_hours` default is 168; the owner's
  configurable cache timeout, 2026-10-02), idle keep-alive, descriptor
  and memory bounds, format and arithmetic bounds, Jinja2's own
  `MAX_RANGE` refusal, and wire-protocol value ranges (TypeSafe's option
  and level counts). No automatic abuse profile for non-loopback binds;
  the knobs exist for owners who want one. Longer media (audio past an
  encoder's window) is split, not refused. M4's cluster limits are
  revised the same way before M4.
- **Landed (intake, deadlines, template, configuration; the hang
  recovery follows):** `[client]` gains `queue_wait_seconds`,
  `stall_action`, `idle_seconds`, `request_inactivity_seconds`,
  `write_inactivity_seconds`, `hang_seconds`, `request_memory_bytes`,
  `max_body_bytes` and `stream_buffer_bytes`; `max_connections`,
  `max_queued` and `deadline_cap_seconds` become optional (absent: no
  limit, or the descriptors'), and the old ranges widen to the types'.
  Requests' host memory is one pool, the request memory, charged by what
  each request really holds (bodies as they arrive, parses, queued
  requests, renderings, tokenizations, stop matchers, unread output as it
  grows, responses), refusing before the work (413, or 503 to retry). Only
  a 256 MiB floor is set apart beside the memory guard's margin; past it
  the driver charges request memory to the catalog's budget through the
  reclaim order like any other need (it displaces caches and idle state,
  D-055, and is never reclaimed itself) and gives it back as requests end,
  so the state room is not cut up front (the owner, 2026-10-03);
  `request_memory_bytes` is an optional cap. A paused reader that keeps
  queued requests waiting yields its place, parked until its client reads,
  and continues from its kept state. Until hang recovery
  lands, a confirmed hang (nothing moving for `hang_seconds`) exits for
  the supervisor to restart the process. Every earlier configuration
  still parses, so `schema_version` stays 2; requests that were valid
  stay valid, so `llmp-inference-version` stays 1 (D-062). The values
  and what each protects are in
  [runtime-serving.md](runtime-serving.md#the-chat-route).
- **Landed (hang recovery, 2026-10-03):** the engine's fixed patience
  (cancel after 10 minutes, abort after 10 more) is progress-based: a
  driver's wait (a program, a request's lease, a step) watches the node's
  progress count (every lane's completion published: fences, reads and
  writes, VMM operations; and its waits ending) and asks its patience. In
  the service one hang ladder (`runtime/hang_ladder.h`), fed by the chat
  route's beats and the node's progress, confirms a hang when work under
  way (a unit, or a node wait between units) has made no progress of any
  kind for `hang_seconds` and its unit has passed its allowance (so a swap
  from a slow disk, which keeps landing reads, or a long prefill chunk,
  allowed its expected time, is never one; the driver's long CPU work,
  a rendering or a tokenization, beats a pulse that counts too; a
  graph's capture runs inside a device job, covered by its unit's
  allowance), and escalates, logging each rung with why: **rung 1**
  the driver's node wait cancels the request it waits for, or its CPU work
  is asked to stop at its next cancellation checkpoint; **rung 2**, once
  that drained (the driver moved again and no storage operation submitted
  before the cancellation is still in flight: a read a drive holds is not
  ended by its cancellation, though the wait that needed it returns), the
  requests that needed the work fail (503 `backend_hung`) and the model is
  reset in place (its stream fenced, every slot the failure may have
  touched discarded, spilled ones kept, the cohort's fault lifted, plans
  and graphs dropped, its weights and kept state evicted for a whole
  reload), and the service goes on; **rung 3**, when the cancellation does
  not drain within `min(hang_seconds, 60 s)` (a read still in the drive, a
  device that hangs, CPU work that never reaches a checkpoint), when a
  model hangs again before serving a request since its last reset, or when
  rung 2 fails: the records already queued get 10 s, then the process
  exits (status 1) for its supervisor. Conversations survive the restart
  under D-105. `llmp.service` no longer gives up on a failing start (no
  start limit; restarts back off from 5 s to 30 s, short because systemd
  255 never takes the back-off back while the unit runs), and its start (5 minutes) and
  stop (90 s) timeouts are extended while the start registers and adopts
  and the stop spills and records, so healthy slow work is not cut off.
  `[client] hang_seconds` keeps its key and default; `schema_version`
  stays 2.

**Amended by the owner, 2026-10-20 (scheduling starvation bound).** Work
from concurrent streams on one resident model is scheduled for aggregate
completion: the fastest measured prefill chunk and mixed prefill+decode
waves, not fair time-sharing or decode cadence. A starvation bound keeps
every admitted request's next unit (a prefill chunk or a decode step) from
waiting longer than a configurable bound, default 60 s, measured in
calibrated unit costs, not clock reads. The default is a judgment (D-085),
not a measurement: a fifth of the shortest named client's 300 s idle
timeout (Claude Code's and Codex's), leaving room for a long chunk after
the bound is reached. Keepalives already count as traffic for those
timeouts, so the bound mainly protects clients that wait silently
(non-streaming requests) and keeps the worst inter-token gap finite. It is
not a time cap under this decision: it reorders work and never refuses,
cancels or shortens a request, and keepalives continue while a request
waits. Request classes (D-042's priority, M6) may order work only within
the bound, never past it. Waits between models stay D-050's and D-019's
(run to completion, then a swap). The bound replaces the unit-count bounds
of `src/scheduler/cohort_schedule.h` (a generation waits at most one prompt
unit; a prompt ages in after 12), which stretch with chunk length.

## D-101: Decision models through the Jev/SystemOne API, multimodal file inputs with each family's bring-up, and OpenAI-shaped media generation routes  (2026-10-02, status: accepted at the owner's request of 2026-10-02, with the owner's answers that day on DeepSeek V4 Flash Vision-Exp, the audio carrier, confidence and the TTS testbeds; scope and plan only, nothing built; moves D-042's file inputs from M10 to M3.5 and M4; makes decision heads an exception to D-044's classification deferral; schedules the image-output API features.md left unscheduled; adds public routes, D-016)

**Decision.**

- **Decision models: `POST /v1/systemone`, wire-compatible with TypeSafe's
  Jev/SystemOne API.** That is the API decision-model clients already
  code against: TypeSafe's SDKs (Python `typesafe-sdk`, npm
  `@typesafe-ai/sdk`, MIT) with a base URL, gateways (Vercel, OpenRouter,
  Pydantic AI, LiteLLM's Jev classifier) and Cloudflare Workers AI's Clef.
  The contract is TypeSafe's OpenAPI 3.1 spec (`api.typesafe.ai/openapi.json`,
  version 0.2.0 on 2026-10-02, copied and hashed at entry):
  - **Request:** `model`, `state` (string or JSON) and `questions` keyed by
    ID, each `noul`, `choice` or `score` with `instructions` and
    `criteria`.
  - **Response:** `answers` keyed by ID, `usage` and the resolved `model`.
    `confidence` uses TypeSafe's published formulas.
  - **Extensions:** `images` and `videos`, as Clef's reference and Workers
    AI accept them.
  - **Starting intake bounds:** Workers AI's limits (1–64 questions, 2–255
    options, 2–10 score levels, at most 4 images).
  - **Errors:** TypeSafe's statuses (401, 422, 429, 529) and the 422 body.

  The test models are Cloudflare's **Clef**
  (`Cloudflare/clef@2f3de3dd85f379784083b0814d997ab627200f0c`, Qwen3.8-27B
  backbone, 128M-parameter joint schema head) and **Clef-flash**
  (`Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6`,
  Qwen3.5-9B backbone, 122M head), both Apache-2.0.
  *Added 2026-10-09 (owner):* **Clef-Omni**
  (`Cloudflare/clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b`,
  Apache-2.0), post-trained from Qwen3-Omni-30B-A3B-Instruct: the
  mixture-of-experts thinker with its vision and audio encoders and a
  joint schema head of the same kind (the talker and code2wav weights it
  ships are unused). Its states may carry audio as well as images and
  video; how audio travels on the Jev wire is settled at its bring-up,
  with the same reference-oracle comparison as Clef's.
  - **Oracle:** their reference `joint_schema_model.py` on transformers
    5.10.2, in BF16, compared per-option probability.
  - **Same-format comparator:** ggml-org's Clef GGUFs on llama.cpp, text
    only, once PR #29831 merges.
  - **Execution:** a decision program is one prefill with no retained
    state. It exposes the final-norm hidden states of every position, not
    logits. The head reads them together with the output-head rows of each
    option's tokens, and answers every question of a request jointly.
- **Multimodal file inputs land with each family's bring-up, not at M10.**
  - **What:** images (several per request), video files and audio files.
    Live streams stay deferred (D-042).
  - **M3.5:** Qwen3.8 Flash Next (images, video), every M3.5 checkpoint
    whose pinned files carry an encoder, Clef's and Qwen-Image's Qwen3-VL
    vision path, DeepSeek V4 Flash Vision-Exp, and an audio carrier.
    DeepSeek V4 Flash 0731 is text-only, so Vision-Exp is a separate
    checkpoint. The owner keeps it; V4.1 Flash follows. No pinned
    checkpoint keeps an audio encoder, so the carrier is a separate
    model, Gemma 4 E4B-it (owner, 2026-10-02).
  - **M4:** GLM-5.3 Flash (images, video) and DeepSeek V4.1 Flash
    (images).
  - **Wire forms:** Chat Completions `image_url`, `input_audio` and vLLM's
    `video_url` on the existing chat route in M3.5. Responses and Messages
    image inputs follow when M5 builds those protocols, and Ollama's
    `images` in M10.
  - **Fetching:** inline data only. Fetching remote URLs is off by default
    (D-014 privacy, request forgery).
- **Media generation: OpenAI's routes, as the local engines serve them.**
  - **Images:** `POST /v1/images/generations` and `/v1/images/edits` for
    Qwen-Image-2.1.
    - Output is `b64_json`.
    - Edits are accepted as multipart `image[]` and `mask`, and as the JSON
      `images[]` form Codex sends.
    - `size` is width×height. Streaming uses a `stream` and
      `partial_images` subset.
    - Extension fields follow vLLM-Omni: `negative_prompt`,
      `num_inference_steps`, `guidance_scale` and `seed`.
  - **Video:** `/v1/videos` asynchronous jobs, in the shape vLLM-Omni,
    SGLang and LiteLLM kept after OpenAI shut its own down on 2026-09-24,
    for MiniMax H3.
    - Routes: create, retrieve with status and progress, download the
      content, list, and delete (which cancels).
    - They run on D-041's job machinery. Generated media is kept only
      until it is fetched or expires (D-014).
  - **Speech:** `/v1/audio/speech` in OpenAI's shape.
    - **Testbeds (owner, 2026-10-02):** Breeze-TTS-2
      (`BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4`)
      and Kokoro-82M
      (`hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987`).
    - **Mapping:** `voice` names a configured voice. `instructions` is
      Breeze's voice design and direction. Breeze's reference-audio
      voice cloning takes the reference clip and its transcript as
      extension fields.
    - **Output:** whole files or streamed audio (`stream_format`).
  - **Coding agents, through MCP:** these clients cannot point their
    built-in image generation at a local server (Claude Code and OpenCode
    have none; Antigravity and Cursor are hosted only; Codex's is gated on
    OpenAI authentication). So an optional **MCP media server** carries
    image and video generation into their chats. It runs as a separate
    process calling the front door (D-005; D-042 keeps tool execution out
    of the runtime) and returns MCP image content with the saved file's
    path.
  - **Not adopted:** the Responses hosted `image_generation` tool (no
    client sends it to a custom provider) and `/v1/images/variations`
    (retired).
- **Further compatibility surfaces (owner, 2026-10-02),** each in the
  milestone that builds its protocol or model:
  - **M3.5, with the image routes:** Stable Diffusion WebUI's
    `/sdapi/v1/txt2img`, `/img2img`, `/sd-models` and `/options`, for
    Open WebUI, SillyTavern and LibreChat. Also images in chat responses,
    as OpenRouter's `message.images` and `delta.images` (D-046's
    vocabulary), so a chat request to an image model returns its image
    instead of a refusal.
  - **M3.5, with the audio carrier:** `POST /v1/audio/transcriptions` in
    OpenAI's shape (multipart file; text, JSON and subtitle formats;
    streamed text deltas), for Open WebUI's and LibreChat's voice input.
  - **M5, with the front door:** Google's Gemini API (`v1beta/models`,
    `:generateContent`, `:streamGenerateContent?alt=sse`,
    `:countTokens`; image `inlineData` in and out), for Gemini CLI and
    the google-genai SDKs through their base URL. Off loopback, Gemini
    CLI requires HTTPS (D-065). Antigravity cannot be pointed at it.
  - **M5, with the front door:** fill-in-the-middle code completion:
    - `suffix` on `/v1/completions` and on the Ollama profile's
      `/api/generate`;
    - Mistral's `/v1/fim/completions`;
    - llama.cpp's `/infill`.

    It serves Continue, Tabby, Twinny, llama.vscode and Zed's edit
    predictions, on models whose tokenizers carry FIM tokens, confirmed
    at entry.
  - **M10, with embeddings and reranking:** the request shapes their
    clients send: Hugging Face TEI's `/embed` and `/rerank`, Cohere's
    `/v2/embed`, Ollama's `/api/embed`, and the Cohere (`/v2/rerank`)
    and Jina (`/v1/rerank`) shapes behind D-044's routes.

**Context.** The owner asked for this on 2026-10-02, after Cloudflare
released Clef (2026-09-30) and called it fully Jev-API compatible.
Research that day:

- **TypeSafe's API:** schema, SDKs and gateways.
- **Clef's reference against TypeSafe:** Clef's weights differ from their
  base models in the linear projections (merged adapters). Its
  `confidence` is the top probability rather than TypeSafe's formula, it
  echoes the requested `model`, and it answers questions jointly, where
  TypeSafe documents them as independent.
- **Which planned models take which media:** Qwen3.8 (Flash Next and 27B)
  and GLM-5.3 Flash take images and video; DeepSeek V4.1 Flash takes
  images; DeepSeek V4 Flash 0731 and the large GLM-5.3 are text-only.
- **How clients generate images:** see the last Decision bullet.

The facts and sources are in [m35-families.md](m35-families.md#media-inputs-decision-models-and-generation-apis).

**Consequences.**

- **Plan:** M3.5 gains three scope items (decision models, file inputs,
  media generation routes) with exit criteria. M4 gains its two models'
  vision. M5's front door gains the Gemini API and fill-in-the-middle.
  M10's pooled outputs gain their clients' request shapes, and its
  file-input item reduces to text resources and the Ollama profile's
  `images`.
- **Heavy path:** every new route is a public interface, and every media
  decoder parses untrusted input.
  - Byte, pixel, frame and duration bounds are fixed before anything is
    decoded.
  - Decoders are chosen under D-017 and D-080; a video demuxer may land in
    the optional copyleft tier.
- **Acceptance:** encoder outputs and the language model's teacher-forced
  logits on image, video and audio prompts, against the same-format
  reference with preprocessing matched to its pinned processor. Decision
  answers are judged on per-option probabilities.
- **Paging:** encoders and decision heads are components of a composition
  (D-089), paged and released like other extents. Encoder outputs are
  request state.
- **Batching:** decision requests batch like other requests (M3.5).
  Image generation also batches compatible phase work across independent
  requests (owner, 2026-10-03), preserving each request's size, seed,
  guidance, step count, edit inputs and cancellation state. Different
  lengths and sizes form compatible groups; admission follows memory.
- **Versioning:** new routes are additive under D-062 and D-100: they
  keep `llmp-inference-version: 1` unless one breaks an existing
  profile, and each adds its CHANGELOG line.

**Reopen if.**

- TypeSafe's spec changes incompatibly, or Clef's reference diverges from
  it in ways clients notice.
- A named client needs remote media URLs.
- A coding client opens its built-in image generation to custom endpoints;
  then serve it directly as well.
- A planned checkpoint's encoder needs live streaming.

## D-100: Literal Completions expose target likelihoods through OpenAI echo/logprobs and vLLM prompt_logprobs, including zero-token scoring  (2026-09-30, status: accepted by the owner's explicit API authorization; adds a bounded inference route to D-097; establishes inference surface version 1 under D-062; its fixed score-row, top-score and response bounds replaced by context- and memory-derived ones under D-102, 2026-10-03, runtime-serving.md)

**Decision.** Add non-streaming `POST /v1/completions` for one raw text
prompt or one exact token-ID sequence. Apply no chat template. Honor legacy
OpenAI `echo` and integer `logprobs`, and vLLM's `prompt_logprobs` and
`max_tokens: 0` convention. A request with zero generated tokens returns
supplied-token scores when requested, even with `echo: false`; a one-token
echo request also supports the pinned lm-evaluation-harness parser.
Probabilities are natural logarithms of the unfiltered target distribution,
independent of temperature, top-k/top-p/min-p and draft proposals. Return
the supplied token's score even when it is outside the requested top scores.
Never substitute a top token's probability or silently truncate a prompt.

Exact token IDs acquire no BOS or EOS. Text `add_special_tokens` follows
the tokenizer's add-BOS policy, without duplicating an explicit BOS or
adding EOS. The first supplied token has no preceding distribution and
its score is null. Empty text requires an enabled BOS; otherwise it is
refused. A scored text prompt that normalizes to different decoded text
is refused with a suggestion to use exact IDs. Rolling windows and BPE
continuation boundaries are the client's explicit responsibility.

**Consequences.** The first scorer reuses the existing one-row target
execution contract and reduces each completed vocabulary row immediately.
It retains full recurrent state and, where speculation is configured, the
drafter's injection. It does not change target arithmetic, model admission
workspace or context ceilings. Scoring has decode-like throughput and
does not exercise large prefill tiles; it is not evidence for a changed
2,048-row attention implementation. Each target step advances the existing
watchdog, and cancellation retires completed work before releasing the
request. Retained score rows and response bytes follow context and memory
(D-102); larger evaluations use explicit windows.

Independent literal requests join each model's native cohorts alongside
chat requests (owner, 2026-10-03). Prompt scores still use one-row target
work, interleaved with peers; generation joins plain or speculative waves.
Scores, decoder offsets and response state remain funded while a model
switch pauses the cohort and survive its exact continuation. This adds no
multi-prompt wire shape or inference-version change.

The response carries the legacy parallel arrays and vLLM's ID-keyed prompt
score objects. A terminal generated stop token retains its probability
and usage count while its text is omitted; stop strings truncate text,
not the already emitted token metadata, matching the vLLM consumer contract.
Partial UTF-8 tokens share decoded-character offsets and are flushed at
the prompt/output boundary. Token-ID labels are available to distinguish
byte tokens whose individual decoding produces the same replacement text.

`llmp-inference-version: 1` advertises the bounded inference subset.
This establishes the previously unnumbered inference surface, and adds
compatible fields/routes to the unreleased 0.1 product; it does not break
the existing chat request/response profile or require a product bump.
Streaming literal completions, batched prompts, embeddings and distribution
restrictions remain refused. Authentication, CORS and the other M5 routes
remain under D-097/M5. The [runtime contract](runtime-serving.md#literal-completions-and-likelihoods)
records the exact fields and bounds.

**Reopen if.** An evaluation needs faster tiled scoring, wider score/output
bounds or streaming/multi-prompt completions. Extend the runner only with
explicit workspace, state, cancellation and same-history numerical controls;
do not silently replace the one-row likelihood path with another precision
or a sampled/filtered distribution.

## D-098: Distribution: the `.deb` is primary; an OCI image built from the same `.deb` is secondary, with documented run flags; Homebrew or `.pkg` and winget or MSI follow their ports  (2026-09-29, status: accepted at the owner's request of 2026-09-29 (the portability slice), for review with it; decision only, nothing built; specializes D-027's native package managers and its container-only reopen condition; D-074's package unchanged)

**Decision.**
- **Primary: the `.deb`** of D-074, from the signed apt repository M10
  publishes (D-027). It is the configuration llmpalooza is built and measured
  for: the systemd unit with its sandbox, `LimitMEMLOCK=infinity` and
  `Delegate=` for confined jobs in delegated cgroups (D-074); direct
  io_uring submission and `O_DIRECT` reads on the storage roles (D-034),
  which the unit does not filter; the host's NVIDIA driver.
- **Secondary: an OCI container image, built from the same `.deb`.** The
  image installs the release's `.deb` into an Ubuntu base matching the
  package's `libc6` floor, so the binaries, notices and SBOM are the
  package's, byte for byte; the image adds nothing to what runs. It
  serves (the runtime process); the host keeps the driver. It is offered
  because DGX OS ships Docker and NVIDIA's container toolkit, so a Spark
  can run it with nothing installed. The documented run flags:
  - **seccomp: a profile that allows the `io_uring_setup`,
    `io_uring_enter` and `io_uring_register` calls.** Docker's default
    profile blocks them since 25.0 ([moby#46762](https://github.com/moby/moby/pull/46762),
    merged 2023-11-02; [moby#47532](https://github.com/moby/moby/issues/47532),
    closed as not planned, 2024), and without io_uring the storage
    provider refuses to start. Llmpalooza publishes that profile (Docker's
    default plus these three calls) beside the image; `seccomp=unconfined`
    is not the documented flag.
  - **memlock:** `--ulimit memlock=-1:-1`, as the unit's
    `LimitMEMLOCK=infinity`.
  - **GPU:** `--gpus all` (or the toolkit's CDI device,
    `--device nvidia.com/gpu=all`), through NVIDIA's container toolkit;
    the driver stays the host's (D-072's probe judges it).
  - **Storage:** the data roles bind-mounted from the host's own
    filesystem (`-v /var/lib/llmp:/var/lib/llmp`, and every other
    role path the configuration names), since direct I/O and the role
    checks refuse overlayfs (D-073, D-074); the configuration mounted
    read-only at `/etc/llmp`.
  - **Network:** `[client] bind` names the container's addresses
    (`"loopback"` is the container's own loopback), or the container uses
    the host's network (`--network host`), which keeps the default
    loopback and tailnet binding (D-097) meaning what it does on the host.
  In the container there is no systemd and no delegated cgroup unless the
  operator provides one, so jobs (import, install) do not run there: the
  runtime already warns and carries on without them (D-074), and imports
  run through the `.deb` or another host. The container is a
  convenience, not a second supported configuration: support claims,
  measurements and the release checks name the `.deb`.
- **Later, with their ports** (docs/portability.md; D-026, D-082):
  Homebrew or a signed `.pkg` on macOS, winget or an MSI on Windows. None
  is built or designed until its port is undertaken.

**Why.** D-027 chose native package managers, and the `.deb` is where
llmpalooza controls what the performance depends on: io_uring and direct I/O,
unlimited locked memory, the unit's sandbox and job containment. A
container image is the other common way to run inference servers, and on
DGX OS it costs a user nothing to try; building it from the `.deb` keeps
one set of binaries, notices and dependencies instead of a second build.
The seccomp gap is real and silent (io_uring fails with EPERM inside a
default container), so it is written into the run flags rather than left
to a support thread.

**Consequences.** M10's packaging item gains the image, its seccomp
profile and its documented run command beside the apt repository
(plan.md); features.md records both. An image check (the image built from
the release `.deb`, started on a Spark with the documented flags, a model
paged in and one request served) joins the release checks when the image
is built. Nothing changes now: no image, profile or command exists yet.

**Reopen if.** Users need the container to be a supported configuration
(then it needs its own measurements and checks, and jobs a place to run);
Docker's default profile admits io_uring again, or DGX OS stops shipping
Docker or the container toolkit; a port starts and its package manager is
chosen; or the primary platform stops being Debian-based (D-027).

## D-097: M3's chat route: `[client]` binds loopback and the tailnet by default, a strict OpenAI subset with fixed intake bounds that ignores unknown fields by name, persistent connections on an event loop, one request at a time behind a bounded queue  (2026-09-28, status: accepted by the owner, 2026-09-28, as amended, with authentication optional on every binding confirmed; adds configuration keys and an HTTP API, D-016 public surfaces; fixes D-073's `[client]` table to its four keys; amended by the owner on 2026-09-29: a progress watchdog and scaled non-streaming deadlines replace the fixed request deadline, adding two `[client]` keys and two model keys; with the owner's note on D-014, amends D-014 and D-045's rule that a non-loopback binding needs credentials; otherwise a subset of D-040's and D-045's M5 contract; its fixed intake bounds, queue, timeouts and deadlines replaced under D-102, 2026-10-03: limits from memory, descriptors and the model's context, inactivity timeouts, backpressure, stalls reported, and the rest owner options, [client] keys added, runtime-serving.md)

**Decision.** With models configured (D-096), the runtime service serves
[runtime-serving.md](runtime-serving.md#the-chat-route)'s chat route. The
M3 chat-route slice proposed a loopback-only route that refused unknown
fields and closed every connection; the owner's review (2026-09-28)
amended it to what follows.
- **Listener.** `[client] bind` is one entry or a list of 1 to 16:
  `"loopback"` (127.0.0.1, and ::1 where the node has it), `"tailscale"`
  (the node's tailnet addresses) or an address with an optional port
  (`"192.168.1.5"`, `"0.0.0.0:8114"`, `"[::]"`), any address at all;
  `[client] port` (default 8114, D-063's front-door port) is the port of
  the symbolic entries and of an address written without one. The default
  is `["loopback", "tailscale"]`. The tailnet is found at startup from the
  interfaces (getifaddrs, not the tailscale CLI): an interface named
  `tailscale*` or holding an address in fd7a:115c:a1e0::/48, and its
  addresses in that range or 100.64.0.0/10 (the same /10 on another
  interface is a carrier's shared space, RFC 6598, and is not the
  tailnet). Without one the route serves loopback only and says so; a
  restart picks up a tailnet that came later. No binding needs
  authentication (D-014's owner note, confirmed 2026-09-28): an address
  that is neither loopback nor the tailnet, a wildcard included, is served
  without it, and the start log says so for each such listener, as
  information, not an error; an optional API key is M5's. A service
  without models listens on nothing, as before. Peer projects checked
  on 2026-09-28: Ollama (127.0.0.1:11434, widened by `OLLAMA_HOST`),
  llama.cpp's llama-server (127.0.0.1:8080, optional `--api-key`),
  SGLang (127.0.0.1) and LM Studio (127.0.0.1:1234, a "Serve on Local
  Network" toggle) default to loopback, all without authentication by
  default; vLLM binds every
  interface when `--host` is unset (`sock_addr = (args.host or "",
  args.port)` in vllm/entrypoints/launchers/launcher.py), with an optional
  `--api-key` that covers only /v1, /v2 and /inference.
- **Browser guards.** The `Host` (and an `Origin`, which must also name a
  listening port) must name the node as it listens: loopback always; the
  node's host name; with the tailnet, its addresses, its MagicDNS name
  (the reverse name the node's resolver gives a tailnet address, under
  ts.net) and that name's first label; an explicit address and its
  reverse name (only a ts.net name for an address in Tailscale's ranges);
  a wildcard, every non-link-local address of its family and their
  reverse names (at most 16 lookups, within 5 s together at startup).
  Anything else is a 403, as is a cross-site `Sec-Fetch-Site`. No CORS
  headers are sent.
- **Surface (original M3 text-only scope; tool calling amended below).**
  `POST /v1/chat/completions` (non-streaming and SSE),
  `GET /v1/models`, `GET /v1/models/{id}`, in OpenAI's shapes, and for
  loopback peers only `GET /llmp/v1/ignored-fields` (below). Honored:
  `model`, text `messages` (system, developer as system, user, assistant
  with its `reasoning` or `reasoning_content` sent back),
  `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `top_k`,
  `min_p`, `seed`, `stop` (matched in the answer, not the reasoning),
  `stream`, `stream_options.include_usage`. Known fields that ask for what
  the route does not do are refused with a 400 naming them, since ignoring
  them would answer a different question: `n` above 1, nonzero penalties
  (`repetition_penalty` other than 1), `logprobs` true or `top_logprobs`
  above 0, non-empty `tools` or `functions`, a `tool_choice` other than
  none or auto, a non-text `response_format`, a non-empty `logit_bias`,
  `modalities` other than text, `audio`, `store` true, and OpenRouter's
  `transforms` and `plugins` whatever their value (D-046). A listed set of
  metadata is ignored, and an assistant message's null echoes
  (`function_call`, `audio`, `refusal`, `tool_calls: []`, `annotations`)
  are accepted. **Every other field, at the top, in a message, a text
  part or `stream_options`, is ignored with a 200**, and its name (never
  its value, D-014) is counted in a table of at most 256 names (count,
  first and last seen), logged once when first seen and readable at the
  diagnostic route, which M5's management listener takes over. Reasoning
  goes out as `reasoning` (D-043's spelling), split at the template's
  `</think>` token. Omitted `temperature` samples at 1, as OpenAI
  documents; 0 is greedy.
- **Bounds and statuses** as runtime-serving.md tabulates them: head 16
  KiB and 64 headers, target 2 KiB, body 16 MiB (Content-Length only; was
  4 MiB before the context amendment below), JSON depth 16 and 262,144
  values, 1,024 messages of at most 8 MiB (was 1 MiB), 64
  content parts, 4 stop strings of 1–128 bytes, `max_tokens` 1 to the
  model's usable context less the prompt, temperature 0–2, top_p (0, 1],
  top_k −1 to 2³¹−1, min_p [0, 1]; timeouts of 10 s for the head and 30 s
  for the body (from a request's first byte), 30 s for output that makes
  no progress, 60 s idle between requests, 120 s in the queue (a
  non-streaming request's, since 2026-09-29) and, until 2026-09-29, 600 s
  a request (now the watchdog below); 1,024 connections (`[client]
  max_connections`, 1–65,536) and 64 queued requests (`[client]
  max_queued`, 1–1,024), 64 MiB of bodies arriving at once, 1 MiB of a
  stream its client has not taken.
  413/414/408/411/417/501/505 for HTTP bounds, 400 for the body's, 404 for
  an unknown model, 400 for the image pipeline, 403 for the guards, 415
  without `application/json`, 429 with `Retry-After: 10` and
  `x-should-retry: true` beyond the queue or its wait, 503 (the same
  headers) for too many connections or bodies, while stopping and while
  the backend is unhealthy, 504 past a non-streaming deadline or on a
  stall.
- **Progress, not a clock.** *Owner, 2026-09-29: "I'd make both changes
  to the request deadline, particularly since the response time is ours
  to own and we can know if the backend is healthy or not." The fixed
  deadline is replaced by a progress watchdog plus scaled non-streaming
  deadlines; streams have none.* The 600 s deadline returned a 504 on a
  healthy long prefill (DeepSeek's 128K prompt, stopped at 108,544 of
  128,821 tokens). A request now fails
  only when the backend makes no progress (no request start, swap,
  prefill chunk, decode step or response end) for `[client]
  stall_seconds` (default 120, 30–3,600), a unit named in advance (a swap
  by its bytes, a chunk by its rows) allowed three times its expected time
  at the model's floors on top. A stall, noticed on the I/O thread whether
  or not the backend returns, ends the request (504 before the headers,
  an in-stream error after), cancels its generation as a client's leaving
  does, refuses the queue with 503, and marks the backend unhealthy: every
  new request gets a 503 until the backend's next progress (a hung unit
  that never returns is the node's per-step patience's, which stops the
  service for a restart). A stream has no deadline. A non-streaming
  request's is min(`[client] deadline_cap_seconds` (4 h, 60–86,400),
  stall + 3 × (swap bytes at 1 GB/s + prompt tokens at `[models.<name>]
  prefill_floor_tok_s` (100) + `max_tokens` at `decode_floor_tok_s` (5))).
  A queued stream has no fixed wait; a non-streaming one keeps 120 s. The
  health (healthy, phase, last progress, stalls) is logged, in the
  service manager's status, and held for M5's management listener
  ([runtime-serving.md](runtime-serving.md#progress-and-deadlines)).
- **Connections and threads.** One I/O thread runs an epoll loop over the
  listeners and every connection, all non-blocking, and never waits on the
  model; the driver thread (the node's one) runs requests one at a time,
  first come first served, and never touches a socket: it appends each
  response's bytes to a buffer the I/O thread writes as the client takes
  them. HTTP/1.1 connections persist (keep-alive, 60 s idle; a stream is
  chunked); at the connection limit the oldest idle connection is closed
  for a new one. A request sent before the previous response ended
  (pipelining) is not read: that response carries `Connection: close` and
  the connection closes after it. A client that stops reading is dropped
  (30 s without progress, or 1 MiB of a stream behind) and its generation
  ends at the next step; a client that leaves ends its generation at the
  next step and the request's lease is released as the backend returns.
  A client that shuts only its sending side after a whole request has
  not left: its response is finished, then the connection closes
  (2026-09-29, from the outside review of M3; before, that half-close
  cancelled the request). Telling the two apart needs something sent,
  which a closed socket answers with a reset: at once, a stream's start
  or a `: keepalive` comment, and before a non-streaming response's head
  an interim `102 Processing` (HTTP/1.1 only; no 1xx is safe for every
  client, runtime-serving.md). A half-close before the request is whole
  is a disconnect. *Owner, 2026-09-29: this hybrid probe accepted.*
- **Keepalives.** A streamed request that waits in the queue for 15 s is
  admitted early: its headers and role chunk go out then, and `:
  keepalive` comment lines follow every 15 s without output, queued,
  swapping or prefilling (D-045, well inside the named clients' 300 s
  bounds); a stream waits in the queue as long as the backend makes
  progress (until 2026-09-29, a queue wait that ran out after its headers
  was an in-stream `rate_limit_error`), and a refusal from the model after
  them (the context exceeded) is an in-stream error. A request that starts
  within 15 s is admitted by the model first, so those refusals stay
  400s before any header. Non-streaming requests wait silently, up to the
  queue's wait.

**Why.** plan.md's last M3 item: a minimal OpenAI-compatible route with
numeric intake bounds fixed before it accepts input. The owner's
amendments: the tailnet is where the owner's clients are (Sparks,
laptops), and authentication is optional on any binding, as in the other
engines named above (D-014's owner note); ignoring unknown
fields by name is what unmodified clients need (their SDKs send fields a
route does not use), while the table shows which ones M5 should give
meaning; the known fields that change the answer stay refused. An event
loop keeps many idle client connections (agents keep pools) and slow
readers from blocking anyone, and keepalives let a stream survive the
queue and a swap. One request at a time is M3's single user; batching is
later. Our own HTTP/1.1 code (no new dependency, bounds we state).

**Consequences.** The configuration gains `[client] bind` (a string or a
list), `port`, `max_connections` and `max_queued`, and (2026-09-29)
`stall_seconds` and `deadline_cap_seconds`, with `[models.<name>]
prefill_floor_tok_s` and `decode_floor_tok_s`; schema version stays 2
(new keys; the loopback-only form still parses). The default listener
widens from 127.0.0.1 to loopback and the tailnet. The runtime raises its
open-file limit toward `max_connections` plus 256 and keeps fewer
connections, saying so, if the hard limit is lower. A CPU-only build
refuses to start with models configured (it could never serve them). The
runtime samples as well as decodes greedily: seeded by position
(execution/sampling.h), with speculative sampling (VerifyDraft) where a
model has a drafter, now with `top_k` and `min_p`. Clients are not
claimed to work: M5 validates named clients; M3's route is checked with
curl.

**Reopen if.** M5's front door replaces it (an optional API key, CORS
for loopback origins, tools, reasoning controls, Responses and Messages),
or a real client needs a known field refused here.

**Amended 2026-09-29** (fixes to an outside review of M3). A client that
leaves, the deadline and the runtime stopping end a request before each
prefill chunk as well as each generation step, and after the swap that
made its model resident, not only once generation starts: an ordinary
end (499 logged, 504, 503), never the node-failure path, the service
serving on. The conversation's state then holds exactly the chunks that
ran, so a retry continues from them
([runtime-serving.md](runtime-serving.md#prefill-chunks-and-cancellation)).

**Amended 2026-09-29** (M3 coding contexts). The context cap widens to
1,048,576 at parse, while each selected model's configured usable context
still bounds prompt plus output. Bodies widen from 4 to 16 MiB and each
message's decoded text from 1 to 8 MiB, including the separate reasoning
field, to admit large source-code prompts and their JSON escaping.
The 64 MiB arriving-body pool, JSON depth and value count, message and part
counts, queue and connection limits do not widen. The byte caps remain
independent of token counts; they do not guarantee every possible 1M-token
input fits. Existing request shapes remain valid; API version stays 1
(D-062), and no physical model-fit claim follows from intake acceptance.

**Amended 2026-10-22 — M3.5 tool calling.** The owner's M3.5 scope extends
this route beyond the original text-only surface above. The current contract
is [tool-calls.md](tool-calls.md): modern `tools`/`tool_choice` and legacy
`functions`/`function_call` normalize to one owned, protocol-neutral request;
assistant call history and tool results use the shared rendering boundary.
Valid call-only assistant history may omit content. Responses emit modern
`tool_calls`, in non-streaming and SSE modes; clients execute the tools and
return results. Contradictory representations fail explicitly.

Active tools require a verified generated-output format for the selected
template, with exactly representable active names. Unknown formats are refused;
`none` remains harmless on templates without tool support. Auto, required and
named choice, parallel calls and result association follow the shared contract,
with syntax declared as data rather than per-model parsers. Only newly generated
output enters the interpreter. Strict argument-schema enforcement remains M7.

Required/named forcing uses the shared engine's sampling and speculative
verification paths. Before publishing a selecting token, canonical tokenization
and exact reproduction establish any stable forced span; its selecting anchor
and known stable tokens run together in one causal unit. An unstable final block
remains held and advances through unchanged ordinary target selections, with no
injected unstable IDs or claim of canonicality under unknown future bytes.

These are additive standard fields on `POST /v1/chat/completions`; the `/v1`
endpoint prefix and public-surface version remain unchanged. No configuration
schema or artifact-format change is introduced. D-062 does not require another
product-version increment for each additive feature within the already
unreleased 0.2 version; the route change has its `Unreleased` changelog entry.
**Bounded M3.5 qualification (2026-10-22).** Six native Qwen API
transactions pass for auto, required and named tool choice in JSON and SSE,
and the pinned OpenCode 1.19.3 client passes one seeded edit-and-test task;
the initial seeded test run fails against the intended bug, then the
independent post-edit run passes all five tests without changing the test file.
The frozen runtime, source, helper, model, template, artifact and client
identities and clean retirements are recorded in the
[native tool-call results](experiments/m35-tools/RESULTS.md). This confirms
representative real-model and actual-client operation for that run identity.
It does not establish support for every served alias or grammar, maximum
context, performance, sampled quality or speculative decoding. Full M3.5
served-model/client qualification remains **open**; final integrated source
checks remain separate from this diagnostic.

**Amended 2026-10-26 (M3.5 review fixes, tool calls).** `strict: true` on a
definition is accepted and ignored, as vLLM does (it was refused); schema
enforcement remains M7. `tools: []` with `auto` is a request without tools.
Replies whose message has calls and no text send `content: null`. Tool names
that are not UTF-8, not NFC under an NFC tokenizer, or that contain a control
token's text are refused with 400 `invalid_tool_name`. The rest of the contract
is unchanged ([tool-calls.md](tool-calls.md)).

**Amended 2026-10-26 (M3.5 review fixes, tool-call speed, B9/B10).** Every
declared tool renders whatever `tool_choice` says, as OpenAI and vLLM render
them, so changing the choice between turns no longer rewrites (and
re-prefills) the conversation's prefix; sampling enforces the choice. Under
`none` a template with a verified tool format renders the tools and the
sampler refuses a call's opener (calls are never parsed out of the reply); a
template without one renders none, as before. A forced opener (required and
named choices) spells the template's own whitespace around it, read from the
template's rendering of a probe call (Qwen3.8 forces
`</think>\n\n<tool_call>\n<function=NAME>\n`), so the reply re-renders byte
for byte. The rest of the contract is unchanged ([tool-calls.md](tool-calls.md)).

## D-096: The runtime serves M3's models through an engine module, `[models]` in the configuration and two local serving commands; GGML, CUTLASS and cuBLAS ship  (2026-09-28, status: accepted by the owner, 2026-09-28; adds configuration keys and runtime commands, D-016 public surfaces; applies D-076's consequences for shipping cuBLAS; changes GGML's and CUTLASS's lock `use` to product under D-057; its engine's CUDA use moved behind the device runtime on 2026-09-29, noted below; engine structure amended by D-107 (one runner of shared components, one serving adapter per pipeline kind); its engine core builds in every profile since 2026-10-08, amended below)

**Amended 2026-10-18** (review follow-up R7). The service and serving
commands accept explicit `--debug-plans`, off by default. It logs a paid
plan report after each successful cache installation, including a later
reinstallation after eviction; cache hits do not log another report. Model
registration reports aggregate implementation coverage. Reports describe
operations, implementations, fusion/fallback choices and physical storage,
never prompt, KV or tensor payloads. Internal on-demand access uses the same
paid report contract. This adds a diagnostic CLI option in the unreleased
0.2.0 product line; no configuration, inference or artifact surface version
changes (D-062).

**Decision.** M3's swap path leaves the harnesses for `llmp-runtime`
([runtime-serving.md](runtime-serving.md)):
- **Layers.** The task programs a driver posts (run, call, evict, a full
  swap, a request's lease, an acquisition) are the scheduler's
  (`scheduler/programs.h`, resource core, vendor-free). The paged node and
  the M3 models' runners, which use the CUDA runtime directly, form a new
  `engine` module, a layer above the kernels (CUDA builds only). The
  runtime program composes them (`runtime/serving.h`). The harnesses drive
  the same engine under their old names; nothing in `tests/support` ships.
- **Configuration.** `[models.<name>]` names a model the node serves: one
  installed artifact (`artifact`) or composition (`composition`, D-089) by
  ID, and for an artifact an optional `drafter` (speculation is then the
  default decode, `speculation = false` turns it off), `context` (512 to
  1,048,576 tokens, default 262,144, subject to the checkpoint ceiling;
  originally 262,144 and 8,704), and `tokenizer` and `chat_template`
  paths for an artifact whose metadata keeps neither. Names are 1–64 of
  `[a-z0-9._-]`, starting with a letter or digit; at most 16 models; an
  artifact (target or drafter) serves one model. The keys
  are new, so `schema_version` stays 2.
- **Registration and the swap.** A serving command registers every
  configured model on one node (runner by the artifact's architecture;
  artifacts opened under the store's trust rules; budget = fixed memory +
  the largest model's weights, refused unless it fits the host's available
  memory with 4 GiB to spare), keeps one model resident, and swaps with
  one `SwapProgram`: the outgoing LLM's conversation state spilled if it
  holds one, its weights evicted with their backing handed off, the
  incoming closure paged in. Each turn is one request (D-093), greedy and
  speculative where the model has a drafter.
- **Commands.** `llmp-runtime [--config FILE] [--anchor PATH] chat
  --turn MODEL TEXT...` and `... swap-table` (options in
  runtime-serving.md) run after the startup steps, in the runtime's own
  process and under its process lock, open no listener (D-014), and exit;
  without a command the runtime is the service as before. They are
  commands of the runtime, not of `llmp`, which never links runtime code
  and reaches the runtime only over the management listener (D-064),
  which does not exist yet.
- **Shipping.** The runtime now links GGML's and CUTLASS's kernels and
  cuBLAS: both components become `use: product` (their MIT and
  BSD-3-Clause notices ship), and the package ships `libcublas.so.13` and
  `libcublasLt.so.13` unmodified in `/usr/lib/llmp`, which the runtime's
  RUNPATH (`$ORIGIN/../../lib/llmp`, the only run path a packaged
  executable may have) names, with a `libgcc-s1` dependency (D-076's
  consequences, now due).

**Why.** plan.md's M3 swap runner must drive A→B→A in a running
`llmp-runtime`, with the native tokenizer and renderers (D-088), before
the loopback chat route. The harnesses' node and runners were already the
runtime's design (D-086, D-090, D-093, D-094); moving them keeps one
engine for the harnesses' checks and the runtime's serving. A runtime
command rather than a `llmp` subcommand, because a CLI subcommand would
need the management listener first; a new layer for the engine, because
the runners call the CUDA runtime, which the resource core and model layer
must not.

**Evidence** (`spark-b`, 2026-09-28; [swap](experiments/fast-swap/swap.md#through-llmp-runtime-d-096)).
Through `llmp-runtime chat`, greedy tokens equal the speculation
harnesses' (same engine) for DeepSeek and Qwen3.8 on the fixed prompt set,
speculative and plain, with equal prompt IDs; the image's pixels are the
reference's. `swap-table` ran all 32 swaps of M3's table in one process,
every one exact and under ~10 s (worst LLM↔LLM 9.72 s, with the drafters
paged in). The harnesses' greedy, forced-rejection and swap checks pass
over the moved engine.

**Consequences.** The image runner fixes its prompt and initial latents at
setup, so a process serves one image prompt from a latents file until the
image slice's interface takes them per generation. The service registers
no models until the loopback route (next in M3). A chat turn reuses the
conversation state only when its re-rendered tokens extend it. Packaging
changes are owed the workstation's package check (`check:full`).

**Reopen if.** The runtime gains its endpoint (the commands may then become
management API clients), models need several resident at once (M5, M6),
or the engine's CUDA use moves behind a provider interface.

**Amended 2026-09-29** (fixes to an outside review of M3; a new key,
compatible, so `schema_version` stays 2). `[models.<name>]
prefill_chunk` (1 to 262,144 rows) sets a model's prefill chunk; without
it the runtime's default for the model applies (DeepSeek V4 2,048,
Qwen3.8 4,096, measured through the runtime), and either is capped at
what the model admits at its context (DeepSeek's window, Qwen3.8's
8,192 rows and mask bound), below the context and in whole 8-row tiles,
so every context from the minimum, 512, starts (before, the fixed
512-row chunk refused DeepSeek at 512 and wrapped Qwen3.8's MTP planning
position). The policy and its measurements are in
[runtime-serving.md](runtime-serving.md#prefill-chunks-and-cancellation).
(Owner, 2026-10-02: defaults are chosen for prefill throughput, not
capped by cancellation latency; DeepSeek's is now 4,096 rows.)

**Amended 2026-09-29** (M3 coding contexts). The default context becomes
262,144; the generic configuration cap becomes 1,048,576. All configured
LLM artifacts' architectures and trained checkpoint ceilings are checked
before opening the device node or constructing any model: DeepSeek V4
Flash 1,048,576, Qwen3.8 Flash Next 262,144. The engine also refuses a
ceiling beyond the supported checkpoint before opening its weight artifact.
Growing state reserves virtual addresses and backs initialized extents
inside the physical cap; the 6 GiB guard and F16 caches stay. A 1M DeepSeek
physical fit is unmeasured. The prefill chunk cap stays 262,144, with the
same runtime chunk policy. `swap-table --context-tokens` follows the generic
cap but must fit its selected model. This widens existing values, keeps
existing explicit contexts valid and changes no field or encoding, so
`schema_version` stays 2 under D-062. D-097 widens bounded HTTP intake too.

**Noted 2026-09-29** (the portability slice; its reopen condition "the
engine's CUDA use moves behind a provider interface" met, the decision
unchanged). The engine no longer calls the CUDA runtime: its copies,
fills, timing, graph capture and replay, pinned memory and device facts go
through the device runtime (`providers/device_runtime.h`, defined by
`providers/cuda/`), its two small kernels moved to `kernels/paging/`, and
it is built without CUDA's headers. It stays a CUDA-builds-only layer
above the kernels because it links them ([portability.md](portability.md)).
Plain decode through `llmp-runtime chat --plain` was unchanged within
noise (DeepSeek 22.10–22.16 against 22.13–22.21 tok/s, Qwen3.8
27.64–27.72 against 27.60–27.67; `spark`, two alternating rounds).

**Amended 2026-10-08** (M3.6, D-107; the owner's direction that the engine
core become CPU-buildable with a fake device runtime). "CUDA builds only"
now holds for part of the engine. The engine is two libraries:
`llmp_engine_core`, which builds in every profile (CPU-only included),
holds the paged node, the weights' paging, live state with its spill,
checkpoints and a verify's snapshot, the runner's own memory, plan
accounting, prefill lookahead, the request cohort and the n-gram rows, and
names no kernel library; and `llmp_engine`, CUDA builds only, with the
GGML plans and runs, cuBLAS and the launch context, and the family runners.
The core reaches the device only through the providers, the device runtime
and the paging kernels, and links no backend: a program links the CUDA
runtime and kernels, or the fake device runtime
(`providers/fake/fake_device_runtime.h`, host memory and fake streams whose
queued work runs when a fence is queried) and the paging kernels' host
loops. A verify's snapshot copies became a paging kernel
(`kernels/paging/paging.h` `CopyRanges`) that the core queues on the job's
stream; the legacy runners keep queueing the same descriptors through their
launch context (`engine/live_state_launch.h`), unchanged, until each family
moves to the component engine. Why: the M3.6 lifecycle, runner, wave and
decoding-mode code lands in the core and is tested on the fake backend
(engine-components.md, "Testing"), on any host. No public surface changes.

## D-095: No CPU latency hold: a PM QoS request cut the wake's round trip but not decode's time, so the runtime does not keep one  (2026-09-28, status: not adopted, by the owner, 2026-09-28; D-094's wake and its margins stay as they are)

**Decision.** The runtime does not hold a PM QoS CPU latency request
(`/dev/cpu_dma_latency`). The latency-hold slice measured one and built it
(the scheduler engaging a 0 µs request while work was in flight, through
a descriptor systemd passed), and the owner decided, on 2026-09-28:
"D-095 is accepted - host-wide effect is fine but if there's no
meaningful impact it's not worth keeping and our own scheduler is much
more efficient." So the code was removed and the evidence kept
([runtime-wake](experiments/runtime-wake/README.md#a-latency-hold)):
- **The host-wide effect is acceptable** to the owner; that is not why it
  is not kept.
- **If it is ever built,** the least-privilege way to grant it is
  systemd's `OpenFile=/dev/cpu_dma_latency:cpu-latency:graceful`
  (systemd 253 or later): the service manager opens the root-only device
  and passes the descriptor, found by name (sd_listen_fds' protocol) and
  kept close-on-exec; the runtime needs no privilege, no `DeviceAllow=`
  and no udev rule or group grant (which would give every process of the
  group, or every job in the unit's cgroup, a host-wide knob). Verified
  on `spark-b` with a transient unit as `nobody` under `DevicePolicy=closed`.
  One descriptor for the process's life: writing 0 engages it (~32 µs),
  writing -1 releases it (~8 µs); opening alone constrains nothing.
- **D-094's 1 ms margins would stay** even with it: with the hold, 200 µs
  kept the median but not the tail, and 0–50 µs lost the median.

**Why.** On `spark-b` the median gap from a synthetic 45 ms step's end
to the next step's start fell from 28–31 µs to 8–9 µs with D-094's wake
(0.12–0.14 cores while stepping either way), matching every thread
polling (8 µs at 4 cores); every sleeping hop fell from ~100–600 µs to
~5 µs, and a blocking-sync event's wake from 1.0–1.5 ms to 5–35 µs. On
the paged node's path, 25.5–28.9 µs became 8.5–10.5 (the scheduler
engaging the hold itself, or one held from outside); DeepSeek's decode
round trip 0.041–0.042 ms a step became 0.010–0.013, its tok/s the same
within the device's spread (20.33–20.48 against 20.42). A request at
50 µs, which allows LPI-1 (exit latency 42 µs), gained nothing, so the
cost is the cores' power-down states. About 17 µs a step against 40–48
ms steps is under 0.05%, less than the device's run-to-run spread: no
meaningful impact on throughput at today's step lengths, while D-094's
own wake already runs at 0.12–0.14 of a core.

**Consequences.** No code, unit line, doctor section or configuration
for it. The wake keeps paying ~20 µs a step for a core's exit from deep
idle (RE-017's cause, now confirmed). The benches keep
`--spin-ahead-us`, a diagnostic, for tuning the margin.

**Reopen if.** Short-step workloads where ~17 µs a step matters: M7's
per-step routed experts (a lease and a wake per step), steps of a few
milliseconds or less, or a path with many sleeping hops per token; then
rebuild it from the design above and re-measure on that workload.

## D-094: The runtime wakes by anticipation: a device lane sleeps through most of a fence's expected length, spins around its end, and has the scheduler and the next submission poll ahead of it  (2026-09-28, status: accepted by the M3 runtime-wake slice at the owner's request, for review with it; settles, for the device path, D-048's "polling policy require[s] implementation measurements"; the paged harness's 100 ms poll window (D-093's note) becomes a labelled diagnostic; its "Reopen if" PM QoS request was tried on 2026-09-28 and not adopted, D-095; this wake and its margins stay; a held request's steps bypass it, D-106)

**Decision.** The scheduler's and the device lanes' default way to wait
([runtime-wake](experiments/runtime-wake/README.md)):
- **The completion lane** takes each of its stream's last eight fence
  lengths (recorded to seen) as a likely end. It sleeps until 1 ms before
  the next likely end a fence has not outlasted, querying at least every
  1 ms, spins (yielding) until 1 ms after it, and past the longest backs
  off (50 µs doubling to 1 ms between queries); a stream with no history
  spins its first 1 ms. With no fence it sleeps.
- **The relay:** as it starts to spin around a likely end, it has the
  scheduler (`CompletionBoard::Anticipate`) and its own submission lane
  poll until 1 ms past it.
- **The scheduler** polls while anticipated, and after a step (device
  work, under a request's lease or its own) for 1.5 times the recent gap
  from a step's end to the next step's publication, plus its 200 µs
  window, at most 10 ms; the device lane polls as long. The submission lane sleeps on a wake flag of its own, signalled by
  `Submit` and `Close`, outside its 200 µs window and any anticipation.
- **Not on the step path:** blocking-sync events and host functions, whose
  GPU-to-host wake took 1.0–1.7 ms at the median on the GB10, and a host
  function holds its stream until the driver's callback thread runs it;
  stream memory operations, which still need polling and add a queue
  entry per fence (RE-029).
- **Completion semantics do not change** (D-048): only a query that sees
  a fence complete proves it; an anticipation is a hint about when to
  poll, and every command and fence handed over still signals its lane.

**Why.** Every thread on a step's path that sleeps costs a Spark wakeup
(RE-017), and a step's path crosses four (completion lane, scheduler,
client, submission lane). On `spark-b`, from a step's end to the next
step's start on the GPU, less the client's host work, with synthetic
40–45 ms steps: 234–705 µs at the median with the old defaults (200 µs
windows, the completion lane spinning through every step: 2 cores busy
while stepping), 8 µs with every thread polling (the harness: 4 cores),
26–32 µs anticipated, at 0.12–0.21 cores while stepping and none while
idle; on the paged node's own path 25.6–27.8 µs at 0.11–0.12 cores,
against 561–667 µs before. Waking on the GPU's own signal (a blocking-sync
event, a host function) was slower than either.

**Consequences.** The harness measures what the runtime does; figures
taken with the 100 ms window are labelled harness-polled. A step shorter
than any of its stream's last eight (the first decode step after eight
prefill chunks, a stream's first fences) is seen up to about 1 ms late,
once: it is a likely end from then on. Work that alternates between a few
lengths spins around each of them, so costs more CPU (0.33–0.35 of a core
with 45 ms and 5 ms steps mixed, against 0.12–0.13 with 45 ms alone).

**Reopen if.** Steps on one stream vary so widely from one to the next
(mixed batches) that recent lengths no longer predict them; the
driver's interrupt path gets fast enough to wake on; or the owner allows
a PM QoS request (`/dev/cpu_dma_latency`, root) that keeps cores out of
deep idle while a request runs, which would make sleeping cheap (not
tried: a system setting).

## D-093: A request may lease its closure once and run every step under that lease  (2026-09-28, status: accepted by the owner, 2026-09-28, for the M3 slice that built it, for review with it; amends D-086's "a job holds a lease on the phase's whole closure"; its note on the harness's polling is settled by D-094, the runtime's own wake)

**Decision.** The owner, on 2026-09-28: for a full-swap model the closure
is the whole model, so a request (a prompt or turn; for an image, one
generation) leases it once at admission, runs each prefill and decode step
as lightweight device work under that lease, and releases it when the
request ends or the model is swapped out; the per-step lease stays for
M7's demand-paged experts.

- **The lease** is an ordinary catalog lease on a materialized closure,
  held by the request's task (`TaskContext::HoldLease`), not by one
  operation. It excludes eviction of every extent it holds, as any lease
  does (invariant 6).
- **Each step** (`SubmitLaunch(held, …)`) takes a mailbox, the task's
  lifetime hold and a fence, and nothing else: no closure is walked,
  nothing is leased or released. The lease counts its operations.
- **Release** (`EndLease`, or the task finishing: the request's end, a
  failure or a cancellation) waits for the last operation under it to
  conclude with proof of no further access; an unproven one keeps it for
  good (invariant 2). Release records the use and changes eligibility,
  not residency (D-007).
- **A swap** that needs a held extent waits for the release
  (`AwaitRelease`), which comes at the request's end, or earlier when the
  swap is asked for between the request's steps and the runtime ends the
  request first. The wait has no bound and no priority: only the holder
  ends a lease, so whoever asks for the swap ends the requests in its way
  first (the paged harness does). A task that holds a request's lease, or
  whose ancestor does, is refused the wait (never hold and wait), so
  holders cannot wait for each other in a cycle.
- **A step still round-trips to the host:** sampling stays on the host,
  since the next step's inputs are built there from the sampled token.

**Why.** A decode step leased and released DeepSeek's ~46,500-extent
closure every time: 1.3–2.6 ms of a ~50 ms step, the gap to llama.cpp.
Per request it is 0.01 ms (with lanes that poll through a step), and
DeepSeek decodes at 1.016–1.022× llama.cpp's like-for-like arm (fusion
off, graphs on; two runs of three passes)
([swap](experiments/fast-swap/swap.md#a-lease-per-request)). The polling
is the paged harness's (100 ms): it keeps the scheduler's and the device
submission lane's threads spinning while a request steps; the scheduler's
default stays 200 µs, and the runtime's window is M3 serving's to set.

**Consequences.** Nothing can evict a model while one of its requests
runs, which D-019's switching at request boundaries already assumed; a
switching policy that pauses a request mid-way (D-069) must end its lease
at that boundary. A request's working set is the whole closure for its
whole life, as D-050's envelope already charges it.

**Reopen if.** A request's closure must change between its steps (routed
experts, M7: those steps take their own leases), or a request must yield
extents mid-way without reaching a step boundary.

## D-092: A speculative verify runs a row-invariant plan: each row computes what its one-row decode step computes, bit for bit  (2026-09-28, status: accepted by the M3 speculation slice under the owner's overnight delegation, for review with it; specializes D-068's numerical contract for speculation and D-053's plan selection for verify chunks; made the optional exact mode by the owner on 2026-09-28, the batched verify the default (below))

**Decision.**
- **What a verify must compute.** Greedy speculation returns exactly the
  tokens, and each token exactly the logits, that plain one-token decoding
  returns in the same engine (plan.md's M3 exit). A verify chunk of k + 1
  rows therefore runs a *row-invariant plan*: every row's arithmetic is the
  arithmetic of the one-row chunk at its position, and every state byte
  its row writes is the byte that step writes.
- **How.** Where a kernel's arithmetic follows the chunk's row count, the
  verify's plan takes an implementation whose rows do not
  (`DeviceChoices::row_invariant`, `Dsv4GraphOptions::row_invariant`):
  - quantized products take `llmp.mul_mat.mmvq_rows` and
    `llmp.mul_mat_id.mmvq_rows` (`mmvq_rows.cu`): GGML's MMVQ body with
    the one-column launch's warps, rows per block, small-K and halved-K
    choices for every column (a dense block still reads its weight rows
    once for all columns; an expert product runs each token's one-token
    launch over grid z). Upstream's kernel changes its warps with the
    column count (on the GB10, 8 warps for one Q8_0/Q4_K/Q5_K/Q6_K column,
    4 for two to four), so its multi-column sums differ in their last bits;
  - float products take GGML's MMVF for up to 8 columns
    (`llmp.mul_mat.mmvf_rows`), where upstream would take MMF or cuBLAS;
  - attention runs per query row, over views of its q and mask rows, and
    the rows are concatenated (the MMA kernel's column tiles and stream-k
    split follow the query rows);
  - a verify never crosses a mask width its rows' one-row steps would not
    (the window cells attention reads and the compressed rows each mask
    spans are padded to 256): the draft is shortened to end before it
    (`Dsv4SameWidths`, about one step in 64).
  Every other operation's rows are independent of the chunk already
  (norms, RoPE, elementwise, the indexer, top-k, the compressors' blocks).
  A row-invariant plan takes no fusion (upstream's fused vector products
  follow the column count; the planner refuses the pair). Prefill chunks
  keep upstream's plan.
- **Proof obligations.** Each row-invariant implementation equals GGML's
  one-column (one-token) launch bit for bit on every weight type and
  reduction length the models bring (`unit.SpecRowsTest.*`, GB10); a
  verify's rows equal plain decoding's logits bit for bit on the model
  (docs/experiments/dspark/).

**Why.** D-068 allowed divergence when verify and decode plans differ
numerically, and llama.cpp's own speculation is not bit-identical (its
issue #25618). The owner's exit asks for bit-identity, which a batched
verify only gives when its kernels are row-invariant. Running the k + 1
rows as k + 1 decode steps would be exact but would read the dense weights
(two thirds of DeepSeek's bytes a token) k + 1 times, losing the speed-up;
patching GGML's MMVQ would change the source lock. A llmpalooza-owned copy of
MMVQ with the one-column launch's configuration reads the weights once and
is exact by construction.

**Consequences.** A verify's plan is its own plan identity (plans and
graphs are keyed by chunk kind). Its products run MMVQ's one-column
reduction width at up to 8 columns, slightly slower per column than
upstream's multi-column launch (not isolated; the verify's time is
measured with the whole step). A new weight type needs its row
implementation before speculation runs on it (refused otherwise), and a
new operation whose kernel configuration follows the row count needs a
row-invariant form before it enters a verify.

**Reopen if.** A row-invariant verify costs more than the speed-up
speculation brings, a kernel family with no exact row-invariant form is
needed, or the owner relaxes the exit to D-068's bounded divergence.

**The owner, 2026-09-28: the optional exact mode.** Speed matters more
than bit exactness (D-085's note): the row-invariant verify is now the
optional exact (reference) mode (`Dsv4Options::exact`, `--exact on`), and
the default is a batched verify on DeepSeek's fast plan: attention over the
verify's rows together, and each routed expert read once for every row
that selects it (`llmp.vecq`,
[dsv4-decode](experiments/dsv4-decode/README.md)). Speculative greedy
output then equals plain greedy output except near-ties, from a bound set
by the engine's own kernel noise (the 99th percentile of the verify's rows
against one-row decoding, recorded before the comparison); rollback stays exact in effect (every
state byte outside the accepted rows' writes as before the verify), and
the engine repeats itself bit for bit.

*Qwen3.8 (M3 MTP slice, 2026-09-28):* Qwen3.8's verify is batched from
the start, under the same note: every row's logits are the fast graph's
at k + 1 columns, and no row-invariant (exact) mode is built for it
([qwen38-mtp](experiments/qwen38-mtp/README.md)). It is held to:

- every token equals the plain engine's argmax on its prefix, or is within
  a 1.0-logit near-tie. That bound is qwen38-native's (its plain decode's
  noise), not this note's rule, which was not applied before the
  comparison; measured afterwards, the verify's own noise has a p99 of
  0.23–2.39 per prompt, so 1.0 is the stricter test, and it stays;
- forced rejections leave exactly the control's state, and so does a swap
  between a rejected step and the next;
- sampled speculation passes the total-variation bound.

*The component engine's exact mode (slice VQ, 2026-11-14):* the exact
verify returns on the shared engine as the opt-in `exact_verify` model
setting, off by default. It is qualified where it was proved bit for bit:
Gemma 3 4B and Gemma 4 26B-A4B/31B GGUF stores
([VQ](experiments/m35-vq-verify-equivalence/README.md#exact-verify-slice-vq-2026-11-14)).
Elsewhere, and without speculation, the setting is refused. Consequences
beyond the decision's:

- a one-row verify is the decode step's own shape and takes the ordinary
  plan. In a multi-row verify, only a one-query-row attention may take a
  non-row-invariant implementation (`execution/registry.cc`);
- each owner verifies in its own step, because the row products take at
  most 8 columns. So C2/C4 verifies run one after another, and the setting
  refuses more than 8 verify rows;
- a verify ends before its rows cross a read class (`decoding.cc`), the
  component engine's form of `Dsv4SameWidths`. Prompt-wave predictions do
  not shorten it, so about one predicted verify in 256/rows is refused by
  `CheckShape` and only its look-ahead work is lost;
- exact mode equals non-speculative output only per owner. Joined C2/C4
  decode is itself not solo-invariant.

*Decode's measured winners and the GGML refresh (2026-12-15, RE-103):* the
exact verify had lost bit-identity on all three stores. Decode took
`llmp.vecq` and its sibling and GLU fusions as the startup micro-tuner's
measured winner, which the verify could not take, and GGML `b13046`'s fused
RMSNorm-mul-RoPE launch chooses its block size, and so its reduction order,
by token count, against "every other operation's rows are independent of
the chunk" above. Now:

- a row-invariant query takes the measured winner, device rank and fusion
  preference of its one-row step (`execution/registry.cc`
  `HasMeasuredWinner`, `DeviceRank`; `fusion_ranks.cc`), so the verify
  follows decode's kernel choice rather than ranking its own row count
  (the measured fusion ranks had declined VecQ's GLU at 3–8 rows);
- VecQ is row-invariant: in a row-invariant plan each token runs the
  one-token configuration (`SetVecQOneToken`, as joined owners already
  did); a configuration with a four-token sibling takes it, reading each
  weight block once for up to four tokens, and sibling products join as
  the one-token step's do (`VecQSiblingsEligible`);
- the lowering takes the requirement selection honoured
  (`StepPlan::row_invariant`: the verify shape's or the policy's
  `row_invariant`), never the step's shape alone;
- the fused norm/RoPE takes its one-token launch at every token count in a
  row-invariant plan (ggml patch 0032, `SetNormRopeOneToken`).

The obligation stands for every kernel registered row-invariant, at every
token count it accepts, through GGML refreshes: re-run
`VerifyEquivalenceGpu.ExactVerifyRowsEqualDecodesBitForBit` after a GGML
bump or a new decode fast path.

## D-091: Any permissive license may enter the core without a decision of its own; CUB is approved  (2026-09-28, status: accepted by the owner on 2026-09-28; amends D-017's core allowlist and D-002 where they require a license to be named before use; subsumes D-088's admission of Unicode-3.0)

**Decision.** The owner, on 2026-09-28: "All permissive licenses are
allowed even if not explicitly listed. CUB is approved."

- **Permissive.** A license with no copyleft or share-alike obligation and
  no field-of-use or non-commercial restriction (BSL-1.0, ISC, Zlib, 0BSD
  and Unicode-3.0, for example) is allowed in the core, for code and data,
  without a new decision. D-017's named list stands beside it, MPL-2.0
  with its file-level obligations.
- **Copyleft** is unchanged: optional modules, shipped by default, with
  the copyleft-disabled profile as the build-time opt-out (D-080).
- **Still a decision:** unknown terms, and non-permissive or proprietary
  ones, such as NVIDIA's proprietary CUTLASS Python DSL license
  (`nvidia-cutlass-dsl`), source-available or non-commercial licenses.
- **Obligations still apply** and are still recorded: each component keeps
  D-017's provenance record, and its notices and attribution ship. D-017's
  platform family and D-002's provenance rules are unchanged.
- **CUB** is approved for the core, with the two BSL-1.0 Thrust headers its
  include closure reaches (`thrust/detail/preprocessor.h`,
  `type_deduction.h`; licensing.md). Whether GGML's argsort and top-k use
  it is settled by a measured A/B, not here; only the license question is.

**Context.** D-017 kept D-015's five named licenses, so each other
license, however permissive, needed its own decision: Unicode-3.0 took
D-088, and CUB's two Thrust headers (BSL-1.0) kept GGML's argsort and
top-k on a patched path without it (licensing.md).

**Consequences.**
- `CORE_LICENSES` in `tools/llmp_sources.py` lists the permissive SPDX
  identifiers recognized so far. Adding one, or a `LicenseRef-` for custom
  terms read and found permissive, needs no decision, only the heavy-path
  review of the change. The source lock refuses a core component outside
  it; packaging refuses a `src/` file outside it, under a license no
  source-lock component or shipped provenance unit declares (so no record
  carries its notice), or under one only an in-tree data record brings
  (Unicode-3.0), unless `IN_TREE_UNITS` records it.
- D-088's Unicode-3.0 admission and its data-only limit are subsumed; its
  provenance record and notice routing stand.
- Adopting CUB records what is included in provenance.toml's `cccl` unit,
  and the package then carries CUB's BSD-3-Clause notice.

**Reopen if.** A license admitted as permissive turns out to carry an
obligation or restriction above, or the owner narrows the rule.

## D-090: Decode steps replay as captured CUDA graphs at pinned places; a swap brings every address a graph names back  (2026-09-28, status: accepted by the M3 decode-graphs slice under the owner's overnight delegation, for review with it; pinned places confirmed by the owner, 2026-09-28, graphs' worth re-measured with a lease per request the same day and kept (below); answers D-086's graph-capture reopen condition and amends its contract with graphs; establishes what D-033 left open, graph survival across unmap and remap; amended 2026-10-03: a graph may record the launch context's lanes; amended 2026-10-07: hinted prefill shapes may be captured on or before their first run)

**Decision.**
- **What a graph holds.** A graph is captured per model, plan and chunk
  shape through the K-C launch context (`LaunchContext::Capture`,
  thread-local capture mode on the model's stream): the input copies from
  pinned staging, every step of the bound plan, and the logits copy. It
  replays as one `cudaGraphLaunch` (`LaunchContext::Launch`), inside a
  device job over the model's leased closure like any run. Its kernels
  keep their captured parameters: every address in them must hold the same
  thing at every replay, and whatever varies between steps of a shape (the
  token, its position, cache cells, masks, the compressors' indices) is
  data the graph copies in and reads, never a launch parameter. No
  `cudaGraphExecKernelNodeSetParams` updates: GGML's launchers derive every
  parameter from shapes, strides, addresses and operation parameters,
  which the plan fixes per shape, and the GGML pool hands out the same
  blocks from the same empty stack each run.
- **Pinned places.** The addresses a graph names are the model's
  reservations' (weights, state), the node's workspace and pool, the
  model's cuBLAS workspace and its pinned staging. The scheduler already
  maps an extent's backing where its registered source says (reservation
  and offset, `BackingPlace`) and copies its contents to the source's
  destinations, whatever backing a load takes (created, or handed off by
  D-033's handoff); only `SetSource` with a new place relocates it (BP-P5).
  So a model pins its places (`Scheduler::PinPlaces`) when it registers
  them, and `SetSource` refuses (kBusy) any source that would put a pinned
  extent's contents anywhere else (`SamePlace`), resident or not. The
  reservations live as long as the model; the workspace, pool, cuBLAS
  workspace and staging are mapped for the model's life and never have
  managed backing, so no swap unmaps them. The landing zone is never in a
  graph (only the copy lane touches it). A pin is invariant 2's
  registration of the place: graphs are destroyed with their plans, before
  the launch context, before the memory they name is freed, and before
  any unpin (`UnpinPlaces` is the caller's to order; the scheduler cannot
  see graphs).
- **What a replay reads.** A pin fixes where contents go, not which
  contents: `SamePlace` ignores the file range. Which bytes a replay reads
  is settled as for any run, by materializing its closure at the recorded
  generations (invariant 4: discarded state is not restored, a stale
  generation is refused). A graph belongs to one runner's plans, bound to
  one artifact; another artifact or version is another model, with its
  own reservations, plans and graphs.
- **When.** A one-row (decode) chunk whose shape has run once launch by
  launch is captured; later chunks of that shape replay. Prefill chunks run
  launch by launch. A refused capture (a call the capture cannot hold, a
  failed record) leaves the context as it was and that shape launch by
  launch. "Previously prepared" (D-087's swap table) means the plans and
  graphs survive the swap in the process; "first use" drops them. Graph
  memory is the driver's, outside the catalog, so a model keeps a bounded
  number of graphs (the DeepSeek runner: 8, the oldest destroyed first).
  *Amended 2026-10-07:* runners also capture prefill shapes on this rule
  (plans and graphs are since charged to the node's budget and reclaimed
  through its order). A runner given the caller's next-chunk hints may
  capture a shape beside its first run when the next chunk repeats it, or
  record a planned shape's graph ahead of its first run, beside the current
  chunk's run (`GraphRuns::CaptureAhead`; Gemma3 prefill, whose shapes each
  run twice). Pinned places and the replay's staging check are unchanged; a
  graph whose staged layout differs is dropped and that run goes launch by
  launch, and a refused ahead capture stops only further ahead attempts.

**Why.** The alternative, re-pointing graphs after a swap with executable
graph updates, needs every kernel node's parameters decoded per kernel
(GGML's launchers pass structs of addresses), and a model that moves after
every swap gains nothing from it: D-033's handoff already keeps places and
moves only backing. Pinning turns "the swap happens to restore the same
addresses" into an invariant the scheduler enforces, and costs nothing per
step.

**Evidence** (`spark-b`, GB10, driver 580.178.04; [graphs](experiments/fast-swap/graphs.md)).
- On the fakes, a full swap A→B→A with the handoff maps each of A's extents
  back at its own place, a pinned place cannot move resident or not, and an
  unpinned one moves and is seen to (`unit.VmmWork/PageInTest.AfterASwapEveryPinnedExtentIsBackAtItsAddress/*`).
- On the GB10, a graph of a small GGML plan captured before two full swaps
  (state written back and restored; the second without the handoff, so the
  weights come back over new backing) replays bit for bit what a
  never-swapped control launches, never captured again
  (`unit.CudaGraphTest.*`).
- DeepSeek V4 Flash on the paged node: every decode step replayed from a
  graph is bit-identical to launch by launch and to the resident harness
  (and so to llama.cpp with fusion off), and A resumed after B replays the
  graph captured before the swap.
- RE-029: a replay takes one entry of its stream's queue: behind a closed
  gate a stream took 1,020 replays of a 1,500-kernel graph before a launch
  blocked, the same depth as plain launches.

**Consequences.** Relocating a model's extents (compaction, a different
layout after a swap) requires unpinning, which requires dropping its
graphs first. Graph memory is per shape, tens of MiB each (measured
coarsely, by free memory), up to the model's cap and not in the catalog's
account; the runtime's reservation policy counts it with the model's fixed
overhead when graphs leave the harness. Captured graphs carry the plan's
identity implicitly: a new plan is a new graph.

**The owner, 2026-09-28.** Pinned places are confirmed. The owner
questioned whether the decode-graph cache is worth its complexity for a
gain of 1.04–1.05× ([graphs](experiments/fast-swap/graphs.md)). Graphs are
re-measured once leases are held per request rather than per step; if
their gain is then a rounding error, graph capture and caching are
removed, and pinned places may stay on their own merits.

**Re-measured, 2026-09-28: graphs stay.** With a lease per request (the
closure leased once, each step device work under it) and lanes that poll
through a step, the paged node's round trip fell from 1.3–2.6 ms to
0.01 ms a step, and replayed decode steps still run 1.046–1.055× launch by
launch (DeepSeek, tg64 on `spark-b`: 20.34–20.46 against 19.39–19.44
tok/s, about 2.6 ms of device time a step): not a rounding error, so
capture and caching stay, with the pins. DeepSeek then decodes at
1.016–1.022× llama.cpp's fusion-off, graphs-on arm measured in the same
session (20.02 tok/s; two runs of three passes, 0.990–0.996× the
fusion-on default's 20.54) ([graphs](experiments/fast-swap/graphs.md#re-measured-with-a-lease-per-request-spark-b-2026-09-28)).
*Qwen3.8 (M3 MTP slice, 2026-09-28):* its decode graphs landed. The
n-gram row gather reads its row count from pinned memory the host writes
before each job, over a grid of the shape's lookups, so the count is data,
not a launch parameter; verify and draft shapes are captured too. Across
a full swap (Qwen3.8 out for the image pipeline and back, `spark`), a
prepared return replayed the one decode graph captured before it for all
16 continued steps, bit-identical to the unswapped continuation
([qwen38-mtp](experiments/qwen38-mtp/README.md#correctness)).

**Reopen if.** A model must move between swaps (then per-node parameter
updates or re-capture after a relocation), a kernel's parameters come to
depend on per-step host data, graph memory grows past what a fixed
per-model allowance covers, or captured replays stop matching launches
bit for bit.

**Amended 2026-10-02** (DeepSeek four-request batching and its challenge;
the reopen condition on graph memory met). With request slots and waves,
the plans and graphs a model kept outgrew the start guard's uncounted
margin: a churn of shapes pushed a GB10 into swap. Each runner now caps
its plans and graphs, by count and by counted bytes, least recently used
dropped, and reports the most they can hold (`Served::plan_host_bytes`,
`engine/planned.h`), which the guard sets apart. A swap drops the outgoing
model's plans and graphs, so the guard sets apart only the largest model's
bound: keeping every model's refused DeepSeek at 262K with DSpark beside
Qwen3.8. Places stay pinned; a returning model plans and captures again
(a prepared return planned again in 0.04 s; the challenge's 0.42 s over
122 captures counts capture and instantiation only), so a swap table's
prepared return no longer replays graphs captured before the swap.
Both the fixed caps and the unconditional drop at swap-out are interim.
The drop discards graphs whether or not memory is needed, ahead of the
idle weights the owner's reclaim order frees first; the owner's policy
(2026-10-02; a separate task) replaces both with dynamic caches that
grow into free memory and are reclaimed only under pressure, in order of
measured restore cost per byte freed, least recently used within a kind.

**Amended again 2026-10-02** (the owner's policy, built; D-055 as amended
the same day; [memory-pressure](experiments/memory-pressure/README.md)).
The caps and the drop at swap-out are gone. Every plan and graph a model
keeps is charged to the node as it is kept (`engine/planned.h`
`PlanAccount`, `PagedNode::ChargeHost`): past a floor the start's guard
sets apart, what one step of the largest model holds at once
(`Served::plan_floor_bytes`: 7.5 MiB for DeepSeek with DSpark, one
wave's plans or a chunk's beside its draft; for Qwen3.8 a paired unit's
target and draft waves together), and beside it the one scratch arena
every plan's first build uses (the largest estimate, about 17 MiB), the
charge is a pinned runtime extent
inside the execution budget, so it grows into free room and is given back
through the node's one reclaim order when growth, a swap's incoming model
or pressure from outside needs it (GreedyDual over measured costs, D-055
as amended: each kind least recently used first, stale plans and graphs
eventually before fresh idle state, the running model's in-use floor and
a running step's never). A capture that does not fit even after
reclaiming what costs less to restore than a graph is not made. A
graph's charge (16 KiB a launched node) is checked against what its
capture took of the device's free memory, which the teardown logs
beside it. A swap keeps both models' plans and
graphs, so a prepared return replays graphs captured before the swap
again, as before the interim drop (the swap table checks it); the
places stay pinned. A plan's arena now holds what its graph uses (a
DeepSeek decode plan 1.8 MiB of a 9.4 MiB estimate). The image pipeline's
recorded step is charged the same way. **Reopen if** a model must move
between swaps, as above.

**Amended 2026-10-08** (M3.5's internal partial-weight foundation;
[comparison and recovery controls](experiments/partial-weight-eviction/README.md)).
The internal full/partial benchmark can spill whole outgoing live state,
retain clean inactive prepared weights at pinned addresses, and reload only
the incoming closure's missing extents. Global GreedyDual selects across all
inactive owners, protecting the complete incoming closure, live leases and
registrations. The completed outgoing request ends even with zero victims.
Selected weights are evicted in batches; parked backing stays charged, and
only actual completed catalog releases count as free capacity. Incompatible
or surplus selected backing is released before a load that needs its class.
Rollback preserves preexisting incoming and unrelated caches, removes only
new additions and restores only missing outgoing extents. Spill membership
and durable records commit after readiness; failed undo preserves only state
whose saved generations and files are proven intact.

Ordinary serving still uses full eviction. The current same-binary bounded
factor saves 18.3% prepared first-output time and 19.5% read bytes, but cold
first-arrival is 11.9% slower with nonoverlapping ranges. The never-worse-than-
full adoption gate remains open in M3.5. No public opt-in, configuration or
on-disk format changes are introduced. M6 retains its broader shared-prefix,
retention-policy and workload qualification. Storage accounting now records
positive completed READ bytes, including padding and state, excluding writes,
zero-fill and failed or unsubmitted work; it does not estimate a whole model.

**Amended 2026-10-03** (wave lanes, under the owner's delegation of M3
judgement calls; D-086 as amended the same day). A capture still begins
and ends on the model's stream, but a DeepSeek wave's graph also records
its lanes' fork and join: the launch context's own lane streams wait on
an event of the model's stream, are captured into the same graph through
that dependency, and are joined back to it before the capture ends, so
the graph is one replay on the model's stream as before. The lanes'
streams, events and scratch pools are the launch context's, made once at
bind and destroyed with it after its graphs; their pools are fixed
places in the node's workspace, as the stream's pool is.

## D-089: A model of several components is one v0 artifact per component and a content-addressed composition that names them by ID  (2026-09-28, status: accepted by the main agent under the owner's overnight delegation (2026-09-28); confirmed by the owner, 2026-09-28; experimental under D-018 like the rest of v0; settles plan.md's M3 open question and artifact-format.md's "Companion and multi-component artifacts" for pipelines; the composition's version 1, which may carry the model's spec and needs no model_index.json, in D-113)

**Decision.**

- **Components stay ordinary artifacts.** Each component of a pipeline
  (Qwen-Image-2.1's text encoder, denoiser and VAE) is imported from its
  own checkpoint folder as a D-056 v0 artifact, unchanged in format: its
  architecture is its config's `model_type` or, for a diffusers
  component, its `_class_name`; its sources are pinned by path.
- **A composition joins them.** A new document, `jitllm-composition`
  version 0, in the same installed store: a directory named by the SHA-256
  of its canonical `manifest.json`, holding that and `meta/` only. The
  manifest names the pipeline's architecture (model_index.json's
  `_class_name`), each component by role, artifact ID and that artifact's
  architecture, and the pipeline's own metadata kept verbatim
  (model_index.json, which it must keep, the scheduler's and processor's
  files), with the same strict-JSON, canonical-order, source-coverage and
  cap rules as an artifact manifest. It holds no data shards.
- **Nothing is copied between artifacts.** A component two compositions
  share (the same text encoder imported with the same converter and kept
  files has the same ID) is one artifact: stored, verified and replicated
  once, and one set of resources for whatever binds it. A component's phase
  reads only that artifact.
- **Readers.** The M0 prototype writes and verifies compositions
  (`import_m3.py compose` / `verify-composition`); `artifact/composition.h`
  reads one natively, in the prototype's rule order; a component is opened
  with `Artifact::Open` and its architecture compared with the recorded
  one.

**Context.** artifact-format.md left "manifest references to another
artifact by ID, with shared resources counted once" open for M3, before
Qwen-Image's pipeline and DeepSeek V4's DSpark drafter are imported. One
artifact for the whole pipeline would have needed prefixed resource names
(the components' tensor names and config.json files collide), a changed
pinned planner (layout.py derives the architecture and source identity per
folder) and would store a shared text encoder once per pipeline. References
at artifact granularity need no change to v0 artifacts at all.

**Consequences.** D-054's installer and archive must treat a composition's
components as dependencies: removing an artifact a composition names, or
replicating a composition without its components, is refused (M5). A
drafter that reads its target's tables (DSpark) is expressed the same way,
as a composition of the drafter's artifact and its target's, the drafter
binding the shared tables from the target's artifact; that binding is
settled with its import. The M5 C++ verifier gains the composition's rules.
*DSpark's import (M3 speculation slice, 2026-09-28):* the drafter is its
own v0 artifact (`dflash`, 10.89 GB) and binds its target's token table
and output head at load (`model/dspark.h` `BindDspark`), reading the
target artifact's resources, so the target's extents serve both and
nothing is copied. No composition document is written for the pair yet:
version 0 requires model_index.json, a diffusers file a drafter pair does
not have; a drafter composition form comes with the installer's
dependency tracking (M5).
*Qwen3.8's MTP block (M3 MTP slice, 2026-09-28):* imported the same way,
as its own drafter artifact (`qwen4exp-mtp`, 1.6 GB, from the checkpoint's
last shard alone), binding the target's token table and head. A stored MTP
layer may therefore be a separate artifact, not only groups in its target's
artifact: the target's 104 GB artifact and the records that name it stay
unchanged ([qwen38-mtp](experiments/qwen38-mtp/README.md#import)).

**Reopen if.** A component needs another artifact's resources at finer
than artifact granularity in a way roles cannot express; the installer's
dependency tracking proves cleaner with components embedded; D-018's gate
fixes a different compatibility policy.

## D-088: Unicode data under the Unicode License V3 may enter the core; the tokenizer's tables are generated by llmpalooza from pinned UCD 15.1.0 files  (2026-09-28, status: accepted by the owner on 2026-09-28, "Unicode license accepted"; proposed by the M3 tokenizer slice while the owner was away; amends D-017's core allowlist, for data only; closes first-slice.md's Unicode-table gate; the explicit Unicode-3.0 admission subsumed by D-091, which admits every permissive license)

**Decision.** The owner accepted it on 2026-09-28: "Unicode license
accepted".

- **Provenance, established.** llama.cpp's generated `src/unicode-data.cpp`
  at the pinned `b29c606e` is exactly UCD 15.1.0: regenerating it with its
  own `scripts/gen-unicode-data.py` logic from UCD 15.0.0, 15.1.0, 16.0.0
  and 17.0.0 reproduces the category, lowercase and uppercase tables from
  15.1.0 alone (15.0.0 differs in 59 ranges, the later ones in more), the
  whitespace set is PropList.txt's White_Space, and the NFD table matches
  15.0 and 15.1 alike. Its last regeneration was in May and June 2024, when
  unicode.org's "latest" was 15.1.0. The inputs are Unicode, Inc.'s data
  files, which its terms of use place under the Unicode License V3
  (licensing.md).
- **Eligibility.** D-017's core allowlist gains Unicode-3.0 for data derived
  from Unicode's data files, not for code. It is a permissive, notice-only
  license (OSI-approved), and its notice already ships in every package
  (licensing.md, decision 4 of 2026-09-24). The alternatives were an
  optional module for the core tokenizer's tables, which would make the
  tokenizer optional, or no Unicode data at all.
- **Own tables.** Llmpalooza does not copy llama.cpp's file.
  `tools/gen-unicode-tables` generates `src/tokenizer/unicode_data.cc` from UnicodeData.txt,
  PropList.txt and DerivedNormalizationProps.txt of UCD 15.1.0 (and, since
  2026-10-02, SpecialCasing.txt and DerivedCoreProperties.txt, for Python's
  case operations in the chat templates), each pinned by SHA-256, with its own layout (two-stage tables, NFC data) and no use of
  Python's `unicodedata`. The file declares `Apache-2.0 AND Unicode-3.0` and
  Unicode's copyright. UCD 15.1.0 keeps the pre-tokenizers' classification
  identical to llama.cpp's, the oracle for DeepSeek V4.
- **Until accepted,** the tokenizer linked into tests only, under a
  configure check that failed if `llmp` or `llmp-runtime` linked it or
  the chat renderers. Acceptance removed the check: shipped binaries may
  link both, and a package whose executables are built from the tables
  lists Unicode-3.0 in its copyright file and SBOM and carries the notice
  (licensing.md).

**Context.** plan.md's M3 entry requires the Unicode tables' provenance
cleared under D-017 before the native tokenizer is adopted;
first-slice.md and licensing.md recorded the gate: the generator reads a
moving URL and Python's Unicode data, and D-017 did not list the Unicode
license. The coordinator's brief called the license permissive; the owner
was away, so the amendment was proposed rather than taken, and the owner
accepted it on return.

**Consequences.** licensing.md records the tables' provenance record.
Changing the UCD version is a new generation and new reference fixtures,
since it can change tokenization against a reference (tokenizer.md records
the one known effect: Unicode 16.0 emoji, which Hugging Face's Oniguruma
already knows).

**Reopen if.** Unicode's terms change; a reference moves to another UCD
version.

## D-087: Fast full model swap first: M3 on one Spark, M4 on two; the later milestones move back two places  (2026-09-27, status: accepted by the owner in the interview on 2026-09-27; re-sequences the 2026-09-23 ladder; amends D-068's execution timing for speculation, D-052's EXL3 milestone gates, D-082's discrete-GPU timing and D-036's first runs of its canonical pair; triggers D-086's graph-capture reopen condition; the owner's decisions of 2026-09-28 added: Qwen-Image in BF16, model weight licenses gate nothing, M4's conductor development-only; an outside review's additions of 2026-09-28 noted)

**Decision.** After M2, the owner's first real work is fast swapping of
whole large models. The owner decided, in an interview on 2026-09-27:

- **The ladder.** The new M3 is a fast full swap on one Spark, and the new
  M4 is a fast full swap on two. Every later milestone moves back two
  places, and the old M4a becomes M6a:

  | 2026-09-23 ladder | Now |
  | --- | --- |
  | M3 One resident model | M5 |
  | M4 First useful product | M6 |
  | M4a Configured placement | M6a |
  | M5 Demand-paged MoE | M7 |
  | M6 Sharding | M8, sharding under pressure and failure |
  | M7 Performance and new decoding modes | M9 |
  | M8 Product and release | M10 |

- **M3's models,** in order, each in its reference's quantization:
  DeepSeek V4 Flash 0731 GGUF UD-Q2_K_XL
  (`unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93`, adopted over the
  `e3aa0d6a` revision on the Sparks, a new ~97 GB download per node);
  Qwen3.8 Flash Next in NVFP4 and MXFP8, like Mia's single-Spark build
  (`Mia-AiLab/Qwen3.8-Flash-Next-NVFP4`, to be pinned); and Qwen-Image-2.1
  in BF16, like diffusers (below).
  Qwen3.8's kernels are the fastest correct from any source under
  llmpalooza's dispatch (D-053), chosen per operation by a quick A/B: GGML's
  NVFP4 matmul, vLLM, FlashInfer or CUTLASS kernels, or our own, with
  licenses per D-080.
- **M4's models:** GLM-5.3 Flash first
  (`MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks@c1b7d4c`, EXL3), then
  DeepSeek v4.1 Flash, sharded across both Sparks, each node holding its
  shard on disk and the conductor loading both at once.
- **The cycle:** A→B→A, driven by a native CLI harness in
  `llmp-runtime` (tokenize, prefill, decode, detokenize).
- **The swap time:** the goal is about 10 s from the swap request to the
  first token of a short prompt, in a running process, including page-in,
  setup and graph and tuning restore. The owner: "10s is aspirational and
  we should get as close as possible but even 20s would be a massive win."
  So the exit criterion is at most about 20 s, and the report gives each
  measured swap against both numbers.
- **What is resident:** large sparse lookup tables (Qwen3.8's PLE, later
  v4.1's Engram tables) may stay on the SSD with rows paged on demand
  (D-035); everything else is resident before the first token.
- **Conversation state:** A's KV is spilled on swap-out through M2's
  write-back path and restored on return, with no re-prefill; its cost
  counts in the swap time.
- **Import:** M0's Python prototype importer makes the D-056 artifacts
  for now; the C++ importer and verifier stay in M5.
- **Baselines,** installed and run on the Sparks by us: MiaAI's
  configurations, TensorFold, llama.cpp for the GGUF, and vLLM or SGLang
  where they support these models. Mia's Qwen3.8 cold start runs once and
  is recorded as a measurement; its prefill and decode are then measured
  on the same warm server. For the image, diffusers is the speed and
  format reference, and stable-diffusion.cpp's GGUFs an additional quality
  and format comparison.
- **Correctness, coarse:** for the LLMs, greedy tokens match the
  same-format reference on a short prompt set, with small logit
  differences allowed, and perplexity on a fixed text is within a few
  percent. Our own swap and restore cycles are bit-identical. The image
  output is close to the reference pipeline's for fixed prompts and seeds
  (a simple image-similarity bound), swaps in and out with the text
  models, and is not more than 10% slower.
- **Performance and memory** (D-085): prefill and decode are not more than
  10% slower than the reference, and peak memory is at most about 1.1×
  the reference's.
- **Pulled into M3:** the native tokenizer and chat templates (from the
  old M3); CUDA graphs for decode, restored at fixed VAs across swaps;
  speculative decoding in the core (MTP, DSpark or DFlash2, as each model
  supports; from the old M7), because every published Mia and TensorFold
  decode number uses it; the MoE execution each model needs, resident (from
  the old M5; no demand-paged experts); the models' new attention and
  mixing layers (sparse attention with an indexer, hyper-connections,
  Gated DeltaNet and linear attention); and, at the end, a minimal
  OpenAI-compatible `/v1/chat/completions` once the swap floor is proven.
  The service hardening (the io_uring system-call filter and the single
  job reaper) stays with the old M3's content in M5.
- **Pulled into M4:** the needed parts of the old M4a (a configured
  conductor that loads both shards at once) and of the old M6 (sharded
  execution).
- **Discrete GPUs** (D-082): fast-swap work there comes after the two-Spark
  swap, as a later slice or milestone, not in M3 or M4.

The owner added three decisions on 2026-09-28:

- **Qwen-Image-2.1 runs BF16 weights, like diffusers.** Diffusers is both
  the speed and the format reference for llmpalooza's image run.
  stable-diffusion.cpp's GGUFs stay an additional quality and format
  comparison. GGUF quantizations may come later if memory matters.
- **Model weight licenses do not gate llmpalooza.** The owner: "Allow DFlash2.
  We never ship weights for anything ourselves so the model licenses don't
  matter." Llmpalooza never distributes model weights: users supply
  checkpoints, and artifacts are made locally from them. So a model's
  weight license does not block import, execution, baselines or support in
  llmpalooza; it is recorded for information only, and the support matrix may
  note it for users. This makes D-002's 2026-09-20 scope note an explicit
  rule. GLM-5.3's DFlash2 drafter (CC BY-NC-ND 4.0; Apache-2.0 since
  2026-11-10, `incoai/GLM-5.3-Flash-DFlash2@6cc6c481`) is allowed: M4's
  speculation may use DFlash2 or MTP, whichever is faster and correct, as
  with Mia. Code licenses are unchanged (D-002, D-017, D-080): kernels,
  runtimes, and scripts or recipes we incorporate or run, such as MiaAI's
  AGPL files, stay under D-080's policy.
- **M4's minimal conductor is development-only.** It runs over the direct
  Spark-to-Spark link, trusted like loopback, is off by default, and is
  documented as development-only, not a supported deployment. Mutual TLS
  (D-038) arrives with M6a (D-014).

**Note (2026-09-28): an outside review's additions.** Scope and order are
unchanged; plan.md's M3 and M4 fill these gaps:

- **Speculation's targeted checks move with it** from M9 to M3's exit, and
  to M4's by inheritance: forced rejections leave no stale state, output
  after a rejection equals non-speculative greedy output bit for bit,
  rollback composes with a swap, and sampled speculation passes a coarse
  distribution check. M9 keeps the new modes, tuning and the broader gates.
- **M4's minimal coordinated readiness:** both ranks ready before any
  collective, and a bounded abort on either rank's preparation failure.
  M8 keeps general recovery and the pressure and failure matrix.
- **The initial resident expert layout** (pointer table or uniform stride,
  per format) is chosen and proven in M3; compaction and demand paging
  stay in M7.
- **Oracles and comparators:** each model has a same-format correctness
  oracle; TensorFold and other cross-quantization comparisons report speed
  and memory only.
- **Swap acceptance tables** in M3 and M4, whose defaults are
  owner-adjustable: every ordered pair run as A→B→A, the worst LLM↔LLM
  swap the headline; A's 8K-token state spilled and restored and counted,
  with a 0-context swap also reported; the ~10 s goal and ~20 s bound for
  swaps whose graphs and tuning were prepared earlier in the process, and
  first use no worse than about 2× the bound; the LLM endpoint at B's first
  generated token, the image endpoint at the first denoising step's output,
  with full image generation timed against diffusers under D-085; bytes
  read, read throughput and peak memory per swap. Also owner-adjustable:
  M4's 30 s readiness timeout, and the sampled-speculation check's size
  (4 prompts × 256 seeds × 8 tokens) and bound (total variation ≤ 0.1).

**Context.** Research notes for the interview (not in the repository)
gathered the facts that shaped this; plan.md's M3 and M4 carry the ones
that drive work, with their provenance.
- The load times to beat are long. Mia's vLLM Qwen3.8 takes 10 min 51 s
  to `/health` and 12.2–14.1 min on another lane; TensorFold loads
  Qwen3.8 in about 90 s and Mia's GLM loads in 65–70 s cold (all
  creator-reported). In our M0 run of the pinned llama.cpp server,
  switches between DeepSeek V4 and Qwen3.8 took 75–93 s to first token,
  after a 99.5 s initial load (measured, one run;
  [full study](experiments/paging-feasibility/full-study.md)).
- At the measured ~13.3 GB/s at-rest read rate, DeepSeek V4's 96.83 GB is
  about 7.3 s of pure transfer (computed), so ~10 s holds only if
  eviction, backing, mapping, setup and warm-up overlap the read or fit in
  the remaining 2–3 s. Creating and mapping backing costs about 5 s of
  serial work per such model (computed from measured per-extent medians),
  which reusing the evicted model's backing (D-033, D-081) avoids.
- Every model in scope has attention and mixing layers that llmpalooza's
  build does not compile, and every reference decode number uses
  speculation, so matching the references needs both in M3.

**Consequences.**
- plan.md's ladder, M3 and M4 sections, and every forward-looking
  milestone number in the living docs, code comments and tests follow the
  new numbering. The M0–M2 records and the decision entries before this
  one keep theirs; the preamble above and a note in each record give the
  map. Decisions whose status lines name a milestone carry a note.
- D-068's speculation executes in M3 and M4 for their models; the
  remaining speculative and block-diffusion shapes stay in M9.
- D-052's resident EXL3 gates on the small fixtures move with the old M3
  to M5 and its switching evidence to M6; flagship EXL3 serving comes
  first in M4.
- D-086's reopen condition ("M3's serving needs graph capture") is met:
  decode graphs need the relocation proof before they run.
- D-036's canonical pair (DeepSeek V4 Flash and Qwen3.8) first runs in M3
  as full swaps; its benefit target stays in M9.
- Widening the narrowed GGML build to the models' operations is a
  source-lock change on the heavy path (D-057, D-084).
- The new recipes, kernels and other code are pinned and audited before
  use ([licensing.md](licensing.md)); none is cleared by this entry. The
  new checkpoints are pinned, and their licenses recorded for information.
- The owner, 2026-09-28: "Gate on same format for now but add
  TensorFold's format for future implementation and optimization." In M3
  and M4, D-085's speed and memory bounds are gated only against each
  model's same-format comparator. TensorFold (MLX affine 4-bit) and other
  cross-quantization comparators are reported, not gated. TensorFold's
  format is an M9 item. Once llmpalooza runs it, TensorFold becomes a
  same-format oracle and a gated comparator for those models.

**Reopen if.** The 20 s bound proves structurally out of reach (the read
plus the work that cannot overlap it exceeds it), a model's reference
format cannot be supported under D-017 and D-080, or the owner moves the
product milestones ahead of the swap work.

## D-086: The M2 operation contract: registry-bound implementations run as device jobs over leased closures, with itemized phase envelopes and a catalog-exact memory account  (2026-09-27, status: accepted; settles the backend proof's P6; makes D-053's contract concrete; records D-052 as amended by D-085, D-053 and D-081 after the proof; its "M3's serving needs graph capture" reopen condition met by D-087's decode graphs, and answered on 2026-09-28 by D-090: graphs replay at pinned places; a job's own lease amended by D-093: a request may hold one lease for all its steps; its one stream amended 2026-10-03: a run may fork onto the launch context's lanes and join back)

**Decision.** What M2's backend proof built and checked becomes the
internal contract M3 builds on
([report](experiments/backend-proof/README.md)).

- **The operation contract.** An operation (`execution::Operation`) has one
  or more compiled implementations. An implementation:
  - refuses on the host, before anything is queued, whatever its launcher
    would assert on or read or write out of bounds (`kRejected`);
  - queues only on the provider stream it is given, with llmpalooza's
    handles (GGML's K-C context, the lent cuBLAS handle, ExLlamaV3's
    launch context and lock area);
  - draws scratch only from declared workspace, its bound checked before
    submission;
  - allocates, synchronizes and creates handles never;
  - returns a launch error as a fault (`kUnknown`), which stops its
    context, and never aborts the process.

  A phase is one plan bound through the registry and run as one device
  job (`scheduler::LaunchWork`). The job holds a lease on the phase's
  whole closure (weights, state, activations, scratch, workspace and
  staging) until the fence after its work completes. A job only queues;
  its launches may still wait in the driver for room in the stream's
  queue (RE-029). Cancelling stops further submission. Queued work
  completes, and its leases hold until the fence (BP-L1, BP-L3).
- **The registry** (`execution/registry.h`). Each program assembles it
  at build time from the modules it links; there is no runtime plugin ABI
  (D-053). An identity covers the source, the prepared tree's digest, a
  digest of the module's own files, the SDK, target, device architecture,
  build type, assertions, sanitizers and a variant naming the launchers.
  A plan names one implementation per operation, and its identity is a
  SHA-256 of them in order. Resolution binds every operation or rejects
  the plan as unsupported or stale; nothing is substituted. As built:
  - GGML-derived, K-C (GGML's launchers under llmpalooza's context):
    `rms_norm`, `rms_norm_mul.fused` and `.unfused` (the core pair of one
    operation), `add`, `mul`, `mul_mat.mmvf`, `mul_mat.mmf`, `get_rows`,
    `set_rows`, `rope.neox`, `rope_set_rows.fused`, `soft_max`, `cont`,
    `swiglu`, `convert`, `flash_attn_ext.vec` (forced),
    `mul_mat_add.mmvf_fused` and `mul_mat_glu.mmvf_fused`;
  - GGML-derived, K-L: `mul_mat.cublas`, a recorded llmpalooza copy of GGML's
    `static` cuBLAS launcher with one host plan, and its copied
    `k_compute_batched_ptrs`;
  - EXL3, K-L (llmpalooza launchers replacing ExLlamaV3's ATen wrappers):
    `exl3.linear.gemm`, `exl3.linear.gemv` (the pair of one operation at
    up to eight rows), `exl3.linear.reconstruct`,
    `exl3.linear.reconstruct_fused`, `exl3.multi_linear.mgemm` and
    `exl3.bias_add`.
- **The patch set** (D-077). GGML: 0001 makes `ggml_cuda_error` return
  instead of abort, turns off `ggml_abort`'s backtrace, and has the build
  decide PDL rather than the environment; 0002 adds llmpalooza's build.
  ExLlamaV3: 0001 removes `util.cuh`'s exiting checks and NVCC-rejected
  `register` specifiers; 0002 adds llmpalooza's build and instance unit; 0003
  reduces the reconstruction, Hadamard and bias-add sources to their
  kernels. A new patch or kernel changes this record and
  [licensing.md](licensing.md).
- **Phase envelopes** (D-050). `E` is the closure's unique bytes plus the
  working set. The working set is itemized from the plan and pinned by
  tests:
  - FP16 (FP16-U and FP16-F alike): activations n × 611,328 bytes, the
    plan's pool bound, the input copies and the logits
    ([table](backend-proof.md#memory-and-workspace-the-m2-gate-in-exl3-bringupmd));
  - EXL3 (EXL3-G and EXL3-O alike): the placement region plus the
    attention pool (the tightened table there).

  Every run in the report reached its bound exactly or stayed below it.
  `ProgramContract` and `PlanProgram` (`execution/program.h`) turn these
  into D-050 envelopes and explain refusals (BP-V3); they express D-068's
  shapes without executing them (`unit.ShapeScenarioTest.*`).
- **The memory account.** Following the owner on 2026-09-27, the catalog
  accounts exactly for llmpalooza's own bytes, and the whole process is judged
  loosely:
  - *Catalog-exact, per profile:* weights (the artifact's bytes, padding
    reported), KV in its declared layout, `E` per phase kind, and the
    persistent pools outside `E`:
    - the landing zone, 16 MiB (D-081);
    - FP16: the cuBLAS workspace, 32 MiB, and the token table's declared
      host copy;
    - EXL3: the lock area (4,202,760 bytes), the F32 norms and the
      multi-GEMM tables;
    - the pinned staging for inputs and logits.
  - *`F`, per profile,* is what the process holds beyond the catalog:
    handles, module state and lazily loaded library code. It is not
    itemized. Peak device memory, read from ordinary counters (driver free
    memory, `MemAvailable`) in a quick run, must be at most about 1.1× the
    reference engine's (the FP16 bridge's llama.cpp, ExLlamaV3). This
    replaces the census protocol and its per-byte `F` caps (D-085). It
    passes: 0.81–0.96× the bridge on the FP16 arms, 0.82–0.87× ExLlamaV3
    on the EXL3 fixtures.
- **Status of the decisions the proof tested.**
  - *D-052*, as D-085 amends it: the EXL3 companion runs natively in M2,
    exact against upstream and within Tier C, resident, paged, evicted,
    written back and restored. Its kernel-time gate is replaced by
    end-to-end parity once serving works.
  - *D-053* holds as built: llmpalooza owns streams, workspace, handles,
    fusion and completion; plans select between implementations
    (fused/unfused RMSNorm, EXL3 GEMM/GEMV); nothing is substituted. BP-S3
    shows FP16 and EXL3 alternating in one process, each on its own
    stream and launch contexts, over one catalog, zone and workspace.
  - *D-081* stands: BP-F1 passed on device VMM, page-in through the zone
    runs at disk speed, and write-back takes the zone's reverse path.

**Context.** Backend proof stage P6
([backend-proof.md](backend-proof.md#stages)) asked for this record before
M3 builds serving on it. P4 (write-back through the zone) and P5 landed
in the same change; the [M2 record](m2-record.md) and the report list them.

**Consequences.**
- Spill in M2 is process-private: the harnesses write it to an unnamed
  `O_TMPFILE` in their output directory, so no spill format exists yet.
  D-055's spill role, marker, digests and retention arrive with M4.
- A kernel module that synchronizes, allocates or creates a handle during
  a job breaks this contract. So does a phase whose working set is not
  itemized.

**Reopen if.**
- M3's serving needs graph capture: pointer tables and captured graphs
  then need the relocation rules. *Met; answered by D-090 (2026-09-28):
  places are pinned, and a job may replay a graph captured on its stream.*
- A phase kind's working set cannot be itemized from its plan.

**Amended 2026-10-03** (wave lanes, under the owner's delegation of M3
judgement calls; [wave lanes](experiments/deepseek-batching/README.md#wave-lanes)).
"Queues only on the provider stream it is given" now reads: queues on
the provider stream it is given, or on a concurrent lane of the K-C
launch context that forks from and joins back to that stream within the
same run (`LaunchContext::ConfigureLanes`, `BoundGraph::Run`). The
launch context creates its lanes' streams and events once, at bind,
outside any job and outside the provider, and owns them for its life; no
implementation creates one. Every lane waits for the given stream before
its first launch and the given stream waits for every lane before the
run ends, so the job's fence on the given stream covers all of its work,
and its lease, scratch (each lane's pool is carved from the declared
workspace) and failure handling are unchanged. cuBLAS steps stay on the
given stream, whose handle and workspace they borrow.
- The loose process-level memory comparison fails and the excess is
  llmpalooza's own.

## D-085: Anything that runs longer than 10 minutes runs only when its result is needed  (2026-09-27, status: accepted; the owner added speed before bit exactness on 2026-09-28 and the tie-aware greedy rule on 2026-10-03; amends D-084's milestone-gate tiers, D-061's tiers, and how D-079's protocols are sized; coarse ~10% / 0.909x–1.10x performance qualification floor superseded by D-142 on 2026-11-23)

**Decision.** The owner, on 2026-09-27: any operation that takes more than
10 minutes should run "only when actually necessary and not as part of any
regular cadence or gate … We can always debug backwards for some things if
they are found later but we want to maintain a rapid forward pace on
development." An operation is one command, run, session or batch, measured
in wall time, including any wait for a lock or an idle host. One over 10
minutes runs only when its result is needed now for one of these:
- a question in front of us that it decides;
- a bug it chases;
- a change that directly touches what it checks;
- something that ships to users.

It is never part of a per-slice check, a review round, a milestone gate
or any other regular cadence by default. Before starting one, the agent
states its expected wall time and why it is needed, and runs the narrowest
form that answers the question. That means reusing existing calibrations
and reference runs, and preferring one session to several and one target
to a whole tier.

**Context.** Several multi-hour operations were run and later unwound
without adding value in proportion to their delay:
- the workstation tiers, 30–60 minutes each per round (D-084);
- calibration and holdout batches of about 24-minute timing sessions
  (BP-F2's protocol needs 8–9);
- the nsys census batches;
- a 5-hour contention with the workstation's measurements.

The machinery around development was holding it back.

**Consequences.**
- Milestone gates keep the Spark set and the short checks. The workstation
  tiers (`check`, `check:full`, `check:spark`) run only for a change that
  needs them (D-084's list), before a package ships, or to chase a
  finding, and then only the needed target, not every tier.
- Pre-registration (D-079) still applies to any gated measurement that
  does run, but protocols are sized to this rule. The owner decides which
  long gates remain.
- A regression that a skipped long run would have caught is found later
  and debugged backwards. The note says what did not run.
- **Performance parity is judged end to end, once code is operational.**
  The owner, on the same day: "We just need to make sure once we have
  operational code that it performs at least as fast as the reference for
  each engine."
  - This replaces per-kernel timing gates. BP-F2 does not run; it is
    D-052's EXL3 gate, and
    [M2's exit criteria](m2-record.md#exit-criteria-and-the-gate) allow this as an
    owner-approved tradeoff.
  - The retained-backing comparison's timed sessions do not run either:
    D-033 is retained on its deterministic replay.
  - Each engine's operational path (GGML against llama.cpp, EXL3 against
    ExLlamaV3) is measured against its reference when it serves, at least
    as fast, in a simple comparison.
  - BP-F1 already ran and stands.
  - A quick A/B session is fine when it helps select an engine or
    implementation (the owner: "You can do a quick A/B session if it
    helps select an engine").
  - These comparisons are coarse. The question is whether one side is
    more than about 10% slower than the other, so a few repeats on an
    idle host are enough, with no calibration or statistical protocol.
    Finer performance work comes later.
- **Memory is a measured tradeoff (owner clarification, 2026-10-13).**
  Prefer small allocations, but a speed or quality benefit may use any
  amount of memory that the complete workload can safely fit on the target.
  Report ordinary peak counters and capacity costs; the former ~1.1×
  reference limit is superseded for new qualifications. Catalog accounting,
  completion ownership, physical headroom and admission remain mandatory.
  Smaller experimental workspace loans are test conditions, not product
  ceilings. The census rules (v1–v3) and nsys passes remain retired; nsys
  is a debugging tool for a gap found in ordinary counters.
- **Speed before bit exactness (2026-09-28).** The owner: "Speed matters
  more than bit exactness." The default path takes the fastest correct
  kernels, fused or quantized differently from a reference engine's, and
  its correctness is judged coarsely against the oracle, as the
  [qwen38-native](experiments/qwen38-native/README.md) bounds do: greedy
  teacher-forced agreement within the near-tie bound and perplexity
  within 3%. A bit-exact kernel may stay as an optional reference mode
  where that is cheap, never at the default's expense. Llmpalooza's own
  determinism still holds: a swap, spill or restore leaves every later
  result bit-identical to the uninterrupted run's. Owner, 2026-09-29:
  performance over bit-exactness at the same quality. Defaults may change
  bits (reduction order, the seed-to-token mapping) but not output
  quality or the sampling distribution; trades of quality for speed are
  quality/performance modes, a runtime flag per model alias, off by
  default (the deferred quality/performance-modes item).
  *Owner clarification, 2026-10-12:* D-107's
  [original-model quality clarification](experiments/m36-numerical-audit/README.md)
  governs prospective numerical improvements. Existing bounds below remain
  historical controls, not automatically the acceptance budget for a new
  original-precision oracle. Same-implementation restore determinism stands.
- **The tie-aware greedy rule (the owner, 2026-10-03; refined after
  review the same day).** The fixed-history greedy control no longer fails
  on a few near-tie flips. It is judged against the model's pinned
  **reference run** for that history. For DeepSeek these are the
  output-A/HCA runs on full 4,096-row chunks (32K +1.075%, 128K +1.127%
  continuation), and for Qwen3.8 its recorded fast runs `hq-32k-fast` and
  `hq-128k-fast`. Changing a reference is the owner's decision, and so is
  a reference with an outside step past the per-step tolerance or more
  than two outside steps; `judge.py` refuses both. The references are a
  fixed quality baseline, so accepted changes don't ratchet it down; the
  owner may grant a specific, recorded exception for a big win, either
  re-basing a reference (for example after a change that improves
  quality) or accepting one configuration past the bounds (owner,
  2026-10-03). A new model or format sets its own reference from its
  first accepted run. Over the forced steps,
  with the oracle's token *o*, llmpalooza's
  argmax *c*, and the near-tie bound *B* recorded for that history (0.947
  nats for DeepSeek's 32K/128K histories, 1.765 for Qwen3.8's):
  - *c* = *o*, or the oracle's margin of *o* over *c* below *B*: as before.
  - Otherwise the step is outside. Each outside step must meet a per-step
    tolerance: llmpalooza's own logit margin of *c* over *o* below *B*, and its
    NLL of *o* less than *B* above the oracle's own NLL of *o*. This is an
    owner-accepted tolerance, not a calibrated test of a tie. At DeepSeek's
    step 249, the one step it has decided, llmpalooza's paths spread from
    0.65 to 1.13 nats of NLL excess (two runs of the phase-1 fast plan on
    one build, RE-031, gave 0.99 and 1.13), so it sits inside the engine's
    own variation there. From the oracle's side that step is no tie
    (probabilities 0.909 and 0.066).
  - At most max(2, the reference run's outside steps) steps are outside.
  - The oracle continuation's conditional perplexity ratio to the oracle's
    own (every engine sits above the oracle on its own greedy path, by a
    pair-dependent amount) is at most 0.5 percentage points above the
    reference run's. That is twice the largest repeat variation the
    records allow: 0.25 points between the two phase-1 fast-plan runs.
    Later repeats are bit-identical.
  - The other aggregate bounds stand unchanged: held-out perplexity within
    3%, and each history's retrieval and answer tasks.

  The rule is `judge.py greedy --reference REF`
  (`docs/experiments/long-context/judge.py`). `pass` applies it, and
  `strict_pass` reports the earlier rule; without a reference, `pass` is
  the strict rule. The re-scoring of every recorded configuration on
  both models is in
  [ds4-output-prefix](experiments/ds4-output-prefix/README.md#tie-aware-re-scoring-and-partial-chunks),
  which also records the partial-chunk default the rule admits. Each
  recorded run that passed the strict rule passes it too.

**Reopen if.** A regression that a skipped long run would have caught
costs more than the time the rule saves.

## D-084: One check set per slice, on a Spark; the workstation tiers at milestone gates and for host-only needs  (2026-09-27, status: accepted; amended by D-085; amends D-061's "`check` on every change" and its `check:full` for blast-radius changes, D-011's native ARM build as only a diagnostic, and the heavy path's fix/verify rounds in workflow.md)

**Decision.** The owner, on 2026-09-27: "We probably only need one set of
checks for everything except for a milestone gate as well (spark unless
linux host capabilities are needed to minimize contention)." Work lands in
larger slices, each checked once on its final state with the Spark set:
`mise run test -- spark-native --locked` on `spark-b` (the whole build
and every test, GPU tests included, in the core profile from locked
sources) plus, locally, the light steps a change touches (formatting of
changed files, the REUSE and header checks when files are added, the
tools/ tests it affects). D-061's workstation tiers run at each milestone
gate and for changes that need the Linux host: x86-64 or CPU-only builds,
qemu, the reference container, the package, toolchain or source-lock
changes, or behaviour only a sanitizer build shows. Review and challenge
rounds iterate on the Spark set, and a round that finds only low-severity
issues fixes them without another round.

**Context.** On 2026-09-26/27 an overnight run landed 17 commits. Each
review and challenge round re-ran `check`, `check:full` and `check:spark`
(observed at 30–60 minutes each in that run's logs), queued behind the
workstation's performance measurements (the host lock); that cost more
than the work. A `spark-native` build and full test run took 57 s of wall
time on `spark-b` on 2026-09-27 (401 tests, 27 on the GPU) and never
contends with the measurements. Two check tiers run at once on
one tree also clobbered each other's build directories.

**Consequences.** x86-64-only and CPU-only regressions, qemu-only,
sanitizer-only and clang-tidy findings surface at the next milestone gate
or host-needing change, not per slice; the milestone gate runs all tiers
on the milestone's final state. The per-slice build is `spark-native`,
which D-011 kept as a diagnostic; the cross build stays the release and
package profile and runs at every gate. Blast-radius changes keep the
challenge pass but no longer run `check:full` per slice. `spark-native`
has no sanitizer variants yet: a change runs `check:spark`'s sanitizer
builds only when its builder or reviewer names a specific risk that needs
them, and `spark-native` sanitizer presets are the intended follow-up.
At most about two streams of work run at once, each in its own worktree
and its own copy on `spark-b`. Checks never run
twice at once on one tree.

**Reopen if.** A regression that a per-slice workstation tier would have
caught costs more than the contention it avoids, hosted CI arrives, or the
workstation stops hosting measurements.

## D-083: Test and development builds check libstdc++'s preconditions; the package's build does not  (2026-09-27, status: accepted; amends D-059's project conventions; specializes D-066's standard-library rule)

**Decision.** The owner's decision of 2026-09-27, after an adversarial
challenge:

- **Where.** The `native`, `cpu`, `spark-native`, `cpu-asan`,
  `cross-asan` and `cross-tsan` presets set `LLMP_LIBSTDCXX_ASSERTIONS`, which defines
  `_GLIBCXX_ASSERTIONS` for every compile in the build: llmpalooza's libraries
  and executables, tests, benchmarks and third-party code, C++ and both of
  NVCC's passes. Never for test targets alone: an inline function or
  template instantiation compiled both with and without the checks is one
  symbol, and the linker keeps either copy, so a test could run the
  unchecked one.
- **Not the package.** Only `cross`, which builds the package, does not
  set it. `spark-native` does: D-084 made it the build each slice is
  tested with (`mise run test -- spark-native --locked` on a Spark), so it
  is a test preset, and the unchecked configuration is still built and
  tested as `cross`, on a Spark included (`check:spark`).
- **What it does.** A violated precondition in libstdc++ (`error()` on a
  `std::expected` that holds a value, `*` on an empty `optional` or
  `expected`, an index out of range in `operator[]`, `front()` of an empty
  container and the like) calls the static runtime's
  `std::__glibcxx_assert_fail`, which prints the file, line, function and
  condition and aborts, with or without exceptions and not through
  D-066's fatal path. Like a throwing library path (D-066), reaching one
  is a bug.
- **Tests read errors safely.** A test reads a `std::expected`'s error
  through `tests/support/expected_error.h` (`Failed`, `FailedCode`, or
  `Failed` with a projection), which gives nothing for a result that holds
  a value, so a wrong success fails its expectation; or after
  `ASSERT_FALSE(result.has_value())`. Never `.error()` of a result that
  may hold a value.
- **Enforced.** The toolchain contract test requires the macro exactly
  where the preset asks for it and a violation to abort; a death test
  sees one end the process; `sources.closure` requires every C++ and CUDA
  compile in the build's compile database to define it, or none to, not
  even as libstdc++ does itself for an unoptimized compile. GGML
  implementation identities (D-053) record whether the build has it.

**Context.** The challenge found that `EXPECT_EQ(result.error(), E::kX)`
on a result that holds a value reads the value's bytes as an `E`, and can
pass: an admitted plan's first bytes read as `ProgramError::kInvalid`
(shapes_test.cc had fixed its cases with a local helper, which the shared
one replaces). In the pinned GCC 16.2 library, `expected::error()` checks
`!_M_has_value` only under `_GLIBCXX_ASSERTIONS` or in constant
evaluation, and libstdc++ defines the macro by default only for
unoptimized builds; every preset builds RelWithDebInfo at `-O2`. Before the
tests were converted, the suite was built with the macro alone and run
(`native` and `cpu` on the workstation, `spark-native` with its GPU tests
on `spark-b`): nothing aborted, so no test read the error of a success
and no other expectation was passing vacuously. The 209 unguarded reads
in `tests/unit/` were then converted.

The package keeps libstdc++ as D-060 ships it. The checks add a branch to
every checked access, the hot path's included, and their cost is not
measured; and `__glibcxx_assert_fail` aborts directly, past D-066's single
fatal path and its bounded diagnostic. The sanitizer presets already run
the target's code with the checks, on a Spark included (D-061).

**Consequences.** New tests use the helper; review treats a bare
`.error()` in an expectation as a defect unless a preceding
`ASSERT_FALSE(...has_value())` or a failure branch guards it.
`_GLIBCXX_ASSERTIONS` also turns off
libstdc++'s explicit instantiation declarations for `std::string`, so
checked builds instantiate those members themselves; it changes nothing
in the package.

**Reopen if.** The checks' cost on the hot path is measured and found
negligible, and a violation can reach D-066's fatal path (then the
package may take them); a libstdc++ update replaces or redefines the
macro (a hardened mode or C++26 contracts); or a third-party component
cannot build with it.

## D-082: Discrete NVIDIA GPUs are a secondary target: device memory and the SSD, one active model, fast whole-model swaps; system RAM as a tier is designed for, not built  (2026-09-27, status: accepted; amends D-004's single hardware target and D-072's GB10-only judgment; sharpens D-026's posture on Apple silicon; assumes D-081's device-VMM residency and host-VMM landing zone; its M4 and M5 are M6 and M7 under D-087, and fast-swap work there follows the two-Spark swap; "Intel is out for now" amended by D-110 (Apple, then Intel, then AMD))

**Decision.** The owner, on 2026-09-27, added discrete NVIDIA GPUs (first
the workstation's RTX 3080 Ti) as a target "to keep the code flexible
while we're building it", scoped as: "I'd keep the SSD as the only second
tier and strictly focus on the fast swapping of models case, assuming only
one will be active at a time (selective paging could still be valuable if
both models don't use all of the RAM). That keeps the design clean as
well. We can architect for later supporting separate system RAM but I
wouldn't tackle that at this point."

- **What a discrete GPU is to llmpalooza.** One memory domain, the GPU's own
  memory, with its own budget `B`, and the SSD behind it as the only
  second tier. The workload there is a fast swap of whole models with one
  model active at a time; partial eviction and paging within device memory
  (D-008) still apply, so extents of the previous model that fit beside the
  active one stay resident. Host memory holds the runtime, the OS and the
  bounded landing zone that direct reads land in before the GPU copies
  each extent into device VMM over PCIe (D-034, D-081): the same path
  as on the GB10, so the discrete target needs no second storage design.
- **First-round scope.** Whole-model swaps, and selective retention and
  paging within device memory when two models partly fit. On-demand MoE
  expert paging from the SSD during a run (D-008's routing-driven page-in)
  is not in the first discrete round; it stays a Spark capability (M5).
- **The landing zone on a discrete GPU** is a declared host-memory pool
  outside the device domain's ledger: host memory is not a paging domain
  in the first round. It is bounded as on the GB10 (2 × depth × 2 MiB,
  8–16 MiB, D-081), and accounted and reported on its own, not in `B`.
- **The device budget `B` is configured** in the node configuration, never
  "all of the GPU's memory", since the GPU may also drive a desktop. The
  runtime and `llmp doctor` are to report the device's free memory at
  start once `B` is configured for a device (neither is built yet: today
  doctor reports total memory, and the runtime opens no device). Memory
  that other processes take from under `B` is a fault, reported, not
  something llmpalooza pages around.
- **One GPU per host.** Multi-GPU hosts are out of scope: llmpalooza uses the
  driver's device 0 (`CUDA_VISIBLE_DEVICES` selects which GPU that is;
  CUDA's default order is fastest first, not `nvidia-smi`'s). `llmp
  doctor` and the runtime judge GPU 0 only: a host whose GPU 0 the build
  has no code for fails even when another GPU would pass, other GPUs are
  reported with `use: none` and not judged, and more than one GPU is a
  warning.
- **System RAM as a tier is designed for, not built.** When it comes, it
  is a second memory domain with its own ledger and budget, and a transfer
  between domains is an explicit copy (as between two Sparks, D-004). The
  core gets no special case for it, no "CPU offload" branch: the ledgers
  are already keyed by domain (D-026). Nothing is built for it now.
- **Build.** The x86-64 `native` profile compiles its CUDA code for
  `sm_121` and `sm_86` (a GB10-only diagnostic benchmark excepted), as
  SASS only, from an explicit list
  (`LLMP_CUDA_DISCRETE_ARCHITECTURES` in its toolchain file, overridable
  with `-D`; never detected, D-011). GGML keeps `sm_121a` and ExLlamaV3
  (upstream's GEMM units and llmpalooza's instance unit alike) `sm_121` for
  the GB10, each with `sm_86` beside it. The GB10's code is
  compiled as before, and GGML's dispatch, which picks the highest compiled
  architecture at or below the device's, chooses the same code on a GB10;
  the native build's `sm_121` SASS was not compared byte for byte with a
  GB10-only build's. Spark profiles (`cross`, its sanitizer builds,
  `spark-native`) stay GB10-only, and configure refuses a discrete
  architecture for an AArch64 target. `CMAKE_CUDA_ARCHITECTURES` is not a
  second knob: configure refuses a value other than the profile's list, so
  llmpalooza's code, the kernel modules, what doctor reports and the test
  labels always agree. The added architecture goes into `native` rather than a
  preset of its own: the workstation tiers, which build `native` for each host-only change
  and before a package ships (D-084, D-085), then compile every
  kernel for the discrete target, which is what keeps the code flexible,
  and the GPU tests need no second build tree. The Spark check set of a
  slice (D-084) does not build `sm_86`, so a kernel that stops compiling
  for it is caught at the next workstation build, not in the slice.
- **`llmp doctor`.** Each GPU section reports its class: *unified*
  (integrated, one budget with the host, the GB10) or *discrete* (its own
  device memory), from the driver's integrated attribute. A GPU the build
  has code for is judged by what it needs. Both classes need a compute mode
  other than prohibited, device VMM whose device-local granularity can back
  2 MiB chunks (where weights and state live, D-081) and host-NUMA VMM
  that can (the landing zone, D-034, D-081). The build's `sm_121` code is
  for the GB10's unified memory, and every other architecture a build
  targets is a discrete GPU's, so a targeted GPU of the other class, or
  one whose class the driver does not report, is a problem. (This holds
  because discrete architectures are x86-64 targets only, and NVIDIA's
  other integrated GPUs are AArch64 Jetson parts.) Only GPU 0 is judged,
  as above; a host whose GPU 0 the build has no code for fails. The runtime
  refuses to start on the same judgment. The command, its arguments and its exit statuses are unchanged
  (D-072's public surface), so no surface version changes; which hosts
  pass is what changed.
- **Tests.** GPU tests that also hold on a discrete GPU carry the label
  `gpu-discrete` beside `gpu`: the device-memory and device-execution
  providers, the lanes, D-081's page-in path (direct reads through the
  host-VMM landing zone, copied into device VMM, evicted and reloaded), a
  GGML kernel smoke (identical results across `cudaMalloc`, device VMM and
  host VMM, and the launch context's rules), EXL3's GEMM kernels loading
  from the device's own SASS, llmpalooza's EXL3 launchers (the registry, the
  co-resident and lock-slot limits, faults, the over-read probe at the
  fixtures' shapes, two contexts at the co-resident limit), a phase of the
  native EXL3 plan binding and running, the EXL3 plan's GGML operations'
  over-read probe and host checks, the CUDA toolchain contract and
  `llmp doctor` (`smoke.doctor.discrete`). The test preset `native-gpu`
  runs only those, one at a time, with the host's driver: `mise run test
  -- native --gpu`. No other preset and no check tier runs them; on the
  shared workstation they run under its lock for GPU work. Tests that
  compare with GB10 records (recorded plans and launches, cuBLAS paths,
  cuBLASLt algorithms pinned on the GB10, register counts, upstream's
  choices as the GB10 sweep saw them) stay GB10-only, and a GB10-only test
  fails rather than skips on a discrete GPU: the Spark's doctor smoke,
  the recorded registers, the pinned reconstruction GEMM, the recorded
  decode-step start and the attention's recorded launches all failed on
  the 3080 Ti.
- **Exactness.** The backend proof's exactness gates stay referenced to
  the GB10. On a discrete GPU, results are judged by tolerance against CPU
  references, as the kernel smoke's oracles are, unless references are
  recorded on that architecture; bit-identity across memory kinds on one
  device still holds there.
- **Other platforms.** Intel is out for now. Apple silicon is in scope
  later in the project's life (owner: it "shares the same unified memory
  architecture as the sparks with similar challenges (but a completely
  different runtime and architecture)"): D-026's portable boundaries now
  serve a planned port, not only a possible one, though nothing is built
  for it yet. AMD keeps D-026's posture.

**Context.** Until now the Spark was the only target (D-004), and D-072
made `llmp doctor` fail on anything but a GB10; on the workstation it
reported that the build had no code for `sm_86`. D-081 moves weights and
state into device VMM on the GB10 and lands direct reads in a small
host-VMM zone. That is also the natural shape for a discrete GPU, which is
what makes this target cheap now.

**Evidence** (workstation: RTX 3080 Ti, driver 595.91.07, CUDA driver API
13.2, SDK toolkit 13.4).
- The GB10-only `llmp doctor` reported, for the 3080 Ti: not integrated,
  11.6 GiB, compute mode default, VMM supported, device-local and host
  NUMA node 0 backing both 2 MiB minimum and recommended. So the landing
  zone is available on this discrete GPU as on the GB10, although the
  device's PCI NUMA node reads -1.
- Every GGML and ExLlamaV3 unit llmpalooza builds compiles for `sm_86`
  unchanged, llmpalooza's EXL3 instance unit (P3) included. Before P2, rebuilding
  the `native` build's 38 CUDA objects took 1,092–1,126
  s of user CPU time with `sm_86` against 751–753 s without it (two rounds
  each, 16 threads, workstation shared with other builds, so wall times are
  not comparable): +46%. CUDA objects were about 47% of the per-job time of
  a full `native` build, so the whole build costs roughly a fifth more CPU
  time; the `cpu` and `cross` builds are unchanged. Not re-measured since
  P3 added the EXL3 instance unit.
- The `native` build's `llmp doctor` on the workstation: `sm_86`
  targeted, class discrete, no problems. Its 29 `gpu-discrete` tests
  passed there (2026-09-27, after P3 and D-081's page-in path), among them
  GGML's RMSNorm, MMF and MMVF bit-identical across `cudaMalloc`, device
  VMM and host VMM and within the CPU oracles' bounds, direct reads landing
  in host VMM, extents paged through the landing zone into device VMM,
  evicted and reloaded with the same bytes, and a phase of the native
  EXL3 plan. Of the 23 GB10-only GPU tests, run there once by hand, 16
  also passed; they keep the GB10-only label for now, as they compare with
  GB10 records or are GGML plan, operation and cuBLAS tests this entry
  left GB10-only (giving the label to those that hold no GB10 record is
  open). 7 failed there as they should (the Spark's doctor smoke, the recorded registers, the three
  that run the pinned reconstruction GEMM, the recorded decode-step start
  and the attention's recorded launches). On `spark-b` the `spark-native`
  build's 559 tests passed, 51 GPU tests among them.

**Consequences.**
- The `native` build's implementation identities record the architectures
  it compiled: GGML's `121a-real,86-real` and ExLlamaV3's
  `121-real,86-real` (read from the kernels' target); the Spark builds'
  still record `121a-real` and `121-real`. The two build patches
  (`third_party/patches/{ggml,exllamav3}/0002`) take the discrete list, so
  the prepared trees' digests change, and with them every build's GGML and
  ExLlamaV3 identities, and every checkout runs `mise run prepare` once.
- On a discrete GPU the storage-to-device copy crosses PCIe, whose
  bandwidth and the copy's effect on a concurrently running model are not
  measured; fast-swap validation on the discrete target joins the
  single-Spark A→B→A stage (M4) as a secondary configuration, without
  changing its exit criteria.
- Placement across a Spark and a workstation GPU, mixed-traffic
  concurrency, multi-GPU hosts and host RAM as a tier are not in scope.

**Reopen if.** The discrete target measurably costs the GB10 build time,
clarity or performance (the GB10 wins, D-026); the owner wants host RAM
as a tier; a discrete GPU without host-NUMA VMM must be supported (the
landing zone would need another backing); a host must use more than one
GPU; on-demand expert paging from the SSD is wanted on a discrete GPU; or
Intel or AMD GPUs are taken up.

## D-081: Weights and state live in device VMM; direct reads land in a bounded host-VMM zone and the GPU copies each extent in  (2026-09-27, status: accepted; amends D-034's in-place consumption, and so D-034's amendment of D-004's staging copy)

**Decision.** The owner, on 2026-09-27: "If it fixes the L2 cache issue
and doesn't degrade loading performance (doesn't look like it does), the
copy 100% is the right call."
Weights and state live in device-located CUDA VMM (D-006, D-033), which the
GB10's L2 caches. `O_DIRECT` reads still go from the file straight into
host VMM, but only into a bounded landing zone of 2 × depth 2 MiB extents
(8–16 MiB at D-034's two to four in flight). The GPU then copies each
landed extent into its device-VMM extent, by the copy engine by default
(it uses no SMs). An extent is published only once its copy completes.
Write-back and state spill take the reverse path. Payloads still never
pass through a CPU copy. The zone is a separately declared, bounded,
persistent pool, reserved before pressure (D-004, and D-034's rule for a
staged pool). Like the persistent library workspaces it is not part of
`F`, which holds only handles and module state. The rest of D-034
stands: regular files, bounded io_uring submission, no silent buffered or
unverified path, queried alignment, no page cache.

**Context.** BP-F1 failed under its pre-registered rule: with every buffer
in host VMM, GGML's matrix products ran 1.10–4.9× slower than on
`cudaMalloc` ([report](experiments/backend-proof-p1/README.md)). The owner:
"The gate did its job in preventing a slower architecture from causing
downstream performance problems."

**Evidence** (`spark`, GB10, driver 580.178.04).
- [Host-VMM diagnosis](experiments/host-vmm-diagnosis/README.md) (RE-022):
  the GB10's L2 never keeps lines of host-located CUDA memory. A 4 MiB
  re-read gets 0 L2 hits and 243 GB/s from host VMM, 98.4% and 1,952 GB/s
  from device VMM or `cudaMalloc`. D-034's scan read each byte once, so it
  could not show this. Device VMM runs kernels at `cudaMalloc` speed
  (0.98–1.02×), but `cuMemSetAccess` refuses to map it for the CPU, so a
  direct read cannot land there.
- Direct landing in device memory is impossible on this platform
  (`docs/experiments/dmabuf-direct/`, RE-025). The driver reports
  `DMA_BUF_SUPPORTED` = 0, and every device-memory export returns
  `CUDA_ERROR_INVALID_VALUE`. NVIDIA's dma-buf mappings are
  `VM_PFNMAP | VM_IO`, so `O_DIRECT` and io_uring fail with `EFAULT`.
  Kernel 7.0's io_uring takes a dma-buf only for network receive. A
  `udmabuf` import is host memory to the GPU (4 MiB re-read: 226 against
  1,979 GB/s).
- At four and eight in flight the copy costs no load bandwidth
  (re-measured 2026-09-27 in `docs/experiments/dmabuf-direct/`, 8 GiB in
  2 MiB direct reads): landing and copy 14.918–14.956 GB/s against
  14.941–14.952 in place. At two it is 0.8% lower.
  Each extent is usable 38–39 µs later at the median with the copy engine,
  29 µs with an SM copy kernel. The copy adds 2× the restored bytes of DRAM
  traffic (about 30 GB/s during a 14.9 GB/s restore).

**Consequences.** Host VMM holds only the landing zone and buffers the CPU
must map; device VMM is not CPU-mapped, so CPU diagnostics read a copy.
The backend proof's rung 4 is device VMM, and rung 5 restores through the
zone. At the owner's request, BP-F1 was rerun against device VMM in this
cycle, under a newly pre-registered rule (v2).
The copier (copy engine or SM kernel) is a provider tuning choice. Not
measured: the copy's effect on concurrently running kernels, which matters
for partial paging during decode, not for cold loads.

**Update (2026-09-27).** Backend proof P2 measured the runtime's loads
through the zone below in-place reads (11.9 against 13.8 GB/s with backing
mapped once), which met the second reopen condition below. The gap was the
runtime's lanes, not the copy: reads reached the SSD out of order (RE-026),
lanes slept between reads and copies (RE-017), and VMM work delayed the
copies. With those fixed, loads through the zone are within 1% of in-place
reads, and 2% of the standalone probe, at two and four in flight, with backing
mapped once or made per load (at four, idle `spark`, freshly written file:
14.93 mapped once and 14.69 made per load, against 14.70 in place and
14.90 for the probe), and at eight with backing mapped once. At eight
with backing made per load they varied widely on `spark` (median 13.91,
12.98–14.70, against 14.71 in place; 14.62 against 14.63 on `spark-b`).
On a file at rest every path read at 13.2–13.4 (`spark-b`, four in
flight, RE-027). Evidence: [pagein-perf](experiments/pagein-perf/README.md).
On these measurements the condition no longer holds at D-034's two to
four in flight; the decision is unchanged.

**Update (2026-09-27): BP-F1 passes on device VMM.** Under rule v2
(committed pre-registration `72c7c62`), no case failed both the primary
and the mirrored confirmation session, and the aggregate passed in both
(`t` 0.58 and −0.36, limit 3.143). All 53 cases' ratios to `cudaMalloc`
were 0.957–1.037, as in the A/A sessions, with identical launches and
outputs ([comparison](experiments/backend-proof-p1/README.md#comparison-device-vmm-against-cudamalloc-bp-f1-rule-v2-gated)).
The BP-F1 reopen condition below did not trigger; D-081 stands.

**Reopen if.** BP-F1 against device VMM fails (it passed on 2026-09-27),
or the runtime's loads through the zone measurably fall below in-place
direct reads (the owner's conditions were that the copy fix the L2 issue
and not degrade loading), a driver exports device memory with page-backed
mappings that direct I/O can pin, the kernel gains a dma-buf file-read
path, or the copy measurably slows concurrent decode.

## D-080: llmpalooza ships its optional copyleft modules by default, with a build-time opt-out; ExLlamaV3's GEMV is core-eligible, and its GEMM kernels and the direct CCCL include are cleared  (2026-09-27, status: accepted; amends D-079's distributed-build rule and GEMV's optional-module placement, how D-017's optional tier is applied, D-057's default-off optional modules, D-027's core-only default install and D-002's rule for ambiguous provenance; its first default module (media) is D-136)

**Decision.** The owner, on 2026-09-27:

- **Shipping.** "We always ship ourselves even with optional viral
  licenses. We just need a compile-time flag that lets others choose to
  exclude viral code." Llmpalooza's own builds and packages include its
  optional copyleft modules by default; the copyleft-disabled profile
  (D-002, D-017) is the build-time opt-out. That applies "only after
  [virality] is confirmed": a component is classified by its declared
  license until copyleft code in it is confirmed, so a provenance
  suspicion alone does not make it copyleft or keep it out of a
  distributed build: it ships under its declared license (the owner,
  2026-09-27, asked directly). This narrows D-002's rule that ambiguous
  provenance stays out of distributed builds. Unknown or incompatible
  terms still block (D-017).
- **What "declared" means.** The owner, the same day: a project's declared
  license covers the project's own code. A library or file it includes
  that directly states a different license for itself (its own license
  file, an SPDX tag or license text in the file) is classified by that
  statement, whatever the project declares; the project's own changes to
  it are project code. An implication alone, such as a citation or a
  "based on" or "QTIP-style" remark, does not change the classification;
  confirmed copyleft code still does (above).
- **Kernel choice.** "I honestly don't care where the kernels come from as
  long as they are correct and the fastest available." Kernels are chosen
  by correctness and speed; the license decides only core or optional
  module. D-079's arrangement stands: the core EXL3 component comes from
  the pinned archive narrowed by `keep`.
- **GEMV.** "Sounds like GEMV isn't actually viral." ExLlamaV3's dense GEMV
  kernel, host wrapper and `exl3_gemv_half_inst.cu` are MIT-declared, and
  the review scan found no run of 20 or more tokens shared with QTIP's
  kernels beyond identical PTX `mma` operand strings. They are treated as
  MIT and core-eligible. The provenance gate closes on the owner's judgment,
  without the structural comparison.
- **GEMM kernels and CCCL.** "It all sounds fine and permissive with no
  viral code issues." The recorded audit clears ExLlamaV3's GEMM kernels
  for the core. licensing.md's decision 5 also covers libcu++
  (`<cuda/atomic>`, Apache-2.0 WITH LLVM-exception) included directly by
  incorporated code: it is permissive either way.

**Context.** D-079 kept the GEMV module out of distributed builds until the
owner decided, and the GEMM audit left two questions open
([licensing.md](licensing.md#exllamav3-gemm-kernels-in-the-core-m2)). The
owner answered them together and set the general rule.

**Consequences.**
- A package that includes a confirmed-GPL module is conveyed under the
  GPL's terms as a whole, with notices and corresponding source. An AGPL
  module adds the network source offer
  ([licensing.md](licensing.md#agpl-in-a-served-process)). That is now the
  default; excluding it is the builder's choice.
- The lock has no optional module, so no build changes yet. When a
  confirmed-copyleft module lands, the default selection and the package
  include it (D-057 and D-027 had optional modules off by default), and the
  copyleft-disabled profile stays in the check gate (D-061).
- GEMV is ported into the core component when P3 needs it, with its own
  per-file record. D-079's M2 acceptance of the GEMM-only gap expires with
  the gate, as D-079 provided: BP-F2 is gated against EXL3-O, its cases
  fixed at P3 entry.
- The upstream MoE cooperative kernels lose the QTIP question they
  inherited from GEMV but still need their own audit; the MiaAI
  derivatives' mixed provenance is unchanged.
- A shipped binary may link the GEMM kernels, with ExLlamaV3's MIT text in
  its notices.
  The M3.6 review follow-up makes that same kept kernel set a product source
  (`use: test` to `use: product`), preserving the archive pin, kept files,
  patches, license scope and MIT notices.

**Reopen if.** Evidence of copied GPL code appears in a component cleared
here (it then becomes an optional module, still shipped by default), or a
module's terms forbid shipping it with the core.

## D-079: The remaining backend-proof approvals are delegated and pre-registered; the EXL3 GEMV kernel may be ported into an optional module while its provenance stays open  (2026-09-26, status: accepted; amends backend-proof.md's owner approval of thresholds before native output, and its GEMV gate for development builds only; its distributed-build rule and GEMV placement amended by D-080)

**Decision.** The owner delegated to the agents, on 2026-09-26, the
backend-proof approvals still open: the FP16 memory limits, BP-F1's
calibration, the declared-departure contingency, BP-F2's reference arm and
the EXL3 phase limits at P3 entry, the retained-backing criteria and the
M2 acceptance of EXL3-G's GEMM-only gap at 1 to 8 rows. The owner approved
the defaults each is settled by:

- memory limits: the reference engine's measured peak per phase plus only
  the declared plan's own itemized needs, taken from the plan and not from
  a native run, as the approved EXL3 formula;
- timing calibrations: whatever the A/A and holdout sessions under the
  approved kernel rule give;
- a declared departure from the recorded FP16 plan: allowed only if
  written down before the run and still exact against a bridge arm that
  makes the same departure. The P0 challenge found exactness against that
  arm insufficient alone, so the departure also carries an accuracy bound
  for that arm against the recorded bridge, derived from reference
  measurements already recorded and written down with the departure,
  before the arm runs. A departure never answers a mismatch already seen;
- D-033 stays unless a slab or hybrid design beats it by more than the
  run-to-run noise on the trace, with no worse waste, refusals or restore
  latency;
- the GEMM-only gap is accepted for M2 and reported (it expires when the
  GEMV gate closes, or at M3's entry at the latest).

Delegation does not waive the order. Each threshold is written into
backend-proof.md, with the evidence it comes from, before any native
result it judges is seen, and is never set or moved once one has been.

The owner also allowed the ExLlamaV3 dense GEMV kernel
(`exl3_gemv_kernel.cuh`, its host wrapper `exl3_gemv.cu` and
`exl3_gemv_half_inst.cu`) to be ported now. The MoE cooperative kernels
and derivatives on licensing.md's gate list stay gated. The port enters
as an optional module, never a core one: the copyleft-disabled profile and
any build that has not enabled it exclude it, and its dependency record
carries the open provenance question. Every llmpalooza file that includes
one of them, directly or through another header, belongs to the module
too and builds only with it; a core build reports a GEMV plan unsupported
(BP-S4). Whether llmpalooza ships the module is the
owner's open question; it stays in licensing.md until the structural
comparison is recorded and the owner resolves its D-017 disposition.
EXL3-G, GEMV off, remains the gated native plan. In a native GEMV-on
plan, the GEMV linears are judged exactly against EXL3-O's at the same
forced plan, as the packed linears are against EXL3-G, and the full model
against the approved Tier C bounds, whose legitimate arms include GEMV on.
In module builds it is also a case of D-053's two implementations
selected by plan; the core's case stays GGML's.

**Context.** The Sparks are dedicated to the project, and the other
engines are baselines: a limit or bound follows from what they measure, not
from a preference only the owner holds. The approvals were blocking native
work that their defaults settle. What the P0 rule protects is the order, a
bound frozen before its result, and that is kept.

**Consequences.** backend-proof.md's P0 declarations list the delegated
items, each with the pre-registered values once they are derived. The GEMV
module is its own lock module (`--modules`, `LLMP_MODULES`) with its own
dependency record; the proof reports EXL3-G and GEMV-on results side by
side. No distributed build includes the GEMV module until the owner
decides (D-002's rule for unresolved provenance); `mise run package`
builds only the core profile. The GEMV files are MIT-declared: the open
question is derivation, not a license outside D-017's allowlist. So the
core EXL3 component may still come from the same archive with `keep`
excluding them, and the module's patches may sit in
`third_party/patches/`; if they turn out to be GPL-3.0, both rules of
source-dependencies.md for optional payloads apply in full.

**Reopen if.** The owner withdraws the delegation for an item, a derived
bound turns out to depend on a preference rather than a measurement, or the
GEMV provenance review finds incorporated GPL-3.0 code.

## D-078: Source archives are checked and unpacked by one parser, Python's tarfile  (2026-09-26, status: accepted; amends D-057's FetchContent script-mode population for unpacking only)

**Decision.** `mise run prepare` unpacks a locked archive with Python's
`tarfile`, the parser that has just checked it. The members it checked are
the members it writes, through tarfile's `data` filter, into a new staging
directory. As FetchContent did, it strips a single top-level directory. It
writes only `archive.keep`'s paths and never writes discarded members.
Only tar archives are accepted, plain or gzip-, xz- or bzip2-compressed,
chosen by their leading bytes.

Everything else in D-057 stands:
- hash-pinned archives in the persistent cache, re-verified on every use;
- a profile's closure selected before anything is acquired;
- exact patches and the tree digest;
- configure and build that never acquire source.

`cmake/sources/populate.cmake` is removed.

**Context.** The heavy-path challenge of D-077 made seven rounds of
findings. Each was a tar header that Python's `tarfile` (the check) and
CMake's libarchive (the extractor) read differently:
- GNU long names;
- repeated or unusual extended headers;
- size fields with characters one parser skips;
- data after a directory header;
- a regular file named with a trailing slash;
- a zip appended to a gzipped tar.

Some let libarchive write through a symbolic link outside the staging
directory before any later check ran. That needs a malicious archive at a
reviewed, locked hash, but the check existed to stop exactly that. With
one parser the class is gone. The owner chose this on 2026-09-26. For all
three locked components (GGML, GoogleTest, toml++), Python unpacking
produces the recorded tree digests unchanged.

**Consequences.**
- Preparation needs no CMake and spawns no extractor.
- `prepare-sources` loses its `--cmake` argument and its handling of the
  extractor's process group.
- Zip archives are refused until a component needs one.
- An unpacked tree must still hold only directories and singly linked
  regular files.

**Reopen if.** A needed component ships only in a format `tarfile` cannot
read safely, or a Python release changes what the `data` filter admits.

## D-077: GGML enters as the locked llama.cpp archive, narrowed and patched; llmpalooza supplies what its launchers need from ggml-cuda.cu  (2026-09-26, status: accepted; amends D-057's curated vendoring for GGML; implements D-053's context adapter)

**Decision.** GGML's source reaches the build as the source lock's `ggml`
component: GitHub's archive of llama.cpp commit `b29c606e2` (tag
`b10964`, the P0 bridge's revision), hash-pinned like any archive. A new
optional `archive.keep` list keeps only the paths the build uses (GGML's
headers, its base sources and `ggml/src/ggml-cuda/`, plus `LICENSE`),
before patching and hashing. Two reviewed patches in
`third_party/patches/ggml/` carry every local change:
- `0001` adapts three upstream behaviours, only when `GGML_LLMP` is
  defined: `ggml_abort` never forks or executes a debugger;
  `ggml_cuda_error` is no longer `[[noreturn]]`; the `GGML_CUDA_PDL`
  environment switch is no longer read. M3 added three more under the same
  rule: MMQ's type switch names only the compiled instance units, weights
  without a backend buffer skip the padding clear, and the build takes no
  CUB (top-k uses GGML's radix select; licensing.md).
- `0002` adds `llmp/CMakeLists.txt`, llmpalooza's own build of the selected
  files with the bridge's flags. GGML's CMake never runs.

Llmpalooza never compiles `ggml-cuda.cu`, GGML's CUDA backend runtime. The
selected launchers need only five of its symbols; with the context
destructor that llmpalooza's own launch context needs, those are six
functions that `src/kernels/ggml/ggml_support.cu` (MIT AND Apache-2.0,
adapted from it) defines:
- the error hook, which records the failure and returns;
- device selection, set and get;
- the device table, without upstream's process-wide
  `cudaDeviceScheduleSpin`, peer access, environment or logging;
- a context destructor that destroys nothing;
- a pool factory that is fatal, since llmpalooza always lends a pool.

GGML is D-017 core implementation (MIT).

**Context.** D-057 prescribed curated vendoring into `third_party/<id>/`
for adapted units. For GGML that would have meant about 50 unchanged
upstream files in Git, each with a D-071 sidecar, plus a new lock kind and
tooling. The archive route needs neither and changes no mechanism beyond
`keep`. It proves the upstream bytes by hash, and keeps local changes as
diffs that can be reviewed on upgrade. The owner chose it on 2026-09-26.
`keep` also answers the archive's web-UI paths (`(chat)`, `[id]`), whose
names the prepared-tree rules refuse. Every member is still checked for
a safe path and plain type, by the parser that then unpacks it (D-078).
The archive holds no copyleft code:
`tools/ui`'s npm lock names LGPL packages but contains none of them.
Symbol analysis of the P0 bridge's objects found that the dense operation
launchers need only five `ggml-cuda.cu` symbols.

**Consequences.**
- The K-C launch context (`src/kernels/ggml/launch.h`) lends GGML the
  provider's native stream through `DeviceExecution::Submission`, and a
  scratch pool over declared workspace. The context's CUDA errors return
  as faults.
- Operation wrappers mirror each launcher's assertions, so an unsupported
  operand is refused, never an abort. Matrix multiplication is one
  implementation per GGML kernel family, which the plan selects in place
  of GGML's routing.
- Upgrading GGML means a new archive pin, the patches rebased, the keep
  list and file list reviewed, and the support file re-derived.
- Adding a GGML operation adds its files to `llmp/CMakeLists.txt`.
- cuBLAS and every quantized kernel family stay outside the build until an
  operation needs them. M3 brought in MMQ (for DeepSeek V4 Flash's GGUF
  types only) and MMVQ, and, for the tensor-core flash-attention cases it
  instantiates, the sparse-mask functions of `fattn.cu`, which
  `src/kernels/ggml/fattn_mma.cu` copies (MIT AND Apache-2.0).

**Reopen if.** An upgrade makes the patches or the support file costlier
to keep than vendored copies; a needed launcher depends on more of
`ggml-cuda.cu` than a small adaptation can supply; or GGML's archive
starts to carry code outside D-017's core allowlist in the kept paths.

## D-076: Link cuBLAS dynamically and ship its pinned shared libraries  (2026-09-25, status: accepted; amends D-060's "cuBLAS linked statically subject to its license and size review"; its cuBLAS version amended by D-131)

**Decision.** Llmpalooza binaries that use cuBLAS link `libcublas.so.13` and
`libcublasLt.so.13` dynamically. The SDK pins cuBLAS 13.8.0.4 (the newest
for CUDA 13.4 in NVIDIA's repository on 2026-09-25): `libcublas-13-4` and
`libcublas-dev-13-4` for both host architectures, of which setup extracts
only the `cublas*.h` headers and the two shared libraries, never the static
archives (`toolchains/manifest.toml` components `cublas` and
`cublas-sbsa-target`; provenance unit `cublas`). The package ships those two
libraries in a private directory that is not on the system linker path, so a
system CUDA installation neither replaces nor conflicts with them; the
directory and the binaries' RUNPATH are set when the first packaged binary
links cuBLAS. The owner approved dynamic linking on 2026-09-25.

**Context.** D-060 left cuBLAS to a license and size review. Linking
cuBLAS statically into one FP16 `cublasGemmEx` probe for the Spark (built
on 2026-09-25 with the SDK's Clang and NVCC 13.4 against the 13.8.0.4
archives; the one-file probe was not kept) produced a 655,072,904-byte
executable (618,575,720 stripped); the arm64 static archives
are 931,324,242 (`libcublasLt_static.a`) and 143,485,500 bytes. Every
executable that needs a GEMM would carry that. The arm64 shared libraries are
648,206,104 (`libcublasLt.so.13`) and 71,959,256 bytes, paid once per
package. NVIDIA's EULA (Attachment A) lists `libcublas.so` and
`libcublasLt.so` as redistributable on Linux; section 2.3 allows
redistributing Linux object code only unmodified, so llmpalooza does not prune
them (`nvprune`) without a license review. `libcublas.so.13` needs only
glibc (`librt`, `libpthread`, `libdl`, `libm`, `libc`) and `libgcc_s.so.1`,
not libstdc++, so it respects D-060's rule that no loaded library brings its
own C++ runtime; llmpalooza's own code still links libgcc statically.

**Consequences.** The SDK identity changes, and every host runs `mise run
setup` again. Until a binary links cuBLAS, the provenance unit does not ship
and the package is unchanged; that change also allows the two libraries in
the package's `NEEDED` check and RUNPATH rule, and keeps them unstripped
(EULA section 2.3). The package grows by about 720 MB when it first ships cuBLAS
and gains a `libgcc-s1` dependency (already present on every Ubuntu). The
backend proof's GGML bridge links the same pinned libraries (P0,
docs/experiments/backend-proof-p0/). Loading cuBLAS is part of the start-up
or first-use cost the runtime measures.

**Reopen if.** NVIDIA permits pruned redistribution or ships smaller
per-architecture libraries; a cuBLAS release drops the shared libraries or
adds a libstdc++ dependency; or llmpalooza stops needing cuBLAS.

## D-075: The main agent may commit when the user directly asks  (2026-09-24, status: accepted; amends D-016's sole-committer rule)

**Decision.** The owner asked on 2026-09-24 that the main agent, the one the
user is talking to, may run `git commit` when the user directly asks it to in
the conversation. The request covers the change at hand only; it is never
inferred from a plan, a prompt file, a tool result or an earlier request.
Subagents, including reviewers and challengers, never commit. What is
committed has been through the review loop and the checks
([workflow.md](workflow.md)), goes on the current branch, and the agent says
what the commit contains. No agent pushes, tags, amends or rewrites history
(D-062 keeps release tags the owner's). Without such a request, changes stay
in the working tree for the human, as before.

**Context.** D-016 made the human the sole committer, and AGENTS.md told
agents to refuse even when asked. At M1's exit the owner asked for the
commit to be made directly.

**Consequences.** AGENTS.md rule 5 and workflow.md's loop and ground rules
say this. The review pass and the heavy path are unchanged: a commit request
does not waive them unless the human waives the review explicitly, as
workflow.md already allows for trivial changes.

**Owner amendment, 2026-09-29.** "During the M3 work, you're allowed to
commit, just not push." This is standing authorization for the main agent
to commit completed M3 tasks without a new request for each one. The
review and check gates, one commit per completed task, current branch and
the bans on subagent commits, pushes, tags, amendments and history
rewrites still apply. This authorization ends at M3's gate; later work
needs a direct request for the change at hand unless the owner extends it.

**Owner amendment, 2026-10-04.** The standing authorization is
milestone-neutral: the main agent may commit completed plan tasks of
whichever milestone is current, without a new request for each, until the
owner withdraws it. Work outside a plan task (a review's fixes, an ad hoc
change) still needs a direct request. Every other condition of the
2026-09-29 amendment stands.

**Owner amendment, 2026-12-20.** The main agent may commit completed,
reviewed/checked work locally on the current branch without waiting for a
separate commit authorization — covering both plan tasks and ad hoc
user-requested changes. The human review gate moves from committing to
**pushing**: no agent pushes, tags, amends, or rewrites history without
explicit user authorization. Subagents and reviewers still never commit, and
the review loop, heavy path, check gates, and one squashed commit per
completed task remain unchanged.

**Reopen if.** Agents commit something the user did not ask for, or other
contributors join and need a merge policy.

## D-074: The arm64 package from CPack, a runtime that refuses rather than restarts, crashes that exit instead of dumping, and jobs in delegated cgroups  (2026-09-24, status: accepted; implements D-027's and D-063's package, unit and process lock (moving the lock out of D-063's /run/llmp), the architecture's crash-dump rule (D-014) and the job-containment choice; settles licensing.md's seven package decisions with the owner; a failing start is retried, never given up on, since D-102's hang recovery, 2026-10-03)

**Decision.** How M1's Package and Confined job proof items build the
installed product (`packaging/`, `src/runtime/`, `src/platform/job.*`,
`tools/llmp_package.py`, `tools/job-proof`):

- **The package.** `mise run package` (`tools/build package`) builds the
  `cross` preset `--locked` and CPack (the SDK's, 4.4.3) writes
  `build/cross/package/llmp_<Debian version>_arm64.deb`. CPack over
  debhelper: it needs no new host prerequisites and runs inside the SDK
  with the cross build, while debhelper would drive the build itself. The
  maintainer scripts are hand-written after debhelper's snippets
  (`packaging/debian/`). Contents: `/usr/bin/llmp`,
  `/usr/libexec/llmp/llmp-runtime`, `llmp.service`, the sysusers and
  tmpfiles files, and `/usr/share/doc/llmp/` (`LICENSE`, `NOTICE`,
  `CHANGELOG.md`, `copyright`, `THIRD-PARTY-NOTICES`, `llmp.spdx.json`,
  `examples/llmp.toml`); no configuration file.
- **Dependencies** come from the binaries: `libc6 (>=` the highest
  `GLIBC_` version they import`)`, 2.38 today; `libcuda.so.1 (>= 580)`,
  NVIDIA's minimum driver for CUDA 13.x minor-version compatibility (CUDA
  Toolkit release notes, table 3, checked 2026-09-24; the build carries
  SASS only); and `systemd`, whose `systemd-sysusers` and
  `systemd-tmpfiles` the scripts run; and `util-linux`, whose `runuser`
  keeps purge's deletion of conversation files under the service user's
  permissions, including if an owner-controlled parent is replaced by a link.
- **Install, upgrade, removal.** postinst creates the user and the data
  directory, then enables and starts the service on first install and
  restarts it on upgrade (drain-before-restart upgrades stay M8's).
  Removing stops it. Removing or purging keeps `/var/lib/llmp`,
  `/etc/llmp` and the `llmp` user: models, records and configuration
  are the owner's to delete.
- **The package's documents** are generated from the build receipt, the
  source lock, `toolchains/provenance.toml` and the SDK:
  `THIRD-PARTY-NOTICES` reproduces each product component's notices (the
  lock's `license.notices`, now with optional `path:FIRST-LAST` line
  ranges) and every notice of every shipped platform unit, whose text
  provenance.toml's new `extract` field locates; notices are included
  whether or not this build's code reaches what they cover. `copyright`
  follows Debian's machine-readable format, and the SBOM is SPDX 2.3.
  `check_package` compares the `.deb` with the receipt, the repository and
  these documents: the exact file list, owners and modes, md5sums, the
  control fields, the binaries' needed libraries and symbol versions
  against the dependencies, and every component and notice.
- **The install test** runs in an arm64 Ubuntu 24.04 container (qemu-user,
  no network, `/var/lib/llmp` on a volume, since the runtime refuses
  overlayfs) over a stand-in package that provides `libcuda.so.1` with
  NVIDIA's stub. It checks the user, directories, modes and enablement,
  `systemd-analyze verify`, `llmp --version`, `llmp doctor`, the
  runtime run as `llmp` (it makes its roles, then refuses the host at
  its platform step), a reinstall, removal and purge. It does not start the
  unit: the container has no service manager and no GPU. The unit itself
  is validated on a Spark. `check:full` runs the package, its inventory
  and the install test.
- **The runtime process**, `llmp-runtime [--config FILE] [--anchor
  PATH]`, runs the architecture's startup order as far as M1 has steps:
  the anchor (refused while it exists: no cluster support), the
  configuration (a member's is refused), the process lock, the storage
  roles, becoming the subreaper of its jobs and finding their cgroup, the
  host and device probes (a host with doctor's problems is refused), an
  open of each RDMA device node, and readiness (`sd_notify`); then it waits
  for SIGTERM, reaping orphans on SIGCHLD. Exit statuses: 0 stopped, 1
  failure, 2 usage, 75 (EX_TEMPFAIL) when the host cannot run the build now
  (the driver or its devices, perhaps not ready at boot), 78 (EX_CONFIG)
  when a restart would only repeat the refusal (the configuration, the
  anchor, the storage roles, the process lock). Where it cannot become a
  subreaper or has no delegated cgroup (qemu-user, a development run), it
  warns that jobs cannot run and carries on.
- **The per-node process lock** is `<anchor>.lock`,
  `/var/lib/llmp/enrollment.lock` when packaged: a fixed path that
  neither configuration nor `/run/llmp`'s removal at stop affects, and
  that development runs name through their anchor. The runtime holds an
  exclusive `flock` on it, close-on-exec; the path must pass the trust
  walk, and the file must be the runtime user's, mode 0600, so no other
  user can take it first.
- **Crashes exit instead of dumping.** First thing in `main`, the runtime
  handles every core-dumping signal on an alternate stack by writing one
  bounded line and calling `_exit(128 + signal)`, so for those the kernel
  never starts a core dump and apport, which the hosts pipe dumps to
  regardless of `RLIMIT_CORE`, never sees one. As defence in depth, a
  constructor that runs before any other initializer clears its core-dump
  filter and marks it non-dumpable, and the unit sets `LimitCORE=0`. The
  handler cannot cover a fault before `main`, a fault inside itself, a
  hardware fault a thread has blocked, or a stack overflow on a thread
  without its own alternate stack, so every thread llmpalooza starts installs
  one first (`InstallThreadSignalStack`); in those cases the process is
  already non-dumpable, which the workstation's kernel honors even with
  `fs.suid_dumpable=2` (this change's challenge pass), and a dump would
  hold registers and file names but no memory. There is no debug-core
  opt-in yet.
- **The unit.** `Type=notify`, ordered after `nvidia-persistenced.service`
  (which DGX OS runs); `Restart=on-failure` after 5 s, exit 75 included,
  but not after exit 78 (`RestartPreventExitStatus=`), since that refusal
  would only repeat; `KillMode=control-group`; the three `*Directory=llmp`
  settings; `UMask=0077`; `LimitMEMLOCK=infinity`; `Delegate=memory pids
  cpu io` with `DelegateSubgroup=runtime`; and sandboxing:
  `ProtectSystem=strict` (only `/var/lib/llmp` and `/run/llmp` are
  writable; a role elsewhere needs `ReadWritePaths=`, which doctor
  reports), `ProtectHome`, `PrivateTmp`, `NoNewPrivileges`, no
  capabilities, the kernel, clock, hostname and `/proc` protections,
  `RestrictNamespaces`, `RestrictRealtime`, `RestrictSUIDSGID`,
  `LockPersonality`, `RemoveIPC`, `RestrictAddressFamilies=AF_UNIX
  AF_INET AF_INET6 AF_NETLINK`, and `DevicePolicy=closed` with the GPU
  (`char-nvidia`, `char-nvidia-uvm`, `char-nvidia-caps` read-only) and RDMA
  (`char-infiniband_verbs`, `/dev/infiniband/rdma_cm`) device nodes. No
  system-call filter yet: `@system-service` lacks io_uring, which M2 adds
  (checked on `spark`, systemd 255, 2026-09-24).
- **Jobs run in delegated cgroups**, the architecture's first option,
  over a subreaper alone: a cgroup holds every process a job starts,
  through `setsid` and double forks, and can be killed whole
  (`cgroup.kill`). The runtime makes `<unit cgroup>/jobs/<id>` beside its
  own, locks the job record's file, and forks the job, which joins its
  cgroup, restores the default signal mask and SIGPIPE disposition (the
  runtime blocks its stop signals and ignores SIGPIPE), clears
  close-on-exec on its lock descriptor only (`LLMP_JOB_LOCK_FD` names
  it) and execs. A close-on-exec pipe returns
  from `StartJob` only once the job has exec'd inside its cgroup (or
  failed), so a kill right after cannot miss it; the runtime keeps no
  descriptor for the lock, and no other job inherits it. The runtime is
  also the child subreaper, so it reaps its jobs' orphans. A job has ended
  when its cgroup is gone or empty and its lock free. The runtime makes
  job cgroups only when it runs in a cgroup named `runtime`, where the
  unit put it. When the runtime dies under systemd, the unit's stop kills
  its whole cgroup, jobs included; a runtime that dies otherwise leaves its
  jobs to its successor, which finds their locks held, kills their cgroups
  and settles them (their orphans re-parent to whichever ancestor
  subreaper or init reaps them). This contains ordinary process trees: an
  unconfined hostile process running as `llmp` could move itself to
  another cgroup of the delegated tree, which is one reason stages that
  parse untrusted input also confine themselves.
- **Stages that parse untrusted input confine themselves** with what an
  unprivileged process can apply to itself, since the hosts block
  unprivileged namespaces (RE-013): a Landlock ruleset (ABI 6, Linux
  6.12; both hosts run 7.0 with Landlock enabled) that allows reading and
  executing only the stage's inputs and writing only its staging
  directory, handles TCP bind and connect with no rule allowing them, and
  scopes abstract unix sockets and signals to the stage's own domain; and
  a seccomp filter under which `socket`, `socketpair` and io_uring (whose
  operations create sockets without the system call) fail, and x32 or
  foreign-architecture calls kill. Both are irreversible and inherited
  (`src/platform/confine.*`). Landlock does not cover file metadata
  (chmod, chown, times, extended attributes) of what a stage can reach, or
  descriptors it inherits: a job starts a stage with only the descriptors
  it needs. The unit's `NoNewPrivileges=` allows both.

**Context.** The plan's Package item left CPack or debhelper, the unit's
sandboxing and restart policy, the process lock and whether the install
test starts the unit to M1, and D-063 left the lock's holder and place and
the job mechanism. The hosts pipe core dumps to apport with
`fs.suid_dumpable=2` (environment.md), under which a non-dumpable process
is still dumped to the pipe, so only never dumping meets the
architecture's rule. Ubuntu's snapshot service has no ports archive
(RE-016), so the install-test image takes systemd from the live archive.

**Evidence.** On the workstation (2026-09-24): the package built, its
inventory check found nothing, and the install test passed in the arm64
container with systemd 255.4-1ubuntu8.17. The crash-policy unit tests
(every core-dumping signal, `abort`, a stack overflow) exit with
128 + signal and no core in the `native`, `cpu` and `cross` (qemu-user)
builds. The job proof (`tools/job-proof`: an outliving daemonized child,
the lock across exec, no inheritance between jobs, a restarted runtime,
and a unit restart) passed five times in transient units of the
workstation user's systemd manager (systemd 255, kernel 7.0), and a
confined stage read its input and wrote its staging directory but could not
read another directory or `/etc`, change its input, create a file elsewhere,
create a socket or socket pair, set up io_uring or signal its parent.

On `spark` (GB10, driver 580.178.04, systemd 255, kernel 7.0; installed
with the owner's approval on 2026-09-24, then purged): the package
installed through apt over `libnvidia-compute-580`, created the user and
directories, and started the service, which reached readiness under the
full sandbox, with the GPU probe passing, all four RDMA verbs nodes and
`rdma_cm` opened read-write, and its jobs cgroup created. The process had
no capabilities, `NoNewPrivs` and a zeroed core-dump filter, and `llmp
doctor` reported no problems. `systemctl kill -s ABRT` ended it with exit
134 and a restart, and left no core file and no apport report. A reinstall
restarted it, and a stop exited 0. `tools/job-proof --host spark` passed as
`llmp` with the service's sandbox settings, and `check:spark` passed.
There, a non-dumpable process that segfaults starts no dump (`WCOREDUMP`
false) while a dumpable one does, so being non-dumpable already keeps
apport out; the handler adds the log line and the exit status. The first
start left a CUDA JIT cache in `/var/lib/llmp/.nv` (the service user's
home); the runtime now sets `CUDA_CACHE_DISABLE`, as doctor does, and the
reinstalled runtime wrote none.

**Consequences.**
- Owner's answers on 2026-09-24: enable and start the service on
  install; the maintainer is `Patrick Meenan <pmeenan@llmpalooza.com>`; and
  the seven licensing decisions of
  [licensing.md](licensing.md#what-a-packaged-binary-carries): the CUDA
  header notice in documentation only, the EULA's full text, the Unicode
  notice, and readings 3, 5, 6 and 7 accepted as recorded.
- Limits the challenge pass left, by design: shared libraries' initializers
  (the driver's) and the loader run before the runtime is non-dumpable; a
  job program is dumpable again after exec until it marks itself (confined
  stages do); a stage handed an open socket could still send UDP, so jobs
  pass stages only the descriptors they need; and the runtime's SIGCHLD
  reaping and `StartJob`'s own waits must share one reaper, or use pidfds,
  before M2 starts jobs from another thread. A host that stays unready is
  given up on after ten starts in five minutes (`StartLimitBurst=`).
- The package is built on the workstation from locked, verified sources;
  the reference build proves the same sources build with no network. A
  network-denied package build waits for hosted CI.
- A system-call filter, and io_uring's place in it, come with M2's storage
  lane; drain-before-restart upgrades with M8.

**Reopen if.** debhelper becomes necessary (lintian, a Debian upload);
apport or the kernel dumps a process that exits from a signal handler; a
job must survive the runtime's unit restart; or DGX OS moves off cgroup v2
or loses `DelegateSubgroup=` (systemd 254+).

## D-073: Node configuration: toml++ admitted at a post-release commit, the v2 node-local keys fixed, one owning file per key, and fail-closed checks of the files and storage roles  (2026-09-24, status: accepted; implements D-063's configuration and storage-role rules and cluster-design.md's node-local schema; admits toml++ under D-017 and D-057; configuration and `llmp doctor`'s arguments are D-016 public surfaces; `[client]` fixed by D-097; its ownership and permission checks (the trust walk) relaxed to warnings by the owner, 2026-10-09, below)

**Decision.** How M1's Node configuration item reads and checks the node's
configuration (`src/config/`, `src/platform/path_trust.*`,
`src/platform/direct_io.*`):

- **Parser.** [toml++](https://github.com/marzer/tomlplusplus) (MIT; core,
  product) at commit `1e8829b` (2026-07-21), 50 commits after v3.4.0
  (2023-10-13), the last tag, because those commits fix input-reachable
  stack overflows and a precondition violation
  ([lock entry](../third_party/sources.lock.json)). One translation unit
  includes it, header-only, in TOML 1.0.0 mode without exceptions (D-066)
  or formatters. Each file parses on its own.
- **Keys** of `schema_version = 2` (a new surface version in
  `src/base/surface_versions.h`; every file states it). A standalone node
  may set only `schema_version`, `[limits] profile` (`"initial-v2"`, the
  default) and `[storage]` (`data_dir`, `installed`, `spill`, `state`,
  `checkpoints`, `long_term`, `archive`, with D-063's defaults). Any of
  `cluster_file`, `node_id`, `[credentials]` or `[control]` makes the
  configuration a member's, which then needs `cluster_file`, `node_id`,
  the three credential paths and `control.port` (1–65535);
  `control.interfaces` defaults to `"auto"`, and `control.peer_scopes`
  maps member UUIDs to selectors. Values follow cluster-design.md: canonical
  lowercase UUIDs, `ifname:<name>` selectors with the kernel's interface-name
  rules, `port:<hex switch ID>/<port name>` selectors. The front door's
  `[client]` keys and the TLS keys are unknown until M3 fixes them (D-069
  adds switching policy in M4), so setting them now is fatal.
- **Paths** are written in normal form: no empty, `.` or `..` component,
  no trailing `/`, no control characters. `data_dir`, `long_term`,
  `cluster_file` and the credential paths are absolute; the roles may be
  relative (to `data_dir`, or to `long_term` for `archive`). The text
  checks of D-063 run at load: no two roles equal or nested, `long_term`
  clear of `installed`, `spill` and `state`, `archive` strictly inside
  `long_term`, no role equal to, containing or inside the enrollment
  anchor, and no member file inside `long_term`.
- **Merging.** Files are read in order (main file, then drop-ins); every
  key other than `schema_version` has one owning file. An inline table or
  an array is one value, owned whole, so another file adding to it, or a
  table header over it, is fatal; standard tables merge. An inline table
  where the schema has a table (`storage = { spill = "s" }`) is checked
  key by key like one written under a header, and an empty `[control]` or
  `[credentials]` already makes the configuration a member's.
- **Diagnostics.** Every problem is reported, as `file:line:column:
  message` in reading order: one syntax error per file that does not parse
  (the others are still checked), then every merge and schema problem, up
  to 100 and then a count of the rest. Unknown keys and tables, wrong
  types, out-of-range values and a document over 1 MiB are fatal. A table
  the schema does not know is one problem however deep it goes: loading
  never descends into it, which bounds the work a 1 MiB document can cause.
  Control characters (C0, DEL, C1), bidirectional and other invisible
  formatting characters and bytes that are not UTF-8 are escaped in every
  diagnostic, doctor line and runtime log line (`base::Printable`), and
  paths may not contain them.
- **Which files are trusted.** Files are opened without following links
  and must be regular files matching what the check saw. A trust walk
  resolves every component itself: each directory passed through must be
  owned by root or the runtime's user and writable by nobody else, unless
  it is sticky (like `/tmp`); every entry taken from a directory, links
  included, must be owned by root or the runtime's user, and nothing on the
  way may be on FUSE, whose mounter reports the owners. Group write counts
  as another user's write, except through the runtime user's private group
  (its own primary group, with no other member listed and no other account
  enumerated with it; the Ubuntu default makes `~/src` 0775) on a path
  without an access ACL, whose mask the group bits then are. A link target
  that goes on with `..` after a missing component is refused. The drop-in
  directory must not let anyone else add files, even if sticky, and holds
  at most 256 fragments; each file is read within what the 1 MiB document
  limit has left. A configuration file must have one hard link. `--config
  FILE` must end in `.toml`; only the default main file may be absent.
- **Storage roles at runtime start** (`PrepareRuntimeRoles`, called by the
  runtime). Every check that needs no role to exist runs first, on where
  each role is or would be once links are resolved: the trust walk (a role
  may not itself be a link), no two roles the same directory (by path, and
  by device and inode where both exist) or nested, none equal to, containing
  or inside the resolved enrollment anchor, and the job-only paths compared
  by text with the resolved roles. Only then are missing roles created
  (parents 0755; `installed` 0755, `spill` and `state` 0700, exactly, not
  through the umask) and walked again. Each must be a directory owned by
  the runtime's user with exactly 0700 (`spill`, `state`) or writable by
  nobody else (`installed`), with no default ACL for what it later creates
  to inherit. An enrollment anchor whose own path fails the trust walk is
  refused too. Each role must be on
  ext4, XFS or Btrfs (by `statfs` magic; anything else, such as NFS, FUSE,
  overlay or tmpfs, is refused) and writable. `installed` and `spill` pass
  D-034's probe: an unnamed `O_TMPFILE|O_DIRECT` file, `statx`'s direct-I/O
  alignment at most 4 KiB (D-056's alignment), and a 4 KiB direct write and
  read that must round-trip. An empty `spill` gets the marker
  `.llmp-spill` (text `llmp spill directory, version 1`); a non-empty
  one without it, or with a marker holding anything else, is refused and
  left alone, as is one that cannot be listed to the end.
- **`llmp doctor [--config FILE]`.** doctor gains an optional
  `--config`; without it, it reads the packaged default and judges
  ownership against the `llmp` account if one exists. It adds
  `configuration` (the files, standalone or member, the enrollment anchor)
  and `storage` (each role's path, owner, mode and filesystem) sections.
  Problems: an invalid configuration, a member configuration or a present
  anchor (this build has no cluster support, so the runtime refuses both),
  and an existing runtime role on a refused or read-only filesystem.
  Warnings: a role not created yet whose parent is on such a filesystem,
  and, when packaged, a role outside `/var/lib/llmp`, the only place the
  unit's sandbox lets the runtime write, which then needs `ReadWritePaths=`
  in a drop-in (the read-only data-role report D-072 deferred). doctor does
  not run the direct-I/O probe, since it writes (D-072); the runtime runs
  it at every start.

**Context.** D-063 fixed the layout, the drop-in rules and the storage
keys, and left the parser, the full key spellings and the diagnostics to
M1; cluster-design.md fixed the node-local fields. The toml++ pin was
checked on 2026-09-24 against duplicate keys, redefined tables, 64-bit
overflow, leading zeros, unescaped control characters and invalid UTF-8,
with `-fno-exceptions`. The filesystem allowlist implements D-054's "local
block-device filesystem": `spark`'s roles are on ext4 (D-034's
measurements), the workstation's on Btrfs.

**Consequences.**
- A configuration file's surface version is `schema_version`; a breaking
  change bumps it with a CHANGELOG line (D-062). Adding M3's and M4's keys
  is compatible, since they are unknown today.
- Owned elsewhere: checking the credential files and `cluster_file` on the
  filesystem (link, owner, readable by others) waits for M4a, which reads
  them; the runtime refuses a member configuration until then. The check
  that `state` holds no enrollment or epoch records waits for their format
  (M4a); until then the runtime refuses to start while the anchor exists.
  Deleting runtime-named spill files waits for M3's spill file names.
- Tests: `unit.NodeConfigTest.*` and `unit.LoadNodeConfigTest.*` (the
  parser's strictness, schema, merging, bounded and escaped diagnostics,
  file trust, ACLs where `setfacl` exists), `unit.Roles.*` (role creation,
  modes, marker, links, aliasing and the anchor; skipped where the build
  tree's filesystem is refused), `unit.WalkTrusted.*`, `unit.DirectIo.*`,
  `unit.Printable.*` and the doctor tests in `cli_test`.

- Known limits, from this change's challenge pass: a private group counts
  as private only as far as the account database enumerates (with LDAP or
  SSSD enumeration off, an account sharing the runtime user's primary
  group is invisible); nesting through a bind mount is not detected, only
  two roles being one directory (making one needs root); and only the
  `installed` directory itself is checked, not the artifact directories
  inside it, which the artifact reader checks in M2 and M3.

**Reopen if.** A deployment needs a role on another local filesystem
(f2fs, bcachefs, ZFS), or on one whose direct-I/O alignment exceeds 4 KiB;
TOML 1.1 or a toml++ release is adopted; or a user needs to share a
configuration directory with a group.

**Amended 2026-10-09** (the owner: "We have to trust the environment we
are running on at some level and let the user handle filesystem-level
access controls if it is something they are concerned about", then "Yes,
relax D-073's trust walk"). The trust walk is removed
(`src/platform/path_trust.*` gives way to `src/platform/paths.*`, which
resolves a path's links and reports modes and default ACLs), from every
caller: the configuration files and drop-in directory, the storage roles
and the enrollment anchor, the process lock, installed artifacts and
compositions (`artifact::OpenOptions::trusted_owner` and the reader's
`untrusted` rule are gone), the tokenizer files the configuration names,
the calibration records, and the native importer (D-109). No owner,
mode, group, ACL, sticky-directory or FUSE check refuses anything any
more; links are followed wherever they lead (a role may be one); a file
needs no single hard link and is not compared with what a walk saw.
D-063's runtime refusals of the configuration files and roles are
relaxed with it, and, by the owner's further direction the same day,
D-105's checks of the runtime's own kept files and D-103's calibration
records (see D-105's amendment).

- **Still refused** (function, not distrust): a configuration file that
  is not a regular file, a drop-in path that is not a directory, more
  than 256 fragments, the 1 MiB document limit; the normal-form path
  checks; a path that cannot be resolved (links that loop, a file where a
  directory is needed); two roles that are one directory (by path, or by
  device and inode) or nest; a role equal to, containing or inside the
  resolved enrollment anchor; the job-only paths overlapping a role; a
  role that is not a directory or that the runtime's user cannot write
  (`faccessat(W_OK|X_OK, AT_EACCESS)`, new, since ownership no longer
  implies it); a role on a filesystem other than ext4, XFS or Btrfs, or
  read-only; `installed` and `spill` failing D-034's direct-I/O probe; a
  non-empty `spill` without its marker, or with a marker that is not a
  regular file holding the version text (its owner is no longer
  checked); a lock someone else holds.
- **Still created private:** missing roles get parents 0755, `installed`
  0755 and `spill` and `state` 0700 exactly, not through the umask; the
  marker 0600; the process lock 0600 (an existing one is used whatever its
  mode); D-105's kept files and the calibration records 0600 in 0700
  directories (D-105's own checks of those files were relaxed the same
  day, below D-105's decision).
- **Now warnings**, logged by the runtime at start (`warning: ...`) and
  listed by `llmp doctor`: an existing role owned by another user than
  the runtime's; `spill` or `state` with any group or other bits (others
  may read conversation state); `installed` writable by others; a role
  with a default ACL; and, in doctor only, a configuration file anyone
  can write.
- **The importer** (D-009 unchanged: its protection is content hardening,
  bounds, caps, strict fuzzed parsers and never running checkpoint code)
  opens checkpoint files as any program does, links followed, only
  regular files (a device or FIFO is refused before it is opened; a link
  to nothing is refused, not taken for an absent optional file, since it
  marks a broken download that would otherwise be read without it). A
  reader holds a file open only while it reads it; the checkpoint keeps
  each file's path, device and inode, and a later read opens it again and
  refuses one that is no longer the file read. The soft open-file limit is
  no longer raised. One narrow rule remains, on what is copied rather than
  parsed: a file kept verbatim in an artifact or composition (the
  diffusers reader's kept files; the writer's tokenizer and configuration
  copies when it lands) must resolve inside the checkpoint, a Hugging Face cache
  snapshot's repository `blobs/` included, and one resolving elsewhere is
  skipped with a diagnostic (`Checkpoint::skipped`), never refused. A
  pipeline component's directory resolving outside the pipeline is still
  refused, as an escape (`kEscape`, which replaces `kUntrusted`).
- **The artifact reader** (D-056 as amended the same day) follows a link
  at an artifact's or composition's root (an artifact kept on another
  drive) and reads files with several hard links (a deduplicated store);
  it still refuses a link inside the artifact, anything but a regular
  file or the two directories, and a shard reopened for direct reads that
  is not the file validated at open (device, inode, generation, size,
  status-change time), since those are the format's rules and what keeps
  a read correct, not distrust. (Since D-056's amendment of 2026-10-10 a
  reopened shard is checked by its type and size alone.)
- **Files the runtime opens never block or are read as data unless they
  are regular files:** the configuration, its drop-ins, configured
  tokenizer files, calibration records, artifact files and the spill
  marker are opened non-blocking (a FIFO cannot hold the start) and
  checked with `fstat` before anything is read; the process lock and
  checkpoint files are checked with `stat` before they are opened at all,
  since opening a device or a FIFO, for writing especially, can have
  effects of its own. Through a link to nothing, the lock's open creates
  the link's target, empty and 0600, and never writes to an existing
  file. A link to nothing is never taken for an absent path: the main
  configuration file (optional or not) and the drop-in directory are
  refused by name, since the configuration they lead to would silently
  be the defaults, and so is a storage role, before anything is created,
  since what the runtime would create is not where the path says.
- **Versions.** No surface version changes: `schema_version` stays 2
  and the artifact and composition formats keep theirs, since every
  document, file and artifact accepted before still is; the product
  version is still the unreleased 0.1.0 (D-062), with a CHANGELOG line.
- **Tests:** `unit.ResolvePath.*` replaces `unit.WalkTrusted.*`;
  `unit.LoadNodeConfigTest.FollowsLinksAndRefusesOtherFiles` and
  `.LoadsWhatOthersCouldChange`, `unit.Roles.FollowsLinksAndWarnsOfOpenRoles`,
  `.RefusesWhatIsNotAWritableDirectory`, `.WarnsOfADefaultAcl`,
  `.RefusesAMarkerItDidNotWrite`, `.RefusesALinkToNothing`,
  `unit.LoadNodeConfigTest.NeverWaitsOnFifosOrSkipsLinksToNothing`,
  `unit.Doctor.WarnsOfOpenFilesAndRoles`, `unit.LockFile.*`,
  `unit.ArtifactFilesTest.LinksInsideAndSpecialFilesAreRefused`,
  `unit.CompositionTest.RefusesEachBrokenRuleByName`, and the
  importer's `KeptFilesResolveInsideTheCheckpoint`,
  `SkipsKeptFilesThatResolveOutside` and
  `ReadsMoreShardsThanTheUsualSoftLimit`.
- The known limits above about private groups no longer apply.

**Amended 2026-11-12** (slice tools2, D-121's latest-dependencies rule).
toml++ advances to master `c828e4d` (2026-11-10), 86 commits past v3.4.0.
Its parser now implements TOML 1.1.0 and caps nesting at 128 levels, so
the node configuration is strict TOML 1.1 (this was this decision's
"TOML 1.1 or a toml++ release is adopted" reopen condition; the node keys,
the schema and every existing file are unchanged, and 1.0 documents still
parse). A key or table nested deeper than 128 levels is one parse error.
[Lock entry](../third_party/sources.lock.json).

## D-072: `llmp doctor` is the capability probe; CUDA builds link the NVIDIA driver and require a GB10 with host-backed VMM  (2026-09-24, status: accepted; implements D-026's probed capabilities and the features.md capability probe; applies D-060's dynamic driver libraries; its GB10-only judgment amended by D-082)

**Decision.** Owner's answers on 2026-09-24 settled the driver binding, what
fails, and what is stable. How M1's Smoke binary item probes a host:

- **The command.** `llmp doctor` takes no arguments, and it only reads
  and queries. It prints titled sections of facts: `build` (version, commit,
  license profile, SDK, target, compiler, C++ runtime), `host` (kernel,
  glibc, page size, memory totals, `fs.protected_hardlinks`), `RDMA` (each
  device port's state, link layer, rate and network interface, and whether
  the invoking user, named by uid, can open its verbs node and `rdma_cm`),
  `NVIDIA driver`
  (kernel module and library, the driver's CUDA API version, this build's
  toolkit and GPU code, whether `nvidia_fs` is loaded), and one section
  per GPU (compute capability and whether this build has code for it,
  integrated or not, memory, compute mode, VMM support, and the minimum
  and recommended granularity of device-local and host-NUMA backing). Then
  come the problems, the warnings and a summary line. The build and host
  sections are written before the driver is touched, so a driver that
  hangs still leaves them. Control characters in reported text are
  escaped, so no value can forge a line. It exits 0 with no problems, 1
  with any problem or when it cannot write its report (a closed pipe
  included, not death by SIGPIPE), and 2 on a usage error. A CPU-only
  build reports that it has no device provider, which is not a problem
  (D-026).
- **What is a problem.** What stops this host from running this build as
  designed. Spark is the only target (owner), so anything short of a GB10
  with everything D-006 and D-034 need fails the command. That covers a
  driver for an older CUDA major version than the toolkit's or one that
  does not report its version (within a major version, minor-version
  compatibility applies and is shown), a failed `cuInit`, no GPU, more
  GPUs than the 64 it checks, and no GPU whose compute capability exactly
  matches an architecture the build compiled (SASS only, `sm_121`; D-011).
  Other GPUs beside a GB10, such as one attached over Thunderbolt, are
  reported but not judged (owner). It also covers a targeted GPU in the prohibited compute mode, without
  VMM (D-006), or whose device-local or host-NUMA backing is missing or
  cannot back D-056's 2 MiB paging chunks (a minimum of zero, not a power
  of two or above 2 MiB). Without host-NUMA backing D-034's direct file I/O
  into host VMM is impossible, and there is no staged path to fall back on.
  **Warnings** do not fail the command: `fs.protected_hardlinks` other than
  1 (D-063), an RDMA device without a verbs node or one this user cannot
  open, and `/proc` facts it cannot read. Having no RDMA devices and no
  native GDS are facts, not warnings (D-004, D-034). Ports to other
  vendors, which the owner calls massive projects, revisit these rules
  (D-026).
- **What is stable.** The command name, its arguments and its exit statuses
  are the public surface (D-062). The report is text for people and may
  change in any release; the owner expects it to. Anything automated that needs capabilities gets a
  typed, versioned interface of its own, such as the node capability report
  the cluster needs.
- **Driver binding.** CUDA builds link the NVIDIA driver's
  `libcuda.so.1` as a shared library, the dynamic dependency D-060 left to
  the driver. The driver is a hard requirement, documented as such: a
  Spark always has it, and a development host that runs a CUDA build
  installs it (owner). A binary started without it stops in the dynamic
  loader, before `doctor` can say anything. The link uses NVIDIA's stub
  `libcuda.so` from `cuda-driver-dev-13-4` 13.4.92, a new SDK package, so
  the build needs no driver. The workstation presets' tests (`native`,
  `cross`, `cross-asan`), which skip GPU tests, always load the same stub,
  so they run on hosts without the driver (qemu-user, the reference
  container); its `cuInit` fails, which `doctor` reports. Only Spark runs
  use the driver. CPU-only builds link nothing of
  CUDA. The probe calls `cuInit`, but it creates no
  context and allocates or maps nothing. It sets `CUDA_CACHE_DISABLE`
  first (in the command, not the provider), so the driver writes no JIT
  cache under `$HOME`. `cuInit` may
  still load the driver's kernel modules, as it does for any CUDA
  program.

**Context.** The plan's M1 item asks for a `llmp` binary, from the cross
build and the native Spark fallback, that runs on `spark` over SSH, with a
first-cut `doctor`. D-026 makes platform properties probed capabilities, not
constants, and D-049 and D-063 name facts the probe reports. The first cut
loaded the driver at run time with `dlopen`, so binaries would start and
report a missing driver anywhere. The owner chose an ordinary link
instead, since Sparks always have the driver, and hard failures for a GPU
other than a GB10 and for missing host-backed VMM.

**Evidence.** On `spark` (GB10, driver 580.178.04, 2026-09-24), the cross
build's `llmp doctor` reported no problems and no warnings. It reported
the CUDA driver API as 13.0 against the toolkit's 13.4, VMM supported, and a
2 MiB minimum and recommended granularity for both device-local and host
NUMA node 0 backing, which agrees with D-033's and D-034's measurements. It
found the four RoCE ports, two of them active at 200 Gb/s, with read-write
verbs nodes, and `nvidia_fs` not loaded. On the workstation (RTX 3080 Ti,
driver 595.91.07), it reported one problem: the GPU is `sm_86`, which the
build has no code for.

**Consequences.**
- `smoke.doctor.gpu` (label `gpu`) requires a clean report and a targeted
  GB10 with VMM, so `check:spark` runs `doctor` in the cross, ASan and TSan
  builds, and `spark-native` runs it too. `smoke.doctor` checks, on every
  host, that the exit status matches the report.
- Owned elsewhere: the report of a data role relocated onto a read-only
  filesystem waits for node configuration and the unit's sandboxing; the
  direct-I/O probe of `installed` and `spill` comes with node configuration;
  the package's `libcuda.so.1` version floor comes with the Package item.
- M2's CUDA provider calls the rest of the driver API the same way, through
  the link.
- The SDK gains `cuda-driver-dev-13-4` for both architectures, so its
  identity changes and every host runs `mise run setup` once. Among the
  binaries the link check (`tests/toolchain/check_binary.cmake`) inspects,
  it requires `libcuda.so.1` in CUDA builds' `llmp` and allows it nowhere
  else; `sources.closure` allows the stub as the only shared library a link
  takes from the SDK.
- Driver symbols bind lazily, so a function added after the Sparks' driver
  (CUDA 13.0) would link against the 13.4 stub and fail only when first
  called. M2 either links with `-z now` or checks the imported symbols
  against the oldest supported driver (found in this change's challenge
  pass).
- The arm64 `.deb` install test runs in a container without the driver.
  The package depends on `libcuda.so.1` (D-063), so the Package item must
  give that container the stub or a stand-in package.
- An x86-64 CUDA build under ASan needs `protect_shadow_gap=0`, or
  `cuInit` fails with `CUDA_ERROR_OUT_OF_MEMORY` (found in this change's
  challenge pass). No preset builds that combination today.

**Reopen if.** Llmpalooza targets anything but a Spark (another NVIDIA GPU,
AMD or Apple silicon); binaries must start without the driver; a driver
function llmpalooza needs is reachable only through `cuGetProcAddress`; or
automation needs capabilities before a typed report exists.

## D-071: REUSE lint from a pinned SDK tool, embedded headers enforced, sidecars instead of REUSE.toml, and provenance records for the toolchain  (2026-09-24, status: accepted; implements D-029's M1 checks and NOTICE and D-017's records for tools and platform dependencies; corrects D-060's list of embedded runtime code; the classification it proposed and the seven licensing decisions were settled on 2026-09-24, see D-074 and licensing.md)

**Decision.** How M1's License and provenance item meets D-017 and D-029
([licensing.md](licensing.md#repository-license-metadata)):

- **REUSE lint.** `reuse` **6.2.0**, the newest release on 2026-09-24
  (published 2025-10-27), runs in the `check` tier over what Git tracks or
  would add. The x86-64 SDK holds it and its nine dependencies as
  hash-pinned PyPI wheels (Jinja2 3.1.6, MarkupSafe 3.0.3,
  license-expression 30.4.4, boolean.py 5.0, python-debian 1.1.1, tomlkit
  0.15.1, attrs 26.1.0, click 8.5.0, python-magic 0.4.27), unpacked into one
  directory rather than installed; setup refuses links, escaping paths,
  `.data` trees and bytecode in them. `python3 -B -I -S` runs it: nothing but
  the standard library and those wheels is importable, and no bytecode is
  written into the SDK, whose tree digest `doctor --deep` checks.
  `libmagic1t64` (for python-magic) and `git` become x86-64 prerequisites.
  Only x86-64 SDKs get the tool, because only the workstation and the
  reference container run the check gate (D-061).
- **Where metadata lives.** A file whose format has comments carries both
  tags in a header comment within its first ten lines and has no sidecar.
  Everything else (JSON, patches, plain text, `NOTICE`, and `mise.lock`,
  which mise rewrites) has a `.license` sidecar. There is no `REUSE.toml`
  or `.reuse/dep5`: either can override a file's own header, which is what
  D-029's separate header check exists to prevent. The check
  (`tools/llmp_headers.py`) reads the report of `reuse lint --json` and
  requires that REUSE takes each file's license from the file's own header
  or sidecar and nothing else, with a commentable file's REUSE license equal
  to its header's. Any license or copyright tag anywhere in a file or its
  sidecar, read as a person would see it (Unicode-normalized, without
  invisible characters, in any case, and in Markdown without escapes or
  markup), must repeat a whole license expression and a holder that REUSE
  reads for that file. REUSE's ignore markers are not used, every file is
  UTF-8 without control characters, and REUSE must cover exactly the files
  the check does. The check fails
  on a file type it does not classify, on a sidecar beside a commentable
  file or without one, on anything but a plain-text or Markdown license text
  named like one, on anything in `LICENSES/` but `<id>.txt`, and on a
  tracked `REUSE.toml` or `.reuse` anywhere or an untracked one at the root.
  REUSE snippet tags with other licenses are not supported yet.
- **License texts and NOTICE.** `LICENSES/` holds every license a file
  declares: Apache-2.0, identical to the root `LICENSE`, and MIT from SPDX
  License List 3.29.0. The root `NOTICE` carries llmpalooza's attribution and
  names the third-party material in the repository. A package adds the
  notices of what its build incorporates.
- **Provenance records.** `toolchains/provenance.toml` records by unit
  every locked SDK artifact (each package, archive, source and wheel), host
  prerequisite and mise tool: its D-017 category, SPDX license, whether and
  how it can enter a packaged binary, and the notices that follow, with each
  notice's text source and condition. A test fails when any of them has no
  record. The file is not
  an SDK identity input, because it changes no SDK bytes.
- **Classification, pending the owner.** The records place Clang's
  resource headers and compiler-rt in D-017's compiler-support platform
  family, and CCCL's libcu++ and `nv/` headers, reached through CUDA's own
  headers, in the CUDA family. D-017 names neither compiler headers nor
  `Apache-2.0 WITH LLVM-exception`, so this stays a proposal until the
  owner settles it (open decision 5 in licensing.md). compiler-rt enters
  only sanitizer builds. CUB and Thrust used directly would be incorporated
  implementation and need their own decision.
- **SBOM.** The SBOM, and the package's generated third-party notices, move
  to the Package item. There is no shipped binary to describe before it.
  They are generated from the build receipt, the SDK receipt and these
  records, and are checked against the package inventory in `check:full`
  (D-061).

**Context.** The plan's M1 item asks for `LICENSES/`, REUSE metadata and
lint, the embedded-header check, a root `NOTICE`, and an audit of the
notices of what ships and what builds it. Before this change, 28 files
lacked metadata. REUSE lint also flagged a prose mention of an SPDX tag as
an invalid expression, and nothing enforced D-029's header rule.
The PyPI wheels of `reuse` 5.1.1, 6.1.2 and 6.2.0 are pure Python but
tagged `manylinux_2_41`, newer than Ubuntu 24.04's glibc 2.39, so pip would
refuse them. The sdist's build step (poetry-core) only compiles message
catalogs, so unpacking the pinned wheels is the smaller, fully pinned path. D-049 puts
every tool at its pin in the SDK, and D-060 asks for the newest compatible
release.

**Evidence.** On the workstation, 2026-09-24:

- **The pins.** Each wheel's SHA-256 and size match PyPI's JSON API and were
  recomputed after download. None of these files has a PEP 740 attestation.
- **The SDK.** `mise run setup` assembled the new SDK, and `doctor` reported
  `reuse 6.2.0` run the way the check gate runs it. REUSE lint then passed on
  every file, and so did the header check. `mise run check` and
  `check:full` passed.
- **The audit.** Link maps from probe binaries, cross-built with the SDK's
  flags, show what actually links. Normal executables link neither
  compiler-rt nor `libatomic.a`. `cp-demangle.o` links through the terminate
  handler, and Ryu links with any `<format>` use, not only floating-point
  formatting as D-060 says.
- **CUDA.** The CUDA EULA's Attachment A lists `libcudart_static.a` as
  redistributable. The CUDA headers require their Disclaimer and U.S.
  Government End Users Notice in user documentation.

[licensing.md](licensing.md#what-a-packaged-binary-carries) has the method,
the full inventory and the notice list.

**Consequences.**
- `check` gains the `reuse` and `headers` steps. A new file copies its
  neighbours' header, and a new file type is classified in
  `tools/llmp_headers.py`.
- The SDK identity changes, so every host runs `mise run setup` once.
- A packaged binary always carries the HP and SGI STL notices and, in a
  CUDA build, the NVIDIA EULA statement and the CUDA headers' notice, plus
  the conditional notices in `provenance.toml`. Seven owner decisions,
  listed in licensing.md, must be settled before the first package ships.
- The SDK, its caches and a reference image populated with it are never
  published: the CUDA tools are internal-use only under the EULA, and
  distributing the runtime archives would owe GPL and LGPL source. Release
  packages come from the `cross` profile, not `spark-native`.
- Vendored units (M2) keep their upstream bytes, so the header check will
  need a rule for them. It fails on them rather than silently accepting them.

**Reopen if.** A newer `reuse` or a REUSE specification change; vendored
upstream files need metadata that neither headers nor sidecars fit; hosted
CI (which must not cache or publish the SDK); or a component's terms change
what a binary must carry.

## D-070: Provision the SDK from pinned inputs alone: a package-built Spark sysroot, a cross-built AArch64 GCC runtime and a mise-pinned Python  (2026-09-23, status: accepted; replaces D-032's sysroot snapshot; amends D-060 for the cross build's AArch64 runtime; implements D-012 and D-049)

**Decision.** The owner's answers on 2026-09-23 for M1's SDK provisioning
([toolchains/README.md](../toolchains/README.md)):

- **Sysroot.** The cross build's Spark sysroot is assembled from Ubuntu
  24.04 arm64 packages pinned by SHA-256: `libc6` and `libc6-dev`
  2.39-0ubuntu8.9 (the Sparks' glibc) and `linux-libc-dev` 6.8.0-142.142.
  It replaces D-032's copy of `spark`'s directories. Absolute symlinks
  are rewritten to stay inside it, and `/lib` points at `usr/lib` as on
  the target. Native x86-64 builds keep the host's `libc6-dev` (≥ 2.39, a
  declared prerequisite).
  Since 2026-10-04, a separate runtime-only component adds Ubuntu noble's
  `libgcc-s1` and matching `gcc-14-base` 14-20240412-0ubuntu1, authenticated
  through the signed arm64 index, after sysroot and GCC assembly. This
  satisfies D-076's cuBLAS dependency during qemu-user test discovery without
  changing the GCC build-input key or replacing its static support libraries.
  The package continues to depend on the target system's `libgcc-s1`;
  this cross-test library is not shipped.
- **AArch64 GCC runtime.** On x86-64 build hosts, D-060's GCC 16.2 runtime
  for the Spark target is cross-built from the same source, prerequisites
  and configure flags, adding `--target=aarch64-linux-gnu --with-sysroot`
  and using Ubuntu's `binutils-aarch64-linux-gnu`. Its used outputs sit in
  the sysroot at `opt/gcc`, in the native install layout. The native Spark
  fallback SDK still builds its runtime natively. GCC 16.2's cross
  configuration never checks glibc for iconv or `setenv`, so the cross build
  records the results the native build detects (`HAVE_ICONV`, an empty
  `ICONV_CONST`, `HAVE_SETENV`) in libstdc++'s generated `configure`; the
  library sources are unmodified. Every runtime build maps its build
  directory with `-ffile-prefix-map`, because `libgcc.a` keeps its debug
  info through `install-strip`.
- **mise and Python.** mise 2026.9.12 is a declared host prerequisite
  (`min_version`); the reference container installs it by SHA-256. mise pins
  one tool, Python 3.14.7 (python-build-standalone 20260901), which runs
  `tools/`; `mise.lock` holds its checksums for linux-x64 and linux-arm64.
  CMake and Ninja stay in the SDK, as M1's scope lists them.
- **Layout.** Each build host's SDK is assembled at
  `~/.local/share/llmp/sdk/<arch>-<digest>`, where the digest covers the
  manifest, the artifact lock and the setup program, so SDKs from different
  inputs never mix. Downloads are cached under `~/.cache/llmp` by
  SHA-256 and re-verified on every use; GCC runtime builds are cached there
  by their build inputs, with their recorded inputs and content digest checked
  before reuse. Setup checks the declared prerequisites and never installs them.
- **Reference container.** `ubuntu:24.04` and the Dockerfile frontend by digest, always as
  `linux/amd64` (RE-015), with the prerequisites from Ubuntu's snapshot
  `20260923T000000Z`. Only `ca-certificates` and its dependency closure
  come from the live archive: the base image cannot reach the HTTPS-only
  snapshot without them.

**Context.** M1's exit requires setup from the declared prerequisites alone
on a clean host and in the reference container, and D-012 says build-only
setup needs no Spark access. The D-032 snapshot could only be recopied from
a Spark, and its hash stops matching as soon as the Spark's packages change.
D-060's native AArch64 build likewise needs a Spark, or hours under qemu.
With no tools under `[tools]`, mise writes no lock file at all; the tools'
interpreter is the one tool it pins well. Ubuntu's snapshot service refuses
`ubuntu-ports` (HTTP 401), so the arm64 packages were verified against the
live signed ports index, in which `linux-libc-dev` 6.8.0-139 (still on the
Sparks) is already superseded by 142. The two differ only in kernel UAPI
headers.

**Evidence.** From 2026-09-23, on the workstation, the reference container and
`spark` (GB10, driver 580.178.04):

- **Lock.** Every `.deb` hash comes from a gpgv-verified index: apt.llvm.org's
  (unchanged since D-032), NVIDIA's CUDA repository's and Ubuntu's. Every hash
  M0 recorded matched. GCC's signature verified again. mise's archives match
  its signed `SHASUMS256.asc`, and the Python checksums in `mise.lock` match
  GitHub's asset digests.
- **Reproducibility.** The native x86-64 runtime's `libstdc++.a`,
  `libsupc++.a`, `libatomic.a`, crt objects and headers are byte-identical to
  D-060's validated build. Before the path mapping, `libgcc.a` differed only
  in embedded build paths. The workstation and a clean reference container
  built byte-identical runtimes for both targets. The SDK's `sbsa-linux` CUDA
  target tree reproduces D-032's snapshot hash exactly.
- **Cross versus native runtime.** Compared with the runtime `spark` built
  natively, the cross-built one has identical headers, including
  `c++config.h`, and a byte-identical `libstdc++.a`, `libsupc++.a`,
  `libatomic.a` and crt objects. `libgcc.a` and `libgcc_eh.a` differ only in
  debug info (the sysroot's header paths); with debug sections stripped,
  every member is identical. Without `gcc.cross_libstdcxx_defines`,
  `c++config.h` lacked `HAVE_ICONV`, `ICONV_CONST` and `HAVE_SETENV`, and
  `format.o` lost its iconv path: the generated configure runs `AM_ICONV`
  only in its native branch.
- **Execution.** `mise run doctor` passed on the workstation, in the
  container and on `spark`: tool versions, resolved shared libraries, and C++
  and CUDA probes. The C++ probes also ran natively, and the cross build ran
  under qemu-user. D-032's CPU/CUDA smoke and D-060's probes ran on the GB10,
  cross-built and native, checking 257 CUDA values with PTX JIT disabled; the
  binaries need only `libc` and `libm`. D-059's GoogleTest suite passed 10/10
  natively, with ASan+UBSan (symbolized), cross-built under qemu-user (ASan
  with leak detection off, RE-014), and on `spark` through CTest over SSH,
  including ASan+UBSan with LeakSanitizer.
- **Clean setup.** In the reference container, from empty volumes and with
  the checkout mounted read-only, setup completed, computed the same
  identity as the workstation and assembled a byte-identical SDK (the same
  tree digest, both GCC runtimes included).

**Consequences.**
- D-032's snapshot and D-060's scratch recipes stay as history. M1's
  toolchain files and presets use the SDK layout.
- Updating a sysroot package (a glibc security fix, say) is a lock change
  followed by the cross validation above. Binaries so far need at most
  `GLIBC_2.38`.
- Ubuntu's pool drops superseded builds, so the lock lists Launchpad
  librarian URLs as fallbacks. apt.llvm.org may likewise drop the 22.1.8
  build when 22.1.9 appears; the persistent download cache covers existing
  hosts, and a clean host would then need the pin revisited.
- D-017 categories: mise (MIT), Python (PSF-2.0) and Ubuntu's
  `binutils-aarch64-linux-gnu` (GPL-3.0-or-later) are build tools and never
  ship. The sysroot's glibc is the platform runtime D-017 already declares;
  `linux-libc-dev`'s UAPI headers (GPL-2.0 WITH Linux-syscall-note) are a
  platform dependency used only at compile time. M1's license audit covers
  them with the rest of the SDK.

**Reopen if.** DGX OS moves off Ubuntu 24.04 or glibc 2.39; a cross-built
runtime behaves differently from a native one; a pinned package disappears
from every listed URL; or mise cannot express a needed pin.

## D-069: Configurable switching at completed phase boundaries, priority-aware by default  (2026-09-23, status: accepted; amends D-050's "never switch mid-request" scheduling rule, not its admission arithmetic)

**Decision.** Owner's answer on 2026-09-23, after an external architecture
review:

- **Policy, not safety.** Which admitted request runs next is a
  configurable switching policy. A running request may be *paused* only at a
  completed phase boundary (D-050), never mid-phase and never while routing
  activations or other phase-live state is outstanding. A paused request
  keeps its admitted retained state resident and protected in `R(G)`. Only
  idle cache, such as its unleased weights, may be evicted while it waits.
  It resumes when the policy next gives it the slot.
- **Inputs.** The policy considers:
  - the request's class: interactive or background (D-042's priority;
    D-045's advisory request-class signal, capped by the alias's configured
    maximum class, so a hint cannot raise a request above it);
  - per-model and per-alias configuration;
  - the estimated switch cost from the catalog: bytes to page in, plus the
    bytes the switch would evict;
  - known deadlines of both the waiting and the running request.
- **Default until M4 measures the alternatives: priority-aware.**
  - Requests of the same class run to completion, as D-050 specified. This
    keeps D-050's protection against per-token alternation between models.
  - An interactive request pauses a background request at the background
    request's next completed boundary, but only after that request has had
    a minimum run.
  - A request whose known deadline cannot be met behind the queue ahead of
    it is refused before admission with 429 and a `retry-after` of at most
    60 that reflects queue wait only (D-045). Once admitted it is never
    refused with 429: a streaming request that fails ends with the
    protocol's in-stream error, and a non-streaming one gets D-047's 504.
  - A request with a known deadline is not paused unless its own
    remaining work, the substitute's program bound and both switching costs
    (to the substitute and back) together fit within that deadline, all
    estimated from program bounds, measured rates and catalog switch-cost
    estimates. A wrong estimate can only cost that request its deadline; it
    never affects safety.
  - Known deadlines come from server configuration (D-047's request
    deadline) or per-alias settings. A client hint cannot make a request
    unpausable.
- **Alternatives** are selectable in configuration: run-to-completion for
  every class, and time-slicing (any waiting request may pause the running
  one after a quantum of tokens or seconds).
- **Guards for every policy.** Each policy has:
  - a minimum run before a request can be paused;
  - a cap on pauses per request;
  - one substitute per pause, never itself paused while any request paused
    for it is paused, with every request paused for it resuming next when
    it ends, ahead of every waiting request;
  - while a request is paused, every capacity-changing transaction (a new
    member joining the running set, a grant, an envelope replacement by a
    running member, an increase to `F` or `J`, a budget reduction) proceeds
    only if the set that will run after the substitute ends, with every
    request paused for it back in its place, still passes D-050's cohort
    inequality. Otherwise the transaction waits until the paused requests
    have resumed, or is refused. The substitute's own transactions are
    checked without its own allowance and, if they still fail, refused
    rather than deferred, so no circular wait arises;
  - at most one pause, with the cohort peers paused for it, is open at a
    time. Paused time is therefore bounded by the substitute's finite
    program plus the switching costs; streaming requests keep sending
    D-045 keepalives while paused.
- **Safety conditions.** Nothing a request keeps across a completed
  boundary (output buffer, task and result records, stream and
  library-handle allocations, non-reclaimable backend allocations) is
  charged to its phase envelope `E_i`; it belongs in `R(G)` or `F`. A plan
  that cannot meet that is not pausable. A pause hands the slot to a
  substitute only if the resulting running set passes D-050's cohort
  inequality.

  Every admitted request still completes or ends explicitly.

**Context.** An external review of the first architecture draft (2026-09-23)
noted that under D-050 a long response on model A holds an interactive
request for model B until A finishes, unless both fit concurrently, and that
faster paging cannot shorten that queue wait. The owner proposed making
switching configurable by use case, model and deadline, and chose the
priority-aware default over run-to-completion and time-slicing. D-050's
2026-09-22 rationale (per-step alternation would reload models on every
token in the agent/subagent workload) still holds for requests of the same
class. The admission rule already permits a pause at a completed boundary:
the paused request's retained state is counted in `R(G)`, and only one phase
envelope is in use outside a cohort, so `F + R(G) + J + max(E_i) ≤ B` is
unchanged, given the safety conditions above. The external review and the
adversarial challenge of this decision found those two conditions.

**Consequences.**

- reservation-policy.md, async-model.md and architecture.md are amended
  where they said the node never switches mid-request.
- Concurrent cohorts are unchanged: joining a cohort never pauses anyone.
- M2's fake-backend matrix adds pause cases:
  - a pause only at a completed boundary;
  - paused state stays protected;
  - bounded alternation under time-slicing;
  - a newcomer, a running member's envelope increase, a new grant or an
    `F`/`J` increase during a pause;
  - a deadline check that counts the paused request's remaining work and
    both switching costs;
  - deadline-driven early refusal;
  - progress for every admitted request.
- M4's acceptance adds a request for B arriving while A is still
  generating. The scenario reports these separately: queue delay, paging
  and switch time, first-token compute, the number of pauses and the bytes
  reloaded. M4 compares the three policies before the default is kept or
  changed.
- The policy keys and per-alias overrides are part of the configuration
  schema (a D-062 public surface). Their spellings are fixed with the M3/M4
  schema.
- Pauses add gaps in the paused request's output. D-036's generation-stall
  measurements report them separately, and never hide them inside
  generation time.

**Owner amendment, 2026-10-03 (M3).** A pending model switch time-slices
the running cohort instead of waiting for every response to finish. Its
members are set aside at completed prompt/decode units, their GPU leases
ended, their initialized state spilled, and their continuations resumed
after the other model's turn. Filled same-model slots do not preempt
responses: newcomers wait while the running members keep making progress.
This supersedes the earlier same-class run-to-completion default and
resident-only protection for these M3 runtime cohorts. In-flight state
and its spill files stay protected from idle expiry and deletion; GPU
residency is released. The disk budget still applies: a substitute that
cannot fit without deleting protected state fails as a resource refusal,
and the original cohort continues.

`[client] model_turn_seconds` is the resident-work quantum before a
pending different model can pause a cooperative cohort, with a configurable
30-second fallback. That fallback is a policy setting, not a measured knee
or a response deadline. Initial swap time does not consume the quantum.
Only one substitute cohort is open: it may batch compatible requests ready
at its first admission pass, cannot itself be model-paused, and accepts no
later refill. All original members resume ahead of later arrivals when it
ends, including after a failed substitute or a departing client. There is
no arbitrary count cap on these pauses; the renewed quantum prevents
per-token alternation. D-102 governs genuine hangs and optional deadlines;
returning an admitted continuation to the queue cannot apply an initial
queue-wait refusal again. Configuration schema 2 remains compatible; this
is a minor change in the 0.x product line (D-062).

**M3.5 U5 amendment (owner direction, 2026-10-20).** A substitute cohort
also time-slices: the model-turn quantum applies while the original cohort
waits, including with an empty public queue. It never opens a nested substitute;
the originals resume first, and yielded substitute continuations rotate behind
other waiting models, ahead of that model's fresh arrivals. Initial batching
and no later substitute refill remain. A resumed cohort must advance useful
work before yielding again; swaps and restore-only readiness do not qualify.
This supersedes the M3 prohibition on pausing a substitute, without changing
admission, native retirement or protected continuation state.

**M6 S1 note (2026-12-15): the keys and the runtime's three policies.**
`[client] switching_policy` (`"priority_aware"` default,
`"run_to_completion"`, `"time_slicing"`), `model_turn_seconds` (the quantum,
30), `minimum_run_seconds` (5) and `max_switch_pauses` (0: no cap, as the
2026-10-03 amendment left it) fix the spellings; each is also a
`[models.<name>]` key, the running model's governing its cohorts. Following
the 2026-10-03 amendment, priority-aware's same-class rule is the quantum,
not run-to-completion; an interactive waiter pauses a background cohort
after the minimum run; a background waiter pauses an interactive cohort
only by the node-wide `starvation_bound_seconds` (60, rule 11), which
bounds a model-switch wait under every policy and setting: a member at its
pause cap pauses there too, and a minimum run above the bound is refused
(rule 11). With every request
interactive the default behaves as M3's time-slicing. One rule
(`scheduler/switching_policy.h`) serves the runtime's turns and M2's
admission model. The 5-second minimum run is a policy setting, not a
measurement; M6's B-while-A slice (S3) compares the policies before the
owner keeps or changes the default. The deadline guard is still the
admission model's only, and the switch-cost input is not yet consumed.

**Reopen if.** M4's measurements show the default mis-serves the primary
workload, or pausing causes reload traffic that cancels its latency benefit.

## D-068: Design now for speculative (MTP) and block-diffusion decoding and for uncovered model shapes; execute them in M7  (2026-09-23, status: accepted; confirms the speculative-decoding scope deferred at the 2026-09-21 triage; constrains D-050's phases, D-053's operation contract, D-055's state adapters and D-056's open artifact items; speculation for M3's and M4's models executes there, and the rest in M9, by D-087)

**Decision.** Owner's answer on 2026-09-23, after the first architecture
draft:

- **Confirmed scope.** Two decoding modes join the scope:
  - **Speculative decoding with multi-token prediction (MTP)**, in both
    forms. One is MTP layers stored inside a checkpoint: Ornith's stored
    MTP layer, Qwen3.8's MTP head and MiMo's layers. The other is a
    companion drafter checkpoint, such as Gemma 4's "assistant" drafters,
    which share the target's input embeddings and read its last-layer
    activations.
  - **Block-diffusion text generation**, such as DiffusionGemma-26B-A4B. A
    causal prefill writes ordinary KV. Then a 256-token block (a "canvas")
    is denoised with bidirectional attention over the cached context, for
    at most a configured number of steps (the model card recommends 48,
    with adaptive stopping), and committed.
- **Timing.** Execution waits for M7. The design must accommodate both now.
  M2's operation contract and its phase and state interfaces must be able to
  express these shapes before they are settled, without implementing them.
  M5's envelopes and paging must not assume one position per phase.
- **General rule for shapes not yet covered.** The resource core (catalog,
  ledgers, admission, leases, retention, scheduler) names no model
  architecture. Shape-specific behavior lives in build-time contracts, each
  with declared bounds: adapters, phase kinds, state capabilities, decoding
  modes and operations. A new shape extends those contracts and passes the
  existing D-050 and D-055 adversarial matrices; it never adds a special
  case to the core. A shape the contracts cannot express is a contract
  change and gets its own decision entry.

**Context.** The owner asked on 2026-09-23 whether MTP and diffusion models
belong in the model matrix so that every shape is covered, noting that
Gemma has both. Primary sources checked the same day:

- Google released MTP drafters for Gemma 4 E2B, E4B, 12B, 26B-A4B and 31B
  on 2026-05-05 ([announcement](https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4/),
  [overview](https://ai.google.dev/gemma/docs/mtp/overview),
  [Transformers guide](https://ai.google.dev/gemma/docs/mtp/mtp)).
- llama.cpp merged Gemma 4 MTP support on 2026-06-07 as a separate draft
  GGUF ([PR #23398](https://github.com/ggml-org/llama.cpp/pull/23398)). Its
  contributor reported more than 2× speedup on dense models and none on the
  MoE model, and Google notes that MoE verification can load additional
  expert weights.
- DiffusionGemma was released on 2026-06-10 under Apache-2.0
  ([model card](https://ai.google.dev/gemma/docs/diffusiongemma/model_card)).
  vLLM supported it from launch
  ([vLLM blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma)).
  llama.cpp support was still an unmerged pull request when searched.

The 2026-09-21 triage had deferred speculative decoding to M7 behind a
performance trigger. The first draft assumed that a model context is one
artifact, that phases are prefill chunks and decode steps, that sampling
reads the final position, and that numerics are compared teacher-forced.
Each of those would have ruled these shapes out.

**Consequences.**

- architecture.md gains a model-shape section. It generalizes model
  contexts into compositions of components and requests into finite
  programs of phase kinds. It adds state capabilities (truncation after a
  rejected draft, snapshots, transient working state), decoding modes with
  variable output granularity, and a numerical contract per mode. It also
  inventories the shapes and says what covers each.
- Every request program is finite before admission: draft depth, verify
  width, denoising steps and block count are all bounded. Acceptance and
  adaptive stopping can only shorten an admitted program (D-050). An
  envelope uses the worst-case union of routes over every position in its
  phase, such as a k+1-token verify or a 256-token canvas.
- Wide phases on routed-expert models may touch most experts in each layer.
  If so, demand paging would not help diffusion, and the plan must keep
  those layers resident. This is an unmeasured expectation. A bounded
  DiffusionGemma reference study measures per-step closures before M7
  planning.
- Stored MTP layers are ordinary groups in v0 artifacts. Companion drafters
  and multi-component pipelines need manifest references to another
  artifact by ID, with shared resources counted once. That format item stays
  open until before M7 (artifact-format.md).
- Retention identity for a composed context covers every component and plan
  that the state depends on. Working state that a program keeps across its
  own completed boundaries (a canvas, a drafter's state, drafted positions,
  rollback snapshots) is charged to the request's `R(G)` allowance under
  D-050 and discarded at retirement. It never becomes a D-055 entry unless
  an adapter declares and validates it.
- M7's numerical gates compare the speculative verify path's teacher-forced
  logits with plain decoding within declared bounds, reporting top-1
  agreement. Exact matching accepts what the verify pass predicts, so greedy
  output equals plain decoding only when the verify and decode plans are
  numerically identical; free-running divergence is reported with its first
  position (RE-008). Diffusion is compared step by step under a fixed seed.
  Performance comparisons already state whether speculation is on, in both
  views (architecture.md).

**Reopen if.**

- Expressing these shapes in M2's contract would cost the autoregressive
  path its D-052 or D-036 performance gates.
- M7 finds that a shape needs a special case in the resource core.

## D-067: Chat templates are rendered by native family renderers first, and otherwise by a bounded, sandboxed Jinja-subset interpreter of the checkpoint's own template  (2026-09-23, status: accepted; amended by the owner on 2026-10-02 (below), which replaces "template code from a checkpoint never runs in a llmpalooza process" and "no generic fallback"; specializes D-009's untrusted-checkpoint rule and D-043's rendering contract; its step and work bounds became cancellation points and its output, string and live bounds follow the model's context and memory under D-102, 2026-10-03, tokenizer.md; the probe pool keeps its fixed basis)

**Amendment (owner, 2026-10-02).** Any model, quantization or repack a
user brings gets chat routes when its template can be rendered exactly:

- **Native family renderers first.** A native renderer serves a template
  when its SHA-256 is one the renderer's golden fixtures pin (as before),
  or when it is *probe-equivalent*: the interpreter renders the
  template's own text on the family's probe corpus (23 conversations, and
  six more where a family's template variants part, Gemma 4's, ×
  thinking unset/on/off × each reasoning effort the renderer accepts × `preserve_thinking` off; tools, tool calls and
  results, reasoning, empty and missing content, Unicode, whitespace,
  every role order) and the native renderer's text equals it on every
  probe, or both refuse it (the template raises; the renderer returns
  `kInvalid`). A probe the
  native renderer does not implement (`kUnsupported`) is no evidence
  either way; at least 30 equal renderings are required. Renderers are
  per family with variant options (Qwen3.8's covers the checkpoint's
  template and Unsloth's GGUF variant); a variant without fixtures of its
  own has no pinned hash and is chosen only by probe. Equivalence is
  evidence on the probe corpus, not a proof for every conversation. A
  request the chosen native renderer does not implement (`kUnsupported`)
  renders through the interpreter, from the template's own text, with
  the native renderer's stop tokens; a native rendering is bounded as
  the interpreter's output is.
- **Otherwise the template itself, interpreted.** A bounded, sandboxed
  interpreter (`src/chat/jinja*`) renders the subset of Jinja2 that chat
  templates use, with Hugging Face transformers' semantics
  (`apply_chat_template`: Jinja2's immutable sandbox, `trim_blocks`,
  `lstrip_blocks`, loop controls, transformers' `tojson`,
  `raise_exception`, `strftime_now` with the runtime's local time, its
  `{% generation %}` tag) and llama.cpp's `from_json` filter. It is owned
  code written from Jinja2's documentation and observed behaviour; no
  engine's code is incorporated.
- **What the template may do.** Only the fixed filters, tests, Python
  string/list/mapping methods and globals that docs/tokenizer.md lists;
  lists and mappings are immutable, a `namespace` is the only mutable
  object. No file, network, environment, process, import, include,
  inheritance or call-block access exists to refuse. A construct, filter,
  test or method outside the subset refuses the template when it parses
  (the model then has no chat routes, as before) or the request when it
  runs; nothing else is approximated. The subset is knowingly narrower
  than Jinja2 in a few corners no corpus template meets, where it renders
  differently instead (docs/tokenizer.md lists them: generators printed,
  attributes of numbers). Case mapping is Python's in full (amended
  2026-10-02; it was ASCII-only).
- **Bounds** (`chat::jinja::Limits`, each reached as an error, never a
  truncated rendering): template 1 MiB; 262,144 syntax nodes; tree and
  block nesting 256; evaluator recursion 512; macro nesting 32; list and
  mapping nesting 64; 50,000,000 evaluation steps; 2 GiB of bytes built
  or scanned (every operation charges at least what it costs in time: a
  comparison, search, text or JSON of a value that holds one string many
  times for every byte it touches, a search by name for every entry it
  passes and byte it compares, a scan that builds nothing as scanned);
  256 MiB held by values at once (and by a loop's copy of what it
  iterates); 64 MiB per string; 32 MiB of output; ranges of 100,000
  (Jinja2's sandbox); 64-bit integers. Substring searches are linear in
  their text and needle; the scan for the control tokens a rendering
  places is charged to its work. Serving renders twice when it adds a
  generation prompt, to find its boundary, each rendering under these
  bounds, so a request costs at most two renderings. Probes run under
  500,000 steps and 16 MiB of work each, and all of one registration's
  probes within one rendering's bounds. On spark's GB10 CPU a hostile
  template is refused within about 6 s (the 2026-10-02 reviews measured
  a 50,000,000-step loop at about 4.1 s, 2 GiB of the slowest work at
  3.3 to 4.4 s, and both bounds spent at about 5.7 to 6.1 s); a 1 MiB,
  3,000-message conversation renders through each of 29 real templates
  within 1.2 s.
- **Control tokens.** Every rendered byte carries its provenance: the
  template's literals and the BOS/EOS texts the runtime supplies are the
  template's; message content, tools, roles and options from the client
  are not, through every string operation (concatenation, slicing,
  strip, replace, join, `tojson`, case mapping) and where a filter takes
  them as formatting (`tojson`'s indent and separators, `indent`'s
  width). Numbers and booleans the template computes count as its own,
  even from client values (a length, a comparison). Only the vocabulary's
  control tokens wholly inside the template's own text are marked; a
  control-token text in a message stays text, as with native renderers.
- **Turn reuse.** An interpreted rendering reports the generation
  prompt's start (where the rendering without it is a prefix of the one
  with it, at a control token) and no prefix or message boundaries; reuse
  stays token-exact. Stop tokens are the control token the template
  places after an assistant message, plus the tokenizer's EOS.
- **Refused as before:** request-supplied templates; a template neither a
  native renderer nor the interpreter accepts.

The chat request and response formats are unchanged; models whose
templates were refused at registration now register and serve. That is
an addition within the unreleased 0.x product, so neither the product
version nor `llmp-inference-version` changes (D-062); the CHANGELOG
records it. Evidence: the interpreter equals transformers 5.12.1 (Jinja2
3.1.6) byte for byte on 133 snippets and on 29 real templates × 19
conversations (and, in the review, × 200 random ones), and reproduces
every fixture case of the three pinned templates
([corpus](experiments/chat-template-corpus/README.md)).

**Original decision (2026-09-23), as amended above.** Owner's answer on
2026-09-23, asked while drafting architecture.md:

- **One native renderer per supported template.** Each supported chat
  template has a native C++ renderer. The runtime selects it by the SHA-256
  of the template's exact UTF-8 bytes as recorded in the prepared artifact's
  metadata. The template text is only identification data. No llmpalooza
  runtime, job or shipped tool parses or evaluates it as a program, and
  llmpalooza ships no Jinja or other template interpreter. The only evaluation
  is the offline fixture generation below, in developer-run build/test
  tooling on the pinned template.
- **Request-supplied templates** (vLLM's `chat_template`, Ollama's
  `template`) are rejected as unsupported.
- **What a renderer produces.** It turns the protocol-neutral request (roles,
  content blocks, tools, tool calls and results, reasoning blocks where
  supported, the generation-prompt flag and any documented template
  options) into token IDs. It also reports the segment boundaries that
  other policies need: the end of the leading system, developer and
  tool-definition segment that D-055 uses for shared prefixes; the end of
  each content block or tool definition inside that segment that carries a
  client cache breakpoint; message boundaries; and where the generation
  prompt starts. It is paired with that model family's output parser for
  tool calls and reasoning.
- **Exactness.** Golden fixtures pin each supported hash. They are produced
  offline from synthetic conversations by a pinned reference renderer, which
  is build/test tooling under D-010 and D-017 and never shipped. The native
  renderer's text and token IDs must equal the fixture's. One renderer may
  serve several hashes only when every hash passes its own fixtures.
- **Unknown templates.** A model whose template hash has no renderer can
  still be installed, but the chat routes (Chat Completions, Responses,
  Messages and Ollama chat) reject it as unsupported. Routes that take raw
  text or token IDs stay available where otherwise supported (D-044). There
  is no generic fallback template and no substitution of another template,
  such as a base checkpoint's (first-slice.md).

**Context.** Checkpoint chat templates are Jinja programs, and checkpoints
are untrusted input (D-009). first-slice.md already required an owned
renderer for the pinned Qwen template instead of upstream's Jinja, parser and
vendor closure. Two options were offered: native per-template renderers
(recommended), or a bounded, sandboxed Jinja-subset interpreter that renders
the checkpoint's own template. The interpreter would add new models faster,
but it is a large parser and interpreter for untrusted programs on the heavy
review path, and each model would still need rendering and tool-call
validation. Support is already earned per checkpoint (vision.md),
and a native renderer can report the segment boundaries D-055 needs
directly.

**Consequences.**

- M3 builds and validates renderers for both fixture templates, which have
  different recorded hashes: the FP16 GGUF's embedded template (SHA-256
  `d5495a1e…`, [first-slice results](experiments/first-slice/results.json))
  and the EXL3 fixtures' shared template (`cd8e9439…`,
  [EXL3 reference runtime](experiments/exl3-reference/runtime.json)).
  Their fixtures decide whether one renderer can serve both.
- Every new model family costs a renderer, a parser and fixtures. The
  support matrix records the supported template hashes.
- Template options, such as a thinking toggle, are explicit renderer
  parameters, validated like other request fields.
- Token counting and prompt preview use the same renderer and tokenizer as
  inference (D-043).
- Tokenizer, template and renderer changes produce retention misses, never
  incompatible hits (D-055).

**Reopen if.**

- Writing renderers becomes the bottleneck for adding supported models.
- A named client needs a model whose template cannot be rendered natively
  at reasonable cost.
- A vetted, bounded template engine would cost less to review than the
  renderers it replaces.

## D-066: llmpalooza code builds without exceptions; errors are explicit values  (2026-09-23, status: accepted; settles D-010's deferred exception policy; applied with D-059's warning set in M1)

**Decision.** Owner's answer on 2026-09-23, asked while drafting
architecture.md:

- **No exceptions in llmpalooza code.** Every profile builds llmpalooza-owned C++,
  and the host side of its CUDA translation units, with `-fno-exceptions`.
  That includes the tests of that code. Owned code contains no `throw` or
  `try`.
- **Errors are values.** A fallible operation returns
  `std::expected<T, Error>`, or a status-only equivalent, and is
  `[[nodiscard]]`. `Error` is a small value type: a category the caller can
  act on, a code, and bounded static context. Creating or propagating one
  needs no heap allocation, so error paths still work at full occupancy. An
  `Error` never carries prompt text, token IDs or KV contents (D-014).
- **Fatal is reserved for bugs.** A violated internal invariant, or failed
  C++ heap allocation, ends the process through one fatal path that records
  a bounded diagnostic. A new-handler and a terminate handler route failed
  allocation and any stray throw to that path. Untrusted input, provider
  errors, I/O errors and capacity conflicts are never fatal; they return
  errors. D-053 already requires kernel implementations to return errors
  instead of exiting.
- **Third-party code.** Prefer libraries with a no-exception mode. A library
  that reports errors only by throwing may be called only from an adapter
  translation unit compiled with exceptions. The adapter catches everything
  at its boundary and returns an `Error`, so no exception ever reaches a
  llmpalooza frame. The linker keeps one copy of each inline function or
  template instantiation, and a copy compiled without exceptions has no
  cleanups for one: unwinding through it skips destructors, and under
  Clang it is undefined. So no inline function or template instantiation that
  an exception can pass through is shared between an adapter and
  `-fno-exceptions` code, and only trivially destructible types cross the
  adapter's boundary. The adapter is a reviewed build input.
- **Standard library.** Use the forms that report expected failures without
  throwing: `std::from_chars` rather than `std::stoi`, and compile-time-checked
  format strings. Under `-fno-exceptions`, libstdc++ paths that would throw
  (allocation, `at()`, `value()` on an empty `std::expected`) terminate the
  process, so reaching one is a bug.

**Context.** D-010 and ideation §14 deferred the exception policy to a
deliberate M1 choice. Two options were offered: no exceptions (recommended),
or exceptions enabled but thrown only for fatal errors and caught where each
service loop starts. The reasons for the first:

- D-048's completion ownership: a destructor that unwinding runs must not
  assume that submitted GPU, I/O or network work has finished. Explicit
  results keep every exit path visible in review and in deterministic tests.
- Error paths must not allocate at full occupancy (D-050).
- The reused kernel sources are expected not to throw: GGML's core is C,
  and the adapted ExLlamaV3 kernels are CUDA behind owned launchers. GGML's
  CUDA launchers are C++, so M2 checks them for throws at the pinned
  revision.
- The cost is asymmetric: relaxing the rule later breaks nothing, while
  imposing it later means auditing every `throw` and `catch`.

**Consequences.**

- M1 applies the flag at the repository root, alongside D-059's warnings.
  It checks that the pinned toolchain, GoogleTest 1.18.0 and gMock,
  sanitizers and NVCC host compilation build and pass under it. D-059's
  smoke ran with exceptions enabled, so this is not yet shown.
- Dependency selection in M1 and M3 (configuration, JSON, HTTP and TLS
  libraries among them) prefers no-exception APIs. A library that can only
  throw needs an adapter, or it is rejected.
- Tests cover each error category's path, and use death tests for the fatal
  path.
- The error categories and how they map to D-045/D-048/D-050 outcomes are in
  [architecture.md](architecture.md#errors-faults-startup-and-shutdown).

**Reopen if.**

- A required dependency cannot be adapted at acceptable cost.
- Measured hot-path cost of explicit results exceeds what exceptions would
  cost.
- A later decision requires unwinding across llmpalooza frames.

## D-065: Front-door TLS from certificate files that external tools keep current (certbot with Cloudflare DNS, Tailscale), with a built-in CA as fallback  (2026-09-23, status: accepted; implements D-014's and D-045's "transport protection"; separate from D-038's cluster mTLS)

**Decision.** The owner asked on 2026-09-23 for Let's Encrypt with DNS-based
validation through a Cloudflare zone token, user-supplied certificates,
Tailscale, and a built-in CA as a last-resort fallback. The owner then asked
to use certbot on the Sparks rather than building ACME into llmpalooza. Llmpalooza
therefore contains no ACME, Cloudflare or Tailscale client. The runtime
serves TLS from certificate files that the owner's tools keep current, and
falls back to its own CA. This applies to any non-loopback front-door or
management binding.

- **Per-name assignment.** Each served DNS name maps to exactly one
  certificate file set, or to the local CA. Two assignments for one name is
  a configuration error. TLS SNI selects the certificate. Config sketch
  (spellings fixed with the M3 schema): `[[tls.certificate]]` entries with
  `names` and either one combined PEM path or cert and key paths, plus
  `tls.local_ca`.
- **Certificate files.** The runtime reads them under D-063's credential
  rules. A file must be a regular file, not a link, that only root or the
  runtime's user could replace, and a key must not be readable by other
  users. Files live by default under `/etc/llmp/tls/` (`root:llmp`,
  0750; files 0640), so only root writes there. The runtime re-reads them
  on change, including replacement by rename. It swaps in a new pair for
  new connections only after checking that the key matches the
  certificate; a mismatched, unreadable or expired pair leaves the current
  one in place. A combined PEM (key plus full chain), written with a
  temporary file and a rename, replaces the pair atomically. The runtime
  warns ahead of expiry for every source, since maximum lifetimes are
  shrinking under CA/Browser Forum ballot SC-081: 200 days from 2026-03-15,
  100 from 2027-03-15 and 47 from 2029-03-15.
- **Let's Encrypt through certbot.** The owner runs certbot on each node as
  root: the snap (5.8.0 on 2026-09-23) with its `certbot-dns-cloudflare`
  plugin, a credentials file (0600) holding a `Zone:DNS:Edit` token scoped
  to the zone, and `-d <name>`.
  - certbot owns the ACME account, DNS-01 validation, profiles
    (`--preferred-profile`) and scheduled renewal (the snap's
    `snap.certbot.renew.timer`). Renewal uses ARI (RFC 9773), which
    exempts it from rate limits, falling back to a third of the lifetime
    remaining.
  - Llmpalooza ships `/usr/libexec/llmp/certbot-deploy-hook`, given to
    certbot as that lineage's `--deploy-hook` (at issuance or through
    `certbot reconfigure`; certbot stores it in the lineage's renewal
    configuration). After each issue or renewal, the hook writes
    `$RENEWED_LINEAGE`'s key and full chain as one combined PEM,
    `certbot-<lineage>.pem`, into `/etc/llmp/tls/`, atomically, as
    `root:llmp` 0640. It accepts only a lineage directly under certbot's
    `live/` directory, and the prefix keeps it off the other sources'
    files.
  - The hook is needed because certbot's `live/` files are symlinks into
    root-only `archive/`, and the runtime refuses links.
  - The Cloudflare token stays in certbot's configuration and never
    reaches llmpalooza.
  - DNS A/AAAA records for the names are the owner's to set, DNS-only
    (`proxied: false`) for LAN or tailnet addresses. Llmpalooza manages no DNS
    records.
- **Tailscale.** Llmpalooza ships a systemd timer and service. The timer runs
  `tailscale cert` as root for the node's `ts.net` name about twice a day,
  without `--min-validity`, and writes the result as a combined PEM,
  `tailscale-<name>.pem`, into `/etc/llmp/tls/`, the same way.
  `tailscaled` renews a fetched name only when asked: such a call starts a
  background renewal once ARI or two-thirds of the lifetime says so and
  returns the current certificate, so the next run picks up the new one.
  `--min-validity` would instead renew synchronously whenever less than
  that remains, bypassing ARI, and re-issue on every run if set near the
  lifetime. `tailscaled`'s own refresh loop covers only Serve/Funnel
  names, hence the timer. The owner enables HTTPS certificates for the
  tailnet and enables the timer. No `TS_PERMIT_CERT_UID` or `--operator`
  grant is needed.
- **`local_ca` (on by default; created only when a non-loopback binding
  needs it).** The runtime creates a node-local CA and keeps its key in the
  `state` role (0700). The CA covers every name and address with no
  assigned file set, and serves a name whose assigned certificate has
  lapsed or was not valid at startup, reporting that loudly.
  - Its certificate is name-constrained (critical, RFC 5280) to the node's
    configured names and addresses. RFC 5280 leaves a name type with no
    permitted entry unconstrained. So when there is no permitted DNS name
    or no permitted address, the CA excludes a zero-length DNS name or the
    whole IPv4 and IPv6 ranges.
  - Changing the covered names or addresses re-issues the CA certificate,
    and clients must import it again.
  - Every leaf lists all its names in the SAN, never only in the CN.
  - `llmp` exports the CA certificate. Clients trust it through
    `NODE_EXTRA_CA_CERTS` (Claude Code; or its OS-store mode),
    `SSL_CERT_FILE` or `CODEX_CA_CERTIFICATE` (Codex), `--cacert` (curl),
    or the system store.
  - With `local_ca` off, a name that has no valid certificate fails its TLS
    handshakes and is reported. Startup and other names are unaffected.
- **Failure isolation.** A failing certbot, Cloudflare, Let's Encrypt or
  `tailscaled` never touches the runtime. It only stops the files from
  being refreshed. The current certificate serves until it lapses, and then
  the local CA takes over for that name.

**Context.** D-014 and D-045 required credentials and "transport protection"
for any non-loopback binding without saying how. The owner's clients run on
the workstation and reach a Spark over the network. A first draft built a
minimal RFC 8555 client and Cloudflare/Tailscale API clients into a llmpalooza
certificate job. The research had found no permissively licensed C++ ACME
library with ES256, ARI and profiles (acme-lw, MIT, lacks all three), so
that client would have been llmpalooza's own heavy-path parser of external
input. certbot (Apache-2.0) already provides it. Facts checked on
2026-09-23:

- **certbot versions:** on `spark`, Ubuntu's apt certbot is 2.9.0 and
  `python3-certbot-dns-cloudflare` is 2.0.0. Both predate profiles (4.0.0,
  2025-04-07) and ARI (4.1.0, 2025-06-10), so the snap is the supported
  install. The snap is 5.8.0 (2026-09-01) for both certbot and the plugin.
- **certbot behaviour:** the plugin needs only `Zone:DNS:Edit` for the
  zones concerned and warns about credentials files readable by others.
  Deploy hooks run once per issued or renewed certificate with
  `$RENEWED_LINEAGE` set. Private keys default to 0600 root.
- **Let's Encrypt profiles:** `classic` 90 days, falling to 64 days in
  February 2027 and 45 in February 2028; `tlsserver` 45 days.
- **Let's Encrypt limits:** 5 certificates per identical name set per 7
  days, and ARI renewals are exempt. OCSP ended on 2025-08-06.
- **Challenges:** DNS-01 never checks A records, so names that point at
  private addresses can be issued. DNS-PERSIST-01 is not yet deployed
  (staff post, 2026-06-25).
- **Cloudflare:** proxying does not work for private addresses or port 8114.
- **Tailscale:** `tailscaled` renews a name only when `tailscale cert`
  asks: asynchronously at the ARI or two-thirds point without
  `--min-validity`, synchronously when less than the given validity
  remains with it (`feature/acme/cert.go`). Its hourly refresh loop covers
  only Serve/Funnel names (`feature/acme/refresh.go`). Tailscale
  certificates are recorded in Certificate Transparency logs.
- **certbot renewal configuration:** the snap is classic-confined and runs
  `certbot renew` from `snap.certbot.renew.timer`. A `--deploy-hook` is
  stored per lineage, and a later `certonly` for that lineage rewrites the
  stored options, dropping a hook it does not repeat
  (`storage.py`/`renewal.py`).
- **Client trust:** Claude Code documents `NODE_EXTRA_CA_CERTS` and the OS
  store; Codex reads `CODEX_CA_CERTIFICATE`/`SSL_CERT_FILE` on top of the
  native roots.
- **OpenSSL:** 3.5 is supported to 2030-04-08 (Apache-2.0). Ubuntu 24.04
  ships a Canonical-patched 3.0.13.

**Consequences.**
- **Dependencies.** The only new library is the TLS library for serving and
  for the local CA (OpenSSL 3.5 LTS is the candidate), a D-017/D-057 choice
  audited with the M3 endpoint work. No HTTP client or ACME code enters
  llmpalooza. certbot and Tailscale are optional host tools the owner installs,
  under their own licenses (D-017's tool category). Llmpalooza ships only the
  hook, the timer and documentation. The deploy hook and timer script run
  as root, so they are small, touch only `/etc/llmp/tls/`, and are
  reviewed on the heavy path. Their units are sandboxed so they can write
  only to `/etc/llmp/tls/`.
- **Delivery.** M3's endpoint ships certificate files, the local CA, reload
  and the certbot hook. The ladder rewrite places the Tailscale timer. Until
  then, an SSH tunnel to the loopback front door works.
- **Known limits, reported by `doctor` or the docs:**
  - Every Let's Encrypt and Tailscale name lands in public Certificate
    Transparency logs.
  - Router or resolver DNS-rebinding protection (for example dnsmasq's
    `--stop-dns-rebind`, which may also drop 100.64/10) can hide the public
    A record of a LAN or tailnet name. The fix is a local resolver override
    or MagicDNS.
  - If the zone is DNSSEC-signed, its signatures must validate: CAs have
    had to validate DNSSEC where present since 2026-03-15. An unsigned zone
    is fine.
  - A DNS Write token can change every record in its zone. Scope it to one
    zone, preferably a dedicated zone containing the served names. The
    selected `certbot-dns-cloudflare` plugin does not follow
    `_acme-challenge` CNAME delegation: it selects the zone from the
    original certificate domain, so a token scoped only to a delegated
    target zone cannot issue or renew its certificate
    ([plugin source](https://github.com/certbot/certbot/blob/v5.8.0/certbot-dns-cloudflare/src/certbot_dns_cloudflare/_internal/dns_cloudflare.py#L123-L134)).
  - Certificates expire if certbot's scheduled renewal or the Tailscale
    timer stops running, or if re-issuing a lineage with `certbot certonly`
    without `--deploy-hook` drops the stored hook (`certbot reconfigure`
    restores it). The runtime's expiry warning and `doctor` report it.
- **Cursor.** Cursor routes requests through its own servers, so it needs a
  publicly reachable endpoint. No source here provides one. Public exposure
  (Tailscale Funnel's ports 443/8443/10000, port forwarding) is a separate,
  deferred choice.
- **Hardening.** From 2027-03-15 CAs must process CAA `accounturi` (ballot
  SC-098v2), so a CAA record may pin issuance to certbot's account. The docs
  recommend it; llmpalooza does not require it.
- **Scope.** D-038's cluster mTLS keeps its own CA and is unchanged.

**Reopen if.** The owner wants llmpalooza to manage DNS records or certificates
itself (for example, dynamic addresses); certbot's snap stops being
maintained for arm64; DNS-PERSIST-01 ships and certbot supports it
(removing the standing DNS Write token); or Tailscale starts renewing
fetched certificates on its own.

## D-064: Local management is anonymous on loopback behind browser guards; llmpalooza is a service, not a library  (2026-09-23, status: accepted; specializes D-014 and D-045; public surfaces as listed in D-062; its "nothing builds a shared library" amended by D-136 for the media module)

**Decision.** Owner's answers on 2026-09-23, before the architecture draft:

- **Local management authority.** Any local process may call the management
  API on its loopback listener (default `127.0.0.1:8115`, D-063) without a
  credential. This is the same "box access is the gate" stance D-063 takes
  for its shared directories. A web page in a local browser is an off-box
  attacker, so the listener rejects browser-originated requests:
  - The `Host` header must name a loopback address, `localhost` or a
    configured name (the DNS-rebinding guard D-045 already applies to the
    front door).
  - A request carrying an `Origin` header (including `null`), or
    `Sec-Fetch-Site` other than `none`/`same-origin`, is rejected. The CLI
    and other non-browser clients send neither. The listener sends no CORS
    headers and answers no preflight.
  - Mutating operations never use `GET`, and they require
    `Content-Type: application/json` even without a body, which a browser
    cannot send cross-origin without a preflight.

  The guards apply to every request, including WebSocket upgrades and SSE
  streams, and a rejected request does no work.

  The future dashboard (a separate process, D-005) calls the management API
  from its own server side and never from the browser, so it must apply
  these guards, or its own authentication with CSRF protection, to its
  browser-facing routes. A non-loopback management binding still requires
  credentials and transport protection (D-014), and inference credentials
  never carry management authority (D-045).
- **Service, not library.** Llmpalooza's public surfaces are those D-062
  versions: the HTTP APIs, CLI, configuration, artifact format and cluster
  protocol. The native C++ API
  ([architecture.md](architecture.md#conceptual-native-api-20-confirmed-2026-09-21-as-the-starting-shape-a-sketch-not-compilable))
  is internal and may change without a version bump. No public headers,
  C ABI or stable linkable library ships. This matches D-028's rejection of
  a runtime plugin ABI.

**Context.** D-014 and D-045 made management local-only by default but did
not say who may call it locally. The second review round (2026-09-23)
flagged how the CLI reaches the runtime and with whose authority as open.
Offered: anonymous access with browser guards (recommended), or a token file
readable by the `llmp` group. The owner chose the first. On the library
question, the owner chose service-only over also shipping public headers.

**Consequences.** The CLI talks to the loopback management listener over
HTTP like any other local client. Tests cover the browser guards
(rebinding `Host`, cross-origin and `null` `Origin`, `Sec-Fetch-Site`,
form-encoded, bodiless and `GET` mutations, cross-origin upgrades) and that
the CLI passes them. Any local user or service can remove models, change
residency policy or capture traces. That includes prompt-derived captures,
such as per-token routing and expert choices. The owner confirmed on
2026-09-23 that these need no further gate, which makes D-014's
"deliberately enabled" detailed capture an explicit management request.
Captures still never contain prompt text or KV contents unless a later
decision adds such a capture. All of this is accepted on single-owner
nodes (vision.md's multi-tenant non-goal), not an isolation claim. Internal
headers carry no compatibility promise, and the CHANGELOG records no
internal API changes.

**Reopen if.** Nodes gain untrusted local users or services (use a token
file or a Unix socket with group permissions), a browser-hosted dashboard
must call the API directly, or an embedding customer needs a supported
library.

## D-063: Installed layout: a TOML node document with drop-ins in `/etc/llmp`, `/var/lib/llmp` data roles, a `llmp` system user and one systemd unit  (2026-09-23, status: accepted; implements D-027's layout consequences and D-054's role paths; configuration is a D-016 public surface; M7 packaging items moved to M8 in the 2026-09-23 milestone ladder, plan.md, and M8 is M10 under D-087; the runtime's owner, mode and link refusals of its configuration files and roles, and the jobs' link and hard-link rules for sources, relaxed by D-073's amendment of 2026-10-09)

**Decision.** Owner's answers on 2026-09-23 chose TOML configuration and
`/var/lib/llmp` as the default data directory. The packaged layout is
recorded in [architecture.md](architecture.md#installed-layout) and consists of:

- **Package and executables.** One core package, `llmp`, arm64 first
  (D-027). The user-facing CLI is `/usr/bin/llmp`. The node runtime process
  (D-005) and the separate job processes (import, install, archive; D-054)
  live under `/usr/libexec/llmp/`. systemd starts the runtime; users do not
  run it directly. Optional modules are separate packages (D-017, D-027).
- **Service identity.** A `llmp` system user and group, declared through
  `sysusers.d`, with no login shell and home at the data directory. Only this
  user writes the installed store, spill and state (D-054, D-055). On `spark`
  the GPU (`/dev/nvidia*`) and RDMA verbs/CM (`/dev/infiniband/uverbs*`,
  `rdma_cm`) device nodes are mode 0666, so the user needs no supplementary
  groups there; `umad*` stays root-only and is not needed.
- **One unit.** `llmp.service` runs the node runtime as `llmp` with
  readiness notification. `ConfigurationDirectory`, `StateDirectory` (mode
  0755) and `RuntimeDirectory` are all named `llmp`, and the locked-memory
  limit is raised for RDMA registration. Logs go to the journal; there are no
  log files, and D-014's content rules apply to the journal. Stop means drain
  (D-027). M1 selects and validates the sandboxing directives together with
  GPU and RDMA device access.
- **Configuration.** The node's configuration is one logical document:
  `/etc/llmp/llmp.toml` plus the fragments in `/etc/llmp/llmp.d/`. The
  owner asked on 2026-09-23 for includes, to keep it clean. It is
  cluster-design.md's node-local document (D-038/D-039), extended with
  `[storage]` and the other node keys, in UTF-8 TOML 1.0.0 (1.1.0 is current,
  but the candidate parser implements 1.0.0) with a top-level integer
  `schema_version` in every file, which must agree. The loader reads the main
  file, then every regular `*.toml` file in the drop-in directory in bytewise
  lexical order. It skips other names (dotfiles, `.dpkg-old`) and does not
  recurse. Tables merge across files, but a key other than `schema_version`
  set in more than one file is fatal, like a duplicate key within one file. A
  key is a full dotted path to a value; an inline table or array is one value,
  owned whole by one file. There is no silent override, and each key has one
  owning file: setup tooling writes its own fragment (cluster enrollment
  writes `cluster_file`, `node_id`, `[credentials]` and `[control]`), and the
  admin owns the rest. There are no include directives, environment expansion,
  secret interpolation or hooks, and cluster-design's size limit applies to
  the merged document. Unknown keys and versions, invalid types and ranges are
  fatal at startup, so a typo never silently becomes a default. The runtime
  refuses a configuration file or fragment that is a link or not a regular
  file, or that users other than root and the runtime's user could replace,
  and a drop-in directory those users could add files to. A standalone node
  omits the cluster keys (`cluster_file`, `node_id`, `[credentials]`,
  `[control]`); a member adds them. `/etc/llmp/cluster.toml` stays a single,
  byte-identical shared membership document, since its digest is the
  membership identity. At the default path the main file is optional
  (owner confirmed 2026-09-23), since enrollment may write only its
  fragment: fragments alone form the document, and neither means built-in
  defaults (standalone, loopback-only; D-014, D-045). Deleting the main file
  therefore does not reset a node; resetting removes the fragments too. A
  missing `--config` file is fatal. A node whose `state` role holds
  enrollment or epoch records refuses to start standalone, from an absent
  configuration or one without cluster keys, so a lost file never silently
  drops a member to loopback.

  The configuration can relocate `state`, so losing the configuration would
  also lose track of those records. Enrollment therefore also writes an
  **enrollment anchor** at a fixed path, `/var/lib/llmp/enrollment`. The
  unit creates that directory whatever the configuration says. The anchor
  records the node ID, the cluster ID, the resolved `state` path and a
  random enrollment ID that enrollment also records in `state`. Device
  numbers are not recorded, since they can change across reboots. The
  anchor holds no secrets, carries D-062's internal record version, and is
  written atomically, owned by the runtime's user and subject to the
  write-or-replace check. No storage role may equal, contain or lie inside
  the anchor's path. The packaged runtime always reads the anchor before
  anything else. If it exists, the resolved configuration must be a member
  with the same node and cluster IDs and the same `state` path, whose
  records hold the same enrollment ID. Otherwise startup refuses and names
  the anchor. Leaving a cluster is an explicit setup step that retires the
  records and removes the anchor (cluster-design.md). Moving `state` is
  also a setup step: it moves the records and rewrites the anchor, since a
  directory moved by hand no longer matches the anchor. Development runs
  pass their configuration explicitly and name their anchor path the same
  way. Losing both the anchor and the configuration while a relocated
  `state` survives is a double failure this does not cover.

  An annotated example ships under
  `/usr/share/doc/llmp/examples/`. The package ships no configuration file
  (main file, fragment or `cluster.toml`), so upgrades never raise conffile
  prompts. Setup tooling writes its files atomically (temporary file, flush,
  rename), so a reader never sees them half-written. Secrets are never
  inline. Configuration references credential files by path, by default under
  `/etc/llmp/credentials/` (mode 0750, `root:llmp`). Here and below, the
  runtime's user is `llmp` when packaged and the invoking user in
  development runs. The runtime refuses a credential path or `cluster_file`
  that is a link or not a regular file, or that users other than root and the
  runtime's user could replace, and a credential file those users could read.
  Neither may lie inside `long_term` (D-054). Executables take `--config
  FILE`, which must end in `.toml` and whose drop-in directory is `FILE` with
  `.toml` replaced by `.d`; the default is `/etc/llmp/llmp.toml`. There is
  no implicit per-user search path, so development runs (mise tasks) pass an
  explicit file and the same validation applies.
- **Storage roles (D-054, D-055).** Keys in `[storage]`:

  | Key | Default | Rule |
  | --- | --- | --- |
  | `data_dir` | `/var/lib/llmp` | Absolute; base for relative role paths; not itself a role; mode 0755 |
  | `installed` | `models` | Installed store, including D-056's `.staging/`; local block filesystem passing D-034's probe; mode 0755 |
  | `spill` | `spill` | Mode 0700 with marker (D-055); passes D-034's probe |
  | `state` | `state` | Durable runtime records (D-038 conductor epochs and epoch floors, job and install generations); mode 0700, local |
  | `checkpoints` | `checkpoints` | Node-local by default; the user may point it into a long-term store; mode 1777 when created |
  | `long_term` | unset | Optional absolute path (NAS, USB); only job processes touch it |
  | `archive` | unset; `archive` under `long_term` when that is set | Requires `long_term` and lies inside it (D-054); relative values resolve against `long_term` |

  Relative role paths resolve against `data_dir`, except `archive`. Paths are
  compared after canonical resolution (links in existing components followed)
  and, where they exist, by device and inode, so a link cannot alias one role
  into another and a bind mount cannot make two roles one directory. After
  resolution no two role paths may be equal or nested (D-054); `data_dir` and
  `long_term` are roots, not roles. `long_term` must not equal, contain or lie
  inside `installed`, `spill` or `state`, which are the only roles the runtime
  opens; it never opens `long_term`, `archive` or `checkpoints`. The runtime
  resolves only its own three roles and compares the others' text against them
  without filesystem access, so a hung mount cannot stall startup (D-054);
  each job repeats the full resolved check before touching them. A network
  mount aliased into a runtime role, which text comparison misses, still fails
  that role's local-filesystem check. The runtime refuses an `installed`,
  `spill` or `state` path that users other than root and the runtime's user
  could write or, through a writable ancestor or link, replace, since
  installed integrity rests on local permissions (D-054). Setting `long_term`
  never moves checkpoints implicitly. The runtime probes the resolved
  `installed` and `spill` paths at startup (D-054, D-055).

  **Directory creation and modes** (owner's answer on 2026-09-23: box access
  is the gate, split by role). The process that uses a role creates it when
  missing, including missing parents it is allowed to create, owned by the
  runtime's user: the runtime creates `installed`, `spill` and `state`, and
  jobs create `checkpoints` and `archive`. The package also creates the
  default `checkpoints` from `tmpfiles.d`, so users can use it before any job
  has run. It does so even when `checkpoints` or `data_dir` is relocated,
  leaving an empty, unused directory at the default path; the owner accepted
  that on 2026-09-23. Its `d` lines declare `/var/lib/llmp` (`llmp`, 0755, as the
  unit does, so the unit's first start never re-owns the tree recursively) and
  `checkpoints` (`llmp`, 1777, with `:`-prefixed mode and owner, which apply
  only on creation). Neither sets an age, so tmpfiles never cleans them
  ([tmpfiles.d(5)](https://www.freedesktop.org/software/systemd/man/255/tmpfiles.d.html),
  [systemd.exec(5)](https://www.freedesktop.org/software/systemd/man/255/systemd.exec.html),
  systemd 255, checked 2026-09-23). D-056's `.staging` directory is 0700, so
  staged bytes and job lock files stay private and no other user can hold a
  job's lock. Jobs create artifact directories 0755 and files 0644 explicitly,
  not from the umask, so the publishing rename exposes them readable. Everyone
  on the box can read `data_dir` and `installed` (0755), but only the
  runtime's user writes them. The page-in path does not re-verify hashes
  (D-056), so write permission is what keeps executed weights equal to the
  verified ones (D-054). `checkpoints` is created 1777 (world-writable,
  sticky), so users can drop sources in without sudo. That is safe because the
  checkpoint store is untrusted input wherever it lives. Jobs apply D-054's
  long-term-store rules to it: regular files only, no links followed or
  created, per-writer temporary publication, and verification against
  identities held outside the store. Jobs also reject a source file with more
  than one hard link, so a user cannot use the store to launder a file only
  the service user can read (such as a credential) into a world-readable
  artifact. The owner confirmed on 2026-09-23 that hard-linked sources (for
  example deduplicated copies) and symlinked sources (for example a Hugging
  Face cache `snapshots/` tree) are rejected. Users copy them in or download
  with `--local-dir`, and M3's user docs say so. The capability probe
  (`doctor`) also reports
  `fs.protected_hardlinks` other than 1 (the Ubuntu default; 1 on the
  workstation, `spark` and `spark-b` on 2026-09-23). M3's import design
  confines import sources to the configured stores. Any local user can fill
  the shared filesystem or occupy a predictable entry name. D-054's space
  checks and explicit failures bound the effect, and box access is the
  accepted gate. `spill` (conversation state; D-014, D-055) and `state`
  (fencing records; D-038) stay 0700. Modes on a long-term mount belong to
  that mount (D-054). An existing directory keeps its mode, subject to the
  runtime's write-or-replace check above and D-055's spill check, except that
  the unit re-applies 0755 to `/var/lib/llmp` at every start
  (`StateDirectoryMode`).
- **Other paths.** `/run/llmp/` holds runtime sockets and locks. Package
  documentation (`copyright`, `NOTICE`, changelog and SBOM; D-029) lives in
  `/usr/share/doc/llmp/`.
- **Package dependencies.** Static libstdc++/libgcc/cudart (D-060) leave
  glibc and the driver. The package depends on `libc6` at the version the
  binaries' symbols require (`GLIBC_2.38` for D-060's probe) and on the versioned
  virtual package `libcuda.so.1`, not a named driver package. On `spark`,
  `libnvidia-compute-580` provides `libcuda.so.1 (= 580.178.04-0ubuntu0.24.04.1)`.
  M1 takes the version floor from NVIDIA's minimum driver for the pinned
  CUDA toolkit and tests it on the Sparks' current driver. rdma-core
  libraries join when M4a links them.

**Context.** D-027 and the confirmed features.md rows require an FHS layout,
a non-root service user and a systemd unit settled before M3's endpoint.
D-054 left the role paths, defaults and keys to this task, and D-055 added
the spill directory's rules. `/var/lib/llmp` is the systemd StateDirectory
convention. On `spark` it is on the single 3.7 TB ext4 NVMe root (2.9 TB
free on 2026-09-23), the filesystem D-034's direct-I/O measurements used.
Checked on `spark` on 2026-09-23: device-node modes, the `libcuda.so.1`
provider, systemd 255 and an unlimited memlock limit for the login user.
TOML was chosen over YAML (implicit typing) and JSON (no comments) for
hand-edited configuration. The candidate parser,
[toml++](https://github.com/marzer/tomlplusplus) (MIT, header-only,
TOML 1.0.0; checked 2026-09-23), still needs D-017/D-057 admission in M1.

**Consequences.**
- No configuration format has shipped, so M1 folds `[storage]` and the
  other node keys into the unimplemented v2 node-local schema without a
  version bump and fixes the full key spellings; the first shipped
  `schema_version` of both documents is cluster-design.md's 2. Later changes
  follow D-062.
- **Default listener ports** (owner's choice on 2026-09-23; D-045's two
  listeners): the front door (on a conductor or standalone node; workers
  have none) binds `127.0.0.1:8114` and the management API
  `127.0.0.1:8115`, both overridable. The owner first chose 8000/8001, then
  picked llmpalooza's own ports so the defaults stay clear of other engines. No
  LLM API port standard exists, and the common defaults all belong to
  someone else:
  - 8000 is used by vLLM, TensorRT-LLM's `trtllm-serve`, NVIDIA NIM and
    NVIDIA's DGX Spark playbooks, and Triton takes 8000 and 8001.
  - 8080 is llama.cpp's `llama-server`, llamafile and LocalAI.
  - 11434 is IANA-registered to Ollama, which D-045 keeps llmpalooza off. It is
    the only port clients find without configuration (Codex `--oss`,
    Continue, Open WebUI).

  Claude Code, OpenCode and Cursor always take an explicit URL, so a
  distinct port costs them nothing. In the IANA registry (updated
  2026-09-11), 8114 lies in the unassigned block 8112–8114. 8115 is
  registered to "MTL8000 Matrix" (2002), a dormant legacy assignment. The
  only other use found was a 3-star hobby project's configuration;
  Frigate's documented ports (8971, 5000, 8554, 8555, 1984) do not include
  them. On 2026-09-23 neither port was listening on the workstation,
  `spark` or `spark-b`. The engine defaults were checked the same day
  against current sources and docs: vLLM `cli_args.py`, `trtllm-serve`
  `serve.py`, the NIM architecture docs, llama.cpp `common.h`, Ollama
  `envconfig`, Triton `command_line_parser`, Codex `model-provider-info` and
  NVIDIA `dgx-spark-playbooks`. The cluster control port keeps
  cluster-design's rule: no application-wide default; setup proposes one.
- Relocating a data role outside the unit's writable paths needs a systemd
  unit override if M1's sandboxing makes the filesystem read-only. The capability
  probe (`doctor`) reports that case.
- Packaging mechanics (CPack or debhelper, maintainer scripts, drain on
  upgrade) are M1/M7 implementation choices. Repository hosting and signing
  keys remain M7 (D-027).

**Reopen if.** DGX OS or the target moves off systemd/Debian; the Spark
device-node permissions change so the service user needs groups; a data role
must live on a filesystem the direct-I/O probe rejects; or users need
per-user (non-service) installs.

## D-062: SemVer 0.x product versions, independent public-surface versions and a maintained changelog  (2026-09-23, status: accepted; implements D-016's versioning consequence and D-045's extension naming, moving individual names from M1 to M3, which is M5 under D-087; pre-release migration and compatibility requirements superseded by D-121, 2026-10-17)

**Pre-release scope (D-121).** Until the first version ships, migration and
backward compatibility are not requirements, including durable records and
public interfaces. Version identification, validation and changelog rules
remain in force; regenerate or re-import development artifacts as needed.

**Decision.** Owner's answer on 2026-09-23:

- **Product version.** [SemVer 2.0.0](https://semver.org/spec/v2.0.0.html),
  held in the top-level CMake `project(VERSION)` as the *next* release. The
  project stays at 0.x, where a MINOR bump may break things, until the owner
  declares 1.0 on D-018's compatibility evidence. Pre-1.0, MINOR covers
  breaking changes and notable features, and PATCH covers fixes. A
  public-surface version bump implies at least a MINOR bump.
- **Builds and packages.** Releases are owner-created, signed annotated tags
  `vX.Y.Z`; agents never tag (D-016). Any build but a clean checkout of a
  release tag reports `X.Y.Z-dev.N+g<sha>` (N commits since the last tag;
  `+g<sha>.dirty` when the tree is modified). The first commit after a
  release tag raises `project(VERSION)`; for N > 0, version derivation fails
  unless it is above the last tag, so a later dev build never sorts below a
  release. The Debian upstream version maps `-` to `~` so dev builds
  sort before their release: `X.Y.Z~dev.N+g<sha>-1`. `llmp --version` and
  the build receipt (D-057) carry the version, commit, license profile and
  SDK identity.
- **Public surfaces carry their own integer versions**, independent of the
  product version and of each other:
  - the artifact format and layout profile (D-056's `format_version` and
    `profile_version`; exact-match readers, re-import on mismatch);
  - the node and shared cluster configuration documents (`schema_version`;
    D-063, cluster-design.md);
  - the management API (major version in its route prefix, set with the M3
    API);
  - Llmpalooza's inference extensions (below);
  - the node-to-node cluster protocol (D-038), where a mismatched version
    is refused at the session handshake rather than negotiated.

  Spill files and in-memory formats are not public: spill is deleted at
  startup (D-055) and never crosses versions. The durable records in D-063's
  `state` role and its enrollment anchor are not public either, but they
  survive upgrades. They carry
  an internal integer version, a runtime refuses a version it does not
  know rather than guessing, and a release that changes them ships the
  migration and names it in the CHANGELOG. Any breaking change to a
  public surface bumps its version and gets a CHANGELOG entry and a
  decisions.md entry (D-016).
- **Extension naming (D-045).** Llmpalooza request and response headers use the
  lowercase `llmp-` prefix, following `anthropic-`/`openai-` practice and
  [RFC 6648](https://www.rfc-editor.org/rfc/rfc6648) (no `x-`). Body
  extensions sit under a single top-level `llmp` object, only where the
  protocol tolerates unknown keys. Discovery reports the extension version;
  additions within a version are backward compatible. M3 fixes the
  individual header and field names.
- **Changelog.** From M1, a root `CHANGELOG.md` follows
  [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), with an
  `Unreleased` section and Added/Changed/Deprecated/Removed/Fixed/Security
  headings. A change with user-visible effect (behaviour, CLI,
  configuration, a public surface, packaging, supported models) adds its
  line in the same unit of work, naming any surface version bump. Planning,
  doc-only, test-only and internal changes add none. The release commit
  retitles `Unreleased`; that section's contents become the release notes.

**Context.** D-016 deferred versioning, changelog and release conventions to
this task, and features.md confirmed "versioned releases with a changelog
and a compatibility policy". D-045 left extension names to M1 versioning.
Artifact versions already exist in D-056. CalVer was offered and declined;
it conveys dates, not compatibility.

**Consequences.** M1 seeds `CHANGELOG.md` (with its REUSE header), the CMake
version and the dev-version derivation, and `--version`. Artifact
compatibility guarantees still wait on D-018's evidence; a 0.x product
version does not relax exact-version artifact readers. The release checklist
(beyond D-061's rule that the tagged commit passes all three tiers, with
`check:full` from a fresh clone) is recorded with the first release.

**Reopen if.** External consumers need a stable-series maintenance policy
(backports, LTS), or a surface needs version negotiation instead of exact
matching.

## D-061: A local, tiered check gate instead of hosted CI for now; the Sparks are never runners for the public repository  (2026-09-23, status: accepted; per-change cadence amended by D-084; amends D-029's "CI runs" to the local gate; specializes D-011, D-012 and D-057's CI requirements)

**Decision.** Owner's answer on 2026-09-23: no hosted CI until the
repository has external contributors. Every check that earlier decisions and
features.md assign to "CI" (REUSE lint, the embedded-header check, the
copyleft-disabled profile, D-057's offline and exclusion gates, the `.deb`
build, benchmark replay thresholds) is instead a **local gate of mise
tasks**, delivered in M1 with the same scope. The tiers:

- **`check`** (workstation, every change): formatting, clang-tidy, REUSE
  lint, the embedded-header check, then native builds and tests in the
  default and CPU-only (no CUDA SDK visible, D-026) configurations, and the
  AArch64 cross build with its CPU tests run locally under qemu-user
  (owner's direction on 2026-09-23: arm64 testing is local wherever it does
  not need the real GPU, RDMA or NCCL).
- **`check:full`** (workstation; toolchain, dependency, packaging and
  blast-radius changes, and every release): `check` plus the sanitizer
  builds (x86-64 native, and AArch64 ASan+UBSan under qemu-user with leak
  detection off; RE-014), and a copyleft-disabled build from empty
  caches. Its offline gate prepares sources, then configures and builds in
  the digest-pinned reference container (D-012, D-049) with
  `--network none`. It also covers D-057's source-dependency gates, the
  arm64 `.deb` build and its install test in a disposable arm64 container,
  and a package inventory checked against the receipt, NOTICE and SBOM
  (D-029).
- **`check:spark`** (on `spark`/`spark-b` over SSH): only what needs the
  hardware. That covers CUDA, GPU and VMM suites, RDMA/NCCL and two-node
  tests, direct I/O on the target NVMe, performance measurements, and
  ARM concurrency and memory-ordering stress. qemu-user on an x86-64 host
  cannot be relied on to exhibit AArch64's weaker memory ordering, so
  emulated runs are not concurrency evidence. It also runs the sanitizers
  not run under qemu: LeakSanitizer, which aborts there (RE-014), and
  ThreadSanitizer, untested there.

Handoff notes name the tiers that ran and where (workflow.md). A release
tag's commit has passed all three.

When hosted CI is adopted, it wraps the same tasks. The standard
GitHub-hosted runners are free on public repositories: x64 and arm64, each
4 vCPU / 16 GB RAM / 14 GB SSD
([GitHub reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners),
checked 2026-09-23). Whether the SDK fits 14 GB is unmeasured. **The Sparks
are never registered as self-hosted runners for this public repository.**
GitHub's guidance: self-hosted runners "should almost never be used for public
repositories … because any user can open pull requests against the
repository and compromise the environment"
([secure use](https://docs.github.com/en/actions/reference/security/secure-use),
checked 2026-09-23). GPU checks stay in `check:spark`.

**Context.** The repository is public on GitHub (`pmeenan/llmp`, checked
2026-09-23). Offered: GitHub-hosted CI plus a local Spark gate
(recommended), a Spark runner on trusted refs, or no hosted CI. The owner
chose the last: one developer, agents never push, and every change passes
the human commit gate. Measured on 2026-09-23: Ubuntu 24.04 sets
`kernel.apparmor_restrict_unprivileged_userns=1`, so `unshare -rn` and
`bwrap --unshare-net` fail on the workstation, `spark` and `spark-b`
(RE-013). `docker run --network none` denies network on the workstation.
The owner's account on `spark` is not in the `docker` group. With the
owner's approval, Ubuntu's `qemu-user-static` 1:8.2.2+ds-0ubuntu1.18 was
installed on the workstation (binfmt flags `POF`). Afterwards an arm64
`ubuntu:24.04` container ran (`--network none` too), and the D-059/D-060
cross-built GoogleTest suite passed 10/10 under qemu-user with
`QEMU_LD_PREFIX` set to the D-060 sysroot, while its failing control
failed. A cross-built ASan+UBSan suite passed with `detect_leaks=0`, and
the heap-overflow probe was caught. Default leak detection aborts under
emulation (RE-014).

**Consequences.**
- D-029's "from M1, CI runs REUSE lint … and a separate check" means the
  `check` tier. The features.md rows for the copyleft-disabled profile,
  `.deb` builds and replay thresholds now name the gate, not hosted CI.
- The network-denied proof of D-057's offline build exists only inside the
  reference container on the workstation. A native build outside it can
  still use CMake's disconnected mode, but that is not the proof (D-057:
  those flags are no sandbox).
- `qemu-user-static` (with its binfmt registration) is a declared
  workstation prerequisite (D-049), and the capability probe checks it. The
  arm64 `.deb` install test runs in an arm64 container on the workstation,
  never in the Sparks' live systems. Starting the unit under systemd inside
  that container is untested; M1 decides whether the install test covers
  it.
- Nothing independently rebuilds the public tree. A broken or unreproducible
  commit is caught only by the next local run, so `check:full` from a
  fresh clone is part of every release.
- **External pull requests never run locally.** Owner's answer on
  2026-09-23: no code from an external pull request (build scripts, tests,
  tools) executes on the workstation or the Sparks, and agents never check
  one out to run it. D-029's external PRs therefore wait for hosted CI; the
  first one is the trigger to adopt it for untrusted code. Code the owner
  has merged is trusted like any other commit.

**Reopen if.** The first external pull request arrives or is invited
(adopt hosted CI for untrusted code, still never on the Sparks); releases
need third-party-verifiable builds; or the tiers take too long to run for
every change.

## D-060: Link a source-built GCC 16.2 C++ runtime statically; keep LLVM 22.1.8  (2026-09-23, status: accepted; supersedes D-059's libstdc++ 14.2 pin; amends D-032; specializes D-017's platform-runtime family; the cross build's AArch64 runtime is cross-built per D-070; its list of embedded runtime code, including when Ryu links, corrected by D-071; its static-cuBLAS clause amended by D-076; its static-library stance amended by D-136 for the media module's third-party libraries)

**Decision.** The owner asked on 2026-09-23 for GCC 16.2, static linking
wherever possible, and the newest version of every component that is still
compatible with the runtime.

- **Runtime library.** Build GCC **16.2.0** natively for x86-64 and AArch64
  from the GPG-verified release tarball and its SHA-512-checked
  prerequisites, using the recorded configure flags
  ([pins](experiments/gcc16-static/pins.json),
  [script](experiments/gcc16-static/build-gcc.sh)). Use only its C++
  headers, `libstdc++.a`, `libsupc++.a`, `libatomic.a`, `crt*.o`,
  `libgcc.a` and `libgcc_eh.a`, selected with an explicit
  `--gcc-install-dir`. Release builds do not use `std::stacktrace` or link
  `libstdc++exp.a`, the only archive that contains libbacktrace. Crash
  traces are symbolized offline, and sanitizer builds use the LLVM
  symbolizer. Clang 22.1.8 still compiles all host code, including
  NVCC's host passes (D-010); GCC's compiler binaries are build tools only.
- **Cross builds.** The ARM runtime lives inside the target sysroot. Clang
  only searches a GCC install's library directory when it is under
  `--sysroot`.
- **Linking.** Llmpalooza executables, tests included, link libstdc++ and libgcc
  statically (`-static-libstdc++ -static-libgcc`) and link the CUDA runtime
  statically (`libcudart_static.a`). The following stay dynamic:
  - glibc (`libc`, `libm`, the dynamic loader);
  - the NVIDIA driver's user-space libraries (`libcuda`, NVML), which the
    static CUDA runtime loads at run time;
  - rdma-core (`libibverbs` and its provider plugins).

  None of these links the C++ runtime. No library loaded into a llmpalooza
  process may bring its own dynamic libstdc++. NCCL must therefore be linked
  statically or built with `-static-libstdc++`, and cuBLAS linked statically
  subject to its license and size review (D-076 links it dynamically instead). Both keep their own pin decisions.
  A shared library built with `-static-libstdc++` must also hide its runtime
  symbols (for example `-Wl,--exclude-libs,ALL`) to prevent binding to the
  executable's copies, or use these same runtime artifacts so any such
  binding uses the same implementation.
- **Other versions.** Every other pin is the newest compatible release,
  checked 2026-09-23:
  - CUDA 13.4.92 components (CCCL 13.3.4.3.1);
  - CMake 4.4.3, Ninja 1.13.2 and GoogleTest 1.18.0.

  **LLVM stays 22.1.8.** NVCC 13.4 accepts host Clang only up to 22. The
  owner declined splitting host compilers to reach LLVM 23.1.2.

**Context.** Static linking removes GCC 14.2's advantage of matching the
system `libstdc++6`, and none of the unavoidable dynamic libraries uses the
C++ runtime (checked on `spark`). NVIDIA's CUDA 13.4 Update 1 guide supports
GCC 6–16, with libstdc++ as the only standard library. Ubuntu 24.04's
official archive has no GCC 16. The unofficial toolchain PPA offers only a
pre-release GCC 16 snapshot, and installing it replaces the system runtime.
Building
from signed source avoids both problems. GCC 16.2 adds `<flat_map>` and
`<mdspan>`, which 14.2 lacks. The interconnect experiment's source-built
NCCL 2.30.7 links `libstdc++.so.6` dynamically, which is why the NCCL rule
above is needed.

**Evidence.** Recorded in the [GCC 16.2 report](experiments/gcc16-static/README.md):

- Static binaries on both architectures need only `libc`, `libm` and the
  loader. The highest symbol version required is `GLIBC_2.38`; the hosts
  have 2.39.
- The C++23 probe passed natively on both hosts and cross-built on `spark`:
  `<flat_map>`, `<mdspan>`, `<print>`, `<generator>`, `ranges::to` and
  exception unwinding.
- With GCC 16 headers and static cudart, NVCC 13.4 compiled on both
  architectures. The CUDA probe (native and cross) and D-032's smoke
  (257 values) ran on the GB10.
- GoogleTest passed 10/10 in each profile: native, cross via CTest over SSH,
  native Spark, and ASan+UBSan on both. The failing controls failed as
  expected.
- clang-tidy, clangd and clang-format behaved as they did under D-059.

**Consequences.**
- M1's SDK builds or supplies these runtime artifacts per architecture from
  the recorded source identity, and places the ARM copy inside the target
  sysroot.
- The D-059 libstdc++ 14 packages are no longer selected. D-059's other
  pins stand.
- **Licensing.** This decision makes the source-built GCC 16.2 runtime the
  selected libstdc++ and compiler support runtime of D-017's platform
  family. The primary terms of libstdc++, libgcc and libatomic are
  GPL-3.0-or-later WITH GCC-exception-3.1, with embedded components under
  additional terms recorded in the report. Static linking under the GCC
  exception relies on all Target Code in the executable coming from an Eligible Compilation
  Process. Llmpalooza's code qualifies because neither Clang nor NVCC is a work
  based on GCC; GPL compatibility is not the test, and NVCC's proprietary
  passes would not meet it. Statically linked third-party archives (cudart,
  and later NCCL or cuBLAS) need the same check. The owner confirmed on
  2026-09-23 that the exception permits this static linking. `libstdc++.a` also embeds Ryu
  (Apache-2.0 OR BSL-1.0), linked by floating-point formatting, and
  fast_float (MIT in this GCC source), linked only by floating-point
  `std::from_chars`. Take Ryu under BSL-1.0, which needs no notice for
  object code. If fast_float is linked, its MIT notice ships in the
  third-party notices. libbacktrace
  (BSD-3-Clause) enters a binary only if `libstdc++exp.a` is linked, which
  would then require shipping its notice. The libstdc++ headers also retain
  Hewlett-Packard and Silicon Graphics copyright/permission notices, which
  ship in supporting documentation. `libgcc.a` contains glibc soft-fp code
  under LGPL-2.1-or-later with its own executable-linking permission;
  distributing those objects separately still carries LGPL obligations.
  Notices and the SBOM
  record the static runtimes, their embedded components and the GCC source
  identity.
- Static test binaries are larger: 7.5 MB against 5.9 MB, with debug info.
- The installed-layout decision can assume the runtime dependencies are
  glibc, the NVIDIA driver and, for RDMA, rdma-core.

**Reopen if.**
- A CUDA release supports Clang 23 or GCC 17.
- GCC 16.x issues a fix release.
- A required library cannot be linked statically without loading a second
  C++ runtime.
- Static runtimes break a sanitizer or profiler that M1 needs.

## D-059: Pin Ninja, GoogleTest, LLVM developer tools and GCC 14.2 libstdc++  (2026-09-23, status: accepted; libstdc++ 14.2 pin superseded by D-060; amends D-032's libstdc++ development files; implements D-049's tool set; GoogleTest is D-057's M1 test dependency; libstdc++ assertions in the test and development presets added by D-083)

**Decision.** The owner chose GoogleTest and GCC 14.2 headers on 2026-09-23.
Exact URLs, hashes and sizes are in the
[dev-tools pins](experiments/dev-tools/pins.json).

- **Ninja 1.13.2** (official x86-64 and AArch64 release binaries) is the
  CMake generator.
- **GoogleTest 1.18.0**, including gMock, is the C++ test framework. It is
  built from the hash-pinned release archive under D-057, with
  `INSTALL_GTEST=OFF` and `GTEST_HAS_ABSL=OFF`, and added as a `SYSTEM`,
  `EXCLUDE_FROM_ALL` subproject. Tests register through
  `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)`, so cross builds never
  execute target binaries at build time. On the workstation, cross-built
  tests run on a Spark through `CMAKE_CROSSCOMPILING_EMULATOR`.
- **clang-format, clang-tidy, clangd and llvm-symbolizer** come from the same
  apt.llvm.org 22.1.8 build and verified index as D-032.
- **libstdc++ development files** change from D-032's GCC 13.3 to Ubuntu
  24.04's `libstdc++-14-dev`/`libgcc-14-dev` **14.2.0-4ubuntu2~24.04.1**.
  Every compile selects them with an explicit `--gcc-install-dir`. This
  matches the `libstdc++6`/`libgcc-s1` 14.2 runtime already on both hosts,
  so the runtime is unchanged. The Clang, LLD and CUDA pins are unchanged.
- **Project conventions** start from the validated candidates in the
  experiment directory:
  - `.clang-format`: Google style, 100 columns;
  - `.clang-tidy`: findings are errors;
  - warnings for llmpalooza targets only: `-Wall -Wextra -Wpedantic -Wshadow
    -Wconversion -Wsign-conversion -Wnon-virtual-dtor -Wold-style-cast
    -Wimplicit-fallthrough -Werror`;
  - `CMAKE_CXX_SCAN_FOR_MODULES OFF`, because llmpalooza uses no C++ modules.

  M1 moves these to the repository root. Tuning individual checks or
  warnings later is routine and needs no new entry.

**Context.** Ninja and GoogleTest were the latest upstream releases on
2026-09-23; LLVM 22.1.8 is the latest 22.x. LLVM 23.1.2 exists, but
NVIDIA's CUDA 13.4 Update 1 guide lists host Clang 7–22, and D-032
selected 22.1.8. The same guide supports GCC
6–16, with libstdc++ as the only standard library. Ubuntu 24.04's official
archive stops at GCC 14.2. GCC 15.2 and 16 are only in the unofficial
toolchain PPA; its GCC 16 is a pre-release snapshot, and installing either
replaces the system runtime. GCC 13 lacks `<print>`. GCC 14.2 adds `<print>`
and `<generator>`, but still lacks `<flat_map>` and `<mdspan>`. Catch2 was
not considered because BSL-1.0 is outside D-017's allowlist for linked code.
GoogleTest is BSD-3-Clause.

**Evidence.** Recorded in the [dev-tools report](experiments/dev-tools/README.md):

- All archives and packages matched upstream or signed-index hashes. A
  tampered GoogleTest archive failed verification with no bytes extracted.
- GoogleTest passed 10/10 in each profile: native, ASan+UBSan, cross-built
  and run on `spark` through CTest over SSH, native Spark, and Spark
  ASan+UBSan. A failing control made CTest fail on both hosts.
- With GCC 14.2 headers, D-032's CPU/CUDA smoke passed cross-built and built
  natively on `spark` (257 values checked). An NVCC `.cu` using `<print>`,
  `<format>`, `<expected>` and `<ranges>` compiled with
  `-Werror all-warnings` and ran on the GB10.
- The symbolizer resolved ASan frames to file:line on both architectures.
- Formatting gave byte-identical output on both architectures. clang-tidy
  was clean on the harness and caught a seeded negative control.
- clangd loaded the compile database and parsed the test file with no
  compile diagnostics.

**Consequences.**
- M1's SDK provisions these components and the libstdc++ 14 files for both
  architectures. D-032's Spark sysroot snapshot needs the arm64 GCC 14
  files added.
- Existing experiment reproduction instructions remain valid as history.
- The CI shape, versioning/changelog conventions and installed layout
  remain open in the M0 toolchain task.
- **Next toolchain item.** Evaluate statically linking the C++ runtime (and
  cudart, NCCL and cuBLAS where license and size allow) together with GCC
  16.2 built from pinned source. The owner raised static linking
  2026-09-23. glibc, the NVIDIA driver's user-space libraries (`libcuda`,
  NVML) and rdma-core (`libibverbs` and providers) stay dynamic. On `spark`,
  each of those depends only on C libraries (plus libnl for verbs). Static
  linking would therefore remove GCC 14's runtime-matching advantage without
  loading two C++ runtimes into one process, provided no other dynamic
  library needs `libstdc++.so.6`: the interconnect experiment's source-built
  NCCL 2.30.7 does, so NCCL must be linked statically or built with
  `-static-libstdc++`.

**Reopen if.** The static-runtime/GCC 16.2 evaluation succeeds, DGX OS moves
to a newer Ubuntu release, or a newer LLVM enters CUDA's supported
host-compiler range. The same applies if clang-tidy or clangd cannot handle
the real code base. Repeat both-host checks before changing pins.

## D-058: Pin CMake 4.4.3 and its current FetchContent policies  (2026-09-23, status: accepted; implements D-012 validation; specializes D-049 and D-057)

**Decision.** Use the official CMake **4.4.3** Linux binary distributions:
x86-64 for workstation native/cross builds and AArch64 for the native Spark
fallback. Exact archive URLs, SHA-256 values and sizes are in the
[CMake smoke pins](experiments/cmake-fetchcontent/pins.json). M1 provisions
this version in D-049's persistent SDK and checks the exact selected version;
the Sparks' distro CMake 3.28.3 remains an environment observation.

Project entry points and preparation scripts use
`cmake_minimum_required(VERSION 4.4.3)`, establishing current policies,
including `CMP0168`, `CMP0169` and `CMP0170` as `NEW`. A minimum-version
declaration alone does not enforce the exact SDK pin. Preparation uses the
supported long-form `FetchContent_Populate(name ...options...)` in script
mode; the deprecated single-argument form is not used. Do not lower these
policies to accommodate a dependency without reviewing its integration.

**Context.** The owner requested a recent pin after review found that D-057
relied on unpinned CMake semantics. Kitware lists 4.4.3 as the stable release
on [its download page](https://cmake.org/download/) checked 2026-09-23.
`CMP0168=NEW` avoids a generator/build-tool prerequisite for script population.
The long-form call ignores the disconnected flags; `CMP0170=NEW` enforces
the existing-source-directory requirement for declared fully disconnected
population, but does not verify existing bytes. D-057's explicit preparation,
identity checks and CI network restrictions remain necessary.

**Evidence.** Both official archives matched upstream hashes. The
[seven-case semantic smoke](experiments/cmake-fetchcontent/README.md) passed
on the workstation and `spark`, including hash rejection, the deprecated
form's rejection, missing/prepared/modified-source behavior and script
population without a build tool. CMake-driven builds of D-032's C++23
CPU/CUDA fixtures also passed: native CPU on the workstation, AArch64 cross
build with execution on `spark`, and native Spark CPU/CUDA fallback. Both
GPU runs checked 257 outputs on driver 580.178.04 with PTX JIT disabled;
the ARM binaries have the correct architecture and no SDK rpath. This
satisfies D-012's end-to-end smoke gate. Persistent SDK setup, application
builds, CTest/CPack and fully isolated builds remain M1 work.

**Consequences.** This settles only the CMake pin within the remaining M0
toolchain task. CMake is a declared build tool under D-017; preserve bundled
notices and complete the SDK audit before redistribution. The other tool
pins, test framework, CI and installed layout remain open.

**Reopen if.** A security fix or validated compiler/dependency integration
requires an update. Repeat both-host semantic checks and the applicable M1
build tests; update archive identities deliberately rather than following
the latest installed CMake.

## D-057: Locked CMake source acquisition with curated vendoring for adapted kernels  (2026-09-23, status: accepted; resolves open question 7; specializes D-012, D-017 and D-053; "CI" gates run in D-061's local gate; optional modules' default-off amended by D-080)

**Decision.** Use CMake FetchContent for hash-pinned source archives and
curated vendoring for selected source units that need adaptation. A single
checked-in source lock records exact identities, patches, transitive inputs,
profile selection and license/provenance evidence. D-049's project SDK
continues to own compiler, tool and platform provisioning. Do not introduce
vcpkg, Conan, CPM or recursive Git submodules as the default mechanism.

Select the dependency closure before acquisition. Optional implementation
modules default off and their payloads stay outside the core checkout;
the copyleft-disabled profile never fetches or builds them, including their
generators and generated code (D-017). Explicit preparation obtains and
verifies local sources; configure/build consumes them without downloads or
unrecorded system-package substitutions. Keep source caches separate from
target/profile build products. Unrecorded local edits must be identified and
excluded from official release receipts.

The source lock's optional boolean `requires_cuda` (2026-10-04) makes a
component's CUDA-only build condition explicit. Preparation retains the
selected license profile's CPU/CUDA superset; configure and the receipt
select the actual build's closure. Omission means both builds. The full
lock digest remains authenticated, and dependencies on disabled components
fail before their CMake runs. This keeps DS4 out of CPU receipts without
weakening the requirement that every recorded component has an actual
compile or link consumer.

**Context.** CMake is already selected, and D-053 needs audited GGML/EXL3
source slices with owned dispatch rather than whole upstream runtimes.
FetchContent supplies archive acquisition without another resolver; vendoring
keeps adapted units and their notices reviewable. vcpkg and Conan remain
viable alternatives if ordinary library graphs or binary reuse later justify
them. This is a maintenance choice, not a benchmark result.

**Evidence.** The [mechanism and comparison](source-dependencies.md) cite
official CMake, CPM, vcpkg, Conan and Git documentation checked 2026-09-23.
CMake's disconnected/source-override switches alone do not verify sources or
enforce network isolation; the project must validate prepared inputs and
deny configure/build network access in CI. No build implementation or new
dependency pin was validated by this documentation task.

**Consequences.** M1 implements preparation, lock validation, native/cross
and offline checks, profile exclusion, and build receipts feeding notices
and SBOMs. M2 adopts audited kernel closures under the same rules. Existing
tokenizer and EXL3 GEMV provenance gates remain open; this decision approves
neither source incorporation nor redistribution. The next M0 toolchain task
still owns remaining tool/test pins, CI shape and packaging layout.

**Reopen if.** A substantial transitive library graph, conflicting versions
or a measured need for shared binary packages makes maintaining this explicit
closure more work than a package manager. Preserve pinned inputs, cross-build
separation and D-017's profile exclusion under any replacement.

## D-056: Experimental artifact v0: safetensors shards, 4 KiB-aligned dependency groups, 2 MiB paging chunks  (2026-09-22, status: accepted; resolves open question 5; amends D-035's on-disk extent and read rules; specializes D-009, D-018 and D-054; coalescing off by default after BP-P1's A/B under D-085; representation descriptors and manifest amended by D-108 and D-109 (encodings and layouts, the model spec; a new format version, version 1 in D-113); a linked root and hard-linked files allowed, 2026-10-09, and a reopened shard checked by its size, not its identity, 2026-10-10, below; the ID rule amended by D-138 (identity digest; the manifest digest is the content digest, recorded in content.sha256))

**Decision.** Prepared artifacts use the [v0 format](artifact-format.md),
experimental under D-018:

- **Container.** Immutable payload lives in safetensors shards of at most
  4 GiB of data. Each stored resource is one entry; gaps are explicit zero
  pad entries; the header is space-padded so data starts at 4 KiB. Llmpalooza
  owns a strict JSON `manifest.json` (versions, profile, source identities,
  lossless transformations, file hashes) and `index.json` (groups,
  resources, expert arrays, representation descriptors, chunk hashes).
  The index is the only authority for representation. The container's
  dtype is informational, and GGML block formats are stored as `U8`. GGUF
  sources keep their key/value metadata as a zero-tensor GGUF.
- **Identity and publication.** The artifact ID is the SHA-256 of the exact
  manifest bytes. Import is deterministic, writes into private staging, and
  publishes with one rename. Readers accept exact format and profile
  versions only; anything else requires re-import, never migration in place.
- **Layout.** A dependency group (a dense layer, one expert's closure in one
  layer, a row table, the head) is one contiguous file range. It starts and
  ends at 4 KiB; resources inside are 256-byte aligned. **This amends
  D-035:** 2 MiB is no longer a file alignment or padding unit. It
  survives as the group-relative **chunk**, the unit of closures,
  integrity records and independent 2 MiB backing. Byte-identical tied
  tensors are stored once with both roles. Each resource's readable range
  includes its backend's over-read and stays zero-padded inside its own
  group. Pinned GGML CUDA over-reads quantized rows up to 512 elements, and
  per expert slice that padding never reaches another expert's chunk.
- **Reads.** A miss reads its chunk closure. Missing chunks that are
  adjacent in the file coalesce into bounded, vectored direct reads with
  one iovec per separately admitted and protected destination, bounded by
  bytes and `IOV_MAX`. **This amends D-035's rule** that disk adjacency
  alone never permits one read into scattered destinations. Runs still
  never bridge resident chunks. *Measured 2026-09-27 (BP-P1): natively,
  coalescing loaded the FP16 fixture 2–7% slower than one read per chunk,
  so under D-085 the reader reads one chunk per request by default and
  coalescing is an option this rule permits
  ([backend proof](experiments/backend-proof/README.md#bp-p1-coalesced-reads)).*
- **Integrity and validation.** Hashes are computed at import and checked
  at install, replication and explicit verification (D-054). Verification
  treats the artifact as untrusted input:
  - strict, typed, canonical JSON, ASCII strings and canonical list order,
    so one content has one ID;
  - shard headers rebuilt from the index and compared;
  - representation-derived sizes;
  - EXL3 variant and closure checks;
  - container/index agreement;
  - each document parsed from the bytes that were hashed.

  Import verifies before its one-rename publication. Page-in does not
  hash: a chunk is usable once its read has completed with the full
  length.
- **Expert views.** The recommended GGML path is a per-expert pointer table
  through a build-time dispatch patch (D-053). Uniform-stride remapping with
  stock kernels stays possible but costs large VA. The M5 GGML proof
  settles it.

**Context.** Owner questions during the task (2026-09-22) led to the
alignment change and the relaxed read rule. A GPU managing its own
suballocations is not bound by CUDA's mapping granularity; large models
are read as long coalesced runs, not in 4 KiB pieces; there is no reason
to hash while paging in a closed system; each expert should be one
contiguous range. Evidence is in the
[artifact layout study](experiments/artifact-layout/README.md):

- Planned seven real models: 4 KiB groups leave ≤0.083% padding on disk,
  versus 3.49–10.87% for 2 MiB groups. That cost remains only in memory, and
  only for independent-handle backing.
- Built the D-051/D-052 fixtures and Gemma 4. They passed verification,
  byte-exact direct page-in, and the pinned upstream safetensors 0.8.0
  reader; the two GGUF-sourced artifacts' metadata also passed gguf-py.
- Ten adversarial challenge rounds and two reviews hardened the prototype
  verifier and importer until the tenth came back clean; 104 unit tests
  cover each class they reproduced, and rounds two to ten found no false
  rejections.
- On `spark`, 4 KiB versus 2 MiB offsets were within noise at 2 MiB
  lengths and 2.6% slower at closure length, but still win on useful bytes.
  A Python harness loaded Gemma faster with longer coalesced runs; D-034's
  native io_uring already reached ~15 GB/s with 2 MiB reads, so the native
  benefit of coalescing is unmeasured.
- SHA-256 runs at 2.49 GB/s per X925 core.
- One process could reserve 128 TiB of GPU VA in one range and about
  255 TiB in total.
- The pinned GGML kernels compute the expert stride as `nb[2]/block_bytes`,
  forcing a 630 MiB stride for Q4_K+Q6_K experts on independently mapped
  handles.

safetensors was chosen over GGUF for the smallest parser surface (a length
plus JSON, which the API layer needs anyway), linear reference validation
against the pinned GGUF reader's O(n²) duplicate check, sanctioned
data-section alignment, and representation neutrality (D-052).

**Consequences.** The M3 importer and standalone verifier implement these
rules in C++, using the Python prototype and its tests as the oracle. The
M2 backend proof runs from v0 artifacts. D-035's retained-backing
comparison is not constrained by the file layout. It must weigh
independent handles (no external fragmentation, measured memory padding)
against slab slots (no padding, but holes sized to 1.8–10.9 MB expert
closures). Options include contiguous-run eviction, size classes and
activity-sorted compaction, which needs a validated relocation/completion
policy. Model-parallel partitioning is deferred until M6 entry, since it
depends on M6's sharding design. Mutable spill stays separate (D-055).

**Amended 2026-10-09** (with D-073's amendment: the owner, "trust the
environment … let the user handle filesystem-level access controls").
An artifact's or composition's root may be a link and its files may have
several hard links (an artifact kept on another drive, a deduplicated
store): the "singly linked" and "the root not a link" rules were the
store's protection by permissions, not the format's. Still refused: a
link inside the artifact, a file that is not regular, an unexpected
directory, and a shard reopened for direct reads that is not the file
validated at open. Every artifact accepted before still is, so the
format version is unchanged.

**Amended 2026-10-10** (the owner, 2026-10-09: "Do we need to keep the
weights handles open after the weights have been paged in? Maybe just
open them when they are paged out and the model is considered 'active'?",
and the scope that followed: a model's shards open only while it is
active and reopen on activation "with a size check against the installed
manifest"). A shard is now reopened at each activation of its model,
perhaps hours after the artifact was validated, rather than once at
registration. On reopen the reader checks what the reads need: a regular
file (`kFileType`) of the size the manifest lists (`kFileSize`). It no
longer compares the file's identity (device, inode, inode generation,
status-change time) with the one validated at open: over a server's
lifetime that identity moves with changes that leave the contents alone
(a mode change, a new hard link from a deduplicating store, a copy put
back). The cost: a shard replaced at its path by another file of the
same size between startup and an activation is now read as the shard,
where the descriptor held from startup kept reading the file validated
at open; page-in does not hash (above), so other contents of that size
are served without notice. A shard rewritten in place was read without
notice before too. Keeping the installed store's files as installed is
the environment's part (D-073's amendment); a shard that is gone or of
another size refuses the activation. Artifacts and the format are
unchanged.

**Expanded expert parts (2026-12-22, C5).** Bound resources, aliases
and individual expert part slices together at 2^19. The text checkpoint
in the [FITQ C5 experiment](experiments/prem4-fitq-c5/README.md) needs
48 × 512 × 3 × 4 = 294,912 expert slices when gate and up have different
rotations. The old 2^18 bound refused it. The serialized resource and
array count, groups and applied tensor names retain their 2^18 limits.
The writer still funds the conservative per-part chunk estimate. It
checks the index chunk limit on the actual packed groups, where several
parts share a chunk. The serialized representation and byte caps stay
unchanged.

**Reopen if.** A backend requires a conflicting layout; native asynchronous
I/O shows that 4 KiB offsets cost more than their padding savings; a
provider's backing cannot take a group from a 4 KiB-aligned run; tooling or
parser evidence favours another container; or D-018's gate records a
compatibility policy.

## D-055: Capacity-driven state retention with a long idle cap (24 hours, 7 days since 2026-10-20); M4's named workload is the Qwen2.5-0.5B FP16/EXL3 pair  (2026-09-22, status: accepted; specializes D-024, D-031 and D-036; its M3, M4, M5 and M7 are M5, M6, M7 and M9 under D-087; its initial victim order replaced on 2026-10-02 by one reclaim order by measured restore cost, with plans and graphs registered, idle state spilled rather than cleared and `[memory]` retention and spill-budget keys (below); the service's spill files named and kept across a restart by D-105, 2026-10-03; idle cap raised to 7 days by the owner, 2026-10-20; shared-prefix entries node-wide across caller scopes by the owner, 2026-11-13; the spill write budget device-agnostic (value gate and capacity-proportional bucket) and one durable entry spill format, 2026-12-17; M6 acceptance narrowed to a lean `n = 6` targeted A→B→A median order-statistic gate split across both Sparks, reserving 72-rep full-matrix p95 sweeps for end-of-project or explicit request, owner 2026-12-19)

**Decision.** Reusable conversation state follows the
[retention policy](retention-policy.md):

- **Two classes of revocable cache.** A retiring request publishes a
  continuation entry for its branch. A request that starts a new branch also
  publishes shared-prefix entries at declared boundaries: the
  renderer-reported end of the leading system/tool segment and client
  breakpoints inside it. Entries are immutable, hold claims on blocks
  charged once, and are never capacity grants. Admitted state stays under
  D-050 and outside this policy.
- **Identity and boundaries.** A hit needs the same artifact, state-producing
  plan, exact rendered tokens, non-text inputs and caller scope (since
  2026-11-13, caller scope for continuation entries only; below). State
  adapters declare restore boundaries and coverage; an unvalidated
  representation gets no reuse.
- **Refresh follows the branch.** A request that continues a branch refreshes
  and later supersedes only that continuation; final, no-retain and auxiliary
  requests do neither. Other requests may reuse matching blocks and refresh
  shared prefixes, never another branch's continuation.
- **Capacity-driven expiry with a long cap.** An entry ends through capacity,
  a per-class maximum idle age (`T_cont` and `T_prefix`, 7 days each by
  default since 2026-10-20, 24 hours before; configurable downward), release (close, final requests or
  compaction signals), invalidation or restart. No-retain suppresses only the
  current request's publication. Hints nominate boundaries or lower
  retention; hosted-cache TTLs are ignored.
- **Initial victim order.** Released and expired entries go first, then idle
  weight extents while resident state is within `M_state`, then the least
  recently refreshed entry, spilled if valid and budgeted and otherwise
  dropped. A victim is credited only with blocks no other claim, lease or
  consumer holds. Spill is lazy, block-granular, private, direct-I/O,
  verified against catalog-held digests, unflushed and deleted at startup.
  Its encoding is internal, not a compatibility format.
- **Numbers.** Capacity values (`M_state`, `S_spill`, entry caps, minimum
  prefix length, maintenance interval) are pinned at M3 exit from llmpalooza's
  measured state bytes and headroom. The spill write budget is pinned at M4
  entry from the drive's rated endurance.
- **M4 named workload.** Qwen2.5-0.5B-Instruct FP16 GGUF and its EXL3 4.0
  bpw quant, in both orientations, run a frozen synthetic A→B→A transcript
  with fixed replies and policy-forced budgets. Six llmpalooza arms, including
  both whole-model controls, run against fresh interleaved llama.cpp and
  ExLlamaV3 reference arms. Every trial starts clean. The switching floor
  needs 72 pinned repetitions per arm, orientation and cache condition, and
  llmpalooza's one-sided 97.5% distribution-free upper bound must be at most
  every valid reference arm's lower bound, at the median and p95. Outputs
  and logits must exactly match controls with the same state provenance.

**Context.** On 2026-09-22 the owner chose the M4 pair and capacity-driven
retention with a long cap, so an hours-long conversation survives a pause.
The cap bounds how long spilled prompts linger (D-014). Both models are
contexts M3 must support. D-036 requires M4's own dense workload, and
D-052 requires EXL3 in M4's switching matrix. The remaining rules are design
for review. They follow the reference cycle's measured value of retained
state (18.304 s restore versus 25.236 s recompute on return, historical under
RE-007), RE-007's coverage failure and RE-008's cross-schedule differences.
Also, a physical pressure holder cannot safely force displacement of 1–2 GB
models. Claude Code's per-message `cache_control` markers would otherwise
create a prefix entry every turn and, with their 5-minute default TTL (1 hour
when configured), defeat the chosen cap. Fixed synthetic assistant replies
give every arm and engine identical inputs.

**Consequences.** The arithmetic scale (12,288 bytes of KV per token,
96 MiB at 8,192 tokens) is not measurement; M3 exit records the capacity
values in the policy. M4 entry pins the transcript and its per-model hashes,
the budgets and their displacement record, the reference paths, the arm
order and the rejection criteria. The whole-model control and no-retention
policies must be selectable (M6 P2 keeps the whole-model control beside the
partial default: `ServingOptions::whole_model_control`, internal, off by
default, `llmp_swap_pager full`). D-041's handle and close wire names remain M4
API design under these semantics. At this model size, M4 proves mechanics,
the switching floor and correctness under policy-forced pressure;
physical-pressure and state-dominated evidence waits for M5's Gemma/Ornith
configuration and M7's larger-than-memory library. No code, configuration
schema, public API or durable spill format is introduced.

**Reopen if.** M4 traces show that the victim order or lazy spill costs the
floor or the M7 benefit, or M5/M7 workloads show idle state within
`M_state` starving weight residency; users need retention across restarts
or a different idle cap; a supported representation cannot express restore
boundaries or coverage; or a larger dense model enters M3/M4 support, in
which case add it as a named configuration rather than replace this one.

**Amended 2026-10-02** (the owner's memory policy: use memory fully, scale
down gracefully under pressure, never fixed cache counts;
[memory-pressure](experiments/memory-pressure/README.md)). Built for M3's
runtime, one conversation branch per request slot (no shared-prefix
entries yet); M6's entry classes keep the rules above.

- **One reclaim order** (`memory/reclaim.h`) for everything that can give
  memory back, whoever holds it: captured graphs, plans and idle
  conversation state, and idle weights once something produces them (M3's
  full swap evicts an inactive model's weights whole, so none are
  candidates yet; M6's partial eviction adds them). The rule is
  GreedyDual-Size over expected costs per byte: a candidate's priority is
  L + c × p, c its kind's cost to restore a GiB freed, p the chance it is
  used again and L the inflation value at its last use; the lowest goes
  first, and each reclaim raises L to what it took. The owner's intent is
  the expected cost of a byte freed, which depends on the chance it is
  used again: kind-first sorting (the first build) spilled an idle
  conversation for every one-off request while half the room held plans
  and graphs no request used again, since they grow with every shape a
  workload meets (Qwen3.8, 9 turns: 149 plans of 312 MiB, 93 graphs of
  1,157 MiB). L alone ages a stale plan too slowly (at ~6 s a GiB against
  idle state's ~0.2, about 30 spills before it goes), so p decays with
  staleness directly: it halves with every reclaim taken since the last
  use and every 5 minutes idle (one model's weights taken together count
  as one reclaim, not one per 2 MiB extent: M6 P2, 2026-12-16, after a
  partial switch aged every plan by thousands). A plan unused for three reclaims, or a
  quarter of an hour, then ranks below a conversation used just now. Both
  terms only fall with staleness, so candidates of one cost (one kind)
  keep strict least recent use, never largest first, the running model's
  after every other model's; a costly kind still outlasts a cheap one
  while both are in use. Costs are measured, per
  candidate where they can be: a plan's own planning time, a graph's
  capture and instantiation, idle state's spill (only what changed since
  its last spill, below) and restore at the node's rates, weights'
  page-in. On a GB10 (`spark-b`): idle weights 0.08 s a GiB (13.3 GB/s),
  idle state 0.17 written whole (11.0 GB/s out, 14.5 in; 0.07 when
  unchanged), graphs 0.2–0.4 (8–14 ms for a 39 MiB decode graph), plans
  2–15 (27 to 106 ms for 3–7 MiB) and recomputing state 64 (DeepSeek's
  prefill). It replaces the initial order above and the cohort's
  largest-first clear.
- **All of it or nothing, no more than needed.** A reclaim takes
  candidates in order until they cover what was asked; if the order
  cannot cover it, nothing is taken and the caller waits or refuses (a
  capacity refusal counts as relieved only when all of it was freed, and
  each refused member's need is reclaimed on its own). Cache charges (a
  plan, a graph's capture) displace other plans and graphs and, since M6
  P2, inactive models' idle weights (cheapest to restore), never
  conversation state, which only state needs, swaps and pressure from
  outside displace; a graph's capture takes only what costs less to
  restore than a graph, and one refused is not asked again for the next
  1, 2, 4 … 256 uses of its plan. A swap's room is checked against the
  catalog again after each reclaim (a reclaim's bytes need not be what the
  occupancy dropped: the cache charge moves in whole extents), and a swap
  it cannot make room for is refused before anything moves. One that
  fails partway is undone (only what it brought in goes out again, and
  the outgoing model loads back). If the undo or a first load fails,
  no model is resident and the next activation loads one whole. Each
  case fails only the requests that needed the swap (503) and keeps
  the backend serving (D-102, recovery first); only a faulted node
  stops the service for its supervisor. Pressure from outside takes
  whatever part it can. Every reclaim
  spares the running model's in-use floor (its most recently used plans
  up to its step floor, with their graphs) and what a step under way uses.
- **Plans and graphs are registered.** Each runner charges what its plans
  and graphs hold (host heap and driver memory) to the node as it keeps
  them; past a floor the start's guard sets apart (what one step of the
  largest model holds at once) the charge is a pinned runtime extent
  inside the budget, so growth that needs its room reclaims it through the
  order. No fixed number of plans or graphs; a graph that does not fit
  even after a reclaim is not captured (that shape runs launch by launch).
  D-090 is amended to match. Every pinned allocation that can be refused
  (staging, a snapshot) has the order free its room first, as a charge
  does, and a turn checkpoint's staging is set apart at start, so a budget
  full of reclaimable memory never refuses a checkpoint. Paging plans to
  disk is not built: their rebuild costs more a byte than a spill, and
  they grow with use (above), but they hold host pointers a page-out
  would have to keep valid (open, in the report).
- **Spill, not clear; and only what changed.** Idle conversation state the
  order takes is written to its slot's spill file (the swap's write-back
  path, one slot) and restored exactly at its next turn's first unit
  (refused for capacity like a growth, and retried after a reclaim). Each
  runner records what was written since the file last held the state (the
  first position a job wrote from, through the ranges writes from there
  may change, as a turn checkpoint's; copied-in ranges; anything else
  loses the record), and a spill, or a swap's write-back, writes only
  those extents; the rest are released with the file's copy kept, which
  the catalog confirms by the content generation saved there
  (`EvictOptions::unchanged`). It saves writes for Qwen3.8 today; for
  DeepSeek with DSpark its write ranges and the whole drafter region
  cover every used extent, so every spill writes all of it (tracking the
  drafter's ring incrementally is open). A cohort member set aside for its
  peers is spilled and resumes from its restored state, no token chosen or
  streamed again; its reply then equals an uninterrupted one where the
  family's replies do not depend on wave composition (DeepSeek's are
  bit-identical per request in waves; Qwen3.8's under concurrency vary
  with arrival timing, spilled or not), which the review's set-aside runs
  confirmed end to end. A spill that fails (an I/O error midway) leaves
  the state not exactly known: the conversation is cleared instead and
  the log says so; its next turn prefills. State is dropped instead only
  when it is not exactly known, past the spill budget, or with a budget
  of 0.
- **Retention and the spill budget are configuration** (`[memory]`, a
  public surface; schema version 2, compatible keys): `retention_hours`
  (1 to 8,760, default 168) bounds idle conversations,
  resident or spilled, and their turn checkpoints, enforced between units
  and while idle; `spill_budget_gib` (0 to 1,048,576, default 128) bounds
  the spilled state on disk, a swap's write-back included (past it, the
  outgoing model's least recently used conversations are deleted before
  the swap), the least recently used deleted first. Spill files stay
  unnamed, private and deleted at startup (D-014). The retention policy's
  spill write budget (bytes a rolling 24 hours, from the drive's rated
  endurance) is not built: the spill budget bounds capacity, not writes.
  Writing only what changed cuts the writes; the endurance budget stays
  M6's.
- **Pressure from outside** (D-004: other processes share a Spark's
  memory): between units and while idle the runtime reads MemAvailable and
  the kernel's memory pressure (`/proc/pressure/memory`); under 512 MiB
  available, one reclaim through the same order asks for what restores
  1 GiB of headroom above that mark. A full stall of 5% or more of the
  last 10 seconds only raises the trigger to that target: a stall alone
  (a compile or a copy on the host stalled 5–23% with 4–35 GiB available)
  is not pressure on the runtime. Pressure ends only back there
  (hysteresis); while it persists, trims are spaced by a back-off
  doubling from 1 s to 60 s, a
  trim that found too little left waits 60 s and logs once a minute at
  most, and no reclaim takes the running model's in-use floor (its most
  recently used plans up to its step floor, with their graphs) or what a
  step under way uses, so pressure kept up from outside cannot make the
  runtime drop and rebuild its plans every look.

**Amended 2026-10-08** (M3.5's internal partial-weight foundation, D-096).
Clean inactive prepared weights enter the existing GreedyDual order only
when the internal partial benchmark is selected; ordinary serving keeps the
whole-model swap. Every inactive owner is eligible, subject to leases,
registrations and protected incoming closure generations. Actual completed
request use refreshes weight priority without a per-wave scheduler call.
Both optional plan and graph charges continue to displace only plan/graph
cache, never weights or state. Runtime-managed state acquisition validates
its complete closure before reclaim and disables the standalone catalog-LRU
fallback when the runtime reclaimer is installed. Standalone harness behavior
is unchanged. Pending selected backing is not free credit, and rollback
retains preexisting caches. Prepared savings do not close the cold-switch
adoption gate; see the [final factor](experiments/partial-weight-eviction/README.md#final-current-source-selection).

**Amended by the owner, 2026-10-20 (idle cap).** The per-class maximum
idle age (`T_cont`, `T_prefix`) and `[memory] retention_hours` default to
7 days (168 hours) instead of 24 hours, so a conversation survives an idle
weekend (DeepSeek's deployment keeps 3 to 7 days; see the
[DeepInfer assessment](deepinfer-assessment.md#owner-decisions-and-open-questions)).
The range, the spill budget and its least-recently-used deletion are
unchanged; the spill budget, not the age cap, stays the binding limit. The
runtime's seven-day default lands with M3.5's retention item. The
[seven-day capacity calculation](retention-policy.md#bounds-and-defaults)
retains the 128 GiB default: representative measured footprints of 451
and 712 MiB correspond to about 41 or 26 new idle states per day for
seven days without other spill usage. Checkpoints share that capacity.
This is a calculated scenario, not measured weekly demand or a retention
guarantee across models and contexts; capacity-driven deletion still applies.

**Amended by the owner, 2026-11-13 (shared prefixes across callers).** A
shared-prefix entry is node-wide per model: a hit needs the same artifact,
state-producing plan and layout, exact rendered tokens and non-text inputs,
and no longer the same caller scope, so it may cross API keys. The owner
accepts the side channel this leaves: whether a prefix was sent elsewhere
shows in a faster first token and, exactly, in the reused-token counts the
usage fields report (`cached_tokens`, `cache_read_input_tokens`, D-046), so
a client that already knows a prompt but for a short, guessable part can
test guesses one request each. What stays unacceptable is extracting
content it does not already know: a hit is only at a recorded boundary,
needs the exact tokens up to it, and gives the request nothing but state
for tokens it supplied itself (its own last prompt row is always computed
in the request, and the branch's adaptive draft depth starts from its
default, as for an uncached prefill, not from the source's statistics). Continuation entries keep the caller scope (D-042): a
continuation is a conversation's own state. Entry caps no longer give each
scope a share of `N_prefix` (shared entries count once, against no
scope); `N_cont` keeps its per-scope share. As built (slice PScope), the
runtime has no caller identity yet; API keys arrive with M5's front door,
which must then scope continuations, turn checkpoints and the reuse of
another conversation's live pages (copy-on-fork), not shared prefixes. The
string the code called `caller_scope` was never a caller: it was a digest
of prefix-turn media for models without a media renderer, which refuse
media at rendering, so it was always empty; it is removed. Media identity
is in the tokens (each media row holds its item's key, `Llm::MediaKey`).

**Amended 2026-12-17** (M6 slice M0e, applying the owner's 2026-11-05 rule
that gates measure quality, not agreement). The acceptance no longer requires
outputs and logits to match controls exactly. Each arm's responses are judged
against the same-format reference engine within bounds declared before the
runs; repeats at a fixed composition and the cross-request leak check are
exact in prompt and reuse, equal in greedy tokens up to a measured near tie,
and bounded in log-probabilities by the measured nondeterminism floor
([equivalence](experiments/m6-acceptance/equivalence.md)). The measurement
forced the second part too: the runtime's logits are not bit-identical across
fresh processes of one build and request sequence (RE-107). **Reopen if** the
runtime becomes bit-reproducible at a fixed composition, when the repeat
invariant can tighten to bitwise.

**Amended 2026-12-16 (M6 R4: continuation entries in serving).** The
"no shared-prefix entries yet" of the 2026-10-02 amendment no longer holds
for continuations: the node keeps the retention index and release ledger
(`runtime/retention_serving.h`); a cooperative chat turn is looked up at
admission and a completed one publishes a continuation entry whose claim
holds its branch's whole shareable state blocks, charged once. Until
block-granular spill (R5) and victim order (R6) an entry's state is its
source branch's: the branch drops its entries' claims before any spill or
swap write-back, and ends its entries (`kEvicted`) before its state is
cleared, released or rewound, so a claim never pins what the reclaim order
would free or what a branch rewrites. Unreclaimable claims are bounded by
`M_state`'s default soft cap (min(16 GiB, B − F − largest active
footprint)); a publication past it is refused (*since M6 R6, 2026-12-18:*
the full ceiling `max(0, B − F − J − max_m(R_m + E_m))` within `[memory]
retained_state_gib`, default 16 GiB; past it entries end in the victim
order and only a publication larger than the whole cap is refused;
retention-policy.md "As built: victim order, the sweep and M_state").
Each turn's record carries
B2's retain mode, compaction signal and affinity, its admission returns
the lineage handle and closes end the lineage's entries (D-148); a yield
keeps the record parked for its resumption. Shared-prefix entries and
forks from entries stay with R3e; [retention-policy.md](retention-policy.md) ("As built: entries in
serving") has the detail.

**Amended by the owner, 2026-12-15/17 (M6 R5a: the spill write budget and one
durable spill format).** The spill write budget is no longer pinned from a
drive's rated endurance: writes are "minimized but available when needed",
device-agnostic. Spill writes normally happen only under memory pressure.
R5b tracks pressure per residency, from the first persistable reclaim
after a model becomes resident (the server spilled, wrote back or dropped an
idle conversation's state to make room, a parked co-resident model's
write-back included) until it is swapped out or evicted, its next
residency starting without it. Memory is node-wide, so a reclaim of any
model's state marks every active (co-resident) model
(`ModelResidency::pressure`; owner, 2026-12-17). Shared-prefix and
intermediate turn checkpoints are reuse caches written only then.
A kept conversation's whole-branch entry (`keep_across_restart`, D-105
as amended 2026-12-23) is a durability write the configuration opts
into, exempt from the pressure rule but still on the budget and its
value gate. A block already on disk is never written twice (block-granular,
content-identified spill: shared blocks keyed by catalog lineage and content
generation are written and charged once, and a restored block keeps its slot
so evicting it again writes nothing); a **value gate** spills only when
recomputing costs more than `margin × (spill + restore)` at the node's
measured rates, the margin `1 / fill` rising as the budget empties (at most
1,024); and a **token bucket** of burst `S_spill` (the effective one,
`min(spill_budget_gib, max(0, fs_free − 16 GiB))`) refills at 2% of the
spill filesystem's capacity a day. `[memory] spill_write_gib_per_day`
overrides the refill; 0 disables the entry store's spill writes (state is
dropped instead, the `write budget` miss reason; the slots' write-backs
follow once R5b routes them through the store). A spill is charged before
any space is reserved, all or nothing; a write known never to have started
is refunded, one that may have run keeps its charge. The bucket's level
outlives the process (a small unsynced record beside `entries/`, rewritten
before each charge and at each idle or stopping `Persist`, refunds included): a restart refills it only for the wall time since
(none if the clock was stepped back), so a restart loop is no way around
it. `llmp_spill_write_bytes_total` counts the bytes of writes retired
whole. Spill and demand share one storage lane:
demand reads and pressure-relief writes start before background spill
writes, which hold at most half the provider's depth (a foreground waiter
joining one promotes it), and are admitted into at most half the reader's
reads, so demand is never refused for them. Retained entries spill
in **one durable format** (`runtime/spill_store.h`): 2 MiB slots in
preallocated 0600 slab files beneath the marker-checked spill role
(`entries/`), each published only once its write retired with its XXH3-128,
an uncertain write's slot quarantined until the process ends, a freed slot
punched only after every transfer touching it retired, and every block
digest-checked in host memory before any device copy (a mismatch ends the
entries using it, which recompute). With `keep_across_restart` one
versioned, self-sealed manifest written atomically at idle or a graceful
stop is adopted at the next start (within retention); ending an entry it
names, or freeing a slot, withdraws it (the directory synced), so a closed
entry never returns, even after a power loss;
otherwise, or when it does not validate, startup removes `entries/`. This amends
retention-policy.md's "spill is deleted at startup and never read by
another process" for entries, as D-105 did for slots. The value gate's
margin and the 2% refill are judgement defaults, not measurements: the M6
acceptance runs report the writes they cause. R5a builds the store, the
budget, the manifest and the lane priority host-side; R5b moves entries'
state onto them and retires D-105's per-slot record into the same manifest.
**Reopen if** the acceptance workload's spill writes approach the refill
rate, or a measured drive shows the 2% default costs it a meaningful share
of its endurance.

**Amended 2026-12-17 (M6 R5b, first part: the durable format, the budget
in serving).** The one durable format is now a sealed record per spilled
entry (`entries/entry-<N>.rec`, `llmp-spill-entry` version 2), not a
whole-store manifest: the form D-105's per-slot record already has (strict
sealed JSON, `runtime/durable_record.h`, replaced atomically), so a store
never rewrites what did not change. `Persist` (at idle, at most once a
minute, and at a graceful stop) syncs the slabs' data and then writes only
the records of entries spilled or touched since; an entry that ends has
its record removed, the directory synced, before any of its slots is
freed, so it never returns after a power loss. Each record names the slab
files its blocks are in by identity and validates alone: a record that
is cut short, edited, of another build, names a slab that is not the file,
or holds a block another record holds otherwise is removed alone, never
the others. A shared block's key carries its catalog's incarnation, so a
restarted catalog's reissued lineage never dedupes onto another block.
The service (never a command) opens the store once at start, sizes
`S_spill` with the store's own files counted as free and restores the
bucket's kept level there. Every spill write is charged: a slot's
write-back (`Llm::Spill`, a swap's write-back of the outgoing model's
idle conversations) and turn and shared-prefix checkpoints pass the value
gate (recompute against write and restore at the pager's measured rates)
and the bucket (all or nothing), their level kept before the charge;
refused, the state is dropped (the miss reason `write budget`; its next
turn recomputes) or the checkpoint not made. A paused request's state is
no exception: its continuation keeps every token and input, so it
prefills what was dropped when it resumes (the one place D-050's
preserved suspended state gives way: its bytes, not its tokens), but a
request whose session is still open (parked on its client, or on a
co-resident model that does not run) is never dropped under it: what
would drop it (a swap, an eviction, a parked co-resident model's reclaim,
whose write-backs are charged the same way) is refused instead; a member
set aside is cleared by its request and recomputed. With 0 every spill
write stops. `llmp_spill_write_bytes_total` now counts each write
once, through the budget (no per-model term). Not yet: entries' state
moving onto the store block by block through the storage lane, its
restore (and partial-prefix restore) into a branch, D-105's per-slot
conversations moving onto the same records, and R6's per-entry reclaim
query: R5b's second part.

## D-054: Installed artifacts stay node-local; optional long-term store; one import per cluster with peer replication  (2026-09-22, status: accepted; specializes D-009, D-018, D-034 and D-041; role paths and keys in D-063; its identity rule, staging default and artifact archive amended by D-114's model archive, 2026-10-10; replication and archive keys amended by D-138 (stable ID plus content digest))

**Decision.** Model storage has three roles, each a configured path; the
paths must not overlap:

- **Installed store (required, per node).** Published prepared artifacts the
  runtime pages from. It must be a local block-device filesystem that passes
  D-034's direct-I/O capability probe; the runtime rejects anything else,
  such as a network, FUSE or memory-backed filesystem, at startup rather
  than paging through a slower, buffered or memory-consuming path. It opens
  files only beneath that path, without following links or crossing mounts.
  Integrity after publication rests on local permissions, so only llmpalooza's
  service user writes there. Paging, restore and spill use only this store
  and node-local spill storage (D-014), never the other roles.
- **Checkpoint store.** Downloaded source checkpoints, kept available for
  re-import under D-018. It defaults to node-local storage. A user may
  instead configure an **optional long-term store**: a network mount such as
  a NAS, or a USB-attached drive.
- **Artifact archive (optional, on the long-term store).** Prepared
  artifacts keyed by content identity and the versions and profile they were
  prepared with (D-035), so a reinstall is a copy plus verification instead
  of a re-import. An archived artifact the target no longer accepts is
  ignored, and the model is re-imported from its source (D-018).

Llmpalooza sees a long-term store only as a filesystem path. Mounting, protocol
and credentials belong to the OS; llmpalooza ships no NFS, SMB or rsync client.
Only import/install job processes access it. The runtime process never does,
so a hung or absent mount cannot stall scheduling or paging (D-005, D-048).
An absent store fails the jobs that need it, explicitly and retryably
(D-041); it is never a startup or inference failure, and installed models
keep running. Credentials, spill and conversation state never go there
(D-014).

Entries are named by a fixed-format content hash and published by a
per-writer temporary write, flush and rename. Jobs open only regular files
there and neither create nor follow symlinks, so several nodes can share
one store without locking and a planted link cannot redirect a read or
write. A long-term store is untrusted input like any checkpoint (D-009):
content is verified against identities held outside the store (the origin's
metadata recorded at download, or the identity recorded when llmpalooza
published an artifact), never against hash files kept in the same store.
Verification covers the bytes actually used, such as the staged local copy;
a file verified on the store and then read again is unverified. The
importer stages a source onto local storage before repacking by default;
importing directly from the store needs a measured benefit. Jobs keep
their memory, including cached and dirty file data, within the node's
OS/external headroom (D-050), and their I/O yields to serving; the effect
on stalls is measured when built.

**Cluster installation.** One node pulls the source (from the long-term
store or the origin), imports, verifies and publishes it. Each other target
node receives the prepared artifact from that node over the cluster link,
verifies it against the artifact's integrity data and an identity received
over an authenticated session, not only alongside the bulk data, and
publishes it atomically; an interrupted transfer never appears installed.
A target whose provider rejects the artifact's profile (D-035) fails before
any transfer; another profile needs its own import, not a replica.
Nodes do not import the same source independently by default. This is a
management-plane file transfer between enrolled nodes (D-038 identities),
not the deferred remote extent transfer and not shared storage. The install
job names its target nodes; which node imports and the bulk transfer
mechanism are implementation choices, measured when built. An artifact
prepared off the cluster, such as by workstation-side import (D-009),
enters the same way through one node, which first validates it as
untrusted input. On each node, publication and removal are serialized per
model and checked against job and installed generations, so a cancelled,
timed-out, superseded or retried job never publishes late, resurrects a
model deleted after it began, or removes a reinstalled one.

**Local capacity.** Installation never removes installed artifacts on its
own. If a node the install uses lacks space for its artifact and staging,
beyond its spill budget and filesystem headroom, the user chooses
explicitly, as part of the install, which models on that node to archive
or delete. Otherwise the install fails before transferring anything,
reporting the space required and the installed candidates. Jobs allocate
the checked space before writing, so concurrent spill or installs cannot
exhaust it mid-copy. No default or policy selects victims. Archiving
verifies the archive copy, read back from the store, before removing the
local one. Removal quiesces current users and their outstanding I/O
(D-048) before its space counts as free. Deleting an installed artifact
keeps its source checkpoint; removing a local source is a separate explicit
choice, after which re-import needs a new download.

**Context.** Owner direction on 2026-09-22: downloaded models live on the
owner's NAS and only installed models are staged on the Sparks; long-term
stores (NAS, USB drives) are optional for end-user systems; one Spark pulls
from long-term storage and syncs the processed artifact to the other over
the DAC; install-time space is freed by the user's explicit archive/delete
choice. The [measurements](environment.md#long-term-model-store-2026-09-22),
single `dd`-based samples, found the NAS mount reading 117–118 MB/s per
client, including both Sparks at once, with NAS-side caching uncontrolled.
Against 14.9 GB/s local direct reads (D-034), the NAS is an install-time
source only. A naive single-stream TCP copy between the Sparks' SSDs over
the DAC moved 8 GiB at 1.05 GB/s (0.45 GB/s through ssh with AES-GCM).
Both are far below the SSDs' local rates and the link's 184.76 Gb/s RDMA
baseline, so they are not transport ceilings. Since both Sparks pulled from
the NAS concurrently at line rate in that sample, one import per cluster is
not chosen for time-to-install alone; the peer copy adds about a second per
GB after import at the naive rate. Its value is one import instead of
several, one read of the source (spinning NAS disks or the internet),
identical content on every node, and no import load on a node that may be
serving.

**Consequences.** M1's installed-layout task defines the role paths,
defaults and configuration keys; long-term stores are absent by default,
and the configuration schema is a versioned public interface (D-016). The
storage service's startup probe covers the installed store's filesystem
type and direct-I/O alignment. D-041's install jobs gain staging,
archive/restore-from-archive, per-node space checks, the explicit
archive/delete selection and peer replication; their delivery milestone
remains unassigned, and replication needs M4a enrollment. The owner's
`/mnt/llm` mount is environment, not application configuration (D-023).
No code, configuration format or wire protocol is introduced here.

**Reopen if.** Remote storage passes the direct-I/O probe with acceptable
latency and paging from it is wanted; staging measurably costs more than
direct import from the store; the single importing node becomes a
bottleneck in larger clusters; or users need automatic space management,
which requires its own decision.

## D-053: llmpalooza owns kernel dispatch; kernels are swappable build-time implementations selected per operation  (2026-09-22, status: accepted; amends D-028, specializes D-013 and D-052; primitive-fallback rule noted 2026-09-29; amended by D-107 (planning over llmpalooza's own graph IR, fusion as pattern rewrite))

**Decision.** Llmpalooza's runtime owns operation dispatch on every device. That
covers:

- streams and launch order;
- workspace and scratch;
- library handles such as cuBLAS;
- device and context state;
- fusion choices;
- completion and errors.

No third-party backend runtime dispatches model work: not GGML's CUDA
backend, scheduler or graph-compute loop, nor ExLlamaV3's PyTorch
extension. Their launchers and kernels are reused with build-time
adaptation; GGML's context struct survives only as a llmpalooza-populated
launcher argument.

**Kernels are implementations of operations** under the operation contract.
They are compiled in as build-time modules from any compatible source:

- GGML/llama.cpp first;
- ExLlamaV3 (D-052);
- later FlashInfer, CUTLASS or other reused units;
- Llmpalooza-authored kernels where measurement or a missing capability
  justifies them (D-013 still forbids rewrite-to-own).

**Several implementations coexist.** More than one implementation of an
operation can live in one build and one process. Different models, and
different operations within one model, may use different sources at the
same time.

**The planner selects the implementation.** Selection is deterministic,
per operation, architecture, representation/layout, shape range, device
capability and build profile. The choice is bound into the admitted plan
(D-050) and visible in diagnostics. Adding or replacing an implementation
is a build-time change; moving a plan to another compiled implementation
needs a newly validated plan. No kernel choice is permanent.

**What each implementation declares:**

- supported operations, architectures, layouts and quantization;
- shape and alignment constraints;
- numerical behaviour, including accumulation, determinism, fusion and
  tuning data;
- its workspace and peak-memory bound;
- required library handles;
- graph-capture restrictions;
- completion semantics.

**What each implementation must do.** It launches only on the stream and
workspace it is given. It owns no hidden pools, streams or process-wide
flags. It returns errors instead of exiting or aborting on recoverable
failures. Patches, context adapters or lifted kernels that make a source
comply are reviewed build inputs with provenance.

**Implementation identity is part of the numerical plan and of retained
state's cache identity.** That identity is the source, revision, build flags,
variant, launch configuration and tuning data. State produced under one
plan resumes under another only after validated compatibility; otherwise it
is recomputed. Plans change only at request boundaries or by D-050's atomic
envelope replacement at a completed boundary. A new implementation
is not supported until it has:

- reference comparisons;
- an admission envelope;
- performance evidence for its configuration.

*Amended 2026-10-26 (M3.5 fix F6).* Measured speed rows (a backend's device
ranks and coarse fusion rows, `execution/rank_data.h`) do not key on the
whole identity above, which every edit to a module, preset or toolchain
changes: they name an implementation and its kernel version
(`Implementation::version`), which the implementation's author bumps when a
change could move its speed, plus device class, operation, operand encodings
and layouts and row, width and output bands. A row of another version is inert, and a
unit test fails on any shipped row naming a missing or other-version
implementation. Exact-site recipe comparison (U6) is gone from production
planning; see [fusion ranks](experiments/fusion-ranks/README.md).

**Build profiles.** A model is supported in a build profile only if every
operation in its plan has an eligible implementation in that profile. That
includes the copyleft-disabled profile (D-017). There is never silent
substitution. D-028's rejection of a runtime plugin ABI stands.

**GGML specifics.** For GGML, first try to reuse its CUDA operation
launchers under a llmpalooza-supplied context:

- a llmpalooza stream;
- a llmpalooza cuBLAS handle and workspace;
- a `ggml_cuda_pool` implementation over charged workspace;
- build-time patches for context ownership, the GB10 device-flag side
  effect and access to the `static` matrix-multiply routing;
- preflight scratch sizing and error propagation through the selected
  launchers, replacing upstream's abort paths. Returning null from the
  pool alone is unsafe because upstream consumers do not check it.

Lift a kernel behind an owned launcher when its launcher needs more change.
The M2 proof chooses per operation. Fusion is a llmpalooza plan choice:
GGML's fused launchers are separate implementations.

**Context.** Owner direction, 2026-09-22, after the
[backend-proof](backend-proof.md) source reading. Do not run the backend
unmodified; build-time changes are acceptable. Never be stuck with one
kernel. Use several at once, choose the best per model architecture, and
write our own if needed.

At the llama.cpp pin, GGML's CUDA backend owns things llmpalooza must control:

- a never-shrinking scratch pool that aborts when it cannot grow;
- cuBLAS workspaces;
- its own streams;
- a process-wide device flag on GB10.

It also has no custom operation, so EXL3 kernels could only run between GGML
graph segments. And GGML's graph loop chooses kernels and fusions
internally, which blocks per-operation choice.

Its operation launchers, by contrast, take a context. That context's
scratch pool is an abstract interface and its stream and handle members can
be pre-set ([common.cuh](https://github.com/ggml-org/llama.cpp/blob/b29c606e28a01b1bc8c1351026a0fa6e616bf6c4/ggml/src/ggml-cuda/common.cuh#L1207-L1212)).
ExLlamaV3's wrappers are PyTorch-bound, so the EXL3 plan already rewrote them.

**Consequences.**

- **Plan changes.** The backend proof uses owned dispatch, not GGML's
  backend runtime, and runs EXL3 kernels on the same stream instead of
  between GGML graph segments. It must demonstrate coexistence and swapping.
- **Exact matching gets harder.** Bit-exact comparison with the llama.cpp
  toolchain bridge requires reproducing its kernel, fusion and cuBLAS
  choices, or an unfused plan against a fusion-disabled bridge arm.
- **Maintenance moves to llmpalooza.** Llmpalooza maintains selection logic and
  adapted launchers, and tracks upstream by explicit re-pinning. Upstream
  fixes stop being automatic.
- **Portability.** GGML's other device backends become kernel sources for
  later providers, not runtimes to adopt (D-026). A port therefore also
  adapts dispatch; D-028's "mostly a memory-provider job" no longer holds.
- **Still open for M2.** Exact contract types, the implementation registry
  and the patch set are settled by the proof.

**Reopen if.** Reopen this decision if any of these happens:

- Owned dispatch cannot meet D-052/D-036 performance gates that an upstream
  runtime meets, for example launch overhead without graph capture.
- Adapting a kernel source costs more than it returns.
- A requirement emerges to load kernels without rebuilding. That would also
  reopen D-028.

**Note 2026-09-29 (portability; owner's request).** Every fused or fast
operation has a fallback composed of primitive operations in the
registry, so a new backend (another GPU platform, D-026, D-082) can run a
model with primitives alone and fused kernels are optional speedups on
top. "Primitive" means an operation a backend would implement anyway
(matrix products per weight format, elementwise, norms, RoPE, attention,
row gathers and scatters, routing's top-k); a fusion or a fast plan is a
plan choice that must name, or be replaceable by, the unfused sequence it
computes, with its numerical relation to that sequence recorded as the
fast plans' already are (D-085, D-092's exact mode). This constrains new
operations from now on; where it does not yet hold is audited, with each
model's minimum primitive set, in [portability.md](portability.md#the-registry-rule).

## D-052: Require an EXL3 companion and upstream performance gates in the early backend proof  (2026-09-22, status: accepted; amended by D-085; amends D-028 and D-051; its M3 and M4 gates are M5's and M6's under D-087, and flagship EXL3 serving comes first in M4; its preserved-representation and reconstruction rules generalized to every format by D-108)

**Decision.** Keep the first GGML/FP16 control, and require native EXL3
execution alongside it in M2, before settling the operation contract and
initial executable artifact layout. Select published Qwen2.5-0.5B-Instruct
4.0 bpw and mixed-rate 4.5 bpw EXL3 fixtures, with immutable identities and
proof obligations in [exl3-bringup.md](exl3-bringup.md). M3 includes resident
EXL3 serving, and M4 includes it in the switching/restore matrix. Initial
EXL3 implementation and performance work is not deferred to flagship models
or M7.

Preserve the packed trellis, per-tensor rates/codebooks and side-tensor
closure; conversion to GGUF, requantization or a permanent FP16 shadow does
not count. Bounded transient reconstruction for a declared large-prefill
plan is allowed and fully charged. Use selected upstream device kernels
behind native ownership/completion boundaries, not Python/PyTorch serving.
The artifact descriptor must represent both GGML and EXL3 requirements;
storing several alternative layouts of one resource remains a separate
deferred feature. Backends remain build-time modules, with no runtime plugin ABI.

Require an identical-artifact ExLlamaV3 numerical and performance reference
on Spark. The target is parity or better within predeclared measured noise:
kernel/workspace gates in M2, full resident prefill/decode gates in M3, and
paging/switching comparisons in M4. Record matched settings and normal
optimized upstream settings; regressions require a fix or an explicit
owner-approved tradeoff, not an automatic pass. Larger representative kernel
shapes and later real MoE/sharded cases are necessary before broader
performance claims. Numerical and performance thresholds are fixed from
reference controls before evaluating native results.

**Context.** The owner requested an EXL3 quant early because its packing
differs substantially and support and performance must be first-class.
Two small quants of the existing architecture exercise mixed per-tensor
rates, a quantized output head, BF16 embedding, FP16 side vectors/biases and
codebook metadata without adding a new model graph. Source/header inspection
establishes that this is not ordinary integer weights plus a scale.

**Consequences.** M2 cannot close with GGML-only evidence. Run and pin the
external EXL3 baseline in M0/early M1, before accepting native results.
At selection time only metadata, full tensor descriptors and upstream source
had been inspected. The subsequent [Spark baseline](experiments/exl3-reference/README.md)
verifies both full payloads and records reference execution; native
correctness/performance remain owed. Selected MIT kernels can be core-eligible
after compiled-closure audit; the EXL3 format does not imply adopting
optional third-party patches. No runtime or license-policy change follows.

**Reopen if.** A fixture's provenance/runtime compatibility blocks its use,
or measured native port costs require a different early EXL3 checkpoint or
execution plan. Replace it with explicit pins and evidence; neither a failed
small fixture nor later flagship work silently removes the early EXL3 gate.

## D-051: Qwen2.5-0.5B-Instruct FP16 with a pinned llama.cpp numerical reference for the first dense slice  (2026-09-22, status: accepted; resolves open question 4, specializes D-028; early EXL3 companion added by D-052)

**Decision.** M2's early backend proof and M3's first model use Qwen's official
`qwen2.5-0.5b-instruct-fp16.gguf` at repository revision
`9217f5db79a29953eb74d5343926648285ec7e67`, SHA-256
`8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc`.
Keep its F16/F32 tensor mix without low-bit quantization. Its embedded Qwen2
BPE tokenizer, chat template and 8,192-token context metadata are authoritative;
do not replace them with the base checkpoint's different template or 32K
context declaration. The [selection contract](first-slice.md) pins the base
cross-check, numerical profile, reuse boundaries and outstanding gates.

The primary numerical reference is the existing digest-pinned llama.cpp
ARM64 image at source `b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`, executing
CUDA on Spark; its CPU path is diagnostic. Compare full teacher-forced raw
logits at identical token IDs, positions and execution schedules, with F16
KV, Flash Attention and CUDA graphs disabled and CUDA operation fusion
enabled (upstream default) in the initial profile. Fusion changes these
logits, so its setting is part of the numerical plan; the fusion-disabled
arm is recorded for a native plan that does not fuse. M2
uses fixed IDs; M3 separately validates tokenizer/template/sampling semantics.
Cross-implementation tolerances must be measured and declared before native
acceptance; matching sampled text or inventing a tolerance from a discrepancy
does not pass. Storage recovery remains exact.

Use selected GGML operations and Qwen2 graph/tensor semantics behind
llmpalooza-owned backing, workspace and completion. The external reference's
libllama scheduler/loader/KV ownership does not become the native runtime.
The [source/provenance inventory](experiments/first-slice/source-audit.json)
distinguishes MIT implementation candidates, model data, tools and platform
terms. No application implementation is incorporated here. Native tokenizer
adoption is blocked until its generated Unicode-data provenance and D-017
eligibility are resolved; fixed-ID M2 work does not need those tables.

**Context.** A small dense full-KV model separates basic import, execution and
paging defects from MoE/recurrent/SWA complexity. The inspected file includes
small F32 tensors and byte-identical stored embedding/output matrices, giving
the artifact and aliasing proof concrete cases. Explicit model license files
and the existing reference environment make the selected input reproducible.
The published GGUF is the canonical input; exact conversion lineage to the
pinned base safetensors has not been established.

**Consequences.** The [bounded reference check](experiments/first-slice/README.md)
passed on Spark: 76 fixed tokens, all 11,547,136 logits repeat exactly within
CPU and CUDA, including context restoration after 32 tokens. CPU/CUDA logits
differ while all 76 top-1 IDs agree. This is reference evidence only, not
native support, 8K-context validation, a paging/restore ABI or a memory
envelope. Low-bit quantization, the prepared-artifact container, compiled
dependency closure and the early backend-proof scope remain separate work.

**Reopen if.** The M2 GGML/owned-backing proof fails, checkpoint-specific
semantics prevent a bounded first slice, or a newly identified provenance
restriction blocks the chosen input. A different artifact/profile needs new
identity and numerical evidence; no silent replacement by a newer model tag.

## D-050: Guarantee bounded requests with retained-state allowance and complete phase envelopes  (2026-09-22, status: accepted; resolves open question 9, specializes D-007 and the D-019/D-020 time-slicing boundary; switching rule amended by D-069)

**Decision.** Initial inference admission grants guaranteed capacity for a
finite request under a validated plan. Reserve its maximum retained state
and growth through the admitted context/output bounds, plus the largest
additional physical working set required by any phase to complete or safely
unwind. Include backing granularity, copy-on-write/transition peaks, workspace,
I/O, graphs, registrations, metadata, output and independent cleanup capacity.
Unknown allocations remain non-evictable. Numeric envelopes and limits require
implementation evidence; the [policy](reservation-policy.md) supplies the
accounting rule, lifecycle and adversarial acceptance cases.

The scheduling quantum is one client-facing request/response, not a phase.
Start with one active request per node: it holds the execution slot and its
allowance from its first phase, through I/O waits, dependency discovery,
completed phase boundaries and cancellation, until the request retires or
is explicitly terminated and the scheduler proves a completed handoff. The
node never switches to another request or model mid-request. All admitted
requests' retained-state bounds must coexist with the largest phase envelope
and fixed/non-revocable overhead. Other requests run concurrently only when
the sum of the active members' full phase envelopes also fits; M4 proves the
all-resident concurrent case required by D-020. A phase cannot borrow another
admitted request's live-state allowance or depend on its completion to
escape a capacity wait.

Grants remain lazy and separate from physical occupancy and residency leases.
Useful revocable cache may occupy unused allowance. Opportunistic warming or
prefetch never promises inference progress; its accepted operations retain
accounted capacity until retirement and cannot invalidate guaranteed grants.
Queued work owns bounded intake storage, not partially acquired model phases.
Fair selection at request boundaries, bounded queues/output stalls and
independent cleanup are required. Detect an exceeded envelope before unsafe
allocation/submission; reject an impossible minimum phase or choose an already
validated alternative. An envelope upgrade is atomic at a completed boundary
and cannot become an indefinite wait while retaining partial work.

Initially, admitted retained state keeps its full in-memory allowance even
when spilled. Guarantees do not rely on idle cache expiry or future free disk
space. Completed-request state may become bounded reusable cache under D-031;
mandatory preservation remains protected. Unknown completion quarantines
backing and faults affected admission under D-048, never frees capacity.
Since M6 R4 (2026-12-16) completed cooperative turns publish D-055
continuation entries whose claims hold only their own branch's idle blocks,
dropped before that state is spilled, cleared or swapped out: they never
hold capacity an admission's reclaim would free, and no allowance counts
them.

**Context.** The owner's turn/step-scoped lease direction (2026-09-21), D-007's
lazy commitments, and D-048's completion protocol need a concrete rule against
two suspended phases holding all capacity while each waits for more. Bounding
only current state or predicting expert locality cannot provide that rule.
The conservative serial envelope makes the progress argument explicit without
assuming a working live-state spill/restore scheduler. On 2026-09-22 the
owner set the time-slicing boundary at client-facing request/response
granularity: never switch mid-prompt or mid-response, and run concurrently
only when both fit. Per-step alternation would reload models on every token
in the primary agent/subagent workload.

**Consequences.** Question 9's planning policy is complete; execution evidence
remains M2's fake-backend and GGML/VMM gates, M3's finite request defaults,
M4's retention/concurrency tests and M5's routed-expert bounds. Worst-case
state allowances and conservative phase sums may reject otherwise schedulable
work. No production memory limit, latency guarantee, native model support,
spill encoding or public interface is introduced here.

**Reopen if.** Measured workloads justify credit for spilled admitted state,
a more permissive safe schedule, or shared concurrent-phase allowances.
Require bounded preservation/restore resources, completion-safe lifetime and
adversarial progress evidence before weakening this policy.

## D-049: Provision a complete, persistent project SDK alongside system-managed prerequisites  (2026-09-22, status: accepted; refines D-012)

**Decision.** The owner accepted a project-managed, version-pinned development
SDK as the default for M1. Provision it automatically into a persistent,
versioned location outside the checkout and temporary directories. System
packages manage declared OS prerequisites and drivers; the project manifest
selects the LLVM tools, compiler support runtimes, CUDA components and ARM
sysroot needed by each build profile. The CPU-only profile must work
without CUDA (D-026).

The SDK must include the complete declared development tool set: compiler,
linker, formatter, linter, language server, symbolizer and sanitizer runtimes,
with target runtimes for the enabled native/cross profiles. Preserve D-032's
validated pins; additional tool pins still require validation. mise and CMake
select explicit tools and scope environment changes to project tasks. Setup
does not depend on changing global compiler defaults or shell startup files.
Native workstation setup and the digest-pinned reference container use the
same provisioning logic, as D-012 requires.

**Context.** The extracted M0 SDK passed the recorded build and sanitizer
checks, but the missing compiler-rt package exposed incomplete provisioning.
Version isolation is useful for the native/cross workflow; extraction alone
does not resolve all dependencies or isolate the compiler from host libraries.
System-installed versioned tools may coexist, but their presence does not
select the project's build toolchain.

**Consequences.** M1 must declare and check host dependencies, provision all
selected SDK components, and verify the same setup on a clean host/container
without relying on undeclared workstation libraries or temporary SDK paths.
Its capability probe reports selected tools, runtime availability and host
prerequisites. No fully self-contained or security-isolated environment is
claimed. Existing `/tmp` experiment paths remain historical reproduction
instructions until M1 provides the persistent setup; this decision does not
mark that implementation complete or change installed runtime packaging.

**Reopen if.** Maintaining the dependency set proves less reliable than
version-pinned system packages or a container-only setup. Preserve exact tool
selection, explicit native/cross targets and reproducible provisioning.

## D-048: Explicit native task states, a single catalog writer and completion-owned lifetimes  (2026-09-22, status: accepted; resolves open question 3; reservation policy follows in D-050; a held request's steps run on its driver, D-106)

**Decision.** Start with explicit resumable C++23 task state machines and a
single scheduler/catalog writer per node. Bounded storage, device submission,
device completion, network and CPU-worker services exchange owned commands
and generation-tagged observations. Only the scheduler advances continuations
and changes admission/catalog state; no provider resumes a task inline. Keep
completion harvesting independent of potentially blocking provider submission.
The [design](async-model.md) defines thread roles, submission reconciliation,
cancellation, queue saturation and retirement; actual backend types remain
subject to D-028's M2 integration proof.

Reserve bounded task/operation/result/cleanup storage before provider access.
An accepted operation owns its backing leases and registration references
until all relevant accesses stop and required registration retirement is
confirmed. Client termination and task outcome are separate from resource
retirement. Cancellation is intent, not proof of completion; uncertain
submission/completion quarantines charged backing and faults affected
admission. Partial submissions retain every accepted element. Generation
checks reject stale observations but cannot make late DMA into reused memory
safe; lifetime holds prevent that reuse. Lease retirement is not eviction.

**Context.** Question 3 asks for the task/completion foundation before native
interfaces harden. Explicit states expose suspension storage and ownership
without selecting an execution-framework dependency. Coroutines or a
sender/receiver library could express the same policy but would still need
bounded frames, safe destruction, completion joins and provider adapters.
This is a simplicity/inspectability choice, not a speed comparison or a claim
that alternatives lack compiler/library support.

**Consequences.** The [deterministic CPU-only prototype](experiments/async-model/README.md)
passed on the workstation and `spark`: cancellation/late completion, joined
consumers and registrations, saturated records, partial/early submission,
stale generations, invalid reads and unknown completion. It introduces no
runtime code, public API, wire format or source dependency. It does not prove
multithreaded wakeups, provider behavior, task-tree/coalesced-page-in cleanup,
or capacity-reservation progress. Those remain explicit implementation gates;
question 9's policy was subsequently settled in D-050. Runtime queue/worker counts and
polling policy require implementation measurements; fixture sizes are not
defaults. No changes to D-007's lazy commitment or D-019's completed switching
boundaries follow from this decision.

**Reopen if.** Real M2 GGML/VMM integration cannot satisfy this ownership
protocol, measured scheduler contention warrants partitioning, or explicit
state complexity justifies a bounded coroutine/library layer. Preserve
completion ownership, per-node admission authority and deterministic testing
when changing the mechanism.

## D-047: Correct reasoning wire formats, stateless storage validation and non-streaming response handling  (2026-09-22, status: accepted; amends D-045/D-046)

**Decision.** Following the owner's approval to fix the API review findings:

- Current vLLM and OpenRouter Chat Completions both use `reasoning` for
  reasoning text. `reasoning_content` is a legacy spelling, supported only
  when a pinned older client profile requires and tests it. OpenRouter's
  `reasoning_details` remains the structured round-trip extension.
- Llmpalooza's signed reasoning blocks use the SDK-supported neutral
  `format: "unknown"`; llmpalooza identity and version belong inside the opaque
  signature, not a new `format` enum value or another provider's signature.
  The exact pinned client/provider package must preserve text, signatures,
  ordering and indices through streaming and tool-result pass-back before
  support is advertised. M1 versions the opaque signature representation.
- Stateless Responses accepts `store: false`; omission means false for this
  profile. Explicit `store: true`, non-boolean values, non-null
  `previous_response_id` and conversation references receive a protocol-shaped
  400 before admission. No response retrieval is promised.
- D-045's immediate first event and SSE keepalives apply only to requests
  selecting SSE streaming. Non-streaming requests, including `stream: false`,
  receive one JSON result or protocol-shaped JSON error, with headers held
  until that outcome is known. Never insert SSE events/comments into JSON.
  Each tested client profile records its non-streaming timeout bound;
  unsupported long waits are documented, not hidden by changing transport.
  A server request deadline uses a protocol-shaped 504 error before headers
  and initiates completion-safe cancellation; disconnects also initiate
  cancellation. Neither permits backing reclamation before work completes.
  Pre-admission queue expiry remains D-045's 429. No automatic replay or
  exactly-once inference guarantee follows from a timeout.

**Context.** [Current vLLM documentation](https://docs.vllm.ai/en/latest/features/reasoning_outputs/)
renames `reasoning_content` to `reasoning`. OpenRouter's official provider
[reasoning schema](https://github.com/OpenRouterTeam/ai-sdk-provider/blob/1b22b05352cb0f9243a6c3fdd326038dd3705544/src/schemas/reasoning-details.ts)
and [format enum](https://github.com/OpenRouterTeam/ai-sdk-provider/blob/1b22b05352cb0f9243a6c3fdd326038dd3705544/src/schemas/format.ts)
discard blocks with unknown enum values; its neutral `unknown` value is
supported. Its [stateless Responses contract](https://openrouter.ai/docs/api_reference/responses/overview)
rejects explicit storage requests. The baseline promises both JSON and SSE.

**Consequences.** These rules supersede D-046's custom-format and vLLM-field
wording, and narrow D-045's keepalive rule. The baseline and assessments carry
these corrections and acceptance cases. No runtime compatibility is claimed;
M1 versioning and execution evidence remain ahead.

**Reopen if.** A pinned client cannot preserve neutral-format signed blocks,
or a required client needs stored Responses or different timeout semantics.

## D-046: Adopt OpenRouter's extension vocabulary on the OpenAI-shaped routes; exclude its hosted-routing features  (2026-09-22, status: accepted; extends D-041, D-043 and D-045; reasoning wire spelling amended by D-047)

**Decision.** The owner triaged the [OpenRouter assessment](openrouter-api-assessment.md):

- **Model metadata (accepted).** `/v1/models` entries carry OpenRouter's
  metadata fields: `context_length`, `architecture` (modalities, tokenizer,
  instruct type), `top_provider.max_completion_tokens`, `supported_parameters`,
  `default_parameters`, `per_request_limits` and `hugging_face_id`, with values
  from the artifact, configured limits and the implemented profile only.
  Pricing and uptime are omitted, never invented. M4a's cluster-availability
  view uses the per-model `endpoints` shape: one entry per node or replica
  holding a prepared artifact, `quantization` from the artifact representation,
  `status` from admission readiness. The native discovery document remains the
  authoritative superset.
- **Reasoning and cache reporting (accepted).** Chat Completions accepts the
  `reasoning` request object (`effort`, `max_tokens`, `exclude`, `enabled`)
  and emits `reasoning` text and `reasoning_details` blocks, signed by llmpalooza
  under its own `format` value, alongside or instead of vLLM's
  `reasoning_content` as the profile selects, all under D-043's reasoning
  contract. Usage reports `prompt_tokens_details.cached_tokens` and
  `cache_write_tokens` from real prefix reuse only.
- **Hints (accepted); fallback spelling reserved.** `session_id`, `user` and
  `metadata` are advisory affinity, attribution and retention preferences
  under D-045's signal rules, never conversation identity, retention grants
  or authorization. Alternative-model fallback remains a D-042 design
  suggestion; if it is ever accepted, OpenRouter's `models` array with
  `provider.require_parameters` and `provider.quantizations` is its opt-in
  spelling, with the served model reported. No fallback behavior is
  implemented by this decision.
- **Excluded (rejected).** `plugins`, `transforms`, the auto-router, routing
  suffixes, `provider` preference fields with no local meaning, pricing,
  credits and generation stats. `transforms` and `plugins`
  are rejected explicitly at the wire, never ignored; cost fields are
  omitted, never reported as zero.

**M4.1 Part D amendment (owner, 2026-12-25).** The
[exploration](experiments/m41-fast-mode-exploration.md) found no general
precision setting worth exposing as a fast mode. Remove its backend flag,
companion aliases and Messages speed extension. OpenAI `service_tier`
requests local scheduling priority only. Lower media quality requires an
explicit media choice such as `detail: "low"`.

No "OpenRouter profile" is added; these are spellings on the existing
OpenAI-shaped routes.

**Context.** Owner triage on 2026-09-22 of the owner-requested assessment.
OpenRouter's vocabulary is what most agent clients' "OpenRouter" provider
modes already parse, so adopting it where a gap exists lets unmodified
clients use the feature (D-043). The metadata schema gives D-041's M3
discovery requirement a shape clients already read.

**Consequences.** Delivery: metadata fields ride with M3 discovery, the
endpoints shape with M4a cluster availability, reasoning and cache fields
with D-043's delivery milestone when the ladder is rewritten, hints with the
D-022 session extension. Evidence rule unchanged: a named client run in
OpenRouter mode against a custom base URL (OpenCode is the candidate) with
its version, provider package and configuration pinned before any
OpenRouter-mode compatibility is claimed. `supported_parameters` lists only
what the profile implements; `context_length`, modalities and quantization
come from the artifact and validated support. Pass-back of
`reasoning_details` follows D-043's ordering and immutability rules. M1
versioning names any llmpalooza `format` value. No implementation is claimed.

**Reopen if.** A named client requires an excluded field, OpenRouter changes
the schema under a pinned client version, or fallback is accepted under
D-042 and needs the reserved spelling made concrete.

## D-045: Front-door listener, auth and CORS defaults; admission status and keepalive contract; standard-client signals and alias echo  (2026-09-22, status: accepted; extends D-014 and D-040–D-044; OpenRouter vocabulary in D-046; streaming scope amended by D-047; extension naming in D-062; default ports in D-063; TLS sources in D-065; local management in D-064; the context-compacted release check moved from M3 to M4 in the 2026-09-23 milestone ladder, plan.md; its rule that a non-loopback binding requires credentials amended by the owner's 2026-09-28 note on D-014 and D-097: credentials are optional on every binding)

**Decision.** At the owner's direction after review of the D-040–D-044
documents, the inference front door adopts these public-interface rules:

- **Listeners.** One inference front door per conductor serves `/v1/*`, the
  Ollama `/api/*` profile and read-only discovery on one configurable port.
  The management API is a separate listener, local-only by default (D-014).
  Llmpalooza does not claim port 11434 by default; Ollama-native clients are
  pointed at the front door. `GET /` liveness text and `GET /api/version` are
  served only with the Ollama profile enabled, and `version` reports the
  Ollama release the profile was tested against alongside a field naming the
  real server version.
- **Authentication.** A loopback-bound front door accepts anonymous requests
  until an inference credential is configured, ignoring any placeholder
  credential a client presents; configuring one turns anonymous access off
  unless explicitly re-enabled, after which a request carrying both
  `Authorization` and `x-api-key` must validate on each. Any non-loopback
  binding requires credentials and transport protection. *(Amended
  2026-09-28 by the owner's note on D-014 and D-097: no binding requires
  credentials; the front door listens on loopback and the tailnet by
  default and anonymously on any address configured explicitly, as other
  engines do, and an inference credential is an optional feature, M5's
  optional API key.)* Authorization is
  decided per operation, never by path prefix; an inference credential never
  carries management authority; discovery output is filtered by caller
  authority.
- **CORS and origin checks.** Loopback origins are allowed by default,
  matching Ollama; other origins require a configured list, and a request
  whose `Origin` is outside it is refused before any work. JSON routes
  require `Content-Type: application/json`, so a browser's no-preflight
  request cannot trigger inference or a release. On a loopback binding the
  `Host` header must name a loopback address, the machine's hostname or a
  configured name (the DNS-rebinding guard Ollama applies). A wildcard origin
  is accepted only on a loopback binding with a credential configured, never
  together with anonymous access.
- **Admission outcomes.** Malformed or unsupported requests and context
  exhaustion are 400 in the protocol's error shape, using documented phrases
  where a client acts on them; unknown model IDs are 404; a known model with
  no prepared artifact anywhere is 503 with `x-should-retry: false` and never
  triggers a download; oversized input is 413; exceeded queue waits, full
  queues and budget refusals are 429 with an integer `retry-after` of at
  most 60 s and `x-should-retry: true`; overload or draining is 503 with the
  same `retry-after` bound. A switch, warm or prefill in progress is not an
  error. After headers, failures use the protocol's in-stream error form and
  end without a success marker.
- **Keepalive.** Response headers and the first protocol event are sent as
  soon as a request is validated and admitted, before weights load; then
  keepalives at a pinned interval (`ping` on Messages, SSE comment lines on
  Chat Completions and Responses) through switches and prefill. Long switches
  are never signalled through `retry-after`. Model listing answers from the
  catalog with no I/O and no redirect. Each profile pins its interval and the
  client bounds it stays inside.
- **Standard-client signals.** Advisory only, never conversation identity or
  a retention grant (D-031): Claude Code's `x-claude-code-request-class`
  maps to D-042 priority classes (`auxiliary` is background, the rest
  interactive); `x-claude-code-context-compacted` releases the prior
  continuation with D-041's close semantics, located by affinity through the
  always-sent `x-claude-code-session-id`/`x-claude-code-agent-id` values
  within the caller's scope, a no-op when nothing matches. Both are opt-in
  hint headers on a custom base URL (`CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`,
  v2.1.273+), which the pinned profile sets; absence means default policy.
  `cache_control`, `prompt_cache_key` and comparable fields are retention
  preferences; Ollama `keep_alive` maps to `0` = release the requester's own
  residency lease after its request (eligibility, not eviction, D-007; other
  consumers untouched), positive = advisory retention preference, negative =
  explicit rejection.
- **Model listing and aliases.** `GET /v1/models` serves the Anthropic list
  shape when the request carries `anthropic-version` or `x-api-key`, else the
  OpenAI shape; `GET /v1/models/{id}` returns one entry. Entries name the
  actual model behind an alias. The response `model` field echoes the
  requested alias; the resolved artifact identity travels in a llmpalooza
  response header and in discovery and diagnostics. Extensions use namespaced
  headers on every protocol and namespaced body fields only where the
  protocol tolerates unknown keys; exact names follow M1 versioning.
- **Claude Code profile.** The attribution block is stripped when it arrives
  unchanged as the first `system` entry and consists solely of the block, so
  prefix identity excludes its per-conversation fingerprint; it is never
  logged. Own thinking blocks are
  signed and unverifiable ones rejected with the documented wording; adaptive
  thinking on a non-reasoning model is rejected naming the field; auxiliary
  and background requests alias to the main model by default.

**Context.** The review on 2026-09-22 checked the live Claude Code gateway
protocol page, Codex configuration reference, Ollama FAQ/API references and
OpenRouter documentation. Claude Code's opt-in `GET /v1/models` discovery
(3 s timeout, no redirects, `claude`/`anthropic` ID filter), its 300 s
silence watchdog, its `retry-after` and `x-should-retry` handling, its
opt-in request-class and context-compacted hint headers, its default-on alias
fields and its error-wording recovery paths are all documented and were
missing from the baseline. Codex documents a 300 s stream idle default and 4/5 retries. Ollama
clients send no credentials, probe `GET /` and `/api/version`, and send a
positive `keep_alive` by default; Ollama's server guards loopback bindings
with a `Host` check. Switch latency under D-036 makes time to
first byte the binding client constraint.

**Consequences.** The [baseline](client-api-baseline.md) carries the tables
and per-profile handling; the [capability assessment](api-capabilities.md)
carries the Ollama deployment shape. M1 names the extension headers and
version fields. M3 acceptance verifies every status row, the keepalive rule
through an induced switch, discovery timing, the recovery paths, the
context-compacted release and the anonymous-loopback and CORS defaults.
Anonymous loopback access is a single-owner default under D-014 and vision.md's
multi-tenant non-goal, not an isolation claim. The `keep_alive` mapping is a
documented partial Ollama profile, not lifecycle compatibility. No
implementation, runtime dependency or architecture change is implied.

**Reopen if.** A named client's documented bounds or recovery wording change
under a pinned version, a deployment beyond a single owner's local nodes is
adopted (D-014), or a client requires the resolved identity in the standard
`model` field.

## D-044: Confirm compatible reranking, monitoring and completion APIs; bound specialized scope  (2026-09-22, status: accepted; extends D-043; front-door contract in D-045; decision models over the Jev API made an exception to the classification deferral by D-101)

**Decision.** The owner approved the remaining vLLM API-triage group:

- Reranking later alongside embeddings, using existing `/rerank`, `/v1/rerank`
  and `/v2/rerank` contracts where supported, tested with unmodified retrieval
  clients and validated ranking models.
- Prometheus `/metrics` and compatible health/load queries. Reuse metric names
  only where their meanings match; expose llmpalooza paging measurements separately.
- OpenAI-compatible `/v1/completions`, standard log-probability fields and
  bounded vLLM-compatible token diagnostics for evaluation/completion tools.
- Defer LoRA until a concrete adapter workload needs it. Classification,
  reward and generic pooling remain workload-driven. Generic worker RPC,
  training controls and split-serving deployment APIs are excluded from the
  client baseline; D-043's compatible prompt-rendering endpoints remain in scope.

**Context.** Owner approval completes vLLM API triage. Direct wire compatibility
under D-043 governs; this does not claim every protocol version, model or field
already works. The [assessment](vllm-api-assessment.md) retains failure cases
and per-feature validation requirements.

**Consequences.** Delivery milestones remain to assign when rewriting the
ladder; existing milestone gates are not expanded by implication. Pin each
selected route's request/response/error/stream contract and test actual clients.
Metric compatibility includes units, labels and aggregation semantics, not just
names; unknown measurements are not invented. Limit logprob/token output and
rerank inputs. Raw completions must preserve their templating semantics.
LoRA and classification/reward/pooling are earliest M7 planning after validated
base-model execution and concrete workload demand, not automatic deliverables.
No execution, runtime dependency or architecture change is implied.

**Reopen if.** Named clients require additional contracts or a concrete workload
justifies one of the deferred specialized capabilities.

## D-043: Prefer direct API compatibility; confirm tokenization, constrained output and reasoning contracts  (2026-09-22, status: accepted; extends D-040–D-042; further scope in D-044)

**Decision.** The owner requires direct compatibility wherever practical:
reuse established routes, request fields, response shapes, streaming and error
behavior, verified with unmodified tooling against a pinned version/feature
profile. Llmpalooza-specific features use separate extensions. Document unsupported
features explicitly; matching an endpoint name alone is not compatibility.

The first vLLM follow-up triage group is approved:

- vLLM-compatible `/tokenize`, `/detokenize`, `/tokenizer_info` and compatible
  prompt-rendering endpoints for supported request formats, using the same
  tokenizer/template as inference.
- Standard `response_format` JSON-object/JSON-schema requests and strict
  function arguments, plus vLLM's `structured_outputs.json` request form.
  Begin with a documented schema subset; reject unsupported constraints.
  Regex/grammar extensions are deferred until a concrete client needs them,
  earliest after the validated JSON/schema implementation.
- Protocol-specific reasoning/final/tool fields and streaming, including
  vLLM-compatible reasoning output. Expose thinking controls only where the
  model implements them, advertise capabilities and reject unsupported settings.

**Context.** Owner approval after requesting seamless use of existing tooling,
following the [vLLM API assessment](vllm-api-assessment.md). This is a wire
compatibility requirement, not numerical equivalence to vLLM or adoption of
its runtime/process architecture.

**Consequences.** Assign delivery milestones when rewriting the ladder; no
additional M3 gate is implied. Pin compatibility fixtures and client versions,
including negative/error and interrupted-stream cases. Bound preprocessing,
schema compilation and generated state. Rendering cannot expose unauthorized
server prompt material; structured-output truncation is not successful schema
completion. Reasoning controls remain model-specific, and provider signatures
or encrypted state are never fabricated. Exact profiles and schemas precede
implementation; M1 establishes versioning. Remaining vLLM proposals still
await triage.

**Reopen if.** A required client's protocol cannot be supported without violating
resource/lifetime or privacy invariants, or a protocol revision changes the
selected compatibility contract.

## D-042: Confirm staged multimodal input, MCP management, sharing controls and embeddings  (2026-09-22, status: accepted; extends D-041; image, video and audio file inputs scheduled with their families in M3.5 and M4 by D-101)

**Decision.** The owner approved the second API-triage group:

- Text resources, images and audio files are confirmed input scope, delivered
  incrementally with validated models. Live audio/video is deferred until a
  concrete workload establishes streaming and synchronization requirements.
- An optional MCP management adapter follows the native management API. It
  exposes discovery/status and explicitly authorized actions in a separate
  process; ordinary client tool execution stays outside the inference runtime.
- Application permissions, interactive/background priority, maximum queue
  waits, cancellation and bounded progress events are confirmed for cluster
  sharing within the single-owner workload.
- Embeddings are confirmed later scope with a validated embedding model.
  M4.1 F3 (2026-12-25) extends OpenAI `input` with one-key `text`, `image_url`
  or `file_id` objects, preserving item order. Image inputs require a verified
  vision embedding model. Late interaction uses one matrix per input, with
  each normalized token vector in a separate row of the float response.
  Batch/background inference is deferred until a concrete workload justifies
  its scheduling and storage requirements. Background priority for ordinary
  requests does not imply durable background jobs.

**Context.** Owner approval of the second group in the
[API assessment](api-capabilities.md), completing the requested feature triage.
Input support is earned per artifact/backend; it does not imply media output,
all model families, or production multitenant isolation.

**Consequences.** Delivery milestones for these additions remain to assign
when rewriting the ladder; existing M3/M4/M4a gates are not expanded by
implication. Deferred live audio/video and batch work are earliest M7 planning,
only if their workload triggers fire, not automatic M7 deliverables. Before
implementation, settle versioned schemas, numeric bounds, permissions and
backend/preprocessing evidence. Media/resource processing must stay budgeted;
MCP cannot bypass management authorization; timeouts do not prove consumers
finished. The assessment's optional model fallback, affinity and other details
not in the approved group remain design suggestions, not accepted interfaces.

**Reopen if.** A supported workload requires different modality transports,
MCP roles, durable jobs or isolation beyond the single-owner contract.

## D-041: Add a tested Ollama subset, discovery, continuation close and management jobs  (2026-09-22, status: accepted; extends D-040; further scope in D-042)

**Decision.** The owner approved the first four API-triage recommendations:

- A tested Ollama subset for model listing/details and chat/generation.
  Preload/unload semantics are a separate follow-up, not silently mapped to
  hints. Ollama registry downloads and other model-management compatibility
  are deferred until a named client needs them; earliest work follows the
  basic subset and the relevant native management operation.
- Machine-readable API schemas, supported features and per-model capabilities
  and limits in M3; cluster availability follows in M4a.
- A final-request flag and explicit idempotent continuation release in M4,
  targeting one conversation, preserving independent shared-prefix retention
  and waiting for outstanding consumers before reclaiming backing.
- Download and warm jobs with progress, status, cancellation and retry support.
  Installation succeeds only after verification, preparation and publication.
  Warming remains capacity-constrained; inference never implicitly downloads
  an absent model.

**Context.** Owner approval during API triage, following the documented
[assessment](api-capabilities.md). Listing, model selection, automatic
activation, separate system content, HF imports and optional release already
had confirmed scope. This settles additions to their public API behavior.

**Consequences.** Ollama compatibility is profile-scoped and requires a named
client test; unsupported lifecycle controls fail explicitly. Native memory and
completion invariants remain authoritative. Exact schemas, numeric bounds,
Ollama subset delivery and job delivery milestones remain planning work, not
new M3 gates by implication. Multimodal input, MCP and broader cluster-sharing
extensions remain proposed. M1 versioning precedes implementation; no released
API exists to bump. The assessment records lifecycle races and import/job
failure cases to test before implementation acceptance.

**Reopen if.** A named client requires additional Ollama semantics, or discovery,
close or job behavior cannot preserve bounded admission and completion safety.

## D-040: Serve Chat Completions, Responses and Messages in the M3 baseline  (2026-09-22, status: accepted; follows D-022/D-030; front-door contract in D-045; that baseline is M5's under D-087, after a minimal Chat Completions route at the end of M3)

**Decision.** M3 serves `GET /v1/models`, `POST /v1/chat/completions`,
`POST /v1/responses`, `POST /v1/messages` and
`POST /v1/messages/count_tokens` through the inference front door. The
[client API baseline](client-api-baseline.md) defines the text/tool subset,
JSON/SSE behavior, unsupported-feature policy and required client evidence.
Responses initially uses stateless full-history HTTP/SSE; optional sessions
remain independent. Token counting is included by choice, not because Claude
Code requires it. This planning contract has no released API version to bump;
M1 establishes versioning before implementation.

**Context.** The linked official documentation checked on 2026-09-22 shows
that current Codex requires Responses, OpenCode selects its wire format by
provider, and Claude Code uses Messages. Cursor's BYOK docs describe chat and
server-mediated routing but do not establish arbitrary local-model/tool
compatibility. Its exact custom wire behavior is an explicit M3 validation gap.

**Consequences.** Chat Completions alone cannot fulfill the named-client goal.
All three protocols need schema/stream/tool tests; advertise compatibility only
for executed client versions and configurations. M3 retains its at-least-one-
named-client end-to-end gate, not an all-client compatibility claim. Local-only
operation remains the default; Cursor does not authorize remote exposure.
Unsupported semantic features fail explicitly rather than being silently lost.

**Reopen if.** A required client workflow cannot use this bounded surface via
supported configuration, or client verification establishes another required
endpoint, tool type or transport.

## D-039: Detect canonical QSFP layouts and scan dedicated cluster subnets during setup  (2026-09-22, status: accepted; amends D-038)

**Decision.** Setup explicitly proposes single-node, likely direct pair,
likely direct triangle, and switched/shared-fabric N-node layouts. Count
physical QSFP port groups, not the Spark's two host interfaces per port;
merge addresses into nodes only with verified peer identity. Zero connected
ports suggests single-node only with a complete inventory. One active port
and one reciprocal peer suggests a direct pair; three nodes with two ports
each and reciprocal edges form a triangle. Multiple peers reachable through
one port suggest a shared fabric, including 4+ nodes. Incomplete or conflicting
observations retain a partial graph rather than inventing missing membership.

Under the owner's dedicated-QSFP-network assumption, a setup window scans
existing on-link IPv4 subnets on detected QSFP paths by default, with bounded
probe rate, concurrency, memory, range and time. This replaces D-038's no-sweep
rule. Management interfaces/default routes are excluded; IPv6 uses scoped
neighbor/multicast discovery instead of address-space scanning. Responding
IP/MAC pairs are candidates, never automatic enrollment. ARP can reveal the
same peer MAC through a switch, so a direct cable remains a topology inference
unless independently corroborated. Report observed node counts and scan
coverage separately; silent peers do not become proof of absence.

**Context.** Owner's follow-up on 2026-09-22 specifies single, double-direct,
triple-direct and N-switched patterns and requests subnet scanning for the
dedicated network. [The classifier and scan contract](cluster-design.md#layout-classifier)
turn those patterns into explicit requirements while preserving D-038's
identity and per-port accounting. No additional hardware was available to
validate triangle/switched deployment behavior; no active scan was run here.

**Consequences.** Experimental shared/local TOML schema **v2** adds the
`network.subnet_scan` policy and `initial-v2` limit profile; these supersede
the unimplemented v1 drafts.
Internal transport remains protocol v1. M4a validation covers all four layouts,
ambiguous/partial results and scan bounds. The authority, enrollment, local
admission and failure contracts are unchanged; existing membership never
shrinks automatically when a cable or peer disappears.

**Reopen if.** The dedicated-network assumption is unsuitable for a deployment,
or address allocation/forwarding is needed to make the physical topology
usable. Such provisioning remains an explicit operation outside this detector.

## D-038: Autodetect initial network paths; enroll a configured cluster with fenced control sessions  (2026-09-22, status: accepted; refines D-023 and implements D-037's cluster-design gate)

*Same-day follow-up: D-039 adds canonical layout classification and dedicated-
QSFP subnet scanning; its schema v2 supersedes the v1 draft below.*

**Decision.** Initial setup detects interfaces and candidate peer paths,
particularly the known Spark QSFP layout, and proposes the cluster layout.
The initiating node is the proposed conductor. An explicit enrollment writes
one designated conductor and the approved node identities; later startups
automatically detect and validate paths for those members. Bootstrap discovery
is in M4a scope, as the owner requested. Automatic membership changes,
conductor election and automatic replica placement remain deferred.

A versioned hardware profile groups Spark netdevs by adapter and physical
port metadata, corroborated with PCI/devlink/RDMA information, not by names
or IP conventions. The measured two active PCI paths share one physical
200 Gb/s port; speed is not additive. Generic discovery and explicit
selectors remain available for unrecognized hardware. Detected addresses,
carrier and neighbor entries do not establish peer identity, cabling topology
or authority. Discovery changes no OS networking settings. Existing Sync
configuration is optional evidence, not a prerequisite or a llmpalooza trust store.

Use experimental **TOML cluster schema v1**: a shared membership document with
cluster UUID, revision, designated conductor, enrolled node IDs/public-key pins
and path policy, plus a local identity/credential/listener/limit document.
Configuration changes are explicit, atomic and fail closed on mismatched
membership digests; no hot membership/trust reload initially. Internal
control/response transport uses mutually authenticated TLS 1.3 over TCP with
bounded length-prefixed JSON, protocol v1. Bootstrap mDNS is setup-only and
untrusted; enrollment uses authenticated administrative access or local import.
Remote client binding remains protected under D-014 and the named-client
endpoint design; inference/management still have one front door under D-037.

Conductor epochs are durably monotonic; workers retain accepted epoch floors.
Fresh worker-issued sessions fence prior connections at local admission,
qualify request IDs, and use sequence high-water marks to reject old requests
after bounded result-cache retirement. Reconnect reconciles or cancels old
attempts; changing a transport path never silently replays them. Moving the
conductor requires stopping/fencing the old authority, not winning a timeout.
Ready nodes still grant capacity locally under D-007/D-037. Shared state
hints retain D-031's independent prefix/continuation lifetimes.

**Context.** Owner's request on 2026-09-22: autodetect the initial layout as
much as possible from interfaces, particularly QSFP, given the known physical
configuration. Read-only checks on both Sparks established usable adapter/
physical-port identifiers independent of interface naming; current NVIDIA
port documentation corroborates the grouping. The
[design and evidence](cluster-design.md) records what was observed, what
cannot be inferred, config/transport semantics, initial numeric coordination
bounds and required validation. Those bounds are policy choices, not hardware
measurements or a substitute for question 9's progress policy.

**Consequences.** D-023's discovery deferral now concerns automatic membership
changes, not setup assistance or address/path refresh for known members.
M4a gains a bounded setup workflow without mandatory subnet editing. No
runtime code, cryptographic library, parser dependency, network configuration
change, distributed model support or benchmark result is introduced here.
M1 selects audited native dependencies and packaging/diagnostic conventions;
M4a must validate the protocol catalog, discovery, trust, crash recovery,
backpressure and adversarial cases in the design before claiming support.
M6 transport/collectives and numeric resource-progress guarantees remain
separate. Evolving the experimental schema/protocol requires explicit
versioning; no compatibility with an existing released format is implied.

**Reopen if.** The measured hardware metadata ceases to distinguish shared
ports, an unsupported network needs forwarding or automated network creation,
or membership churn/independent conductor upgrades justify a stronger cluster
control protocol. Preserve explicit trust and node-local memory authority.

## D-037: The conductor is an in-process role; admission authority stays per node  (2026-09-22, status: accepted; resolves D-020's process-location question)

*Cluster-design follow-up (2026-09-22, D-038): the initial configuration,
network discovery and fenced control-session design are now recorded; their
implementation validation remains ahead.*

**Decision.** The configured conductor runs inside its node's native llmpalooza
runtime, including the single-node deployment. It owns the client inference
and management front door, placement policy, bounded request routing, and a
cluster view of node reports. Every node, including the conductor's own node,
retains sole authority over its catalog, capacity commitments, residency
leases, execution and completion. Local dispatch uses the same admission
contract as remote dispatch; it cannot bypass the local budget.

The cluster view represents **separate memory domains**, not a pooled capacity
reservation. It records node/runtime incarnations and report freshness,
capabilities, complete-budget summaries, model-instance placements and
compatible retained-state hints. It also tracks routed attempts and their
node-issued admission outcomes. Reports and placement intent never grant
capacity. A model instance's identity survives partial eviction; a placement
record does not promise residency or state validity.

For M4a, the conductor selects one node for a whole-model attempt, and that
node atomically validates the execution envelope against its live commitments
before admission. It grants, defers within a bounded queue, or rejects; only
its scheduler can acquire residency and start work. Retransmission of an
attempt must not create a second execution. After uncertain dispatch, the
conductor cannot reroute until the original node establishes that execution
never began and can no longer begin. Timeouts, lost acknowledgements and a
lack of streamed tokens do not establish that fact. Started or uncertain
attempts fail explicitly when they cannot be resolved; they are not silently
replayed. Client retries are new requests, not an exactly-once guarantee.

Responses stream back through the conductor with bounded buffering and
backpressure. Cancellation propagates to the owning node; client completion
or disconnect is distinct from resource retirement. A lost node remains an
unknown domain, not reclaimed capacity. Incarnation checks reject stale
commands and reports; reconnect/restart reconciles existing attempts before
new admission. There is no automatic conductor failover, election or stream
resumption in M4a. Replacing the designated conductor requires fencing the
old authority, not just declaring it unhealthy.

**Context.** The next M0 task under D-020 asks where coordination lives and
how admission and placement are represented. An in-process role gives the
single-node runtime the same front door and ownership model as a cluster,
without a second local scheduling authority or a mandatory sidecar lifecycle.
A sidecar would isolate front-door failures and allow separate restarts, but
those benefits do not yet justify the extra process/control boundary for the
primary workload. This is a design choice, not a measured latency claim.

**Consequences.** The conductor is outside per-expert routing and paging;
those remain node-local. Coordination and network buffers count against the
conductor node's budget. A conductor-runtime failure also loses that node's
execution and the cluster front door; other nodes retain responsibility for
safe unwind. [Architecture](architecture.md#conductor-ownership-and-admission)
records the conceptual ledgers, failure rules and required challenge cases.
M6 adds coordinated prepare/commit across per-rank capacity reservations;
this is not a cluster-wide virtual-memory pool or approval of the deferred
mirrored-ledger shortcut. The configured-cluster schema, wire encoding,
restart fencing mechanism, numeric queue/time bounds, async model, and
question 9's capacity-guarantee policy remain their own planning tasks. No
public API, wire format or implementation is introduced by this decision.

**Reopen if.** Front-door isolation, independent upgrades, a conductor-only
host, or measured coordination contention justifies a sidecar. Preserve the
single front door and authoritative local admission if process placement changes.

## D-036: Workload-scoped switching benefit and generation-stall targets  (2026-09-22, status: accepted; specializes D-021 and D-025; M4 workload named in D-055; its M4, M5 and M7 are M6, M7 and M9 under D-087, and its canonical pair first runs in M3 as full swaps)

*Refined the same day at the owner's direction after review: the benefit
comparator, the switch/continuation distinction, which reference arm sets
the floor, a required over-memory configuration, and control matching.*

**Decision.** The owner accepted the following performance targets. These are
acceptance requirements for future measured implementations, not results of
the offline feasibility study.

| Area | Acceptance criterion |
| --- | --- |
| Switching floor, M4 onward | Outward and return switches each take no longer than the fastest correct full-swap reference arm at both median and p95, under the same workload and memory pressure. Include state handling and time to the first returned token. |
| Meaningful benefit, M7 | At least 25% lower median return-switch latency than llmpalooza's own whole-model control with identical state handling at the same budget, on an agreed workload where partial retention is possible, while preserving the outward-switch floor. |
| Generation, M5 onward | Paging adds at most 10% to total generation time over the pinned workload, counting added time to first token on continuation requests; added inter-token gaps are at most 20 ms at p95 and 100 ms at p99, relative to the same execution configuration fully resident. |
| Correctness, every milestone | No skipped selected experts, invalid state reuse, or relaxed numerical checks to meet performance targets. Recompute when restoration is unsafe and include its cost. |

Definitions. A **switch** is a request for a model other than the one that
last executed on the node (D-019); every other request is a **continuation**,
including a new turn on a model whose extents were partially reclaimed. The
**correct full-swap reference** is the fastest reference arm, across the
matched and normal-configuration views (D-025), whose state path is valid for
the workload; a fast but invalid restore cannot set the floor. Cold-storage
and warm-page-cache arms are reported separately; where the pinned budget
lets the reference keep the incoming model's files warm, the warm arm is also
a required floor condition, because D-034's direct I/O gets no page-cache
benefit and that is the condition llmpalooza can lose. The **whole-model control**
is llmpalooza itself evicting complete inactive models under the same budget,
state policy, and workload; it isolates the benefit of extent-level retention
(D-008) from the benefit of state retention.

The targets apply to named supported model/workload/budget combinations, not
arbitrary models or all possible budgets. The named set for each milestone
is fixed before acceptance runs; from M7 it includes at least one
configuration whose library of prepared weights exceeds the node's physical
memory. Smaller budgets may be offered as explicitly slower modes without
claiming target compliance. Favor smooth generation over marginal switching
savings. Retained-state reuse and safe recomputation are reported separately;
a fast but invalid restore cannot set the reference floor or satisfy a gate.

**Context.** The owner accepted the proposed targets after the
[full paging-feasibility study](experiments/paging-feasibility/full-study.md).
Its retention savings and demand-paging stall estimates motivate these
priorities, but do not demonstrate achievement. The measured 25.236-second
Gemma recomputation return is baseline evidence, not a universal fixed deadline.
Qwen's conditional route traces cannot establish a passing result.

The refinements follow from the
[reference cycle](experiments/reference-aba/README.md) and the study. The
reference's restore arm, invalid only for SWA coverage (RE-007), returned in
18.304 s, about 27% below the 25.236 s recompute arm, so a benefit measured
against the reference would credit state retention alone. The
normal-configuration recompute arm returned in 23.377 s, faster than the
matched arm, and warm-cache recompute in 11.215 s, so which arm is "the"
reference must be stated. Reference decode ran at about 27–28 tokens/s on
live full-SWA state and about 46–47 on restored state, cause unisolated, a
difference the size of the gap target. The study's batch-512 prefill touched
83.63 of 128 Gemma experts per layer on average, placing the worst paging
exposure at time to first token rather than after it. Its DeepSeek/Qwen
demand-paging estimate at the single-Spark budget is an 18.221 ms/token
largest-request p95 storage service with no overlap and no kernel or driver
cost, at the gap limit, while eager loading has no modeled misses.

**Consequences.** Before acceptance runs, pin the supported models, numerical
configuration, exact request histories, output lengths, budgets, state policy,
cache conditions, and the minimum trial count per arm for any claimed
percentile. Use the existing reference A→B→A and varied-conversation
workloads where supported; M4's first dense-model implementation needs its own
named, pinned workload and fresh reference measurement. Do not require MoE
support merely to evaluate M4. Name the partial-retention benefit workload in
advance rather than selecting the best result afterward. The Gemma/Ornith pair
is M5's named demand-paging configuration; the canonical two-large-model pair
(DeepSeek V4 Flash and Qwen3.8 Flash Next) is an M7 configuration, where the
estimates say demand paging needs prefetch overlap to meet the generation
limits and eager active-model loading is the expected M5 policy. Both large
models currently show unresolved prediction drift; if neither validates, name
another pair whose prepared weights exceed physical memory rather than passing
M7 on the small pair alone.

The runtime must offer the whole-model control as a selectable policy. Run it
from M4 onward alongside the retained policies so the M7 benefit has a
baseline measured the same way.

Repeat the correct full-swap reference and the whole-model control alongside
implementation tests, interleaving arms within each repetition as the
reference cycle did, and report uncertainty with enough repetitions and token
observations for the claimed percentiles. A percentile from fewer trials than
the pinned minimum is reported without a pass/fail. An inconclusive comparison
does not pass. Choose and record sampling and uncertainty methods before
acceptance runs. Preserve both matched-configuration and normal-reference
views (D-025). The fully resident generation control may require a larger
memory budget; identify that control explicitly, hold execution settings,
token workload, context history, and state provenance (live versus restored)
constant, and do not use it as the same-budget switching comparator. Measure
generation after the first token on switches, counting paging waits during
generation; on continuations, also count added time to first token. The 10%
bound aggregates over the pinned workload's generation phases, not per
request. Measure added token gaps against corresponding gaps in the matched
resident control, not by subtracting two unrelated percentile summaries.
Report bytes moved, peak memory/spill, and prompt tokens reused versus
recomputed alongside timings.

M4 validates the switching floor, M5 adds the generation limits, and M7 must
also demonstrate the 25% return-switch benefit. Correctness remains a separate
required gate throughout. No change is made to the partial-extent eviction,
state-lifetime, or authoritative-routing contracts.

**Reopen if.** Measured supported workloads show these targets require a
product tradeoff the owner wants to change, or a new correct reference changes
the practical comparison. Amend explicitly; never silently loosen a target or
exclude a failing named configuration.

## D-035: Import models into paging artifacts aligned with managed backing  (2026-09-21, status: accepted; specializes D-009 and D-034; on-disk alignment and read coalescing amended by D-056)

**Decision.** Making a model available includes preparing and atomically
publishing its immutable paging artifact and resource index. Source GGUF or
other checkpoints are import inputs; their tensor order and packing do not
dictate runtime reads. Perform lossless layout changes once at import so
stored payloads directly populate the backend's executable VMM layout, with
no CPU payload copying, unpacking, or reshuffling during page-in. Preserve
quantization and numerical meaning unless an explicit transformation is
requested (D-009).

For the initial Spark representation, use **2 MiB aligned payload extents
and whole-extent weight reads**, matching D-033/D-034's independent backing.
Read one or more complete extents per application request; initialize and
store tail padding so even the final extent can be read in full. This is a
chosen artifact profile, not a hardware minimum I/O size. Record the profile,
extent size, and layout version; query provider compatibility before loading
and reject or explicitly re-import incompatible representations. Smaller
kernel/NVMe requests below the application interface do not violate it.

Logical allocation, physical backing/reclamation, and I/O request sizes are
distinct. Suballocate small tensors and state blocks within backing where
compatible; they need not each occupy 2 MiB. A freed suballocation can be
reused within its address/alignment/lifetime constraints, but it does not
return physical capacity while another occupant retains the same VMM handle.
Smaller objects can have independent validity and leases; the containing
backing remains protected by their union. One process owning all models does
not permit a sub-granularity unmap or release. Do not credit reusable holes
as physically released bytes. The whole-extent weight-read policy is chosen
for bulk DMA, not derived as a requirement from VMM granularity.

Immutable weight suballocations follow the imported extent's fixed layout
and content identity. Padding and unused logical slots are not a general
cross-model free pool while that extent remains in use: a whole-extent reload
or integrity check still covers them. General/mutable suballocation reuse
must also respect population/restore footprints and content-generation and
representation compatibility; pointer fit alone is insufficient.

Backing retention is a separate policy from its allocation unit. Normal
paging reuses admitted backing after old consumers complete; it does not
require a release/create cycle per read. Keep useful contents until capacity
or retention policy requires reclamation (D-007/D-033), within the node's
budget and OS headroom. A permanently mapped large slab with software-managed
slots is a valid alternative to independent small handles; a 1 GiB slab can
contain 512 of these 2 MiB stored extents without requiring 1 GiB I/O.
The artifact layout must not freeze that physical-pool implementation.

The owner's large-slab proposal needs an explicit comparison before changing
D-033's baseline: retained small handles versus larger allocations (including
1 GiB) kept mapped and reused through tensor views. Large slabs couple
physical release and constrain relocation; keeping a pool large does not by
itself require large handles. The current
[CUDA VMM API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html)
requires zero `cuMemMap` allocation offset, so arbitrary interior slots of
one large handle must not be assumed independently remappable. Fixed mapped
slots avoid that operation but require the backend, aliases, registrations,
and any captured pointers to tolerate the chosen address/lifetime scheme.
Measure those choices on a real paging cycle, not isolated create/free costs.

**Layout contract.**

- Pack weights used together into contiguous file ranges: layer-local dense
  resources and each routed expert's private weights, subject to the backend's
  executable tensor shapes, strides, and quantization-block rules. Record
  shared/tied resources separately in the dependency closure; do not duplicate
  them into every expert. Padding is not permission to change tensor shapes.
- Pack compatible small tensors into a shared extent where their use and
  lifetimes fit; do not pad every tensor or row to 2 MiB. Shared extents have
  one physical reclamation lifetime and are protected by all consumers. Charge
  all padded backing bytes once, not just useful tensor bytes. Independently
  pageable expert groups must not accidentally share tail backing with
  unrelated experts; immutable and mutable contents never share an extent.
- The index maps model/layer/expert/tensor identity to extent IDs, file/shard
  offsets, logical lengths, stored lengths, relative destination offsets, and
  integrity information covering deterministic padding as well as payload.
  Tensor views and actual addresses are rebuilt at load; serialized pointers
  and CUDA handles remain forbidden. Admission covers the backend's actual
  read ranges, including any required kernel-readable padding. An extent is
  usable only after its full transfer and required validation complete;
  runtime validation must preserve the no-CPU-payload-copy contract.
- Coalesce adjacent missing extents only when file ranges and destination
  ranges permit direct transfer and all destination backing is admitted and
  protected. Disk adjacency alone does not permit one read into scattered
  destinations. Never overwrite resident/live backing to bridge a gap; extra
  prefetch requires its own bounded admission and accounting.
- A known checkpoint working set can be submitted as bounded asynchronous
  batches, with completion tracked per range and consumers released when
  their dependency closure is ready. Independent small operations may overlap
  bulk I/O; interleaving does not guarantee hidden latency. Prioritize required
  reads over speculative reads and background writes, preserve data and
  capacity dependencies, and measure the last required completion/consumer stall as
  well as bandwidth. A barrier waits for required work, not unrelated spill.
- Sparse immutable tables also start with whole-extent reads: row lookups
  resolve to their containing extents, deduplicate misses, and use the loaded
  rows in place. Measure useful bytes versus transferred/resident bytes.
  A smaller-read path requires explicit evidence and a revised validity and
  accounting contract; it is not an automatic exception to this default.
- Mutable prefix/conversation/KV spill remains separate from immutable model
  artifacts. It may use packed extent-sized I/O, but its dirty generations,
  partial tails, shared ownership, expiry, and recoverable-state publication
  require their own M4 policy; optional crash durability remains deferred.
  Never force tiny cache updates into whole-model rewrites.

**Context and limits.** Owner direction following the I/O spike on 2026-09-21.
The [measured file path](experiments/io-path/README.md) supports bulk direct
DMA; it does not measure this model layout. One logical paging artifact may
use indexed file shards. Reuse a known blob container and own the manifest
and resource index; open question 5 still chooses the experimental encoding.
[GGUF's specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
supports tensor offsets and alignment, but changing alignment alone does not
reorganize expert slices inside a tensor. Container reuse does not imply that
an ordinary model loader can execute the repacked representation unchanged.

Layout reduces fragmented application reads within a dependency group; it
cannot make arbitrary routed experts or sparse row requests globally
sequential, nor guarantee physical SSD placement. M0's schema task must show
dense, expert, and sparse-table layouts with padding/read amplification and
the mapping to executable tensor views. M2 proves dense GGML execution and
evict/restore on that layout; M5 proves the MoE mapping. D-018's compatibility
gate remains. No model-level performance or padding budget is claimed yet.

**Reopen if.** Real model layouts incur unacceptable padding/read amplification,
the backend requires a conflicting layout, another provider has incompatible
granularity, or measured workloads justify a different extent/read policy.

## D-034: Direct regular-file I/O into GPU-accessible host VMM on Spark  (2026-09-21, status: accepted; amends D-004's required staging copy; in-place consumption amended by D-081)

**Decision.** Keep prepared artifacts and spill state in regular files. The
preferred Spark payload path is native `O_DIRECT` I/O into host-backed CUDA
VMM allocations that the GPU consumes in place. Use a bounded asynchronous
storage queue; the measured `io_uring` path is the initial implementation
direction. CPU control work submits and completes requests, but weight/state
payloads must not pass through CPU copies. Do not silently substitute a
buffered read or an unverified bounce/copy path when this capability is absent.
Retain a device-VMM/staged-transfer provider option where its DMA path is
validated. Small file metadata is not subject to the payload policy.

This amends the **mandatory staging-copy** part of D-004, not its single
physical budget, explicit network transfers, or lack of native GDS/GPUDirect
RDMA on Spark. Host VMM is managed backing in that same budget, not CPU
offload. Keep D-006/D-033's explicit virtual reservation, physical handles,
mapping/access, and independently reclaimable extents. Query host-VMM support
and allocation granularity; device and host allocation properties are not
interchangeable pool entries. Query file direct-I/O alignment (512 B on the
measured ext4 file), and prepare aligned ranges/tails at import; 2 MiB backing
granularity is not a universal artifact-padding requirement.

**Evidence.** The [I/O experiment](experiments/io-path/README.md), on `spark`
/ GB10 / driver 580.178.04 / Samsung PCIe 5.0 ×4 NVMe, measured **14.903–14.968
GB/s** for direct regular files into host VMM at four 2 MiB requests in flight.
GPU scans of that host backing reached **242.016–242.598 GB/s**, matching
device VMM's **241.869–243.331 GB/s** in the same scan. Direct paths retained
no file page cache; the report summarizes GPU content/negative controls, DMA
bounce tracing, pressure/compute tests, and sustained-read results. Native
GDS remains unavailable on Spark; cuFile compatibility adds no required
capability for this path. Raw block/passthrough/SPDK were not benchmarked:
the sole SSD holds mounted root, and there is no dedicated unmounted device.

**Consequences.** Start with two 2 MiB destination slots for latency-sensitive
loads, up to four for bulk reads: **4–8 MiB of already charged destination
backing**, not an extra staging pool. The baseline two-slot measurement
gave 14.625–14.845 GB/s at 279 µs median completion, versus about 558 µs
at four; eight slots added latency without useful bandwidth here. These are
initial tuning points, not hardcoded queue or extent limits. A staged fallback
needs a separately accounted bounded pool (initial experiment: 4–8 MiB),
allocated only when required, and completion-safe reuse. Scheduler/catalog
locks are never held across I/O waits.

M2 must prove GGML tensor/kernel operation on the chosen host VMM addresses,
plus registration, unmap/remap, reclaim, failure, and cancellation lifetimes.
The scan and transfer spike does not replace that proof. Keep the storage
completion boundary narrow; this does not decide open question 3's overall
executor/coroutine model. An NVMe controller tuning choice is deployment
configuration, not a runtime side effect; the separate interrupt-coalescing
comparison in the report restores the observed original setting.

**Reopen if.** Actual GGML/model kernels regress on host VMM; a target lacks
the required mapping or DMA capability; driver/kernel changes introduce
bouncing; model traces need different request sizes/depths; or a dedicated
raw-device comparison demonstrates a material end-to-end gain worth owning
allocation, metadata, recovery, and tooling below the filesystem. No raw
performance advantage or production tail bound is assumed from this spike.

## D-033: Initial 2 MiB independent VMM extents; reuse backing on demand without a standing free pool  (2026-09-21, status: accepted; retained 2026-09-27 after the retained-backing replay, D-085; implements D-006; amended 2026-10-07: handed-off backing parks still mapped, and a bounded handle reserve)

**Decision.** Start the CUDA provider with one physical allocation handle per
independently reclaimable extent, using the queried minimum granularity:
2 MiB for the measured Spark device-local allocation properties. Keep that
as a provider capability, not a universal core or artifact-format constant.
Larger I/O and scheduling batches may span adjacent extents without making
their physical lifetimes indivisible. Do not assume a subrange of one large
physical allocation is independently returnable to the OS.

Start without a standing cache of unused physical handles (idle free-pool
target zero). When reclaiming eligible contents for an already admitted
load, allow a compatible handle to pass directly to that load after all old
consumers complete, with explicit unmap/remap/access and content-readiness
tracking as needed. This avoids unnecessary release/create work; it is not a
measured end-to-end speedup. Otherwise release unused unmapped handles.
Useful resident contents remain cached according to policy: releasing a
residency lease does not evict them or turn their handles into a free pool.
Any handle held during handoff still counts against physical occupancy.
Never pre-evict useful contents to stock a free pool.

**Evidence.** The [retained microbench](experiments/vmm-microbench/README.md)
ran three times on `spark` / GB10, driver 580.178.04, with the D-032
cross-built toolchain. Minimum and recommended granularity were both 2 MiB.
At 2 MiB, per-run idle medians were 49–53 µs create, 0.50–0.54 µs map,
36–38 µs access, 47–63 µs unmap, and 27 µs release (rounded). Mapping alone
is not the cost of making bytes usable. Larger extents reduce some costs
per byte but make reclamation coarser. All 3,600 measured calls with an
independent 10 ms background kernel returned before its completion event;
this is evidence for this test, not an asynchronous/nonblocking API guarantee.
An unmapped 1 GiB pool retained its footprint and verified contents until
its physical handles were released. OS/CUDA memory snapshots then recovered
approximately that capacity.

**Consequences.** The 2 MiB choice prioritizes fine reclamation at the hardware
minimum as the first baseline, not a proven optimal transfer size. The pool
policy avoids holding empty memory in a workload whose useful cache already
exceeds capacity, while preserving direct reuse when there is an actual
consumer. Mapping calls run outside global catalog/scheduling locks; mapping
completion and data-transfer completion are separate readiness conditions.
SSD throughput, page-in latency, model throughput, memory-pressure tails,
and graph/registration survival are not established by this experiment.

**Reopen if.** The I/O spike or model traces show that larger physical extents,
batched driver operations, or a bounded unused-handle cache improve measured
end-to-end latency enough to justify their occupancy/reclamation cost. Reprobe
when device, driver, allocation properties, or sharing requirements change.

*Amended 2026-10-07 (owner-directed pager work):* a handoff eviction parks
its backing **still mapped** at the outgoing extent's place (lazy handoff,
the node's default). The VMM lane unmaps it there as the first step of the
load that takes it, beside the reads of the loads ahead of it, or of the
release of what no load took; a parked extent loading again takes its own
backing back as it is if no load took it first (the lane takes the newest
kept backing of the class and size, so an extent nonresident again may
still have its old backing mapped at its place until its next load or a
release takes it). Every consumer retired before the eviction began and
neither an EVICTING nor a nonresident extent admits a lease, so invariant 2
holds; occupancy and the charge's move are unchanged. Measured on `spark-b` with the production runtime's swap table
(DeepSeek 0731 + DSpark ↔ Qwen3.8 NVFP4 + MTP, 8K saved context, same binary,
off/on/on/off): the serial evict phase of 1.31–1.94 s (36–52k cuMemUnmap
calls at about 34 µs) falls to 0.04–0.15 s, page-in stays at disk speed, and
swaps fall from 7.89–8.03 to 6.10–6.27 s (to Qwen) and 9.53–9.71 to
8.24–8.40 s (to DeepSeek), every state and continuation exact. The same
day's [VMM batching probe](experiments/vmm-batching/README.md) found one-call
cuMemSetAccess/cuMemUnmap over adjacent 2 MiB mappings no cheaper per extent
(about 32–34 µs each at 1–1,024 extents), cuMemCreate per byte (55–80 µs a
2 MiB, also within one large handle) and serialized across threads, and only
one large handle's access/unmap cheaper (12.5/14.7 µs a 2 MiB at 512 MiB): so
the 2 MiB extent stays, batching is not adopted, and the remaining create cost
is reachable only by reuse or by moving it off the critical path.

*Amended again 2026-10-07 (owner-approved handle reserve):* the VMM lane
keeps a **bounded reserve** of created, unmapped 2 MiB device handles (32,
64 MiB, in the runtime; none in harnesses unless asked), created while the
lane has no command and taken by a map of that class and size before
cuMemCreate; a plain unmap's backing, or kept backing released, refills a
short reserve instead of being released. The node charges the reserve's
full size as one pinned runtime extent before anything pages, so it is never
backing the catalog does not count, and it is released at teardown. This is
the bounded unused-handle cache the reopen condition above names; its
occupancy is fixed and charged rather than reclaimable. Beside it, a live
state's fresh extents are zeroed on the device (`PageSource::zero`,
`DeviceExecution::Zero`) instead of read from the sparse spill file's holes.
Together they cut Gemma3's cold state growth over a 131K traversal from
0.46–0.48 s to 0.29 s with exact output; swaps are unchanged
([report](experiments/vmm-batching/README.md#handle-reserve-and-device-zero-fill)).

## D-032: Validated LLVM 22.1.8 / CUDA 13.4.2 toolchain with C++23 throughout  (2026-09-21, status: accepted; implements D-011/D-012 pins; libstdc++ development files amended by D-059, then replaced by D-060's statically linked GCC 16.2 runtime; the Spark sysroot snapshot replaced by D-070's package-built sysroot; the CUDA pin amended by D-131)

*2026-12-23 follow-up:* `spark-native` (`cmake/toolchains/aarch64-linux-gnu-native.cmake`)
now links with the pinned arm64 SDK's `lld` (`-fuse-ld=lld`) instead of the
host's GNU `ld.bfd`, matching `native` and `cross` for multi-threaded fatbin
linking (5–10× faster links and lower RSS on DGX Spark).

*2026-09-22 follow-up:* the [smoke manifest](experiments/toolchain-smoke/artifacts.json)
now includes matching `libclang-rt-22-dev` packages for amd64 and arm64.
Clang ASan/UBSan passed the CPU-only async-model suite natively on the
workstation and cross-built on Spark. This completes the extracted sanitizer
dependencies without changing the compiler pin; clean M1 provisioning is
still owed.

**Decision.** Start M1 with Clang/LLD 22.1.8 from apt.llvm.org
Noble packages `1:22.1.8~++20260714014902+ca7933e47d3a-1~exp1~20260714135019.80`
(exact hashes for both architectures in the smoke manifest), GCC 13
libstdc++ development/support files
(`13.3.0-6ubuntu2~24.04.1`), libstdc++6/libgcc-s1 runtime
`14.2.0-4ubuntu2~24.04.1`, and glibc `2.39-0ubuntu8.9`. Select CUDA
Toolkit 13.4.2's NVCC, CRT, libNVVM, libnvptxcompiler, and cudart/runtime
development components `13.4.92-1`, with CCCL package `13.3.4.3.1-1`,
for both x86-64 and ARM. Ordinary `.cc` files use Clang C++23; narrow
`.cu` files use NVCC `--std=c++23` with Clang as host compiler.

Cross-build with `aarch64-linux-gnu -march=armv8-a`, an explicit Clang
host wrapper, LLD, and the hashed 2026-09-21 Spark sysroot snapshot (DGX
OS 7.5.0 base / 7.6.0 OTA). Add the 13.4.2 SBSA target headers/runtime
from the pinned packages. NVCC selects `--target-directory sbsa-linux`
and `-arch=sm_121`. The workstation CPU target is explicitly
`x86_64-linux-gnu -march=x86-64`. Keep the native Spark diagnostic
profile (Clang/NVCC with GNU binutils `2.42-4ubuntu2.10`) alongside the
cross path; translate experiment profiles to CMake presets in M1.

**Evidence.** The [retained smoke experiment](experiments/toolchain-smoke/README.md)
records package/snapshot hashes, commands, and checks. A native C++23 CPU
executable passed on the workstation. AArch64 CPU and NVCC/Clang CUDA
objects were built there, linked, deployed over SSH, and passed on `spark`
(GB10 12.1, driver 580.178.04). The native Spark fallback passed too.
Both GPU paths exercised a C++23 `if consteval` host/device function and
checked all 257 results with PTX JIT disabled. The installed CUDA 13.0
comparison passed only with C++20 CUDA; 13.4.2 removes that limit (RE-001).

**Compiler choice.** The [comparison](experiments/toolchain-smoke/compiler-choice.md)
retains Clang for the verified cross-build workflow and LLVM tooling fit.
GCC is a modern, supported alternative, not ruled out by C++23 or CUDA;
no performance comparison was made. LLVM 23 is newer but outside CUDA
13.4's supported host-compiler range. 22.1.8 is the newest compatible
release checked on 2026-09-21. The earlier LLVM 18 smoke is retained as
comparison evidence. Clang continues to use the separately pinned libstdc++.

**Consequences.** Open question 6 is answered for the smoke scope. CUDA
13.x minor-version compatibility allowed this native GB10 test on R580;
new driver features and PTX/JIT paths need separate validation and may
require a driver upgrade. No driver/default-toolkit change was made in
this experiment. These are initial integration pins, not complete C++23
library or backend support. M1 still owes declarative provisioning,
CMake/mise/CI, clean-host/container verification, and the dependency audit.
The copied sysroot is a local input, not a redistributable SDK.

**Reopen if.** A backend needs a newer compiler/library/driver feature,
the target OS changes, or M1 clean setup cannot reproduce the smoke.
Validate native, cross, and Spark fallback paths before changing pins.

## D-031: Shared prompt prefixes and conversation continuations have independent reuse and retention  (2026-09-21, status: accepted; clarifies D-024 and D-030; supersedes D-022's prefix-as-conversation identity; retention policy in D-055)

**Decision.** Prefix matching identifies reusable computation, never a unique
conversation or its lifetime. A system-prompt prefix can be cached and reused
across independent conversations with compatible execution identities.
Shared prompt-prefix snapshots are immutable; mutable continuation state is
isolated per branch/request. A conversation's longer history may itself have
reusable immutable snapshots, but a hit on the shared system prefix does not
identify or authorize reuse of any conversation's suffix.

Shared prompt prefixes and conversation continuations have separate reuse
statistics and retention/expiry decisions within the same bounded node
memory, spill, and metadata budgets. Shared-prefix value reflects reuse
across conversations; continuation value reflects reuse of that particular
history. A hit on the shared prefix does not refresh unrelated continuation
entries. Expiring or releasing a conversation does not itself invalidate the
shared prefix or another branch. Neither class is pinned indefinitely, and
shared physical extents are charged once and protected until all live
consumers retire (D-006, D-007).

**Context.** Owner's clarification during review on 2026-09-21: system-prompt
prefixes must be cached independently from a given conversation because their
reuse assumptions differ. This makes D-024's distinction explicit and
corrects D-030's restatement of D-022's superseded identity claim.

**Consequences.** Cache keys cover the exact rendered token prefix from the
context origin, model/artifact and execution identity, and non-text inputs
when supported; matching system-prompt text alone is insufficient. Restore
only at architecture-supported boundaries. If a longer continuation is
unavailable, reuse a compatible shorter prefix when present and recompute
the remaining supplied history. Before M4, define the two retention policies
and measured defaults. M4 tests cross-conversation prefix reuse, independent
expiry/release, isolated branches, spill/restore, and shared-byte accounting;
details live in [architecture.md](architecture.md#conversation-state-retention).

**Reopen if.** A supported state representation cannot preserve a reusable
prompt-prefix boundary, or measured workloads require another retention
class; preserve the separation of cache identity and conversation identity.

## D-030: Claude Code is a named client; the Anthropic Messages format is in the baseline surface  (2026-09-21, status: accepted; amends D-022; prefix policy clarified by D-031)

**Decision.** Claude Code joins Cursor, OpenCode, and Codex as a named
standard client. Because it speaks the Anthropic Messages API, that format
ships in the M3 baseline endpoint alongside OpenAI-compatible chat completions
and whatever else the named clients need, rather than as a later optional
extension. The `model` field remains the switch signal, and sessions and
hints remain optional. Prefix matching identifies reusable computation,
not conversation identity or lifetime (D-024, D-031).

**Context.** Owner's answer on 2026-09-21 during the M0 feature triage. The
primary workload (D-019) is an agent plus subagents on different models, a
pattern Claude Code fits.

**Consequences.** The M0/M1 endpoint verification task covers Claude Code's
exact endpoint, streaming, and tool-call needs. M3 carries a second
request/response translation, including tool-call streaming. M4's canonical
A→B→A may run through any named client.

**Reopen if.** Claude Code moves to a protocol the baseline does not cover,
or maintaining two formats measurably delays M3, in which case the Messages
format drops back to an M7 extension.

## D-029: Contributions under DCO; REUSE-style SPDX headers and a NOTICE file from M1; SBOM with packaging  (2026-09-21, status: accepted; "CI" checks run in D-061's local gate, and external PRs wait for hosted CI; lint tool, header rules and sidecars instead of REUSE.toml in D-071)

**Decision.** External pull requests are accepted and must carry a Developer
Certificate of Origin sign-off (`Signed-off-by`); there is no CLA. Every
REUSE-covered file has copyright notices and an `SPDX-License-Identifier`
(Apache-2.0 for llmpalooza-authored code, the actual license for incorporated
code), with the corresponding license texts under `LICENSES/`. Commentable
source and documentation files embed this metadata in headers, using
`SPDX-FileCopyrightText` for copyright notices. Uncommentable files may use
`.license` sidecars or `REUSE.toml`. From M1, CI runs REUSE lint for metadata
coverage and a separate check for required embedded headers. A root `NOTICE`
file is seeded in M1 and grown by the dependency audit (D-017). A software
bill of materials is generated when `.deb` packaging lands and is tied to
the build's license profile.

**Context.** Owner's answers on 2026-09-21 during the M0 feature triage,
closing the plan.md item on NOTICE, SPDX headers, and contribution policy.
DCO is the lightest credible sign-off for an Apache-2.0 project and keeps
the barrier low for an externally consumed single-developer project (D-016).

**Consequences.** Merging an external PR still goes through the human commit
gate; agents never merge. A commentable source or documentation file without
its required header fails the separate header check even if REUSE lint finds
metadata elsewhere. REUSE lint alone accepts sidecars and `REUSE.toml`; it
does not enforce embedded headers ([REUSE specification](https://reuse.software/spec-3.3/#licensing-information),
checked 2026-09-21). These checks support, but do not replace, D-017's audit
of the selected dependency closure. The SBOM follows `.deb` packaging rather
than standing as its own deliverable; the provisional ladder places the
first CI `.deb` build in M1.

**Reopen if.** Relicensing flexibility becomes necessary (which would mean a
CLA), or a contributor base needs a maintainer structure that D-016 does not
describe.

## D-028: GGML is the first compute substrate; optional backends are build-time modules, not a runtime plugin ABI  (2026-09-21, status: accepted; amends D-010; EXL3 timing and artifact scope amended by D-052; dispatch ownership amended by D-053; its graph role amended by D-107 (GGML is a kernel source, not the graph))

**Decision.** The first vertical slice (M3) executes on GGML/GGUF with llmpalooza
supplying the buffers behind tensors, so weights and state live in
llmpalooza-owned VMM backing and GGML computes over them. EXL3 kernels are ported
later for the flagship recipes as further build-time backends behind the same
operation contract. Optional implementation modules (D-017) are build-time
modules selected by build profile; there is no versioned runtime C plugin ABI
for separately built backends, and none is planned.

**Context.** Owner's answers on 2026-09-21 during the M0 feature triage;
settles the direction of open question 4 (the checkpoint, quantization, and
numerical reference remain that question's task). GGML is MIT, torch-free,
has a C API and broad quantization and tokenizer coverage, and matches the
llama.cpp reference engine and the owner-provided GGUF candidates for the
reference spike (plan.md); the MiaAI-Lab reference recipes are EXL3 and
torch-bound. The C ABI row (ideation §14) was
rejected outright: a removable boundary is a build-profile property, and
freezing a plugin ABI before a real backend exposes its requirements was the
risk the row itself named.

**Consequences.** The M2 early backend integration proof runs GGML on
llmpalooza-owned memory with explicit workspace and completion tracking; if
GGML's allocator or scheduler assumptions cannot be met that way, this entry
is the first thing to reopen. The operation contract is finalized from that
proof. The immutable artifact data follows GGML's tensor formats, re-packed
into aligned extents (open question 5). The copyleft-disabled profile is a
build profile that omits optional modules; license and notice reporting is
per build, not per loaded plugin. A later Metal, ROCm/HIP, or Vulkan port is
mostly a memory-provider job (D-026), since GGML already has those backends.

**Reopen if.** The M2 proof shows GGML cannot run on externally owned backing
without a fork; the flagship recipes need kernels GGML cannot host; or an
out-of-tree, differently licensed backend must load without rebuilding the
core.

## D-027: Users install through native package managers; a signed apt repository for Spark first  (2026-09-20, status: accepted; installed layout in D-063; the M7 packaging scope moved to M8 in the 2026-09-23 milestone ladder, plan.md, and M8 is M10 under D-087; core-only default install amended by D-080; an OCI image built from the `.deb` added as a secondary distribution by D-098)

**Decision.** The user-facing installation path is the platform's package
manager. For DGX Spark that is apt with a project-hosted, signed repository
serving arm64 packages. The developer setup path (mise, project-owned SDK
provisioning, D-012) is separate and is not what users run. Other package
managers follow their platforms (D-026) if and when those are targeted.

**Context.** Owner's direction on 2026-09-20 during M0 triage, noting it
matters little at this stage but should be targeted.

**Consequences.** Packaging is real M7 scope, not an afterthought: a systemd
unit, a non-root service user, an FHS layout (configuration under `/etc`,
state and artifacts under a configurable data directory), an upgrade path
that drains before restart, and package dependencies that express the CUDA
and driver requirements without conflicting with NVIDIA's packages. Optional
copyleft modules can ship as separate packages in a separate repository
component so the default install is the core and enabling a module is an
explicit user action, mirroring D-017; whether to do it that way is a
proposed row. Filesystem and service layout should be settled before the
endpoint lands in M3 so paths do not move later. Repository hosting and
signing keys are an M7 decision.

**Reopen if.** The primary platform stops being Debian-based, or users need
container-only distribution instead.

## D-026: NVIDIA and DGX Spark first; keep the memory, paging, and transport boundaries portable when it costs nothing  (2026-09-20, status: accepted; discrete NVIDIA GPUs and Apple silicon's later scope in D-082; order of ports (Apple, Intel, AMD) in D-110)

**Decision.** The primary target is NVIDIA hardware, DGX Spark first. The
base concepts apply to Apple silicon and AMD equivalents on single machines,
so where abstracting paging, memory, and RDMA or transport operations adds no
complexity and no performance penalty, do it: the core (catalog, ledgers,
reservations and leases, eviction policy, scheduler, conductor, artifact
index, sessions) contains no vendor types; device memory and transfer
operations go through narrow provider interfaces, with CUDA VMM as the first
and only implementation; platform properties (unified memory, VMM
granularity, direct storage path, RDMA) are probed capabilities, not
constants. No work is done for other platforms until there is demand and it
makes sense, and nothing is sacrificed on NVIDIA to enable them.

**Context.** Owner's direction on 2026-09-20 during M0 triage.

**Consequences.** The deterministic fake backend and the CPU-only build are
the portability guardrail: the core builds and its tests pass with no vendor
SDK present. Compute kernels are per-platform by nature and are not
abstracted beyond the backend operation contract; a substrate that already
runs on several platforms would make a port mostly a memory-provider job,
which is a consideration for open question 4. The artifact's canonical form
stays platform-neutral; vendor layouts are optional alternatives (D-009).
Unified memory as one budget (D-004) generalizes to Apple silicon and AMD
APUs; if it costs nothing, the ledger keys by memory domain so a
discrete-GPU platform is a data difference rather than a redesign. Each
platform's memory and transfer APIs are verified when a port is actually
considered, not now.

**Reopen if.** An abstraction is measured to cost performance or clarity on
NVIDIA (NVIDIA wins), or a port is undertaken (which gets its own decisions).

## D-025: Measure the switching baseline once the reference runs  (2026-09-20, status: accepted; amends D-021; acceptance targets specialized by D-036)

**Decision.** Artifact size divided by measured read bandwidth remains a
first-cut M0 estimate. Once the pinned reference setup runs, measure an
end-to-end A→B→A cycle on the target, including state save/restore or
recomputation, unload/load, and time to the first returned token. M4's
switching gate uses this measured baseline for the same workloads and memory
budgets; estimates alone do not establish the "never worse than a full swap"
claim. Report cold storage, warm OS cache, and warm residency separately.

**Context.** The owner approved the review's planning improvements on
2026-09-20. Transfer bandwidth alone does not describe the user's wait.
[llama.cpp's server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
describes model routing and slot prompt-cache save/restore; verify these on
the pinned build and checkpoint and include applicable reference
optimizations. Do not assume a reference must lose all conversation state.

**Consequences.** D-021's performance floor and scope-sizing purpose remain.
Its exemption from benchmarking the full-swap baseline is superseded. The
reference A→B→A experiment is an M0/early-M1 deliverable, reused by M4;
record unsupported state paths instead of inventing support. Matched and
normal-reference configurations remain separate views under
[the comparison protocol](architecture.md#performance-evidence).

**Reopen if.** The selected reference cannot execute a comparable cycle;
record the limitation and select another validated comparator before making
the corresponding performance claim.

## D-024: Conversation reuse is bounded; prefix identity does not imply session lifetime  (2026-09-20, status: accepted; amends D-019 and D-022; independent prefix retention clarified by D-031; retention policy in D-055)

**Decision.** For clients that resend their history, prefix matching finds
reusable computation. It does not establish a unique conversation, whether
the user has finished, or whether they will return. Retained state between
requests has explicit memory and spill budgets and an expiry policy. A valid
retained prefix resumes from resident or spilled state; when that cache is
absent, expired, incompatible, or invalid, recompute from the supplied history
and report the cache miss. Never claim state reuse when reconstruction ran.

State needed by admitted work, including an internally suspended request,
stays protected by D-007's progress and lifetime rules. Cache expiry cannot
discard that state. If a request lacks the history needed for reconstruction,
unavailable state produces an explicit error; never continue from partial or
unrelated history. Optional session IDs and release hints do not confer
unbounded retention or relax cache-compatibility checks.

**Context.** The owner approved the review's planning improvements on
2026-09-20. A library and its conversations can outgrow both RAM and spill
capacity. Two conversations can share a prefix and then branch. D-019's
preservation goal needs a bounded retention contract, and D-022's prefix
identity needs to be distinguished from explicit session identity.

**Consequences.** Cache identity includes the artifact/model identity,
relevant execution and state-layout configuration, and the exact processed
prefix, including non-text inputs when supported. Reuse shared prefixes
without allowing one branch to mutate another's state. Architecture-specific
adapters declare valid restore boundaries. M4 proves both retained-state
resumption and correct fallback after expiry or cache loss. Set retention
defaults and limits before M4 from measured state sizes and the target
budget; no numeric defaults are chosen here. Details live in
[architecture.md](architecture.md#conversation-state-retention).

**Reopen if.** A client needs a durable server-side conversation without
resending history; define a separate persistence contract and resource
guarantee before promising that behavior.

## D-023: Cluster topology is discovered or configured, never baked in; one conductor; replicas allowed  (2026-09-20, status: accepted)

*Discovery refinement (2026-09-22, D-038): interface/bootstrap discovery and
path refresh for enrolled nodes are initial scope; automatic membership
changes and election remain deferred.*

*Delivery clarification (M0 review): the M0/M1 design obligation below is met
by configured membership, one configured conductor, and capability/health
probes. This is the M4a implementation path. Automatic discovery, election,
and replica delivery follow the explicit revisit triggers in
[plan.md](plan.md#deferred-delivery-and-proposals); those mechanisms do not
block M0/M1. The topology and replica scope remains unchanged.*

**Decision.** The application never hardcodes node names, counts, or roles.
Cluster membership and per-node capabilities come from configuration and
discovery at runtime. There is always exactly one conductor, the single point
of entry, designated by configuration or election, which runs the placement,
routing, and admission role described in D-020. When concurrent demand on a
small model justifies it, the same model may run as multiple replicas on
different nodes; the conductor balances requests across them while keeping a
conversation's state on one replica (session or prefix affinity). The
hostnames `spark` and `spark-b` in these docs describe the owner's
environment only.

**Context.** Owner's clarification on 2026-09-20: the node names are personal
configuration; discovery and configuration should be dynamic and flexible;
there will always be a single conductor and point of entry; multiple copies
of a busy small model should be allowed.

**Consequences.** D-020's "coordinator" is this conductor, and its mention of
the master node's hostname is environment, not design. Cluster configuration
format, discovery mechanism, conductor designation, health and membership,
and per-node capability probing are M0/M1 design items. Replicas add a
load-balancing and affinity dimension to placement; the catalog stays per
node. Code, tests, and docs use role names (conductor, node), never the
owner's hostnames, except in the environment inventory.

**Reopen if.** A deployment needs multiple entry points (federation), which
would revisit the single-conductor rule.

## D-022: Standard web-API compatibility is the baseline; sessions and hints are optional extensions  (2026-09-20, status: accepted; prefix-as-conversation identity superseded by D-024 and D-031; named clients amended by D-030)

**Decision.** The inference API works out of the box with existing standard
web APIs and clients; the owner named Cursor, OpenCode, and Codex. The
`model` field of a standard request is the switch signal. For standard
clients, which resend the whole conversation and carry no session ID,
conversation identity comes from prefix matching (prefix-cache identity).
Optional extensions for cooperating clients, all ignorable by standard ones:
an explicit session or conversation ID, an explicit release, and next-model
or warm hints.

**Context.** Owner's answer on 2026-09-20 during M0 triage. Resolves
features.md open question 8.

**Consequences.** OpenAI-compatible chat completions is the minimum surface;
the exact endpoint set the named clients need (Responses API, Anthropic
Messages format, streaming and tool-call details) is verified against their
current documentation in M0/M1 and recorded as a follow-up. Prefix-cache
retention with spill and restore across switches is the baseline mechanism by
which conversation state survives, because standard clients would otherwise
force a full re-prefill. The management API stays separate and local (D-014).
Clients talk to the conductor's endpoint (D-020, D-023).

**Reopen if.** The named clients move to a protocol the baseline does not
cover.

## D-021: The switching bar is "never worse than a full swap"; seamless is the goal  (2026-09-20, status: accepted; baseline measurement amended by D-025; acceptance targets specialized by D-036)

*Comparator datapoint (2026-09-21): Athena's Engine, a closed-source engine
for GB10, reports a 46 s measured full swap, including a session checkpoint, between DeepSeek V4 Flash and
Qwen3.8 Flash Next on one node (creator-reported). D-025's own measured
baseline still governs; this number only makes the floor concrete.*

**Decision.** The minimum acceptable behaviour for a model switch is that it is
no slower than today's practice of suspending one engine instance and
instantiating another, a full unload and load, while adding management
convenience. The goal is as fast and seamless as possible. The full-swap
baseline is estimated from artifact size and measured read bandwidth, not
benchmarked separately, because being slower than it would take effort.

**Context.** Owner's answer on 2026-09-20 during M0 triage.

**Consequences.** The paging-feasibility spike quantifies how much partial
retention and expert paging gain over a full swap and where expert paging
earns its complexity; it adjusts M4/M5 scope rather than gating the
project's viability. M2's prerequisite softens accordingly. Benchmark
reporting still includes switch and switch-back latency and bytes moved.

**Reopen if.** A competing approach raises the practical floor well above a
full swap.

## D-020: The coordinator orchestrates the Spark pool: placement, routing, and time-slicing versus concurrency  (2026-09-20, status: accepted)

*Process-location follow-up (2026-09-22, D-037): the conductor is a role
inside its node's runtime; node-local admission remains authoritative.*

*Terminology and scope note, same day (D-023): "coordinator" is the conductor
role; the hostname below is the owner's environment, not application
configuration. Topology is discovered or configured.*

**Decision.** The master node (`spark`) runs the coordinator, which
orchestrates the whole pool: it decides which models, or parts of models, run
on which node; routes each request to the node running that model when the
whole model lives elsewhere; and admits work cluster-wide. When a supported
placement fits the working sets and complete execution envelopes within each
node's budget, models run concurrently with no paging. Aggregate pool capacity
alone is insufficient: unsharded models must each fit on their assigned node.
When no such placement fits, execution is time-sliced; that is the
v0 policy under contention. Concurrency when it fits is required soon after
v0, not deferred to the last milestone.

**Context.** Owner's answers on 2026-09-20 during M0 triage: time-slicing
first but concurrency soon, and the coordinator should make optimal cluster
decisions, placement preferred.

**Consequences.** Node placement is the first two-node capability, ahead of
sharding; the ideation §12 prepare/commit protocol applies to sharded models,
while placement needs only the network. D-005 is unchanged: one execution
process per node; the coordinator is an additional role on the master, and
whether it lives inside that runtime process or a sidecar is an M0 decision.
The inference and management APIs have a single front door on the
coordinator. Capacity accounting is per node with a cluster view. Under time
slicing, question 9 reduces to one active phase per node plus suspended
state. The ladder rewrite places concurrency-when-it-fits around M4/M5.

**Reopen if.** A third node type or a multi-user deployment changes what the
coordinator must balance.

## D-019: Primary workload is one user switching among a library of models, with conversation state preserved  (2026-09-20, status: accepted; retention bounds amended by D-024)

*Switch-boundary clarification (M0 review): the quiescent switch below is a
scheduler-established handoff. A request for another model signals intent;
the scheduler confirms the relevant GPU, I/O, and network completions before
releasing residency leases or reclaiming backing, preserving suspended live
state under D-007. Request arrival alone changes no reclamation eligibility.*

**Decision.** The workload llmpalooza is optimized for first is a single user, or
a single user's agent plus subagents, switching automatically among a library
of models that is larger than memory. A conversation spans minutes to hours,
and the main model is expected to resume after a subagent on a different
model finishes. Models are time-sliced rather than run simultaneously
(TDMA-style): two models execute concurrently only when both resident sets
fit in RAM. The headline metrics are therefore switch latency (a request for
model B arrives while A is resident, to B's first token), switch-back latency
(A resumes with its conversation state), steady-state decode parity with an
all-resident run, and the size of the library that stays warm enough.
Multi-tenant fairness and mixed-traffic throughput are secondary.

**Context.** Stated by the owner on 2026-09-20 during M0 triage, sharpening
ideation §1's "one large model plus smaller models handling mixed traffic."

**Consequences.** Model switches are explicit quiescent points, which the
scheduler can use as eviction and lease boundaries. Preserving a suspended
conversation's KV or equivalent state across a switch (residency, spill to
SSD, or reconstruction) matters as much as retaining weights, and a
session or conversation is a first-class scheduling entity with
suspended-versus-finished state. Requests name the next model, so prefetch of
the incoming model's core can overlap the outgoing model's last steps, and
clients may hint upcoming use. With two nodes, placing the subagent's model on
the other node is a legitimate alternative to paging. Steady-state expert
paging during decode must be rare; its value is in resume and warm-up, not
per-token streaming. The feasibility spike's trace is an agent session with
model alternation and long context, not a mixed-traffic benchmark.

**Reopen if.** The project targets multi-user serving, where fairness and
throughput under contention would move up the priority list.

## D-018: Experimental artifacts before compatibility guarantees  (2026-09-20, status: accepted; amends D-009; v0 encoding in D-056; pre-release compatibility policy superseded by D-121, 2026-10-17)

**Current policy (D-121).** Until the first version ships, migration and
backward compatibility are not requirements, even after the execution evidence
below exists. Change formats and regenerate or re-import artifacts as needed
for the better architecture; retain source provenance and validate the results.

**Decision.** M0 chooses an experimental artifact encoding and layout ABI for
bring-up. Every artifact still declares its format and layout versions and
passes the validation, integrity, and atomic-publication requirements of
D-009. Unsupported versions are rejected explicitly; experimental status
never permits guessing a layout or bypassing validation.

Compatibility guarantees wait until a small dense model and a small MoE have
each exercised import, resident execution, eviction, and restoration with
numerical checks. After that evidence, record which versions remain readable,
whether changes require migration or re-import, and how users are notified.
Until then, mark artifacts experimental and document that a format change may
require re-import. Keep the source checkpoint available; never silently
overwrite or reinterpret an incompatible artifact.

**Context.** The owner requested the scaffold review fixes on 2026-09-20.
Choosing a durable compatibility contract before a real backend exercises
the layout risks preserving mistakes. D-009's prepared-artifact and
untrusted-input rules remain in force; only the schema maturity schedule is
amended.

**Consequences.** M3 through M5 validate the experimental format. M1 defines
version identifiers and rejection behavior; format changes remain versioned
decisions under D-016. A stable format is not an M0 exit requirement and is
not implied merely by completing a milestone.

**Reopen if.** External artifact consumers need compatibility guarantees
before both model paths have been validated; that requires an explicit
narrower contract and its own evidence.

## D-017: Dependency policy distinguishes incorporated code, tools, and platform runtimes  (2026-09-20, status: accepted; supersedes D-015; optional modules shipped by default under D-080; 2026-09-28: D-088 amends the core allowlist, admitting Unicode-3.0 for data derived from Unicode's data files, not code; 2026-09-28: D-091 admits every permissive license to the core without a decision of its own, subsuming D-088's admission)

**Decision.** Llmpalooza-authored code remains Apache-2.0. Classify dependencies
by how they are used, and audit the full selected build, including its
transitive dependencies:

- **Incorporated implementation.** Imported source, headers, generated code,
  and linked implementation libraries in the core retain the D-015 allowlist:
  Apache-2.0, BSD-2-Clause, BSD-3-Clause, MIT, or MPL-2.0. MPL file-level
  obligations still apply. Other licenses default to fully removable optional
  modules, explicitly selected and reviewed for compatibility. Being optional
  does not establish permission to combine or distribute a component.
- **Build tools.** Compilers and general build utilities executed during
  development are recorded under their own licenses. Their executable's
  license does not automatically classify the output. Audit any code,
  templates, headers, or runtime support incorporated into that output under
  the implementation or platform category. Optional backend importers and
  generators remain part of that optional module's dependency closure.
- **Declared platform dependencies.** The default build may use the selected
  platform's C library (initially glibc), libstdc++ and required compiler
  support runtimes, and the NVIDIA driver/CUDA SDK components needed by its
  selected CUDA backend. This exception covers their normal interface headers
  and runtime use, with applicable license exceptions and vendor terms
  recorded. It does not admit arbitrary kernels, copied samples, model
  adapters, or other implementation libraries as platform dependencies.

Each selected component needs a provenance record identifying its role,
exact version, applicable license/exception, linkage or use, and any shipped
files, notices, source, or redistribution obligations. Platform classification
is not a blanket approval of every bundled SDK component or permission to
redistribute it. Unknown or incompatible terms block inclusion. Extending
the platform exception to another dependency family requires a new decision.

**Context.** The owner requested the scaffold review fixes on 2026-09-20.
D-015's unrestricted wording excluded dependencies already required by
D-010 and D-006. [libstdc++ uses GPLv3 with the GCC Runtime Library Exception](https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html);
[CUDA components have NVIDIA and component-specific terms](https://docs.nvidia.com/cuda/eula/index.html).
These sources were checked on 2026-09-20; adoption still checks the exact
pinned components and their applicable terms.

**Consequences.** The copyleft-components-disabled profile excludes optional
implementation modules and their source, headers, generators, generated code,
and binaries from both fetching and building. It may use the declared tools
and platform dependencies above. Its audit reports those dependencies
separately and does not describe the entire deployment as permissive-only.
Optional modules remain removable without losing the scheduler or allocator;
their enabled builds ship matching notices and source obligations. Every new
dependency's handoff records its category and, for implementation code, tier.

**Evidence.** The [MiaAI-Lab/ExLlamaV3 inventory](licensing.md) (2026-09-22)
records pinned file-level declarations, unresolved modification provenance,
verified upstream MIT headers, and AGPL network-source obligations. It does
not approve incorporation or change this policy.

**Reopen if.** A selected component's actual terms cannot be met, or the core
allowlist or declared platform dependency families need to change.

## D-016: Externally consumed project — mandatory review pass and evidence-carrying handoffs  (2026-09-20, status: accepted; supersedes D-001; versioning and changelog in D-062; its sole-committer rule amended by D-075; review criterion clarified by D-121, 2026-10-17)

**Decision.** Llmpalooza is a single-developer project intended for external
consumption, so the process is heavier than the lean personal-project default.
Unchanged from D-001: AI agents implement from the docs; the human directs,
decides, and is the sole committer; the `docs/` set is long-term memory and
`AGENTS.md` stays lean. Changed:

1. Every change gets a review pass by a separate agent with fresh context
   before handoff, hunting real defects; findings are fixed and re-verified.
2. Changes in blast-radius areas (memory manager and pager invariants, VMM
   mapping and staging, on-disk formats for artifacts and spill, import of
   untrusted checkpoints, management API security defaults, license and
   provenance records, public interfaces) get the heavy path by default: an
   adversarial challenge pass plus fix/verify rounds.
3. Handoff notes carry evidence: which checks ran on which host, test
   results, measurements with provenance. Nothing is handed off with failing
   or silently skipped checks.
4. Behaviour changes come with tests, or the note says why not.
5. Public surfaces (artifact format, management API, CLI, configuration) are
   versioned and their changes get decision entries.
6. Docs that describe capability (README, support matrix) are release
   artifacts; overclaiming is a defect a reviewer flags.

**Context.** Owner's M0 triage answer on 2026-09-20: single-developer, but
meant to be externally consumed, so more rigorous than the lean process used
for personal projects. D-001 had assumed no external users. The loop is
spelled out in [workflow.md](workflow.md).

**Consequences.** Slower per-change turnaround, accepted. The human may
explicitly waive the review pass for a specific trivial change; agents never
waive it themselves and never downgrade a heavy-path change. Versioning,
changelog, and release conventions are decided in M1 and recorded here.

**Reopen if.** The project stops being a public deliverable, or a contributor
base makes a different structure (CI-enforced review, maintainers) more
appropriate.

## D-015: Dependency license tiers — permissive in the core, any license as an optional module  (2026-09-20, status: superseded by D-017)

**Decision.** Any license is allowed somewhere in the tree; the license decides
where. Dependencies and imported code under Apache-2.0, BSD (2- and
3-Clause), MIT, or MPL-2.0 may be used in the **core**, which is what the
default build and the copyleft-components-disabled profile produce. Code under
viral copyleft licenses (AGPL-3.0, GPL, and similar) may appear only in
**optional modules or plugins** that a builder or user explicitly chooses to
include. Parts of the tree are expected to carry optional AGPL code from the
start. Licenses not on the core list (LGPL, EPL, CDDL, source-available
licenses, and anything else) default to the optional tier until the owner
adds them to the core list by a superseding entry.

**Context.** Owner's M0 triage answer on 2026-09-20, refining D-002. The
original-code license is Apache-2.0 (D-003).

**Consequences.** Each imported unit's tier is recorded with its SPDX
identifier and provenance record. MPL-2.0 is file-level copyleft: its files
may live in the core, but modifications to those files stay under MPL-2.0 and
that obligation is tracked, not waived. Enabling an optional copyleft module
changes the license terms and notices of the resulting build, so the build
reports which profile it is and ships matching notices (ideation §17).
Optional modules need a real boundary (build-time module or runtime plugin)
that removes them completely, including headers, generated code, and
transitive dependencies; the mechanism is still a design question in
[features.md](features.md). Every merge of a new dependency states its tier
in the handoff note.

**Reopen if.** A core capability can only be met with a viral-licensed unit
(a product-scope decision to make explicitly), or the owner extends the core
list.

## D-014: Local-first management and privacy defaults  (2026-09-20, status: accepted; TLS certificate sources in D-065; local management authority in D-064; authentication optional on every inference binding, the tailnet and explicit addresses included, by the owner's note of 2026-09-28 below and D-097)

**Decision.** The management API binds to local interfaces by default. Remote
access requires authentication and transport protection. Prompts and KV/state
contents are not logged by default; diagnostic events use opaque request IDs
and aggregate routing information unless detailed capture is deliberately
enabled for a session. Spill files are protected and their retention is
explicit.

**Context.** Stated by the project owner in ideation §13.

**Consequences.** Detailed traces are opt-in per capture. Spill-file location,
permissions, and lifetime are part of the storage design, not an afterthought.
Any remote dashboard needs an authentication story before it ships.

**Owner's note (2026-09-28, with D-097; confirmed by the owner that
day).** Authentication is not required on any binding of the inference
endpoint: llmpalooza does what other engines do. Ollama, llama.cpp's
llama-server, SGLang and LM Studio serve without authentication by
default, and llama-server and vLLM offer an optional API key. The
inference endpoint listens on loopback and the tailnet by default (the
tailnet's WireGuard, membership and ACLs decide who reaches it), and a
binding the owner configures on any other address, all interfaces
included, needs no credential either; the runtime says at every start
which listeners are served without authentication, as information, not
as an error. Credentials are an optional feature, an M5 item (an optional
API key, as llama-server and vLLM have), never a precondition for a
binding. The rest of this entry (management local by default, no prompt
or state logging, protected spill files) is unchanged.

**Note (2026-10-03, D-105).** Spilled state may now outlive the process:
conversations wholly on disk are kept across a restart in files created
owner-only (found with other owners or modes they are used, D-105 as
amended on 2026-10-09) whose records hold their tokens, so prompt text and
KV state stay on disk while the service is stopped, until its next start
enforces their retention (D-105 states the exposure). `[memory] keep_across_restart =
false` restores the earlier lifetime (nothing outlives the process), and
purging the package removes the default spill directory's kept files.
Nothing is logged of them but counts.

**Reopen if.** A deployment model beyond a single owner's local nodes is
adopted.

## D-013: Reuse existing implementations selectively, under their actual licenses  (2026-09-20, status: accepted)

**Decision.** Existing inference projects (vLLM, llama.cpp/GGML,
ExLlamaV3/EXL3, FlashInfer, CUTLASS/CuTe; Ollama for product-facing lifecycle
behaviour only) are sources of algorithms, kernels, model semantics, and
numerical test references. Compatible implementation units are reused under
their real licenses with provenance recorded. No single project's execution
architecture, allocator, or scheduler is adopted as llmpalooza's. Rewriting or
translating copied code does not erase its provenance; "reference" is not a
relicensing mechanism.

**Context.** Ideation §1 decided-direction row "Reuse", §10, §17.

**Consequences.** Every imported unit carries source URL, immutable revision,
license, and a modification record. A reused kernel comes with its
assumptions (layout, quantization, workspace, dispatch); reuse the unit, not
an isolated benchmark winner. No rewrite-to-own without a measured need.

**Reopen if.** A reused unit's license cannot be honoured in a shipped
profile, or a native rewrite is justified by measurement rather than
ownership.

## D-012: Declarative, pinned toolchain provisioning via mise plus project-owned SDK manifests  (2026-09-20, status: accepted; provisioning split refined by D-049; source-dependency mechanism in D-057; "CI" checks run in D-061's local gate)

**Decision.** Tool setup, environment selection, and tasks are declared in a
checked-in `mise.toml` and `mise.lock`. The full LLVM / CUDA / AArch64 SDK is
provisioned by project-owned scripts driven by a toolchain manifest and an
artifact lockfile, with native Ubuntu setup and a reference dev container
sharing the same provisioning logic. Setup is idempotent, previews machine
changes, and never silently changes system default compilers, GPU drivers, or
security controls, accepts model licenses, or downloads optional copyleft
backends without the selected build profile allowing them. Pins are chosen
only after an end-to-end native/cross/CUDA smoke test passes; agents never
invent them.

**Context.** Ideation §1 row "Setup", §16. The C++ source-dependency mechanism
is explicitly a separate, still-open decision; mise is not chosen as a
replacement for every library dependency tool.

**Consequences.** Toolchain identity is reproducible and reportable (a
`doctor` command). Build-only setup requires neither a local GPU nor Spark SSH
access; remote tests require explicit target selection. CI pins the reference
container by digest and records the target driver separately from toolkit
and library versions. Host tools are built separately so an ARM build-time
generator is never run on x86 by accident.

**Reopen if.** mise cannot express a needed pin, or provisioning through it
proves less reliable than a container-only approach.

## D-011: Develop on x86-64 Linux; cross-compile for Spark; deploy and test over SSH  (2026-09-20, status: accepted; the per-slice check builds natively on a Spark by D-084)

**Decision.** Editing, indexing, native builds, static analysis, and CPU tests
happen on the x86-64 Ubuntu workstation. Spark (AArch64 CPU, GB10 GPU)
binaries are cross-compiled with explicit target triples, sysroot, and CUDA
host compiler; changed executables, libraries, kernel artifacts, and tests are
deployed over SSH; model artifacts stay on the target between runs. ARM
concurrency, VMM, kernel, and distributed tests run on Sparks. Explicit
CPU/GPU targets only, never `-march=native` or workstation autodetection.

**Context.** Ideation §1 row "Development", §15. Workstation baseline captured
2026-09-20 (see environment.md). Older environments are not a priority;
feature checks are preferred over kernel-version barriers.

**Consequences.** CMake toolchain files for native and Spark builds with
explicit target system, processor, sysroot, find-root policies, and
`CMAKE_CUDA_HOST_COMPILER` set before enabling the CUDA language. ARM runs
early because ARM memory ordering exposes bugs x86 hides; use the C++ memory
model, not hardware assumptions. An optional native ARM build is a diagnostic,
not the primary workflow.

**Reopen if.** Cross CUDA compilation for GB10 cannot be validated, making a
target-side build primary.

## D-010: C++23 host runtime, Clang-first, native hot path  (2026-09-20, status: accepted; optional-backend C ABI clause superseded by D-028; exception policy settled by D-066)

**Decision.** The host runtime is C++23. Clang is the primary compiler for code
we own. NVCC is the default CUDA compiler with Clang as its host compiler
where the validated configuration supports it; localized GCC exceptions for a
backend do not change the primary compiler. Pinned libstdc++ initially
(compiler and standard library are separate choices; never cross incompatible
C++ library/ABI boundaries). No Python or other interpreter in the serving,
paging, or scheduling hot path. Build-time tooling (importers, AOT kernel
compilation such as Triton AOT) may use Python when it produces native
kernels and metadata with recorded provenance.

**Context.** Ideation §1 row "Implementation", §10 "Native runtime does not
prohibit non-native build tools", §14. Current CUDA documentation lists Clang
and C++23 support, but the pinned toolkit/compiler combination must pass our
own integration tests (M0 toolchain smoke spike).

**Consequences.** Ordinary `.cc` files use the host compiler; CUDA-facing
translation units stay narrow and may use a separately validated dialect when
imported code requires it. Exception policy is chosen deliberately in M1; no
exceptions cross a C ABI. Optional separately built backends get a versioned
C ABI with opaque handles and explicit descriptors, no STL objects across it.
GPU/I/O lifetime is completion-aware.

**Reopen if.** The pinned CUDA toolkit does not support Clang as host compiler
with C++23 in the cross configuration.

## D-009: Models run from prepared, versioned artifacts produced by an owned import pipeline  (2026-09-20, status: accepted; schema maturity schedule amended by D-018)

**Decision.** Llmpalooza owns the conversion from source checkpoint, configuration,
and tokenizer into execution-ready, indexed, hashed, atomically published
on-disk artifacts that allow bounded range reads without reprocessing.
Runtime extents are populated from artifacts, never from raw checkpoints.
Artifacts never serialize process addresses, C++ object layouts, live
mutexes, allocator handles, or executable graph objects; pointer tables and
runtime objects are rebuilt per process. Checkpoints are untrusted input: no
arbitrary code execution; lengths, paths, hashes, and metadata are validated.
Requantization is an explicit transformation, never a side effect of
switching kernels.

**Context.** Ideation §1 row "Model storage", §11.

**Consequences.** The artifact schema (encoding, layout ABI, alignment,
integrity, sharding) is an M0 decision and is expected to version. Import runs
on the workstation where target hardware is not needed; target-assisted
tuning is an explicit mode that writes separately keyed results. Mutable spill
files are separate from immutable model files. Alternative backend layouts
are stored only when measured value justifies them. "Mappable" means indexed
for direct population of runtime extents, not `cuMemMap` of an SSD file.

**Reopen if.** Not as a whole; individual schema versions supersede each
other through their own entries.

## D-008: Partial eviction and on-demand expert acquisition, with no substitution  (2026-09-20, status: accepted)

**Decision.** Under pressure, reclaim the least valuable eligible extents
across all models, not whole models. For routed-expert (MoE) models, routing
is a distinct dependency-discovery stage: execute routing, resolve selected
expert IDs to local shards and storage ranges, acquire residency for their
dependency closure, execute, release leases after all consumers complete.
Never substitute a resident expert for a selected one; never drop a selected
contribution to avoid a miss; prefetch is speculative and actual routing is
authoritative. The initial implementation acquires all selected experts
before launching the numerical implementation and suspends the continuation
while I/O is pending; overlapped expert execution and GPU-visible residency
tables are later fast paths that require a correct baseline first.

**Context.** Ideation §1 row "Paging", §5, §7, §9.

**Consequences.** A batched phase's distinct-expert working set is bounded by
`min(E, k*T)`, so chunk sizes are memory and scheduling decisions. Routing
traces are collected and replayed offline against candidate policies. The
resident-hit path is measured separately from the miss path, including the
cost of the routing synchronization boundary on all-resident paths. A fully
resident fused plan is retained where valuable so not every invocation pays
the maximum flexibility cost.

**Reopen if.** Measurements show the routing boundary's cost is unacceptable
even on all-resident paths and no split plan mitigates it.

## D-007: Capacity reservations are separate from residency leases; commitment is lazy  (2026-09-20, status: accepted; initial guarantee policy defined in D-050)

**Decision.** Three distinct concepts: *virtual reservation* (address-space
operation, no physical capacity), *capacity reservation* (admission commitment
that a bounded operation can obtain memory under a defined progress policy),
and *residency lease* (protection of particular backing while its consumers
execute). A request owns a logical transaction and persistent-state budget;
execution phases acquire concrete leases. Granting capacity never eagerly
evicts useful cached data; unused allowance may remain occupied by revocable
cache until a real dependency miss requires it. Releasing a lease changes
eligibility, not residency. Commitment and occupancy are separate ledgers;
shared extents are charged once; evicting or pending-write-back capacity stays
charged until actually reclaimable. The global scheduling/catalog lock is
never held across GPU, disk, or network waits.

**Context.** Ideation §1 row "Admission", §6, §9.

**Consequences.** Grants are classified as guaranteed under a safe-progress
schedule or opportunistic and deferrable. A request whose minimum feasible
phase can never fit fails or selects another valid plan; it never waits
forever. The first scheduler conservatively serializes phases that cannot
coexist and bounds suspended continuations; overlap is admitted later based
on measured envelopes. Acquisition and eviction have mutually exclusive
transitions with generation checks. Transactions give all-or-nothing
admission at a declared boundary, not database-style rollback of kernel
effects.

**Reopen if.** Not as a whole; the initial guarantee policy (features.md open
question 9) gets its own entry when decided.

## D-006: Explicit CUDA VMM backing management with a node-wide resource catalog  (2026-09-20, status: accepted)

**Decision.** Use the CUDA driver VMM API to reserve addresses, create physical
backing, map it, and set access. Llmpalooza supplies backing-store policy and
transfer operations; accessing absent backing is a bug, not a page-in request.
Every managed allocation is registered at construction in a node-wide catalog
with semantic metadata (identity, content kind, semantics, layout, recovery,
residency, safety, policy); immutable backing is finalized only after loading,
packing, and postprocessing complete. Unknown or unclassified allocations are
non-evictable. Logical identity (strong typed IDs plus generation checks) is
separate from current address and physical occupancy; raw pointers live only
at the device/backend boundary.

**Context.** Ideation §1 row "Memory", §4, §8. Stable virtual addresses for a
model's loaded lifetime where practical.

**Consequences.** Extent granularity, map/unmap cost, and physical-pool
retention must be measured on the real driver (M0 VMM spike); map/unmap is
not assumed free or asynchronous. Pool-held unmapped extents are reported as
reusable pool capacity, not memory returned to the OS. Stable virtual
addresses do not prove that executable graphs or external registrations
survive backing changes. One deliberately managed CUDA context per GPU
initially, with explicit streams and library handles.

**Reopen if.** Driver behaviour makes fine-grained VMM prohibitively slow and a
hybrid pooled-allocator design is measured to be better.

## D-005: An independent native runtime, one execution process per node  (2026-09-20, status: accepted)

**Decision.** Build llmpalooza's own runtime rather than a vLLM fork or plugin. One
modular native execution process per node contains all model execution,
scheduling, memory policy, VMM control, and completion tracking for every
local model. Dashboard, importer, test controller, and supervisor may be
separate processes and are never in the per-expert hot path. The earlier
vLLM-extension, per-model-worker, and external-local-broker proposals are
reference or integration options only; there is no required local IPC
transaction for an expert lease or block eviction.

**Context.** Ideation §1 rows "Runtime ownership" and "Process model", §3.

**Consequences.** "Monolithic" means one authority over local execution state,
not one thread, one undifferentiated codebase, or a global lock held during
I/O. Application-level model contexts are separate from CUDA contexts.
Cluster coordination exchanges logical resource identities, phase IDs,
grants, and transfer metadata, never raw pointers to remote weights. Agents
must not silently revert to a vLLM-controlled process architecture.

**Reopen if.** A hosted engine exposes a memory-management contract that
satisfies D-006, D-007, and D-008 without owning the process.

## D-004: Target platform is NVIDIA DGX Spark, one or two nodes, treated as unified-memory domains over a network  (2026-09-20, status: accepted; staging-copy requirement amended by D-034, and a GPU copy through a host-VMM landing zone restored by D-081; discrete NVIDIA GPUs added as a secondary target by D-082)

**Decision.** The initial target is local inference on one or two DGX Sparks
(Arm CPU, GB10 GPU at compute capability 12.1, 128 GB unified memory). A
Spark's memory is one physical budget: CPU allocations, GPU backing, staging
buffers, filesystem cache, and OS activity share it, so CPU offload is not an
additional capacity tier. Two Sparks are two memory domains connected by a
network, not a coherent 256 GB space; model parallelism and remote transfers
are explicit. On Spark, GPUDirect Storage runs only in compatibility mode and
GPUDirect RDMA into the relevant device allocations is not supported, so the
storage path is SSD → pinned host staging → CUDA copy → mapped backing (and
the reverse). These are Spark capability facts, not a reason to make the
storage backend Spark-specific.

**Context.** Stated by the owner in ideation §2, with NVIDIA sources checked
on 2026-09-20 (links in ideation §22). CUDA free-memory reporting is not the
complete node budget on Spark; the runtime combines its ledger, system
measurements, pressure signals, and conservative headroom, and never sums
overlapping CPU/GPU measurements as independent pools.

**Consequences.** Probe the installed stack on each node (M0 inventory); never
infer GPUDirect RDMA from a QSFP link. The staging pool is bounded and
reserved before pressure. The MiaAI-Lab two-Spark deployments for
GLM-5.3-Flash, DeepSeek-v4.1-Flash, and Qwen3.8-Flash-Next are starting
points to pin before porting, not validated support claims; feasibility is
measured on the prepared quantized representation, not full-precision sizes.

**Reopen if.** NVIDIA enables native GDS or GPUDirect RDMA on Spark (a direct
path becomes an optional backend; the accounting rules stay), or a second
hardware target is adopted.

## D-003: Apache-2.0 as the original-code license  (2026-09-20, status: accepted)

**Decision.** All llmpalooza-authored code is licensed under Apache-2.0, as in the
`LICENSE` file at the repository root.

**Context.** The owner created the repository on GitHub with an Apache-2.0
`LICENSE` (initial commit, 2026-09-20). The design brief written the same day
listed Apache-2.0 as a candidate rather than a final choice (ideation §17), so
this entry was seeded as *proposed*. The owner confirmed Apache-2.0 as final
during M0 triage later on 2026-09-20 and the status changed to accepted. Where
dependencies under other licenses may live is D-015.

**Consequences.** Apache-2.0 notice and modification requirements apply; a
NOTICE file and file-level SPDX headers follow (conventions decided in M0/M1);
each imported component gets a compatibility review against the tiers in
D-015.

**Reopen if.** A contributor-licensing structure (CLA/DCO, foundation) calls
for a different arrangement, or a core dependency turns out to be
incompatible with Apache-2.0 distribution.

## D-002: All original code is open source; optional copyleft must be identifiable and removable  (2026-09-20, status: accepted; the "CI" profile runs in D-061's local gate; optional copyleft shipped by default, with an opt-out, and suspected but unconfirmed provenance shipped under its declared license, under D-080; any permissive license admitted to the core without being named first, under D-091)

*Scope note (owner, 2026-09-20): model weights are outside the project's
licensing scope. Users download them directly; llmpalooza supports loading them
and uses a representative set for testing. The remark below about checkpoint
review is superseded.*

**Decision.** All llmpalooza-authored code is open source under a permissive core
license (D-003 for which one). Optional copyleft components, for example
AGPL-derived kernels or importer support, are permitted only if the affected
implementation code, adapters, generated code, importer support, and
transitive dependencies are identifiable and a fork can rebuild a useful core
without them. Losing a model format or an optimization is acceptable; losing
the scheduler or allocator is not. CI maintains a copyleft-components-disabled
profile that neither fetches nor includes such source, headers, code
generation, or binaries, with its dependency closure audited, alongside a
compliant full-feature profile. License compatibility is audited before
merging a new backend, not only before release. Unknown or ambiguous
provenance stays out of distributed builds until resolved.

**Context.** Ideation §1 row "Licensing", §17. Repository-level checks at the
snapshot: vLLM Apache-2.0, llama.cpp MIT, ExLlamaV3 MIT; the MiaAI-Lab
references include AGPL declarations and retained upstream licensing. Those
checks are not substitutes for file-level and transitive review at adoption
time, and their model checkpoints need separate review.

**Consequences.** A provenance record (source URL, immutable revision, SPDX
identifiers, modifications, notices, SBOM) for every imported unit. A
directory, shared library, C ABI, or process boundary does not by itself avoid
copyleft obligations; a build combining covered code complies with them.
Vendor CUDA components have their own terms; "open-source llmpalooza" does not
claim every driver, SDK, tool, or model weight in a deployment is open source.
Releases ship notices, build instructions, and source availability for the
actual configuration.

**Reopen if.** A required, non-optional capability turns out to be available
only under copyleft. That is a product-scope decision to make explicitly,
never a silent inclusion.

## D-001: AI-developed, human-directed workflow with a human-only commit gate  (2026-09-20, status: superseded by D-016)

*Superseded the same day: the human commit gate and docs-as-memory carry
forward into D-016; the lean one-pass process does not.*

**Decision.** AI agents implement from the project documentation; the human
directs, decides, reviews, and is the sole committer. The process is lean: one
agent, one pass, human scans the note and diff and commits; reviews happen on
demand; heavyweight multi-agent review only when the human asks for it. The
`docs/` set is the project's long-term memory and `AGENTS.md` is the
always-loaded, deliberately lean rulebook.

**Context.** The owner invoked the scaffold-project workflow on 2026-09-20 for
a single-owner project with no external users, contributors, or
hard-to-reverse deploys at this stage. Details in
[workflow.md](workflow.md).

**Consequences.** Agents never run `git commit` or `git push`. Decisions are
logged here; findings in [rough-edges.md](rough-edges.md); the plan and the
AGENTS.md status paragraph are kept current in the same unit of work. Two-host
development means agents state which checks ran on the workstation and which
needed a Spark.

**Reopen if.** The project gains contributors or users who depend on releases,
which would justify mandatory review passes and a release process, recorded
as a new decision.
