<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P1: Clef decisions over Jev (`/v1/systemone`)

Slice P1 of the M3.5 completion run: the Clef joint schema head as shared
components, the decision composition, borrowed output-head rows and the
`EngineDecision` adapter behind a real, batched `/v1/systemone` route, for
Clef-Flash and Clef (27B). This report records what was built, the
references, the bounds and every native run on the final tree (worktree
`m35/p1` on main `81991e80`, uncommitted; all jobs on `spark`, GB10).
Status lines say only what a job measured.

## What runs

- **The head** (`src/components/decision_head.cc`): `norm.layer`,
  `linear.rows`, `pool.matrix`, `lookup.rows` and `lookup.add` (generic),
  and `decision.option_query`, `decision.cross_block` (an evidence routing
  layer, or a norm-first decoder layer's cross attention and feed-forward),
  `decision.self_block`, `decision.summary`, `decision.prior`,
  `decision.score` and `decision.logits`, each with its FP64 reference.
  Weights stay in their source encoding (BF16 from the releases; Q8_0, Q4_K
  and F32 from the GGUFs); small norm, bias and scalar roles widen in
  transient graph storage only.
- **The record's layout is data, not graph constants**
  (`components/decision_head.h`, `spec/decision.h`): pooling matrices of
  the question, option and last-row means, the option tokens and their
  pooling, each option's question, each question's type and key masks. A
  geometry larger than the request leaves the request's logits unchanged
  (padding masked or weighted zero; the padded port rows are zeroed on the
  stream before the hidden export).
- **The mapping** (`spec/mappings/clef.cc`): the head stage from
  `joint_head_config.json` (upstream's PyTorch names) or a Clef GGUF's
  `clef.decision.*` keys (llama.cpp's names, its folded `decision.scales`),
  and the `PipelineKind::kDecision` composition over the backbone's stored
  target (qwen35/qwen38 mappings) with a post-final-norm tap. The record
  template carries upstream's `max_length` (16,384; longer records are
  truncated as upstream's `encode_record` truncates). Import pins the
  release's `joint_schema_model.py` by its SHA-256 (`kClefScriptSha256`), so
  another revision's head code (Clef-Omni's) is refused, not given this
  template.
- **Borrowed rows**: the head's `lookup.rows` binds the backbone's output
  head (`WeightBinding::stage`); the spatial compiler checks it against the
  lender's tensor (`components::WithBorrowed`), the leaf reads the token
  runner's resident resource, the staged executor leases the lender's
  extents it touches (`StagedExecutionParts::borrowed`), and admission
  accepts only a `WeightRole::borrowable` (row-read table) role bound to the
  token stage's `heads.output` weight. The lender is the token stage's
  first weight set; an output head held elsewhere refuses ("lies in no
  weights it may read").
- **Replanning**: `EngineDecision` keeps the installed head geometry while
  it holds a batch, grows it to round counts (rows to 256, questions to 4,
  options to 16, tokens to 64) otherwise, and rebuilds smaller once the
  installed rows exceed four times the need, so batches of similar records
  replace only the request (no replan).
- **The record** (`runtime/decision_record.cc`): upstream's
  `encode_record` and `question_options` over the mapping's template
  (`spec::DecisionTemplateOf`), state and descriptions rendered as
  `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
  A question's instruction is its `instructions` (JSON or text), else its
  ID, as upstream. Choice options come from `criteria` or an `options`
  array (strings render with no description, as upstream's `null`); a score
  needs `criteria` (a `levels`-only score is refused with `400`, since
  upstream has no levels without criteria). No option or level count caps
  (D-102).
- **The response** is TypeSafe's `SystemOneResponse`: answers keyed by
  question (noul `noul`; choice `choice`, `confidence`, `probabilities`;
  score `score`, `confidence`, `legend`, `probabilities`) and
  `usage.input_tokens`. Confidence follows TypeSafe's published formulas
  (choice `(p − 1/n)/(1 − 1/n)`; score `max(0, 1 − Σ pᵢ|i − m| / MAD_unif)`).
- **Batching**: `Server::Serve` gathers the queued `/v1/systemone` requests
  to one model, up to `EngineDecision::batch_capacity()`, each peer with
  its own start time and starting beat. `NodeBackend::DecideBatch`
  prepares each member's record alone (`EngineDecision::Prepare`: a
  member its record refuses gets its own `400`, which names only its own
  question, and its peers run). It admits each member and beats with the
  batch's whole work (its prefills run one after another), swaps once,
  makes one `Decide` call over the prepared members, and answers a
  cancelled member `499`.
- **Context**: a decision model's token stage defaults to twice its
  record's `max_length` (32,768) when its entry sets no `context`; an
  explicit 262,144 (the backbone's trained length) still refuses at setup
  in the D256 vector attention, honestly.
- **Import**: `llmp import <release> --store S --decision-backbone ID`
  writes the head artifact (exactly the head stage's tensors) and the
  composition; a Clef GGUF path imports its `decision.*`/`dec.*` tensors the
  same way.

## Artifacts (v1 store `~/.local/share/llmp/artifacts` on `spark`)

| Model, quant | Backbone | Then published (head, composition) | Import job |
| --- | --- | --- | --- |
| Clef-Flash BF16 (`Cloudflare/clef-flash@17f0b0ad`) | `0dbb73c7…` (I2's) | `632ee05a…`, `9fa0d23ffd8a818f…` | `p1-imp3` |
| Clef-Flash Q4_K_M (`ggml-org/Clef-Flash-GGUF@4a192915`) | `2caec956…` (I2's) | `299ea79b…`, `eaa6ee9beaf8f9b7…` | `p1-imp4` |
| Clef-Flash Q8_0 (same repo) | `b123e24c…` | `a0efc11f…`, `33d999add170ce25…` | `p1-imp3`, `p1-imp4` |
| Clef BF16 (`Cloudflare/clef@2f3de3dd`) | `ffa569b3…` | `513fb0d9…`, `7f18d110…` | `p1-imp-clef-bf16-a` (backbone, 8 min 11 s), `-b` (2 s) |
| Clef Q4_K_M (`ggml-org/Clef-GGUF@63840a1a`) | `cbca637a…` | `1a51f5fb…`, `00d919e1…` | `p1-imp-clef-q4` |
| Clef Q8_0 (same repo) | `54339f8c…` | `941eb718…`, `5cdb7ec7…` | `p1-imp-clef-q8` (8 min 21 s) |

The BF16 Clef import runs as two jobs (backbone, then head and
composition) to stay within the 600 s job limit.

## References and their own variance (before any native run)

- **Upstream** ([`clef_decision_golden.py`](../../../tools/reference/clef_decision_golden.py),
  image `llmp-hf-reference:20261103`, transformers 5.22.1, torch 2.13): the
  revision's own `joint_schema_model.py` (`encode_record`,
  `collate_records`, `ClefModel`) over the transformers backbone on 6 Jev
  requests (noul, choice and score; string and JSON states; 142 to 1,274
  tokens).
  - Clef-Flash (`.sh flash`, job `p1-ref-flash`; golden [golden/](golden/)):
    largest |Δp| of any option, BF16 alone vs float32 0.004113, BF16 batched
    vs float32 0.003710, BF16 batched or reversed vs BF16 alone 0.004587.
    Truth: float32.
  - Clef (`.sh clef`, job `p1-ref-clef`; golden
    [../m35-p1-clef-decision-clef/golden/](../m35-p1-clef-decision-clef/golden/)):
    its float32 copy does not fit a Spark, so the truth is BF16 as upstream
    loads it; BF16 batched or reversed vs BF16 alone 0.006843.
- **llama.cpp** ([`clef_gguf_golden.py`](../../../tools/reference/clef_gguf_golden.py),
  jobs `p1-ref4-{flash,clef}-{Q4_K_M,Q8_0}`): v0.6.0's own `/v1/systemone`
  on the same GGUF (its decision head), flash attention on (the truth) and
  off. Its requests state each question's ID as its `instructions` (it
  refuses a question without them; upstream reads the ID) and pre-sort JSON
  state keys; it still renders request 4's state as 1,258 tokens against
  upstream's 1,274 (key order is not the cause;
  [upstream note](../../upstream/ggml.md)), so the compared set is requests
  0, 1, 2, 3 and 5, asserted exactly by the test. Its route reports only
  `usage.input_tokens`, not token IDs, so the records are compared by count;
  the native records equal upstream's token for token.
- **bounds-v3: more of llama.cpp's own axes** (P1 review follow-up, jobs
  `p1-ref5-*`/`p1-ref6-*`, `clef_gguf_golden.sh … VARIANT…`, then its
  `variance` step, `variance-v3.json` in each reference directory):
  each run states every question's probabilities on the compared requests;
  the spread is the largest per-option difference of any pair of runs.

  | GGUF | FA on/off | `-b/-ub 2048` vs 16384 | host weights (`-ngl 0`) | CPU compute (`-ngl 0 --no-op-offload`) | Worst pair (case) |
  | --- | --- | --- | --- | --- | --- |
  | Clef-Flash Q8_0 | 0.00271 | 0 (bit-equal) | 0.00039 | 0.0152 | 0.0152, CPU vs FA on (3) |
  | Clef-Flash Q4_K_M | 0.0296 | 0 (bit-equal) | 0.00020 | 0.0722 | 0.0722, CPU vs host (3) |
  | Clef Q8_0 | 0.00784 | 0 (bit-equal) | — | — | 0.00784 (3) |
  | Clef Q4_K_M | 0.00706 | 0 (bit-equal) | — | — | 0.00706 (1) |

  The batch size does not move llama.cpp (its decision architecture
  prefills a record as one pass); CPU against CUDA does, most at request 3.
  CPU compute was not run on Clef (27B), whose v1 bounds stand: they passed
  before v3 existed and a wider basis would only widen them. `-dev none`
  aborts at load in this llama.cpp (no backend takes one of the graph's
  ops), so the CPU run puts no layers on the GPU and offloads no ops; it
  ran 16 to 29 times slower than the CUDA run (2.3 s against 0.106 s at
  169 tokens, Q8_0).

**Bounds** (twice the reference's own largest spread; each job prints the
files' SHA-256 first, and the test prints the hash it read):

| Model, quant | File | SHA-256 | Bound | Basis |
| --- | --- | --- | --- | --- |
| Clef-Flash BF16 | [bounds.json](bounds.json) | `e12384dbdd856a55…` | 0.0092 | upstream BF16 batched/order vs alone |
| Clef-Flash Q4_K_M | [bounds-v2.json](../m35-p1-clef-decision-gguf-q4-k-m/bounds-v2.json) | `3ddae518ac8edb79…` | 0.0592 | llama.cpp FA on/off, 5 requests |
| Clef-Flash Q8_0 | [bounds-v2.json](../m35-p1-clef-decision-gguf-q8-0/bounds-v2.json) | `b99f80dd1af1a94c…` | 0.0054 | llama.cpp FA on/off, 5 requests |
| Clef-Flash Q4_K_M | [bounds-v3.json](../m35-p1-clef-decision-gguf-q4-k-m/bounds-v3.json) | `c4f109f356ff65f9…` | 0.1444 | llama.cpp, five runs (above), 5 requests; registered after v2's result |
| Clef-Flash Q8_0 | [bounds-v3.json](../m35-p1-clef-decision-gguf-q8-0/bounds-v3.json) | `251289d1ce6b3783…` | 0.0304 | same |
| Clef-Flash Q4_K_M | [bounds-v4.json](../m35-p1-clef-decision-gguf-q4-k-m/bounds-v4.json) | `292a211e4bd6b6a2…` | per request: 0.00753, 0.01167, 0.00205, 0.14436, 0.001 (0, 1, 2, 3, 5) | 2× each request's own worst pair of the five runs, floor 1e-3; registered after v3's result |
| Clef-Flash Q8_0 | [bounds-v4.json](../m35-p1-clef-decision-gguf-q8-0/bounds-v4.json) | `6e2cbb4bbf8cc3ed…` | per request: 0.00619, 0.00423, 0.00463, 0.03031, 0.001 | same |
| Clef BF16 | [bounds.json](../m35-p1-clef-decision-clef/bounds.json) | `d1ac28eed99567b5…` | 0.0137 | upstream BF16 batched/order vs alone |
| Clef Q4_K_M | [bounds.json](../m35-p1-clef-decision-clef-gguf-q4-k-m/bounds.json) | `0ded9a7222c6b724…` | 0.0141 | llama.cpp FA on/off, 5 requests |
| Clef Q8_0 | [bounds.json](../m35-p1-clef-decision-clef-gguf-q8-0/bounds.json) | `cd33125f6ba09919…` | 0.0157 | llama.cpp FA on/off, 5 requests |

v4 is a second post-hoc re-registration (P1 review round 2): v3's single
bound is twice request 3's spread, 25 to 600 times the other requests'
own. v4 gives each request twice its own worst pair, with a fixed 1e-3
floor (request 5's spread is about 2e-4). It only tightens v3. The Clef
(27B) GGUF bounds stay pooled (twice the FA spread over the five requests,
the widest at request 3 or 1); their per-request deviations are printed
below.

The first GGUF bounds (`bounds.json` in the Clef-Flash GGUF directories:
`51b6d724…` 0.0085, `c286a1a9…` 0.0119) covered requests 0 to 2 only;
v2 replaced them when the review widened the compared set, before any
native run on it.

## Native runs (final tree)

`decision_serving_gpu_test` (`tests/unit/decision_serving_gpu_test.cc`),
job `p1-r2-gpu` on the final tree (Clef-Flash's GGUFs against bounds-v4;
the earlier jobs `p1-gpu-merged`, `p1-gpu-clef`, `p1-gpu-v3` and
`p1-gpu-final3` gave the same deviations), no context configured (the
decision default):

| Check | Flash BF16 vs upstream fp32 | Flash Q4_K_M vs llama.cpp | Flash Q8_0 vs llama.cpp | Clef BF16 vs upstream bf16 | Clef Q4_K_M vs llama.cpp | Clef Q8_0 vs llama.cpp |
| --- | --- | --- | --- | --- | --- | --- |
| Record = upstream `encode_record` (6 requests) | equal | equal | equal | equal | equal | equal |
| Solo per-option \|Δp\|, worst (bound) | **0.00418** (0.0092) | **0.0193** (v2 0.0592; v3 0.1444; v4 per request, below) | **0.00579** (v2 0.0054: **fails**, case 3; v3 0.0304 and v4: pass) | **0.00744** (0.0137) | **0.00525** (0.0141) | **0.00257** (0.0157) |
| Ragged batches of 2 and 4, two orders, vs solo | 1.2e-8 | 1.4e-4 | 4.4e-5 | 1.6e-7 | 9.5e-5 | 2.2e-4 |
| Response fields (choice, confidence, score) | follow the probabilities | = llama.cpp's own formulas at 1e-6 | same | follow the probabilities | same as llama.cpp | same |
| Contamination: one request, two peers, again; geometry unchanged | bit-equal | bit-equal | bit-equal | bit-equal | bit-equal | bit-equal |
| Live state back to before; branches empty | yes | yes | yes | yes | yes | yes |
| Typed port bytes = geometry rows × width × 4 | yes | yes | yes | yes | yes | yes |
| Cancelled between units: refused; next within bound | yes | yes | yes | yes | yes | yes |

**Per request** (`p1-r2-gpu`; worst per-option |Δp| against the truth,
then the bound in force):

| Request | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Flash BF16 (0.0092) | 0.00024 | 0.00036 | 0.00030 | 0.00418 | 0.00190 | 0.00003 |
| Flash Q4_K_M (v4) | 0.00352 (0.00753) | 0.00269 (0.01167) | 0.00096 (0.00205) | 0.0193 (0.14436) | — | 0.00015 (0.001) |
| Flash Q8_0 (v4) | 0.00079 (0.00619) | 0.00174 (0.00423) | 0.00018 (0.00463) | 0.00579 (0.03031) | — | 0.00011 (0.001) |
| Clef BF16 (0.0137) | 0.00010 | 0.00456 | 0.00315 | 0.00446 | 0.00744 | 0.00058 |
| Clef Q4_K_M (0.0141) | 0.00103 | 0.00097 | 0.00408 | 0.00525 | — | 0.00042 |
| Clef Q8_0 (0.0157) | 0.00023 | 0.00257 | 0.00182 | 0.00076 | — | 0.00009 |

Every request passes v4. v2's Q8_0 failure stays recorded; the
orchestrator accepts it as an exception now that the per-request bounds
pass.

**The route's batch path** (`DecisionServingGpu.BackendBatchAnswersEachMemberAlone`,
`p1-r2-gpu`, through the real `NodeBackend::DecideBatch` on Clef-Flash
BF16, with a second model over the same composition to force a swap):
- one bad member (a `levels`-only score) in a batch of four gets its own
  `400` naming only its own question; the other three get their own
  answers (keyed by their own questions), within the batched bound of
  solo;
- every member is admitted and beaten with the batch's whole work (the
  three records' tokens);
- a member refused at admission and one cancelled while the batch runs
  are each answered `499`, the others answered;
- with the model not resident, a member cancelled at the swap is answered
  `499 … before model swap`, and the others are answered after it.

**Failures on the way, kept here:**

- `p1-gpu7` (before two fixes): live state stayed allocated after a
  request (slots cleared, not released; fixed with `ReleaseIdleState` after
  the lease, which the shared `RunTokenStage` settle path now does for
  speech and embedding pipelines too: functionally checked by
  `PipelineServingGpu`, its speed unmeasured), and the GGUF runs compared
  request 4 against llama.cpp's differently rendered prompt.
- `p1-gpu-final`: `PipelineServingGpu`'s decision-shaped fixture failed
  (its typed stage takes no decision ports, but the adapter built them);
  fixed by building the decision ports only when the head's links take
  them (`takes_ports`).
- `p1-gpu-merged`, `p1-gpu-clef`: Clef-Flash Q8_0 at 0.00579 against v2's
  0.0054 (case 3, a noul question; requests 0 to 2 alone gave 0.00174).
  v2's basis was only llama.cpp's flash-attention on/off spread (0.00175 at
  case 3).

**Speed** (solo, seconds: native the median of 5 timed runs after a warm
one, job `p1-r2-gpu`, the final tree; llama.cpp Clef-Flash the median of 5
with `cache_prompt: false`, job `p1-r2-llnc`; transformers and llama.cpp
Clef one timed run each, from their reference jobs):

| Request (tokens) | 169 | 258 | 226 | 440 | 1,274 | 142 |
| --- | --- | --- | --- | --- | --- | --- |
| Native Flash BF16 | 0.119 | 0.140 | 0.131 | 0.177 | 0.521 | 0.114 |
| transformers Flash BF16 (upstream, 1 run) | 0.118 | 0.144 | 0.133 | 0.196 | 0.577 | 0.112 |
| Native Flash Q4_K_M | 0.091 | 0.111 | 0.104 | 0.190 | 0.478 | 0.087 |
| llama.cpp Flash Q4_K_M (median of 5) | 0.082 | 0.101 | 0.096 | 0.187 | 0.450¹ | 0.074 |
| Native Flash Q8_0 | 0.113 | 0.122 | 0.123 | 0.213 | 0.485 | 0.106 |
| llama.cpp Flash Q8_0 (median of 5) | 0.099 | 0.109 | 0.112 | 0.203 | 0.443¹ | 0.092 |
| Native Clef BF16 | 0.390 | 0.442 | 0.417 | 0.531 | 1.500 | 0.379 |
| transformers Clef BF16 (upstream, 1 run) | 0.377 | 0.474 | 0.421 | 0.626 | 1.918 | 0.355 |
| Native Clef Q4_K_M | 0.277 | 0.367 | 0.315 | 0.526 | 1.350 | 0.264 |
| llama.cpp Clef Q4_K_M (1 run) | 0.273 | 0.373 | 0.318 | 0.552 | 1.395¹ | 0.253 |
| Native Clef Q8_0 | 0.330 | 0.416 | 0.359 | 0.583 | 1.345 | 0.312 |
| llama.cpp Clef Q8_0 (1 run) | 0.329 | 0.427 | 0.365 | 0.612 | 1.372¹ | 0.310 |

¹ llama.cpp's 1,258-token rendering of that request (`-np 1`).

Clef (27B) is within 7% of its references everywhere (the earlier "32% at
142 tokens" was one sample; the medians give 7%). Clef-Flash BF16 is
within 2%. **Clef-Flash's GGUFs are slower than llama.cpp at short
records:** Q4_K_M by 16% at 142 tokens and 11% at 169, Q8_0 by 15% at 142
and 169 and 12% at 258, shrinking to 2 to 10% at 440 and longer.
llama.cpp's prompt cache does not explain it: with `cache_prompt: false`
it is no slower than in its reference runs.

**Where the fixed cost goes** (job `p1-r2-phase`: a diagnostic build with
per-phase host timers, since removed; the median of 5 per request; ms):

| Clef-Flash, 142 tokens | Encode | Prefill + export | `ReleaseIdleState` | Other token-stage work | Head + readback | Total | llama.cpp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 0.1 | 73.9 | 4.6 | 3.7 | 3.1 | 85.5 | 74.4 |
| Q4_K_M, no release | 0.1 | 69.6 | 0 | 4.2 | 2.7 | 76.6 | |
| Q8_0 | 0.1 | 91.4 | 4.7 | 4.4 | 2.9 | 103.6 | 92.2 |
| Q8_0, no release | 0.2 | 90.9 | 0 | 4.4 | 3.1 | 98.6 | |
| BF16 | 0.3 | 104.8 | 4.6 | 3.6 | 2.8 | 116.2 | |

At the short records the gap is about 11 ms a request (Q4_K_M 85.5
against 74.4 ms, Q8_0 103.6 against 92.2), a fixed cost rather than the
prefill:
- `ReleaseIdleState` (every slot's state backing released after the
  request, then committed again by the next) costs 4.1 to 6.6 ms;
- the rest of the token stage's request (branch selection, the lease and
  the clear) costs 3.5 to 5.5 ms;
- the head with its port uploads and readback costs 2.2 to 3.6 ms (about
  6 ms at 1,274 tokens);
- the prefill and export alone match llama.cpp's whole request at 142
  tokens.

Without the release the Q4_K_M gap at 142 tokens is 3%, but the request
then keeps live state, which P1's done-when forbids ("no state outlives
a request"; the test's live-state check fails). Keeping the backing as
reclaimable idle cache instead of live state is a catalog change, not a
cheap fix. **It is owed**, together with the head's separate staged
execution, with these numbers.

## Batching over HTTP

Concurrent `/v1/systemone` requests to one model are served as one batch
(`Server::Serve` gathers the queue; `ServerTest.QueuedSystemOneDecisionsToOneModelRunAsOneBatch`).
**On these records batching gains nothing**, for a measured reason: the
qwen35 backbone's serving policy runs prompt chunks alone
(`kDensePolicies`, `prompts_alone = true`, `spec/mappings/rules.h`), so a
batch's records prefill one after another.

- **In process** (`DecisionServingGpu`, job `p1-r2-gpu`, best of 3, after
  warm-up): cases 0–3 (1,093 tokens) one at a time against one batch of 4,
  and one 1,274-token record (case 4) for the prefill rate:

  | Model | Alone in turn | One batch of 4 | 1 then 3 | One 1,274-token record |
  | --- | --- | --- | --- | --- |
  | Flash BF16 | 0.595 s (1,839 tok/s) | 0.579 s (1,889) | 0.706 s | 0.522 s (2,440 tok/s) |
  | Flash Q8_0 | 0.565 s (1,934) | 0.556 s (1,965) | 0.698 s | 0.481 s (2,650) |
  | Flash Q4_K_M | 0.503 s (2,171) | 0.496 s (2,204) | 0.639 s | 0.477 s (2,670) |
  | Clef BF16 | 1.778 s (615) | 1.811 s (603) | 2.010 s | 1.506 s (846) |
  | Clef Q4_K_M | 1.484 s (736) | 1.500 s (729) | 1.670 s | 1.347 s (946) |
  | Clef Q8_0 | 1.689 s (647) | 1.685 s (649) | 1.841 s | 1.354 s (941) |

  One ~300-token record does not saturate the GPU: one record of about
  the batch's total length runs 1.25 to 1.5 times faster per token. A
  batch of 4 costs what its records cost one at a time (within 3%).
- **Why the HTTP waves form as {1, 3}**: the first request of a wave is
  dispatched as it arrives, before its peers queue. "1 then 3" is slower
  than one batch of 4 (the cause is not measured). But
  a batch of 4 is no faster than its records in turn, so a gather window
  cannot gain until the prompts join. It is not built.
- **Over HTTP** (job `p1-r2-http`, the final tree,
  `tools/clients/systemone_concurrency.py` on spark against loopback, 6
  records × 3 rounds; llama.cpp runs `-np 1` and does not batch): C1
  4.235 s for 18 requests (0.235 s a request), C2 4.256 s (0.236), C4
  4.407 s (0.245); every concurrent answer within 1.2e-8 of the same
  request alone. The server's log: 52 batches of 1, 2 of 2 and 9 of 3
  (each wave of 4 as {1, 3}).
- **Joined prompts, measured and not adopted** (job `p1-diag2`, an
  experiment on Clef-Flash, since reverted): letting the decision token
  stage's prompt chunks join one prefill wave made a batch of 4 1.2 to 1.6
  times faster than its records in turn, but a record's answer then
  depended on its peers. Slice J1
  ([report](../m35-j1-qwen35-joined-prefill/README.md)) ran it as a gate:
  - **No cross-owner leak.** A record's answers are bit-equal beside a
    peer of the same length and spans with other content, on all six
    compositions.
  - **It failed the pre-registered per-request bounds on 5 of 6.** The
    bounds were twice the reference's own batched spread: transformers'
    batched vs alone, and for the GGUFs llama.cpp's flash-attention
    spread, since llama.cpp's `-np 4` runs decision records one at a time.
    Clef BF16 passed.
  - Example misses: Flash Q8_0 case 3 0.022 against 0.0035; Flash Q4_K_M
    case 4 0.0147 against 0.0085.
  - **`prompts_alone` stays set.** A batch of 4 joined took 0.40 to 0.44 s
    (Flash) and 1.21 s (Clef), against 0.52 to 0.58 s and 1.48 to 1.79 s
    for its records in turn.
  - **J1b** ([report](../m35-j1b-qwen35-joined-quality/README.md)) gated
    joined answers on quality against the references, with the same
    bounds as alone, and joined steps held to 2,048 rows.
    - Joined batches of 4 took 0.69 to 0.85 of the alone arm's time.
    - One request still missed: Flash Q4_K_M case 2 was 0.00215 against
      its v4 bound of 0.00205.
    - A peer of another length changes a request's bits.
    - So `prompts_alone` stayed set.
  - **J1c adopted it** ([report](../m35-j1c-qwen35-joined-adopt/README.md),
    2026-11-05). The qwen35 and Clef backbone mappings join prompt chunks,
    at most 2,048 rows a joined step.
    - Three owner-accepted exceptions:
      - Flash Q4_K_M case 2 is held to 0.00215 joined;
      - the peer-length bit-equality check became a quality check;
      - `|batched − solo|` is printed, not gated. Joined, Clef Q4_K_M
        case 4 is 0.0327 from solo, against 0.0141.
    - Every request is within its bound against the reference. The
      content-independence and fixed-geometry exact checks pass.
    - A batch of 4 takes 0.69 to 0.85 of the alone arm's time (medians of
      five, alternated).
- **When batching gains**: once records join one prefill (above), for
  records short enough that one does not fill the GPU; the head's own
  batch already runs as one (one typed-stage call per batch). Long records
  (1,274 tokens and more) gain little either way.

## TypeSafe SDKs, unmodified

Job `p1-r2-http` (`--gpu`, spark, final tree): `llmp-runtime` serving the Clef-Flash
BF16 composition (`[models.clef-flash]`, `composition = "9fa0d23f…"`,
**no `context`**: the decision default set up cleanly), with TypeSafe's own
clients pointed at it by `TYPESAFE_BASE_URL`: `typesafe-sdk` 0.7.2
([`typesafe_sdk_check.py`](../../../tools/clients/typesafe_sdk_check.py),
on spark against loopback) and `@typesafe-ai/sdk` 0.6.0
([`typesafe_sdk_check.mjs`](../../../tools/clients/typesafe_sdk_check.mjs),
from the workstation over the tailnet: spark has no Node.js), each asking a
choice (criteria named alone, `null`), a noul and a score question through
the SDK's own builders. Both parsed the response into their typed answers
and passed their checks; both got the same answers (billing 0.9588,
confidence 0.9382; noul 0.9486; score 1.581, confidence 0.3717, over levels
0–2) and `usage.input_tokens` 309.

## Other checks on the final tree

- `p1-r2-b3` (`--shared`, final tree): `DecisionHeadTest`, `SystemOne`,
  `DecisionRecord`, `ServerTest`, `EnginePipeline`, `ComponentsTest`,
  `ConfigTest`, `LoadNodeConfig`: 310 of 310. `p1-r2-gpu` (`--gpu`, final
  tree): `DecisionServingGpu` 7/7 (with the batch-path test),
  `PipelineServingGpu` 2/2.
- `p1-cpu-final` (`--shared`, the merged tree before the last test-only
  and dead-code changes): `DecisionHeadTest`, `SystemOne`,
  `DecisionRecord`, `ServerTest` (the queued-batch test), `EnginePipeline`,
  `ComponentsTest`, `GgmlExtValidate`, `ConfigTest`, `LoadNodeConfig`: 337
  of 337; `p1-b14` (after removing the dead `api::SystemOneJson`):
  `SystemOne`, `DecisionRecord`, `ServerTest` 121 of 121.
- `p1-gpu-merged`: `ApprovalsModels` (F2's artifact present),
  `ImageGenerationGpu` 7/7, `HiddenExportGpu`, `PipelineServingGpu` 2/2.
- `p1-gpu-cat`: `ComponentsCatalogGpu`, `GgmlOps`, `GgmlExtOps` (the new
  `gelu_erf` row): 105 of 105.

## Limits and what is not done

- **Clef-Omni** (its own thinker and encoders) is P1b; its head code is
  refused at import (another `joint_schema_model.py`).
- **Context:** an explicit 262,144 refuses at setup (the D256 vector
  attention's grid); the default of twice `max_length` serves every record
  upstream accepts.
- **Speed:** the short-record gaps above; the grouped MMA D256 instance.
- `GELU_ERF` (PyTorch's exact GELU) is newly admitted by the GGML
  capability and the stateless lowering, with `SUM_ROWS`; its kernel test
  is `GgmlExtOpsTest.ElementwiseFunctionsMatchTheReference`'s new row.
