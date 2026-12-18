<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# The pipelined decode step in serving (M6 F48)

Status (2026-12-18): explained and measured. **No product change.**
P4b2 reported `pipelined_hits` 0 in every co-resident cohort cell. It
blamed a driver that "runs one unit at a time and waits for it". That is
not the cause. The cooperative driver keeps a pipelined step in flight
across its units. The step is refused earlier, in `Llm::RunPlain`, for
every model that speculates, and history-copy speculation is on by default.

## Where it engages and where it does not

The 1-step-ahead pipelined step (`33d7ea1a`, M3.5 XM3) works like this. A
plain greedy or device-sampled decode step `t` is submitted as a conditional
graph. Step `t+1` is launched behind it before step `t` is awaited. The next
`RunStep` claims `t+1` (`ModelRunner::pipelined_hits`, fast path B in
`StepTransaction::Run`). `Llm::RunPlain` asks for it per unit
(`src/runtime/llm_execution.cc:2529-2535`, `can_pipe`). Among the
conditions is `!speculative_`: the model has no speculative orchestrator.
History-copy drafts (`history_rows`) are on by default wherever verify is
qualified without a drafter (GGUF, safetensors, EXL3, MLX;
`src/runtime/model_settings.cc:1556`), and in hybrid mode beside a drafter.
Such a model has `speculative_` set (`llm_execution.cc:243-244`). So its
plain waves, the ones the speed policy runs when no copy is proposed, never
pipeline. Its verify units never pipeline either. The serving cohort adds
only its documented conditions: no stop string, and no prompt, media or
paused member in the cohort (`service_cohort.cc:1076-1090`).

A temporary probe build counted each refusal point: `can_pipe`'s terms,
the bootstrap's terms, `TryPrelaunchPipelined`'s returns, fast path B's
match/mismatch, and every `DrainPipelined` with a step in flight. It ran on
GB10 (`spark-b`, `spark`, main `e542f9345`, narrowed sm_121). Each case is
greedy, 128 tokens:

| Model | Config | Path | Pipelined hits | First refusal counted |
| --- | --- | --- | ---: | --- |
| Llama 3.2 1B Q8_0 | default (history copies on) | serving cohort C1 / C4 | 0 / 0 | `!speculative_` (every plain unit) |
| Llama 3.2 1B Q8_0 | default | direct `Llm::Generate` (`llmp-runtime chat`'s path) | 0 | `!speculative_` (112 of 113 plain units) |
| Llama 3.2 1B Q8_0 | `history_rows` 0 | serving cohort C1 / C4 | 126 / 126 | none (126 claims of 127 steps; one hit a wave at C4) |
| Llama 3.2 1B Q8_0 | `history_rows` 0 | direct | 126 | none |
| Qwen2.5 0.5B FP16 | default / `history_rows` 0 | serving C1 | 0 / 126 | `!speculative_` / none |
| Qwen2.5 0.5B EXL3 4.0 | default / `history_rows` 0 | serving C1 | 0 / 126 | `!speculative_` / none |

So with speculation off, serving pipelines exactly as the direct path does,
at C1 and at C4. No drain sits in the cohort's driver: the step is
claimed across `NodeBackend::Advance` calls. With speculation on (the
default), neither path pipelines. The performance qualifications ran the
default configuration through the chat route (`tools/speed_gate.py`,
`tools/fast_abba.py`), so their decode numbers were measured without the
pipelined step wherever history copies or a drafter were on.

Two corrections to P4b2's
[account](../concurrent-cohorts/README.md#overlapped-lanes-against-time-slicing-m6-p4b2):

- **Padded heads.** The Qwen2.5 heads do not keep decode off the pipelined
  path. With history copies off, both Qwen2.5 artifacts pipeline 126 of 127
  steps (`Llm::PaddedHead` is false: `choice_vocabulary` is the tokenizer's
  size). Command R7B and Phi-3.5 were not probed.
- **The workload.** The cells asked each request to "count from 1 to 400".
  With history copies on, that is almost all verify units: 8-11 units for
  128 tokens at C1. A pipelined plain step has almost nothing to overlap
  there, whatever the driver does.

## What not pipelining costs (bounds before the run)

**Method.** `f48-time1` was one exclusive `--gpu` job on `spark-b`
(2026-12-18). It used a probe-only knob: `can_pipe` forced false when an
environment variable is set, a one-line change in `Llm::RunPlain` that is
not in the tree. With `history_rows` 0, every unit is plain. Each block
started a fresh server, warmed it on other prompts, then served prose
prompts never seen before (128 tokens, greedy) through the cohort at C1
and C4. There were 8 blocks ABBA, pipelined against unpipelined, n = 4 per
arm.

**Bound (written before the run).** A product fix is pursued only if some
cell measures `>= 1.05x` (classified `faster`). Otherwise the cost is below
the speed-feature bar (rule 11), and its ceiling is recorded.

**Results.** `tools/parity_gate.py --equiv-bound 0.01`. The ratio is
pipelined / unpipelined, decode tok/s summed over requests, and wall as a
cross-check:

| Model | C | Pipelined decode tok/s | Unpipelined | Decode ratio [95% CI] | Wall ratio [95% CI] |
| --- | ---: | --- | --- | --- | --- |
| Llama 3.2 1B Q8_0 | 1 | 166.3, 165.4, 166.1, 166.1 | 165.7, 165.8, 165.1, 165.7 | 1.0026x [0.9968, 1.0083] parity | 1.0008x [0.9906, 1.0112] parity |
| Llama 3.2 1B Q8_0 | 4 | 638.7, 638.8, 636.7, 637.0 | 634.6, 634.4, 635.3, 634.0 | 1.0051x [1.0016, 1.0086] faster | 1.0069x [1.0012, 1.0127] faster |
| Llama 3.2 1B Q4_K_M | 1 | 246.9, 247.2, 245.5, 246.3 | 244.4, 243.7, 242.5, 242.3 | 1.0133x [1.0089, 1.0177] faster | 1.0117x [1.0040, 1.0194] faster |
| Llama 3.2 1B Q4_K_M | 4 | 971.2, 971.3, 966.2, 969.4 | 959.7, 957.8, 956.9, 952.2 | 1.0135x [1.0079, 1.0191] faster | 1.0196x [0.9938, 1.0460] parity |

The pipelined step wins, but only by 0.3-1.4% on GB10. It is largest on
the fastest step (Q4_K_M, about 4 ms), where the host's share is largest.
A larger model's share is smaller. The replayed decode graph already
keeps the inter-step host time small. This is the most that serving
loses from the `!speculative_` refusal, and only on plain waves. It is
below the 1.05x bar, so no fix was pursued.

**A fix was still checked (`f48-time2`, bounds before the run).** "Option 1"
let a history-only model's plain waves pipeline, using the same probe knob.
A mismatch drains the pre-launched step and runs the verify instead. On an
attention-only layout the discard is cheap. On in-place state it
quarantines the slot, so the option is not viable there. The job was one
exclusive job on `spark` with Llama 3.2 1B Q4_K_M in its default
configuration: prose and count prompts, C1 and C4, ABBA, n = 4.

**Bound.** Option 1 lands only if no cell is slower and some cell is
`faster` at `>= 1.05x`, or `faster` with non-overlapping ranges.

**Result: not qualified.** Every cell but one was `unresolved`, with spreads
of 0.03-2.43. Count C4 decode was 1.0084x, parity. The arms differed far
less than the blocks did. The adaptive history-draft prior is persisted in
the state directory, which survives the per-block restarts, so later
blocks speculated more than earlier ones in either arm. In the pipelined
arm, block 0 ran 98 plain units at 309 tok/s and block 7 ran 0 at 1,705
tok/s. Mismatches were 0-7 per cell. A later attempt would need state
directories per block. It would also need option 2 below, because a
probing controller after 16 paused steps leaves few plain steps to
pipeline.

**Outcome.** Not pipelining costs at most about 1.4% of a plain decode
step on GB10. No change capturing it qualifies. The refusal stays, and the
behaviour is recorded here and in [RE-129](../../rough-edges.md).

A possible later paper cut ("option 2"): pipeline a history-only plain
step only when the next form is known to be plain, that is when the
slot's history controller is paused and its next `Choose()` is not a
probe. Nothing is wasted that way, but it is engaged only between probes,
and the speed policy's plain-cost samples (`ObserveVerifyOnlyCost`) would
need to skip claimed steps so the samples stay unbiased.

## For P4c: two models' units in flight together

**What exists.** Each LLM has its own compute stream, and with
`ServingOptions::model_workspaces` (P4b1) its own workspace, cuBLAS handle
and launch context. The node's direct jobs are already split into submit
and await (`PagedNode::SubmitDirectJob` / `AwaitDirectJob`), per stream and
per open request. The pipelined step is the proof that a job can stay
pending while the driver returns. Each step's transaction is already
phased: `Plan`, `Stage`, `PrepareState`, `Queue` (submit), `Settle` (host
wait), `Publish` (`step_transaction.cc` `execute`; `Queue` at
`:2427`, `Settle` at `:2810`).

**What serializes the models.** One driver thread runs one lane's unit
through `RunGenerationWave`. That goes through `RunStep`, `Settle` and
`Publish` before `Advance` returns, so model B's unit is not even prepared
until model A's step has completed. The only work that outlives a unit is
the pipelined step. P4b2's no-drain lane change relied on it, and it never
engaged (above). A pending direct job beside another stream's units has
therefore not been exercised in serving.

**Minimal change.** Split a decode unit at `Queue`/`Settle`:

- `Llm::BeginGenerationWave(sessions)` prepares and queues the wave's step
  on the model's stream. It returns an in-flight handle that owns the
  step's frame and its paid host outputs.
- `FinishGenerationWave(handle)` settles, publishes and applies the
  results.

`NodeBackend::Advance` would begin one unit for each ready lane whose
model is on its own workspace, then finish them in issue order. The
existing rules carry over:

- Each model's request lease (closure) covers its in-flight step, so
  reclaim never touches either model's extents.
- The driver holds no catalog or scheduling lock across the waits (D-007).
- Cancellation lands at the finish boundaries.
- A handle's destructor is no proof of completion: a dropped handle drains,
  as `DrainPipelined` does (rule 6).

Units that cannot run as a single queued job fall back to one at a time,
as now:

- prefill waves with lookahead
- the synchronous `PagedNode::Job` path (`job_active_`: page-ins, state
  preparation, swaps)
- a step that needs host readback before the next is chosen (stop strings
  matched on the host, tool masks, logprobs)

Speculative verify units can overlap in this design, because Begin/Finish
does not depend on the pipelined plain step. That is what makes it more
general than P4b2's attempt.

**Expected value.** On GB10, decode is bound by memory bandwidth. Llama
3.2 1B Q8_0 at C1 reads about 1.3 GB a step at 166 steps/s, about 79% of
273 GB/s. Two models' steps running together can fill the rest: the
other model's launch gaps, small-kernel tails, and bandwidth left idle
by small models. P4c's measurement is the gate (`>= 1.05x` time-slicing,
rule 11). The host-gap part alone is bounded by the 0.3-1.4% above.

## Provenance

- Code: main `e542f9345`; `spark-native`, narrowed `-DLLMP_CUDA_ARCHITECTURES=121`.
- Probe and timing build: the committed `tests/unit/pipelined_serving_gpu_test.cc`
  fixture, plus temporary counters and the two environment knobs described above.
  Neither is in the tree.
- Jobs: `f48-probe4` (`spark-b`, Llama), `f48-probe6` (`spark`, Qwen2.5),
  `f48-time1` (`spark-b`, exclusive), `f48-time2` (`spark`, exclusive),
  all on 2026-12-18.
- Regression test: `PipelinedServingGpu.PlainDecodePipelinesThroughTheCohortAsUnpipelined`
  (label `models`). With history copies off it checks C1 and C4: at least
  60 claims for 63 decode steps of 64 tokens, and each output equal to the
  same request made unpipelined (a never-matching stop string).
