<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Greedy prompt-completion tokens on the device — 2026-10-30

Eligible greedy serving requests now publish the prompt's first token through
one shared `PromptSession` contract. The existing component head computes the
same complete logits and host-compatible argmax; only the selected I32 returns
to the host. This extends prompt publication across the LLM families. It does
not replace T27's already-qualified decode publication or add a public setting.

## Contract and ownership

`SetGenerationOutput` receives the actual upcoming generation options before
prompt work. Requested logits, an `on_logits` callback, positive-temperature
sampling, a tool constraint, scoring and resume keep the existing row/anchor
contracts. An unbounded padded head retains rows; a head whose device choice
is bounded to the tokenizer's vocabulary remains eligible. Existing callers
that read `last()` without opting in continue to receive complete head rows.

The last prompt chunk selects the greedy output through shared `RunPrefill`;
scalar, joined and mixed causal calls use the same path. Lookahead carries the
final chunk's output intent, and Setup measures both complete-row and token
prompt shapes at the configured owner/row endpoints. It retains every existing
decode, verify and drafter funding probe.

The chosen token remains private to the prompt session. Its `BeginGeneration`
consumes that token during the direct ownership handoff. `Finish`, `Cancel` and
failure discard it; changing the generation options to require rows or a
constraint rejects the token. A resumed prompt can reuse every input row and
publish no head: `ResumeGeneration` retains its existing anchor. No token is
cached on a branch or serialized into retained conversations.

The native step still executes injected writes, retained assistant features,
catch-up, exports and carry. A malformed completed token cannot be published.
Since native state has already advanced, its failed prompt marks that branch
for a clear before reuse; another owner's healthy result remains usable.

## Exact controls

The fake-backend controls exercise a checkpointed 19-token injected prompt,
joined first-token handoffs, mixed prompt/decode publication, pending anchors,
no-work full-prefix resume, changed output options, score/callback/sampling/tool
fallbacks, bounded and unbounded padded heads, cancellation and repeated Finish
or BeginGeneration. Invalid -1 and head-width tokens after a completed 8-row
prefix must recover without an explicit caller Clear. A joined invalid-owner
case checks that the healthy peer keeps its exact state and handoff.

Actual model controls use the published v1 artifacts named in
[`v1-ids.json`](../../../tests/unit/data/v1_frozen/v1-ids.json). They compare
endogenous token histories, every initialized target/drafter state range and
full finite continuation heads. The common prompt-only factor is not an
independent numerical implementation: the full-head arm provides the oracle.

| Execution recipients | Focused controls |
| --- | --- |
| Gemma2 / Gemma3 | Existing C1/C2 plain-token oracle now also uses device first-token publication; unequal departure, sampling/scoring and idle spill continue to match |
| Gemma3 / Gemma 4 26B-A4B / Gemma 4 31B (fixture names `Gemma3`, `Gemma26`, `Gemma31`) | Shared prompt oracle, complete initialized state, endogenous generation, pending-anchor continuation and full head |
| Gemma 4 26B-A4B / 31B with assistants (`Gemma4AssistantServingGpu`, both profiles) | Same shared oracle including retained features, borrowed target state and assistant generation |
| DeepSeek target / DSpark | Existing C1/C2 oracle with first-token publication, injected state, departure and spill/restore |
| Qwen3.8 native / native+MTP / GGUF | Shared oracle including MTP catch-up and pending state |
| Llama3.2 Q8_0 / Q4_K_M | Shared oracle through the default dense decoder |
| Qwen2 FP16 / EXL3 4.0 / EXL3 4.5 | Same shared oracle, including bounded padded EXL3 heads |

These are focused short-context controls, not qualification of every context,
cohort, quantization or checkpoint. The shared implementation does not add a
family-specific bypass. Existing full-row API and speculative-mode controls
remain applicable; the merged final check set is recorded in the milestone.

On Spark, the focused native build passed, the prompt/setup/mixed fake suite
passed 51 CTests, and the changed-options, malformed-recovery and padded-head
follow-up passed six CTests. The added full-prefix resume and joined invalid
owner each passed its targeted CTest. The real model controls above passed
17 parameter cases across nine CTests, with no skips. Two harness issues found
during iteration were fixed: cancelling an already-finished observation
session, and a native-Qwen fixture expecting the unbounded head setting.
Main's merged regression also found that the joined-MTP test still prepaid
22 factory classes. The new row/token prompt pair needs 24; its class bound
and derived retained-host payment were corrected together. This changes the
test inventory, not the production admission rules.
Main's integration with the MXFP8 schedule spike passes both Spark native
builds, 4,024 unique shared checks, 160 focused CPU checks and all 125
selected model entries across both Sparks, without skips. The corrected
joined-MTP fixture passes its targeted rebuild and rerun. Formatting,
boundaries and the 2,646-file REUSE/header check pass.
No all-model or all-context sweep is claimed.

## Paid factor

[`llmp_prompt_token_bench`](../../../benchmarks/prompt_token_bench.cc) is a
manual reusable same-runtime factor. It warms both output shapes once, then
runs host/device/device/host. Each sample contains eight independent 256-token
prompts, cleared and prefilled in two 128-row chunks, followed by exactly one
emitted token. The clock includes Clear, prompt/session ownership, actual
prefill, publication/choice and generation Finish. Load, Setup, the warm runs
and final teardown are excluded. Every iteration checks the chosen token and
exact pending history; publication counters prove zero/eight device choices
per sample. The functional controls above separately inspect complete state
and continuation heads.

| Workload | Context | Host seconds O1 / O2 | Device seconds A1 / A2 | Mean change | Host bookend movement |
| --- | ---: | --- | --- | ---: | ---: |
| Gemma2 | 1024 | 0.407940226 / 0.400685810 | 0.398830955 / 0.394417887 | -1.902% | -1.778% |
| Gemma26 + assistant | 2048 | 0.913158857 / 0.925261075 | 0.911522306 / 0.907929810 | -1.032% | +1.325% |

The mean saved time is 0.961 ms and 1.185 ms per prompt respectively. Sample
ranges do not overlap, but both factors are small relative to ordinary
bookend movement; these two samples per policy do not establish a general
latency gain. There is no reference-engine parity claim, cold-start benefit,
or measured decode improvement. The mechanical benefit is a four-byte return
instead of a complete vocabulary-row transfer and host scan.

Both factors ran on `spark`, Ubuntu 24.04.5 / NVIDIA 580.178.04, using the
repository's pinned AArch64 SDK `8486b6bf58a61039`, under an exclusive installed
`spark-job` job. Both processes and their supervisor returned zero.
The target IDs are Gemma2
`151bedf7db2629c33283bfc66fd4c567a1f45492d8bf661758745a4f9928e1de`
and Gemma26
`a1f1c523b126353f0d186dff0602f91651b05d65118006ed48958ae4f275e9e1`,
with assistant
`1dfcaca928a242c51ff73985c3cabfb986a1679512be0f43e6e379ac38158e98`.
Inputs are the harness's deterministic `100 + (i*13)%200` IDs. Replay:

```text
llmp_prompt_token_bench STORE TARGET DRAFTER_OR_DASH SCRATCH CONTEXT 128 256 8
```

Checked source is the uncommitted slice over `974ab31c`. SHA-256 of the
lexically sorted Git-tracked paths under `src`, `benchmarks`, `tests/support`
and `tests/unit`, plus `benchmarks/prompt_token_bench.cc`, feeding each UTF-8
path, NUL, file bytes, NUL (1,292 files), is
`f024697ce94b14fe2b9f63b3ae31d5c3621f00b6ea2aa0ba0cce49849adb3023`.
The measured Spark benchmark ELF SHA-256 is
`e2da8d813cefbb138fc11df704e43acf601c7bafe3c2b830795d9faa4983fa89`.

Raw job logs and XML remain outside Git. This report retains every timing
sample and the exact replay inputs, so it does not depend on those logs.
