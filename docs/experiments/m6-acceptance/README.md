<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 acceptance harness (D-055) — slice M0a, 2026-12-15

The harness and frozen trace for M6's A→B→A acceptance
([retention-policy.md](../../retention-policy.md#m6-acceptance-workload)): the
pair is Qwen2.5-0.5B-Instruct FP16 GGUF and its EXL3 4.0 bpw quant, both
orientations. This slice pins the trace and validates the reference engines'
state paths. It runs no acceptance trial and pre-registers nothing: budgets
(`F`, `J`, `R_m`, `E_m`, `S_m`, M0b), the repetition count, arm-order seed and
rejection criteria are pinned by M0p in a separate commit.

## Tools

| Tool | What it is |
| --- | --- |
| [`tools/m6_trace.py`](../../../tools/m6_trace.py) | The message-level transcript, pure: synthetic notebook records, fixed synthetic assistant replies, sizes fitted once to the targets and frozen |
| [`tools/m6_stats.py`](../../../tools/m6_stats.py) | The pass rule: exact binomial order-statistic bounds (one-sided 97.5%) at the median and p95, the comparison and the gate |
| [`tools/m6_abba.py`](../../../tools/m6_abba.py) | Arms, the seeded interleaved schedule (`schedule`), trial records and the analysis (`analyze --schedule`: it refuses records that are not the recorded schedule's cells, duplicates, and repetitions without exactly one complete unrejected attempt; correctness failures count from every attempt, rejected ones included) |
| [`tools/m6_reference.py`](../../../tools/m6_reference.py) | Reference engines on a Spark: `trace` fits and freezes the trace; `smoke` records each engine's controls per view and runs one trial of each reference arm; `run` executes a recorded schedule into a new results file (fresh processes each trial, rejected attempts rerun in the same order; it refuses pending arms and controls that failed or belong to another trace identity) |
| [`tools/reference/m6_exl3_worker.py`](../../../tools/reference/m6_exl3_worker.py) | The persistent ExLlamaV3 process (inside `llmp-exl3-reference`) |
| [`tools/reference/m6_hf_render.py`](../../../tools/reference/m6_hf_render.py) | transformers' `apply_chat_template` on the EXL3 checkpoint (inside `llmp-hf-reference`) |
| [`benchmarks/chat_render.cc`](../../../benchmarks/chat_render.cc) (`llmp_chat_render`) | Our rendering: `ReadChatAssets` on the artifact, the chosen `ChatTemplate`, `EncodeMarked`, as `Llm::RenderChat` tokenizes |
| [`tools/m6_equivalence.py`](../../../tools/m6_equivalence.py) | Output equivalence (slice M0e): captures llmpalooza's responses with their log-probabilities, judges them against the same-format reference's teacher-forced scores, and checks the repeat and leak invariants. Method, measurements and bounds: [equivalence.md](equivalence.md) |

Unit tests: [`tools/tests/test_m6_abba.py`](../../../tools/tests/test_m6_abba.py)
(bounds against brute-force binomial sums, the n = 72 design point, pass /
fail / inconclusive, invalid reference arms, rejected and rerun attempts,
duplicate and incomplete datasets, correctness failures inside rejected
attempts, schedule reproducibility, trace fitting, record tamper checks, empty
state files, short responses, control admission and results-file refusal).

## Trace

`C` = 8,192: both models' M5-approved `max_context`
([approvals.cc](../../../src/runtime/approvals.cc)). Targets: A's three history
prompts at 40%, 55% and 70% of `C`; B's request at 10%; the return adds the
fixed reply to turn 3 and a new user message, about 2% each. Caps: 128 tokens
on A and 64 on B; every prompt asks for more than its cap, and every generation
(history, outward, return, controls) must reach it: a short one stops the run
(the trace needs a new identity), it is never a rejection. Greedy decoding,
seed 42. A's system message ends at the declared shared-prefix boundary; its
rendering must be a prefix of every A request (`m6_trace.record_model`
refuses otherwise) and at least `L_prefix` = 256 tokens
([retention-policy.md](../../retention-policy.md#bounds-and-defaults); a whole
number of 64-token prefix blocks), so the history creates a shared-prefix
entry (`m6_trace.check_record` refuses a shorter one).

The record, [`trace.json`](trace.json), holds the fitted record counts, the
SHA-256 of the message lists they generate (`m6_trace.check_record` refuses a
module that no longer produces them: a changed trace is a new identity), and
for each model every request's token count and token-array hash (SHA-256 of
the compact JSON array, `[1,2,3]`), the shared-prefix length and the history
prefix a continuation hit can reuse. Messages and token arrays are regenerated,
never stored in Git.

**How the hashes were computed and checked.** The arrays are ours:
`llmp_chat_render` on the imported FP16 and EXL3 4.0 bpw artifacts. The sizes
were fitted against the pinned llama.cpp tokenizer. Each array was then
compared element by element with the reference engine's own rendering of the
same messages: llama.cpp `/apply-template` then `/tokenize` (parse special)
for the FP16 GGUF, and transformers `apply_chat_template` on the EXL3
checkpoint's `tokenizer.json` and `tokenizer_config.json` template.
The fit converged at `u1=108, u2=37, u3=37, reply=5, new=5, incidents=21`
(job `m6-m0a-refreeze-1`, `spark`; messages `290ec179…`, trace identity
`55294867…`): A1/A2/A3 = 3,273 / 4,470 / 5,668 tokens, B = 810, R = 5,990
(5,990 + 128 fits `C`); the system message renders to 259 tokens (the
shared-prefix boundary, 256 after 64-token block alignment) and R starts with
all of A3. **All twelve arrays agree exactly** with the references
(`reference_agreement: "exact"`); both models' templates render these messages
to the same tokens, so the two models' arrays are equal. The artifacts are the
v1 store's `2a061cb5…` (FP16, template `d5495a1e…`) and `cc8cd682…` (EXL3 4.0,
template `cd8e9439…`), both through the template interpreter.

## Arms

`m6_abba.py arms` prints the table. The six llmpalooza arms are declared and
pending: they need M0b's budgets and, per arm, concurrent residency (P1, P4),
partial eviction (P2), retained entries (R4) or entry spill (R5). The harness
refuses them rather than run a stand-in.

Reference arms (restore and recompute, matched and normal views) run fresh
processes each trial, one model loaded at a time:

- **llama.cpp (FP16)**, `llmp-llamacpp-reference:20261207` (b13043): the
  native router with `--models-max 1`, a child process per load; restore
  through `/slots/0?action=save|restore`. Matched: no RAM prompt cache, f16
  K/V, Flash Attention, one slot, 512-token batches, as the M0 reference
  cycle's; normal: upstream defaults.
- **ExLlamaV3 (EXL3)**, `llmp-exl3-reference:20261207` (v1.7.1): one
  persistent process that starts without a model and keeps its interpreter
  and CUDA context across loads. Restore uses upstream's disk page cache
  (`Generator(disk_cache_dir=…)`, new since v1.7): the outgoing generator
  flushes its pages at the switch (inside the timer) and the reloaded one reads
  them back as the return prompt reaches them; its granularity is 256-token
  pages, so the partial last page is recomputed. Its defaults are already the
  matched settings for this pair, so its two views coincide.

Every restore-arm switch saves the outgoing model's state (the return saves
B's, as a real switch would). Only A's state is restored cold, so only A's
saved files are written back (`fsync` of the files, so their pages are clean
and can be evicted), inside the outward switch's timer; B's save is not
flushed and nothing else adds durability. An empty state file meets either
cache condition.

## Smoke on a Spark

Job `m6-m0a-refreeze-1` (`spark`, `--gpu-functional`, cold, after the trace): first the controls,
each in a fresh process: llama.cpp matched and normal, ExLlamaV3 once.

| Engine, view | Restore = live continuation | Reused on restore | Saved state | Fresh-context = live | Every response at its cap |
| --- | --- | ---: | ---: | --- | --- |
| llama.cpp, matched | yes | 5,795 | 71,302,308 B (5,795 tokens) | yes | yes |
| llama.cpp, normal | yes | 5,795 | 71,302,308 B | yes | yes |
| ExLlamaV3 | yes | 5,632 (22 full pages) | 72,473,030 B (23 pages) | yes | yes |

llama.cpp's slot holds A3's prompt and 127 of its generated tokens, and greedy
A restates the records its fixed reply holds, so the restored prefix covers
5,795 of R's tokens. ExLlamaV3 restores whole 256-token pages only.

Then one trial of every reference arm per orientation. Every trial's B output
equals B's control, every restore arm's return equals the live continuation
and reused saved state, and every recompute arm's return equals the fresh run
with zero reuse. The times are a functional record, not measurements (n = 1,
functional slot beside other jobs):

| Orientation | Arm | Outward, s | Return, s | Return reused |
| --- | --- | ---: | ---: | ---: |
| o1 | ref-restore-matched | 6.094 | 3.599 | 5,795 |
| o1 | ref-recompute-matched | 5.244 | 4.467 | 0 |
| o1 | ref-restore-normal | 5.809 | 3.804 | 5,795 |
| o1 | ref-recompute-normal | 3.014 | 3.181 | 0 |
| o2 | ref-restore-matched | 2.847 | 2.848 | 5,632 |
| o2 | ref-recompute-matched | 3.473 | 2.562 | 0 |
| o2 | ref-restore-normal | 4.077 | 2.869 | 5,632 |
| o2 | ref-recompute-normal | 3.940 | 2.163 | 0 |

The smoke report records the trace identity (SHA-256 of the record's
canonical JSON); `run` refuses controls from another trace or with a failed
control. The controls and token arrays stay on `spark` under
`~/.local/share/llmp/m6-m0a/` (`trace/`, `smoke.json`) for M0b and M0p; nothing
raw is in Git.

## Not done here

- Pre-registration (M0p): budgets, displacement record, repetition count,
  arm-order seed, rejection criteria, kernel and tuning caches for both
  references, and the frozen-output controls per engine.
- The llmpalooza arm driver (fresh runtime per trial, `mincore` rechecks at
  timer start, ledger and spill counters, the terminal-event ordering check):
  it lands with the arms it drives.
