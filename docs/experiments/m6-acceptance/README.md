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

`m6_abba.py arms` prints the table. The five llmpalooza arms `J-all`,
`J-partial`, `J-spill`, `J-whole`, and `J-whole-spill` are runnable via
`tools/m6_reference.py run` / `smoke` (with `--runtime`, `--budgets` or
`--b-all`/`--b-half`, and `--startup-host-bytes`; `J-whole`/`J-whole-spill`
enable `LLMP_DIAGNOSTIC_WHOLE_MODEL_CONTROL=1`, and `J-spill`/`J-whole-spill`
set `retained_state_gib = 0`). `J-recompute` remains pending until a
no-retention mode disables live-history reuse on partially retained models.
`m6_abba.py schedule` accepts `--repetitions`, `--arms`, `--orientations`, and
`--caches` for lean targeted schedules.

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

## M0b budgets, displacement & arms (2026-12-19)

Measured on `spark-b` (GB10, `llmp-runtime` built from `f7112bf15` +
`LLMP_DIAGNOSTIC_WHOLE_MODEL_CONTROL`, `spark-native`,
`-DLLMP_CUDA_ARCHITECTURES=121`, job `m6-m0b-build`, `ServiceDiagnostics.*`
12/12). Artifacts: `2a061cb5…` (FP16 GGUF) and `cc8cd682…` (EXL3 4.0 bpw).

### Sizing probe (`m6-m0b-size2`, `--gpu-functional`, 16 GiB diagnostic cap)

| Quantity | Value (bytes) | Value (MiB) | Notes |
| --- | ---: | ---: | --- |
| `F` (fixed catalog, incl. workspace at 16 GiB cap) | 2,824,028,747 | 2,693.2 | `runtime` 1,795.3 + `staging` 59.9 + `scratch` 838.0 |
| `J` (shared workspace at 16 GiB cap) | 878,706,688 | 838.0 | activations 742.0 + pool 96.0 (auto-scales to 442.0 MiB at 4.0 GiB cap) |
| Outside `budget_` reserves | 687,388,224 | 655.5 | `plan_floor` 311.0 + `host_inputs` 88.5 + `request_memory` 256.0 |
| `startup_host_bytes` (retained host metadata) | 1,132,462,080 | 1,080.0 | `ceil_extent(1,130,550,847)` retained host bytes after parser loan |
| `W_fp16` (`E_fp16` weights only) | 1,300,234,240 | 1,240.0 | 620 × 2 MiB extents |
| `W_exl3` (`E_exl3` weights only) | 612,368,384 | 584.0 | 292 × 2 MiB extents |
| `R` (8K context single-slot KV) | 100,663,296 | 96.0 | identical for FP16 and EXL3 |
| `R_fp16` / `R_exl3` (trace peak A, live regions) | 201,326,592 / 301,989,888 | 192.0 / 288.0 | 2 live regions (FP16) / 3 live regions (EXL3) after A1→A2→A3 |
| `S_fp16` / `S_exl3` (retained after A3) | 205,520,896 / 306,184,192 | 196.0 / 292.0 | 1 shared_prefix + 3 continuation entries |
| `S_B` (retained after B, either model) | 100,663,296 | 96.0 | 1 continuation entry |
| `B_all` (selected, co-resident control) | **5,637,144,576** | **5,376.0** | 0% displaced on both `o1` (`4,868.2 MiB` peak) and `o2` (`5,126.3 MiB` peak) |
| `B_half` (selected, partial-eviction budget) | **4,299,161,600** | **4,100.0** | `fixed` 2,322.0 MiB at 4.0 GiB cap; strictly partial displacement in every cell |

*Notes:*
- Explicit `LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES=1132462080` is required because
  `auto` checks the temporary startup parser loan against
  `LLMP_DIAGNOSTIC_NODE_CAP_BYTES` (`CheckStartupHostAllowance` refuses
  `bytes > cap` when the cap is 4.0–5.25 GiB).
- Under `B_half = 4,614 MiB` (`m6-m0b-disp2`), `o1` displaced 0.0 MiB because
  auto-sized workspace shrank from 838 MiB to 442 MiB (`fixed = 2,322 MiB`).
  Sweeping `4,400–4,100 MiB` (`m6-m0b-tune`) selected `B_half = 4,100 MiB` so
  every extent-level `(orientation, arm)` pair displaces strictly
  `0 < displaced < W_A` (`11.8%–53.1%`).
- Cold Direct I/O `mincore` diagnostic (`m6-m0b-tune`): `condition(..., "cold")`
  brings both shards to `0.0`. Startup reads only the safetensors header
  (16 pages = 64 KiB on FP16, `5.20e-5`; 32 pages = 128 KiB on EXL3,
  `2.22e-4`). Across `after_readyz → after_a3 → after_b → after_r`, **0
  additional pages** enter the page cache. `run_llmp_trial` checks both
  `at_start <= after_readyz` and `at_start < 0.001`.

### Displacement & timing matrix (`m6-m0b-final2`, `--gpu` exclusive, `n = 1`)

All 20/20 cells `valid=True` (`outward reused = 0`, `return reused = 5,795`,
0 pages gained during Direct I/O, all caps reached).

| Orientation | Cache | Arm | Outward, s | Return, s | Displaced (MiB / %) | Written, MiB | Store out/ret, MiB | `M_state` cap, MiB |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| o1 | cold | J-all | 0.414 | 0.205 | 0.0 / 1,240.0 (0.0%) | 0.0 | 0.0 / 0.0 | 1,718.0 |
| o1 | cold | J-partial | 0.516 | 0.213 | 146.0 / 1,240.0 (11.8%) | 676.0 | 484.0 / 676.0 | 442.0 |
| o1 | cold | J-spill | 0.451 | 0.192 | 160.0 / 1,240.0 (12.9%) | 288.0 | 192.0 / 288.0 | 0.0 |
| o1 | cold | J-whole | 0.558 | 0.380 | 1,240.0 / 1,240.0 (100.0%) | 676.0 | 484.0 / 676.0 | 442.0 |
| o1 | cold | J-whole-spill | 0.455 | 0.338 | 1,240.0 / 1,240.0 (100.0%) | 288.0 | 192.0 / 288.0 | 0.0 |
| o1 | warm | J-all | 0.398 | 0.191 | 0.0 / 1,240.0 (0.0%) | 0.0 | 0.0 / 0.0 | 1,718.0 |
| o1 | warm | J-partial | 0.558 | 0.231 | 146.0 / 1,240.0 (11.8%) | 676.0 | 484.0 / 676.0 | 442.0 |
| o1 | warm | J-spill | 0.461 | 0.183 | 168.0 / 1,240.0 (13.5%) | 288.0 | 192.0 / 288.0 | 0.0 |
| o1 | warm | J-whole | 0.507 | 0.397 | 1,240.0 / 1,240.0 (100.0%) | 676.0 | 484.0 / 676.0 | 442.0 |
| o1 | warm | J-whole-spill | 0.446 | 0.336 | 1,240.0 / 1,240.0 (100.0%) | 288.0 | 192.0 / 288.0 | 0.0 |
| o2 | cold | J-all | 0.223 | 0.262 | 0.0 / 584.0 (0.0%) | 0.0 | 0.0 / 0.0 | 1,481.9 |
| o2 | cold | J-partial | 0.425 | 0.352 | 174.0 / 584.0 (29.8%) | 772.0 | 580.0 / 772.0 | 442.0 |
| o2 | cold | J-spill | 0.327 | 0.354 | 310.0 / 584.0 (53.1%) | 384.0 | 288.0 / 384.0 | 0.0 |
| o2 | cold | J-whole | 0.363 | 0.385 | 584.0 / 584.0 (100.0%) | 772.0 | 580.0 / 772.0 | 442.0 |
| o2 | cold | J-whole-spill | 0.329 | 0.345 | 584.0 / 584.0 (100.0%) | 384.0 | 288.0 / 384.0 | 0.0 |
| o2 | warm | J-all | 0.252 | 0.321 | 0.0 / 584.0 (0.0%) | 0.0 | 0.0 / 0.0 | 1,481.9 |
| o2 | warm | J-partial | 0.397 | 0.391 | 170.0 / 584.0 (29.1%) | 772.0 | 580.0 / 772.0 | 442.0 |
| o2 | warm | J-spill | 0.337 | 0.362 | 310.0 / 584.0 (53.1%) | 384.0 | 288.0 / 384.0 | 0.0 |
| o2 | warm | J-whole | 0.378 | 0.385 | 584.0 / 584.0 (100.0%) | 772.0 | 580.0 / 772.0 | 442.0 |
| o2 | warm | J-whole-spill | 0.309 | 0.339 | 584.0 / 584.0 (100.0%) | 384.0 | 288.0 / 384.0 | 0.0 |

## M0d EXL3 + FP16 matched switching controls (2026-12-19)

Job `m6-m0d-smoke2` (`spark-b`, `--gpu` exclusive): captured via
`tools/m6_equivalence.py capture` across all 5 arms (`J-all`, `J-partial`,
`J-spill`, `J-whole`, `J-whole-spill`) in both orientations at `B_all = 5,376 MiB`,
`B_half = 4,100 MiB`, `startup_host_bytes = 1,080 MiB`, checked with
`m6_equivalence.py repeat` vs `J-all` against `equivalence-bounds.json`:

- **16/16 checks `ok=True`, 0 token divergences** across every arm and request.
- `o2` (`A = EXL3, B = FP16`): `fp16:B` `sha=c1712f518091` (64/64, reused 0,
  max KL `3.434e-16`), `exl3:R` `sha=549fc66b9f5a` (128/128, reused 5,795, max KL
  `3.331e-16` on `J-partial`/`J-whole` and `5.236e-03` on
  `J-spill`/`J-whole-spill`, below M0e repeat bound `0.02`).
- `o1` (`A = FP16, B = EXL3`): `exl3:B` `sha=b00a8cb8dde2` (64/64, reused 0,
  max KL `3.342e-16`), `fp16:R` `sha=549fc66b9f5a` (128/128, reused 5,795, max KL
  `3.331e-16` on `J-partial`/`J-whole` and `4.349e-06` on
  `J-spill`/`J-whole-spill`, below M0e repeat bound `0.0002`).

### 1-rep smoke trial (`tools/m6_reference.py run` + `m6_abba.py analyze`)

Same job `m6-m0d-smoke2`: `m6_abba.py schedule --seed 20261219 --repetitions 1
--arms J-partial,J-spill` executed all 8 cells in 75 s with
`correctness_failures = 0`, `rejected = []`, `verdict = inconclusive` (expected
at `n = 1` with no reference arms):

- `o1`: cold `J-partial` `0.507 / 0.188 s` (`disp 146.0 MiB`), cold `J-spill`
  `0.453 / 0.168 s` (`disp 160.0 MiB`); warm `J-partial` `0.525 / 0.210 s`,
  warm `J-spill` `0.473 / 0.190 s`.
- `o2`: cold `J-partial` `0.403 / 0.407 s` (`disp 170.0 MiB`), cold `J-spill`
  `0.315 / 0.364 s` (`disp 310.0 MiB`); warm `J-partial` `0.406 / 0.349 s`,
  warm `J-spill` `0.316 / 0.356 s`.

## Not done here

- Pre-registration (M0p, committed apart per D-079): pin `B_all`, `B_half`,
  `startup_host_bytes`, and the owner's 2026-12-19 lean acceptance schedule
  (`n = 4–6`, `J-partial` + `J-spill` (+ `J-all` optional) vs matched reference
  floor, amending D-055).
- `J-recompute` (requires a no-retention mode disabling live-history reuse).
- Full terminal-event ordering assertion parsed from the Perfetto trace JSON
  (currently recorded in `trace_summary` and timed from client `min(prev_terminal_ns, send_ns)`).
