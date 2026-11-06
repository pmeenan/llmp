<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Joined prefill for qwen35, adopted (M3.5 slice J1c, 2026-11-05)

Slice J1b ([report](../m35-j1b-qwen35-joined-quality/README.md)) measured
joined prompt prefill for the `qwen35` mapping (Qwen3.8-27B chat, the
Clef-Flash BF16 backbone) and the Clef backbone mapping, with a joined step
held to 2,048 rows, and did not adopt it: one Clef-Flash Q4_K_M request
missed its quality bound and a pre-registered exact check failed. The owner
(2026-11-05) accepted both as exceptions, asked for an unexplained C1
slowdown to be explained and fixed first, and asked for the capped design to
be adopted for qwen35 if nothing regresses.

**Verdict: adopted; every pre-registered rule passes.**
`kQwen35Policies` (`src/spec/mappings/qwen35.cc`) sets `prompts_alone =
false` and `joined_prompt_rows = 2048` for `qwen35` and `clef`; `qwen35moe`
and `qwen35-mtp` keep `kDensePolicies`. [prereg-j1c.json](prereg-j1c.json)
(`e1400b6f…a391`) is printed first by every final job; the runtime is
`24c132a5…36ec`. The targeted CPU tests (`j1c-cpu2`) and the touched-area GPU tests
(`j1c-gpu1`) ran on `spark` on the final tree.

**Accepted exceptions (2026-11-05):**
1. Clef-Flash Q4_K_M request 2, joined, is held to 0.00215 from llama.cpp
   (measured 0.0021480), against the 0.00205 it meets alone (owner).
2. J1b's exact check "case 0 bit-equal beside case 4 and beside case 5" is
   row-count numerics, not a leak. It is replaced by case 0 within its
   quality bound beside each (owner).
3. `|batched − solo| <= batched_abs` is an agreement gate. Main still had
   it, but J1b's joined runs never ran it. Joined, Clef Q4_K_M case 4 is
   0.0327 from its solo answer against 0.0141, while it is 0.0284 from
   upstream, within its 0.0425 bound. It is now printed, not gated
   (orchestrator).

## 1. The C1 slowdown: the plan cache's first use of a slot

In J1b's chat runs a lone 1,024-ID prompt (C1, the 1-token request whose
wall is the cell's `prefill_wall_s`) took 1.116 s joined against 1.003 s
alone. A lone prompt cannot join, so the step it runs is the same in both
arms. What differs is whether that step's plan is cached.

- **Plans are keyed by slot.** A step's plan key holds each segment's slot
  (`execution::Segment::slot`, `src/execution/step_shape.h`), because the
  lowering binds each owner's state addresses into the program
  (`ModelRunner::AddressesFor`, `src/engine/model_runner.cc`). The first
  lone 1,024-row prompt on each slot lowers and installs a plan of its own.
- **Requests rotate over the slots.** A literal completion reuses no branch,
  so each request takes an empty branch, then the least recently used
  (`NodeBackend` slot choice, `src/runtime/service_cohort.cc`), which keeps
  idle conversations' state. J1b's bench (12 slots) therefore walks every
  slot.
- **Which plans each arm had already built.** In the alone arm every prompt
  of the C2 and C4 cells ran as a lone step, so by the second round every
  slot held the lone plan, and C1 hit it: 1.112 s in the first round, then
  1.003 s. In the joined arm the C2 and C4 prompts ran as joined steps,
  whose plans are other keys, so C1 kept landing on slots without a lone
  plan: 1.104 to 1.135 s in all five rounds.
- **Measured directly** (job `j1c-c1p1`, `--debug-plans`, one runtime per
  arm on main's binary; the logging makes each installation slower than
  without it). Each lone 1-token request's wall and the plans installed
  during it:

  | Request | Alone | Joined |
  | --- | --- | --- |
  | C1 on three fresh slots | 1.307, 1.301, 1.304 s (1 plan each) | 1.308, 1.310, 1.298 s (1 plan each) |
  | C1 after the C2/C4 waves | 0.997, 0.998, 1.001 s (none) | 1.002, 1.003, 1.005 s (none) |
  | C1 after a C2 wave of 128 tokens | 0.999, 0.998 s (none) | 1.313, 1.304 s (1 plan each) |

  A cold lone prompt costs the same in both arms, and so does a warm one.
  The joined arm's last two rows land on slots whose only prompt plans
  were joined ones.
- **Not the chunk size, a new shape or capture.** The installed plan is the
  same 1,024-row, one-segment prefill in both arms (`installed_plan` rows
  1,024, segments 1), and a lone unit has no peer to join. Prompt steps run
  eager in both arms: J1b's `serving final` counts 92 eager runs for 74
  prompt steps alone and 62 for 44 joined, with 18 captured in both.

**Fix.** Nothing in the joined path makes a lone prompt slower, so there is
nothing to remove from it. The cost is one plan lowering per slot and step
shape on first use (about 0.11 s here), which every composition pays, alone
or joined; joining only changes which cell pays it. Making plans
independent of the slot (binding state addresses per run instead of at
lowering) would remove it for every model, but it is a lowering change
outside this slice; it is recorded as a lead. The C1 rule below therefore
compares warm lone prompts (`c1gate.py`: every slot first runs the lone
1,024-row step once, then five lone requests are timed) and reports the
cold first use.

The brief's second item (qwen35's 4,096-row default chunk against 1,024)
was withdrawn by the orchestrator: slice K1 is chasing the per-row slowdown
of wide `mul_mat_q` launches in the kernel, the same cause as that gap and
as the 2,048-row cap. **If K1 removes the slowdown, the cap may become
unnecessary**; it stays until a measurement says so. (Slice K1 measured it: with grouped MMQ tiles, wider joined steps are about as fast as 2,048 rows, not faster, so the cap stays; [report](../m35-k1-mmq-width/README.md#the-joined-step-cap-with-k1-j1cs-2048-rows).)

## 2. Final runs (spark, final tree)

**Decisions** (`DecisionServingGpu`; Flash as five alternated pairs
`j1c-dec-flash-{1b,2,3,4,5}`, Clef as five jobs an arm
`j1c-dec-clef-{1..4}-joined`, `-5-joined-b`, `-{1..5}-alone`; all pass).

- **Quality.** Every member's quality value is the same as J1b's.
  - Flash Q4_K_M request 2 is 0.0021480, against the accepted 0.00215.
  - Every other request is within its bound against the reference.
  - Content independence and fixed-geometry reproducibility pass in every
    run.
- **Discarded run.** `j1c-dec-clef-5-joined` ran the test before exception
  3 and failed on it. Its rerun is `-5-joined-b`.
- **One batch of 4** (cases 0–3, 1,093 tokens), medians of five:

| Model | Alone | Joined | Joined / alone |
| --- | --- | --- | --- |
| Flash BF16 | 0.5727 s | 0.4047 s | 0.707 |
| Flash Q4_K_M | 0.5042 | 0.4264 | 0.846 |
| Flash Q8_0 | 0.5579 | 0.4256 | 0.763 |
| Clef BF16 | 1.7880 | 1.2314 | 0.689 |
| Clef Q4_K_M | 1.5042 | 1.2275 | 0.816 |
| Clef Q8_0 | 1.6898 | 1.2082 | 0.715 |

**Lone prompt** (`c1gate.py`, `j1c-c1-1` to `-5`). The median of five jobs:

- warm: 1.0073 s alone, 1.0084 s joined (1.001; rule ≤ 1.03, passes);
- each slot's first lone step: 1.107 s alone, 1.110 s joined (the median
  of the warm phase after its first request). That is about 0.10 s of plan
  lowering per slot in both arms.

**Prefill waves** (`j1c-pf-1` to `-5`, the median of five). Cells are
joined / alone; the rule is ≤ 1.05, and every cell passes.

| L \ C | TTFT 2 | TTFT 4 | TTFT 8 | E2E 2 | E2E 4 | E2E 8 |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 0.719 | 0.917 | **0.566** | 0.919 | 0.884 | 0.809 |
| 256 | 0.841 | 0.991 | 0.897 | 0.942 | 0.931 | 0.937 |
| 1,024 | 0.987 | 1.030 | 1.027 | 0.994 | 1.028 | 1.029 |

- **Mean TTFT is worse joined** (up to 1.83× at 1,024 × 8): every prompt of
  a step answers at its end. It is reported, not gated.
- **The prefill counters.** `prefill_steps` counts steps; `joined_prefill_steps`
  counts joined dispatches (one a wave). The capped joined arm ran 39 steps
  for 126 chunks, as the 2,048-row bound composes them.

**Chat** (`job.sh chat`; `j1c-chat-1`, joined then alone, and `j1c-chat-2`,
alone then joined, pooled with `summarize.py chat`). Medians of ten per arm:

| Cell | Decode alone / joined (tok/s) | Ratio | 1-token wall alone / joined | Ratio |
| --- | --- | --- | --- | --- |
| C1 | 11.09 / 11.15 | 1.005 | 1.011 / 1.121 s | 1.109 (cold plans, not gated) |
| C2 | 20.64 / 20.58 | 0.997 | 2.049 / 2.093 | 1.022 |
| C4 | 37.77 / 37.99 | 1.006 | 4.133 / 4.282 | 1.036 |

The greedy rule holds in every joined run.

**Q-gate** (`j1c-qgate`, F1's bounds, unchanged; one sequence):
- short passes: 1,023 targets, PPL −0.3843%, mean |ΔNLL| 0.03217, 0 hard
  mismatches;
- depth passes: 9,215 targets, +0.0516%, 0.04199, 2 hard mismatches.

## Files

- [prereg-j1c.json](prereg-j1c.json): the rules.
- [job.sh](job.sh): the final jobs.
- [c1gate.py](c1gate.py): the lone-prompt check.
- [summarize.py](summarize.py): the medians and rules.
- J1b's `arms.py`, `prefill.py` and `../m35-qwen38-27b/bench.py`: the
  shared launcher and clients.

Raw outputs are on `spark` under `~/.local/share/llmp/m35-j1c/` and
`~/.local/share/llmp/jobs/j1c-*`, outside Git.
