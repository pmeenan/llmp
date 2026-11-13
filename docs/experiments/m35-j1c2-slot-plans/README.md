<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Plans across slots (M3.5, J1c follow-up, 2026-11-13)

Slice J1c ([report](../m35-j1c-qwen35-joined-adopt/README.md#1-the-c1-slowdown-the-plan-caches-first-use-of-a-slot))
found that the first use of a step shape on each slot paid its own
lowering. On Qwen3.8-27B that was about 0.11 s. A plan's key held each
segment's slot because the GGML lowering binds each segment's state (and
verify-save) addresses into the program.

**What changed.** A shape is now lowered once and bound to each slot
assignment (`engine/plan_share.h`; docs/engine-components.md, "Plans across
slots").

- **The lowering.** It records what it bound from `Addresses::state` and
  `Addresses::save`, and what it derived from them: state banks, fused
  rope-store operands, views and tensor uses (`LoweredStep::rebinding`).
- **Rebinding.** `StepProgram::Rebind` moves a program to another
  assignment's addresses (`ggml::RebindTable`, `ggml::Rebind`), then:
  - checks every bound launch, as a lowering does;
  - refuses any descriptor that does not follow its moved state;
  - leaves the program to be bound again.
- **The runner.** It keeps each lowered, rebindable, unrouted program by its
  slot-free key. Another assignment's plan-cache entry is a `SlotProgram`
  over the same program, made when the two assignments' regions have equal
  residues modulo the reservation alignment.
  - Each entry keeps its own captured graphs and its own tensor uses.
  - The shared program is bound to the entry's slots before any bind, run,
    position or record.
  - Routed programs (DeepSeek V4) are not shared.

[prereg-j1c2.json](prereg-j1c2.json) (`785e2697…d4af`) was printed first by
every timing job. Old arm: main `cce83cb8` (refbuild `5db4f371…`, runtime
`7adf6342…`). New arm: runtime `f77718ea…`. Host: `spark-b`.

## Correctness

- **The rebound program equals a fresh lowering.** Two unit tests rebind a
  lowered step to another assignment and compare it with a fresh lowering
  for that assignment: every descriptor, input, output and tensor use
  matches, and so it does again after rebinding back.
  - `ComponentsQwen2.RebindBindsWhatLoweringForTheOtherSlotsBinds` covers
    Qwen2.5 prefill, decode and joined steps whose owners' regions overlap.
  - `GgmlLowerQwen38Test.RebindBindsWhatLoweringForTheOtherSlotsBinds`, from
    the review, covers Qwen3.8 with MTP. It runs verify, draft, prefill and
    commit with one and two owners, and checks each descriptor's shape,
    strides, sources and op parameters, plus plan steps, lanes and saves.
- **The outputs are bit-identical.** `DensePlansAcrossSlotsGpu` runs Qwen2.5
  0.5B FP16 and EXL3 4.0 at four slots, with sharing on and with each
  assignment lowered afresh (`set_share_plans(false)`). The heads, tokens and
  logits are bit-identical:
  - lone owners, with owner 0 run again last;
  - owners with different prompts taking turns;
  - joined pairs.

  The lone owners' outputs are also bit-identical to one another (a fixed
  composition). FP16 lowered 3 programs, shared 7 and rebound 11–15 times;
  EXL3 rebound 12–27 times.
- **No frozen pin moved.** The touched families' `gpu` and `models` tests
  pass on spark-b: `Qwen38|Dsv4` (155), the dense decoders (68) and the
  Gemma areas (job `j1c-gpu3`).

## Speed (coarse D-085 rule: at most 10% slower)

**Lone prompt** (`job.sh c1`, 12 slots; J1c's `c1gate.py`):

| | Old | New |
| --- | --- | --- |
| Warm lone 1,024-ID prompt (median) | 0.9868 s | 0.9902 s (1.003; rule ≤ 1.03, passes) |
| Each slot's first lone prompt (median of slots 2–12) | 1.0889 s | 0.9890 s |
| First use's extra cost a slot | 0.102 s | −0.001 s |

The first-shape lowering saved is **0.103 s a slot**. The new arm lowered
the 1,024-row prompt step once (0.130 s). It made the other 11 slots' plans
from it in 15.5 ms in total (1.4 ms each); its 16 rebinds took 23 ms.

**Qwen3.8-27B chat cells** (`job.sh chat`, five rounds; medians):

| Cell | Decode tok/s old / new | Ratio | 1-token wall old / new | Ratio |
| --- | --- | --- | --- | --- |
| C1 | 11.14 / 11.14 | 1.000 | 1.098 / 0.999 s | 0.910 |
| C2 | 20.49 / 20.49 | 1.000 | 2.052 / 2.050 s | 0.999 |
| C4 | 36.53 / 36.75 | 1.006 | 4.207 / 4.094 s | 0.973 |

J1c reported C1's 1-token wall as 1.109 times its warm value, from cold
plans. It is now at its warm value.

**Joined prefill waves** (`job.sh prefill`, J1c's waves; new / old wave wall):

| L \ C | TTFT 2 | TTFT 4 | TTFT 8 | E2E 2 | E2E 4 | E2E 8 |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 0.599 / 0.603 | 0.653 / 0.651 | **1.426** / 0.695 | 0.930 / 0.922 | 1.000 / 1.000 | 0.998 / 0.995 |
| 256 | 0.822 / 0.816 | 0.837 / 0.836 | 0.995 / 0.999 | 0.938 / 0.938 | 1.000 / 0.997 | 0.999 / 1.003 |
| 1,024 | 0.928 / 0.938 | 0.995 / 1.002 | 0.994 / 1.003 | 0.962 / 0.964 | 0.998 / 1.001 | 0.996 / 0.999 |

Each cell gives the first run (old, then new arm) and the rerun (new, then
old).

- **One cell missed and passed on its rerun.** In the first run, 64 × 8's
  single timed TTFT wave took 0.90 s in the new arm. That equals its warm
  wave, in which two of the requests had composed apart (0.19 s). Under the
  prereg, it was rerun with the arms in the other order: 0.695. The mean of
  the two ratios, 1.06, passes.
- **Lowering per arm.** The new arm lowered 17 programs and shared 12. The
  old arm lowered 28.
- **What the ratios show.** Short, narrow waves are up to 40% faster, since
  their first use on a slot no longer lowers.

**DeepSeek V4 Flash** (`speed_gate.py`, deepseek family, 2 ABBA blocks).
These are the mean slowdowns of new against old:

| Metric | C1 | C2 | C4 |
| --- | --- | --- | --- |
| decode tok/s | +0.53% | +0.29% | −0.15% |
| prefill s | +0.22% | +0.44% | +0.33% |
| wall tok/s | +0.30% | +0.39% | +0.24% |

DeepSeek's programs are routed, so they are not shared; this is the A/A
the change should give. Peak memory was −0.04 GiB. The gate tool's own
verdict step was not run (a wrong flag in the job's last step); these means
come from its per-run records.

## The 2,048-row joined-step cap stays

`job.sh cap` re-ran K1's cap waves on the new runtime: Qwen3.8-27B Q4_K_M,
chunk 4,096, 8 slots, grouped MMQ tiles, one warm and five timed waves. The
cells are median wave walls:

| Wave | Cap 2,048 | Unbounded | Ratio |
| --- | --- | --- | --- |
| 2 × 4,096 IDs | 8.047 s | 8.133 s | 1.011 |
| 8 × 1,024 IDs | 8.234 s | 8.517 s | 1.034 |

K1's registered rule drops the cap only if the unbounded wall is at most
0.97 of the cap's on one wave and at most 1.01 on the other. Neither wave
qualifies, so `kQwen35Policies` keeps `joined_prompt_rows = 2048`. With
plans shared, wider joined steps are still no faster; the cap is still the
fastest measured option.

## Files

- [prereg-j1c2.json](prereg-j1c2.json): the rules.
- [job.sh](job.sh): the runs.
- [summarize.py](summarize.py): the old/new medians and the rules.
- J1b's `arms.py` gains `--env`, and K1's `arms.py` gains `--single`.

Raw outputs are on `spark-b` under `~/scratch/j1c2/` and
`~/.local/share/llmp/jobs/j1c-*`, outside Git.
