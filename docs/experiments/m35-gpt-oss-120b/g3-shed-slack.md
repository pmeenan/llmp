<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G3c: the shed wait's slack and its adoption rule (pre-registered 2026-11-06)

Written before the run that adopts it (job `g3c-gate2`, `spark`), whose
first step prints this file's `sha256sum`. It is not edited after that job
starts.

**Why.** The two-block gate `g3c-gate` (main `bcc8016e…` against G3
`efc9381b…`, dedicated mode, sampled requests) put Qwen3.8 GGUF C2 decode
1.86% slower (sd 0.63%; every new run below every old one). Each run's
charges blocked 380–713 times for 98–222 ms in all. Those are a step's
small host payments (sampled logits, rows × vocabulary × 4 B), each
waiting for one or two handles' release.

**The slack.** A charge waits only while more than `kShedSlack` bytes of
shed handles are not yet released (`NodeSettings::shed_slack`). Fewer ride
on the lane's own release, so physical use may pass the budget by at most
that much, briefly. The bound comes from the uncounted margin's measured
slack:

- `kUncountedMargin` is 6 GiB (`src/runtime/memory_guard.h`);
- the largest uncounted memory measured is 5.4 GiB (other models,
  docs/experiments/long-context), and 3.10 GiB for gpt-oss (`g3b-prime2`,
  peak use minus budget, chunks 4,096/6,144/8,192: +3.10/+2.28/+2.77 GiB);
- the smallest slack is therefore 6 − 5.4 = 0.6 GiB.

**`kShedSlack` = 256 MiB** (128 handles), under half the smallest slack,
leaving at least 0.34 GiB. It covers a decode step's host payments with
room (gpt-oss C4: 3.2 MB; Gemma's 262K vocabulary at C12: 12.6 MB), and a
scoring chunk's outputs (4.9 GB at 6,144 rows) still wait.

**Adoption rule.** Adopted if, on the same two families, sampling seed and
two-block ABBA protocol as `g3c-gate` (old arm main `bcc8016e…`):

1. no decode or prefill metric's two-block mean slowdown exceeds +1.0%
   (a metric between +0.5% and +1.0% continues to the full gate, per the
   tiered rule);
2. the gpt-oss depth runs at chunks 4,096, 6,144 and 8,192 in dedicated
   mode still complete, with peak use minus budget at most
   +3.10 GiB + 0.25 GiB = +3.35 GiB.

Otherwise it is not adopted and the slice reports the gap.
