<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G7: the node pool's refill gap and its adoption rule (pre-registered 2026-11-06)

Written before the run that adopts it (job `g7-gate`, `spark`), whose first
step prints this file's `sha256sum`. It is not edited after that job starts.

**Why.** The churn counters (job `g7-churn2`, `spark`, one sampled run per
arm and family, dedicated mode) show the per-step shed-and-refill churn on
both arms, before G3 (`418bd098^` plus the counters) and on main
(`57e71003` plus the counters):

| Family | Arm | Releases | Sheds | Handles a shed | Release ms | Blocked waits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 GGUF | pre-G3 | 851 | 291 | 2.9 | 373 | (none) |
| Qwen3.8 GGUF | main | 1,228 | 412 | 3.0 | 72 | 411 (109 ms) |
| gpt-oss | pre-G3 | 1,650 | 735 | 2.2 | 145 | (none) |
| gpt-oss | main | 1,423 | 634 | 2.2 | 124 | 634 (251 ms) |

Each run has about 768 decode steps, so a step releases and later recreates
1.1–2.1 handles: a charge for its host payments crosses a 2 MiB boundary,
displaces pool handles (the pool fills the headroom), and its return
refills them. Each released handle is created again by a refill (about
68 µs each on main). G3 added the charge's wait for that release (G3b's
blocked waits), which is what it costs beyond the churn already there.

**The gap.** A managed pool's refills stop `refill_gap` handles short of
the headroom (`scheduler::ReserveSettings::refill_gap`,
`engine::NodePool::refill_gap`). Sheds still follow the headroom itself,
so invariant 5 and G3's wait are unchanged: the gap only makes the pool
hold less. A charge within the gap sheds nothing, so it does not wait.
Once it is returned, nothing is refilled.

**`kPoolRefillGap` = 256 MiB** (128 handles), the runtime's value for the
dedicated pool. It is over 40 times the largest shed measured above
(3 handles) and 20 times Gemma's 262K-vocabulary C12 step payment
(12.6 MB). Its only cost is that a load needing more than the pool holds
creates up to 128 handles itself, about 9 ms at 68 µs each. No memory is
added: physical use falls by up to 256 MiB.

**Adoption rule.** The fix is adopted if, against main `57e71003` (old arm),
on Qwen3.8 GGUF and gpt-oss, two ABBA blocks, `--sample 1`, dedicated mode,
the tiered rule:

1. every decode and prefill metric's two-block mean slowdown is at most
   +0.5% (tier-1 pass). A metric between +0.5% and +1.0% continues to the
   full gate (`speed_gate.py verdict`, up to the family's maximum blocks)
   and must pass there. A metric above +1.0% fails.
2. the gpt-oss depth runs at chunks 4,096, 6,144 and 8,192 in dedicated
   mode still complete, with peak use minus budget at most +3.35 GiB
   (G3c's bound, unchanged).
3. the memory_modes tests and the targeted CPU set pass.

Otherwise it is not adopted and the slice reports the gap.
