<!--
SPDX-FileCopyrightText: 2026 llmpalooza contributors
SPDX-License-Identifier: Apache-2.0
-->
# T6a-2: device-sampled plain decode (results)

Pre-registration: [prereg-e2e.json](prereg-e2e.json) (bounds unchanged).
Arms: old = main bbbfb010 refbuild, new = this slice, both spark-native on
spark-b, one model a run. Harness: `e2e.py` (distribution, greedy,
reproducibility) and `tools/speed_gate.py run --sample 1` (every request
samples at temperature 1). Judge outputs: `results/judge-*.json`.

Deviation from the prereg text: four slots, not eight. Eight slots with a
4096 prefill chunk refuse to serve on both arms (qwen38-gguf: "more tokens or
selected experts than MMQ's expert maps hold"); the speed gate's own four slots
serve. The e2e never has more than two requests in flight.

## Distribution, greedy, reproducibility

| Model | dist (4 cells) | min z host-vs-host | categories | same token for the same key | greedy solo | greedy beside a sampled peer | repro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen38-modelopt | pass (z -9.1 to -5.4; bound 4.75) | 0.73 max | 8-20 | 255-256 / 256 | 4/4 equal | 4/4 equal | pass |
| deepseek | pass (z -8.9 to -2.9) | 0.32 max | 8-19 | 239-256 / 256 | 4/4 | 4/4 | pass |
| deepseek-iq2xxs | greedy and repro only | | | | 4/4 | 4/4 | pass |
| qwen38-gguf | greedy and repro only | | | | 4/4 | 3/4 (see below) | pass |

Negative z: the device draws agree with the host's more closely than two
independent host runs do (the same key gives the same token). `sampled_tokens`
is positive on every new arm. Fixed-C2 compositions reproduce and the greedy
owner's tokens do not follow the peer's seed.

### The qwen38-gguf greedy-beside-peer miss

The judge fails `greedy replies beside a sampled peer differ from main's` for
prompt 3 only. The check compares main's mixed run with ours, but the peer's
sampled tokens differ between arms there (one boundary draw), which changes
the batch's contents. Main's own greedy output beside a peer already differs
from its solo output on 3 of 4 prompts on this model (the same prompts, at
the same first-divergence character, in both arms: 116, 166 and 145), so
greedy output is not invariant to composition on main. Old and new mixed
outputs are identical on prompts 0-2; prompt 3 diverges from its own solo at
character 145 in both arms and from main's mixed at 186. Per AGENTS.md rule
11 the exact check holds where the composition is identical (it does on 3 of 4
and on all 4 of the other three models), and this is not a defect in greedy
rows.

## Speed (decode tok/s, mean of 2 runs per arm; bound new >= main / 1.10 = 0.909)

| Model | C1 | C2 | C4 | C8 wall tok/s (no decode metric) |
| --- | --- | --- | --- | --- |
| qwen38-gguf | 1.003 | 1.010 | 1.042 | 1.004 |
| qwen38-modelopt | 1.019 | 1.047 | 1.081 | 1.035 |
| deepseek-iq2xxs | 0.993 | 1.014 | 1.038 | 1.007 |
| deepseek | 0.994 | 1.005 | 1.021 | 1.007 |

Ratios are new / old. Every cell is within the bound; none is slower than 0.7%
at C1 and the device path is faster at C4.
