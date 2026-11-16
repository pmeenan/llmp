<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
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

## T6a-3: device-scored logprobs

[Pre-registration](prereg-scores.json) (amended after the first probe, before
any judged run: the leak check's composition), harness [scores.py](scores.py),
spark-b, new arm this slice's spark-native `llmp-runtime`, old arm the
refbuild of main 65aaeab6, the T6a-2 configs (four slots).

| Gate | Qwen3.8 GGUF | DeepSeek V4 Flash (v1) |
| --- | --- | --- |
| prompt_logprobs 5 (device) against 21 (host), 4,305 tokens | worst 1.6e-6 | worst 9.9e-7 |
| greedy logprobs 5 against main (host) | texts equal, worst 1.6e-6 | texts equal, worst 4.6e-7 |
| sampled: logprobs 5 against none, same seeds | tokens equal (4/4) | tokens equal (4/4) |
| A beside B (seed 12/top 5, seed 13/top 3), 4 each | same reply set under both | same reply set under both |
| scored_rows (device path used) | 5,049 | 5,038 |

Bound 3e-5 (prereg). The probe found A's replies in two bit-identical
classes that both peers produced: whether the two prompts' prefills join
varies with arrival, not with the peer's seed or top.

Speed (ABBA, old/new/new/old; prompt: 3 requests a run; decode: logprobs 5, temperature 0.7, top-p 0.95, 128 tokens, a
request's tokens over its wall time since the route answers whole):

| Cell | Qwen3.8 GGUF old -> new | DeepSeek old -> new |
| --- | --- | --- |
| prompt_logprobs 5, 4,305 tokens (s, range of 6) | 12.1-12.4 -> 3.65-4.0 | 10.8-16.0 -> 6.1-7.3 |
| C1 tok/s | 30.6 -> 32.4 | 19.26 -> 19.11 (0.99x) |
| C2 tok/s (mean a request) | 22.3 -> 24.9 | 14.37 -> 14.68 |
| C4 tok/s (mean a request) | 14.5 -> 17.8 | 9.38 -> 9.94 |

Every cell is within D-085 (new >= old / 1.10). Op tests (GB10):
`SampleRowsScoresForcedTokensAndTopPairs` (forced, greedy and drawn rows,
top 0/1/5/20, ties, short rows, refusals) and the T6a-1 tests pass with
their bounds unchanged. `DenseDecoderServingGpu`'s device-against-host
prompt check (12 rows, top 5, bound 3e-5) passes all 11 canaries (Llama 3.2
1B Q8_0/Q4_K_M, Qwen2.5 0.5B FP16 and EXL3 4.0/4.5 bpw at C1/C2/C4). Its
first version missed on EXL3 by up to 7.5e-5. A diagnostic found the
device's top logits bit-equal to the host row's (host logit minus device
logprob has zero spread across the top IDs), so both paths had the same
plan. Only the logsumexp differed: the test's host reference summed the
head's full 151,936 columns, but the route's host scores
(`completion_tokens.cc`) and the device record read only the tokenizer's
151,665 choices (RE-050). The EXL3 artifacts are the canaries that set
`choices`. The reference now scores the choices, as the route does. This
was a test defect, not a sampler or kernel difference, so no quality re-gate
was needed.
