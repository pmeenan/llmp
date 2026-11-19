<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM9: prefill chunks mixed into decode waves (M3.5, 2026-11-18)

Question: when a request arrives while others decode, does running its prompt
chunks in the same native step as the decoding requests' rows (chunked-prefill
piggybacking, as in vLLM's and SGLang's mixed batches) raise whole-run wall
throughput over main's schedule? Main's schedule runs the prompt units first
and lets the decoding requests wait, up to the 60 s starvation bound (D-102),
which is throughput-first by design (owner, 2026-10-20).

The mechanism already existed as a diagnostic (`Llm::RunCausalWave`,
`model::Batching::mixed_causal`, M3.5 Spike 26); every component-built model
admits it (`StageBatching` sets `join_prefill`). XM9 measured it before
building a policy on it. Bounds and the decision tree: `prereg.json`,
written before the first timed run.

## Harness

- `tools/arrival_bench.py`: request k is sent 1.0 s after request k-1's first
  streamed token, so every later prompt arrives while the earlier ones
  decode. Greedy, streamed, `max_tokens` 256, corpus passages from
  `speed_gate.py`.
- Per cell: `tok_s` is completion tokens over the time from the first send to
  the last `[DONE]` (whole-run wall). Also time to first token, the longest
  gap between a decoding stream's chunks (`stall_max`), and the sum of the
  gaps longer than 4x the stream's median (`stalled`).
- `run.sh ab`: four fresh runtimes per model, `off,on,on,off`
  (`LLMP_DIAGNOSTIC_MIXED_CAUSAL=0|1`, a new diagnostic switch; absent, main's
  schedule). Each runtime runs one warm-up pass, then the measured passes.
- Configs: `*.toml` here. Context 16,384 (Qwen2.5 8,192), 4 slots, each
  model's default prefill chunk.
- Build: spark-native of main `909b28a7` plus this slice's switch; the GB10
  timing jobs were `--gpu` (exclusive).

## Results

Two passes, reported separately (never pooled). Ratio is mixed over main's
schedule, medians of 2 runs per arm (arms alternate `off,on,on,off`), ranges
in brackets where the cell has more than one run.

### Pass 1: closed loop (`--gap 1.0`, run on the build before the fix)

The next request is sent 1.0 s after the previous one's first token, so a
slower first token delays later sends; tok/s is comparable between arms only
approximately. Gemma C4 1K and C4 250 mixed failed here (the defect below),
which is why pass 2 exists.

| Model (format) | Cell | Main tok/s | Mixed tok/s | Ratio | Stall max, main → mixed |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen3.8-27B (Q4_K_M; hybrid GDN, dense) | C2 8K | 12.67 (12.66-12.67) | 12.56 (12.55-12.57) | 0.992 | 7.46 → 4.19 s |
| | C4 8K | 16.42 (16.41-16.44) | 16.14 (16.13-16.16) | 0.983 | 8.71 → 4.24 s |
| | C2 1K | 18.26 | 18.11 | 0.992 | 1.56 → 1.30 s |
| | C4 1K | 29.23 | 28.71 | 0.982 | 1.62 → 1.34 s |
| | C2 250 (4 runs) | 19.47 (19.41-19.53) | 19.39 (19.35-19.42) | 0.996, ranges overlap | 0.71 → 0.53 s |
| | C4 250 (4 runs) | 32.65 (32.51-32.82) | 32.19 (32.04-32.29) | 0.986 | 0.72 → 0.56 s |
| Gemma 4 26B-A4B (GGUF; MoE, chunk 1,024) | C2 8K | 32.99 (32.62-33.35) | 34.43 (34.36-34.50) | 1.044 | 5.57 → 0.21 s |
| | C4 8K | 33.31 (33.04-33.58) | 33.04 (33.04-33.05) | 0.992 | 6.72 → 0.21 s |
| | C2 1K | 87.13 | 87.38 | 1.003 | 1.05 → 0.19 s |
| | C4 1K | 92.36 | failed (defect) | n/a | n/a |
| | C2 250 (4 runs) | 90.98 (87.56-94.38) | 93.54 (93.34-93.77) | 1.028, ranges overlap | 0.33 → 0.17 s |
| | C4 250 | 109.2 | failed (defect) | n/a | n/a |

### Pass 2: open loop (`--interval`: the same send times in both arms; fixed build)

Send times are fixed (Qwen3.8-27B 9 s, 3 s, 2 s between sends at 8K, 1K,
250; Gemma 7 s, 2 s, 1.5 s). One measured pass per runtime after a warm-up
pass, two runtimes per arm. Wall-clock tok/s over all requests of the cell.

| Model | Cell | Main tok/s | Mixed tok/s | Ratio | Stall max, main → mixed | Arrivals' TTFT, main → mixed |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Qwen3.8-27B | C2 8K | 12.33 (12.32-12.34) | 12.23 (12.21-12.25) | 0.992 | 7.73 → 4.16 s | 7.71 → 7.99 s |
| | C4 8K | 16.03 (16.02-16.04) | 15.90 (15.88-15.92) | 0.992 | 8.80 → 4.23 s | 8.53 → 8.90 s |
| | C2 1K | 18.03 (18.01-18.05) | 17.90 (17.88-17.91) | 0.993 | 1.45 → 1.19 s | 1.42 → 1.58 s |
| | C4 1K | 28.61 (28.59-28.63) | 28.34 (28.31-28.37) | 0.991 | 1.39 → 1.22 s | 1.26 → 1.42 s |
| | C2 250 | 19.26 (19.23-19.28) | 19.19 (19.18-19.21) | 0.997 | 0.71 → 0.54 s | 0.70 → 0.79 s |
| | C4 250 | 31.78 (31.70-31.86) | 31.51 (31.46-31.56) | 0.991 | 0.71 → 0.56 s | 0.64 → 0.81 s |
| Gemma 4 26B-A4B | C2 8K | 35.97 (35.94-35.99) | 36.02 (36.00-36.04) | 1.001 | 0.08 → 0.06 s | 5.84 → 5.84 s |
| | C4 8K | 33.24 (33.01-33.47) | 32.86 (32.76-32.95) | 0.988 | 6.70 → 0.24 s | 6.46 → 7.96 s |
| | C2 1K | 99.05 (98.02-100.08) | 99.82 (99.34-100.30) | 1.008, ranges overlap | 1.08 → 0.18 s | 1.01 → 1.44 s |
| | C4 1K | 114.37 (114.23-114.51) | 102.34 (102.26-102.42) | 0.895 | 0.94 → 0.25 s | 0.82 → 1.35 s |
| | C2 250 | 92.78 (92.76-92.80) | 93.42 (93.03-93.81) | 1.007, ranges overlap | 0.39 → 0.19 s | 0.32 → 0.47 s |
| | C4 250 | 114.15 (113.47-114.82) | 110.99 (110.97-111.00) | 0.972 | 0.42 → 0.20 s | 0.32 → 0.50 s |

"Arrivals' TTFT" is the mean over the requests after the first (the first
request's prompt runs alone in both arms); it is not diluted by the first.
Mixing makes the arriving requests' first tokens later in nearly every cell
(Qwen3.8-27B +4% to +27%, Gemma +0% to +58%).

### Decision

No cell reaches the 1.05x the prereg requires, in either pass. In pass 2
the best cells are Gemma C2 1K and C2 250 (1.007-1.008, overlapping ranges,
inside run-to-run noise) and mixing is slower in 9 of 12 cells, with
disjoint ranges in Qwen3.8-27B's cells (0.991-0.997x) and Gemma C4 1K
(0.895x), C4 250 (0.972x) and C4 8K (0.988x). Pass 1's Gemma C2 8K 1.044x
did not reproduce open loop (1.001x); the closed loop's arm-dependent send
times are the likely cause, not measured separately. Per the prereg's decision tree ("slower somewhere"):
no default change; mixing stays a diagnostic. The prereg's trigger for a
policy (some cell at least 1.05x with no slower cell) is not met, so no
policy was built.

### Not timed

- GLM-4.7-Flash Q8_0, Qwen2.5 EXL3 4.0, Ornith-1.5-35B-A3B and Qwen3.8 Flash
  Next GGUF were not timed.
- Of these, only GLM-4.7-Flash and Ornith ran mixed without error in a
  functional probe (job `xm9-probe`, 2 requests, 1K prompts). That job ended
  rc 1: Qwen2.5 EXL3 refused context 16,384, so Qwen2.5 EXL3 never ran
  mixed. Nothing is claimed for it.
- Qwen2.5-7B FP16 (170-326 tok/s, 0.98-1.005x) never overlapped: each reply
  ended inside the 1 s gap, so those cells test nothing. Qwen2.5 with real
  overlap (longer replies or a shorter gap) is untimed.
- vLLM's chunked prefill was not compared: the repo's vLLM harnesses run it
  through `sudo docker`, and builders may use sudo only for `fstrim`.

## Why mixing does not raise whole-run throughput here

The total work is the same either way. A mixed step saves at most the decode
wave it absorbs, D(G), and pays the extra cost of the riding rows,
M(R, G) − P(R). So the gain per prompt chunk is bounded by D(G) / P(R).

At the default chunks on the GB10, prefill is compute-bound:

- A Qwen3.8-27B 8K prompt takes 7.3 s to its first token (about 3.6 s per 4K rows) against a ~40 ms decode wave.
- A Gemma 4 chunk of 1,024 rows takes about 0.7 s (5.4 s for 8K) against ~25 ms.

That caps the gain at about 1-5% per mixed chunk, before the extra cost.
Whole-run wall is also set mostly by the last arrival's prefill plus its own
256 decode steps, which mixing does not shorten.

On Qwen3.8-27B the riding rows cost more than the wave they replace. Gemma's
smaller chunk (1,024) comes closest. Smaller chunks would absorb more decode
waves but lose more prefill speed: Qwen3.8 at 512 rows prefills 1,301 tok/s
against 2,320 at 4,096 (runtime-serving.md, "Prefill chunks").

What mixing does buy is latency, which rule 11 ranks below throughput. The
decoding streams' longest stall falls from the whole prefill (5.6-8.7 s at 8K)
to one chunk (Gemma: 0.2 s). The arriving requests' own first tokens come
later (table above: Qwen3.8-27B +4% to +27%, Gemma up to +58%).

## Defect found and fixed

Gemma 4 C4 1K and C4 250, mixed, failed with
`the generation failed: gemma26's step returned 4 output bytes, not rows of
262144 logits`.

The cause was in `Llm::RunPreparedCausalWave`'s speculative branch
(`src/runtime/llm_execution.cc`). For a non-speculative generation riding
beside a speculative one (a history-only model whose history proposes
nothing), it asked the device for a greedy I32 token. It then decided how to
read the output from `g.chosen`, which it had just reset, so it took the
logits path.

The fix keeps each segment's greedy flag and reads the device token where it
was asked for, checking it against the vocabulary. The regression test is
`EngineLlmTest.MixedCausalWaveMapsNonSpeculativeDeviceGreedyBesideSpeculativeUnit`
(fake backend). It fails without the fix and passes with it.

## Open

- A measured-cost policy (per wave: (P̂(R) + D̂(G)) / M̂(R, G) ≥ 1.05 through
  `execution::SpeedPolicy`) is owed only where a cell can win. Candidates:
  - small prompt units beside wide decode waves;
  - other hardware, where prefill is cheaper relative to decode (sm_86);
  - a drafter model whose verify waves are costlier.
- Mixing today sets `mixed_causal` model-wide. That turns off device sampling
  for every wave (`Llm::DeviceSampled`, `samples_on_device`) and changes
  Gemma 2/3's equal-prefill joins (`wave_composer.cc` `Join`). A production
  form needs those scoped to the mixed step.
- Per-op diff of a Qwen3.8-27B mixed step against its prompt-only step (why
  M − P > D there).
