<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM3: idle gaps and graph coverage (census, 2026-11-18)

Plan entry: [XM3](../../plan.md) (cross-model slices, owner 2026-11-18). This
first pass measures; no runtime code changed. The fixes it points to are
listed under "Open" below.

## Method

- **Build and host.** A spark-native build of main at `909b28a7`, run on
  `spark` under `spark-job --gpu`: jobs `xm3-censusA` and `xm3-censusB2`, plus
  the trace-keeping run `xm3-census1`.
- **Driver.** `run.sh` starts one `llmp-runtime` per model under `nsys` (CUDA
  API plus graph-node tracing) with 4 slots and an 8,192-token context. The
  page cache is dropped first.
- **Client.** `client.py` runs, per cell C1/C2/C4, a warm-up round, a
  `max_tokens` 1 round and a 48-token greedy round. Prompts are 512 tokens,
  every request its own pseudo-random IDs, so no prefix reuse. It then runs a
  4,096-token prefill, warm-up and measured. "client ms/step" is
  (T48 − T1) / 47 per request.
- **Census.** `census.py` cuts the trace into rounds by the client's epoch
  times. It cuts device jobs at the fence `cuEventRecord` that every direct
  step records, and assigns GPU ops to jobs through CUPTI correlation IDs.
  For the middle of each generation round it reports, per job:
  - GPU busy: the union of kernel, copy and set intervals.
  - Intra-job idle.
  - Host turnaround: the last op's end to the next launch call.
  - Ops per job.
  - Graph launches against eager kernel launches.
- **Prefill.** The prefill round reports busy share and its idle gaps over
  50 µs.
- **Aggregates.** [results.json](results.json). Raw traces were deleted.
- **Tracing overhead.** `nsys` with graph-node tracing adds about 4% to a
  1B step: client 2.34 ms traced against 2.25 ms untraced in `xm3-census0`.
  The intra-job idle below is therefore an upper bound.

## Census: decode, per device job (nsys, medians)

`spec` means history-copy speculation (`history_rows` 7, the default for
these GGUF recipes); a job then emits more than one token. The other models
run plain decode. The last column, "idle", is the share of the window the
GPU is not busy.

| Model (format) | C | client ms/step | wall/job | busy | intra idle | host turnaround | ops/job | graph / eager jobs | idle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama 3.2 1B Q4_K_M, plain | 1 | 4.36 | 4.36 | 4.21 | 0.14 | 0.023 | 317 | all graph | 3.9% |
| | 2 | 5.41 | 5.36 | 4.95 | 0.27 | 0.065 | 384 | all graph | 6.5% |
| | 4 | 5.32 | 5.17 | 4.49 | 0.40 | 0.079 | 550 | all graph | 10.1% |
| Llama 3.2 1B Q4_K_M, spec | 1 | 2.27 | 4.48 | 4.21 | 0.15 | 0.024 | 349 | mostly graph | 6.5% |
| | 2 | 3.46 | 6.66 | 6.76 | 0.32 | 0.033 | 576 | graph | 4.9% |
| | 4 | 6.90 | 8.47 | 6.90 | 0.38 | 0.042 | 677 | 3 of 26 eager | 24-34% |
| gpt-oss-20b MXFP4 (MoE) | 1 | 12.84 | 12.80 | 12.06 | 0.35 | 0.031 | 783 | all graph | 3.0% |
| | 2 | 17.53 | 17.45 | 16.54 | 0.58 | 0.091 | 816 | all graph | 4.4% |
| | 4 | 24.45 | 23.93 | 23.46 | 0.67 | 0.110 | 834 | all graph | 3.9% |
| GLM-4.7-Flash Q8_0 (MLA MoE) | 1 | 22.74 | 22.21 | 20.48 | 1.26 | 0.051 | 2,348 | all graph | 5.9% |
| | 2 | 32.28 | 31.91 | 30.10 | 1.43 | 0.061 | 2,539 | all graph | 4.8% |
| | 4 | 47.76 | 47.52 | 46.38 | 1.48 | 0.077 | 2,921 | all graph | 3.6% |
| Gemma 4 26B-A4B MXFP4 (MoE, spec) | 1 | 13.34 | 17.46 | 16.18 | 0.52 | 0.039 | 1,184 | mostly graph | 4.4% |
| | 2 | 21.00 | 20.76 | 19.70 | 0.55 | 0.041 | 1,223 | graph | 3.0% |
| | 4 | 24.24 | 30.05 | 22.12 | 0.57 | 0.062 | 1,223 | some eager | 10.9% |
| Qwen3.8-27B Q4_K_M (GDN) | 1 | 89.97 | 89.68 | 88.45 | 0.78 | 0.129 | 1,471 | all graph | 1.1% |
| | 4 | 102.81 | 103.05 | 101.85 | 0.82 | 0.126 | 1,534 | all graph | 1.0% |
| Qwen3.8-27B NVFP4 (GDN) | 1 | 87.95 | 87.67 | 86.58 | 0.82 | 0.043 | 1,582 | all graph | 1.0% |
| | 4 | 108.95 | 109.08 | 107.38 | 1.14 | 0.064 | 2,096 | all graph | 1.2% |
| Qwen3.8-27B EXL3 4.0 (GDN) | 1 | 67.48 | 67.34 | 65.45 | 1.55 | 0.038 | 2,032 | **all eager** | 2.5% |
| | 4 | 73.33 | 73.54 | 71.62 | 1.30 | 0.057 | 1,775 | **all eager** | 2.0% |
| Qwen3.6-35B-A3B MLX (GDN MoE) | 1 | 18.12 | 17.72 | 16.37 | 0.89 | 0.039 | 1,455 | all graph | 5.5% |
| | 4 | 30.62 | 30.44 | 29.71 | 0.97 | 0.063 | 1,525 | all graph | 3.9% |

The Qwen C2 rows are in results.json.

## Census: one 4,096-token prompt (eager by design: prefill capture is off)

| Model | wall | busy | idle | gaps > 50 µs | largest gaps (API inside) |
| --- | --- | --- | --- | --- | --- |
| Llama 1B | 227 ms | 224 ms | 1.4% | 0.6 ms | `cuMemCreate` |
| gpt-oss-20b | 814 ms | 809 ms | 0.6% | 1.8 ms | `cuMemCreate` |
| GLM-4.7-Flash | 1,981 ms | 1,968 ms | 0.7% | 4.2 ms | `cuMemCreate` |
| Gemma 4 26B MXFP4 | 1,067 ms | 1,035 ms | 3.0% | 18.6 ms | `cuMemMap` 5.3 ms, `cuMemCreate` 4.5 ms |
| Qwen3.8-27B Q4_K_M / NVFP4 / EXL3 | 4,046 / 4,843 / 4,009 ms | | 0.3-0.4% | 8-10 ms | `cuMemMap` 5.7-8.0 ms, `cuMemCreate` 2-3 ms |
| Qwen3.6-35B MLX | 1,846 ms | 1,828 ms | 1.0% | 14.7 ms | `cuMemMap` 11.6 ms |

## Findings

1. **Steady-state decode is fully captured.** Every served family and format
   except EXL3 replays one graph per step: sampling, input copies and output
   copies inside, zero eager launches.
   - Host turnaround (fence seen, then bookkeeping, staging and the next
     launch) is 22-130 µs per step, 0.1-1.5% of a step. There is no per-step
     allocation, sync or lock to remove there.
   - The reference engines run similarly: llama.cpp captures and replays a
     graph per ggml graph topology, and vLLM replays full decode graphs padded
     to captured batch sizes.
2. **The remaining steady idle is inside the graph.** It runs about 0.5 µs a
   node, so it scales with ops per step: 317 ops for 1B, 2,348-2,921 for GLM
   MLA.
   - It is 1-6% under nsys, which inflates it.
   - PDL is already on for the GGML kernels (patch 0017) and the decode
     templates.
   - Fewer kernels per step (XM4 glue fusion; per-owner attention launches
     grow ops 317→550 from C1 to C4 on 1B) is the lever, not capture.
3. **Composition changes stall the host. This is the largest gap found.** In
   the kept Llama 1B spec trace (`xm3-census1`):
   - The C4 generation round spent 78.5 of 485 ms (16%) in host stalls of
     2-28 ms with no CUDA call inside. C2 spent 19.3 of 226 ms (8.5%).
   - Each stall precedes a first-use shape: a new owner composition when a
     request finished, or a new verify width. It is followed by that shape's
     eager run of about 700 launches.
   - The run's report counts 20 lowered plans at 10.5 ms each, 45 eager runs
     against 154 replays, and 4 wave-cost calibrations recorded mid-serving.
   - Decode passes an empty `StepAhead`, so no lookahead plans or captures a
     predictable next shape. Predictable next shapes are an owner at
     `left == 1`, the next read class, and the next verify width.
   - The same pattern explains the C4 idle of 10.9% on Gemma 26B (spec) and
     10.1% on Llama 1B plain.
4. **EXL3 decode runs launch by launch.** Qwen3.8-27B EXL3 runs 1,775-2,032
   eager launches every step: 0 graph jobs (why it never records is not yet read).
   - GPU idle stays at 2-2.5% only because the 67-73 ms steps hide the
     launches.
   - Capturing it would also free the host thread. Its refusal or capture
     policy is the next thing to read.
5. **Prefill idle is VMM growth on the critical path.** `cuMemCreate` and
   `cuMemMap` of state growth inside the prompt cost 2-12 ms stalls, 0.3-3% of
   a 4,096-token prompt. That is small, but it is per prompt and grows with
   the number of chunks.

## Decode lookahead, attempt 1 (2026-11-18): no win, not landed

**Change tried** (patch kept outside the tree for the next builder):
- `DecodingOrchestrator` named, for each target decode or verify step, the
  shapes its owners take next as a `StepAhead`:
  - plain decode: the same owners one step on, the owners left after the
    next reply that ends at its budget (within 32 steps), and the next read
    class;
  - verify: the next verify of the owners that outlive this one.
- Capture and preparation were on. The runner built the missing plans in the
  step's `meanwhile` and recorded the next shape (or this one, when it
  repeats) beside the run.
- Outputs were identical in every cell. The fake-backend tests passed: two
  new tests, and two eager-failure tests pinned to launch-by-launch runs.

**A/B.** `ab.sh` on `spark` (`spark-job --gpu`, jobs `xm3-ab1`, `xm3-ab2`):
- A is main `e2046f36`'s refbuild, B is that tree plus the change. Both are
  spark-native builds.
- 3 alternated pairs a model, each run a fresh server with its pages
  dropped.
- `stagger.py` runs 4 rounds a cell. Prompt lengths are seeded in
  [256, 3072); budgets are staggered (C4: 16/32/48/64 tokens).
- Then two steady repeats of the last round. The census client ran too
  (`client.py`, C2/C4).
- Bounds: [prereg-lookahead.json](prereg-lookahead.json). Aggregates:
  [lookahead-ab.json](lookahead-ab.json).

| Llama 3.2 1B Q4_K_M | C1 | C2 | C4 |
| --- | --- | --- | --- |
| plain, varied rounds (B/A wall) | 0.998 / 0.998 | 1.000 / 1.012 | **1.035** / 1.022 |
| spec, varied rounds, verify builds on / off | 1.001 / 1.011 | 0.984 / 1.009 | 0.991 / 1.005 |
| spec, steady repeat (verify builds off) | **0.970** (disjoint) | 1.065 (overlapping) | **0.971** (disjoint) |
| census client ms/step, plain / spec | | 1.006 / 1.003 | 0.931 / 0.988 |

**Why it does not win:**
1. **The builds stay on the token path.** `meanwhile` runs on the driver
   thread between submission and completion. A 6-7 ms build (Llama 1B:
   302 plans planned in 2.18 s) beside a 2-5 ms step delays that step's
   completion by the difference. So a build ahead saves only the overlap.
2. **Verify shapes are not predictable.** Each owner's width follows what it
   keeps and drafts (history-copy proposals, adaptive depth). Building the
   guess added 89 plans ahead, 74 of them never used (`xm3-ab1`). Builds off,
   the verify prediction only records shapes that are already planned.
3. **The plain prediction removed few first uses.** On-use plans went 68 → 64
   on Llama plain. In varied rounds, most new shapes are the new prompts'
   prefill chunks, not decode compositions.
4. **The per-step check costs steady decode about 3% on Llama 1B spec**
   (C1 and C4, disjoint ranges). It pays, keys and deduplicates 1-3
   candidates every step, even when all are cached.

**What would work instead** (next attempt):
- Build plans on a worker thread off the driver, so a build overlaps the
  device for its whole length, never the completion.
- Or make lowering cheaper: about 7 ms a plan for 1B, ~300 launches.
- Predict only at composition changes, never every step: an owner at
  `left <= horizon`, or a read-class boundary within reach. Steady steps
  then pay nothing.
- Keep verify widths few, by total rows (S1b-2a).

## EXL3 decode capture (read, not changed)

- EXL3's selected launch (`kernels/exl3/selected_source.cc` `Runtime`) never
  opts into capture: `SelectedLaunch::capturable()` defaults to false. Its
  non-routed linear declarations also say `capturable = false`.
- Opting in means auditing every call it queues:
  - cooperative GEMV/GEMM launches (capturable as cooperative kernel nodes);
  - the multi-GEMM's `WritePointerTable` host write;
  - lock buffers zeroed by `cudaMemsetAsync` only at context creation;
  - the F32 input conversion;
  - the occupancy queries (host-only, cached).
- Gain bound: 2-2.5% GPU idle on Qwen3.8-27B EXL3 decode (census). That is
  below the 1.05x speed-feature bar unless the freed host thread is counted.

## Prefill state ahead (read, not changed)

- `StepAhead::prepare` already runs for batched prefill (`PrepareFutureState`
  in the batch preflight) whenever a prompt has a next chunk.
- The census's 4,096-token prompt is one chunk (`chunk_rows` covers it). Its
  `cuMemCreate`/`cuMemMap` growth is that same step's own admission, so no
  step precedes it to prepare from: "0 prepared".
- Mapping the growth ahead would need it to happen at the request's arrival,
  before its wave. That is a serving-level change: admission maps state while
  the previous decode wave runs.

## Open (XM3 continues)

- **Decode-first lookahead** (M9 lead "decode-first lookahead for a new
  shape"; `engine/prefill.cc` `Predict` is the model to follow).
  - Predict decode's next shapes in `DecodingOrchestrator`: an owner ending
    at `left == 1`, the next read class, and the verify width.
  - Plan them, and capture ahead, on the lookahead worker.
  - Gate: the C2/C4 generation rounds with staggered `max_tokens` (arrivals
    and departures). The win must be ≥1.05x on the round's wall where it
    runs.
- **Fewer first-use shapes.** Key verify plans by total rows (the S1b-2a
  interim note in `decoding.cc`), and check that wave-cost calibration runs
  off the token path.
- **EXL3 decode capture.** Find why its steps never record, and capture them.
- **Prefill state growth ahead.** Map the next chunk's state backing on the
  lookahead, as `StepAhead::prepare` intends. It shows 0 prepared in the 1B
  report.
- Re-measure each fix with this census (rule 3), on the same models.
