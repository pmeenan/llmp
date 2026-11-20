<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM3c: EXL3 capture independent of bind order (2026-11-19)

Plan entry: [XM3](../../plan.md), open items (a) and (b) from the
[XM3b](../m35-xm3b/README.md) review. Bounds: [prereg.json](prereg.json),
written before the A/B. Numbers: [results.json](results.json).

## The problem

`ProgramLifecycle::BindPrepared` sets `positioned = !program.capturable()`
once, at Bind. EXL3's selected launch answered "not capturable" while its
lock area (4.2 MB of cooperative-kernel lock slots) still owed its deferred
zeroing, which only the first eager EXL3 run queued. So a plan bound before
any EXL3 run was marked positioned and never captured, even after the
zeroing: capture coverage depended on bind order (a). And
`Runtime::capturable` read the plain `needs_zero_` field, which `Begin`
writes, relying on Bind and Run sharing the driver thread, unenforced (b).

## The fix (chosen: the zeroing is never recorded; replay queues it)

Options weighed:

- *Zero at launch creation in an owned, fenced job.* Bind must queue no
  work (`SelectedLaunch` contract); adding a job to Bind means a new
  completion path in the launch API for a 4.2 MB memset. More API, more
  lifetime rules.
- *Re-evaluate `positioned` after the first run.* Changes the engine's
  "asked once" contract in both runners (`model_runner`,
  `staged_execution`) and re-asks every eager run of a permanently
  positioned program (DeepSeek HCA).
- *Record the zeroing as a graph node.* Every replay of such a graph would
  repeat a 4.2 MB memset (about 15 us on GB10) forever.
- **Chosen:** capturability no longer depends on the zeroing at all.
  `exl3::LaunchContext::Begin` skips the zeroing while its stream captures
  (`cudaStreamIsCapturing`, queried only while the zeroing is owed), so a
  recording holds kernels only. A new `SelectedLaunch::BeforeReplay()`
  (default no-op; composite launches forward to children; EXL3 calls
  `LaunchContext::Initialize`) is called by GGML's step launch before every
  graph replay, whole-step (`GgmlStepLaunch::Launch`) and routed segment
  (`Replay`), so the zeroing lands in stream order ahead of the first EXL3
  kernel the device runs, inside the owned job that queues the replay
  (completion-aware: the job's fence covers it). After the first zeroing it
  is a field test. Engine code is untouched: `positioned` is now correct at
  Bind regardless of order.

(b): the EXL3 launch context records the thread that created it (the
driver, in Bind). `Begin` and `Initialize` refuse (kRejected, nothing
queued) on another thread, and `Runtime::capturable` answers no there, so
the plain fields `faulted_`/`needs_zero_` are only touched by their writer.
Enforced in every build (a `std::thread::id` compare), not a debug assert.

## Tests

`Exl3SelectedTest.CapturedDecodeCallsReplayEqualToEagerAndLeaveTheLockAreaZero`
now runs every case (GEMM F32/F16 out, F32-input companions, GEMV, multi-GEMM,
bias add) in two orders: eager first (as before) and **captured before any
run**: the call is capturable on a fresh launch; `BeforeReplay` inside the
capture is refused; the graph has kernel nodes only; the lock area is still
poisoned (0xFF) after the capture; the first replay (after `BeforeReplay`)
leaves it zero and equals a later eager run bit for bit, and four more
replays equal eager. A second thread is told the call does not capture.
`F32InputBindRejectsInsufficientAndAliasedActualScratch` now expects
capturable before the first run.

## Measurements

`../m35-xm3/ab.sh`, 3 alternated pairs per model, fresh runtime per run,
pages dropped, 4 slots, 8,192 context, stagger.py C1/C2/C4. A = main
5739f804 refbuild (`cb6d35d3d82c8c07`), B = this tree, both spark-native.
Qwen2.5 0.5B EXL3 4.0 on `spark` (`xm3c-ab-a`), Qwen3.8-27B EXL3 3.0 and
4.0 on `spark-b` (`xm3c-ab-b`).

**Eager / captured / replayed runs per workload (3 reps each arm)**

| Model | A | B |
| --- | --- | --- |
| Qwen2.5 0.5B EXL3 4.0 | 109-116 / 37-44 / 1,234-1,248 | 115-117 / 43-45 / 1,232-1,236 |
| Qwen3.8-27B EXL3 3.0 | 99-104 / 37-42 / 1,238-1,248 | 101-104 / 39-42 / 1,238-1,244 |
| Qwen3.8-27B EXL3 4.0 | 99-104 / 37-42 / 1,238-1,248 | 99-103 / 37-41 / 1,240-1,248 |

Unchanged: in this serving path every plan's first run is eager (capture
needs `eager_runs > 0`; `captured_first`/`captured_ahead` are 0), so the
first EXL3 run always preceded every capture and main was not hit by (a).
The eager runs are the 71 prefill steps plus each captured plan's first
run; the per-rep variation is composition (how many plans), the same in
both arms. The fix matters where a plan is bound before the first EXL3
run and captured on its first run or ahead; the unit test covers that.

**End to end, x = A / B medians (above 1 is faster), d = disjoint**

| Cell | gen_wall | steady0 | steady1 |
| --- | --- | --- | --- |
| Qwen2.5 0.5B C1 / C2 / C4 | 1.007 / 1.006 / 1.005 | 1.000 / 1.000 / 1.056 | 1.010 / 0.996 / 0.899 |
| Qwen3.8-27B 3.0 C1 / C2 / C4 | 0.999 / 1.000 / 0.997 | 0.996 / 1.001 / 0.979 d | 1.000 / 0.999 / 0.984 |
| Qwen3.8-27B 4.0 C1 / C2 / C4 | 1.001 / 1.000 / 0.999 | 1.001 d / 0.999 / 1.003 | 1.000 d / 1.000 / 1.009 |

Qwen2.5 C4 steady1 0.899 overlaps (A 0.416-0.451, B 0.424-0.479; its
steady0 goes the other way, 1.056). Qwen3.8-27B 3.0 C4 steady0 0.979 was
disjoint and past A's range, so per the prereg it was rerun
(`xm3c-ab-c4`, `spark`, C4 only, 3 more pairs): gen_wall 1.002, steady0
0.994, steady1 0.995, all overlapping, texts identical. Not a regression:
the replay path adds one virtual call and a field test per graph launch.

**Texts.** Identical across arms and reps in every cell except Qwen3.8-27B
3.0 C4 in the first run (the composition race XM3b recorded inside arm A
itself); identical in the C4 rerun.

**Gate (prereg):** coverage not worse (met; counts equal); no cell regressed
(met after the rerun); no speed claimed: a correctness fix of capture
coverage, same kernels.

## Checks

- `xm3c-unit` (`spark-b`, cross build via `tools/cross-run`): the 21
  `Exl3SelectedTest` cases, 20 pass, the stale expectation fixed above;
  `xm3c-unit2` (`spark`, spark-native): 21 of 21 pass.
- `xm3c-models` (`spark`, `--gpu-functional`): 18 of 18 `models`-labelled
  `Exl3|exl3` tests pass (`ComponentRunnerExl3Gpu` 24 cases), no `SKIPPED`.
- `xm3c-shared` (`spark`, spark-native, SDK ctest `-LE 'models|timing'`):
  5,117 of 5,118 pass; the failure is `Exl3SelectedTest.F32InputBindRejectsInsufficientAndAliasedActualScratch`
  (the stale expectation, fixed and passing in `xm3c-unit2`); one `Skipped`
  (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, a full-profile
  build test) and three `Disabled` timing tests.
- `python3 tools/llmp_boundaries.py`: 0 problems; clang-format on the
  changed files.
