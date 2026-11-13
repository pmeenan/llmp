<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Lane scratch sized from the measured need (M3.5 slice S1, 2026-11-13)

**What changed.** The four concurrent lanes' scratch was a 4 MiB constant
(`kLaneScratchBytes`, `runtime/component_build.cc`). It was declared before
measurement and was part of plan identity. It is now measured, as D-102
requires:

- Each program reports its own lane need (`StepProgram::lane_scratch_bytes`,
  GGML's `PlanLaneScratch`).
- `ModelRunner::Setup` takes the widest need over every setup and commit
  shape. It adds the pool's quarter margin and sizes the backend's lanes
  (`DeviceBackend::SizeLanes`) before the launch exists.
- A later step that needs more is refused in `Planned` and in the batch
  resources, before it binds, and `Bind` still checks it. It is never run on
  short lanes.
- Plan keys and GGML's declared selection name only the lane count.
- The runner's report gives `lane_scratch` and `lane_reserve`.

Separately, the CPU reference returns a confidence head's values in
`RefIO::confidence_out`, no longer in `features_out`. The device side already
had its own output kind (`OutputKind::kConfidence`).

The rules are in [prereg-s1.json](prereg-s1.json) (`cfaefdfd…77c1`), printed
first by the job. The job was `s1-gpu1` on `spark-b`. The new runtime is
`7adf6342…`; the old one is main `3e539765` (refbuild), runtime `15a035a3…`.

## Results

**DSpark with deeper drafts at four slots now starts.** Main refuses these
settings at startup.

| Setting | Lanes sized (each / reserve) | Priming run C1/C2/C4 |
| --- | --- | --- |
| default (`draft_rows` 3) | 3,962,880 / 15,851,520 bytes | (the gate below) |
| `draft_rows = 4` | 7,951,872 / 31,807,488 bytes | completed, no error or problem |
| `draft_rows = 5` | 7,951,872 / 31,807,488 bytes | completed, no error or problem |

- **What the default needed.** The measured need with its margin is 3.78 MiB
  a lane, against the old fixed 4 MiB.
- **Why depth 4 refused.** Drafts of 4 and 5 rows need 7.58 MiB, which is
  why main refused them.
- **Out of scope.** Acceptance and speed at those depths are S1b's work. For
  information only, C1 decode ran at 30.8 and 30.2 tok/s at depths 4 and 5,
  against 35.4 at the default depth 3.

**Speed: passes the coarse D-085 rule** (at most +10% slower on every
metric). This is `speed_gate.py` on the deepseek family, 2 blocks. Each line
gives the mean slowdown of new against old.

| Metric | C1 | C2 | C4 |
| --- | --- | --- | --- |
| decode tok/s | −0.00% | −0.76% | −0.33% |
| prefill s | −0.42% | +0.26% | −0.03% |
| wall tok/s | −0.30% | −0.01% | −0.09% |

Peak memory was −0.028 GiB. Two blocks are below the tool's own 1%-gate
minimum of three, so its verdict reads INCOMPLETE; that verdict is printed
for information and is not the rule.

**Not run.** Qwen3.8-27B joined prefill was not measured: joined prompt
steps are not lane steps, so this change does not touch them. It is J1c's
measurement.

## Checks

On `spark-b`:

- **`s1-shared1`:** the full shared set, `-LE 'models|timing'`.
  - 4,766 of 4,769 tests pass and one disabled timing test was not run.
  - The 3 failures are `ComponentsTest.EveryCatalogComponentHasAReferenceAndIsTested`,
    `ComponentsQwen38Test.GdnOutputGateIsExplicitAndDoesNotInheritSigmoidEvidence`
    and `ComponentsCatalogGpuTest.EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu`.
    All three fail identically on main in IC-2's run.
- **`s1-gpu1` step 4:** `ComponentsDsv4Models` (including the DSpark
  confidence head on real weights) and `SelectedHcStepProgramTest` (the lane
  tests). 9 of 9 pass, none skipped.
