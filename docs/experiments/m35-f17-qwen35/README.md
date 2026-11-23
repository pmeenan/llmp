<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F17: Qwen3.5/3.6 family and Qwen3.8-27B's other formats

Slice F17 (M3.5, 2026-11-16/17) gates every archived Qwen3.5-family checkpoint
that the qwen35 mapping did not yet serve. Each checkpoint is tested against
its same-format reference: quality first, then speed. Where the reference
cannot measure variance on an axis, the checkpoint is tested against its
BF16 truth instead (AGENTS.md rule 11).

All bounds and the decision tree were written in
[prereg.json](prereg.json) before any dump. Its `truth_regate` addendum
was written after the first three compares failed and before any truth
dump. Its SHA-256 at that point was `8217be28…`.

Imports come from slice F17c: GDN value heads stay key-grouped when they
cannot be permuted, BF16 FP8 block scales are accepted, and ModelOpt
`input_scale` is declared.

Every run was on `spark` and `spark-b`, with the runtime built from main
`399bc15c` plus F17c.

## Checkpoints and artifacts

| Key | Checkpoint | Artifact (v1) | Reference |
| --- | --- | --- | --- |
| q35-4b-nvfp4 | `FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9e` (GGML NVFP4) | `4efc3adb…` | llama.cpp v0.6.0 |
| q38-27b-mlx | `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac` | `8fe905b0…` | TensorFold `cb2ebf05` |
| q36-35b-mlx | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9b` (MoE) | `b12c5b6e…` | TensorFold `cb2ebf05` |
| q38-27b-exl3-4 | `turboderp/Qwen3.8-27B-exl3@113cf7ab` (4.0 bpw) | `c2c5ed94…` | ExLlamaV3 v1.6.6 |
| q38-27b-exl3-3 | `turboderp/Qwen3.8-27B-exl3@86b95530` (3.0 bpw) | `611e9e54…` | ExLlamaV3 v1.6.6 |
| q38-27b-fp8 | `Qwen/Qwen3.8-27B-FP8@017b9c7a` (block FP8) | `ecc27125…` | vLLM v0.33.0 |
| q38-27b-nvfp4 | `nvidia/Qwen3.8-27B-NVFP4@482ca0f3` (ModelOpt) | `e9664050…` | vLLM v0.33.0 |

The full IDs are in [keys.sh](keys.sh). The artifacts are published in
`spark`'s shared store.

The BF16 truths were archived for this slice under rule 14:
`Qwen/Qwen3.5-4B@851bf6e8`, `Qwen/Qwen3.8-27B@37561816` and
`Qwen/Qwen3.6-35B-A3B@345d467b`.

All checkpoints share the 248,044-entry vocabulary and merges, so every key
uses the Q-gate's corpus IDs (`f9b22d93…`, no BOS):

- **short:** the first 1,024 IDs (1,023 targets);
- **depth:** the first 9,216 IDs (9,215 targets).

## Tools

- [gate.sh](gate.sh) runs these steps: `prompts`, `ref`, `truth`, `native`
  and `compare`.
- [logits_tensorfold.py](../../../tools/reference/logits_tensorfold.py) is
  new. It is TensorFold's teacher-forcing driver: the engine's own
  `prefill_chunk` and head, with a float64 log-softmax.
  - It reproduces the U3 Qwen27 adapter's NLL on the same IDs:
    1.960454 here, 1.960454 there.
- [bounds.py](bounds.py) applies the prereg's bound rule.
- [truth_verdict.py](truth_verdict.py) applies the truth re-gate.
- [speed.sh](speed.sh) runs one arm per call; [summarize.py](summarize.py)
  turns the results into cells.
- `m35-qwen38-27b/bench.py` gains `--no-solo` for TensorFold, whose ID
  route has no log probabilities.

## Quality: same-format gates

Native was run at a 512-row prefill chunk with F16 K/V. Each reference's
self-variance spans these geometries:

- TensorFold: chunk 512, 128 and 32;
- llama.cpp: ub512, ub64, ub8, and flash attention off;
- ExLlamaV3: uncached, chunk 512 and chunk 64;
- vLLM: batched 8192, 1024 and 256.

The bounds follow `max(3, 3 × worst hard)`, worst mean + 25% (floor 0.02),
and |PPL| ≤ 2%.

| Key | Phase | PPL Δ% | mean \|ΔNLL\| (bound) | hard (bound) | Verdict |
| --- | --- | --- | --- | --- | --- |
| exl3-4 | short / depth | +0.029 / +0.003 | 0.0049 / 0.0064 (0.02) | 0 / 0 (3) | **pass** |
| exl3-3 | short / depth | +0.015 / +0.015 | 0.0048 / 0.0073 (0.02) | 0 / 0 (3) | **pass** |
| fp8 | short / depth | −0.036 / −0.025 | 0.042 / 0.051 (0.069 / 0.084) | 0 / 7 (3 / 36) | **pass** |
| nvfp4 | short / depth | +0.461 / −0.159 | 0.166 / 0.200 (0.200 / 0.253) | 35 / 384 (84 / 1194) | **pass** |
| 4b-nvfp4 | short / depth | −3.80 / −5.72 | 0.207 / 0.229 (0.272 / 0.309) | 38 / 423 (183 / 1719) | fails PPL; re-gated on truth |
| 27b-mlx | short / depth | +0.058 / +0.030 | 0.0209 / 0.0250 (0.02) | 0 / 0 (3) | fails mean; re-gated on truth |
| 35b-mlx | short / depth | −0.288 / −0.172 | 0.070 / 0.076 (0.02) | 3 / 17 (3) | fails; re-gated on truth |

Two references have degenerate self-variance:

- TensorFold is batch-invariant. Its three geometries are bit-identical, so
  its bounds are only the floors.
- llama.cpp v0.6.0's NVFP4 geometries disagree with each other:
  - mean |ΔNLL| 0.19-0.22 between any two of them at 1K and 0.22-0.25 at 9K;
  - PPL up to 4.4% apart (6.0% at depth);
  - its ub8 (MMVQ) path sits close to native (mean |ΔNLL| 0.024 / 0.029, hard 0 / 3,
    PPL +0.23% / −0.02%), so native agrees with one llama.cpp geometry and not
    the governing one.

Native's own spread across chunks 64, 512 and 2048:

- 0.008 (1K) and 0.010 (9K) on the 4B;
- 0.006 on the 27B MLX;
- 0.056-0.058 on the 35B MoE (4 hard mismatches at 1K, 16 at 9K), where expert
  routing amplifies small differences.

## Quality: truth re-gate (BF16 transformers)

Pass rule: native's distance to the truth is at most the reference's
distance plus the reference's worst self-pair, for every metric.

| Key | Phase | native mean / hard / \|PPL\|% | reference mean / hard / \|PPL\|% | Verdict |
| --- | --- | --- | --- | --- |
| 4b-nvfp4 | short | 0.300 / 88 / 7.15 | 0.362 / 115 / 11.38 | **pass** (closer on all three) |
| 4b-nvfp4 | depth | 0.355 / 960 / 8.47 | 0.440 / 1333 / 15.04 | **pass** (closer on all three) |
| 27b-mlx | short | 0.1940 / 32 / 3.49 | 0.1952 / 26 / 3.43 | **fail** (hard +6, PPL +0.06 pp; self-pair 0) |
| 27b-mlx | depth | 0.2331 / 520 / 4.19 | 0.2341 / 494 / 4.16 | **fail** (hard +26, PPL +0.03 pp) |
| 35b-mlx | short | 0.313 / 89 / 3.07 | 0.317 / 90 / 3.37 | **pass** |
| 35b-mlx | depth | 0.344 / 1206 / 5.19 | 0.346 / 1190 / 5.37 | **fail** (hard +16 only) |

Supporting only: the other four formats against the same truth. Each
already passed its governing same-format gate.

- **FP8:** closer than vLLM on mean, both phases, and on hard mismatches at depth
  (5 against 17; at 1K native has 1 against 0).
- **EXL3:** within ±2 hard and ±0.03 pp PPL of ExLlamaV3, both rates. Under the strict
  rule above (self-pair 0.005-0.024 pp) three of these eight cells would miss by
  that margin: EXL3 4.0 short PPL, EXL3 3.0 depth hard and PPL, and NVFP4 short PPL
  (below). Their gate is the same-format one, which they passed.
- **NVFP4:**
  - depth: closer than vLLM on every metric;
  - short: closer on hard mismatches;
  - short: about 0.0057 farther on mean and 0.47 pp farther on PPL.

**Reading.** On the 27B MLX, native is closer to the truth than TensorFold
on mean |ΔNLL|. It is 0.03-0.06 pp farther on PPL and has more hard
mismatches (+6 on 26 at 1K, +26 on 494 at 9K: 23% and 5%). The 35B MoE fails only on hard mismatches at depth, by 1.3%.

With TensorFold's self-variance at zero, the pre-registered rule tolerates
no excess at all. Under the prereg's fail branch, both MLX keys stay open
quality items. That branch calls for a per-position defect search; the
differences are diffuse, not concentrated anywhere. One known axis
difference remains: native runs F16 K/V where TensorFold runs BF16. The
bounds are not loosened.

## Speed (D-085: native ≥ 0.909 × the reference)

Method:

- One AB pass per key, on `--gpu` jobs with the page cache dropped per arm.
  This is fewer runs than the prereg's bound (3 repeats, median, arms
  alternated): the arms ran one after the other, each C cell is a single
  run, and the 8K cell has 3 repeats of which the first is a warm-up. The cells
  that pass (C1/C2) are therefore indicative only; every verdict that fails
  does so by a margin far larger than run-to-run noise (EXL3 C1/C2 at 0.93 are the
  closest to the line).
- **8K prefill:** median of repeats 2-3.
- **C1/C2/C4:** aggregate decode tok/s, 1,024-ID prompts, 128 tokens.
- The comparators run without drafts: TensorFold with `--no-drafts`, vLLM
  with no speculative config.

| Key | 8K prefill | C1 | C2 | C4 |
| --- | --- | --- | --- | --- |
| 4b-nvfp4 (llama-server) | 3766 / 5130 = **0.734** | 1.014 | 1.036 | **0.825** |
| 27b-mlx (TensorFold) | 976 / 1455 = **0.671** | n/a | **0.833** | **0.826** |
| 35b-mlx (TensorFold) | 2613 / 7659 = **0.341** | **0.749** | 1.050 | **0.698** |
| exl3-4 (ExLlamaV3) | 992 / 987 = 1.005 | 0.929 | 0.925 | **0.856** |
| exl3-3 (ExLlamaV3) | 1008 / 845 = 1.193 | 1.022 | 0.965 | **0.806** |
| fp8 (vLLM) | 314 / 2191 = **0.143** | 1.019 | 0.995 | **0.809** |
| nvfp4 (vLLM) | 811 / 3221 = **0.252** | 0.951 | 0.936 | **0.628** |

Notes on the cells:

- The 27B MLX C1 cell is missing. TensorFold's first cell absorbed its
  27 s warm-up, so the cell is invalid.
- ExLlamaV3's figures come from its own generator (`exl3_speed.py`), as in
  D2f-1c.
- **F10a-SPEED re-timing (2026-11-23, `main` `7e98acf0`, `spark`, exclusive `--gpu` job `f10a-sp-probe`, ticket 3891):**
  re-timed both EXL3 rates on the shared store artifacts (`132ed6a0…` for 4.0 bpw, `1eb70d53…` for 3.0 bpw) via
  `docs/experiments/m35-f10a/speed_gate.sh` against ExLlamaV3 v1.6.6. Both pass every D-085 cell solidly with
  `greedy_ok: true` at C1/C2/C4:
  - `exl3-4` (4.0 bpw): 8K prefill `1,148.47 / 988.17 = 1.162x`, 8K decode `15.01 / 15.66 = 0.958x`,
    C1 `15.62 / 16.16 = 0.967x`, C2 `29.41 / 30.24 = 0.973x`, C4 `55.18 / 57.88 = 0.953x` (was `0.856x` here, `0.919x` in F10a).
  - `exl3-3` (3.0 bpw): 8K prefill `1,137.02 / 836.34 = 1.360x`, 8K decode `18.62 / 17.32 = 1.075x`,
    C1 `19.48 / 17.97 = 1.084x`, C2 `36.60 / 35.02 = 1.045x`, C4 `67.64 / 72.88 = 0.928x` (was `0.806x` here, `0.9093x` in F10a).
- **F11c-SPEED re-timing (2026-11-23, `main` `2605504b`, `spark`, exclusive `--gpu` job `f11c-sp-probe`, ticket 3909):**
  re-timed both vLLM-compared formats on the shared store artifacts (`d79f7cff…` for FP8, `16271518…` for NVFP4) via
  `docs/experiments/m35-f10a/speed_gate.sh` (1 round, 3 repeats after warm-up at 8K) against vLLM v0.33.0. Both pass
  every D-085 cell solidly with `greedy_ok: true` at C1/C2/C4 (both already approved in `approvals.cc`):
  - `q38-27b-fp8`: 8K prefill `2,164.70 / 2,182.69 = 0.992x` (was `0.143x` here, `0.931x` in FP8-PREFILL),
    8K decode `8.31 / 7.74 = 1.074x`, C1 `8.48 / 7.85 = 1.080x`, C2 `16.06 / 15.78 = 1.018x`,
    C4 `29.42 / 30.65 = 0.960x` (was `0.809x` here, `0.919x` in FP8-PREFILL).
  - `q38-27b-nvfp4`: 8K prefill `3,069.51 / 3,125.26 = 0.982x` (was `0.252x` here, `0.965x` in Q27-NV4-BF16),
    8K decode `12.07 / 12.14 = 0.995x`, C1 `12.42 / 12.40 = 1.002x`, C2 `23.40 / 23.86 = 0.981x`,
    C4 `43.04 / 45.78 = 0.940x` (was `0.628x` here, `0.920x` in Q27-NV4-BF16).

**Every key fails C4**, against four different comparators. That points to
one shared cause in the qwen35 hybrid's batched decode (GDN or attention
at four rows), not to the weight formats.

The prefill gaps differ by format:

- block FP8 dense GEMM: 0.14;
- NVFP4 W4A4 dense: 0.25;
- MLX affine MoE: 0.34;
- MLX affine dense: 0.67;
- GGML NVFP4: 0.73.

EXL3 prefill is at parity.

## Open items (plan.md, Q35 and F10a/F11c)

1. **qwen35 C4 decode scaling.** Shared by all formats; fix once in the
   component path.
2. **Prefill parity, per format:**
   - FP8 block-scaled GEMM;
   - NVFP4 W4A4 (with CP-b);
   - MLX affine MoE and dense;
   - GGML NVFP4.
3. **MLX quality, 27B and 35B.** The truth re-gate fails narrowly, as
   tabled above. Next steps:
   - a matched BF16 K/V native run;
   - a per-position diff against TensorFold.
4. **Not yet archived:** Qwen3.5-9B base and Qwen3.6-27B. Bonsai and
   Clef-Flash are other slices' work.
5. **Newly archived, still to gate:** the three BF16 truths themselves, as
   servable formats (against transformers).
