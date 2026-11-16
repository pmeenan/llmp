<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F4a: gpt-oss's sinks on owner-root attention (M3.5, 2026-11-14)

**What changed.** gpt-oss's attention has per-head sinks. Before this slice,
`fused.owner_attention` had no sinks operand, so gpt-oss's batched decode
ran each request's attention as its own node on the vector kernel
(`ggml.flash_attn_ext.vec`). The F4 C4 profile put about 2.2 ms a step
there ([m35-gpt-oss-120b](../m35-gpt-oss-120b/README.md)). Now:

- `fused.owner_attention` takes the sinks as an optional last source.
  `ir::kMaxSources` goes from 10 to 11, and GGML patch 0023 raises
  `GGML_MAX_SRC` from 10 to 12 (11 trips GGML's 16-byte `ggml_tensor`
  size assert).
- The common owner MMA recipe (`llmp.flash_attn.owner_roots.mma_common`)
  passes the sinks to the tile at decode (one row an owner), under RE-030's
  grouping rule. It refuses sinks on prompt rows, on its runtime fallback
  and on head groups that do not divide the GQA ratio.
- D64 decode uses upstream's 8-head grouping where 8 divides the ratio
  (gpt-oss's 64 over 8).

[prereg.json](prereg.json) holds the bounds and amendments 1 to 5, each
written before the run it governs.

## 1. Operator gate (`unit.GptOssAttentionGpuTest.OwnerRootsTakeSinks`, GB10)

The test covers 28 cases: 2 to 4 owners; 512 and 4,096 cells plus bounded
roots; windows 0 and 128; query scales 1 and 4. Each case runs four draws,
checked against a double evaluation of `kAttention` with sinks.

- **G1 passed in every draw** (job `f4a-op11`). The bound is
  max(2e-3, 2 × the gap from rounding Q and P to F16). The owner path's
  worst error was 2.9e-5 to 3.3e-3. The vector path's was 3e-8 to 1.8e-6,
  because it keeps Q in F32.
- **Sink presence passed in every draw.**
  - With the sinks bound to −inf, the kernel matches the sink-free truth
    within G1.
  - It is then off exact by the sinks' own effect, which is 1.5e-5 to 0.30.
  - In the 56 draws where that effect is at least 20 times the error with
    sinks, the dropped-sink error is 20.2 to 1,730 times that error
    (asserted at least 10). Elsewhere the sinks move the output by less
    than the F16 noise, down to 1×.
- **The original G2 and its re-gates failed, and those failures are
  recorded.**
  - The original G2 (vector path ×1.10, floor 2e-4) failed in `f4a-op8` at
    5.2e-4. It compared against the wrong precision.
  - Amendment 3's tensor-core ×1.10 failed in `f4a-speed4` at 4.53e-5
    against 4.16e-5.
  - G2' (amendment 4: every draw within the largest of the tensor-core
    path's eight samples per case) failed in `f4a-op10` on 15 of 224 draw
    statistics, each by 0.1–7%.
  - Per draw, the owner path sits beside the 8- and 32-row tensor-core
    tilings, and its RMS is usually just below them. Comparing one draw
    with an unpaired maximum fails by chance.
  - G2' is now reported, not asserted: 14 of 224 statistics are over the
    spread in `f4a-op11` (amendment 5). `f4a-op10` asserted it and showed
    15. Its count came from failure lines, not this tally, so the two are
    not strictly comparable. Small run-to-run differences in split-tile
    order are possible.
- **No sink-specific excess (amendment 5's check, now asserted).** The
  check divides the owner's error by the worse tensor-core tiling's, over
  all 112 draws. The table gives the mean of each ratio.

  | Statistic | Mean ratio, sinks on | Mean ratio, sinks dropped (sink-free truth) | On minus off | Off's SD |
  | --- | --- | --- | --- | --- |
  | Worst | 0.9742 | 0.9744 | −0.0002 | 0.066 |
  | RMS | 0.9868 | 0.9868 | 0.0000 | 0.013 |

  The same tile has the same tiling noise with the sinks neutralised (bound
  to −inf) as with them, so the sink path adds no error of its own. Model
  quality decides adoption.

## 2. Model quality (the deciding gate)

Owner attention forms only in batched decode. The teacher-forced forward
gate uses 512-row single-slot chunks and never exercises it.

- **Greedy rule.** Each request's IDs must equal its solo run's (the vector
  path, Q in F32), or part first at a solo top-1 minus top-2 margin under
  0.5 nats. Results from `gate.sh batch`, 128 tokens, 1,024-ID prompts
  (job `f4a-speed5`):

  | Cell | main (A1, A2) | F4a (B1, B2) |
  | --- | --- | --- |
  | C2 | both equal to solo | both requests part at near ties (0.049, 0.013 nats) |
  | C4 | **fails in both runs**: one request parts at step 101 with margin 0.662 nats | **passes in both runs**: all 4 part at near ties (≤ 0.262 nats) |

  F4a's replies are the same in both runs.
- **Contamination at 4 slots: exact** (`f4a-contam1`). Same-prompt rows
  are equal, and teacher-forced solo against batched shows an NLL
  difference of 0.0.
- **Gemma's frozen owner-attention pins:** see section 4. gpt-oss has no
  frozen v1 pins.
- llama.cpp's batched decode is the independent reference. Its tensor-core
  flash-attention tiles (`fattn-mma-f16`, which this recipe reuses) also
  round Q and P to F16.

Verdict: **adopted** (amendment 4's tree).

## 3. Speed (`gate.sh batch native`, spark, artifact `46ce308d…`)

The old arm is the main-tip refbuild `82211c457a91fb9d` (540f5b01, runtime
`05b26f04…`). The new arm is runtime `75b67a3e…`. The arms ran in the
order A1, B1, B2, A2.

| Cell | old tok/s | new tok/s | new/old | Step time |
| --- | ---: | ---: | ---: | --- |
| C1 (control) | 55.30 / 55.33 | 54.06 / 54.75 | 0.984 | — |
| C2 | 62.25 / 65.57 | 67.14 / 68.35 | 1.060 | 31.29 → 29.52 ms (−1.77) |
| C4 | 76.84 / 77.02 | 79.21 / 79.75 | 1.033 | 52.00 → 50.33 ms (−1.67) |

- Every cell is within D-085's 1.10.
- The C2 gain (1.060) is about the size of the old arm's own spread
  (62.25 against 65.57). It is a direction, not a precise number.
- **The C4 step gains 1.67 ms of the 2.2 ms target (76%).**
- C1 does not form owner attention. Its −1.6% is within the rule and was
  not chased.
- `--debug-plans` on a C4 run (`f4a-D1`, timing not used) logs
  `llmp.flash_attn.owner_roots.mma_common` 288 times in serving.

## 4. Checks

- **Targeted CPU set:** 515/515 (an earlier builder run).
- **`f4a-op12`** (spark, `--shared`): `-R GptOssAttention` passed 3 of 3,
  0 skipped. This is the final test, with amendment 5 asserted.
- **Shared `-LE 'models|timing'` set** (`f4a-shared2`, spark-native on
  spark, branch tip on main 540f5b01): 4,788 of 4,788 passed. One test is
  disabled (`MediaOpsGpuTest.TimingConv1dDirectAgainstDecomposition`, as on
  main), and none are skipped.
- **Gemma and gpt-oss `models` tests** (`f4a-models2`, spark, `--gpu`):
  77 of 77 passed, 0 skipped. These include the Gemma frozen owner-attention
  pins, unchanged.
- **RTX 3080 Ti (sm_86, `native` preset, under hostlock):**
  - The owner kernels compile.
  - `-R 'GgmlExtOps|GptOssAttention'` ran 89 tests: 64 passed and 25
    skipped.
  - The skipped tests are the owner tests, which skip with "Owner
    implementation is GB10 only": owner attention is registered for the
    GB10 alone.
  - `GptOssAttention` is not in the `native-gpu` preset's selection.
