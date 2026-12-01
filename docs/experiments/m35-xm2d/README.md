<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM2d: the FA2 port's D256 gap

Plan item XM2 ([plan.md](../../plan.md)). Bounds and the decision tree: [prereg.json](prereg.json),
written before any timing. Harness: `benchmarks/prefill_attention_bench.cc` on the shapes in
[shapes-screen.txt](shapes-screen.txt).

## Addendum (2026-11-20, before the end-to-end runs)

- The operator screen `xm2d-screen6` (GB10) put the warp-ballot visible-range search 0.98-0.99x
  of main's serial search on D64 and D128 cells (`fa2-fwd`, disjoint ranges), so by the prereg's
  operator rule it is withdrawn there: only D256 instances search by ballot. With that, every D64,
  D96 and D128 instance and D256's unmasked 64 x 64 one compile to PTX identical to main's
  (`nvcc -ptx` for compute_121 of both files, entries compared after normalising symbol names and
  labels), so gpt-oss-120b (D64) and Llama 3.3 70B (D128) run main's kernels: their end-to-end
  arms are not run; the identity check stands in for them.
- End to end then covers the D256 families: Gemma 4 26B-A4B, Qwen3.8-27B and Gemma 4 31B (its
  artifact `d1d8b9d5` is in spark's store; Gemma 4's shared tokenizer, so F16's `ids2` prompt).
  8,192-token prefill only: the FA2 prefill takes prompt chunks inside its measured row band
  (`lower.cc`'s attention member, `flash_attn_fa2`), never decode steps, so C1/C2/C4 decode-window
  figures cannot move and are not run.

## 1. What changed (`src/kernels/ggml/fa2_prefill_kernels.cu`)

- **Two blocks a multiprocessor at D256.** FA2's 64 x 64 D256 tile holds 64 KiB of shared memory,
  one block a multiprocessor. Diagnostic arms that skipped the F32 Q reads or the output writes
  ran Gemma's local layers 1.22x and 1.20x faster on GB10: lockstep blocks serialize those
  transfers with their products. The new `K256w` is FA2's own `Is_Q_in_regs` + `Share_Q_K_smem`
  traits at 64 x 32: Q moves to registers and K reuses its shared memory, 32 KiB a block,
  `__launch_bounds__(128, 2)`, so one block's transfers overlap the other's products. Without
  the minimum-blocks bound ptxas put the masked instance at 40 registers with 6 KB of spills.
  Mask prefetch to registers is off for this tile (it spilled). A 64 x 16 tile (Q in shared
  memory, two a multiprocessor) measured 0.92x on Qwen's causal shape and was dropped.
- **Grid rule.** `fa2::TileFor(d, cc, sms, rows, heads)` takes `K256w` where
  `ceil(rows / 64) * heads` exceeds the device's multiprocessors. With fewer tiles, the
  narrower tile's extra steps cost more: always-wide `d256r2-256` (64 tiles) measured 0.95x on
  sm_86 (80 SMs). Only masked nodes (prompt attention) take it: unmasked, 1,024 rows measured
  1.008-1.012x on GB10 with overlapping ranges (below). The selection, the classification's
  tile and the launch all read the same rule (`Wide`).
- **Ballot tile search, on `K256w` only.** `VisibleRange` finds each query tile's visible key-tile
  range `[n_min, n]`: a warp loads 32 classes at a time and ballots, instead of making one
  dependent load per hidden tile above a causal diagonal or below a window. The loop's own search
  stops at `n_min`. On every other instance it measured slower (below), so those keep main's
  serial search, and all of them (D64, D96, D128, D256 64 x 64, masked and unmasked) compile to
  PTX identical to main's.

## 2. Operator (prereg "operator")

TFLOP/s over visible pairs. Each value is one run's median of 7 samples (15 in screen8), and
ranges span the runs. `fa2-llmp` is the product path: classification plus attention. `fa2-fwd`
is the attention alone, which is what a step's later layers pay since XM2c. GB10: spark, jobs
`xm2d-screen6` (main e0 against e8, 3 runs each) and `xm2d-screen7` (e0 against e9, 3 runs each).
e8 and e9 compile `K256w` to the same code as the final tree. `xm2d-screen8` reran the
small-grid cells with the final tree (e11), 6 runs an arm. sm_86: workstation RTX 3080 Ti under
hostlock, e0 against e10, 3 runs an arm, 5 samples.

| cell (GB10) | main fa2-llmp | XM2d fa2-llmp | main fa2-fwd | XM2d fa2-fwd | ratio (llmp / fwd) |
| --- | --- | --- | --- | --- | --- |
| qwen27b-8k (D256 by 6) | 75.5-77.4 | 82.1-83.2 | 78.8-81.0 | 82.0-86.7 | 1.07-1.09 / 1.06-1.07 |
| qwen27b-2k | 55.4-56.2 | 59.8-62.7 | 58.3-58.9 | 66.1-67.3 | 1.12 / 1.14-1.15 |
| qwen27b-32k | 75.0-76.9 | 79.8-80.7 | 78.4-80.2 | 79.6-83.5 | 1.06-1.07 / 1.04-1.05 |
| gemma-local-8k (window 1,024) | 41.9-44.9 | 54.4-58.9 | 49.0-49.8 | 65.0-67.9 | 1.32 / 1.33-1.37 |
| gemma-local-2k | 46.6-47.4 | 55.4-56.1 | 49.5-49.9 | 56.6-59.3 | 1.18-1.19 / 1.18-1.19 |
| glm-mla-8k (D256 by 1) | 69.7-76.2 | 75.5-81.8 | 74.3-79.8 | 80.0-85.8 | 1.00-1.07 / 1.07-1.08 |
| d256r4-1k, screen8 | 61.5-61.7 | 62.9-63.2 | 65.4-66.3 | 67.2-68.0 | 1.024 / 1.023 |
| d256r2-256, screen8 | 37.0-37.3 | 38.5-38.8 | 38.6-39.0 | 40.9-41.3 | 1.039 / 1.055 |

Every GB10 D256 cell has `K256w` (48 SMs). All ranges are disjoint except two. First, `glm-mla-8k`
fa2-llmp overlaps in screen6 (main 69.7-76.2), while its fa2-fwd is disjoint in both screens.
Second, `d256r4-1k` fa2-llmp overlapped in screens 6 and 7: one of the three XM2d runs fell to
55.1 or 58.1, and the GGML arm in the same jobs swung just as far (38-47). screen8's six runs an
arm separate it cleanly (per-run minimum times 0.668-0.675 ms against 0.693-0.695 ms). So
`d256r4-1k` is a smaller gain, disjoint across the runs, and passes. vLLM's FA2 for reference: Qwen
8K 88 and Gemma local 69-71 (XM2b).

| cell (sm_86) | main fa2-llmp | XM2d fa2-llmp | main fa2-fwd | XM2d fa2-fwd | ratio (llmp / fwd) |
| --- | --- | --- | --- | --- | --- |
| qwen27b-8k | 58.8-62.3 | 67.7-67.9 | 60.3-63.3 | 68.4 | 1.087 / 1.081 |
| qwen27b-2k | 54.3-54.4 | 57.2-58.4 | 55.2-55.3 | 56.9-59.2 | 1.062 / 1.063 |
| qwen27b-32k | 63.1-63.2 | 67.8-67.9 | 63.5-63.6 | 68.3 | 1.074 / 1.075 |
| gemma-local-8k | 47.3-47.7 | 57.8-57.9 | 50.1-50.2 | 59.4-59.8 | 1.213 / 1.191 |
| gemma-local-2k | 53.1-53.2 | 58.4-59.0 | 52.7-54.0 | 59.0-59.5 | 1.108 / 1.098 |
| glm-mla-8k | 62.8-62.9 | 66.0-67.9 | 63.5 | 67.1-67.3 | 1.063 / 1.057 |
| d256r4-1k | 52.4-52.5 | 54.5-54.7 | 53.2-53.3 | 55.3-55.7 | 1.042 / 1.043 |

All sm_86 ranges above are disjoint. `d256r2-256` (64 tiles, 80 SMs) keeps the 64 x 64 tile.

**Unmasked D256** ([shapes-open.txt](shapes-open.txt), no mask: every cell visible; fa2-llmp
only). GB10 job `xm2d-open` on spark-b: 8K 80.6-82.5 against 85.2-89.3 (1.088x, disjoint), but
1K 51.2-51.6 against 51.5-51.9 (1.012x, overlapping). A rerun, `xm2d-open2`, made 6 runs of 15
samples an arm ([shapes-open1k.txt](shapes-open1k.txt)) and again overlapped (1.008x). sm_86:
1.036x and 1.045x, disjoint. One overlapping cell is not a win, and no measured boundary
separates the two sizes, so unmasked nodes keep 64 x 64 everywhere. The served prompt
attention is masked (causal or windowed).

**Where the ballot was withdrawn.** In screen6, e8 searched by ballot on every masked instance.
Against main, `fa2-fwd` came out at llama70b-8k 0.978 (79.8-80.2 against 81.6-82.0), moe128-8k
0.991, gptoss-swa-8k 0.993 and mla128-2k 0.996, all disjoint. On sm_86, e10 still searched by ballot on
D256's 64 x 64 tile: `d256r2-256` fa2-llmp came out at 0.995 (46.4 against 46.7). Both lie
beyond main's run-to-run range, so by the prereg's rule the ballot was withdrawn from those
instances. The ptxas check showed that the first restriction, a runtime `n_min` of 0 on the
other instances, still moved D128's masked 128 x 64 allocation (8 to 60 bytes of spills). With a
literal bound and main's statement order, those instances are PTX-identical to main's. For the
same reason the sm_86 non-D256 cells of e10 (identical PTX) measured 0.992-1.011 against e0:
that is the screen's noise floor.

## 3. End to end (prereg "end_to_end")

[speed.sh](speed.sh) compares main's refbuild of add026bc (`7a39e308`) with this tree. Both are
spark-native, run in the arm order main xm2d xm2d main main xm2d. Each run starts a fresh
one-slot server after the artifact's page cache is dropped, and makes 3 repeats of an
8,192-token prompt. The figure is prefill tok/s, min-max (median), n=9 an arm
([summarize.py](summarize.py)). Job `xm2d-e2e` on spark (`--gpu`).

| family | main | this tree | ratio | verdict |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B (D256 local, window 1,024) | 3,842-3,910 (3,886) | 3,889-3,921 (3,895) | 1.002 | paper cut: operator 1.18-1.37x disjoint; no regression |
| Qwen3.8-27B (D256 by 6) | 1,037-1,044 (1,042) | 1,043-1,047 (1,044) | 1.003 | paper cut: operator 1.06-1.15x disjoint; no regression |
| Gemma 4 31B (`d1d8b9d5`) | 798-807 (801) | 794-806 (802) | 1.001 | inside main's range; no regression |
| gpt-oss-120b (D64), Llama 3.3 70B (D128) | not run | not run | — | kernels PTX-identical to main's (addendum) |

No family's median falls below main's minimum, the prereg's failure rule. Attention is a small
share of these prefills (Qwen3.8-27B attends fully in one layer of four; the rest is Gated
DeltaNet), so a 1.06-1.37x attention moves the step by under 1%.

## 4. Check log

- Workstation sm_86 (RTX 3080 Ti, hostlock shared, native, final kernel):
  `GgmlExtOpsTest.Fa2*`, 2 of 2 passed (`Fa2PrefillMatchesTheReference` with 22 cases against
  FP64 within kFlashAttnNmse, including the ballot's 32-class boundary crossings and wide D256
  window, causal and chunked shapes).
- spark-b, job `xm2d-ops` (`--gpu-functional`, spark-native, final kernel):
  `GgmlExtOpsTest|GgmlLowerTest`, 166 of 166 passed.
- spark-b, job `xm2d-shared` (`--shared --mem 48G`, spark-native): `-LE 'models|timing'`, 5,137
  of 5,137 run passed. 3 timing tests are disabled. 1 skipped
  (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`), a build-profile skip as in XM2c.
- spark-b, job `xm2d-final` (final tree, spark-native): `GgmlExtOpsTest|GgmlLowerTest` 166 of
  166, then `-LE 'models|timing'` 5,137 of 5,137 run passed (3 disabled timing tests, the same
  build-profile skip).
- spark, job `xm2d-models` (`--gpu-functional --mem 100G`, the tree before the masked-only rule):
  `-L models -LE models-large -R 'GptOss|Gemma|Llama|Qwen|Glm'`, 108 of 109 passed. The 2 skips
  are the known ones (`ImportGemmaTest.SourceGgufGivesTheV1ArtifactsSpec/gemma2|gemma3`: source
  GGUFs not staged). **1 failed: `HistoryRowsGemmaGpu.AGreedyOwnersOutputIsIndependentOfItsPeerAndReproducible/gemma26`**
  ("tokens only": the greedy owner's tokens differ with the peer's content). spark-b job
  `xm2d-histb2` ran 2 rounds of three arms. Main (refbuild add026bc) passed both times. This tree
  failed both times. This tree with `LLMP_DIAGNOSTIC_FA2_PREFILL=off` passed both times. Every
  kernel but `K256w` is PTX-identical to main's, so `K256w` (or its ballot) breaks the
  no-cross-request-leak invariant on a two-sequence wave. Gemma 26B is D256 by 2 with 16 heads;
  the node is presumably the 2 x 128-row batched chunk: 64 tiles > 48 SMs (not yet verified). Resolved below: not a leak, and the test now claims what the project rule does. The `models-large` tests were not run.

  **Diagnosis (2026-11-20, spark-b jobs `xm2d-trace2`..`xm2d-trace8`, cross builds with temporary
  traces since removed).** `K256w` is not the leak. In that test the FA2 prefill runs on one node
  shape only, the greedy owner's own 750-row prompt (cells 768, 16 heads, `K256w`); the peer's
  200-row prompt is below the D256-by-2 band and decode waves are below 128 rows. Hashes of that
  node's Q, visible K/V, mask and output were bit-identical in all six runs of a round, so the
  owner's prefill does not depend on the peer. On the same node the 64 x 64 tile differs from
  `K256w` by NMSE 2-8e-10 (rounding; max abs 1.2-2.5e-3), and `K256w` matches the FP64
  reference at 4-7e-8 in the new `Fa2PrefillKeepsBatchedSequencesApart` (block-diagonal batched
  sequences and this shape with stale cells past the prompt; the owner bit-identical whatever
  the peer's rows and cells hold; passes on sm_86 and GB10). What changes is the owner's
  trajectory: Gemma 4 26B-A4B's routing amplifies that rounding (step 0's top logit 5.45 against
  3.85; token 1 is a 0.07 near-tie: 20154 under `K256w`, 108 under 64 x 64). On the `K256w`
  trajectory step 44 is a 0.18-logit near-tie (61949 against 12392, both near -4.3), and in
  "tokens only" (device-verify waves) the peer drafts 21 or 22 rows by content, so the waves'
  composition differs and the owner flips there. Forcing the 64 x 64 tile in this tree passes
  (peer drafts 7 on that trajectory, no near-tie). So the failure is a latent dependence of the
  owner's arithmetic on the peer's verify-row count in speculative device-verify waves, which
  the test claims never happens; `K256w` only moves the trajectory onto a tie that exposes it.
  **Resolution (2026-11-20).** Slice MOELEAK hashed every op's owner rows in a scratch repro: at
  a fixed wave the owner is byte-identical across peer content (all 1,058 op hashes, including
  `mul_mat_id.mmq`; also gpt-oss-120b). The dependence is the wave's kind: a peer that proposes
  turns the owner's plain step into a verify (`Llm::RunPreparedGenerationWave` promotes
  non-proposing units with their anchor alone), so at position 771 the owner ran as row 0 of a
  16-row verify in one run and as a plain 2-row decode in the other; plan forms are keyed by a
  wave's total rows (plan.md I2), logits differed up to 0.179 and step 44's 0.18 gap flipped. The
  owner ruled it I2-class composition dependence, not a leak (option 1;
  [RE-087](../../rough-edges.md)), so `HistoryRowsGemmaGpu` now claims content independence
  at a fixed wave kind and composition: it records each wave's per-unit drafts and compares the
  owner's output up to the first wave whose composition differs (all of it in plain waves), and
  reproducibility also requires the same waves. Slice XLEAK's verify fill was not taken
  ([report](../m35-xleak/README.md)). Final checks on the rebased tree: section 5.

## 5. Rebased onto main `19f40361` (2026-11-20)

- Review (one adversarial pass over the kernel diff): no correctness finding. Test gaps closed:
  the ballot's 32-tile crossing above the last visible tile now runs on the 64 x 32 tile
  (`{256, 4, 2, 1408, 1408, causal}` replaces a D128 case, which never takes the ballot), and
  new D256 wide cases cover hidden key tiles between visible ones (gap), query tiles with
  nothing visible (the zero exit) and finite biases without the mask prefetch. Both FA2 tests
  assert the 64 x 32 tile on devices of up to 80 multiprocessors (above that, the wide cases are
  skipped). A cells % 64 == 32 case is unreachable: `CheckFlashAttnFa2` takes whole 128-cell
  key tiles.
- Workstation RTX 3080 Ti (hostlock shared, native): `GgmlExtOpsTest.Fa2*` 3 of 3 passed.
- spark-b, job `xm2d-final` (`--shared`, spark-native): `GgmlExtOpsTest|GgmlLowerTest` 167 of
  167, then `-LE 'models|timing'` 5,147 of 5,147 run passed (3 disabled timing tests; the same
  build-profile skip, `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`).
- spark-b, job `xm2d-models` (`--gpu-functional --mem 80G`): `HistoryRowsGemmaGpu` and
  `HistoryRowsGemmaPlainGpu` (gemma3, gemma26, gemma31) passed with the scoped claim; then
  `-L models -LE models-large -R 'GptOss|Gemma|Llama|Qwen|Glm'`, 107 of 107 passed. 6 skips,
  read with `-V`: import tests whose source checkpoints are not staged on spark-b (Qwen3.8
  Flash Next NVFP4, Qwen-Image-2.1 twice, Qwen3.8 MLX, Qwen3.8 GGUF headers, Qwen2 GGUF).
- End to end not rerun: main's commits since `add026bc` change no attention kernel, FA2
  selection or lowering of attention (GDNP3 and GDN86 touch Gated DeltaNet, ORN-DEC admission,
  GLM-F5 an opt-in MLA cache encoding, NORMW norm encodings), so section 3's cells stand.
