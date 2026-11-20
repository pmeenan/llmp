<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NORMW-2: Llama 3.3 70B re-imported with import-time norm widening

Follow-up of [NORMW-Q27](../m35-normw-q27/README.md) (NV4P-GLIM's `WeightRole::f32_read` widening, RE-086):
the four Llama 3.3 70B artifacts that [scan_norms.py](scan_norms.py) listed with 161 plain BF16/F16
norm resources each (80 x `attn_norm`, 80 x `ffn_norm`, `output_norm`) are re-imported so those
widen exactly to F32 and the 161 per-step `cpy_scalar_contiguous<bf16|f16,float>` launches go.
Pre-registration, written before any new import was scored or timed: [prereg.json](prereg.json).
Numbers: [results.json](results.json).

Importer and runtime for both arms: refbuild `786596874c070aca` (main `4fdb2bc7`) on `spark-b`;
stable IDs unchanged (D-138); the new import replaced the old in `spark-b`'s and `spark`'s shared stores.

## What was and was not re-imported

| Artifact | Model / format | old content | new content | resources changed |
| --- | --- | --- | --- | --- |
| `3b4e4a8a` | Llama 3.3 70B compressed-tensors w4a16 (`RedHatAI/...quantized.w4a16@da23851b`) | `ccd01450` | `7f235cdb` | 161 norms bf16 -> f32 |
| `951cb3a2` | Llama 3.3 70B AWQ (`casperhansen/llama-3.3-70b-instruct-awq@64d25562`) | `0557d273` | `d173eebd` | 161 norms f16 -> f32 |
| `b1e4f095` | Llama 3.3 70B GPTQ (`shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d`) | `3d6e126f` | `7107b5f8` | 161 norms bf16 -> f32 |
| `75ad562e` | Llama 3.3 70B NVFP4 (`nvidia/Llama-3.3-70B-Instruct-NVFP4@f792b707`) | `66e0cff1` | `7a0c7b8c` | 161 norms bf16 -> f32 |

Every other resource's format and size is equal ([index_diff.py](index_diff.py)); each spec digest is
unchanged (`951cb3a2` `97f4793d...`, `b1e4f095` and `3b4e4a8a` `37a8cdf7...`), so the approvals'
inventory and spec pins in `approvals.cc` still match.

Not re-imported, by the brief's scope:

- **Mistral Medium 3.5 `c6936380`, `40f14dee`, `b322f515` and the Muse HF variant `04198a39` are EXL3.**
  Their sealed indexes hold 1,012 and 1,668 `exl3_trellis` resources; they are
  Mistral-Small-4-119B EXL3 (2.03, 3.03, 4.03 bpw) and a Muse Glimmer EXL3. The brief excludes anything EXL3, so they stay on the open list
  (plan.md) with their counts (145 and 209).
- **Qwen3-VL `1e75f4c7`** is the text encoder of Qwen-Image-2.1 (`Qwen/Qwen-Image-2.1@790c9263`,
  `text_encoder`); it has no decode and no 8K prefill. Re-importing the pipeline with this build
  (job `nw2-imp-qi`, `spark`) reproduced **identical content digests**: text encoder `f7e28353`, denoiser
  `4c08e5f9` (`eed59892`), VAE `9489c58e` (`1c510319`), composition `b237b421`, 0 differing resources. Nothing
  was widened and nothing was replaced; see the cause below.

## Quality: bit-identical (job `nw2-ident`, `spark-b`, `--gpu-functional --mem 56G`)

[ident.sh](ident.sh): the runtime's own tokenization of the head of the M3 reference corpus
([mkids.py](mkids.py): 15,883 IDs, no BOS), first 1,024 as one prompt set, `tools/reference/logits.py openai`
dump (chunk 512, one slot, context 10,240, top-20), one dump per arm on one runtime, compared as bytes:

| Artifact | dump bytes | sha256 (12) old = new |
| --- | --- | --- |
| NVFP4 `75ad562e` | 675,524 | `b94783b81183` |
| AWQ `951cb3a2` | 675,401 | `0c738ef01bea` |
| GPTQ `b1e4f095` | 675,797 | `4c767811f49e` |
| compressed-tensors `3b4e4a8a` | 675,676 | `163ae331cc9b` |

All four dumps are byte-identical to the old artifact's, so no quality gate beyond identity was owed.

## Speed (`spark-b`, `--gpu`; 3 rounds alternated, order flipping, page cache dropped per arm)

One representative per dtype path was timed (the brief's time budget): NVFP4 (BF16 norms, job
`nw2-speed-nvfp4`) and AWQ (F16 norms, `nw2-speed-awq`). GPTQ and compressed-tensors take the same
affine path as AWQ and the same widening, and are judged by identity and the index diff.
Bound: new median >= old min less old range ([summarize.py](summarize.py)).

| Cell | NVFP4 old (3 rounds) | NVFP4 new | new/old | AWQ old | AWQ new | new/old |
| --- | --- | --- | --- | --- | --- | --- |
| 8K prefill tok/s | 724.9 / 711.1 / 715.1 | 721.5 / 705.4 / 718.7 | 1.005 | 411.4 / 410.6 / 411.8 | 409.1 / 410.2 / 410.4 | 0.997 |
| C1 tok/s | 5.47 / 5.47 / 5.46 | 5.47 / 5.47 / 5.46 | 1.000 | 5.56 / 5.56 / 5.56 | 5.55 / 5.55 / 5.55 | 0.999 |
| C2 | 10.50 / 10.50 / 10.49 | 10.51 / 10.50 / 10.50 | 1.001 | 11.08 / 11.08 / 11.07 | 10.98 / 11.09 / 11.10 | 1.001 |
| C4 | 18.69 / 18.69 / 18.69 | 18.71 / 18.71 / 18.70 | 1.001 | 21.46 / 21.49 / 21.48 | 21.39 / 21.55 / 21.50 | 1.001 |

Every NVFP4 cell and every AWQ cell but one is inside its bound. AWQ C1 missed its bound by 0.2%
(5.55 against 5.56; the old arm's range was 0.07%). By the decision tree it was re-run (3 more
rounds, C1/C2/C4, arm order flipped, job `nw2-speed-awq3`; the first rerun `nw2-speed-awq2` was killed
and redone because a file copy overlapped it): C1 old 5.56 / 5.56 / 5.56, new 5.56 / 5.56 / 5.56 (1.000x), C2 old
11.11 / 11.11 / 11.10, new 11.15 / 11.08 / 11.12, C4 old 21.56 / 21.48 / 21.46, new 21.61 / 21.29 / 21.58: inside
bounds. The change removes 161 launches of a ~2,000-launch step on a bandwidth-bound decode and is neutral
here; no cell gained beyond its range and none regressed. (Decode of a 70B model is weight-streaming bound, which
is why GLIM's few tenths of a percent at C2 do not show.)

## Why the other candidates did not change

- **Qwen-Image's Qwen3-VL text encoder** (identical re-import). `llmp import` runs the fold-and-widen
  block (`FoldDerivedParameters`, `WidenUndeclaredParameters`) in `src/import/normalize.cc` only
  `if (has_imported_folds || assembled)`. A plain BF16 safetensors stage with no imported fold and no
  indexed (quantized, split or merged) assembly takes neither branch, so its `f32_read` roles are never
  widened. Llama's quantized imports are assembled (so they widen); plain BF16 imports are not. The same
  gate would leave other plain-BF16 safetensors artifacts of the scan unchanged on re-import (not run here:
  the scan's gpt-oss BF16, Qwen2 and Qwen-Image denoiser entries; the Qwen-Image denoiser did re-import
  identically in `nw2-imp-qi`). **Code change needed (not made here):** run the
  widening whenever the stage has any `f32_read` role, building `outputs` from the canonical tensors
  as the `!assembled` branch already does.
- **GDN `ssm_dt.bias` stays BF16 on the NVFP4 path and widens on FP8.** The ModelOpt NVFP4 checkpoint is
  key-grouped, so the `gdn.value_heads_tiled` fold applies to `ssm_dt.bias`, `ssm_a` and the conv taps
  (the NVFP4 artifact's transformation list names them; FP8's does not, its checkpoint is already tiled).
  The fold gives those outputs a `HeadPermutationPlan` (`normalize.cc` `at->permutation`), and
  `Widenable()` in `src/import/parameter_folds.cc` refuses any output with `permutation`, `fold` or
  `relayout_from`; FP8's `dt_bias` is a plain copy and widens. **Code change needed (not made here):**
  let `Widenable` accept an output whose only transform is a head permutation and widen the source rows as
  they are permuted (the plan streams bytes, so it needs the element width of the output). That would also
  reach the NVFP4 conv taps (and the FP8 conv taps if the `source shape == output shape` check is relaxed
  for a reshaped source).

## Model tests (touched family: dense decoders and Llama importer)

Job `nw2-models` (`spark-b`, `--gpu-functional --mem 64G`, refbuild `4fdb2bc7` tests, the shared store holding
the new artifacts): `ctest -L models -LE models-large -R 'DenseDecoderServingGpu|WeightFilesServingGpu|Llama-3.3-70B-Instruct-NVFP4'`:
3 of 3 passed, 0 skipped (`DenseDecoderServingGpu` 13 tests, `WeightFilesServingGpu` 6 tests, and
`ImportGenericModelsTest.NativeHeadersProduceAValidStoredSpec` on the staged NVFP4 checkpoint). No test
names these four artifacts directly; their quality is the identity above.

## Hosts, jobs, store state

`spark-b` held the staged Llama checkpoints and all four old artifacts, and was free when `spark` was
congested, so import, identity, timing and the tests ran there. `spark`'s three Llama artifacts were replaced by the
new content pushed over the direct link (`rsync -rlc` dry run: 0 differing entries); the NVFP4 artifact never existed on `spark`.
Temporary peer copies of the four checkpoints on `spark` (`nw2-stage2`) were released; the primary staged checkpoints on
`spark-b` stay. Scratch (`normw2/`, old-arm hard links, the Qwen-Image import store) deleted on both hosts, then `fstrim`.
