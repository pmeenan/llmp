<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bonsai-27B Q1_0 and Ternary-Bonsai-27B PQ2_0/Q2_0 (M3.5 slice F9b, 2026-11-22)

Real-weight bring-up, quality gate, 4-slot contamination invariant check, and speed/batching baseline for PrismML's unrotated 1-bit and 2-bit Qwen3.5-27B checkpoints against PrismML's `llama.cpp` fork (`PrismML-Eng/llama.cpp` tag `prism-b12128-d7b2896`, commit `d7b28968306207fd176e7ff10796ccb6be607865`) on `spark-b` (NVIDIA GB10 `sm_121`).

Pre-registration: [prereg.json](prereg.json), written before any reference or native run; locked bounds in `bounds-{short,depth}-{bonsai_q1,ternary_pq2}.json` derived from PrismML `llama.cpp`'s own five-geometry self-variance (never edited after the native run). Scripts: [env.sh](env.sh), [gate.sh](gate.sh).

## Verdicts

| Model | Artifact ID | Quality vs PrismML llama.cpp (same GGUF) | C4 contamination | Speed vs PrismML llama.cpp (D-085: >= 0.909x) | Status |
| --- | --- | --- | --- | --- | --- |
| `Bonsai-27B-Q1_0.gguf` | `230937be…a5b0` | **10 of 10 PASS** (short & depth, 5 geometries) | **PASS** (0.0 diff) | **FAIL** (prefill 0.625x, decode 0.655x, C1/C2/C4 0.61/0.41/0.28x) | Q-gate passed; **not approved** (open speed item) |
| `Ternary-Bonsai-27B-PQ2_0.gguf` | `3fc02885…e63f` | **10 of 10 PASS** (short & depth, 5 geometries) | **PASS** (0.0 diff) | **FAIL** (prefill 0.598x, decode 0.810x, C1/C2/C4 0.78/0.58/0.35x) | Q-gate passed; **not approved** (open speed item) |
| `Ternary-Bonsai-27B-Q2_0.gguf` | `37f1a896…0e67` | **PASS** (bit-identical shard & spec to `PQ2_0`; short vs ref identical) | covered by `PQ2_0` | covered by `PQ2_0` | Q-gate passed; **not approved** (open speed item) |
| `Ternary-Bonsai-2-27B-{PQ2_0,PTQ1_0}.gguf` | — | Explicitly refused (`Rule::kUnsupported`, `prism.hadamard.*`) | — | — | Deferred to **F9c** (Hadamard IR/kernel op) |

## 1. Checkpoints, Artifacts, and Reference Image

- **Reference container:** `llmp-prism-cuda-reference:20261122` (`sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`), built on `spark-b` (job `f9b-prism-img3`) from `nvcr.io/nvidia/pytorch@sha256:2140e699...` and `PrismML-Eng/llama.cpp` archive `d7b28968306207fd176e7ff10796ccb6be607865.tar.gz` (`sha256:bae7bf2c...`) with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121`. Provides `/app/llama-server`, `/app/llama-bench`, `/app/llama-cli`, and `/opt/llmp-reference/llamacpp_logits`. Registered in `tools/reference/images/images.json` with receipt at `tools/reference/images/prism-cuda/receipt.json`.
- **Staged checkpoints on `spark-b`** (job `f9b-stage2`):
  - `prism-ml/Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292`:
    - `Bonsai-27B-Q1_0.gguf` (3,803,452,480 bytes, `sha256:17ef842e47450caeb8eaa3ebfbbab5d2f2278b62b79be107985fb69a2f819aa0`, 851 tensors: 498 `Q1_0` + 353 `F32`)
    - `Bonsai-27B-dspark-Q4_1.gguf` (1,787,468,768 bytes, `sha256:25e73f9f...`, arch `dspark`; not imported — see section 5)
  - `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d`:
    - `Ternary-Bonsai-27B-PQ2_0.gguf` (7,165,121,600 bytes, `sha256:e4781999f1997ef97ce0c58d05750835acc999d18d83ee6489ba7ac7b14cb5f6`, 851 tensors: 498 type-142 `kPq2_0` + 353 `F32`)
    - `Ternary-Bonsai-27B-Q2_0.gguf` (7,165,121,600 bytes, `sha256:868c11714cf8fe47f5ec9eeb2be0ab1a337112886f92ee0ede6b855c4fa31757`, 851 tensors: 498 type-42 disambiguated to `kPq2_0` + 353 `F32`)
    - `Ternary-Bonsai-27B-dspark-Q4_1.gguf` (1,946,393,568 bytes, `sha256:c4810091...`, arch `dspark`; not imported — see section 5)
- **Rotated Hadamard checkpoints (inspected, kept refused for F9c):**
  - `prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3b35a0a630cece372c2127528e0994386`: both `Ternary-Bonsai-2-27B-PQ2_0.gguf` (type 142 + type 30) and `Ternary-Bonsai-2-27B-PTQ1_0.gguf` (type 143 + type 30) carry `prism.hadamard.version = 1`, `prism.hadamard.transform = normalized-sylvester-walsh-hadamard`, `prism.hadamard.block_size = 1024`, `prism.hadamard.sign_mode = explicit` (`sign_widths = [5120, 6144, 17408]`). Both remain explicitly refused with `Rule::kUnsupported` (`LegacyBonsaiQualificationModelsTest.RotatedHadamardBonsaiRefused` passed in job `f9b-import`).
- **Imported artifacts in `spark-b:~/.local/share/llmp/m35-f9b/store`** (job `f9b-import`, `spark-native` build `f9b-build2`):
  - `Bonsai-27B-Q1_0`: `230937bea14f9e2ab3722375a0f0bc37feb33fc929565d523bab8a1549b7a5b0` (`spec`: `d4e40a07...faf19`, `index`: `20b06f6d...3d80b`, `shard`: `2f94005b...e1740`)
  - `Ternary-Bonsai-27B-PQ2_0`: `3fc0288562cfa318c524ad554fb7cd11c59837d65713b4727827cf3496c0e63f` (`spec`: `d4e40a07...faf19`, `index`: `08723936...5bce3b`, `shard`: `0d0c9e5d...57975`)
  - `Ternary-Bonsai-27B-Q2_0`: `37f1a8962278fbdf010818943718fefe1aed440a827c32864051a2e5b4d30e67` (`spec`: `d4e40a07...faf19`, `index`: `08723936...5bce3b`, `shard`: `0d0c9e5d...57975` — byte-identical spec, index, and weight shard to `PQ2_0`)

## 2. Quality Gate (spark-b, jobs `f9b-ref-all` and `f9b-native-qgate`)

Reference dumps: PrismML `llama.cpp` (`llmp-prism-cuda-reference:20261122`) at five geometries (`512`, `b8`, `b64`, `b2048` with flash attention on; `faoff` at 512 with flash attention off). Native dumps: `llmp-runtime` (`sha256:9a8a628c...4a2c9`), 512-row chunks, F16 K/V, one slot, context 10,240. Corpus: `m3-reference-corpus.txt` (`sha256:55381941...`).

### Bonsai-27B Q1_0 (`230937be…`)

| Phase | Bound (mean \|dNLL\| / hard / \|PPL%\|) | vs-512 | vs-b8 | vs-b64 | vs-b2048 | vs-faoff | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Short (1,023) | `<= 0.021` / `<= 1` / `<= 2.0%` | `0.01367` / `0` / `-0.16%` | `0.01321` / `0` / `+0.00%` | `0.01371` / `0` / `-0.15%` | `0.01379` / `0` / `-0.02%` | `0.01323` / `0` / `-0.05%` | **5/5 PASS** |
| Depth (9,215) | `<= 0.024` / `<= 3` / `<= 2.0%` | `0.01539` / `2` / `-0.00%` | `0.01562` / `1` / `+0.01%` | `0.01528` / `0` / `-0.12%` | `0.01552` / `2` / `-0.01%` | `0.01537` / `1` / `-0.02%` | **5/5 PASS** |

### Ternary-Bonsai-27B PQ2_0 (`3fc02885…`) & Q2_0 (`37f1a896…`)

| Phase | Bound (mean \|dNLL\| / hard / \|PPL%\|) | vs-512 | vs-b8 | vs-b64 | vs-b2048 | vs-faoff | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Short (1,023) | `<= 0.022` / `<= 1` / `<= 2.0%` | `0.01355` / `0` / `-0.09%` | `0.01364` / `0` / `-0.05%` | `0.01348` / `0` / `+0.01%` | `0.01486` / `0` / `-0.14%` | `0.01377` / `0` / `-0.04%` | **5/5 PASS** |
| Depth (9,215) | `<= 0.024` / `<= 3` / `<= 2.0%` | `0.01606` / `0` / `-0.22%` | `0.01534` / `0` / `-0.17%` | `0.01565` / `0` / `-0.17%` | `0.01623` / `0` / `-0.24%` | `0.01626` / `0` / `-0.18%` | **5/5 PASS** |
| Q2_0 Short (1,023) | `<= 0.022` / `<= 1` / `<= 2.0%` | `0.01355` / `0` / `-0.09%` | — | — | — | — | **PASS** (identical to PQ2_0) |

### C4 Contamination (4 slots, 4,096 context, `f9b-native-qgate`)

Both `Bonsai-27B-Q1_0` and `Ternary-Bonsai-27B-PQ2_0`: same-prompt rows identical (`[true, true, true, true]`), order-swapped prompts identical (`[true, true, true, true]`), teacher-forced solo-vs-batched `mean_abs_nll_diff = 0.0`, `max_abs_nll_diff = 0.0`.

## 3. Speed and Batching Baseline (spark-b, exclusive job `f9b-speed2`)

Arms alternated (`native a`, `llama a`, `llama b`, `native b`), page cache dropped (`llmp-drop-caches`) before each arm, 3 repeats per speed cell (`depth = 8,192`, decode slope over 512 vs 128 tokens), batch cells `C1 / C2 / C4` (4 prompts of 1,024 tokens, 128 generated each).

| Model | Cell | Native (a, b) | PrismML llama.cpp (a, b) | Native / PrismML | D-085 (>= 0.909) |
| --- | --- | --- | --- | --- | --- |
| **Bonsai-27B Q1_0** | Prefill 8,192 (tok/s) | `734.6`, `729.8` | `1,171.5`, `1,169.9` | **0.625x** | FAIL |
| **Bonsai-27B Q1_0** | Decode slope @ 8K (tok/s) | `28.44`, `28.46` | `43.51`, `43.39` | **0.655x** | FAIL |
| **Bonsai-27B Q1_0** | Batch C1 (tok/s) | `30.28`, `30.20` (greedy OK) | `50.84`, `48.92` (greedy OK) | **0.606x** | FAIL |
| **Bonsai-27B Q1_0** | Batch C2 (tok/s) | `31.48`, `31.55` (greedy OK) | `79.52`, `74.81` (greedy **FAIL**) | **0.408x** | FAIL |
| **Bonsai-27B Q1_0** | Batch C4 (tok/s) | `31.83`, `31.77` (greedy OK) | `113.81`, `112.13` (greedy **FAIL**) | **0.281x** | FAIL |
| **Bonsai-27B Q1_0** | Peak MemAvailable drop | `11.5–12.6 GiB` | `9.3–10.2 GiB` | — | — |
| **Ternary-Bonsai-27B PQ2_0** | Prefill 8,192 (tok/s) | `651.6`, `649.7` | `1,087.8`, `1,088.3` | **0.598x** | FAIL |
| **Ternary-Bonsai-27B PQ2_0** | Decode slope @ 8K (tok/s) | `22.77`, `22.77` | `27.96`, `28.28` | **0.810x** | FAIL |
| **Ternary-Bonsai-27B PQ2_0** | Batch C1 (tok/s) | `23.82`, `23.86` (greedy OK) | `30.79`, `30.56` (greedy OK) | **0.777x** | FAIL |
| **Ternary-Bonsai-27B PQ2_0** | Batch C2 (tok/s) | `29.86`, `29.88` (greedy OK) | `51.81`, `51.64` (greedy OK) | **0.577x** | FAIL |
| **Ternary-Bonsai-27B PQ2_0** | Batch C4 (tok/s) | `31.30`, `31.31` (greedy OK) | `89.89`, `87.44` (greedy OK) | **0.353x** | FAIL |
| **Ternary-Bonsai-27B PQ2_0** | Peak MemAvailable drop | `18.2–19.1 GiB` | `12.5–13.4 GiB` | — | — |

Note: Native held the greedy rule (`greedy_ok = True`) at C1, C2, and C4 on every arm for both models; PrismML `llama-server` failed the greedy rule at C2 and C4 on `Bonsai-27B-Q1_0`.

## 4. Root-Cause Diagnosis of the Speed Gap (Open Follow-up: F9b-speed)

Both models execute through `llmp-runtime`'s generic shared decoder kernels (`src/kernels/decode/decode_iq1.cu`, `templates.cuh`, `products.cc`) with CUDA graphs (`6` graphs, `877` replays) and active joined batching (`joined_waves: 254`, `joined_units: 762`), zero primitive fallbacks. Three generic kernel gaps explain the measured ratios:

1. **C2/C4 batching flatlines (`30.2 -> 31.5 -> 31.8` tok/s on Q1_0; `23.8 -> 29.9 -> 31.3` on PQ2_0):** `VectorOutsOf<D>` in `src/kernels/decode/templates.cuh:1474` only enables multi-output-row input sharing (`VectorOutsKernel`) for `Nvfp4Split`, `Nvfp4GgmlBlocks`, and `Fp8ScaledSplit`. For 1-bit `Q1_0Blocks` (2.25 B / 16 values) and 2-bit `Pq2_0Blocks` (4.25 B / 16 values), `VectorKernel` re-reads `Cols * 64` bytes of F32 input per output row (256 B of input beside 2.25 B of Q1_0 weight at C4), completely saturating L1/L2 input traffic so C4 scales linearly with `M` instead of amortizing weights. Extending `VectorOutsOf` (and/or quantized-activation `Q8_1` dot products) to `Q1_0Blocks` and `Pq2_0Blocks` is the direct generic fix.
2. **C1 decode (`0.61x` Q1_0, `0.78x` PQ2_0):** `Q1_0Blocks::Load` and `Pq2_0Blocks::Load` unpack 16 floats per segment via scalar bit shifts and multiply in F32 (`fmaf`), whereas PrismML's fork uses vectorized `Q8_1` DP4A / bit-packed MMVQ (`mul_mat_vec_q`) for both `Q1_0` and `PQ2_0`.
3. **8K prefill (`0.625x` Q1_0, `0.598x` PQ2_0):** `MatrixKernel` decodes weights on the fly per 64-row tile (re-decoding every weight 64× across a 4,096-row chunk), whereas dequant-to-FP16 + cuBLAS HGEMM (`llmp.decode.dequant_gemm` / `ggml.mul_mat.cublas` for `Q1_0`, and extending `dequant_gemm` selection to `PQ2_0`) decodes each weight once per chunk.

## 5. Remaining Open Items

- **F9b-speed:** Close the generic `Q1_0`/`PQ2_0` prefill and C1/C2/C4 decode gaps (section 4), re-run `f9b-speed`, and then approve `Bonsai-27B-Q1_0`, `Ternary-Bonsai-27B-PQ2_0`, and `Ternary-Bonsai-27B-Q2_0` in `src/runtime/approvals.cc` and publish to `~/.local/share/llmp/artifacts`.
- **F9c (Hadamard):** Implement the normalized Sylvester Walsh-Hadamard transform IR/kernel op for `prism.hadamard.*` checkpoints (`Ternary-Bonsai-2-27B-PQ2_0.gguf`, `Ternary-Bonsai-2-27B-PTQ1_0.gguf`).
- **DSpark Q4_1 drafters (`Bonsai-27B-dspark-Q4_1.gguf`, `Ternary-Bonsai-27B-dspark-Q4_1.gguf`):** Both pass `ReadGguf` (`LegacyBonsaiQualificationModelsTest.BonsaiDsparkDrafterFixtures`), but `qwen35` currently has `Qwen35MtpMapping` / `Qwen35Dflash2Mapping` rather than a `qwen35` `dspark` drafter mapping (only `dsv4` has a `dspark` stage mapping in `src/spec/mappings/dsv4.cc`). Wiring `dspark` drafter composition for `qwen35` and gating acceptance/speed against PrismML's fork stays open.

## 6. Checks Run

- `spark-b` (`f9b-build2`, `--shared`): `mise run prepare -- --modules media,pdf` + `mise run build -- spark-native --target llmp --target llmp-runtime --target legacy_bonsai_qualification_test` — PASS.
- `spark-b` (`f9b-import`, `--shared`): `legacy_bonsai_qualification_test` (6/6 PASS, including `BonsaiGgufFixtures`, `BonsaiDsparkDrafterFixtures`, and `RotatedHadamardBonsaiRefused`) + `llmp import` of all 3 unrotated Bonsai GGUFs — PASS.
- `spark-b` (`f9b-prism-img3`, `--shared`): built `llmp-prism-cuda-reference:20261122` — PASS.
- `spark-b` (`f9b-ref-all`, `--gpu-functional --mem 24G`): 20 reference logit dumps + self-variance + locked bounds — PASS.
- `spark-b` (`f9b-native-qgate`, `--gpu-functional --mem 24G`): native Q-gate (10/10 PASS for `Bonsai-27B-Q1_0`, 10/10 PASS for `Ternary-Bonsai-27B-PQ2_0`) + 4-slot C4 contamination (0.0 diff) — PASS; the final step failed (`rc 2`) because it passed `ternary_pq2`'s native dump as `--reference`, and a follow-up `logits.py compare` of `ternary_q2` against PrismML's `reference-short.jsonl` (`ternary_q2/qg/compare-short-vs-ref.json`) passed (`mean_abs_nll_diff: 0.01355`, `0` hard, `-0.0910%` PPL).
- `spark-b` (`f9b-speed2`, `--gpu` exclusive): alternating speed + C1/C2/C4 batching baseline for both models — completed (rc 0), speed gate missed (section 3).
- Workstation: `python3 tools/llmp_boundaries.py` (924 files, 0 problems) and `python3 tools/llmp_headers.py` (0 problems) — PASS.
