<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Ternary-Bonsai-2-27B PQ2_0 Rotated Hadamard (M3.5 slice F9c, 2026-11-22)

Normalized Sylvester Walsh-Hadamard transform IR op (`Op::kFwht`), reference CPU executor, GGML CUDA kernel (`llmp.fwht`), declarative `spec::Stage::hadamard` / `prism.hadamard.*` mapping and import support, real-weight quality gate, and 4-slot C4 contamination check for PrismML's rotated `Ternary-Bonsai-2-27B-PQ2_0.gguf` checkpoint against PrismML's `llama.cpp` fork (`PrismML-Eng/llama.cpp` tag `prism-b12128-d7b2896`, commit `d7b28968306207fd176e7ff10796ccb6be607865`) on `spark-b` (NVIDIA GB10 `sm_121`).

Pre-registration: [prereg.json](prereg.json), written before any reference or native run; locked bounds in [bounds-short-bonsai2_pq2.json](bounds-short-bonsai2_pq2.json) and [bounds-depth-bonsai2_pq2.json](bounds-depth-bonsai2_pq2.json), derived from PrismML `llama.cpp`'s own five-geometry self-variance (never edited after the native run). Scripts: [env.sh](env.sh), [gate.sh](gate.sh).

## Verdicts

| Model | Artifact ID | Quality vs PrismML llama.cpp (same GGUF) | C4 contamination | Status |
| --- | --- | --- | --- | --- |
| `Ternary-Bonsai-2-27B-PQ2_0.gguf` | `522f4cd3…ea9f` | **10 of 10 PASS** (short & depth, 5 geometries) | **PASS** (0.0 diff) | **Q-gate & C4 PASS** (speed gating remains under F9b-speed / PQ2_0 decode) |
| `Ternary-Bonsai-2-27B-PTQ1_0.gguf` | — | Explicitly refused (`Rule::kUnsupported`, tensor type 143 `PTQ1_0`) | — | Out of scope until `PTQ1_0` decode lands in `src/kernels/decode/` |

## 1. Checkpoints, Artifact, and Reference Image

- **Reference container:** `llmp-prism-cuda-reference:20261122` (`sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`), registered in `tools/reference/images/images.json` (`PrismML-Eng/llama.cpp` `prism-b12128-d7b2896`, commit `d7b28968306207fd176e7ff10796ccb6be607865`, CUDA `sm_121`).
- **Staged checkpoint on `spark-b`** (job `f9c-stage`):
  - `prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3b35a0a630cece372c2127528e0994386`:
    - `Ternary-Bonsai-2-27B-PQ2_0.gguf` (7,206,168,928 bytes, `sha256:3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1`, `arch=qwen35`, 64 layers, 851 tensors: 402 type-142 `kPq2_0` + 96 `BF16` + 353 `F32`; `prism.hadamard.version=1`, `block_size=1024`, `transform=normalized-sylvester-walsh-hadamard`, `axis=input-last-dimension`, `sign_mode=explicit`, `sign_widths=[5120, 6144, 17408]`, 28,672 explicit `+/-1` signs, 401 folded matmul weights, 1 inverse lookup weight `token_embd.weight`, `gdn_v_grouped=true`).
    - `Ternary-Bonsai-2-27B-PTQ1_0.gguf` (`sha256:53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3`, tensor type 143 `PTQ1_0`): carries the same `prism.hadamard.*` metadata and remains explicitly refused at `ReadGguf` (`Rule::kUnsupported`), covered by `LegacyBonsaiQualificationModelsTest.RotatedHadamardBonsaiFixtures`.
- **Imported artifact in `spark-b:~/.local/share/llmp/m35-f9c/store`** (job `f9c-import`, `spark-native` build `f9c-build2`):
  - `Ternary-Bonsai-2-27B-PQ2_0`: `522f4cd3510642230302d6133efe397ad870b0903222280014fde1a7ac04ea9f`
    - `spec.json`: `sha256:1c679482a77b7d28ae5c9c652a80b441c7fc2194e7f1ec993d4533f28216f5fd` (95,081 bytes, includes packed hex `hadamard.signs`)
    - `index.json`: `sha256:b9e04fea501df481af0937d86a3dc41e116ff5ae7fe0f7aec53ab318a6402584`
    - `data/00000.safetensors`: `sha256:b2bea1b7ad66cd195eb1a2c63d05cfef6f877916c74d26f61e37125a5fec4a94` (4,210,860,032 bytes)
    - `data/00001.safetensors`: `sha256:5727e2ab0bd323e692e802e839ba39484bc673513f2750287dd983a039b0f18c` (2,984,472,576 bytes)
    - `meta/Ternary-Bonsai-2-27B-PQ2_0.kv.gguf`: `sha256:82a1b52834187ed0b5ecd765ac50664926580f9d2e39b921a15cdee5dc744aca`
- **Corpus and prompts:**
  - `m3-reference-corpus.txt`: `sha256:55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb`
  - `ids.i32` (12,000 IDs): `sha256:a6230fa640954902a5c6f0b950c4067d2f0a8dc4da9afd560f88ad987f8e1d0b`
  - `prompts-short.json` (1,024 IDs / 1,023 targets): `sha256:16e80444c249414ee25dd4a4d52a4ae06b482f2c3f67e54762334c95bcfac626`
  - `prompts-depth.json` (9,216 IDs / 9,215 targets): `sha256:400abd8260ba6641245a81a79a9b7f61ce1c5294d959c47d51a557bfb2315c17`
- **Locked bounds SHA-256 (verified before native runs in `f9c-native-qgate`):**
  - `bounds-short-bonsai2_pq2.json`: `sha256:a886610dc4e37b38d67c995b40e46bd04515d04a2fc5aadc1345b1c37f2f7db5`
  - `bounds-depth-bonsai2_pq2.json`: `sha256:b746d1ae2bbe56e5b90a9593c16f9df50d2e1b0446bc7b19344734a38774c31a`
- **Native runtime binary:** `build/spark-native/src/runtime/llmp-runtime` (`sha256:139a2b95f77069cd96aedd29715436266936dfbfc3406b0d3b6506bd4271cb6e`).

## 2. Quality Gate (`spark-b`, jobs `f9c-ref2` and `f9c-native-qgate`)

Reference dumps: PrismML `llama.cpp` (`llmp-prism-cuda-reference:20261122`) at five geometries (`512`, `b8`, `b64`, `b2048` with flash attention on; `faoff` at 512 with flash attention off). Over the 20 ordered self-variance pairs, PrismML's worst pair had:
- Short (1,023 targets): `0` hard mismatches, `0.01129` mean |dNLL|, `0.1484%` |PPL change| -> locked bounds `<= 0.015` / `<= 1` / `<= 2.0%`.
- Depth (9,215 targets): `1` hard mismatch, `0.01259` mean |dNLL|, `0.0364%` |PPL change| -> locked bounds `<= 0.016` / `<= 3` / `<= 2.0%`.

Native dumps: `llmp-runtime` (512-row chunks, F16 K/V, one slot, context 10,240):
- `native-short.jsonl`: `sha256:d489a4e290344a8990df27feba8f68d5ccbd8ac511983a18f03e0f64c899bff4`
- `native-depth.jsonl`: `sha256:6245aaae239e57aafbbc640dd9242982a33fa42ebffb725862e26c3fd62947db`

| Phase | Bound (mean \|dNLL\| / hard / \|PPL%\|) | vs-512 | vs-b8 | vs-b64 | vs-b2048 | vs-faoff | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Short (1,023) | `<= 0.015` / `<= 1` / `<= 2.0%` | `0.00759` / `0` / `-0.0695%` | `0.00799` / `0` / `-0.0437%` | `0.00762` / `0` / `+0.0366%` | `0.00793` / `0` / `+0.0787%` | `0.00755` / `0` / `-0.0347%` | **5/5 PASS** |
| Depth (9,215) | `<= 0.016` / `<= 3` / `<= 2.0%` | `0.00888` / `0` / `-0.0358%` | `0.00898` / `0` / `-0.0032%` | `0.00871` / `0` / `+0.0006%` | `0.00890` / `0` / `-0.0344%` | `0.00893` / `1` / `-0.0218%` | **5/5 PASS** |

### C4 Contamination (4 slots, 4,096 context, `f9c-native-qgate`)

- `same_prompt_identical`: `true` (`[true, true, true, true]`)
- `order` (order-swapped prompts 0..3): all 4 `identical: true`
- `teacher_forced_solo_vs_batched` (prompts 0..3): `mean_abs_nll_diff = 0.0`, `max_abs_nll_diff = 0.0`, `identical = true` on all 4 prompts.

## 3. Checks Run

- **Workstation (`cpu` preset):**
  - `ir_test` (including `IrTest.FwhtHasAStrictTypedContract`) — PASS.
  - `reference_exec_test` (55/55, including `ExecTest.FwhtMatchesExactNormalizedSylvesterWithPreAndPostSigns`) — PASS.
  - `spec_test` + `mapping_test` (55/55) — PASS.
  - `import_normalize_test` + `gguf_metadata_test` (82/82) — PASS.
  - `step_transaction_test` (19/19) — PASS.
  - `legacy_bonsai_qualification_test` (6/6, including `SyntheticRotatedHadamardGuardRefusals` and `RotatedHadamardBonsaiFixtures`) — PASS.
- **Workstation (`native` preset, RTX 3080 Ti `sm_86`, under `hostlock shared`):**
  - `fwht_gpu_test` (2/2: `MatchesExactSylvesterAcrossBlockSizesAndSignModes` across `block_size` 1..8192 & all sign modes; `Bonsai2WidthsInvolutionAndF16Input` across 5120/6144/17408 + F16 3D) — PASS.
- **`spark-b` (GB10 `sm_121`):**
  - `f9c-stage` (`--shared`): staged `Ternary-Bonsai-2-27B-PQ2_0.gguf` + archive manifest — PASS (`rc 0`).
  - `f9c-build2` (`--shared`): built `llmp`, `llmp-runtime`, `fwht_gpu_test`, `legacy_bonsai_qualification_test` (`spark-native`) — PASS (`rc 0`).
  - `f9c-ref2` (`--gpu-functional --mem 24G`): 10 PrismML `llama.cpp` reference dumps + 20-pair self-variance + locked bounds — PASS (`rc 0`).
  - `f9c-import` (`--shared`): `llmp import Ternary-Bonsai-2-27B-PQ2_0.gguf` -> `522f4cd3…ea9f` — PASS (`rc 0`).
  - `f9c-native-qgate` (`--gpu-functional --mem 24G`): `fwht_gpu_test` (2/2 PASS), `legacy_bonsai_qualification_test` (6/6 PASS), native Q-gate `short` (5/5 PASS), `depth` (5/5 PASS), C4 contamination (PASS, 0.0 diff) — PASS (`rc 0`).
- **Workstation static checks:** `python3 tools/llmp_headers.py` (0 problems), `python3 tools/llmp_boundaries.py` (933 files, 0 problems), `git diff --check` (clean) — PASS.
