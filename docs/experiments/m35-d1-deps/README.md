<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D1: CUTLASS, ds4 and Humming to latest (2026-11-07)

Product dependencies track their latest releases and gate on quality
(D-121 paragraph, owner 2026-11-07). D1 moves three source-lock components:

| Component | From | To |
| --- | --- | --- |
| `cutlass` | v4.7.1 `cb424739` | v4.8.1 `2c85f497` (latest release, 2026-10-21) |
| `ds4` | batched-serving `76d51ef8` | batched-serving head `1be6f1f2` (no release tag holds either) |
| `humming` (`use: test`) | `5b500b40` | `3f2fa223`, main's head, v0.1.19 plus 6 |

Bounds and rules were written before any run in [prereg.json](prereg.json)
(SHA-256 `7e4fd25a…`, printed first by every governed job).

## Sources

- **Archives.** Each was downloaded from codeload.github.com and github.com
  with identical SHA-256 and size. Every kept file's Git blob id equals the
  commit's tree entry. CUTLASS's `include/` also equals the v4.8.1 tag
  archive's (`diff -r`).
- **Licenses.** Every LICENSE file is byte-identical to the old pin's. All
  838 kept CUTLASS headers carry BSD-3-Clause SPDX lines and only NVIDIA's
  copyright.
- **CUTLASS.** The kept tree adds 13 SM107 headers and changes 78 others.
  - No SM120 dense or ptr-array block-scaled collective or kernel changed.
    `sm120_blockscaled_sparse_mma_tma.hpp` did, but that is a sparse path
    llmpalooza does not use.
  - `sm1xx_blockscaled_layout.hpp` is unchanged. It holds the scale layout
    that `moe_cutlass.h`'s `SfOffset` and the importer write by hand.
  - `llmp_ops.cc`'s `static_assert` now names 4.8.1.
  - Each CUTLASS unit includes 514 of the 839 kept headers (ninja's
    recorded dependencies on spark).
- **ds4.** All 16 kept files are byte-identical, so the unpatched tree
  digest is unchanged.
  - `ds4_cuda.cu` (not kept) is 469 lines longer. Every extracted range
    occurs byte for byte at its new lines: 8339–8342 is now 8440–8443, and
    the others moved 105 lines.
  - Patches 0001 and 0002, the two derived headers and their JSON
    provenance changed only their pin, hash and line numbers.
- **Humming.** The kept tree has the same 63 headers, 8 of them changed.
  Patch 0001 applies unchanged.

## Gates (all on `spark`, D1 tree vs main `0bcb0c7a`)

| Gate | Job | Result |
| --- | --- | --- |
| `sources.*`, ext validation and lowering (CPU) | `d1-cpu` | 205/205 passed |
| Qwen3.8 MoE/ops/fast/fused (CUTLASS NVFP4 and MXFP8 GEMMs vs the CPU reference and MMQ), DeepSeek stages/fast, GGML ext ops (ds4 D2R, HCA, output-A) (`gpu`) | `d1-gpu` | 190/190 passed, none skipped |
| Humming screen, `--verify-only` against the harness's CPU FP32 reference | `d1-gpu` | 4/4 cases PASS (max abs error 0, cosine 1.00000) |
| Qwen3.8 and DeepSeek V4 model tests (`models`), including `Dsv4EngineTarget.FixedPromptHeadAndGreedyTokensMatchTheReferences` (llama.cpp v0.6.0) and the frozen-heads screens | `d1-models` | 35/35 passed |
| `speed_gate.py quality`, fixed passage NLL against the real text | `d1-quality` | qwen38 2.80310 nats on both arms, deepseek 2.78305 on both; scores and replies bit-identical |
| `speed_gate.py` qwen38, 2 ABBA blocks (tier 1, +0.5% a metric) | `d1-speed` | passes: every mean ≤ +0.22% (below) |

Runtimes: old `8376bf18…`, new `4905cd5b…`. That is the final code. Later
edits touched only documentation.

**Speed** (qwen38: native NVFP4 experts on the CUTLASS grouped GEMM, MXFP8
linears on the CUTLASS GEMM, MTP drafter). Two-block mean slowdown, where
positive means slower:

| Cell | Prefill | Decode | Wall |
| --- | --- | --- | --- |
| C1 | −0.20% | −0.64% | −0.40% |
| C2 | +0.22% | −0.13% | +0.21% |
| C4 | +0.20% | +0.06% | −0.03% |

Peak memory moved by −0.008 GiB. The tool reports INCOMPLETE because that
is its 1% verdict at two blocks. Tier 1 passed, so no further blocks were
run.

**Humming, full screen.** Same harness, same sweep as 2026-10-21:

- Case 1 (NVFP4 grouped GEMM) is +6.0% to +6.1% against llmpalooza's
  CUTLASS kernel. The CUTLASS baseline itself now runs 4238 / 4327 /
  4636 µs at batch 128 / 512 / 2048, against 4251 / 4363 / 4674 µs at 4.7.1
  on 2026-10-21. That earlier run was another day, so this comparison is
  informational.
- Every other case still loses by 56% to 30,000%.
- The 10% integration rule still rejects Humming. It stays `use: test`.
