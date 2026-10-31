<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Legacy LongRoPE, Parallel Attention+FFN, and Centered LayerNorm Report

- **Prospective Protocol:** `/tmp/protocol-m35-legacy-longrope-parallel-layernorm.md`
- **Protocol SHA-256:** `b3869352c44495433679faf24072d4580ed57f66ab89b2d8a47e4afd9d0b69c8`
- **Target Worktree:** `/home/pmeenan/src/llmp-u7a-hc-post`
- **Remote Host:** `spark-b` (NVIDIA DGX Spark, GB10, aarch64)

## 1. Summary of Changes

This spike completes the remaining legacy text-decoder capabilities across llmpalooza's shared component library and declarative mappings:

1. **Centered LayerNorm (`norm = "rms" | "layer"`):**
   - Added `kNormKinds{"rms", "layer"}` and `kNormKind` `ParamSpec` in `src/components/defs.h`.
   - Added reference implementation `LayerRows(std::span<double> x, std::size_t n, double eps, std::span<const float> w)` computing $(x - \mu) / \sqrt{\text{Var}(x) + \epsilon} \cdot w$.
   - Updated `norm.rms` (`src/components/blocks.cc`) to emit `b.LayerNorm` and call `LayerRows` when `norm == "layer"`.
   - Updated `EmitHeadNorm` and `EmitHeadNormRope` in `src/components/attention_core.{h,cc}` with `bool layer_norm = false` parameter.
   - Updated `attention.dense` and `attention.borrowed` (`src/components/attention.cc`) to support `norm == "layer"` for input normalization, `qk_norm`, and `post_norm`.
   - Updated `ffn.glu` (`src/components/ffn.cc`) to support `norm == "layer"` on its input normalization.

2. **Parallel Attention + FFN (`parallel = true`) & Fused Gate-Up (`gated = false`):**
   - In `attention.dense`: added `Flag("parallel")`. Requires `placement == "pre"`. In `Emit`, produces `out.carry = f.carry_needed ? narrowed(normalized) : ir::TensorId{}` and sets `out.stream = b.Add(projected, narrowed(x))`. In `Reference`, records `io.carry = normalized`.
   - In `ffn.glu`: added `Flag("parallel")`. Requires `placement == "pre"`. Omits `Role(kNorm, {w})` from `Shapes`. Reads `f.carry` in `Emit` and `io.carry` in `Reference`. Returns `b.Add(down, f.stream)`.
   - In `ffn.glu`: added `ParamSpec{.name = "gated", ...}`. When `!gated`, omits `Role(kGate, {w, h})` from `Shapes` and requires `Role(kUp, {w, 2 * h})`.
   - In `moe::EmitGlu` and `moe::GluReference` (`src/components/moe.cc`), splits `MatMul(up, h)` into gate `[0, hidden)` and up `[hidden, 2 * hidden)` components before `b.Glu`.

3. **LongRoPE, Fused QKV & NoPE (`rope_dims = 0`):**
   - Allowed `rope_dims` least=0 in `attention.dense`. When `rope_dims == 0`, skips `b.Rope` in `EmitHeadNormRope` and `RotateHeads` in `Reference`.
   - Added `Flag("longrope")`, `attn_factor`, and roles `kRopeFreqsShort` (`"rope_freqs_short"`) and `kRopeFreqsLong` (`"rope_freqs_long"`). When `longrope` is active, selects the long factor table when `context > yarn_context` and short factor table otherwise. Sets `attn_factor` from metadata or formula $\sqrt{1 + \ln(\text{factor}) / \ln(\text{yarn\_context})}$.
   - Added `Flag("qkv_fused")` and role `kQkv` (`"qkv"`), slicing `q`, `k`, and `v` from a single fused projection `b.MatMul(w(kQkv), normalized)`.
   - Added optional `scale` parameter to `head.linear` (`src/components/blocks.cc`), scaling logits when `scale != 1.0F`.

4. **Declarative Architecture Mappings (`src/spec/mappings/dense.{h,cc}` & `src/spec/mapping.cc`):**
   - Implemented `Phi3Mapping()` (`phi3`): GGUF container, fused QKV, LongRoPE factor selection, fused gate-up SwiGLU.
   - Implemented `CommandRMapping()` (`command-r`): GGUF container, parallel attention + FFN, centered LayerNorm, QK norm, logit scale.
   - Implemented `Cohere2Mapping()` (`cohere2`): GGUF container, `sssg` layer schedule (3 sliding-window RoPE layers followed by 1 global causal NoPE layer), parallel attention + FFN, centered LayerNorm.
   - Registered all three in `spec::Mappings()`.

## 2. Verification

### Native (x86_64 Linux Workstation)
- Built `components_test` and `spec_test` under `hostlock shared`.
- Executed component tests:
  - `ComponentsTest.CenteredLayerNormMatchesReferenceAcrossComponents`: PASSED
  - `ComponentsTest.ParallelAttentionAndFfnMatchReference`: PASSED
  - `ComponentsTest.LongRopeAndFusedQkvAndNoPeMatchReference`: PASSED
  - `ComponentsTest.LinearHeadScaleMatchesReference`: PASSED
  - `ComponentsTest.EveryCatalogComponentHasAReferenceAndIsTested`: PASSED
- Executed mapping tests:
  - `MappingTest.SynthesizeAndBuildStepForPhi3CommandRAndCohere2`: PASSED
  - `MappingTest.CompiledMappingsAreValid`: PASSED
- Header audits and boundaries check:
  - `python3 tools/llmp_headers.py`: PASSED (0 problems)
  - `python3 tools/llmp_boundaries.py`: PASSED (761 files, 0 problems)
  - `git diff --check`: PASSED (clean)

### Remote (`spark-b`, GB10 aarch64)
- Synced worktree via `rsync -rlpc --delete --exclude=/.git --exclude=/build --exclude=/.env /home/pmeenan/src/llmp-u7a-hc-post/ spark-b:~/llmp/`.
- Built target binaries with `spark-job start --shared --name m35-spike29-build -- ./tools/build test spark-native --target components_test spec_test`.
- Executed tests on `spark-b`:
  - `./build/spark-native/tests/unit/components_test --gtest_filter="ComponentsTest.*LayerNorm*:ComponentsTest.*Parallel*:ComponentsTest.*LongRope*:ComponentsTest.*LinearHeadScale*"`: 5/5 PASSED (24 ms)
  - `./build/spark-native/tests/unit/spec_test --gtest_filter="MappingTest.*Phi3*"`: 1/1 PASSED (1 ms)
  - `./build/spark-native/tests/unit/spec_test --gtest_filter="MappingTest.CompiledMappingsAreValid"`: 1/1 PASSED (2 ms)
- Confirmed `spark-b` compute status free (`~/.local/bin/spark-job busy`: 0 GPU processes, 0 jobs running).
