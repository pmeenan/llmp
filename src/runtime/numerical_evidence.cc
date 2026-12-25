// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/numerical_evidence.h"

#include <algorithm>
#include <array>
#include <string_view>

namespace llmp::runtime {
namespace {
using format::Encoding;
using ir::NumericalChange;
constexpr std::array kI16Weights{Encoding::kQ8_0};
constexpr std::array kI16Rows{std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
                              std::uint64_t{4}, std::uint64_t{8}};
constexpr std::array kAdditionalI16Rows{std::uint64_t{5}, std::uint64_t{6}, std::uint64_t{7}};
constexpr std::array kFurtherI16Rows{std::uint64_t{9},  std::uint64_t{10}, std::uint64_t{11},
                                     std::uint64_t{12}, std::uint64_t{13}, std::uint64_t{14},
                                     std::uint64_t{15}, std::uint64_t{16}};
constexpr std::array kF32{Encoding::kF32};
constexpr std::array kNarrowFloats{Encoding::kF16, Encoding::kBF16};
constexpr std::array kF16{Encoding::kF16};
constexpr std::array kBf16{Encoding::kBF16};
constexpr std::array kMxfp8{Encoding::kMxfp8};
constexpr std::array kPrepared{Encoding::kNvfp4, Encoding::kMxfp8};
constexpr std::array kNvfp4{Encoding::kNvfp4};
constexpr std::array kAffine{Encoding::kAffine};
// Encodings with executed down-result accuracy evidence in gguf-moe-bf16-down-qgate.md.
constexpr std::array kGgufMoeBf16Down{Encoding::kQ4_K, Encoding::kQ6_K, Encoding::kIQ4_NL};
// Encodings with executed down-result accuracy evidence in qwen4-bf16-moe-down-qgate.md.
constexpr std::array kQwen4Bf16MoeDown{Encoding::kFp8Scaled, Encoding::kQ8_0, Encoding::kQ5_K};
constexpr std::array kFp8Scaled{Encoding::kFp8Scaled};
// Track 2 NVFP4 8K qualification: BF16 NVFP4 GDN qkv/gate into GdnChunkedKernel
// on sm_121 (docs/experiments/m35-perf-audit/track2-qwen35-4b-nvfp4-qualify.md).
constexpr std::string_view kTrack2Nvfp4QualifyReport =
    "docs/experiments/m35-perf-audit/track2-qwen35-4b-nvfp4-qualify.md";
constexpr std::string_view kTrack2Nvfp4QualifyDigest =
    "7e5cced8943432e914b02c186026fdd26616ae2b9a7fcf70ba08fddb251e1bf8";
// M3.7 EXL3 prefill + decode F16-intermediate GLU: trellis gate/up product
// results narrowed from F32 to F16 before F16-output GLU on sm_121
// (docs/experiments/m37-roofline/exl3-prefill-f16-glu-qgate.md, superseding
// decode-only docs/experiments/m35-perf-audit/track2-exl3-decode.md).
constexpr std::string_view kM37TrellisPrefillF16GluReport =
    "docs/experiments/m37-roofline/exl3-prefill-f16-glu-qgate.md";
constexpr std::string_view kM37TrellisPrefillF16GluDigest =
    "9311b3131b78d1ad907def0cc9f03fef97fe78353c030eeae60515bc604fe022";
// Q35-MLX-PF3: BF16 expert down outputs into MoeCombineKernel on sm_121
// (docs/experiments/m35-q35mlx3/README.md).
constexpr std::string_view kQ35Mlx3Report = "docs/experiments/m35-q35mlx3/README.md";
constexpr std::string_view kQ35Mlx3Digest =
    "1c0d140434877e04d5d3677f27e15e34533417e70f720286ddc3017ee9759450";
// W37C: BF16 GGUF INT8 MMA expert down outputs into MoeCombineKernel
// (docs/experiments/m37-roofline/gguf-moe-bf16-down-qgate.md).
constexpr std::string_view kGgufMoeBf16DownReport =
    "docs/experiments/m37-roofline/gguf-moe-bf16-down-qgate.md";
constexpr std::string_view kGgufMoeBf16DownDigest =
    "59dabf40fb8385641355f8bb9cb71380d199cbc1ccd130e8919e42e1ccac38c9";
// M3.8 W2-9 / W3-1: BF16 FP8-scaled, Q8_0, and Q5_K expert down outputs into MoeCombineKernel
// (docs/experiments/m38-roofline/qwen4-bf16-moe-down-qgate.md).
constexpr std::string_view kQwen4Bf16MoeDownReport =
    "docs/experiments/m38-roofline/qwen4-bf16-moe-down-qgate.md";
constexpr std::string_view kQwen4Bf16MoeDownDigest =
    "794c04dd4e642c772f721619627fde16c12f3bf9e6f152d95bfe073c8ef698e0";
// Pre-M4 A2: BF16 NVFP4 expert down outputs into MoeCombineKernel
// (docs/experiments/prem4-nemotron-a2/nvfp4-bf16-moe-down-qgate.md).
constexpr std::string_view kNvfp4Bf16MoeDownReport =
    "docs/experiments/prem4-nemotron-a2/nvfp4-bf16-moe-down-qgate.md";
constexpr std::string_view kNvfp4Bf16MoeDownDigest =
    "f14217fbc95a0f69b5da101f954468a54ac8c2c77a5717d3cb37898f899119e6";
// M3.10: Q4_0 dense Q8_1 vector-reduction decode (product.block32_q8, rows 1..8)
// (docs/experiments/m310-q40-vecq-qgate.md).
constexpr std::string_view kQ40VecQReport = "docs/experiments/m310-q40-vecq-qgate.md";
constexpr std::string_view kQ40VecQDigest =
    "985a8546ef0bce72671197babac00ab582d96763786ce71970588461f72ea2cd";
// Wave 16: Q4_1 dense Q8_1 vector-reduction decode (product.block32_q8, rows 1..8)
// (docs/experiments/w16-q41-vecq-qgate.md).
constexpr std::string_view kQ41VecQReport = "docs/experiments/w16-q41-vecq-qgate.md";
constexpr std::string_view kQ41VecQDigest =
    "be84a2d4c11ff41d3cb6550fdc4304c885f71648cb18584971a381104afcc126";
// F12-MLX-SPEED: 4-bit bias-mode BF16 MLX affine prefill BF16 intermediates
// (GDN qkv/gate, FFN gate/up) and single-part BF16 vector decode on sm_121
// (docs/experiments/m35-f12-mlx/README.md).
constexpr std::string_view kF12MlxReport = "docs/experiments/m35-f12-mlx/README.md";
constexpr std::string_view kF12MlxDigest =
    "4bccc0dbc785350cef086ac4e9f3556408d57e901cdcdb051dd84a781003cf3a";
// Q27-NV4-BF16: BF16 NVFP4 gate/up into GluQuantizeBf16 and BF16 FP8 GDN
// qkv/gate into GdnChunkedKernel on sm_121 (docs/experiments/m35-q27-nv4-bf16/README.md).
constexpr std::string_view kQ27Nv4Bf16Report = "docs/experiments/m35-q27-nv4-bf16/README.md";
constexpr std::string_view kQ27Nv4Bf16Digest =
    "a6ce236e72d53f95602135bff1a867864006a19dc64ab42e049c710f87ee9851";
// Track 2J FP8 prefill: BF16 FP8 gate/up into fp8::GluQuantizeBf16 and BF16
// GDN output into fp8::QuantizeBf16 on sm_121
// (docs/experiments/m35-perf-audit/track2j-fp8-prefill.md).
constexpr std::string_view kTrack2jFp8PrefillReport =
    "docs/experiments/m35-perf-audit/track2j-fp8-prefill.md";
constexpr std::string_view kTrack2jFp8PrefillDigest =
    "fc8258c30145b06cd6849be72dc6ee9e3747961fb75a2caff875c4442d31e15f";
// F9d-BF16-PREFILL: BF16 dense gate/up outputs into GeGluBf16/SwiGluBf16 on sm_121
// (docs/experiments/m35-f9d/README.md).
constexpr std::string_view kF9dBf16PrefillReport = "docs/experiments/m35-f9d/README.md";
constexpr std::string_view kF9dBf16PrefillDigest =
    "3cbb50984d09d33fb317dbeeda3ead4875ffaf9e4400ff7b2aa6f63aff2c5565";
// INK-8: CUTLASS SM120 block-scaled MXFP8 W8A8 grouped GEMM for routed experts
// (docs/experiments/m35-ink8/README.md).
constexpr std::string_view kInk8Report = "docs/experiments/m35-ink8/README.md";
constexpr std::string_view kInk8Digest =
    "fdb85a18a8ef8dc550e88c25e32b84e7ab0dc1eaeae937b2ef3b634d00dfe9c0";
// W31A: BF16 internal HC residual carry between HcPrep / MoeCombineHcPrep /
// MoeCombineHc / HcCombine on sm_121
// (docs/experiments/m37-roofline/hc-bf16-residual-qgate.md).
constexpr std::string_view kHcBf16ResidualReport =
    "docs/experiments/m37-roofline/hc-bf16-residual-qgate.md";
constexpr std::string_view kHcBf16ResidualDigest =
    "30867b91a0031b6eaab263e460ad81c834a354292754f593a3fc87c883d5620a";
// Wave 4B: BF16 SwiGLU intermediates (silu(gate) * up -> BF16) at rows <= 32
// for DFlash2 / multi-row BF16 FFN on sm_121
// (docs/experiments/glm53-w4b-bf16-swiglu-qgate.md).
constexpr std::string_view kW4bBf16SwiGluReport = "docs/experiments/glm53-w4b-bf16-swiglu-qgate.md";
constexpr std::string_view kW4bBf16SwiGluDigest =
    "dc3e84f26593deb9b3b693247d239dd2b244112ad6f074dab712fe80f1434295";
// Wave 7.5: trellis dense MXFP8 (ReconMxfp8 + CUTLASS SM120) and PromptMoE FP8 E4M3
// m16n8k32 prefill on sm_121 (docs/experiments/glm53-w75-exl3-fp8-prefill-qgate.md).
constexpr std::string_view kW75TrellisFp8PrefillReport =
    "docs/experiments/glm53-w75-exl3-fp8-prefill-qgate.md";
constexpr std::string_view kW75TrellisFp8PrefillDigest =
    "4c7ed7b8a33ca2064937d50722dc59e8eadb31f3a7ac7a370487dff7023fba0f";
// Exact widening of the same fn values preserves the W10 carry arithmetic.
constexpr std::string_view kSinkhornStorageReport = "docs/experiments/w7d2-sinkhorn-storage.md";
constexpr std::string_view kSinkhornStorageDigest =
    "45ed290c6dc23c51030cebd29760db842ecb768adf86884d678ad2705a47032d";
// Wave 10: Sinkhorn HC BF16 residual carry (hc.sinkhorn_bf16_residual_carry) and
// F16 MoE router TF32 prefill (product.tf32, [4096, 288]) on sm_121
// (docs/experiments/glm53-w10-bf16-corridor-tf32-router-qgate.md).
constexpr std::string_view kW10Bf16CorridorTf32RouterReport =
    "docs/experiments/glm53-w10-bf16-corridor-tf32-router-qgate.md";
constexpr std::string_view kW10Bf16CorridorTf32RouterDigest =
    "4b994eb9999abac2bb510e388d8435c1ecaf208ea6959db8d81275f766ffed13";
// The accepted reports' SHA-256 digests (each report's identity in a plan's
// attributed evidence).
constexpr std::string_view kNativeNumericalEvidence =
    "114d79515017285c44735f85c40795b2444d7c7694064e7f6f1ac8103b21b29a";
constexpr std::string_view kFinalNumericalEvidence =
    "62bcea419709532e745efe404cbe1f938ec869d1657cad0797ce42266b51f07d";
constexpr std::string_view kImageNumericalEvidence =
    "9999175c760fd4a25601978f592daa63dae329ce5efadeae50dc1b3c26a65d6a";
// The accepted qwen38-gguf source checkpoint's stored matrix inventory.
// Its layer 2 gate/up experts are IQ3_S, while the other 47 are IQ2_S;
// the report's tuning examples do not enumerate this one mixed layer.
// Artifact f60d801a's index SHA-256 is
// 40803567725558418f1993e1c50948870d92ea7022fea40151846334fbd03d70.
// Its manifest pins the same three source shards as the report. Keep the
// IQ3_S evidence in selected products, not unrelated dense products.
// v0.9.0 dense Q8_0 activation requantization fails the existing Gemma26
// and E4B quality gates. Prior dense grants do not qualify that arithmetic;
// selected-expert evidence and every routed grant remain unchanged.
constexpr std::array kQwenBlock{Encoding::kQ6_K, Encoding::kIQ2_S, Encoding::kIQ4_NL};
constexpr std::array kQwenExpert{Encoding::kQ6_K, Encoding::kQ8_0, Encoding::kIQ2_S,
                                 Encoding::kIQ4_NL, Encoding::kIQ3_S};
constexpr std::array kVectorRows{std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
                                 std::uint64_t{4}};
// Explicit inventory from accepted final artifact
// 698b1cd8696f75355d8a130b71369099c2c5d1d241932330565d33480cbc0bfd:
// index.json sha256 4f84772b3cfa5912e6a5ece00f438b9b8ac330679dd848a1896810f7d48a8e80,
// spec.json sha256 ddaaa1d38bd6a501b9ef891bc0f639a70f41b19ff85a85674be5d77470e7a8e8.
// Dense and selected-expert role inventories are deliberately separate.
constexpr std::array kFinalProduct{Encoding::kQ4_K, Encoding::kQ5_K, Encoding::kQ6_K};
constexpr std::array kQ40Product{Encoding::kQ4_0};
constexpr std::array kQ41Product{Encoding::kQ4_1};
constexpr std::array kFinalExpert{Encoding::kIQ2_XS, Encoding::kIQ3_XXS, Encoding::kMxfp4};
constexpr std::array kFinalExpertRows{
    std::uint64_t{1},  std::uint64_t{2},  std::uint64_t{3},  std::uint64_t{4},
    std::uint64_t{5},  std::uint64_t{6},  std::uint64_t{7},  std::uint64_t{8},
    std::uint64_t{9},  std::uint64_t{10}, std::uint64_t{11}, std::uint64_t{12},
    std::uint64_t{13}, std::uint64_t{14}, std::uint64_t{15}, std::uint64_t{16}};
constexpr std::array kWideQ6KHead{Encoding::kQ6_K};
constexpr std::array kWideQ6KHeadRows{std::uint64_t{9},  std::uint64_t{10}, std::uint64_t{11},
                                      std::uint64_t{12}, std::uint64_t{13}, std::uint64_t{14},
                                      std::uint64_t{15}, std::uint64_t{16}};
constexpr std::array kFinalRows{std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
                                std::uint64_t{4}, std::uint64_t{5}, std::uint64_t{6},
                                std::uint64_t{7}, std::uint64_t{8}};
constexpr std::string_view kFinalReport = "docs/experiments/m36-final/README.md";
// XM7: the routed (selected-expert) products of the K-quant block types the
// served MoE GGUFs store (Mistral Small 4 UD-Q4_K_XL gate_up Q4_K and down
// Q5_K, MXFP4_MOE down Q5_K, Ornith-1.5-35B-A3B Q4_K_M gate/up/down Q4_K),
// measured at 1 to 8 rows (granted at 2 to 8, below) against llama.cpp on the
// same GGUF within its own spread. Not dense products, not other types. Speed
// decides where the preparation runs: Gemma 4 26B's Q4_K gate_up keeps GGML's
// MMVQ by a measured routed rank cell (kernels/ggml/measured_ranks.h).
constexpr std::array kXm7Expert{Encoding::kQ4_K, Encoding::kQ5_K, Encoding::kQ5_1};
// Rows 2 to 16: at one row the measured A/B (Mistral Small 4 C1 0.999x)
// is no win over GGML MMVQ, so a speed-only feature does not take it
// (AGENTS.md rule 11); row 1 stays on ggml.mul_mat_id.mmvq. Rows 9..16 and
// Q5_1 unlock P=4 warp-rows expert deduplication at C4 verify (rows = 16).
constexpr std::array kXm7Rows{
    std::uint64_t{2},  std::uint64_t{3},  std::uint64_t{4},  std::uint64_t{5},  std::uint64_t{6},
    std::uint64_t{7},  std::uint64_t{8},  std::uint64_t{9},  std::uint64_t{10}, std::uint64_t{11},
    std::uint64_t{12}, std::uint64_t{13}, std::uint64_t{14}, std::uint64_t{15}, std::uint64_t{16}};
constexpr std::string_view kXm7Report =
    "docs/experiments/m35-xm7/selected-q8-quality-evidence.json";
constexpr std::string_view kXm7Digest =
    "5ca5f16f4ad6d1339a6602a186ef958beebee64c916c724877a66b030c8f0ce4";
// Report provenance includes 1024x1024 / 25 text rows at width4096.
// Geometry is not a selection condition (D-123); transfer of these component
// arithmetic contracts is subject to U4's additional controls and image run.
constexpr std::string_view kImageReport = "docs/experiments/m36-runtime-fusion/README.md";
constexpr std::string_view kNativeReport =
    "docs/experiments/m36-numerical-audit/qwen-modelopt-v1.md";
constexpr std::string_view kVectorReport = "docs/experiments/qwen38-gguf/README.md";
constexpr std::string_view kVectorDigest =
    "8b9e1298f0e1759cfae0c3f1c792fe79052a1af02c9b9d4e93e9aca137512041";
// Each record's component/role scope (D3a-h). A declared site joins a record
// only where the record lists its component kind and role, so a semantic's
// evidence never transfers to a component or role the record does not name.
using Roles = std::span<const std::string_view>;
using Scope = NumericalEvidenceScope;
// The three I16 reports' `roles` objects, verbatim (their GDN and HC.mix
// conditions stay in the components' site declarations): no attention.mqa,
// attention.qsa or embedding.inject role.
constexpr std::array<std::string_view, 4> kQkvo{"q", "k", "v", "output"};
constexpr std::array<std::string_view, 3> kGlu{"gate", "up", "down"};
constexpr std::array<std::string_view, 1> kHeadWeight{"weight"};
constexpr std::array<std::string_view, 2> kGdnI16{"qkv", "gate"};
constexpr std::array<std::string_view, 2> kHcSigmoid{"down", "up"};
constexpr std::array<std::string_view, 2> kPle{"key", "value"};
constexpr std::array kI16Scope{Scope{"attention.dense", Roles(kQkvo)},
                               Scope{"attention.borrowed", Roles(kQkvo)},
                               Scope{"ffn.glu", Roles(kGlu)},
                               Scope{"ffn.moe", Roles(kGlu)},
                               Scope{"head.linear", Roles(kHeadWeight)},
                               Scope{"attention.gdn", Roles(kGdnI16)},
                               Scope{"hc.mix", Roles(kHcSigmoid)},
                               Scope{"residual.ple", Roles(kPle)}};
// D3a-h's own report: the Q8_0 attention roles of DeepSeek V4 and DSpark
// (attention.mqa) and Qwen3.8 UD-Q3_K_XL (attention.qsa q/k/v/output),
// measured on the decode path against llama.cpp and, for the drafter, by its
// acceptance against the target's greedy tokens. DSpark's embedding.inject fc
// failed its measure and is not listed.
// Not the compressor's comp_kv/comp_gate: with them, DeepSeek + DSpark's draft
// acceptance fell outside its bound (dspark-wide); without them it passed.
constexpr std::array<std::string_view, 8> kMqaI16{"q_a",   "q_b",   "kv",     "out_a",
                                                  "out_b", "idx_q", "idx_kv", "idx_gate"};
constexpr std::array kAttentionI16Scope{Scope{"attention.mqa", Roles(kMqaI16)},
                                        Scope{"attention.qsa", Roles(kQkvo)}};
// D3a-h's remainder: DSpark's injection projection, measured by the drafter's
// acceptance on target tokens held fixed (the product runs in the target's
// steps under the drafter's own facts and writes only the drafter's ring).
constexpr std::array<std::string_view, 1> kInjectFc{"fc"};
constexpr std::array kInjectI16Scope{Scope{"embedding.inject", Roles(kInjectFc)}};
// Only the shape measured: DSpark's fc (three taps of DeepSeek V4 Flash's
// 4,096 into 4,096). Another drafter's embedding.inject fc (DFlash2's) shares
// the component and role but was never measured.
constexpr std::array kInjectI16Shapes{NumericalEvidenceShape{.k = 12288, .n = 4096}};
// G5: F32 products with TF32 multiplicands (cuBLAS CUBLAS_COMPUTE_32F_FAST_TF32),
// measured against the exact-F32 forward within its own chunk-to-chunk spread
// on Qwen3.8 Flash Next GGUF UD-IQ3_XXS (docs/experiments/m35-g5-tf32). Only
// those roles, at only the measured weight shapes: another model's router
// (gpt-oss's, where G1 found TF32 harmful) or another shape of these roles was
// never measured and gets nothing. DeepSeek V4 Flash's F32 products (router,
// HC fn, indexer weights projection) failed the same measure and stay exact.
constexpr std::array<std::string_view, 2> kTf32Gdn{"alpha", "beta"};
constexpr std::array<std::string_view, 1> kTf32Inject{"inject"};
constexpr std::array<std::string_view, 1> kTf32Router{"router"};
constexpr std::array kTf32Scope{Scope{"attention.gdn", Roles(kTf32Gdn)},
                                Scope{"hc.combine", Roles(kTf32Inject)},
                                Scope{"ffn.moe", Roles(kTf32Router)}};
constexpr std::array kTf32Shapes{
    NumericalEvidenceShape{.k = 2560, .n = 48},    // GDN alpha, beta
    NumericalEvidenceShape{.k = 10240, .n = 4},    // hc_attn_inject, hc_ffn_inject
    NumericalEvidenceShape{.k = 2560, .n = 512}};  // router
constexpr std::array<std::string_view, 1> kTf32SpatialWeight{"weight"};
constexpr std::array kTf32SpatialScope{Scope{"projection.spatial", Roles(kTf32SpatialWeight)}};
constexpr std::string_view kTrack2KokoroTf32Report =
    "docs/experiments/m35-perf-audit/kokoro-tf32-quality-evidence.json";
constexpr std::string_view kTrack2KokoroTf32Digest =
    "63136265d449ab429f11d8384d565dee22ab69592738f68965601e540ddf2054";
// Track 2 Gemma 4 dense GGUF prefill: F32 per-layer residual gate/projection
// products with TF32 multiplicands (cuBLAS CUBLAS_COMPUTE_32F_FAST_TF32) on
// sm_121, matching llama.cpp CUBLAS_TF32_TENSOR_OP_MATH default and verified
// against exact F32 on Gemma 4 E4B Q4_K_M, E2B Q8_0, and E4B Q8_0.
constexpr std::array<std::string_view, 2> kTf32PerLayer{"gate", "projection"};
constexpr std::array kTf32PerLayerScope{Scope{"residual.per_layer", Roles(kTf32PerLayer)}};
constexpr std::string_view kTrack2Gemma4PleTf32Report =
    "docs/experiments/m35-perf-audit/gemma4-ple-tf32-quality-evidence.json";
constexpr std::string_view kTrack2Gemma4PleTf32Digest =
    "bdbe9abf51d4bda7eb778354161c9bb086456a00987216cc618db435ac63b996";
// Every schedule's row is Dot<1>'s bits (D3a-g round 2), so the per-row
// arithmetic measured at one and four rows (and DSpark's draft/verify rows)
// is the arithmetic of each listed row.
constexpr std::array kAllI16Rows{
    std::uint64_t{1},  std::uint64_t{2},  std::uint64_t{3},  std::uint64_t{4},
    std::uint64_t{5},  std::uint64_t{6},  std::uint64_t{7},  std::uint64_t{8},
    std::uint64_t{9},  std::uint64_t{10}, std::uint64_t{11}, std::uint64_t{12},
    std::uint64_t{13}, std::uint64_t{14}, std::uint64_t{15}, std::uint64_t{16}};
// The pre-D3a-h reports (the native audit, the Qwen GGUF vector record, the
// final M3.6 record, the image record) predate component roles: each states an
// encoding/semantic domain, and U4 (D-126,
// docs/experiments/m35-component-numerics/README.md, "Contracts and existing
// evidence") accepted its transfer to every component declaring that semantic.
// These lists freeze that accepted set as it stood at main 61eb6874, role by
// role, so a site declared later needs its own scoped record.
constexpr std::array<std::string_view, 5> kDenseProducts{"q", "k", "v", "qkv", "output"};
constexpr std::array<std::string_view, 5> kGdnProducts{"qkv", "gate", "beta", "alpha", "output"};
constexpr std::array<std::string_view, 7> kQsaProducts{
    "q", "k", "v", "output", "indexer_qk", "indexer_q", "indexer_k"};
constexpr std::array<std::string_view, 11> kMqaProducts{"q_a",      "q_b",     "kv",        "out_a",
                                                        "out_b",    "comp_kv", "comp_gate", "idx_q",
                                                        "idx_proj", "idx_kv",  "idx_gate"};
constexpr std::array<std::string_view, 5> kMoeProducts{"gate", "up", "down", "router",
                                                       "shared_gate"};
constexpr std::array<std::string_view, 4> kHeadProducts{"weight", "projection", "markov_w1",
                                                        "markov_w2"};
constexpr std::array<std::string_view, 3> kHcProducts{"down", "up", "fn"};
constexpr std::array<std::string_view, 1> kHcInject{"inject"};
constexpr std::array<std::string_view, 4> kExperts{"gate_up_experts", "gate_experts", "up_experts",
                                                   "down_experts"};
constexpr std::array<std::string_view, 1> kDownExperts{"down_experts"};
constexpr std::array<std::string_view, 1> kHcNorm{"norm"};
constexpr std::array<std::string_view, 1> kHcFn{"fn"};
constexpr std::array kHcFnScope{Scope{"hc.mix", Roles(kHcFn)}};
constexpr std::array kTf32F16RouterScope{Scope{"ffn.moe", Roles(kTf32Router)}};
constexpr std::array kTf32F16RouterShapes{NumericalEvidenceShape{.k = 4096, .n = 288}};
// product.mxfp8_input: every component's product site.
constexpr std::array kProductScope{Scope{"attention.dense", Roles(kDenseProducts)},
                                   Scope{"attention.borrowed", Roles(kQkvo)},
                                   Scope{"attention.gdn", Roles(kGdnProducts)},
                                   Scope{"attention.qsa", Roles(kQsaProducts)},
                                   Scope{"attention.mqa", Roles(kMqaProducts)},
                                   Scope{"ffn.glu", Roles(kGlu)},
                                   Scope{"ffn.moe", Roles(kMoeProducts)},
                                   Scope{"head.linear", Roles(kHeadProducts)},
                                   Scope{"hc.mix", Roles(kHcProducts)},
                                   Scope{"hc.combine", Roles(kHcInject)}};
// product.block32_q8: the same and residual.ple (which has no MXFP8 site).
constexpr std::array kQ8ProductScope{Scope{"attention.dense", Roles(kDenseProducts)},
                                     Scope{"attention.borrowed", Roles(kQkvo)},
                                     Scope{"attention.gdn", Roles(kGdnProducts)},
                                     Scope{"attention.qsa", Roles(kQsaProducts)},
                                     Scope{"attention.mqa", Roles(kMqaProducts)},
                                     Scope{"ffn.glu", Roles(kGlu)},
                                     Scope{"ffn.moe", Roles(kMoeProducts)},
                                     Scope{"head.linear", Roles(kHeadProducts)},
                                     Scope{"hc.mix", Roles(kHcProducts)},
                                     Scope{"hc.combine", Roles(kHcInject)},
                                     Scope{"residual.ple", Roles(kPle)}};
constexpr std::array kHeadLinearScope{Scope{"head.linear", Roles(kHeadProducts)}};
constexpr std::array kSelectedScope{Scope{"ffn.moe", Roles(kExperts)}};
constexpr std::array<std::string_view, 2> kTrellisFp8KdaRoles{"qkv", "output"};
constexpr std::array<std::string_view, 5> kTrellisFp8MlaRoles{"q_a", "q_b", "kv_a", "output",
                                                              "idx_q"};
constexpr std::array kTrellisFp8DenseScope{Scope{"attention.kda", Roles(kTrellisFp8KdaRoles)},
                                           Scope{"attention.mla", Roles(kTrellisFp8MlaRoles)},
                                           Scope{"ffn.glu", Roles(kGlu)},
                                           Scope{"ffn.moe", Roles(kGlu)}};
constexpr std::array kNvfp4ExpertScope{Scope{"ffn.moe", Roles(kDownExperts)}};
constexpr std::array kHcNormScope{Scope{"hc.mix", Roles(kHcNorm)}};
constexpr std::array kGdnBf16Scope{Scope{"attention.gdn", Roles(kGdnI16)}};
constexpr std::array<std::string_view, 1> kGdnOutputRole{"output"};
constexpr std::array kGdnOutBf16Scope{Scope{"attention.gdn", Roles(kGdnOutputRole)}};
constexpr std::array<std::string_view, 2> kGluGateUp{"gate", "up"};
constexpr std::array kGluBf16Scope{Scope{"ffn.glu", Roles(kGluGateUp)}};
constexpr std::array kMoeGluBf16Scope{Scope{"ffn.moe", Roles(kGluGateUp)}};
constexpr std::array kBf16VectorInputScope{
    Scope{"attention.dense", Roles(kDenseProducts)}, Scope{"attention.gdn", Roles(kGdnProducts)},
    Scope{"ffn.glu", Roles(kGlu)}, Scope{"head.linear", Roles(kHeadWeight)}};
// Prepared qwen4_exp scopes for single-part BF16 affine vector decode. Kept
// separate from kBf16VectorInputScope (which belongs to kF12MlxReport on
// Qwen3.8-27B-MLX-4bit) so qwen3.8-flash-next-mlx receives no grant until its
// own GB10 D-126 quality gate report is recorded.
constexpr std::array<std::string_view, 4> kMoeMatrixProducts{"gate", "up", "down", "router"};
constexpr std::array kQwen4ExpBf16VectorInputScope{
    Scope{"attention.qsa", Roles(kQsaProducts)}, Scope{"ffn.moe", Roles(kMoeMatrixProducts)},
    Scope{"hc.mix", Roles(kHcProducts)}, Scope{"hc.combine", Roles(kHcInject)},
    Scope{"residual.ple", Roles(kPle)}};
constexpr std::array kQwen4ExpGdnSigmoidBf16VectorInputScope{
    Scope{"attention.gdn", Roles(kGdnProducts)}};
constexpr std::array kQwen4ExpSelectedBf16VectorInputScope{Scope{"ffn.moe", Roles(kExperts)}};
constexpr std::string_view kG4Nv26Pf2Report = "docs/experiments/m35-g4nv26/README.md";
constexpr std::string_view kG4Nv26Pf2Digest =
    "0c3d15c3e2997fb188460c41e90209e074eb72561f4819d6b0d7b3f6216e16dc";
constexpr std::array<std::string_view, 1> kProjection{"weight"};
constexpr std::array kImageProductScope{Scope{"attention.dense", Roles(kDenseProducts)},
                                        Scope{"ffn.glu", Roles(kGlu)},
                                        Scope{"projection.spatial", Roles(kProjection)}};
constexpr std::array kImageGluScope{Scope{"ffn.glu"}};
constexpr std::array kLlmBf16SwiGluScope{Scope{"ffn.glu"}};
constexpr std::array kImageAttentionScope{Scope{"attention.dense"}};
constexpr std::array kImageSpatialAttentionScope{Scope{"attention.spatial"}};
constexpr std::array kImageCarryScope{Scope{"norm.adaptive"}};
// IMG2-Flux: D128 bidirectional DiT attention in image pipelines
// (attention.spatial, F16 K/V Tensor Core flash with F32 query/accumulation),
// verified against upstream diffusers Flux2KleinPipeline on GB10
// (docs/experiments/m35-img2-flux/README.md).
constexpr std::string_view kFlux2Report = "docs/experiments/m35-img2-flux/README.md";
constexpr std::string_view kFlux2Digest =
    "f8051fc6c307a5c4823b5e3cc2798adffc1cbcf243d96069aa22fb8bc2e60d39";
// WH-FP16-SPEED: D64 bidirectional encoder attention in speech pipelines
// (attention.spatial, F16 Q/K/V/P Tensor Core flash with F32 accumulation),
// verified at 0.0000 WER parity against HF transformers float16 on all 6 clips
// (docs/experiments/m35-wh/README.md).
constexpr std::string_view kWhisperReport = "docs/experiments/m35-wh/README.md";
constexpr std::string_view kWhisperDigest =
    "84f1a4b829f340e479ae13ab9e761241e75c7223671159310f1d4131dfc0237c";
constexpr std::string_view kWhisperC2Report =
    "docs/experiments/m35-perf-audit/track2-whisper-c2.md";
constexpr std::string_view kWhisperC2Digest =
    "ec168b8c708713bf43dfda7eca3715b46eb80ef2a6e731c3caa191ab6806900e";
constexpr std::array kSpeechAttentionScope{Scope{"attention.spatial"}};
constexpr std::array kSpeechCrossAttentionScope{Scope{"attention.cross"}};
constexpr std::array kSpeechActivationScope{Scope{"activation.elementwise"}};
// Track 2 encoder TF32 attention: bidirectional F32 encoder attention using
// TF32 Tensor Core MMA with F32 online softmax and F32 accumulation
// (llmp.flash_attn.tf32) on NVIDIA GB10, verified across all 9 staged vision
// encoders (D=64, 72, 88) against llama.cpp mtmd and unit-tested across
// D in {64..128 step 8} at NMSE ~1.5e-7.
constexpr std::string_view kEncoderTf32Report =
    "docs/experiments/m35-perf-audit/encoder-tf32-attention-quality-evidence.json";
constexpr std::string_view kEncoderTf32Digest =
    "fa76b4cb28832d738609c5c16614d0bd57591d114ee7da755d0a03e1ace88ce0";
constexpr std::array kEncoderAttentionScope{Scope{"attention.spatial"}};
// Pre-M4 B4 Muse Glimmer 1.5 ViT-G/14 windowed TF32 attention: 37 non-overlapping
// 32x32 window.spatial layers on NVIDIA GB10 (D=96, NMSE 1.48e-7), measured
// against HF FP32/BF16 on corrected [0, 1] inputs (prem4-b4-rev-meas): photo
// 0.997020 (rc=0), doc 0.990252 (rc=1 vs 0.995; HF BF16 0.979944), check
// 0.995397 (rc=0) in docs/experiments/prem4-muse15-b4/README.md.
constexpr std::string_view kMuse15WindowTf32Report = "docs/experiments/prem4-muse15-b4/README.md";
constexpr std::string_view kMuse15WindowTf32Digest =
    "542e9ade9eaebb2eca63b60516e40b05ef9db4770d352368686c2928180ed988";
constexpr std::array kEncoderWindowScope{Scope{"window.spatial"}};
// Device facts are explicit in every record. Nothing derives evidence from
// an architecture number or treats a missing device as the historical Spark.
constexpr std::array kEvidence{
    // Independent report records per-model observations separately from the
    // fixed per-row arithmetic/row-invariance transfer; no all-roles cross-product claim.
    ComponentNumericalEvidence{
        .change = NumericalChange::kBlock32I16ProductInput,
        .semantic = "product.block32_i16",
        .report = "docs/experiments/m35-d3a-ggml-v090/q8-i16-quality-evidence.json",
        .digest = "6d9ff3ef29641b07330c970c6a7ec432150a7696fe45ed885734b814a9552be5",
        .device_class = "sm_121",
        .device_model = "NVIDIA GB10",
        .arch = 121,
        .multiprocessors = 48,
        .encodings = kI16Weights,
        .scope = kI16Scope,
        .rows = kI16Rows},
    // Separate independent joined-quality evidence for exact rows 5, 6, and 7.
    ComponentNumericalEvidence{
        .change = NumericalChange::kBlock32I16ProductInput,
        .semantic = "product.block32_i16",
        .report = "docs/experiments/m35-d3a-ggml-v090/q8-i16-additional-rows-quality-evidence.json",
        .digest = "db8bd69a3ef2ab93615aa65d8e94c663195168a7baefcadadfd3778af3cdb961",
        .device_class = "sm_121",
        .device_model = "NVIDIA GB10",
        .arch = 121,
        .multiprocessors = 48,
        .encodings = kI16Weights,
        .scope = kI16Scope,
        .rows = kAdditionalI16Rows},
    // Separate joined-quality body-row observations and explicit per-row role transfer.
    ComponentNumericalEvidence{
        .change = NumericalChange::kBlock32I16ProductInput,
        .semantic = "product.block32_i16",
        .report =
            "docs/experiments/m35-d3a-ggml-v090/q8-i16-additional-rows9-15-quality-evidence.json",
        .digest = "dfb7f434c8f6ab8d0a367702df3020b809fade640783ee28f8762f14acb2fc90",
        .device_class = "sm_121",
        .device_model = "NVIDIA GB10",
        .arch = 121,
        .multiprocessors = 48,
        .encodings = kI16Weights,
        .scope = kI16Scope,
        .rows = kFurtherI16Rows},
    // D3a-h: its own scoped record (the earlier I16 reports name none of these roles).
    ComponentNumericalEvidence{
        .change = NumericalChange::kBlock32I16ProductInput,
        .semantic = "product.block32_i16",
        .report = "docs/experiments/m35-d3a-ggml-v090/d3ah-i16-attention-quality-evidence.json",
        .digest = "8447b6e726b747a89b66e3b0ee45859f0685b851af9300cb4099bada8dd3fcda",
        .device_class = "sm_121",
        .device_model = "NVIDIA GB10",
        .arch = 121,
        .multiprocessors = 48,
        .encodings = kI16Weights,
        .scope = kAttentionI16Scope,
        .rows = kAllI16Rows},
    ComponentNumericalEvidence{
        .change = NumericalChange::kBlock32I16ProductInput,
        .semantic = "product.block32_i16",
        .report = "docs/experiments/m35-d3a-ggml-v090/d3ai-inject-i16-quality-evidence.json",
        .digest = "6f71db72ed074c5753aa166c65bdf1871d3d2d0b55c50233b79c0090685321e5",
        .device_class = "sm_121",
        .device_model = "NVIDIA GB10",
        .arch = 121,
        .multiprocessors = 48,
        .encodings = kI16Weights,
        .scope = kInjectI16Scope,
        .rows = kAllI16Rows,
        .weight_shapes = kInjectI16Shapes},
    // G5: prefill chunks of 4,096 rows an owner (four owners, the measured
    // configuration) and 16-row steps; 1-3 rows stay exact F32 on MMVF.
    ComponentNumericalEvidence{
        .change = NumericalChange::kTf32ProductInput,
        .semantic = "product.tf32",
        .report = "docs/experiments/m35-g5-tf32/tf32-quality-evidence.json",
        .digest = "72391a94c551049508bea30eebd9dbe621bb9c4ea34febd974ccdbab6706e256",
        .device_class = "sm_121",
        .device_model = "NVIDIA GB10",
        .arch = 121,
        .multiprocessors = 48,
        .encodings = kF32,
        .scope = kTf32Scope,
        .rows_per_owner = 4096,
        .owners = 4,
        .weight_shapes = kTf32Shapes},
    // Track 2 Kokoro-82M: F32 spatial projections with TF32 multiplicands
    // (cuBLAS CUBLAS_COMPUTE_32F_FAST_TF32) on sm_121, matching upstream PyTorch
    // cuDNN/cuBLAS TF32 defaults and verified against kokoro 0.9.4.
    ComponentNumericalEvidence{.change = NumericalChange::kTf32ProductInput,
                               .semantic = "product.tf32",
                               .report = kTrack2KokoroTf32Report,
                               .digest = kTrack2KokoroTf32Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kTf32SpatialScope,
                               .pipeline = NumericalPipeline::kSpeech},
    // Track 2 Gemma 4 dense GGUF prefill: F32 per-layer residual gate and
    // projection products with TF32 multiplicands on sm_121.
    ComponentNumericalEvidence{.change = NumericalChange::kTf32ProductInput,
                               .semantic = "product.tf32",
                               .report = kTrack2Gemma4PleTf32Report,
                               .digest = kTrack2Gemma4PleTf32Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kTf32PerLayerScope,
                               .rows_per_owner = 4096,
                               .owners = 4},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16HyperConnectionIntermediates,
                               .semantic = "hc.sigmoid_per_stream_norm",
                               .report = kNativeReport,
                               .digest = kNativeNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kHcNormScope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .stream_rows = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ResidualCarry,
                               .semantic = "hc.sigmoid_bf16_residual_carry",
                               .report = kHcBf16ResidualReport,
                               .digest = kHcBf16ResidualDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kHcNormScope,
                               .rows_per_owner = 8192,
                               .owners = 4,
                               .stream_rows = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ResidualCarry,
                               .semantic = "hc.sinkhorn_bf16_residual_carry",
                               .report = kW10Bf16CorridorTf32RouterReport,
                               .digest = kW10Bf16CorridorTf32RouterDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kHcFnScope,
                               .rows_per_owner = 8192,
                               .owners = 4,
                               .stream_rows = true,
                               .pipeline = NumericalPipeline::kLlm},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ResidualCarry,
                               .semantic = "hc.sinkhorn_bf16_residual_carry",
                               .report = kSinkhornStorageReport,
                               .digest = kSinkhornStorageDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kNarrowFloats,
                               .scope = kHcFnScope,
                               .rows_per_owner = 8192,
                               .owners = 4,
                               .stream_rows = true,
                               .pipeline = NumericalPipeline::kLlm},
    ComponentNumericalEvidence{.change = NumericalChange::kTf32ProductInput,
                               .semantic = "product.tf32",
                               .report = kW10Bf16CorridorTf32RouterReport,
                               .digest = kW10Bf16CorridorTf32RouterDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF16,
                               .scope = kTf32F16RouterScope,
                               .rows_per_owner = 8192,
                               .owners = 4,
                               .pipeline = NumericalPipeline::kLlm,
                               .weight_shapes = kTf32F16RouterShapes},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "gdn.product_bf16_intermediates",
                               .report = kNativeReport,
                               .digest = kNativeNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kMxfp8,
                               .scope = kGdnBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "gdn.product_bf16_intermediates",
                               .report = kQ27Nv4Bf16Report,
                               .digest = kQ27Nv4Bf16Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kFp8Scaled,
                               .scope = kGdnBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "gdn.product_bf16_intermediates",
                               .report = kTrack2jFp8PrefillReport,
                               .digest = kTrack2jFp8PrefillDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kFp8Scaled,
                               .scope = kGdnOutBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "gdn.product_bf16_intermediates",
                               .report = kF12MlxReport,
                               .digest = kF12MlxDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kAffine,
                               .scope = kGdnBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "gdn.product_bf16_intermediates",
                               .report = kTrack2Nvfp4QualifyReport,
                               .digest = kTrack2Nvfp4QualifyDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kNvfp4,
                               .scope = kGdnBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.bf16_input_and_result",
                               .report = kQ27Nv4Bf16Report,
                               .digest = kQ27Nv4Bf16Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kNvfp4,
                               .scope = kGluBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.bf16_input_and_result",
                               .report = kTrack2jFp8PrefillReport,
                               .digest = kTrack2jFp8PrefillDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kFp8Scaled,
                               .scope = kGluBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.bf16_input_and_result",
                               .report = kF9dBf16PrefillReport,
                               .digest = kF9dBf16PrefillDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kBf16,
                               .scope = kGluBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .excluded_scope = kMoeGluBf16Scope,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.bf16_input_and_result",
                               .report = kF12MlxReport,
                               .digest = kF12MlxDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kAffine,
                               .scope = kGluBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16VectorProductInput,
                               .semantic = "product.bf16_vector_input",
                               .report = kF12MlxReport,
                               .digest = kF12MlxDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kAffine,
                               .scope = kBf16VectorInputScope,
                               .rows_per_owner = 16,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16VectorProductInput,
                               .semantic = "gdn.sigmoid_bf16_vector_input",
                               .report = kF12MlxReport,
                               .digest = kF12MlxDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kAffine,
                               .scope = kQwen4ExpGdnSigmoidBf16VectorInputScope,
                               .rows_per_owner = 16,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16VectorProductInput,
                               .semantic = "product.selected_bf16_vector_input",
                               .report = kF12MlxReport,
                               .digest = kF12MlxDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kAffine,
                               .scope = kQwen4ExpSelectedBf16VectorInputScope,
                               .rows_per_owner = 16,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kF16ProductResult,
                               .semantic = "product.f16_result",
                               .report = kM37TrellisPrefillF16GluReport,
                               .digest = kM37TrellisPrefillF16GluDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = components::numerics::kTrellisEncoding,
                               .scope = kGluBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.bf16_input_and_result",
                               .report = kG4Nv26Pf2Report,
                               .digest = kG4Nv26Pf2Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kBf16,
                               .scope = kMoeGluBf16Scope,
                               .rows_per_owner = 4096,
                               .owners = 4},
    ComponentNumericalEvidence{.change = NumericalChange::kMxfp8ProductInput,
                               .semantic = "product.mxfp8_input",
                               .report = kNativeReport,
                               .digest = kNativeNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kPrepared,
                               .scope = kProductScope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kMxfp8ProductInput,
                               .semantic = "product.selected_mxfp8_input",
                               .report = kInk8Report,
                               .digest = kInk8Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kMxfp8,
                               .scope = kSelectedScope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kMxfp8ProductInput,
                               .semantic = "product.mxfp8_input",
                               .report = kW75TrellisFp8PrefillReport,
                               .digest = kW75TrellisFp8PrefillDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = components::numerics::kTrellisEncoding,
                               .scope = kTrellisFp8DenseScope,
                               .rows_per_owner = 8192,
                               .owners = 4,
                               .pipeline = NumericalPipeline::kLlm,
                               .generalize_scope = false},
    ComponentNumericalEvidence{.change = NumericalChange::kMxfp8ProductInput,
                               .semantic = "product.selected_mxfp8_input",
                               .report = kW75TrellisFp8PrefillReport,
                               .digest = kW75TrellisFp8PrefillDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = components::numerics::kTrellisEncoding,
                               .scope = kSelectedScope,
                               .rows_per_owner = 8192,
                               .owners = 4,
                               .pipeline = NumericalPipeline::kLlm,
                               .generalize_scope = false},
    ComponentNumericalEvidence{.change = NumericalChange::kNvfp4ExpertIntermediates,
                               .semantic = "experts.nvfp4_intermediates",
                               .report = kNativeReport,
                               .digest = kNativeNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kNvfp4,
                               .scope = kNvfp4ExpertScope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .row_parameter = "used",
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.selected_bf16_result",
                               .report = kQ35Mlx3Report,
                               .digest = kQ35Mlx3Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kAffine,
                               .scope = kNvfp4ExpertScope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.selected_bf16_result",
                               .report = kGgufMoeBf16DownReport,
                               .digest = kGgufMoeBf16DownDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kGgufMoeBf16Down,
                               .scope = kNvfp4ExpertScope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.selected_bf16_result",
                               .report = kQwen4Bf16MoeDownReport,
                               .digest = kQwen4Bf16MoeDownDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kQwen4Bf16MoeDown,
                               .scope = kNvfp4ExpertScope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.selected_bf16_result",
                               .report = kNvfp4Bf16MoeDownReport,
                               .digest = kNvfp4Bf16MoeDownDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kNvfp4,
                               .scope = kNvfp4ExpertScope,
                               .rows_per_owner = 4096,
                               .owners = 4,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kQ8VectorReduction,
                               .semantic = "product.block32_q8",
                               .report = kVectorReport,
                               .digest = kVectorDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kQwenBlock,
                               .scope = kQ8ProductScope,
                               .rows = kVectorRows,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kQ8VectorReduction,
                               .semantic = "product.selected_block32_q8",
                               .report = kVectorReport,
                               .digest = kVectorDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kQwenExpert,
                               .scope = kSelectedScope,
                               .rows = kVectorRows,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kQ8VectorReduction,
                               .semantic = "product.block32_q8",
                               .report = kFinalReport,
                               .digest = kFinalNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kFinalProduct,
                               .scope = kQ8ProductScope,
                               .rows = kFinalRows,
                               .incumbent_recipe = true,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kQ8VectorReduction,
                               .semantic = "product.block32_q8",
                               .report = kQ40VecQReport,
                               .digest = kQ40VecQDigest,
                               .device_class = "sm_86",
                               .device_model = "NVIDIA GeForce RTX 3080 Ti",
                               .arch = 86,
                               .multiprocessors = 80,
                               .encodings = kQ40Product,
                               .scope = kQ8ProductScope,
                               .rows = kFinalRows,
                               .incumbent_recipe = true,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kQ8VectorReduction,
                               .semantic = "product.block32_q8",
                               .report = kQ41VecQReport,
                               .digest = kQ41VecQDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kQ41Product,
                               .scope = kQ8ProductScope,
                               .rows = kFinalRows,
                               .incumbent_recipe = true,
                               .generalize_scope = true},
    // Narrow speculative-row grant strictly for wide Q6_K head.linear (lm_head)
    // where VecQMmaQ6KKernel (Tensor Core) runs at rows 6..16 without pulling
    // body Q4_K/Q5_K/Q6_K layers off Tensor-Core mul_mat_q onto scalar VecQ.
    ComponentNumericalEvidence{.change = NumericalChange::kQ8VectorReduction,
                               .semantic = "product.block32_q8",
                               .report = kFinalReport,
                               .digest = kFinalNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kWideQ6KHead,
                               .scope = kHeadLinearScope,
                               .rows = kWideQ6KHeadRows,
                               .incumbent_recipe = true,
                               .generalize_scope = false},
    ComponentNumericalEvidence{.change = NumericalChange::kQ8VectorReduction,
                               .semantic = "product.selected_block32_q8",
                               .report = kFinalReport,
                               .digest = kFinalNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kFinalExpert,
                               .scope = kSelectedScope,
                               .rows = kFinalExpertRows,
                               .incumbent_recipe = true,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kQ8VectorReduction,
                               .semantic = "product.selected_block32_q8",
                               .report = kXm7Report,
                               .digest = kXm7Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kXm7Expert,
                               .scope = kSelectedScope,
                               .rows = kXm7Rows,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ProductInputAndResult,
                               .semantic = "product.bf16_input_and_result",
                               .report = kImageReport,
                               .digest = kImageNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kBf16,
                               .scope = kImageProductScope,
                               .pipeline = NumericalPipeline::kImage},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16SwiGluIntermediates,
                               .semantic = "glu.silu_bf16_intermediates",
                               .report = kImageReport,
                               .digest = kImageNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kImageGluScope,
                               .pipeline = NumericalPipeline::kImage},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16SwiGluIntermediates,
                               .semantic = "glu.silu_bf16_intermediates",
                               .report = kW4bBf16SwiGluReport,
                               .digest = kW4bBf16SwiGluDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kBf16,
                               .scope = kLlmBf16SwiGluScope,
                               .rows_per_owner = 8,
                               .owners = 4,
                               .pipeline = NumericalPipeline::kLlm,
                               .generalize_scope = true},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16AttentionIntermediates,
                               .semantic = "attention.stateless_bf16_intermediates",
                               .report = kImageReport,
                               .digest = kImageNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kImageAttentionScope,
                               .pipeline = NumericalPipeline::kImage,
                               .attention_head_dim = 128},
    ComponentNumericalEvidence{.change = NumericalChange::kF16AttentionIntermediates,
                               .semantic = "attention.f16_intermediates",
                               .report = kFlux2Report,
                               .digest = kFlux2Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kImageSpatialAttentionScope,
                               .pipeline = NumericalPipeline::kImage,
                               .attention_head_dim = 128},
    ComponentNumericalEvidence{.change = NumericalChange::kBf16ResidualCarry,
                               .semantic = "residual.bf16_carry",
                               .report = kImageReport,
                               .digest = kImageNumericalEvidence,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kImageCarryScope,
                               .pipeline = NumericalPipeline::kImage},
    ComponentNumericalEvidence{.change = NumericalChange::kF16AttentionIntermediates,
                               .semantic = "attention.f16_intermediates",
                               .report = kWhisperReport,
                               .digest = kWhisperDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kSpeechAttentionScope,
                               .pipeline = NumericalPipeline::kSpeech,
                               .attention_head_dim = 64},
    ComponentNumericalEvidence{.change = NumericalChange::kF16AttentionOperands,
                               .semantic = "attention.f16_operands",
                               .report = kWhisperC2Report,
                               .digest = kWhisperC2Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kSpeechCrossAttentionScope,
                               .pipeline = NumericalPipeline::kSpeech,
                               .attention_head_dim = 64},
    ComponentNumericalEvidence{.change = NumericalChange::kGeluTanhApprox,
                               .semantic = "activation.gelu_tanh_approx",
                               .report = kWhisperReport,
                               .digest = kWhisperDigest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kSpeechActivationScope,
                               .pipeline = NumericalPipeline::kSpeech},
    ComponentNumericalEvidence{.change = NumericalChange::kTf32Attention,
                               .semantic = "attention.tf32",
                               .report = kEncoderTf32Report,
                               .digest = kEncoderTf32Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kEncoderAttentionScope,
                               .pipeline = NumericalPipeline::kEncoder,
                               .attention_head_dim = 0},
    ComponentNumericalEvidence{.change = NumericalChange::kTf32Attention,
                               .semantic = "attention.tf32",
                               .report = kMuse15WindowTf32Report,
                               .digest = kMuse15WindowTf32Digest,
                               .device_class = "sm_121",
                               .device_model = "NVIDIA GB10",
                               .arch = 121,
                               .multiprocessors = 48,
                               .encodings = kF32,
                               .scope = kEncoderWindowScope,
                               .pipeline = NumericalPipeline::kEncoder,
                               .attention_head_dim = 0},
};
}  // namespace

std::span<const ComponentNumericalEvidence> ComponentNumericalEvidenceTable() { return kEvidence; }
std::span<const NumericalEvidenceScope> Qwen4ExpBf16VectorInputScope() {
  return kQwen4ExpBf16VectorInputScope;
}
std::span<const NumericalEvidenceScope> Qwen4ExpGdnSigmoidBf16VectorInputScope() {
  return kQwen4ExpGdnSigmoidBf16VectorInputScope;
}
std::span<const NumericalEvidenceScope> Qwen4ExpSelectedBf16VectorInputScope() {
  return kQwen4ExpSelectedBf16VectorInputScope;
}
std::uint32_t MinArchForNumericalChange(ir::NumericalChange change) {
  switch (change) {
    case NumericalChange::kNvfp4ExpertIntermediates:
    case NumericalChange::kMxfp8ProductInput:
      return 120;
    default:
      return 80;
  }
}
bool HasImageAttentionEvidence(const planner::DeviceFacts& device, std::uint64_t head_dim) {
  return std::ranges::any_of(kEvidence, [&](const auto& evidence) {
    return evidence.pipeline == NumericalPipeline::kImage &&
           evidence.change == NumericalChange::kBf16AttentionIntermediates &&
           EvidenceDeviceMatches(evidence, device) && evidence.attention_head_dim == head_dim;
  });
}
bool EvidenceExcludesScope(const ComponentNumericalEvidence& evidence, std::string_view component,
                           std::string_view role) {
  return std::ranges::any_of(evidence.excluded_scope, [&](const NumericalEvidenceScope& scope) {
    if (scope.component.empty() || scope.component != component) return false;
    return scope.roles.empty() || std::ranges::contains(scope.roles, role);
  });
}
bool EvidenceScopeCovers(const ComponentNumericalEvidence& evidence, std::string_view component,
                         std::string_view role) {
  if (EvidenceExcludesScope(evidence, component, role)) return false;
  if (evidence.generalize_scope) return !evidence.scope.empty() && !component.empty();
  return std::ranges::any_of(evidence.scope, [&](const NumericalEvidenceScope& scope) {
    return !scope.component.empty() && scope.component == component &&
           (role.empty() ? scope.roles.empty() : std::ranges::contains(scope.roles, role));
  });
}
bool EvidenceJoinsSite(const ComponentNumericalEvidence& evidence, NumericalPipeline pipeline,
                       const components::NumericalSite& site, std::string_view component,
                       std::string_view role, format::Encoding encoding,
                       const planner::DeviceFacts& device) {
  return evidence.pipeline == pipeline && evidence.change == site.change &&
         evidence.semantic == site.semantic && EvidenceScopeCovers(evidence, component, role) &&
         EvidenceDeviceMatches(evidence, device) &&
         std::ranges::contains(evidence.encodings, encoding);
}
bool EvidenceDeviceMatches(const ComponentNumericalEvidence& evidence,
                           const planner::DeviceFacts& device) {
  if (evidence.device_class.empty() || evidence.device_model.empty() || evidence.arch == 0 ||
      evidence.multiprocessors == 0)
    return false;
  if (device.device_class.empty() || !device.device_class.starts_with("sm_") || device.arch == 0 ||
      device.multiprocessors == 0)
    return false;
  const std::uint32_t min_arch = MinArchForNumericalChange(evidence.change);
  return evidence.arch >= min_arch && device.arch >= min_arch;
}
}  // namespace llmp::runtime
