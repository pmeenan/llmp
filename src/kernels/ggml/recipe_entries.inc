// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared concrete recipe inventory: key, numerical contract, ordered node arity,
// descriptor validator and launcher. CPU metadata discards only callable expressions.
// No include guard: consumers define both recipe macros before including this file.

LLMP_GGML_NORM_RECIPE("ggml.rms_norm_mul.fused",
                      "ggml_cuda_op_rms_norm_fused; upstream launch configuration",
                      (&CheckRmsNormMul), (&RmsNormMul))

LLMP_GGML_NORM_RECIPE("ggml.rms_norm_mul.unfused",
                      "ggml_cuda_op_rms_norm, then ggml_cuda_op_mul; upstream launch configuration",
                      (&CheckRmsNormThenMul), (&RmsNormThenMul))

LLMP_GGML_RECIPE(kGemmaRouteName, llmp::ir::Primitive(llmp::ir::Op::kRoute),
                 "original ggml_cuda_op_topk_moe; compiled experts/dynamic top-k/clamp2^-14; "
                 "both outputs, full sort backing retained",
                 10, ([](ConstNodes n) -> std::expected<void, KernelFailure> {
                   const auto nodes = Borrow<10>(n);
                   return GemmaRoutingFusionAt(nodes, 0) ? std::expected<void, KernelFailure>{}
                                                         : InvalidGemmaChain();
                 }),
                 ([](LaunchContext& l, Nodes n) -> std::expected<void, KernelFailure> {
                   const auto f = GemmaRoutingFusionAt(n, 0);
                   if (!f) return InvalidGemmaChain();
                   return RunGemmaRouting(l, f->operands);
                 }))

LLMP_GGML_RECIPE(kGemmaReduceName, llmp::ir::Primitive(llmp::ir::Op::kExpertReduce),
                 "original ggml_cuda_op_moe_weighted_reduction; "
                 "F32[width,used,rows], (expert*scale)*weight, ascending selected slots",
                 0, ([](ConstNodes n) -> std::expected<void, KernelFailure> {
                   std::vector<ggml_tensor*> nodes;
                   nodes.reserve(n.size());
                   for (const auto* node : n) nodes.push_back(const_cast<ggml_tensor*>(node));
                   const auto f = GemmaReductionFusionAt(nodes, 0);
                   return f && f->nodes.size() == n.size() ? std::expected<void, KernelFailure>{}
                                                           : InvalidGemmaChain();
                 }),
                 ([](LaunchContext& l, Nodes n) -> std::expected<void, KernelFailure> {
                   const auto f = GemmaReductionFusionAt(n, 0);
                   if (!f) return InvalidGemmaChain();
                   return RunGemmaScaledReduction(l, f->operands);
                 }))

LLMP_GGML_RECIPE(kGemmaNormRopeName, llmp::ir::Fused(llmp::ir::FusedKind::kRmsNormMulRope),
                 "original ggml_cuda_op_rms_norm_mul_rope_fused; F32 full even-width NEOX, "
                 "no direct cache store; default-off checked three-node chain",
                 3, ([](ConstNodes n) { return CheckGemmaNormRope(n[0], n[1], n[2]); }),
                 ([](LaunchContext& l, Nodes n) { return RunGemmaNormRope(l, n[0], n[1], n[2]); }))

LLMP_GGML_RECIPE(
    kGemmaNormAddName, llmp::ir::Fused(llmp::ir::FusedKind::kRmsNormMulAdd),
    "original ggml_cuda_op_rms_norm_fused_add; F32 widths within launcher integer bounds, "
    "default-off checked three-node chain",
    3, ([](ConstNodes n) { return CheckGemmaNormAdd(n[0], n[1], n[2]); }),
    ([](LaunchContext& l, Nodes n) { return RunGemmaNormAdd(l, n[0], n[1], n[2]); }))

LLMP_GGML_RECIPE("ggml.norm", llmp::ir::Primitive(llmp::ir::Op::kLayerNorm),
                 "locked ggml_cuda_op_norm: centered F32 rows, upstream reduction/launch", 1,
                 ([](ConstNodes n) { return CheckLayerNorm(n[0]); }),
                 ([](LaunchContext& l, Nodes n) { return LayerNorm(l, n[0]); }))

LLMP_GGML_RECIPE("ggml.l2_norm", llmp::ir::Primitive(llmp::ir::Op::kL2Norm),
                 "locked ggml_cuda_op_l2_norm; F32 clamped L2, finite normal epsilon squared", 1,
                 ([](ConstNodes n) { return CheckL2Norm(n[0]); }),
                 ([](LaunchContext& l, Nodes n) { return L2Norm(l, n[0]); }))

LLMP_GGML_RECIPE("ggml.rms_norm", llmp::ir::Primitive(llmp::ir::Op::kRmsNorm),
                 "ggml_cuda_op_rms_norm: rms_norm_f32<block, false, false>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckRmsNorm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RmsNorm(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4QHeadName, llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "QHeadKernel: unchanged qualified body; QHeadGenericKernel: checked packed "
                 "heads, native-width RMS reduction, F32 rounding and normal suffix RoPE",
                 1, ([](ConstNodes n) { return CheckDsv4QHead(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4QHead(launch, n[0]); }))

LLMP_GGML_RECIPE(kRmsNormMulF16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "RmsNormMulF16Kernel<true>: ggml.rms_norm_mul.fused's F32 rows (GGML's "
                 "reduction order) and ggml.convert's RN F16 copy of them in one launch; paired "
                 "by lowering only",
                 3, ([](ConstNodes n) { return CheckRmsNormMulF16(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRmsNormMulF16(launch, n[0], n[1], n[2], true);
                 }))

LLMP_GGML_RECIPE(kRmsNormMulF16ElideName, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "RmsNormMulF16Kernel<false>: ggml.rms_norm_mul.fused + ggml.convert(F16) in one "
                 "launch, eliding dead F32 mul output; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckRmsNormMulF16(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRmsNormMulF16(launch, n[0], n[1], n[2], false);
                 }))

LLMP_GGML_RECIPE(kRmsNormMulBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "RmsNormMulBf16Kernel<true>: ggml.rms_norm_mul.fused's F32 rows (GGML's "
                 "reduction order) and llmp.bf16's RN BF16 copy in one launch; paired by "
                 "lowering only",
                 3, ([](ConstNodes n) { return CheckRmsNormMulBf16(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRmsNormMulBf16(launch, n[0], n[1], n[2], true);
                 }))

LLMP_GGML_RECIPE(kRmsNormMulBf16ElideName, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "RmsNormMulBf16Kernel<false>: ggml.rms_norm_mul.fused + llmp.bf16 in one "
                 "launch, eliding dead F32 mul output; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckRmsNormMulBf16(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRmsNormMulBf16(launch, n[0], n[1], n[2], false);
                 }))

LLMP_GGML_RECIPE(kRmsNormMulQ8Name, llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "RmsNormMulQ8Kernel<true>: ggml.rms_norm_mul.fused + llmp.q8_1 in one "
                 "register-fused launch, writing F32 mul and block_q8_1; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckRmsNormMulQ8(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRmsNormMulQ8(launch, n[0], n[1], n[2], true);
                 }))

LLMP_GGML_RECIPE(kRmsNormMulQ8ElideName, llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "RmsNormMulQ8Kernel<false>: ggml.rms_norm_mul.fused + llmp.q8_1 in one "
                 "register-fused launch, eliding dead F32 mul output; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckRmsNormMulQ8(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRmsNormMulQ8(launch, n[0], n[1], n[2], false);
                 }))

LLMP_GGML_RECIPE(kAddRmsNormMulQ8Name, llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "AddRmsNormMulQ8Kernel<true>: ggml.add + ggml.rms_norm_mul.fused + llmp.q8_1 in "
                 "one register-fused launch, writing F32 sum, F32 mul, and block_q8_1; paired by "
                 "lowering only",
                 4, ([](ConstNodes n) { return CheckAddRmsNormMulQ8(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddRmsNormMulQ8(launch, n[0], n[1], n[2], n[3], true);
                 }))

LLMP_GGML_RECIPE(kAddRmsNormMulQ8ElideName, llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "AddRmsNormMulQ8Kernel<false>: ggml.add + ggml.rms_norm_mul.fused + llmp.q8_1 in "
                 "one register-fused launch, eliding dead F32 mul output; paired by lowering only",
                 4, ([](ConstNodes n) { return CheckAddRmsNormMulQ8(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddRmsNormMulQ8(launch, n[0], n[1], n[2], n[3], false);
                 }))

LLMP_GGML_RECIPE(kAddRmsNormMulName, llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "AddRmsNormMulBf16Kernel<true, false>: ggml.add + ggml.rms_norm_mul.fused "
                 "in one launch, writing F32 sum and F32 mul; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckAddRmsNormMul(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddRmsNormMul(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_NORM_RECIPE(kRmsNormMulVec256Name,
                      "RmsNormVec256Kernel<true>: 256-thread single-pass register-cached PDL "
                      "rms_norm_mul for 16-byte-aligned F32 widths 1028..8192; paired by lowering "
                      "only",
                      (&CheckRmsNormMulVec256), (&RunRmsNormMulVec256))

LLMP_GGML_RECIPE(kRmsNormVec256Name, llmp::ir::Primitive(llmp::ir::Op::kRmsNorm),
                 "RmsNormVec256Kernel<false>: 256-thread single-pass register-cached PDL "
                 "rms_norm for 16-byte-aligned F32 widths 1028..8192; paired by lowering only",
                 1, ([](ConstNodes n) { return CheckRmsNormVec256(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunRmsNormVec256(launch, n[0]); }))

LLMP_GGML_RECIPE(kAddRmsNormMulBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "AddRmsNormMulBf16Kernel<true>: ggml.add + ggml.rms_norm_mul.fused + llmp.bf16 "
                 "in one launch, writing F32 sum, F32 mul and BF16 rows; paired by lowering only",
                 4, ([](ConstNodes n) { return CheckAddRmsNormMulBf16(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddRmsNormMulBf16(launch, n[0], n[1], n[2], n[3], true);
                 }))

LLMP_GGML_RECIPE(kAddRmsNormMulBf16ElideName, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "AddRmsNormMulBf16Kernel<false>: ggml.add + ggml.rms_norm_mul.fused + llmp.bf16 "
                 "in one launch, eliding dead F32 mul output; paired by lowering only",
                 4, ([](ConstNodes n) { return CheckAddRmsNormMulBf16(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddRmsNormMulBf16(launch, n[0], n[1], n[2], n[3], false);
                 }))

LLMP_GGML_RECIPE(kAddRmsNormMulF16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "AddRmsNormMulKernel<true, F16>: ggml.add + ggml.rms_norm_mul.fused + "
                 "ggml.convert(F16) in one launch; paired by lowering only",
                 4, ([](ConstNodes n) { return CheckAddRmsNormMulF16(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddRmsNormMulF16(launch, n[0], n[1], n[2], n[3], true);
                 }))

LLMP_GGML_RECIPE(kAddRmsNormMulF16ElideName, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "AddRmsNormMulKernel<false, F16>: ggml.add + ggml.rms_norm_mul.fused + "
                 "ggml.convert(F16) in one launch, eliding dead F32 mul; paired by lowering only",
                 4, ([](ConstNodes n) { return CheckAddRmsNormMulF16(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddRmsNormMulF16(launch, n[0], n[1], n[2], n[3], false);
                 }))

LLMP_GGML_RECIPE(kAddSoftplusMulName, llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "AddSoftplusMulKernel: ggml.add + ggml.unary(softplus) + ggml.mul in one launch "
                 "when intermediates have sole readers; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckAddSoftplusMul(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddSoftplusMul(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(kSigmoidMulName, llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "SigmoidMulVec4Kernel: ggml.unary(sigmoid) + ggml.mul in one launch when sigmoid "
                 "has mul as its sole reader; paired by lowering only",
                 2, ([](ConstNodes n) { return CheckSigmoidMul(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSigmoidMul(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE(kSigmoidMulBf16Name, llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "SigmoidMulBf16Vec4Kernel: ggml.unary(sigmoid) + ggml.mul + llmp.bf16 in one "
                 "launch when sigmoid and mul are dead; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckSigmoidMulBf16(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunSigmoidMulBf16(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(kDualRmsNormConcatBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "DualRmsNormConcatKernel<true>: llmp.dual_rms_norm_concat + llmp.bf16 in one "
                 "register-cached pass when F32 intermediate is dead; paired by lowering only",
                 2, ([](ConstNodes n) { return CheckDualRmsNormConcatBf16(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunDualRmsNormConcatBf16(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kRmsNormScaleMulBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "RmsNormScaleMulBf16Kernel: ggml.rms_norm + ggml.scale + ggml.mul directly into "
                 "RN BF16 when intermediates have no other reader; paired by lowering only",
                 4, ([](ConstNodes n) { return CheckRmsNormScaleMulBf16(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRmsNormScaleMulBf16(launch, n[0], n[1], n[2], n[3]);
                 }))

LLMP_GGML_RECIPE(kConcatRowsName, llmp::ir::Primitive(llmp::ir::Op::kConcat),
                 "ConcatRowsKernel<false>: multi-way contiguous dim-1 F32 concat in one "
                 "vectorized pass; paired by lowering only",
                 0, ([](ConstNodes n) { return CheckConcatRows(n, false); }),
                 ([](LaunchContext& launch, Nodes n) { return RunConcatRows(launch, n, false); }))

LLMP_GGML_RECIPE(kConcatBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "ConcatRowsKernel<true>: multi-way contiguous dim-1 F32 concat directly into "
                 "RN BF16 when F32 concat intermediates are dead; paired by lowering only",
                 0, ([](ConstNodes n) { return CheckConcatRows(n, true); }),
                 ([](LaunchContext& launch, Nodes n) { return RunConcatRows(launch, n, true); }))

LLMP_GGML_RECIPE(kNormAddNormBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "NormAddNormBf16Kernel: ggml.rms_norm_mul_add.fused + ggml.rms_norm_mul.fused + "
                 "llmp.bf16 in one launch, keeping residual sum in registers; paired by lowering",
                 6, ([](ConstNodes n) {
                   return CheckNormAddNormBf16(n[0], n[1], n[2], n[3], n[4], n[5]);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunNormAddNormBf16(launch, n[0], n[1], n[2], n[3], n[4], n[5]);
                 }))

LLMP_GGML_RECIPE(kNormAddNormF32Name, llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "NormAddNormF32Kernel: ggml.rms_norm_mul_add.fused + optional 1-element scalar "
                 "mul + ggml.rms_norm_mul.fused with F32 outputs; paired by lowering",
                 0, ([](ConstNodes n) { return CheckNormAddNormF32(n); }),
                 ([](LaunchContext& launch, Nodes n) { return RunNormAddNormF32(launch, n); }))

LLMP_GGML_RECIPE(kBatchBf16ToF32Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "BatchBf16ToF32Kernel: 2..128 small contiguous BF16->F32 converts in one launch; "
                 "paired by lowering",
                 0, ([](ConstNodes n) { return CheckBatchBf16ToF32(n); }),
                 ([](LaunchContext& launch, Nodes n) { return RunBatchBf16ToF32(launch, n); }))

LLMP_GGML_RECIPE(kGemmBf16SiblingsMmaName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "Sibling BF16 products on a common activation", 0,
                 ([](ConstNodes n) { return CheckCompactSiblings(n); }),
                 ([](LaunchContext& l, Nodes n) { return RunCompactSiblings(l, n); }))

LLMP_GGML_RECIPE(kSoftcapName, llmp::ir::Primitive(llmp::ir::Op::kScale),
                 "Packed F32 scales around tanh in one pass", 0,
                 ([](ConstNodes n) { return CheckSoftcap(n); }),
                 ([](LaunchContext& l, Nodes n) { return RunSoftcap(l, n); }))

LLMP_GGML_RECIPE(kNormRopeName, llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "Unweighted RMS norm and full NeoX rotation", 2,
                 ([](ConstNodes n) { return CheckNormRope(n[0], n[1], nullptr); }),
                 ([](LaunchContext& l, Nodes n) {
                   return RunGemmaNormRopeScale(l, n[0], nullptr, n[1], nullptr);
                 }))
LLMP_GGML_RECIPE(kNormRopeScaleName, llmp::ir::Primitive(llmp::ir::Op::kScale),
                 "Unweighted RMS norm, full NeoX rotation and scalar scale", 3,
                 ([](ConstNodes n) { return CheckNormRope(n[0], n[1], n[2]); }),
                 ([](LaunchContext& l, Nodes n) {
                   return RunGemmaNormRopeScale(l, n[0], nullptr, n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(kGemmaNormRopeScaleName, llmp::ir::Primitive(llmp::ir::Op::kScale),
                 "GemmaNormRopeScaleKernel: ggml.rms_norm_mul_rope.fused + ggml.scale in one "
                 "128-thread pass; paired by lowering",
                 4, ([](ConstNodes n) { return CheckGemmaNormRopeScale(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGemmaNormRopeScale(launch, n[0], n[1], n[2], n[3]);
                 }))

LLMP_GGML_RECIPE(kNormAddNormScaleBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "NormAddNormScaleBf16Kernel: ggml.rms_norm_mul_add.fused + ggml.rms_norm + "
                 "ggml.scale + ggml.mul + llmp.bf16 in one launch; paired by lowering",
                 7, ([](ConstNodes n) {
                   return CheckNormAddNormScaleBf16(n[0], n[1], n[2], n[3], n[4], n[5], n[6]);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunNormAddNormScaleBf16(launch, n[0], n[1], n[2], n[3], n[4], n[5], n[6]);
                 }))

LLMP_GGML_RECIPE(kParallelPostNormName, llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "ParallelPostNormVecKernel: parallel dense+routed post-norms, residual add, "
                 "optional scalar mul and next-layer pre-norm+bf16 in one pass; paired by lowering",
                 0, ([](ConstNodes n) { return CheckParallelPostNorm(n); }),
                 ([](LaunchContext& launch, Nodes n) { return RunParallelPostNorm(launch, n); }))

LLMP_GGML_RECIPE(kNormAddDualNormBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "NormAddDualNormBf16VecKernel: post-norm residual add + pre-norm bf16 + "
                 "scaled-norm bf16 on the same residual sum in one pass; paired by lowering",
                 10, ([](ConstNodes n) { return CheckNormAddDualNormBf16(n); }),
                 ([](LaunchContext& launch, Nodes n) { return RunNormAddDualNormBf16(launch, n); }))

LLMP_GGML_RECIPE(kRmsNormMulMoeQuantizeName, llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "QuantizeRowsNorm: ggml.rms_norm_mul.fused + llmp.moe.quantize in one launch "
                 "via shared memory when normed F32 rows are dead; paired by lowering",
                 3, ([](ConstNodes n) { return CheckRmsNormMulMoeQuantize(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRmsNormMulMoeQuantize(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(kDsv4F16CopyName, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "F16CopyKernel: RN F32-to-F16 copy shared by F16-weight cuBLAS products "
                 "(experimental)",
                 1, ([](ConstNodes n) { return CheckDsv4F16Copy(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4F16Copy(launch, n[0]); }))

LLMP_GGML_RECIPE(kLayerNormAffineName, llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "LayerNormAffineVec4Kernel: ggml.norm + ggml.mul + ggml.add in one pass; "
                 "paired by lowering",
                 3, ([](ConstNodes n) { return CheckLayerNormAffine(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunLayerNormAffine(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(
    kAddLayerNormAffineName, llmp::ir::Primitive(llmp::ir::Op::kAdd),
    "AddLayerNormAffineVec4Kernel: [1D scale ggml.mul +] residual ggml.add + ggml.norm + "
    "ggml.mul + ggml.add [+ llmp.bf16] in one pass (keeps residual add live); paired by lowering",
    0, ([](ConstNodes n) {
      if (n.size() < 4 || n.size() > 6)
        return CheckAddLayerNormAffine(nullptr, nullptr, nullptr, nullptr);
      const bool has_scale = n[0] != nullptr && n[0]->op == GGML_OP_MUL;
      const bool has_bf16 = n.back() != nullptr && LlmpOpOf(n.back()) == LlmpOp::kBf16;
      const std::size_t expected = 4 + (has_scale ? 1 : 0) + (has_bf16 ? 1 : 0);
      if (n.size() != expected) return CheckAddLayerNormAffine(nullptr, nullptr, nullptr, nullptr);
      const std::size_t off = has_scale ? 1 : 0;
      return CheckAddLayerNormAffine(n[off], n[off + 1], n[off + 2], n[off + 3],
                                     has_scale ? n[0] : nullptr, has_bf16 ? n.back() : nullptr);
    }),
    ([](LaunchContext& launch, Nodes n) {
      const bool has_scale = n[0] != nullptr && n[0]->op == GGML_OP_MUL;
      const bool has_bf16 = n.back() != nullptr && LlmpOpOf(n.back()) == LlmpOp::kBf16;
      const std::size_t off = has_scale ? 1 : 0;
      return RunAddLayerNormAffine(launch, n[off], n[off + 1], n[off + 2], n[off + 3],
                                   has_scale ? n[0] : nullptr, has_bf16 ? n.back() : nullptr);
    }))

LLMP_GGML_RECIPE(kAddBiasGeluErfName, llmp::ir::Primitive(llmp::ir::Op::kUnary),
                 "AddBiasGeluErfVec4Kernel: ggml.add(1D bias) + ggml.gelu_erf in one pass; "
                 "paired by lowering",
                 2, ([](ConstNodes n) { return CheckAddBiasGeluErf(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunAddBiasGeluErf(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kMulMatCublasBiasName, llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "MulMatCublasBias: F16-weight cuBLASLt GEMM with fused F32 bias epilogue "
                 "(optionally fusing a preceding 4D dim0-contiguous F32 cont -> F16 input copy); "
                 "paired by lowering",
                 0, ([](ConstNodes n) {
                   if (n.size() != 2 && n.size() != 3)
                     return CheckMulMatCublasBias(nullptr, nullptr);
                   return CheckMulMatCublasBias(n[0], n[1], n.size() == 3 ? n[2] : nullptr);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMulMatCublasBias(launch, n[0], n[1], n.size() == 3 ? n[2] : nullptr);
                 }))

LLMP_GGML_RECIPE(
    kQkvCublasF16Name, llmp::ir::Primitive(llmp::ir::Op::kAdd),
    "QkvCublasF16: shared-input F32->F16 conversion (or fused Add+LayerNormAffine->F16) once "
    "for Q(+bias), K, V(+bias) F16-weight cuBLASLt GEMMs, optionally writing F16 K/V directly; "
    "paired by lowering",
    0, ([](ConstNodes n) {
      if (n.size() != 5 && n.size() != 7 && n.size() != 9 && n.size() != 11)
        return CheckQkvCublasF16(nullptr, nullptr, nullptr, nullptr, nullptr);
      const bool has_kv = n.size() == 7 || n.size() == 11;
      const bool has_ln = n.size() == 9 || n.size() == 11;
      const std::size_t ln_off = has_kv ? 7 : 5;
      return CheckQkvCublasF16(n[0], n[1], n[2], n[3], n[4], has_kv ? n[5] : nullptr,
                               has_kv ? n[6] : nullptr, has_ln ? n[ln_off] : nullptr,
                               has_ln ? n[ln_off + 1] : nullptr, has_ln ? n[ln_off + 2] : nullptr,
                               has_ln ? n[ln_off + 3] : nullptr);
    }),
    ([](LaunchContext& launch, Nodes n) {
      const bool has_kv = n.size() == 7 || n.size() == 11;
      const bool has_ln = n.size() == 9 || n.size() == 11;
      const std::size_t ln_off = has_kv ? 7 : 5;
      return RunQkvCublasF16(launch, n[0], n[1], n[2], n[3], n[4], has_kv ? n[5] : nullptr,
                             has_kv ? n[6] : nullptr, has_ln ? n[ln_off] : nullptr,
                             has_ln ? n[ln_off + 1] : nullptr, has_ln ? n[ln_off + 2] : nullptr,
                             has_ln ? n[ln_off + 3] : nullptr);
    }))

LLMP_GGML_RECIPE(kAddVec4Name, llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "AddVec4Kernel: vectorized float4 elementwise add for packed F32 tensors; "
                 "paired by lowering",
                 1, ([](ConstNodes n) { return CheckAddVec4(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunAddVec4(launch, n[0]); }))

LLMP_GGML_RECIPE(kBiasGeluMulMatBiasName, llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "BiasGeluMulMatBias: fused bias+gelu_erf -> F16 + F16-weight cuBLASLt GEMM "
                 "with fused F32 bias epilogue; paired by lowering",
                 4, ([](ConstNodes n) { return CheckBiasGeluMulMatBias(n[0], n[1], n[2], n[3]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunBiasGeluMulMatBias(launch, n[0], n[1], n[2], n[3]);
                 }))

LLMP_GGML_RECIPE(kCopy3dF16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "Copy3dDim0ToF16Vec4Kernel: fused 3D dim0-contiguous F32 cont + F16 convert; "
                 "paired by lowering",
                 2, ([](ConstNodes n) { return CheckCopy3dF16(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunCopy3dF16(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE(kMulMatTransposedWName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "MulMatTransposedW: fused transposed-01 dense weight Cont + batched MatMul via "
                 "cuBLAS CUBLAS_OP_N; paired by lowering",
                 2, ([](ConstNodes n) { return CheckMulMatTransposedW(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMulMatTransposedW(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kTransposeAddTransposeName, llmp::ir::Primitive(llmp::ir::Op::kCont),
                 "TransposeAddTransposeKernel: fused 2D transpose + residual add + 2D transpose "
                 "writing both residual and transposed outputs; paired by lowering",
                 3, ([](ConstNodes n) { return CheckTransposeAddTranspose(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunTransposeAddTranspose(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(
    kMlpGeluF16Name, llmp::ir::Primitive(llmp::ir::Op::kAdd),
    "MlpGeluF16: optional fused Add+LayerNormAffine->F16 + F16 fc1+bias+GELU "
    "(CUBLASLT_EPILOGUE_GELU_BIAS -> F16) + F16 fc2+bias (CUBLASLT_EPILOGUE_BIAS -> F32); "
    "paired by lowering",
    0, ([](ConstNodes n) {
      if (n.size() != 5 && n.size() != 9)
        return CheckMlpGeluF16(nullptr, nullptr, nullptr, nullptr, nullptr);
      const bool has_ln = n.size() == 9;
      return CheckMlpGeluF16(n[0], n[1], n[2], n[3], n[4], has_ln ? n[5] : nullptr,
                             has_ln ? n[6] : nullptr, has_ln ? n[7] : nullptr,
                             has_ln ? n[8] : nullptr);
    }),
    ([](LaunchContext& launch, Nodes n) {
      const bool has_ln = n.size() == 9;
      return RunMlpGeluF16(launch, n[0], n[1], n[2], n[3], n[4], has_ln ? n[5] : nullptr,
                           has_ln ? n[6] : nullptr, has_ln ? n[7] : nullptr,
                           has_ln ? n[8] : nullptr);
    }))

LLMP_GGML_RECIPE(kMulMatF16VecBiasName, llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "MulMatF16VecBias: 128-bit vectorized F16-weight GEMV (1..8 rows) with fused "
                 "1D F32 bias add; paired by lowering",
                 2, ([](ConstNodes n) { return CheckMulMatF16VecBias(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMulMatF16VecBias(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kClampBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "ClampBf16Vec4Kernel: fused contiguous F32 clamp + RN BF16 convert; "
                 "paired by lowering",
                 2, ([](ConstNodes n) { return CheckClampBf16(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunClampBf16(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE(kAddBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "AddBf16Vec4Kernel: fused contiguous F32 add + RN BF16 convert; "
                 "paired by lowering",
                 2, ([](ConstNodes n) { return CheckAddBf16(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunAddBf16(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE(kMulAddName, llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "MulAddVec4Kernel: fused contiguous F32 mul + add (fmaf); paired by lowering", 2,
                 ([](ConstNodes n) { return CheckMulAdd(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMulAdd(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE(kConcatSwiGluBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "ConcatDim0SwiGluBf16Vec4Kernel: fused SwiGLU + dim-0 Concat + RN BF16; paired "
                 "by lowering",
                 3, ([](ConstNodes n) { return CheckConcatSwiGluBf16(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunConcatSwiGluBf16(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(
    kConcatVec4Name, llmp::ir::Primitive(llmp::ir::Op::kConcat),
    "ConcatVec4Kernel: flat float4 vectorized F32 dim 0/1/2 concat; paired by lowering", 1,
    ([](ConstNodes n) { return CheckConcatVec4(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunConcatVec4(launch, n[0]); }))

LLMP_GGML_RECIPE(kLnModShiftName, llmp::ir::Fused(llmp::ir::FusedKind::kLayerNormModulateSplit),
                 "LayerNormModulateRows4096Kernel + shift [-> BF16]; paired by lowering", 0,
                 ([](ConstNodes n) {
                   if (n.size() != 2 && n.size() != 3) return CheckLnModShift(nullptr, nullptr);
                   return CheckLnModShift(n[0], n[1], n.size() == 3 ? n[2] : nullptr);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunLnModShift(launch, n[0], n[1], n.size() == 3 ? n[2] : nullptr);
                 }))

LLMP_GGML_RECIPE(kMulAddLnModShiftName,
                 llmp::ir::Fused(llmp::ir::FusedKind::kLayerNormModulateSplit),
                 "MulAddLayerNormModulateShiftRows4096Kernel: fused gated residual + "
                 "LayerNormModulateSplit + shift [-> BF16]; paired by lowering",
                 0, ([](ConstNodes n) {
                   if (n.size() != 4 && n.size() != 5)
                     return CheckMulAddLnModShift(nullptr, nullptr, nullptr, nullptr);
                   return CheckMulAddLnModShift(n[0], n[1], n[2], n[3],
                                                n.size() == 5 ? n[4] : nullptr);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMulAddLnModShift(launch, n[0], n[1], n[2], n[3],
                                              n.size() == 5 ? n[4] : nullptr);
                 }))

LLMP_GGML_RECIPE(kClampRmsNormName, llmp::ir::Primitive(llmp::ir::Op::kRmsNorm),
                 "ClampRmsNormKernel: fused contiguous F32 clamp + RMSNorm [-> weight mul]; "
                 "paired by lowering",
                 0, ([](ConstNodes n) {
                   if (n.size() != 2 && n.size() != 3)
                     return CheckClampRmsNorm(nullptr, nullptr, nullptr);
                   return CheckClampRmsNorm(n[0], n[1], n.size() == 3 ? n[2] : nullptr);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunClampRmsNorm(launch, n[0], n[1], n.size() == 3 ? n[2] : nullptr);
                 }))

LLMP_GGML_RECIPE(kGluClampBf16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "GluClampBf16Vec4Kernel: fused [pre-clamps +] GeGLU/SwiGLU + output clamp + "
                 "RN BF16 convert; paired by lowering",
                 0, ([](ConstNodes n) {
                   if (n.size() == 5) return CheckGluClampBf16(n[0], n[1], n[2], n[3], n[4]);
                   if (n.size() == 3) return CheckGluClampBf16(nullptr, nullptr, n[0], n[1], n[2]);
                   return CheckGluClampBf16(nullptr, nullptr, nullptr, nullptr, nullptr);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   if (n.size() == 5) return RunGluClampBf16(launch, n[0], n[1], n[2], n[3], n[4]);
                   return RunGluClampBf16(launch, nullptr, nullptr, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(kRope2dName, llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "RopeNdKernel: fused [Transpose2d ->] 2-to-4-axis contiguous RoPE "
                 "[-> Permute+Cont | F16 Cpy]; paired by lowering",
                 0, ([](ConstNodes n) {
                   if (n.size() < 2 || n.size() > 6) return CheckRopeNd({}, nullptr, nullptr);
                   const bool has_lead = n.front() != nullptr && n.front()->op == GGML_OP_CONT;
                   const std::size_t first_rope = has_lead ? 1U : 0U;
                   const bool has_tail =
                       n.size() > first_rope + 1U && n.back() != nullptr &&
                       (n.back()->op == GGML_OP_CONT || n.back()->op == GGML_OP_CPY);
                   const std::size_t n_ropes = n.size() - first_rope - (has_tail ? 1U : 0U);
                   return CheckRopeNd(n.subspan(first_rope, n_ropes), has_tail ? n.back() : nullptr,
                                      has_lead ? n.front() : nullptr);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   const bool has_lead =
                       !n.empty() && n.front() != nullptr && n.front()->op == GGML_OP_CONT;
                   const std::size_t first_rope = has_lead ? 1U : 0U;
                   const bool has_tail =
                       n.size() > first_rope + 1U && n.back() != nullptr &&
                       (n.back()->op == GGML_OP_CONT || n.back()->op == GGML_OP_CPY);
                   const std::size_t n_ropes = n.size() - first_rope - (has_tail ? 1U : 0U);
                   return RunRopeNd(launch, n.subspan(first_rope, n_ropes),
                                    has_tail ? n.back() : nullptr, has_lead ? n.front() : nullptr);
                 }))

LLMP_GGML_RECIPE(kQkvBiasRopeName, llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "QkvBiasRopeKernel: fused Q/K optional 1D bias + optional F16->F32 convert + "
                 "single-axis RoPE paired with optional V 1D bias add; paired by lowering",
                 0, ([](ConstNodes n) { return CheckQkvBiasRope(n); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQkvBiasRope(launch, n); }))

LLMP_GGML_RECIPE(kDsv4HcNormF16Name, llmp::ir::Primitive(llmp::ir::Op::kRmsNorm),
                 "HcNormF16Kernel: native 1024-thread flat RMS reduction and F32 scale, then RN "
                 "F16 rows (or the F32 rows) for the HC mix product (experimental)",
                 1, ([](ConstNodes n) { return CheckDsv4HcNormF16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4HcNormF16(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4HcPostExpertsNormF16Name, llmp::ir::Primitive(llmp::ir::Op::kHcPost),
                 "HcPostNormF16Kernel<true>: the ordered six-slot expert reduction and shared add "
                 "formed in the HC post, then F32 streams and F16 (or F32) mix-input rows "
                 "(experimental)",
                 4, ([](ConstNodes n) {
                   return CheckDsv4HcPostExpertsNormF16(n[0], n[1], n[2], n[3]);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunDsv4HcPostExpertsNormF16(launch, n[0], n[1], n[2], n[3]);
                 }))

LLMP_GGML_RECIPE(kDsv4HcPostNormF16Name, llmp::ir::Fused(llmp::ir::FusedKind::kHcNormPost),
                 "HcPostNormF16Kernel: native HC post FMAs into F32 streams, then the native "
                 "flat RMS and RN F16 (or F32) mix-input rows (experimental)",
                 2, ([](ConstNodes n) { return CheckDsv4HcPostNormF16(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunDsv4HcPostNormF16(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kSinkhornPreCorridorName, llmp::ir::Fused(llmp::ir::FusedKind::kSinkhornHcInit),
                 "SinkhornCorridorInit: fused RmsNorm(4W) + fn Split-K/Prefill + Sinkhorn + "
                 "HcPre + RmsNorm(W)*norm producing packed normed, post, and comb outputs",
                 1, ([](ConstNodes n) { return CheckSinkhornCorridor(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSinkhornCorridor(launch, n[0]); }))

LLMP_GGML_RECIPE(kSinkhornPostPreCorridorName,
                 llmp::ir::Fused(llmp::ir::FusedKind::kSinkhornHcPostPre),
                 "SinkhornCorridorPost: fused HcPost + RmsNorm(4W) + fn Split-K/Prefill + "
                 "Sinkhorn + HcPre + RmsNorm(W)*norm producing packed streams, normed, post, "
                 "and comb outputs",
                 1, ([](ConstNodes n) { return CheckSinkhornCorridor(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSinkhornCorridor(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4OutAName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "paid raw-Q8 packing, inverse tail64 RoPE, staged F16/HMMA grouped output-A "
                 "into canonical F32 output; borrowed ds4 numerical core",
                 1, ([](ConstNodes n) { return CheckDsv4OutA(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4OutA(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4OutAFastPackName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "output-A with a coalesced raw-Q8 weight repack (identical bytes), then the same "
                 "staged F16/HMMA grouped product (experimental)",
                 1, ([](ConstNodes n) { return CheckDsv4OutA(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4OutA(launch, n[0], true); }))

LLMP_GGML_RECIPE("ggml.add", llmp::ir::Primitive(llmp::ir::Op::kAdd),
                 "ggml_cuda_op_add: k_bin_bcast<op_add, float, float, float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckBinary(n[0], GGML_OP_ADD); }),
                 ([](LaunchContext& launch, Nodes n) { return Add(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul", llmp::ir::Primitive(llmp::ir::Op::kMul),
                 "ggml_cuda_op_mul: k_bin_bcast<op_mul, float, float, float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckBinary(n[0], GGML_OP_MUL); }),
                 ([](LaunchContext& launch, Nodes n) { return Mul(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat.mmvf", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "ggml_cuda_mul_mat_vec_f: mul_mat_vec_f<T, type_acc, ncols, block, false, false> "
                 "as upstream selects; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckMulMat(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatVecF(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat.mmf", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "ggml_cuda_mul_mat_f: mul_mat_f<T, warp, cols, nwarps, false> as upstream "
                 "selects; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckMulMatF(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatF(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat.cublas", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "GGML's cuBLAS path (mul_mat_cublas.cu): conversions, GemmEx, strided or "
                 "pointer-array batched GEMM on the lent handle, as upstream plans them",
                 1, ([](ConstNodes n) { return CheckMulMatCublasOperands(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatCublas(launch, n[0]); }))

LLMP_GGML_RECIPE(kMulMatCublasQ, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "dequantize to F16/F32 scratch, cuBLAS GEMM", 1,
                 ([](ConstNodes n) { return CheckMulMatCublasQOperands(n[0]); }),
                 ([](LaunchContext& l, Nodes n) { return MulMatCublasQ(l, n[0]); }))

LLMP_GGML_RECIPE(
    "ggml.get_rows", llmp::ir::Primitive(llmp::ir::Op::kGetRows),
    "ggml_cuda_op_get_rows: F32 rows through k_get_rows_float_vec on 16-byte "
    "vectors, aligned rows and at least 128 blocks, else k_get_rows_float; F16 and BF16 rows "
    "through k_get_rows_float<half or nv_bfloat16, float>; I32 rows keep their type; "
    "upstream launch configuration",
    1, ([](ConstNodes n) { return CheckGetRows(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return GetRows(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.set_rows", llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
                 "ggml_cuda_op_set_rows: k_set_rows<float, int64_t, half>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckSetRows(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SetRows(launch, n[0]); }))

LLMP_GGML_RECIPE(kSetRowsGroupedName, llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
                 "two through sixteen independent F32/I64/F16 stores; per-store strides and "
                 "fastdiv; primitive ggml_cuda_cast<half>; stack launch arguments; scratch0",
                 0, (&CheckSetRowsGroup), (&RunSetRowsGroup))

LLMP_GGML_RECIPE("ggml.rope.neox", llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "ggml_cuda_op_rope: rope_neox<true, false, float, float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckRope(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Rope(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.rope_set_rows.fused", llmp::ir::Fused(llmp::ir::FusedKind::kRopeStore),
                 "ggml_cuda_op_rope_fused: rope_neox<true, false, float, half> writing the KV "
                 "destination; upstream launch configuration",
                 2, ([](ConstNodes n) { return CheckRopeSetRows(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return RopeSetRows(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE("ggml.soft_max", llmp::ir::Primitive(llmp::ir::Op::kSoftMax),
                 "ggml_cuda_op_soft_max: soft_max_f32<true, ncols, block, float> for 32 to 4,096 "
                 "columns in powers of two, else soft_max_f32<true, 0, 0, float>, rows in shared "
                 "memory only; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckSoftMax(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SoftMax(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "ggml.cont", llmp::ir::Primitive(llmp::ir::Op::kCont),
    "same-type F32/F16 copies: memcpy, pitched copy, scalar or guarded tiled transpose; "
    "I32 memcpy if contiguous, otherwise owned 64-thread scalar copy",
    1, ([](ConstNodes n) -> std::expected<void, KernelFailure> {
      if (auto checked = CheckCont(n[0]); !checked) {
        return std::unexpected(checked.error());
      }
      return {};
    }),
    ([](LaunchContext& launch, Nodes n) { return Cont(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.swiglu", llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "ggml_cuda_op_swiglu: unary_gated_op_kernel<op_silu, float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckSwiGlu(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SwiGlu(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.geglu", llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "ggml_cuda_op_geglu: unary_gated_op_kernel<op_gelu, float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckGeGlu(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return GeGlu(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.convert", llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "ggml_cuda_cpy scalar contiguous or strided source to packed destination: "
                 "F16/BF16 to F32 or F32 to F16; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckConvert(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Convert(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.flash_attn_ext.vec", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "ggml_cuda_flash_attn_ext_vec_case<64, F16, F16>, forced: "
                 "flash_attn_mask_to_KV_max<ncols> from 1,024 query rows, flash_attn_ext_vec<64, "
                 "1 or 2, F16, F16, false>, flash_attn_combine_results<64> over parallel blocks; "
                 "launch_fattn's launch configuration",
                 1, ([](ConstNodes n) { return CheckFlashAttnVec(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnVec(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat_add.mmvf_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulAdd),
                 "ggml_cuda_mul_mat_vec_f with x_bias, writing the add: mul_mat_vec_f<T, "
                 "type_acc, 1, block, true, false>, the add's precision; upstream launch "
                 "configuration",
                 2, ([](ConstNodes n) { return CheckMulMatVecBias(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatVecBias(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE("ggml.mul_mat_glu.mmvf_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
                 "ggml_cuda_mul_mat_vec_f with gate and SwiGLU, writing the GLU: "
                 "mul_mat_vec_f<T, type_acc, 1, block, true, false>, the GLU's parameters as "
                 "precision; upstream launch configuration",
                 3, ([](ConstNodes n) { return CheckMulMatVecGlu(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatVecGlu(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE("ggml.mul_mat_geglu.mmvf_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
                 "ggml_cuda_mul_mat_vec_f with gate and GELU-tanh GLU, writing the GLU: "
                 "mul_mat_vec_f<T, type_acc, 1, block, true, false>, the GLU's parameters as "
                 "precision; upstream launch configuration",
                 3, ([](ConstNodes n) { return CheckMulMatVecGeGlu(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatVecGeGlu(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE("ggml.mul_mat_glu.mmvq_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
                 "ggml_cuda_mul_mat_vec_q with gate and GLU, writing the GLU: one Q8_1 "
                 "preparation, mul_mat_vec_q<type, 1, has_fusion>; upstream launch configuration",
                 3, ([](ConstNodes n) {
                   if (auto gate = CheckMulMatQ(n[0]); !gate) return gate;
                   return CheckMulMatQ(n[1]);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatVecQGlu(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE("ggml.mul_mat_geglu.mmvq_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
                 "ggml_cuda_mul_mat_vec_q with gate and GELU-tanh GLU, writing the GLU: one Q8_1 "
                 "preparation, mul_mat_vec_q<type, 1, has_fusion>; upstream launch configuration",
                 3, ([](ConstNodes n) {
                   if (auto gate = CheckMulMatQ(n[0]); !gate) return gate;
                   return CheckMulMatQ(n[1]);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatVecQGlu(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE("ggml.mul_mat_glu.mmq_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
                 "ggml_cuda_mul_mat_q with gate and SwiGLU, writing the GLU: one activation "
                 "preparation, mul_mat_q<type, J, false, prec, true>; upstream launch "
                 "configuration",
                 3, ([](ConstNodes n) {
                   if (auto gate = CheckMulMatQ(n[0]); !gate) return gate;
                   return CheckMulMatQ(n[1]);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatQGlu(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE("ggml.mul_mat_geglu.mmq_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
                 "ggml_cuda_mul_mat_q with gate and GELU-tanh GLU, writing the GLU: one "
                 "activation preparation, mul_mat_q<type, J, false, prec, true>; upstream launch "
                 "configuration",
                 3, ([](ConstNodes n) {
                   if (auto gate = CheckMulMatQ(n[0]); !gate) return gate;
                   return CheckMulMatQ(n[1]);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatQGlu(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE("ggml.mul_mat_add.mmq", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulAdd),
                 "dense MMQ product with fused F32 residual add in write-back", 2,
                 ([](ConstNodes n) { return CheckMulMatQAdd(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatQAdd(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE("ggml.glu_mul_mat.mmq", llmp::ir::Fused(llmp::ir::FusedKind::kGluMatMul),
                 "dense MMQ product with GLU fused into quantize_mmq_q8_1", 2,
                 ([](ConstNodes n) { return CheckGluMulMatQ(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return GluMulMatQ(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE("ggml.glu_mul_mat_add.mmq", llmp::ir::Fused(llmp::ir::FusedKind::kGluMatMul),
                 "dense MMQ product with GLU fused into quantize_mmq_q8_1 and residual add", 3,
                 ([](ConstNodes n) { return CheckGluMulMatQ(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return GluMulMatQ(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(
    "llmp.mul_mat_glu.mmq_fused_q8_d4", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
    "dense fused gate/up/GLU writing D4 block_q8_1_mmq directly into glu", 3, ([](ConstNodes n) {
      if (auto gate = CheckMulMatQ(n[0]); !gate) return gate;
      return CheckMulMatQ(n[1]);
    }),
    ([](LaunchContext& launch, Nodes n) { return MulMatQGluQ8(launch, n[0], n[1], n[2], 0); }))

LLMP_GGML_RECIPE(
    "llmp.mul_mat_glu.mmq_fused_q8_ds4", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
    "dense fused gate/up/GLU writing DS4 block_q8_1_mmq directly into glu", 3, ([](ConstNodes n) {
      if (auto gate = CheckMulMatQ(n[0]); !gate) return gate;
      return CheckMulMatQ(n[1]);
    }),
    ([](LaunchContext& launch, Nodes n) { return MulMatQGluQ8(launch, n[0], n[1], n[2], 1); }))

LLMP_GGML_RECIPE(
    "llmp.mul_mat_glu.mmq_fused_q8_d2s6", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
    "dense fused gate/up/GLU writing D2S6 block_q8_1_mmq directly into glu", 3, ([](ConstNodes n) {
      if (auto gate = CheckMulMatQ(n[0]); !gate) return gate;
      return CheckMulMatQ(n[1]);
    }),
    ([](LaunchContext& launch, Nodes n) { return MulMatQGluQ8(launch, n[0], n[1], n[2], 2); }))

LLMP_GGML_RECIPE("llmp.mul_mat.mmq_prequant", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "dense MMQ product consuming prequantized block_q8_1_mmq activation", 1,
                 ([](ConstNodes n) { return CheckMulMatQPrequant(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatQPrequant(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "llmp.mul_mat_add.mmq_prequant", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulAdd),
    "dense MMQ product consuming prequantized block_q8_1_mmq activation + residual add", 2,
    ([](ConstNodes n) { return CheckMulMatQPrequant(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) { return MulMatQPrequant(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE("ggml.mul_mat.mmvq", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "ggml_cuda_mul_mat_vec_q: quantize_row_q8_1_cuda, then mul_mat_vec_q<type, "
                 "ncols_dst> as upstream selects; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckMulMatQ(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatVecQ(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat.mmq", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "ggml_cuda_mul_mat_q: quantize_mmq_q8_1_cuda (or the native FP4 quantization for "
                 "MXFP4 on Blackwell), then mul_mat_q<type, J, fallback> with J and stream-k as "
                 "upstream selects, and its fixup; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckMulMatQ(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatQ(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat.fwht", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "ggml_cuda_op_fwht for GGML_HINT_SRC0_IS_HADAMARD: fwht_cuda<n>, the weights "
                 "never read; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckMulMatHadamard(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatHadamard(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "ggml.mul_mat_id.mmvq", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
    "ggml_cuda_mul_mat_vec_q with ids: quantize_row_q8_1_cuda, then mul_mat_vec_q<type, "
    "tokens> over each token's selected experts; upstream launch configuration",
    1, ([](ConstNodes n) { return CheckMulMatIdQ(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return MulMatVecQ(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat_id.mmq", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "ggml_cuda_mul_mat_q with ids: ggml_cuda_launch_mm_ids_helper, the activations "
                 "quantized (or scattered) per selected expert, then mul_mat_q<type, J, fallback> "
                 "over each expert's tokens and its fixup; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckMulMatIdQ(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatQ(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_pair", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "two ordinary MMQ expert products sharing one routing map and type-specific "
                 "Q8 preparation, preserving each weight/output stride and sequential fixup",
                 2, ([](ConstNodes n) { return CheckMulMatIdQPair(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatIdQPair(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_compact", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "ordinary non-FP4 MMQ preparation and inner product with a device-built "
                 "expert-major tile list; original weight/output strides and Q8 arithmetic",
                 1, ([](ConstNodes n) { return CheckMulMatIdQCompact(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatIdQCompact(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.q2_d2r", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "ds4 down_q2k_d2r_kernel<64,64,raw>: 128x64 tiles; native maps/Q8 D2S6; raw Q2_K",
                 1, ([](ConstNodes n) { return CheckMulMatIdQ2D2r(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatIdQ2D2r(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_pair_compact", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "two ordinary non-FP4 MMQ inner products sharing routing and Q8 preparation, "
                 "each launched with a device-built expert-major tile list",
                 2, ([](ConstNodes n) { return CheckMulMatIdQPair(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatIdQPair(launch, n[0], n[1], true);
                 }))

LLMP_GGML_RECIPE("llmp.mul_mat.mmq_pair_dense", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "two dense MMQ products of one block-quantized non-FP4 type sharing one Q8_1 "
                 "quantization of their activation (experimental)",
                 2, ([](ConstNodes n) { return CheckMulMatQPairDense(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatQPairDense(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_pair_glu", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "GB10 IQ2 occupancy-two compact pair, gate first, up write-back storing "
                 "swiglu_clamp(gate, up) (experimental)",
                 3, ([](ConstNodes n) { return CheckMulMatIdQPairGlu(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatIdQPairGlu(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_pair_glu_q8", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "the activation write-back pair, its activation stored as the down product's "
                 "D2S6 Q8_1 (or MXFP8) MMQ input at sorted columns (experimental)",
                 3, ([](ConstNodes n) { return CheckMulMatIdQPairGlu(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatIdQPairGluQ8(launch, n[0], n[1], n[2], PairGluQ8Layout::kD2S6);
                 }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_pair_glu_q8_d4", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "the activation write-back pair, its activation stored as the down product's "
                 "D4 Q8_1 MMQ input at sorted columns",
                 3, ([](ConstNodes n) { return CheckMulMatIdQPairGlu(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatIdQPairGluQ8(launch, n[0], n[1], n[2], PairGluQ8Layout::kD4);
                 }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_pair_glu_q8_ds4",
                 llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "the activation write-back pair, its activation stored as the down product's "
                 "DS4 Q8_1 MMQ input at sorted columns",
                 3, ([](ConstNodes n) { return CheckMulMatIdQPairGlu(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatIdQPairGluQ8(launch, n[0], n[1], n[2], PairGluQ8Layout::kDS4);
                 }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_compact_relu2_q8",
                 llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "compact IQ2_XXS occupancy-two J64 expert product with fused relu2 and D4 Q8_1 "
                 "write-back at sorted columns",
                 2, ([](ConstNodes n) { return CheckMulMatIdQCompactRelu2(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatIdQCompactRelu2Q8(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmq_compact_prequant",
                 llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "compact MMQ over a pre-quantized Q8_1 activation write-back (D2S6 or D4), "
                 "unquantized here",
                 1, ([](ConstNodes n) { return CheckMulMatIdQCompactPrequant(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatIdQCompactPrequant(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("ggml.sub", llmp::ir::Primitive(llmp::ir::Op::kSub),
                 "ggml_cuda_op_sub: k_bin_bcast<op_sub, float, float, float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckBinary(n[0], GGML_OP_SUB); }),
                 ([](LaunchContext& launch, Nodes n) { return Sub(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.div", llmp::ir::Primitive(llmp::ir::Op::kDiv),
                 "ggml_cuda_op_div: k_bin_bcast<op_div, float, float, float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckBinary(n[0], GGML_OP_DIV); }),
                 ([](LaunchContext& launch, Nodes n) { return Div(launch, n[0]); }))

LLMP_GGML_RECIPE(kConv2dTiledF32, llmp::ir::Primitive(llmp::ir::Op::kConv2d),
                 "workspace-derived stripes: pinned F32 im2col, cuBLAS, packed transpose and "
                 "pitched scatter; 64 MiB scratch target; experimental exact-shape opt-in",
                 1, ([](ConstNodes n) -> std::expected<void, KernelFailure> {
                   auto checked = CheckConv2dTiledF32(n[0]);
                   if (!checked) return std::unexpected(checked.error());
                   return {};
                 }),
                 ([](LaunchContext& launch, Nodes n) { return Conv2dTiledF32(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.conv2d.f32", llmp::ir::Primitive(llmp::ir::Op::kConv2d),
                 "ggml_cuda_op_conv2d_direct (patch 0033) F32 WHCN; unchanged pinned direct kernel",
                 1, ([](ConstNodes n) { return CheckConv2dF32(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Conv2dF32(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kConv2dStridedName, llmp::ir::Primitive(llmp::ir::Op::kConv2d),
    "F32 output, F32 accumulation, stride-aware on-chip F32/BF16 kernel and bias reads", 1,
    ([](ConstNodes n) { return CheckConv2dStrided(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return Conv2dStrided(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.upsample.nearest", llmp::ir::Primitive(llmp::ir::Op::kUpsample),
                 "ggml_cuda_op_upscale nearest2 WHCN; unchanged pinned launch configuration", 1,
                 ([](ConstNodes n) { return CheckUpsampleNearest(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return UpsampleNearest(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.pad", llmp::ir::Primitive(llmp::ir::Op::kPad),
                 "ggml_cuda_op_pad: pad_f32 zeros, not circular, any F32 source strides; "
                 "upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckPad(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Pad(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.pad_reflect_1d", llmp::ir::Primitive(llmp::ir::Op::kPad),
                 "ggml_cuda_op_pad_reflect_1d: pad_reflect_1d_kernel_f32, axis 0; upstream "
                 "launch configuration",
                 1, ([](ConstNodes n) { return CheckPadReflect1d(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return PadReflect1d(launch, n[0]); }))

LLMP_GGML_RECIPE(kConv1dDirectName, llmp::ir::Primitive(llmp::ir::Op::kConv1d),
                 "llmpalooza direct 1-D convolution: a thread an output, F32/F16/BF16 weight "
                 "and bias reads in place, F32 FMA over the group's channels then taps",
                 1, ([](ConstNodes n) { return CheckConv1dDirect(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunConv1dDirect(launch, n[0]); }))

LLMP_GGML_RECIPE(kConvTranspose1dName, llmp::ir::Primitive(llmp::ir::Op::kConvTranspose1d),
                 "llmpalooza transposed 1-D convolution as a gather: a thread an output, the "
                 "reaching taps in order, F32 FMA over the group's inputs, weights read in place",
                 1, ([](ConstNodes n) { return CheckConvTranspose1d(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunConvTranspose1d(launch, n[0]); }))

LLMP_GGML_RECIPE(kConv1dGemmName, llmp::ir::Primitive(llmp::ir::Op::kConv1d),
                 "llmpalooza implicit-GEMM 1-D convolution: a block a 64-channel x 128-position "
                 "tile, the group's channels times taps gathered into shared memory, F32 FMA",
                 1, ([](ConstNodes n) { return CheckConv1dGemm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunConv1dGemm(launch, n[0]); }))

LLMP_GGML_RECIPE(kConvTranspose1dGemmName, llmp::ir::Primitive(llmp::ir::Op::kConvTranspose1d),
                 "llmpalooza polyphase transposed 1-D convolution: one implicit GEMM an output "
                 "phase over the taps reaching it, 64 x 128 tiles, F32 FMA, weights read in place",
                 1, ([](ConstNodes n) { return CheckConvTranspose1dGemm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunConvTranspose1dGemm(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kLstmName, llmp::ir::Fused(llmp::ir::FusedKind::kLstm),
                 "llmpalooza LSTM direction: a block a sequence, a warp a gate row's F32 "
                 "recurrent product and warp sum, PyTorch's i, f, g, o cell update in F32",
                 1, ([](ConstNodes n) { return CheckLstm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunLstm(launch, n[0]); }))

LLMP_GGML_RECIPE(kInstanceNormAffineName, llmp::ir::Fused(llmp::ir::FusedKind::kInstanceNormAffine),
                 "llmpalooza fused 1-D instance norm with (gamma_bias + gamma) * norm + beta", 1,
                 ([](ConstNodes n) { return CheckInstanceNormAffine(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunInstanceNormAffine(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kSnakeAlphaName, llmp::ir::Fused(llmp::ir::FusedKind::kSnakeAlpha),
                 "llmpalooza fused Snake1D activation: x + sin(alpha * x)^2 / alpha", 1,
                 ([](ConstNodes n) { return CheckSnakeAlpha(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSnakeAlpha(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kSnakeBetaName, llmp::ir::Fused(llmp::ir::FusedKind::kSnakeBeta),
    "llmpalooza fused SnakeBeta activation: x + sin(exp(alpha) * x)^2 / (exp(beta) + 1e-9)", 1,
    ([](ConstNodes n) { return CheckSnakeBeta(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunSnakeBeta(launch, n[0]); }))

LLMP_GGML_RECIPE(kWeightNormName, llmp::ir::Fused(llmp::ir::FusedKind::kWeightNorm),
                 "llmpalooza fused PyTorch weight_norm(dim=0): v * (g / ||v||_2)", 1,
                 ([](ConstNodes n) { return CheckWeightNorm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunWeightNorm(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.scale", llmp::ir::Primitive(llmp::ir::Op::kScale),
                 "ggml_cuda_op_scale: scale_f32; upstream launch configuration", 1,
                 ([](ConstNodes n) { return CheckScale(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Scale(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "ggml.unary", llmp::ir::Primitive(llmp::ir::Op::kUnary),
    "ggml_cuda_op_<function> for abs, sgn, neg, silu, GELU-tanh, tanh, relu, sigmoid, exp, "
    "softplus, sqrt, sin and cos: unary_op_kernel<op_<function>, float>; upstream launch "
    "configuration",
    1, ([](ConstNodes n) { return CheckUnary(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return Unary(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.clamp", llmp::ir::Primitive(llmp::ir::Op::kClamp),
                 "ggml_cuda_op_clamp: op_clamp_kernel<float>; upstream launch configuration", 1,
                 ([](ConstNodes n) { return CheckClamp(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Clamp(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.fill", llmp::ir::Primitive(llmp::ir::Op::kFill),
                 "ggml_cuda_op_fill: fill_kernel<float or half>; upstream launch configuration", 1,
                 ([](ConstNodes n) { return CheckFill(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Fill(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.repeat", llmp::ir::Primitive(llmp::ir::Op::kRepeat),
                 "ggml_cuda_op_repeat: k_bin_bcast<op_repeat, float, float, float>; upstream "
                 "launch configuration",
                 1, ([](ConstNodes n) { return CheckRepeat(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Repeat(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.concat", llmp::ir::Primitive(llmp::ir::Op::kConcat),
                 "ggml_cuda_op_concat: concat_cont<T, dim> per sample for contiguous operands, two "
                 "copies along the samples, else concat_non_cont<T, dim>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckConcat(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Concat(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.sum_rows", llmp::ir::Primitive(llmp::ir::Op::kSumRows),
                 "ggml_cuda_op_sum_rows: reduce_rows_f32<false>, 512 threads per row below two "
                 "rows per multiprocessor, else 32 or 128; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckSumRows(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SumRows(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.argsort.bitonic", llmp::ir::Primitive(llmp::ir::Op::kArgsort),
                 "ggml_cuda_op_argsort for rows of at most 1,024 that fit shared memory: "
                 "k_argsort_f32_i32<order>; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckArgsort(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Argsort(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "ggml.top_k.radix", llmp::ir::Primitive(llmp::ir::Op::kTopK),
    "ggml_cuda_op_top_k without CUB: top_k_radix_cuda (8-bit radix select, unordered) "
    "for rows over 1,024, else k_argsort_f32_i32<DESC> and a pitched copy of the first "
    "k; upstream launch configuration",
    1, ([](ConstNodes n) { return CheckTopK(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return TopK(launch, n[0]); }))

LLMP_GGML_RECIPE(kStableTopKName, llmp::ir::Primitive(llmp::ir::Op::kTopK),
                 "VisibleTopKKernel with every cell visible (a 512-thread block a row, or "
                 "two stages for up to 8 rows past 2,048 cells): four-pass radix select over "
                 "per-warp histograms, ties to the lower index, ascending IDs",
                 1, ([](ConstNodes n) { return CheckStableTopK(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunStableTopK(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.swiglu_clamp", llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "ggml_cuda_op_swiglu_clamp: swiglu_clamp_kernel<float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckSwiGluClamp(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SwiGluClamp(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.add_id", llmp::ir::Fused(llmp::ir::FusedKind::kAddId),
                 "ggml_cuda_op_add_id: add_id_kernel, a row a block (U by T), up to 768 "
                 "threads; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckAddId(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return AddId(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.swiglu_oai", llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "ggml_cuda_op_swiglu_oai: swiglu_oai_kernel<float>; upstream launch "
                 "configuration",
                 1, ([](ConstNodes n) { return CheckSwiGluOai(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SwiGluOai(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.rope.ext", llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "ggml_cuda_op_rope or ggml_cuda_op_rope_back: rope_norm, rope_neox or rope_multi "
                 "<forward, false, float, float> by the node's mode, with its offset and YaRN; "
                 "upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckRopeExt(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RopeExt(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.get_rows.ext", llmp::ir::Primitive(llmp::ir::Op::kGetRows),
                 "ggml_cuda_op_get_rows: k_get_rows<qk, qr, dequantize> for Q8_0, k_get_rows_kq<"
                 "dequantize_type> for the k- and i-quants and MXFP4, k_get_rows_float<int32_t, "
                 "int32_t> for I32; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckGetRowsExt(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return GetRowsExt(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.set_rows.ext", llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
                 "ggml_cuda_op_set_rows: k_set_rows<src, I32 or I64, dst> for F32 into F32 or F16 "
                 "and F16 into F16; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckSetRowsExt(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SetRowsExt(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "ggml.ssm_conv", llmp::ir::Primitive(llmp::ir::Op::kSsmConv),
    "ggml_cuda_op_ssm_conv unfused: ssm_conv_f32<false, 128, conv> up to 32 tokens, "
    "else ssm_conv_long_token_f32<false, 128, conv, 32>; upstream launch configuration",
    1, ([](ConstNodes n) { return CheckSsmConv(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return SsmConv(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.gated_delta_net", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet),
                 "ggml_cuda_op_gated_delta_net: gated_delta_net_cuda<S, KDA, snapshots>; upstream "
                 "launch configuration",
                 1, ([](ConstNodes n) { return CheckGatedDeltaNet(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return GatedDeltaNet(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "ggml.lightning_indexer.wmma", llmp::ir::Primitive(llmp::ir::Op::kIndexScore),
    "ggml_cuda_lightning_indexer on tensor cores: lightning_indexer_kernel_wmma<8, 32, "
    "128, heads, F16>; upstream launch configuration",
    1, ([](ConstNodes n) { return CheckLightningIndexer(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return LightningIndexer(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.hc_comb", llmp::ir::Primitive(llmp::ir::Op::kHcMix),
                 "ggml_cuda_op_dsv4_hc_comb: dsv4_hc_comb_f32; upstream launch configuration", 1,
                 ([](ConstNodes n) { return CheckHcComb(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return HcComb(launch, n[0]); }))

LLMP_GGML_RECIPE(kSinkhornName, llmp::ir::Primitive(llmp::ir::Op::kHcMix),
                 "SinkhornKernel: one CTA per matrix, funded output scratch, ordered axes", 1,
                 ([](ConstNodes n) { return CheckSinkhorn(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSinkhorn(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.hc_pre", llmp::ir::Primitive(llmp::ir::Op::kHcPre),
                 "ggml_cuda_op_dsv4_hc_pre: dsv4_hc_pre_f32; upstream launch configuration", 1,
                 ([](ConstNodes n) { return CheckHcPre(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return HcPre(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.hc_post", llmp::ir::Primitive(llmp::ir::Op::kHcPost),
                 "ggml_cuda_op_dsv4_hc_post: dsv4_hc_post_f32; upstream launch configuration", 1,
                 ([](ConstNodes n) { return CheckHcPost(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return HcPost(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.flash_attn_ext.vec_d256", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "pinned D256/F16 vector attention, exact GQA2; parallel split and original fixup",
                 1, ([](ConstNodes n) { return CheckFlashAttnVec256(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnVec256(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.flash_attn_ext.mma_gqa2", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "pinned D256/group2 MMA, query tiles4/8/16/32; dense mask and stream-k fixup", 1,
                 ([](ConstNodes n) { return CheckFlashAttnMmaGqa2(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnMmaGqa2(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "ggml.flash_attn_ext.mma", llmp::ir::Primitive(llmp::ir::Op::kAttention),
    "ggml_cuda_flash_attn_ext_mma_f16_case<D, D, 1, 2, 4 or 8, 8> for D 256 and 512 as "
    "switch_ncols1 picks, the sparse gather at D 512 as upstream decides, launch_fattn "
    "with stream-k and its fixup; upstream launch configuration",
    1, ([](ConstNodes n) { return CheckFlashAttnMma(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return FlashAttnMma(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mqa.hca_tokentile", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "ds4 attention_tokentile_hmma_kernel: four tokens/G8, M32/R32, 16 warps; "
                 "F32 Q rounded to F16, original F32 QK/softmax/PV accumulation and F16 "
                 "probabilities; native F16 ring mirror and original dense causal records",
                 1, ([](ConstNodes n) { return CheckDsv4HcaTokentile(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return Dsv4HcaTokentile(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.flash_attn_ext.mma_wide", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "explicit sparse query-union choice at D256/512, one or eight query columns; "
                 "original per-query masks and F16 KV, stream-k with fixup",
                 1, ([](ConstNodes n) { return CheckFlashAttnMma(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnMma(launch, n[0], true); }))

LLMP_GGML_RECIPE(kAttentionF32, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "original F32 MHA and additive mask, privately F16-packed/padded; existing "
                 "D128 MMA with F32 accumulation/output, qualified finite F16 operand range",
                 1, ([](ConstNodes n) -> std::expected<void, KernelFailure> {
                   auto checked = CheckAttentionF32(n[0]);
                   if (!checked) return std::unexpected(checked.error());
                   return {};
                 }),
                 ([](LaunchContext& launch, Nodes n) { return AttentionF32(launch, n[0]); }))

LLMP_GGML_RECIPE(kAttentionF32D64, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "exact F32 online-softmax flash attention at D64, optional F32 mask, MHA/GQA", 1,
                 ([](ConstNodes n) { return CheckAttentionF32D64(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return AttentionF32D64(launch, n[0]); }))

LLMP_GGML_RECIPE(kAttentionF16KvD64, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "split-K 128-bit vectorized F16-KV D=64 single-query decode attention", 1,
                 ([](ConstNodes n) { return CheckAttentionF16KvD64(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return AttentionF16KvD64(launch, n[0]); }))

LLMP_GGML_RECIPE(kAttentionTf32, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "TF32 Tensor Core flash attention at D64/72/80/88/96/112/128, F32 online softmax "
                 "and F32 or fused BF16 output, optional F32 mask, batched MHA/GQA",
                 0, ([](ConstNodes n) {
                   if (n.size() != 1 && n.size() != 2) return CheckAttentionTf32(nullptr);
                   return CheckAttentionTf32(n[0], n.size() == 2 ? n[1] : nullptr);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return AttentionTf32(launch, n[0], n.size() == 2 ? n[1] : nullptr);
                 }))

LLMP_GGML_RECIPE(
    kFlashAttnFa2Name, llmp::ir::Primitive(llmp::ir::Op::kAttention),
    "FlashAttention-2's forward (vLLM's build) at D64/96/128/256/512, any GQA, F32/F16 Q, "
    "F16 K/V, analytical or 2D F16 mask classified per tile pair (hidden tiles skipped), "
    "optional sinks, F32/BF16/F16 output",
    1, ([](ConstNodes n) { return CheckFlashAttnFa2(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return FlashAttnFa2(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnFa2OutName, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "FlashAttention-2's forward with direct BF16/F16 output epilogue fused with "
                 "trailing conversion",
                 2, ([](ConstNodes n) { return CheckFlashAttnFa2Out(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return FlashAttnFa2Out(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kFlashAttnFa2F16QName, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "FlashAttention-2's forward reading packed F16 Q from producer buffer", 1,
                 ([](ConstNodes n) { return CheckFlashAttnFa2F16Q(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnFa2F16Q(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnFa2F16QOutName, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "FlashAttention-2's forward reading packed F16 Q with direct BF16/F16 output "
                 "epilogue",
                 2, ([](ConstNodes n) { return CheckFlashAttnFa2F16QOut(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return FlashAttnFa2F16QOut(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(
    "ggml.flash_attn_ext.mma_common", llmp::ir::Primitive(llmp::ir::Op::kAttention),
    "upstream group-one MMA at D64/72/80/96/112/128/192, F16 KV, mask or none, arbitrary GQA; "
    "D256 at one query head a KV head (query tiles 32/64); query tiles8/32 (D128 "
    "retains8/16/32/64), "
    "original stream-k fixup",
    1, ([](ConstNodes n) { return CheckFlashAttnMmaCommon(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return FlashAttnMmaCommon(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.flash_attn_ext.mma_mla", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "absorbed MLA MMA for D576/512, NoPE D512/512 (V read from K's tile), and "
                 "D320/256, F16 KV and mask; warp-grouped split-KV MMA on Ampere+ (all rows for "
                 "NoPE D512/512, 1..4 rows for D576/320) with early skip of all-masked tiles",
                 1, ([](ConstNodes n) { return CheckFlashAttnMmaMla(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnMmaMla(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.flash_attn_ext.vec_common", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "upstream F16 vector attention at D64/128/192, padded KV, masks and arbitrary GQA",
                 1, ([](ConstNodes n) { return CheckFlashAttnVecCommon(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnVecCommon(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.flash_attn_ext.mma_d128", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 8, 16, 32 or 64, 1> as "
                 "switch_ncols1 picks, no mask, launch_fattn with stream-k and its fixup; upstream "
                 "launch configuration",
                 1, ([](ConstNodes n) { return CheckFlashAttnMma128(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnMma128(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mxfp8.mul_mat_vec", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "Mxfp8Gemv<columns 1-8, rows 1/4/2 a warp>: each row's sums as one warp a row's, "
                 "16-code vectors, F32 block sums; PDL, the first weights prefetched into L2",
                 1, ([](ConstNodes n) { return CheckMxfp8MulMatVec(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8MulMatVec(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mxfp8.mul_mat_vec_siblings",
                 llmp::ir::Fused(llmp::ir::FusedKind::kMxfp8SiblingProducts),
                 "Mxfp8GemvSiblings<columns 1-8, rows 1/2/4, warps 4>: horizontal sibling MXFP8 "
                 "multi-projection GEMV with PDL (bit-identical to llmp.mxfp8.mul_mat_vec)",
                 1, ([](ConstNodes n) { return CheckMxfp8Siblings(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8Siblings(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mxfp8.mul_mat_vec.r1_w4", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "Mxfp8Gemv<columns 1-8, rows 1, warps 4>; ordered F32 sums and PDL; "
                 "GB10 CTA-occupancy preference, all valid K/N; schedule policy v1",
                 1, ([](ConstNodes n) {
                   return CheckMxfp8MulMatVec(n[0], Mxfp8VecSchedule::kRows1Warps4);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMxfp8MulMatVec(launch, n[0], Mxfp8VecSchedule::kRows1Warps4);
                 }))

LLMP_GGML_RECIPE("llmp.mxfp8.mul_mat_vec.r2_w4", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "Mxfp8Gemv<columns 1-8, rows 2, warps 4>; ordered F32 sums and PDL; "
                 "GB10 CTA-occupancy preference, all valid K/N; schedule policy v1",
                 1, ([](ConstNodes n) {
                   return CheckMxfp8MulMatVec(n[0], Mxfp8VecSchedule::kRows2Warps4);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMxfp8MulMatVec(launch, n[0], Mxfp8VecSchedule::kRows2Warps4);
                 }))

LLMP_GGML_RECIPE("llmp.mxfp8.mul_mat_vec.r4_w4", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "Mxfp8Gemv<columns 1-8, rows 4, warps 4>; ordered F32 sums and PDL; "
                 "GB10 CTA-occupancy preference, all valid K/N; schedule policy v1",
                 1, ([](ConstNodes n) {
                   return CheckMxfp8MulMatVec(n[0], Mxfp8VecSchedule::kRows4Warps4);
                 }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMxfp8MulMatVec(launch, n[0], Mxfp8VecSchedule::kRows4Warps4);
                 }))

LLMP_GGML_RECIPE("llmp.nvfp4.get_rows", llmp::ir::Primitive(llmp::ir::Op::kGetRows),
                 "Nvfp4RowsKernel: a block an id, a thread a value", 1,
                 ([](ConstNodes n) { return CheckNvfp4Rows(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunNvfp4Rows(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.qrows.get_rows", llmp::ir::Primitive(llmp::ir::Op::kGetRows),
                 "QRowsKernel<type>: a block an id, a thread a value, GGML's dequantize.cuh", 1,
                 ([](ConstNodes n) { return CheckQRows(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQRows(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.hc.combine", llmp::ir::Fused(llmp::ir::FusedKind::kHcCombine),
                 "HcCombineKernel: four columns a thread", 1,
                 ([](ConstNodes n) { return CheckHcCombine(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunHcCombine(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kHcCombineBf16OutName, llmp::ir::Fused(llmp::ir::FusedKind::kHcCombine),
    "HcCombineKernel(bf16_out): four columns a thread, writing compact BF16 HC streams", 1,
    ([](ConstNodes n) { return CheckHcCombine(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcCombineEx(launch, n[0], false, true); }))

LLMP_GGML_RECIPE(
    kHcCombineBf16Name, llmp::ir::Fused(llmp::ir::FusedKind::kHcCombine),
    "HcCombineKernel(bf16): four columns a thread, reading/writing compact BF16 HC streams", 1,
    ([](ConstNodes n) { return CheckHcCombine(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcCombineEx(launch, n[0], true, true); }))

LLMP_GGML_RECIPE(kHcCombineBf16InName, llmp::ir::Fused(llmp::ir::FusedKind::kHcCombine),
                 "HcCombineKernel(bf16_in): four columns a thread, reading compact BF16 HC streams",
                 1, ([](ConstNodes n) { return CheckHcCombine(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunHcCombineEx(launch, n[0], true, false);
                 }))

LLMP_GGML_RECIPE("llmp.ple.mix", llmp::ir::Fused(llmp::ir::FusedKind::kPleMix),
                 "PleNormGateKernel + PleConvResidualKernel + PleHistoryUpdateKernel: fused PLE "
                 "grouped RMSNorms, signed-sqrt sigmoid gate, causal depthwise conv, residual add "
                 "and in-place history update",
                 1, ([](ConstNodes n) { return CheckPleMix(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunPleMix(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.hc.norm", llmp::ir::Fused(llmp::ir::FusedKind::kHcNorm),
                 "HcNormKernel or HcNormWideKernel<F32 or BF16>: GGML 256/1024-thread RMS "
                 "reduction; bounded grids and signed-wide indices for general extents",
                 1, ([](ConstNodes n) { return CheckHcNorm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunHcNorm(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kHcNormBf16InName, llmp::ir::Fused(llmp::ir::FusedKind::kHcNorm),
    "HcNormBf16InKernel<F32 or BF16>: vectorized RMSNorm reading compact BF16 HC streams", 1,
    ([](ConstNodes n) { return CheckHcNormBf16In(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcNormEx(launch, n[0], true); }))

LLMP_GGML_RECIPE("llmp.hc.mix", llmp::ir::Primitive(llmp::ir::Op::kHcPre),
                 "HcMixKernel or HcMixWideKernel: GGML 256/1024-thread RMS per stream, ordered "
                 "F32 folding, eight resident scales per chunk for general stream counts",
                 1, ([](ConstNodes n) { return CheckHcMix(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunHcMix(launch, n[0]); }))

LLMP_GGML_RECIPE(kHcMixBf16InName, llmp::ir::Fused(llmp::ir::FusedKind::kHcFold),
                 "HcMixVecKernel<true>: vectorized HC mix reading compact BF16 HC streams", 1,
                 ([](ConstNodes n) { return CheckHcMixBf16In(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunHcMixEx(launch, n[0], true); }))

LLMP_GGML_RECIPE("llmp.moe.glu", llmp::ir::Fused(llmp::ir::FusedKind::kMoeGlu),
                 "MoeGluKernel: four columns a thread", 1,
                 ([](ConstNodes n) { return CheckMoeGlu(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeGlu(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.moe.combine", llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
                 "MoeCombineKernel: four columns a thread, experts in order", 1,
                 ([](ConstNodes n) { return CheckMoeCombine(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeCombine(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kMoeCombineAddName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "MoeCombineKernel<true>: register-fused MoE combine + residual add in one DRAM write", 2,
    ([](ConstNodes n) { return CheckMoeCombineAdd(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) { return RunMoeCombineAdd(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE(kMoeCombineHcName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
                 "MoeCombineHcKernel: register-fused MoE combine + HC combine in one launch", 2,
                 ([](ConstNodes n) { return CheckMoeCombineHc(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMoeCombineHc(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(
    kMoeCombineHcBf16OutName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "MoeCombineHcKernel(bf16_out): register-fused MoE combine + HC combine writing compact BF16 HC "
    "streams",
    2, ([](ConstNodes n) { return CheckMoeCombineHc(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) {
      return RunMoeCombineHcEx(launch, n[0], n[1], false, true);
    }))

LLMP_GGML_RECIPE(
    kMoeCombineHcBf16Name, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "MoeCombineHcKernel(bf16): register-fused MoE combine + HC combine reading/writing compact "
    "BF16 HC streams",
    2, ([](ConstNodes n) { return CheckMoeCombineHc(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) {
      return RunMoeCombineHcEx(launch, n[0], n[1], true, true);
    }))

LLMP_GGML_RECIPE(
    kMoeCombineHcBf16InName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "MoeCombineHcKernel(bf16_in): register-fused MoE combine + HC combine reading compact BF16 HC "
    "streams",
    2, ([](ConstNodes n) { return CheckMoeCombineHc(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) {
      return RunMoeCombineHcEx(launch, n[0], n[1], true, false);
    }))

LLMP_GGML_RECIPE(
    kMoeCombineHcPrepName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "MoeCombineHcPrepFastKernel: register-fused MoE combine + 4-stream HcPrepFast in one launch", 2,
    ([](ConstNodes n) { return CheckMoeCombineHcPrep(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) {
      return RunMoeCombineHcPrepEx(launch, n[0], n[1], false, false);
    }))

LLMP_GGML_RECIPE(
    kMoeCombineHcPrepBf16OutName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "MoeCombineHcPrepFastKernel(bf16_out): fused MoE combine + HcPrepFast writing compact BF16 HC "
    "streams",
    2, ([](ConstNodes n) { return CheckMoeCombineHcPrep(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) {
      return RunMoeCombineHcPrepEx(launch, n[0], n[1], false, true);
    }))

LLMP_GGML_RECIPE(
    kMoeCombineHcPrepBf16Name, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "MoeCombineHcPrepFastKernel(bf16): fused MoE combine + HcPrepFast with compact BF16 HC streams",
    2, ([](ConstNodes n) { return CheckMoeCombineHcPrep(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) {
      return RunMoeCombineHcPrepEx(launch, n[0], n[1], true, true);
    }))

LLMP_GGML_RECIPE(
    kMoeCombineHcPrepBf16InName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "MoeCombineHcPrepFastKernel(bf16_in): fused MoE combine + HcPrepFast reading compact BF16 HC "
    "streams",
    2, ([](ConstNodes n) { return CheckMoeCombineHcPrep(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) {
      return RunMoeCombineHcPrepEx(launch, n[0], n[1], true, false);
    }))

LLMP_GGML_RECIPE(
    kHcCorridorTiledName, llmp::ir::Fused(llmp::ir::FusedKind::kHcPrep),
    "L2-resident sub-chunk strip-mined HC corridor ([MoeCombine+]HcPrep -> hc_down -> HcLo -> "
    "MatMulHcFold | hc_up + HcMixBf16)",
    0, ([](ConstNodes n) { return CheckHcCorridorTiled(n, false, false); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcCorridorTiledEx(launch, n, false, false); }))

LLMP_GGML_RECIPE(kHcCorridorTiledBf16OutName, llmp::ir::Fused(llmp::ir::FusedKind::kHcPrep),
                 "L2-resident sub-chunk strip-mined HC corridor writing compact BF16 HC streams", 0,
                 ([](ConstNodes n) { return CheckHcCorridorTiled(n, false, true); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunHcCorridorTiledEx(launch, n, false, true);
                 }))

LLMP_GGML_RECIPE(kHcCorridorTiledBf16Name, llmp::ir::Fused(llmp::ir::FusedKind::kHcPrep),
                 "L2-resident sub-chunk strip-mined HC corridor with compact BF16 HC streams", 0,
                 ([](ConstNodes n) { return CheckHcCorridorTiled(n, true, true); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunHcCorridorTiledEx(launch, n, true, true);
                 }))

LLMP_GGML_RECIPE(kHcCorridorTiledBf16InName, llmp::ir::Fused(llmp::ir::FusedKind::kHcPrep),
                 "L2-resident sub-chunk strip-mined HC corridor reading compact BF16 HC streams", 0,
                 ([](ConstNodes n) { return CheckHcCorridorTiled(n, true, false); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunHcCorridorTiledEx(launch, n, true, false);
                 }))

LLMP_GGML_RECIPE(kHcCorridorElidedName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "elided HC corridor tail step executed inside preceding llmp.hc.corridor.tiled", 1,
                 ([](ConstNodes n) -> std::expected<void, KernelFailure> {
                   if (n.empty() || n[0] == nullptr) {
                     return std::unexpected(KernelFailure{.error = KernelError::kRejected,
                                                          .detail = "elided HC corridor node"});
                   }
                   return {};
                 }),
                 ([](LaunchContext& launch, Nodes n) { return RunHcCorridorElided(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.bf16", llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "Bf16Kernel: __float2bfloat16, an element a thread", 1,
                 ([](ConstNodes n) { return CheckBf16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunBf16(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gemv.bf16.row_invariant", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "Existing GemvBf16 vector kernels, every column with single-column arithmetic; no "
                 "cuBLAS fallback",
                 1, ([](ConstNodes n) { return CheckGemvBf16Vector(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGemmBf16(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gemm.bf16", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "cublasGemmEx BF16 x BF16 into declared F32 or BF16 storage, CUBLAS_COMPUTE_32F, "
                 "default tensor-op algorithm; "
                 "GemvBf16 nodes of one column GemvBf16Rows or GemvBf16Split (PDL, F32 sums)",
                 1, ([](ConstNodes n) { return CheckGemmBf16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGemmBf16(launch, n[0]); }))

LLMP_GGML_RECIPE(kGemmBf16LtName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "llmp.gemm.bf16 with the GB10's pinned cuBLASLt algorithm where its shape has one "
                 "(mul_mat_cublas.cu kGb10LtPins, the image's products), else cublasGemmEx",
                 1, ([](ConstNodes n) { return CheckGemmBf16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGemmBf16(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kAttentionMaskPackName, llmp::ir::Fused(llmp::ir::FusedKind::kAttentionMaskPack),
    "PackAttentionMaskWholeKernel: a packed row a block, F16 of the mask, -inf past it, "
    "a whole row marked by its first element",
    1, ([](ConstNodes n) { return CheckAttentionMaskPack(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunAttentionMaskPack(launch, n[0]); }))

LLMP_GGML_RECIPE(kRopeTableName, llmp::ir::Fused(llmp::ir::FusedKind::kRopeTable),
                 "RopeTableKernel: a row a block, each pair's cos and sin of its section's angle",
                 1, ([](ConstNodes n) -> std::expected<void, KernelFailure> {
                   if (auto args = CheckRopeTable(n[0]); !args)
                     return std::unexpected(args.error());
                   return {};
                 }),
                 ([](LaunchContext& launch, Nodes n) { return RunRopeTable(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kQkAttentionName, llmp::ir::Fused(llmp::ir::FusedKind::kQkAttention),
    "FlashForwardBf16RowMajorKernel<2, out, norm q>: BF16 row-major heads, the query's "
    "RMS norm and table rotation in the kernel, a packed F16 mask",
    1, ([](ConstNodes n) { return CheckQkAttention(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunQkAttention(launch, n[0]); }))

LLMP_GGML_RECIPE(kLayerNormModulateSplitName,
                 llmp::ir::Fused(llmp::ir::FusedKind::kLayerNormModulateSplit),
                 "LayerNormModulateRows(4096)Kernel: a row a block, its layer norm times one plus "
                 "its row range's conditioning vector, into F32 or BF16",
                 1, ([](ConstNodes n) { return CheckLayerNormModulateSplit(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunLayerNormModulateSplit(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kGatedResidualSplitName, llmp::ir::Fused(llmp::ir::FusedKind::kGatedResidualSplit),
                 "GatedResidualSplitKernel: an element a thread, carry plus branch times tanh of "
                 "its row range's gate",
                 1, ([](ConstNodes n) { return CheckGatedResidualSplit(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGatedResidualSplit(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kGatedResidualModulateSplitName,
                 llmp::ir::Fused(llmp::ir::FusedKind::kGatedResidualModulateSplit),
                 "GatedResidualLayerNormModulateRows(4096)Kernel: a row a block, the residual's "
                 "sum written and kept, its layer norm times one plus its row range's vector",
                 2, ([](ConstNodes n) { return CheckGatedResidualModulateSplit(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGatedResidualModulateSplit(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kDupUpAddName, llmp::ir::Fused(llmp::ir::FusedKind::kDupUpAdd),
                 "DupUpAddF32Kernel: an output element a thread, x plus its shortcut channel's "
                 "duplicate at that pixel",
                 1, ([](ConstNodes n) { return CheckDupUpAdd(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDupUpAdd(launch, n[0]); }))

LLMP_GGML_RECIPE(kRelativeWindowAttnName,
                 llmp::ir::Fused(llmp::ir::FusedKind::kRelativeWindowAttention),
                 "RelativeWindowAttnF32Kernel: exact-F32 local causal relative-position attention "
                 "over window keys without materializing [T, T, H] scores",
                 1, ([](ConstNodes n) { return CheckRelativeWindowAttn(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRelativeWindowAttn(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kConv1x1Name, llmp::ir::Primitive(llmp::ir::Op::kConv2d),
                 "cublasGemmEx F32 over the pixels ([P, Ci] by [Ci, Co], default algorithm), then "
                 "AddBiasWhcF32Kernel",
                 1, ([](ConstNodes n) { return CheckConv1x1(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunConv1x1(launch, n[0]); }))

LLMP_GGML_RECIPE(kSwiGluBf16Name, llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "SwiGluToBf16Kernel: silu(gate) * up of F32 or BF16 operands into BF16, eight "
                 "values a thread where aligned",
                 1, ([](ConstNodes n) { return CheckSwiGluBf16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSwiGluBf16(launch, n[0]); }))

LLMP_GGML_RECIPE(kGeGluBf16Name, llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "GeGluToBf16Kernel: gelu_tanh(gate) * up of F32 or BF16 operands into BF16, "
                 "eight values a thread where aligned",
                 1, ([](ConstNodes n) { return CheckGeGluBf16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGeGluBf16(launch, n[0]); }))

LLMP_GGML_RECIPE(kSwiGluF16Name, llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "SwiGluToF16Kernel: silu(gate) * up of F32 or F16 operands into F16, eight "
                 "values a thread where aligned",
                 1, ([](ConstNodes n) { return CheckSwiGluF16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSwiGluF16(launch, n[0]); }))

LLMP_GGML_RECIPE(kGeGluF16Name, llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "GeGluToF16Kernel: gelu_tanh(gate) * up of F32 or F16 operands into F16, eight "
                 "values a thread where aligned",
                 1, ([](ConstNodes n) { return CheckGeGluF16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGeGluF16(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gated_delta_net.columns", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet),
                 "GdnColumnsKernel<4>: gated_delta_net_cuda<128>'s per-column arithmetic, four "
                 "value columns a warp, four warps a block",
                 1, ([](ConstNodes n) { return CheckGatedDeltaNetColumns(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGatedDeltaNetColumns(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("llmp.gated_delta_net.lanes", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet),
                 "GdnLanesKernel: a value column over 8 lanes of 16 rows, 64 columns a block, "
                 "16-token chunks staged in shared memory by asynchronous copies",
                 1, ([](ConstNodes n) { return CheckGatedDeltaNetLanes(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGatedDeltaNetLanes(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("llmp.gated_delta_net.chunked", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet),
                 "GdnChunkedKernel<8>: 64-token chunks in the WY/UT form on BF16 mma.sync, one "
                 "value head a block, the F32 state in the accumulators",
                 1, ([](ConstNodes n) { return CheckGatedDeltaNetChunked(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGatedDeltaNetChunked(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("llmp.kda.step", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet),
                 "KdaStepKernel: vector-gate KDA register-tiled F32 state recurrence with "
                 "coalesced float4/float2 state loads across all tokens",
                 1, ([](ConstNodes n) { return CheckKdaStep(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunKdaStep(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.kda.chunk", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet),
                 "KdaChunkKernel: vector-gate KDA 32-token WY/UT chunked prefill on BF16-pair "
                 "mma.sync tensor cores, F32 state in accumulators",
                 1, ([](ConstNodes n) { return CheckKdaChunk(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunKdaChunk(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.kda.fused_step", llmp::ir::Fused(llmp::ir::FusedKind::kGdnStep),
                 "KdaStepKernel in-place over direct F32 state: vector-gate KDA recurrence, "
                 "optional state writeback and commit state-only output omission",
                 1, ([](ConstNodes n) { return CheckKdaFusedStep(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunKdaFusedStep(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.kda.fused_chunk", llmp::ir::Fused(llmp::ir::FusedKind::kGdnStep),
                 "KdaChunkKernel in-place over direct F32 state: vector-gate KDA 32-token WY/UT "
                 "chunked prefill, optional state writeback",
                 1, ([](ConstNodes n) { return CheckKdaFusedChunk(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunKdaFusedChunk(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gdn.chunk", llmp::ir::Fused(llmp::ir::FusedKind::kGdnChunk),
                 "GdnChunkedKernel<8, F32 or BF16 rows>: llmp.gdn.conv's convolution, SiLU and "
                 "L2 norms in the chunked recurrence's loads, key heads read in place",
                 1, ([](ConstNodes n) { return CheckGdnChunk(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGdnChunk(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gdn.gate_products", llmp::ir::Fused(llmp::ir::FusedKind::kGdnGateProducts),
                 "GdnGateProductsVecKernel<F16/BF16/F32, 1..16 rows, exact F32 x, PDL> and "
                 "GdnGateProductsKernel<F16/BF16, mma.sync>: alpha and beta products of one "
                 "input with llmp.gdn.gates' epilogue",
                 1, ([](ConstNodes n) { return CheckGdnGateProducts(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGdnGateProducts(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gdn.conv", llmp::ir::Primitive(llmp::ir::Op::kSsmConv),
                 "GdnConvKernel<F32, BF16, or F16 rows>: a head of a token a 128-thread block; "
                 "ssm_conv, silu, and rms_norm_f32<256>'s reduction for the query and key heads",
                 1, ([](ConstNodes n) { return CheckGdnConv(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGdnConv(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gdn.norm_gate", llmp::ir::Fused(llmp::ir::FusedKind::kNormGate),
                 "GdnNormGateKernel<F32 or BF16 out, F32 or BF16 z>: a head a warp, "
                 "rms_norm_f32<256>'s reduction; GdnNormGateMxfp8Kernel<z> into MXFP8 rows",
                 1, ([](ConstNodes n) { return CheckGdnNormGate(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGdnNormGate(launch, n[0]); }))

LLMP_GGML_RECIPE(kKdaDecayGateName, llmp::ir::Fused(llmp::ir::FusedKind::kKdaDecayGate),
                 "KdaDecayGateKernel: out_scale * sigmoid((x + dt_b) * (a_scale * a_in)) in "
                 "vectorized float4/scalar F32 with broadcast along D and T",
                 1, ([](ConstNodes n) { return CheckKdaDecayGate(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunKdaDecayGate(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.moe.route", llmp::ir::Primitive(llmp::ir::Op::kExpertSort),
                 "RouteCount, RouteScan, RouteAssign: 64-token chunks, slots in token order", 1,
                 ([](ConstNodes n) { return CheckMoeRoute(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeRoute(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.moe.quantize", llmp::ir::Primitive(llmp::ir::Op::kPrepare),
                 "QuantizeRows: quantize_mmq_nvfp4's row and block scales, a token a block", 1,
                 ([](ConstNodes n) { return CheckMoeQuantize(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeQuantize(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.moe.gemm.cutlass", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "CUTLASS 4.8.1 Sm120 block-scaled NVFP4 grouped GEMM, KernelPtrArrayTmaWarp"
                 "SpecializedPingpong, tile 128x128x256, cluster 1x1x1, BF16 LinearCombination "
                 "epilogue; device-side problem shapes from SetupGroups",
                 1, ([](ConstNodes n) { return CheckMoeGemm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeGemm(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.moe.glu_quantize", llmp::ir::Fused(llmp::ir::FusedKind::kMoeGlu),
                 "GluQuantizeRows: SwiGLU then quantize_mmq_nvfp4's scales, a row a block", 1,
                 ([](ConstNodes n) { return CheckMoeGluQuantize(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeGluQuantize(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.moe.combine_sorted", llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
                 "CombineSorted: four columns a thread, experts in order", 1,
                 ([](ConstNodes n) { return CheckMoeCombineSorted(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeCombineSorted(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.moe.gemv", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "Gemv: a warp an output row of a slot, 16-value blocks a lane, F32 activations; "
                 "PDL",
                 1, ([](ConstNodes n) { return CheckMoeGemv(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeGemv(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mul_mat.mmvq_rows", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "MulMatVecQRowsKernel<type, columns 1-8>: quantize_row_q8_1_cuda, then GGML's "
                 "mul_mat_vec_q body with the one-column launch's warps, rows per block, small-K "
                 "and halved iterations for every column; GGML's device flags",
                 1, ([](ConstNodes n) { return CheckMulMatQ(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatVecQRows(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mul_mat_id.mmvq_rows", llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "MulMatVecQRowsKernel<type, 1, per token>: quantize_row_q8_1_cuda, then GGML's "
                 "one-token mul_mat_vec_q launch with ids for every token, over grid z",
                 1, ([](ConstNodes n) { return CheckMulMatIdQ(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatVecQRows(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mul_mat.mmvf_rows", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "ggml_cuda_mul_mat_vec_f: mul_mat_vec_f<T, type_acc, columns 1-8, block, false, "
                 "false> whatever upstream would route; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckMulMatVecFRows(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatVecFRows(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mul_mat.bf16_vec", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "Bf16Vec128{One,Two}RowKernel: 128-bit uint4 BF16 weight + float4 F32 activation "
                 "vector product (64-bit offsets, exact F32 accumulation) for 1..8 rows",
                 1, ([](ConstNodes n) { return CheckMulMatBf16Vec(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatBf16Vec(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mul_mat_add.bf16_vec", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulAdd),
                 "Float{16,32}Vec256PdlKernel + epilogue add: dense F16/BF16/F32 weight + F32 "
                 "activation vector product with fused [N, 1] or [N, rows] F32 add",
                 2, ([](ConstNodes n) { return CheckMulMatAddBf16Vec(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return MulMatAddBf16Vec(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE("llmp.mul_mat.bf16_siblings",
                 llmp::ir::Fused(llmp::ir::FusedKind::kBf16SiblingProducts),
                 "Float16Vec256PdlSiblingsKernel: horizontal sibling BF16/F16 256-bit streaming "
                 "multi-projection GEMV with PDL (bit-identical to llmp.mul_mat.bf16_vec)",
                 1, ([](ConstNodes n) { return CheckBf16Siblings(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MulMatBf16Siblings(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.all_reduce", llmp::ir::Primitive(llmp::ir::Op::kAllReduce),
                 "Stream-ordered provider all_reduce", 1,
                 ([](ConstNodes n) { return CheckCollective(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunCollective(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.all_gather", llmp::ir::Primitive(llmp::ir::Op::kAllGather),
                 "Stream-ordered provider all_gather", 1,
                 ([](ConstNodes n) { return CheckCollective(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunCollective(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.send", llmp::ir::Primitive(llmp::ir::Op::kSend),
                 "Stream-ordered provider send", 1,
                 ([](ConstNodes n) { return CheckCollective(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunCollective(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.recv", llmp::ir::Primitive(llmp::ir::Op::kRecv),
                 "Stream-ordered provider recv", 1,
                 ([](ConstNodes n) { return CheckCollective(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunCollective(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.argmax", llmp::ir::Primitive(llmp::ir::Op::kTopK),
                 "ArgmaxKernel<probability>: a block a row, the highest value, the lowest index "
                 "among equals; optionally its softmax probability, a second pass in a fixed "
                 "order",
                 1, ([](ConstNodes n) { return CheckArgmax(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunArgmax(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.sample", llmp::ir::Primitive(llmp::ir::Op::kSample),
                 "SampleRowsKernel: a block a row; the logsumexp, then temperature, top-k, "
                 "min-p and top-p by radix selects and a keyed draw in ID order, into a record "
                 "a row (execution/sampling.h SampleRecord)",
                 1, ([](ConstNodes n) { return CheckSampleRows(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSampleRows(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mxfp8.quantize", llmp::ir::Primitive(llmp::ir::Op::kPrepare),
                 "Mxfp8QuantizeSubwarp8F32Kernel / Mxfp8QuantizeKernel<F32 or BF16>: 8-lane "
                 "warp-coalesced float4 loads and uint32 E4M3 stores, E8M0 scale "
                 "2^ceil(log2(amax / 448)), swizzled scales",
                 1, ([](ConstNodes n) { return CheckMxfp8Quantize(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8Quantize(launch, n[0]); }))

LLMP_GGML_RECIPE(kRelu2Mxfp8QuantizeName, llmp::ir::Primitive(llmp::ir::Op::kPrepare),
                 "Mxfp8QuantizeSubwarp8F32Kernel<true>: single-pass in-register relu2 / "
                 "clamped_relu2 (tanh-clamped BF16-rounded squared ReLU) fused with MXFP8 E4M3 + "
                 "swizzled E8M0 quantization, eliding the intermediate F32 tensor",
                 2, ([](ConstNodes n) { return CheckRelu2Mxfp8Quantize(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRelu2Mxfp8Quantize(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE("llmp.mxfp8.swizzle", llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "Mxfp8SwizzleKernel: a scale a thread, rows padded to 128", 1,
                 ([](ConstNodes n) { return CheckMxfp8Swizzle(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8Swizzle(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mxfp8.gemm.cutlass", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "CUTLASS 4.8.1 Sm120 block-scaled MXFP8 GEMM, KernelTmaWarpSpecializedPingpong, "
                 "tile 128x128x128, cluster 1x1x1, F32 or BF16 LinearCombination epilogue, tiles "
                 "swizzled 8 along N past 4,096 rows",
                 1, ([](ConstNodes n) { return CheckMxfp8Gemm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8Gemm(launch, n[0]); }))

LLMP_GGML_RECIPE(kMxfp8GemmAddName, llmp::ir::Fused(llmp::ir::FusedKind::kMatMulAdd),
                 "CUTLASS 4.8.1 Sm120 block-scaled MXFP8 GEMM with fused F32 residual add "
                 "epilogue (beta = 1), KernelTmaWarpSpecializedPingpong, tile 128x128x128, "
                 "cluster 1x1x1, tiles swizzled 8 along N past 4,096 rows",
                 1, ([](ConstNodes n) { return CheckMxfp8GemmAdd(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8GemmAdd(launch, n[0]); }))

LLMP_GGML_RECIPE(kMxfp8MoeQuantizeName, llmp::ir::Primitive(llmp::ir::Op::kPrepare),
                 "Mxfp8MoeQuantizeKernel: quantizes F32 [k, 1|used, tokens] into sorted MXFP8 "
                 "codes and swizzled E8M0 scales",
                 1, ([](ConstNodes n) { return CheckMxfp8MoeQuantize(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8MoeQuantize(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kMxfp8MoeSwizzleName, llmp::ir::Primitive(llmp::ir::Op::kConvert),
    "Mxfp8MoeSwizzleKernel: swizzles split MXFP8 expert scales into CUTLASS scale atoms", 1,
    ([](ConstNodes n) { return CheckMxfp8MoeSwizzle(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunMxfp8MoeSwizzle(launch, n[0]); }))

LLMP_GGML_RECIPE(kMxfp8MoeGemmName, llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "CUTLASS 4.8.1 Sm120 block-scaled MXFP8 grouped GEMM, "
                 "KernelPtrArrayTmaWarpSpecializedPingpong, tile 128x128x128, F32 epilogue",
                 1, ([](ConstNodes n) { return CheckMxfp8MoeGemm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8MoeGemm(launch, n[0]); }))

LLMP_GGML_RECIPE(kMxfp8MoeUnsortName, llmp::ir::Primitive(llmp::ir::Op::kPermute),
                 "Mxfp8MoeUnsortKernel: scatters sorted F32 [n, slots] to [n, used, tokens]", 1,
                 ([](ConstNodes n) { return CheckMxfp8MoeUnsort(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8MoeUnsort(launch, n[0]); }))

LLMP_GGML_RECIPE(kMxfp8MoeGluQuantizeName, llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "Mxfp8MoeGluQuantizeKernel: fused sorted GLU (SwiGLU / SwiGluSoftcap / GeGluTanh "
                 "/ Relu2) and MXFP8 row quantization into sorted codes and swizzled E8M0 scales",
                 1, ([](ConstNodes n) { return CheckMxfp8MoeGluQuantize(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMxfp8MoeGluQuantize(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kMxfp8MoeCombineSortedName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
                 "Mxfp8MoeCombineSortedKernel: weighted expert combine from sorted F32 rows plus "
                 "optional gated shared expert",
                 1, ([](ConstNodes n) { return CheckMxfp8MoeCombineSorted(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunMxfp8MoeCombineSorted(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kMxfp8MoeGemvName, llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                 "Mxfp8MoeGemvExperts: expert-major slot-deduplicated MXFP8 decode GEMV (plain "
                 "or fused GLU) over split or scale-atom expert weights, F32 activation and "
                 "accumulation, 0 B SMEM",
                 1, ([](ConstNodes n) { return CheckMxfp8MoeGemv(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMxfp8MoeGemv(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.nvfp4.gemm.cutlass", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "rows quantized to NVFP4 (row scale amax / (6 * 448), E4M3 block scales searched "
                 "as GGML's quantize_mmq_nvfp4), then CUTLASS 4.8.1 Sm120 block-scaled NVFP4 GEMM, "
                 "KernelTmaWarpSpecializedPingpong, tile 128x128x256, cluster 1x1x1, F32 "
                 "PerRowLinCombPerRowBiasEltAct epilogue (row scale times tensor scale), tiles "
                 "swizzled 8 along N past 4,096 rows",
                 1, ([](ConstNodes n) { return CheckNvfp4Gemm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunNvfp4Gemm(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "llmp.hc.prep", llmp::ir::Fused(llmp::ir::FusedKind::kHcNorm),
    "HcPrepKernel<combine, inject>: a token a block, a float4 column of every stream "
    "a thread; the combine, the streams' RMS norms into BF16, the inject logits. Up to "
    "8 tokens, on compute capability 9.0 and later, HcPrepClusterKernel: a token a "
    "cluster of 8 blocks, the sums through distributed shared memory in block order",
    1, ([](ConstNodes n) { return CheckHcPrepSchedule(n[0], true); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcPrep(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kHcPrepBf16OutName, llmp::ir::Fused(llmp::ir::FusedKind::kHcPrep),
    "HcPrepFastKernel(bf16_out): 4-stream HcPrep writing compact BF16 HC residual streams", 1,
    ([](ConstNodes n) { return CheckHcPrepBf16(n[0], false, true); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcPrepEx(launch, n[0], false, true); }))

LLMP_GGML_RECIPE(
    kHcPrepBf16Name, llmp::ir::Fused(llmp::ir::FusedKind::kHcPrep),
    "HcPrepFastKernel(bf16): 4-stream HcPrep reading and writing compact BF16 HC residual streams",
    1, ([](ConstNodes n) { return CheckHcPrepBf16(n[0], true, true); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcPrepEx(launch, n[0], true, true); }))

LLMP_GGML_RECIPE(
    kHcPrepBf16InName, llmp::ir::Fused(llmp::ir::FusedKind::kHcPrep),
    "HcPrepFastKernel(bf16_in): 4-stream HcPrep reading compact BF16 HC residual streams", 1,
    ([](ConstNodes n) { return CheckHcPrepBf16(n[0], true, false); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcPrepEx(launch, n[0], true, false); }))

LLMP_GGML_RECIPE(
    "llmp.hc.prep.scalar", llmp::ir::Fused(llmp::ir::FusedKind::kHcPrep),
    "HcPrepScalarKernel: 256 threads per stream row, scalar ordered reduction; optional "
    "HcPrepInjectScalarKernel reconstructs unrounded F32 values with planned inverse RMS scales",
    1, ([](ConstNodes n) { return CheckHcPrepSchedule(n[0], false); }),
    ([](LaunchContext& launch, Nodes n) { return RunHcPrep(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kSpatialChannelNormName, llmp::ir::Fused(llmp::ir::FusedKind::kSpatialChannelNorm),
    "SpatialChannelNormTiledF32Kernel up to 1024 channels: 32 pixels a block, their "
    "channels dealt over 8 warps (16 above 512) and held in registers (one read), the "
    "sums of squares met in shared memory; above, SpatialChannelNormF32Kernel: a pixel "
    "a thread. Each channel normed, scaled by the factor and gamma, SiLU where asked",
    1, ([](ConstNodes n) { return CheckSpatialChannelNorm(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunSpatialChannelNorm(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kGroupNormName, llmp::ir::Fused(llmp::ir::FusedKind::kGroupNorm),
    "GroupNormStatsKernel + GroupNormApplyKernel: deterministic two-pass F32 spatial GroupNorm "
    "with FP64 partial reduction, float4 vectorization, per-channel affine and optional SiLU",
    1, ([](ConstNodes n) { return CheckGroupNorm(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunGroupNorm(launch, n[0]); }))

LLMP_GGML_RECIPE(kNormRopeSectionsName,
                 llmp::ir::Fused(llmp::ir::FusedKind::kRmsNormMulRopeSections),
                 "RmsNormMulRope3dKernel: a row a block, a head a warp; each head's RMS norm times "
                 "its F32 or BF16 weight, then each section's pairs rotated by its own positions",
                 1, ([](ConstNodes n) -> std::expected<void, KernelFailure> {
                   if (auto args = CheckNormRopeSections(n[0]); !args)
                     return std::unexpected(args.error());
                   return {};
                 }),
                 ([](LaunchContext& launch, Nodes n) { return RunNormRopeSections(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.hc.lo", llmp::ir::Primitive(llmp::ir::Op::kUnary),
                 "HcLoKernel: silu(lo / hc) into BF16, an element a thread", 1,
                 ([](ConstNodes n) { return CheckHcLo(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunHcLo(launch, n[0]); }))

LLMP_GGML_RECIPE(kGemvBf16HcLoName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "GemvBf16Rows/GemvBf16Split fused with HcLo silu(lo * inv_hc) -> BF16", 2,
                 ([](ConstNodes n) { return CheckGemvBf16HcLo(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGemvBf16HcLo(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kGemmBf16HcFoldName, llmp::ir::Fused(llmp::ir::FusedKind::kMatMulHcFold),
                 "Bf16GemmHcFoldKernel (MMA prefill) / GemvBf16HcFoldKernel (vector decode): "
                 "fused BF16 hc_up + 4-stream HcMixBf16 epilogue with zero gate DRAM traffic",
                 1, ([](ConstNodes n) { return CheckGemmBf16HcFold(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGemmBf16HcFold(launch, n[0]); }))

LLMP_GGML_RECIPE(kGemmBf16QuantName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "prefill (rows > 16) block-quantized weight dequant-to-half + cuBLAS GEMM", 1,
                 ([](ConstNodes n) { return CheckGemmBf16Quant(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGemmBf16Quant(launch, n[0]); }))

LLMP_GGML_RECIPE(kGemmBf16QuantHcFoldName, llmp::ir::Fused(llmp::ir::FusedKind::kMatMulHcFold),
                 "prefill (rows > 16) block-quantized hc_up dequant-to-half + fused 4-stream "
                 "HcMixBf16 epilogue",
                 1, ([](ConstNodes n) { return CheckGemmBf16QuantHcFold(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGemmBf16QuantHcFold(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("llmp.hc.mix_bf16", llmp::ir::Primitive(llmp::ir::Op::kHcPre),
                 "HcMixBf16Kernel: eight columns of a token a thread, BF16 streams and logits", 1,
                 ([](ConstNodes n) { return CheckHcMixBf16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunHcMixBf16(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.moe.router", llmp::ir::Primitive(llmp::ir::Op::kArgsort),
                 "MoeRouterKernel: a token a warp; softmax, top experts by warp argmax, their "
                 "weights renormalized, the shared expert's gate logit",
                 1, ([](ConstNodes n) { return CheckMoeRouter(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMoeRouter(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "llmp.gdn.history", llmp::ir::Primitive(llmp::ir::Op::kCont),
    "GdnHistoryKernel<F32, BF16, or F16>: a channel a thread, the last rows transposed, "
    "after the old history's last taps where the rows are fewer",
    1, ([](ConstNodes n) { return CheckGdnHistory(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunGdnHistory(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gdn.gates", llmp::ir::Fused(llmp::ir::FusedKind::kGdnGates),
                 "GdnGatesKernel: paired sigmoid(beta) and softplus(alpha + dt_bias) * ssm_a, "
                 "the original GGML F32 rounding points",
                 1, ([](ConstNodes n) { return CheckGdnGates(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGdnGates(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gdn.step", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet),
                 "GdnColumnsKernel<4> over the state in place: the columns kernel's arithmetic, "
                 "the new state written over the old, the attention output alone",
                 1, ([](ConstNodes n) { return CheckGdnStep(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGdnStep(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "llmp.gdn.owners_conv", llmp::ir::Fused(llmp::ir::FusedKind::kGdnOwnersConv),
    "GdnOwnersConvKernel<F32, BF16, or F16 rows>: a head of an owner a 128-thread block "
    "over the owner's rows, GdnConvKernel's arithmetic, its next history in place",
    1, ([](ConstNodes n) { return CheckGdnOwnersConv(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunGdnOwnersConv(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gdn.owners_step", llmp::ir::Fused(llmp::ir::FusedKind::kGdnOwnersStep),
                 "GdnOwnersStepKernel<4>: GdnColumnsKernel's arithmetic an owner a grid z, "
                 "q, k and v read from the joined convolution, each owner's state in place",
                 1, ([](ConstNodes n) { return CheckGdnOwnersStep(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGdnOwnersStep(launch, n[0]); }))

LLMP_GGML_RECIPE(kKdaOwnersStepName, llmp::ir::Fused(llmp::ir::FusedKind::kGdnOwnersStep),
                 "KdaOwnersStepKernel<128>: vector-gate KDA recurrence over 1..7 owners of 1..16 "
                 "rows, reading joined conv and writing each owner's F32 state in place",
                 1, ([](ConstNodes n) { return CheckKdaOwnersStep(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunKdaOwnersStep(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.gdn.owners_commit_hist",
                 llmp::ir::Fused(llmp::ir::FusedKind::kGdnOwnersCommitHist),
                 "GdnOwnersCommitHistKernel: multi-owner GDN commit history update with runtime "
                 "per-owner keep count",
                 1, ([](ConstNodes n) { return CheckGdnOwnersCommitHist(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGdnOwnersCommitHist(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("llmp.gdn.owners_commit_step",
                 llmp::ir::Fused(llmp::ir::FusedKind::kGdnOwnersCommitStep),
                 "GdnOwnersCommitStepKernel<4>: multi-owner GDN commit state-only recurrence with "
                 "runtime per-owner keep count",
                 1, ([](ConstNodes n) { return CheckGdnOwnersCommitStep(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGdnOwnersCommitStep(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kKdaOwnersCommitStepName,
                 llmp::ir::Fused(llmp::ir::FusedKind::kGdnOwnersCommitStep),
                 "KdaOwnersCommitStepKernel<128>: multi-owner vector-gate KDA commit state-only "
                 "recurrence with runtime per-owner keep count",
                 1, ([](ConstNodes n) { return CheckKdaOwnersCommitStep(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunKdaOwnersCommitStep(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kGdnOwnersStepNormGateName, llmp::ir::Fused(llmp::ir::FusedKind::kNormGate),
                 "GdnOwnersStepNormGateKernel: fused multi-owner 1..16-token GDN recurrence + "
                 "gated output RMSNorm (F32, BF16, or MXFP8), 1 CTA per (head, owner); paired by "
                 "lowering only",
                 2, ([](ConstNodes n) { return CheckGdnOwnersStepNormGate(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGdnOwnersStepNormGate(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kGdnStepNormGateName, llmp::ir::Fused(llmp::ir::FusedKind::kNormGate),
                 "GdnStepNormGateKernel: fused single-owner 1..16-token GDN recurrence + gated "
                 "output RMSNorm (F32, BF16, or MXFP8), 1 CTA per head; paired by lowering only",
                 2, ([](ConstNodes n) { return CheckGdnStepNormGate(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGdnStepNormGate(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kKdaChunkNormGateName, llmp::ir::Fused(llmp::ir::FusedKind::kNormGate),
                 "KdaChunkKernel<128> epilogue: fused KDA chunked prefill + gated output RMSNorm "
                 "(F32 or BF16), 1 CTA per head; paired by lowering only",
                 2, ([](ConstNodes n) { return CheckKdaChunkNormGate(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunKdaChunkNormGate(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kKdaDecayChunkName, llmp::ir::Fused(llmp::ir::FusedKind::kGdnStep),
                 "KdaChunkKernel: fused KDA decay_gate + chunked prefill, 1 CTA per head; "
                 "paired by lowering only",
                 2, ([](ConstNodes n) { return CheckKdaDecayChunk(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunKdaDecayChunk(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kKdaDecayChunkNormGateName, llmp::ir::Fused(llmp::ir::FusedKind::kNormGate),
                 "KdaChunkKernel<128>: fused KDA decay_gate + chunked prefill + gated output "
                 "RMSNorm (F32/BF16/F16), 1 CTA per head; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckKdaDecayChunkNormGate(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunKdaDecayChunkNormGate(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(
    kKdaConvDecayChunkName, llmp::ir::Fused(llmp::ir::FusedKind::kGdnStep),
    "KdaChunkKernel<128>: fused GdnConv + optional KdaDecayGate + chunked prefill, 1 CTA per "
    "head; paired by lowering only",
    0, ([](ConstNodes n) {
      if (n.size() == 2) return CheckKdaConvDecayChunk(n[0], nullptr, n[1]);
      if (n.size() == 3) return CheckKdaConvDecayChunk(n[0], n[1], n[2]);
      return CheckKdaConvDecayChunk(nullptr, nullptr, nullptr);
    }),
    ([](LaunchContext& launch, Nodes n) {
      if (n.size() == 2) return RunKdaConvDecayChunk(launch, n[0], nullptr, n[1]);
      return RunKdaConvDecayChunk(launch, n[0], n[1], n[2]);
    }))

LLMP_GGML_RECIPE(
    kKdaConvDecayChunkNormGateName, llmp::ir::Fused(llmp::ir::FusedKind::kNormGate),
    "KdaChunkKernel<128>: fused GdnConv + optional KdaDecayGate + chunked prefill + gated output "
    "RMSNorm (F32/BF16/F16), 1 CTA per head; paired by lowering only",
    0, ([](ConstNodes n) {
      if (n.size() == 3) return CheckKdaConvDecayChunkNormGate(n[0], nullptr, n[1], n[2]);
      if (n.size() == 4) return CheckKdaConvDecayChunkNormGate(n[0], n[1], n[2], n[3]);
      return CheckKdaConvDecayChunkNormGate(nullptr, nullptr, nullptr, nullptr);
    }),
    ([](LaunchContext& launch, Nodes n) {
      if (n.size() == 3) return RunKdaConvDecayChunkNormGate(launch, n[0], nullptr, n[1], n[2]);
      return RunKdaConvDecayChunkNormGate(launch, n[0], n[1], n[2], n[3]);
    }))

LLMP_GGML_RECIPE(
    kKdaOwnersStepFusedName, llmp::ir::Fused(llmp::ir::FusedKind::kGdnOwnersStep),
    "KdaOwnersStepKernel<128>: single-token KDA recurrence with inline KdaDecayGate and/or "
    "sigmoid(beta) over 1..7 owners; paired by lowering only",
    0, ([](ConstNodes n) {
      if (n.size() == 2) {
        const bool is_decay = n[0] != nullptr && LlmpOpOf(n[0]) == LlmpOp::kKdaDecayGate;
        return CheckKdaOwnersStepFused(is_decay ? n[0] : nullptr, is_decay ? nullptr : n[0], n[1]);
      }
      if (n.size() == 3) return CheckKdaOwnersStepFused(n[0], n[1], n[2]);
      return CheckKdaOwnersStepFused(nullptr, nullptr, nullptr);
    }),
    ([](LaunchContext& launch, Nodes n) {
      if (n.size() == 2) {
        const bool is_decay = n[0] != nullptr && LlmpOpOf(n[0]) == LlmpOp::kKdaDecayGate;
        return RunKdaOwnersStepFused(launch, is_decay ? n[0] : nullptr, is_decay ? nullptr : n[0],
                                     n[1]);
      }
      return RunKdaOwnersStepFused(launch, n[0], n[1], n[2]);
    }))

LLMP_GGML_RECIPE(kQ16_0DecodeName, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "Q16_0DecodeKernel: decode 128-element symmetric 16-bit blocks (FP32 scale + 128 "
                 "I16) to F32",
                 1, ([](ConstNodes n) { return CheckQ16_0Decode(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQ16_0Decode(launch, n[0]); }))

LLMP_GGML_RECIPE(kQ16_0StoreName, llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
                 "Q16_0StoreKernel: quantize F32 rows into 128-element symmetric 16-bit blocks "
                 "at I32/I64 indices",
                 1, ([](ConstNodes n) { return CheckQ16_0Store(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQ16_0Store(launch, n[0]); }))

LLMP_GGML_RECIPE(kMlaKvPrepName, llmp::ir::Fused(llmp::ir::FusedKind::kMlaKvPrep),
                 "MlaKvPrepKernel: fused MLA latent RMSNorm * gamma + optional RoPE written "
                 "directly into 1..4 owners' F16 latent KV caches with PDL ordering",
                 1, ([](ConstNodes n) { return CheckMlaKvPrep(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMlaKvPrep(launch, n[0]); }))

LLMP_GGML_RECIPE(kIndexerSparseMaskName, llmp::ir::Fused(llmp::ir::FusedKind::kIndexerSparseMask),
                 "IndexerSparseMaskKernel: fused MLA DSA indexer sparse mask expansion into F16 "
                 "[read, rows] with SMEM group bitmask and uint4 vectorized output",
                 1, ([](ConstNodes n) { return CheckIndexerSparseMask(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunIndexerSparseMask(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("llmp.ssm.scan", llmp::ir::Fused(llmp::ir::FusedKind::kSsmScan),
                 "SsmScan recurrence over [sk, sv] state per head (optional fused dt * A)", 1,
                 ([](ConstNodes n) { return CheckSsmScan(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSsmScan(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.ssm.dt", llmp::ir::Fused(llmp::ir::FusedKind::kSsmDt),
                 "SsmDtKernel: fused Mamba2 clamp(softplus(dt_raw + dt_bias)) with PDL ordering", 1,
                 ([](ConstNodes n) { return CheckSsmDt(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSsmDt(launch, n[0]); }))

LLMP_GGML_RECIPE(
    "llmp.ssm.gate_norm", llmp::ir::Fused(llmp::ir::FusedKind::kSsmGateNorm),
    "SsmGateNormKernel: fused y * silu(z) + grouped RMSNorm * norm_w reading strided z", 1,
    ([](ConstNodes n) { return CheckSsmGateNorm(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunSsmGateNorm(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.ssm.chunk", llmp::ir::Fused(llmp::ir::FusedKind::kSsmChunk),
                 "SsmChunkedFusedKernel: fused 4-tap conv + opt bias + SiLU + 64-token Tensor Core "
                 "Mamba2 SSD scan + skip connection reading strided xbc directly",
                 1, ([](ConstNodes n) { return CheckSsmChunk(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSsmChunk(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.ssm.owners_conv", llmp::ir::Fused(llmp::ir::FusedKind::kSsmOwnersConv),
                 "SsmOwnersConvKernel: multi-owner 4-tap conv + opt bias + SiLU with in-place "
                 "history update reading strided xbc directly",
                 1, ([](ConstNodes n) { return CheckSsmOwnersConv(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSsmOwnersConv(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.ssm.owners_scan", llmp::ir::Fused(llmp::ir::FusedKind::kSsmOwnersScan),
                 "SsmOwnersScanKernel: multi-owner Mamba2 SSD recurrence + skip connection with "
                 "in-place state update",
                 1, ([](ConstNodes n) { return CheckSsmOwnersScan(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSsmOwnersScan(launch, n[0]); }))

LLMP_GGML_RECIPE(kSsmOwnersConvScanName, llmp::ir::Fused(llmp::ir::FusedKind::kSsmOwnersScan),
                 "SsmOwnersConvScanKernel: fused multi-owner 4-tap conv + opt bias + SiLU + "
                 "Mamba2 SSD recurrence + skip connection with in-place history & state update; "
                 "paired by lowering only",
                 2, ([](ConstNodes n) { return CheckSsmOwnersConvScan(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunSsmOwnersConvScan(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE("llmp.gdn.rect", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet),
                 "rectangular gated delta net recurrence over [sk, sv] state per head", 1,
                 ([](ConstNodes n) { return CheckGatedDeltaNetRect(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunGatedDeltaNetRect(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("llmp.qsa.prep", llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "QsaPrepKernel: a head of a token a warp; rms_norm times the weight, then "
                 "rope_multi's NEOX pairs at the token's position over 64 dimensions",
                 1, ([](ConstNodes n) { return CheckQsaPrepSchedule(n[0], false); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQsaPrep(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.qsa.gate_quantize", llmp::ir::Primitive(llmp::ir::Op::kPrepare),
                 "QsaGateQuantizeKernel: a 32-value block a thread, attention times "
                 "sigmoid(gate), MXFP8",
                 1, ([](ConstNodes n) { return CheckQsaGateQuantize(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQsaGateQuantize(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.qsa.pool", llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "QsaPoolKernel: a block the chunk completes a warp; its raw keys summed in cell "
                 "order over the ratio, then qsa.prep's norm and rotation at its first position, "
                 "BF16 into the block keys in place",
                 1, ([](ConstNodes n) { return CheckQsaPoolSchedule(n[0], false); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQsaPool(launch, n[0]); }))

LLMP_GGML_RECIPE(kQsaOwnersPoolStoreName, llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "QsaOwnersPoolStoreKernel: batched multi-owner 1-row raw-key cache store fused "
                 "with completed-block QsaPoolKernel in one warp per owner; zero scratch",
                 0, (&CheckQsaOwnersPoolStore), (&RunQsaOwnersPoolStore))

LLMP_GGML_RECIPE("llmp.qsa.prep.streaming", llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "QsaPrepStreamingKernel: streaming warp RMS reduction and weighted IMROPE", 1,
                 ([](ConstNodes n) { return CheckQsaPrepSchedule(n[0], true); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQsaPrepStreaming(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.qsa.pool.streaming", llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "QsaPoolStreamingKernel: ordered cell means, streaming RMS and weighted IMROPE "
                 "into the completed block keys; no scratch",
                 1, ([](ConstNodes n) { return CheckQsaPoolSchedule(n[0], true); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQsaPoolStreaming(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.qsa.topk", llmp::ir::Primitive(llmp::ir::Op::kTopK),
                 "QsaQueryBf16Kernel, then QsaScoreVecKernel (a block a thread, up to 16 tokens) "
                 "or QsaScoreMmaKernel (BF16 m16n8k16, 128 block keys in registers, 16-token "
                 "tiles), keys in scratch; QsaSelectTileKernel (a token's 8,192-block tile a "
                 "256-thread block, four-pass radix select over per-warp histograms, ties "
                 "to the lower cell) and past "
                 "one tile QsaSelectMergeKernel over the tiles' candidates",
                 1, ([](ConstNodes n) { return CheckQsaTopK(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQsaTopK(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.qsa.attn", llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "QsaAttnKernel: a warp a token's KV head and share of its cells, 16-cell "
                 "cp.async gathers of K and V double-buffered, F16 m16n8k16 with F32 sums and "
                 "online softmax; QsaAttnCombineKernel (a query head a block) over the shares in "
                 "order",
                 1, ([](ConstNodes n) { return CheckQsaAttn(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQsaAttn(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.q8_1", llmp::ir::Primitive(llmp::ir::Op::kPrepare),
                 "quantize_row_q8_1_cuda: rows padded to 512 values, once for every product", 1,
                 ([](ConstNodes n) { return CheckQuantizeQ8(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunQuantizeQ8(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kVecQGluQ8Name, llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
    "VecQGluQ8Kernel: direct Q8_1 register/SMEM GLU epilogue eliminating F32 round-trip", 2,
    ([](ConstNodes n) { return CheckVecQGluQ8(n[0], n[1]); }),
    ([](LaunchContext& launch, Nodes n) { return RunVecQGluQ8(launch, n[0], n[1]); }))

LLMP_GGML_RECIPE(
    kVecQSiblingsName, llmp::ir::Primitive(llmp::ir::Op::kMatMul),
    "VecQSiblingsKernel: fused 2-3 sibling dense VecQ projections sharing one Q8_1 input with PDL",
    0, ([](ConstNodes n) { return CheckVecQSiblings(n); }),
    ([](LaunchContext& launch, Nodes n) { return RunVecQSiblings(launch, n); }))

LLMP_GGML_RECIPE("llmp.mmvq.prepared", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "original ggml_cuda_op_mul_mat_vec_q over a shared padded Q8_1 input; "
                 "original MMVQ selection, geometry and reduction, dense one-to-eight columns",
                 1, ([](ConstNodes n) { return CheckMmvqPrepared(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMmvqPrepared(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.mmvq.moe", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulIdGlu),
                 "ggml_cuda_mul_mat_vec_q with ids and fused gate/GLU and/or per-expert bias "
                 "(mul_mat_vec_q_moe / mul_mat_vec_q<type, 1, true>); upstream launch",
                 1, ([](ConstNodes n) { return CheckMmvqMoe(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMmvqMoe(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat_id_glu.mmvq_fused",
                 llmp::ir::Fused(llmp::ir::FusedKind::kMatMulIdGlu),
                 "ggml_cuda_mul_mat_vec_q with ids, gate, GLU and optional per-expert biases", 1,
                 ([](ConstNodes n) { return CheckMmvqMoe(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMmvqMoe(launch, n[0]); }))

LLMP_GGML_RECIPE("ggml.mul_mat_id_add.mmvq_fused",
                 llmp::ir::Fused(llmp::ir::FusedKind::kMatMulIdAdd),
                 "ggml_cuda_mul_mat_vec_q with ids and fused per-expert bias", 1,
                 ([](ConstNodes n) { return CheckMmvqMoe(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunMmvqMoe(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.vecq", llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                 "VecQKernel<type, rows, warps, glu>: GGML's vec_dot_*_q8_1 over up to 8 tokens a "
                 "weight read, one block per distinct expert and row block; SwiGLU in the kernel",
                 1, ([](ConstNodes n) { return CheckVecQ(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunVecQ(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4RouteName, llmp::ir::Primitive(llmp::ir::Op::kExpertSort),
                 "RouteKernel: a warp a token, sqrt(softplus), top-k by argmax rounds, normalized",
                 1, ([](ConstNodes n) { return CheckDsv4Route(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4Route(launch, n[0]); }))

LLMP_GGML_RECIPE(kVideoRopeName, llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "VideoRopeKernel: BailingMM2 video_rope multi-section NeoX rotation", 1,
                 ([](ConstNodes n) { return CheckVideoRope(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunVideoRope(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4CombineName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
                 "CombineKernel: four columns a thread, experts in order, then the shared expert",
                 1, ([](ConstNodes n) { return CheckDsv4Combine(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4Combine(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kDsv4WeightedReduceName, llmp::ir::Fused(llmp::ir::FusedKind::kMoeCombine),
    "WeightedReduceKernel: one column per thread, initial rounded F32 multiply "
    "then every remaining slot in ascending rounded multiply/adds; no contraction or scratch",
    1, ([](ConstNodes n) { return CheckDsv4OrderedReduce(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunDsv4OrderedReduce(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kDsv4HcMixName, llmp::ir::Primitive(llmp::ir::Op::kHcPre),
    "HC mixing: legacy 64-chunk schedule or generic grid-stride products and sum of squares", 1,
    ([](ConstNodes n) { return CheckDsv4HcMix(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunDsv4HcMix(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4HcPreName, llmp::ir::Primitive(llmp::ir::Op::kHcPre),
                 "HC preparation: legacy 1,024-thread schedule or generic output-funded Sinkhorn, "
                 "weighted sum and RMSNorm times the weight",
                 1, ([](ConstNodes n) { return CheckDsv4HcPre(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4HcPre(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4CompressName, llmp::ir::Primitive(llmp::ir::Op::kSoftMax),
                 "CompressKernel: a block a compressed block, a thread a channel; the rows' "
                 "online softmax and weighted sum",
                 1, ([](ConstNodes n) { return CheckDsv4Compress(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4Compress(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.visible_top_k", llmp::ir::Primitive(llmp::ir::Op::kTopK),
                 "exact visible-prefix radix selection, ascending IDs and -1 padding", 1,
                 ([](ConstNodes n) { return CheckVisibleTopK(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunVisibleTopK(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.fp4_index_score", llmp::ir::Primitive(llmp::ir::Op::kIndexScore),
                 "E2M1 Q and K with UE8M0 per 32, BF16 weights and logits", 1,
                 ([](ConstNodes n) { return CheckFp4IndexScore(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunFp4IndexScore(launch, n[0]); }))
LLMP_GGML_RECIPE("llmp.fp4_rounded_index_score",
                 llmp::ir::Primitive(llmp::ir::Op::kRoundedIndexScore),
                 "E2M1 Q and K with UE8M0 per 32, BF16 weights and logits", 1,
                 ([](ConstNodes n) { return CheckFp4IndexScore(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunFp4IndexScore(launch, n[0]); }))
LLMP_GGML_RECIPE("llmp.rounded_index_score", llmp::ir::Primitive(llmp::ir::Op::kIndexScore),
                 "one full-output literal -Inf fill, then LidScoreKernel<R,H> for 32 or 64 heads; "
                 "original 128MiB group boundaries, R1/2/4, 256/1024-key blocks; "
                 "half RN query, eight MMA steps and native FTZ/FMA head reduction; no scratch",
                 1, ([](ConstNodes n) { return CheckRoundedIndexScore(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunRoundedIndexScore(launch, n[0]);
                 }))

LLMP_GGML_RECIPE("llmp.prefix_overwrite", llmp::ir::Primitive(llmp::ir::Op::kFill),
                 "exact integer bit-copy within clamped row prefix and literal fill outside", 1,
                 ([](ConstNodes n) { return CheckPrefixOverwrite(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunPrefixOverwrite(launch, n[0]); }))

LLMP_GGML_RECIPE(kRelativeBiasName, llmp::ir::Primitive(llmp::ir::Op::kRelativeBias),
                 "exact integer bit-copy of the table at in-range distances and +0 elsewhere; "
                 "one thread an output element",
                 1, ([](ConstNodes n) { return CheckRelativeBias(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunRelativeBias(launch, n[0]); }))

LLMP_GGML_RECIPE(kFwhtName, llmp::ir::Primitive(llmp::ir::Op::kFwht),
                 "block-wise normalized Sylvester Walsh-Hadamard transform along axis 0 with "
                 "optional fused pre- or post-sign vector",
                 1, ([](ConstNodes n) { return CheckFwht(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunFwht(launch, n[0]); }))

LLMP_GGML_RECIPE(kSwiGluSoftcapName, llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "fused softcapped SwiGLU: gate_cap * tanh(g / gate_cap) * sigmoid(g) * up_cap * "
                 "tanh(u / up_cap), strided F32 inputs into packed F32",
                 1, ([](ConstNodes n) { return CheckSwiGluSoftcap(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSwiGluSoftcap(launch, n[0]); }))

LLMP_GGML_RECIPE(kGluRelu2Name, llmp::ir::Primitive(llmp::ir::Op::kGlu),
                 "fused squared ReLU: relu(x)^2 over packed 16-byte-aligned F32", 1,
                 ([](ConstNodes n) { return CheckRelu2(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunRelu2(launch, n[0]); }))

LLMP_GGML_RECIPE(kBlockMixName, llmp::ir::Fused(llmp::ir::FusedKind::kBlockMix),
                 "fused block attention-residual mix: one 256-thread block per token row, "
                 "unweighted RMS norm + query softmax + weighted sum",
                 1, ([](ConstNodes n) { return CheckBlockMix(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunBlockMix(launch, n[0]); }))

LLMP_GGML_RECIPE(kBlockMixRmsNormName, llmp::ir::Fused(llmp::ir::FusedKind::kBlockMix),
                 "BlockMixRmsNormKernel: llmp.block.mix + rms_norm(+mul+bf16) in one launch, "
                 "writing mix and normalized outputs; paired by lowering only",
                 0, ([](ConstNodes n) { return CheckBlockMixRmsNorm(n, true, true); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunBlockMixRmsNorm(launch, n, true, true);
                 }))

LLMP_GGML_RECIPE(kBlockMixRmsNormElideName, llmp::ir::Fused(llmp::ir::FusedKind::kBlockMix),
                 "BlockMixRmsNormKernel: llmp.block.mix + rms_norm(+mul+bf16) in one launch, "
                 "eliding dead mix output; paired by lowering only",
                 0, ([](ConstNodes n) { return CheckBlockMixRmsNorm(n, false, true); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunBlockMixRmsNorm(launch, n, false, true);
                 }))

LLMP_GGML_RECIPE(kBlockMixRmsNormBf16ElideName, llmp::ir::Fused(llmp::ir::FusedKind::kBlockMix),
                 "BlockMixRmsNormKernel: llmp.block.mix + rms_norm_mul + llmp.bf16 in one launch, "
                 "eliding dead mix and F32 mul outputs; paired by lowering only",
                 0, ([](ConstNodes n) { return CheckBlockMixRmsNorm(n, false, false); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunBlockMixRmsNorm(launch, n, false, false);
                 }))

LLMP_GGML_RECIPE(kBlockMixDualRmsNormConcatName, llmp::ir::Fused(llmp::ir::FusedKind::kBlockMix),
                 "BlockMixDualRmsNormConcatKernel: llmp.block.mix (q=1) + "
                 "llmp.dual_rms_norm_concat in one launch; paired by lowering only",
                 2,
                 ([](ConstNodes n) { return CheckBlockMixDualRmsNormConcat(n[0], n[1], nullptr); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunBlockMixDualRmsNormConcat(launch, n[0], n[1], nullptr);
                 }))

LLMP_GGML_RECIPE(kBlockMixDualRmsNormConcatBf16Name,
                 llmp::ir::Fused(llmp::ir::FusedKind::kBlockMix),
                 "BlockMixDualRmsNormConcatKernel: llmp.block.mix (q=1) + "
                 "llmp.dual_rms_norm_concat + llmp.bf16 in one launch; paired by lowering only",
                 3, ([](ConstNodes n) { return CheckBlockMixDualRmsNormConcat(n[0], n[1], n[2]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunBlockMixDualRmsNormConcat(launch, n[0], n[1], n[2]);
                 }))

LLMP_GGML_RECIPE(kWriteSlotsName, llmp::ir::Fused(llmp::ir::FusedKind::kWriteSlots),
                 "single-pass float4-vectorized slot replacement into [W, S, R] residual streams",
                 1, ([](ConstNodes n) { return CheckWriteSlots(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunWriteSlots(launch, n[0]); }))

LLMP_GGML_RECIPE(kDualRmsNormConcatName, llmp::ir::Fused(llmp::ir::FusedKind::kDualRmsNormConcat),
                 "fused unweighted RMS norm of two F32 [W, R] tensors concatenated on axis 0", 1,
                 ([](ConstNodes n) { return CheckDualRmsNormConcat(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunDualRmsNormConcat(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kTanhGateMixName, llmp::ir::Fused(llmp::ir::FusedKind::kTanhGateMix),
                 "fused float4-vectorized (x - tanh(f) * x) + tanh(g) * m message gate update", 1,
                 ([](ConstNodes n) { return CheckTanhGateMix(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunTanhGateMix(launch, n[0]); }))

LLMP_GGML_RECIPE(kDualGateProjTanhMixName,
                 llmp::ir::Fused(llmp::ir::FusedKind::kDualGateProjTanhMix),
                 "fused sub-warp dual gate projection (forget/gain @ down) + tanh gate mix", 1,
                 ([](ConstNodes n) { return CheckDualGateProjTanhMix(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunDualGateProjTanhMix(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kL2ClipName, llmp::ir::Fused(llmp::ir::FusedKind::kL2Clip),
                 "fused warp-per-row L2 norm clip x / max(1, (|x| + eps) / threshold)", 1,
                 ([](ConstNodes n) { return CheckL2Clip(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunL2Clip(launch, n[0]); }))

LLMP_GGML_RECIPE(kLlama4QueryScaleName, llmp::ir::Fused(llmp::ir::FusedKind::kLlama4QueryScale),
                 "per-row Ministral3/Llama4 query scaling 1 + beta*log1p(floor(pos/orig_ctx))", 1,
                 ([](ConstNodes n) { return CheckLlama4QueryScale(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunLlama4QueryScale(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsaKvStoreFp8DsName, llmp::ir::Fused(llmp::ir::FusedKind::kDsaKvStoreFp8Ds),
                 "DSA UE8M0 fp8_ds KV cache store", 1,
                 ([](ConstNodes n) { return CheckDsaKvStoreFp8Ds(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsaKvStoreFp8Ds(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsaIndexerStoreFp8Name, llmp::ir::Fused(llmp::ir::FusedKind::kDsaIndexerStoreFp8),
                 "DSA UE8M0 FP8 indexer K cache store", 1,
                 ([](ConstNodes n) { return CheckDsaIndexerStoreFp8(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunDsaIndexerStoreFp8(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kDsaIndexerSelectFp8Name,
                 llmp::ir::Fused(llmp::ir::FusedKind::kDsaIndexerSelectFp8),
                 "DSA FP8 lightning indexer scoring + deterministic radix top-K", 1,
                 ([](ConstNodes n) { return CheckDsaIndexerSelectFp8(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunDsaIndexerSelectFp8(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kDsaSparseMqaFp8DsName, llmp::ir::Fused(llmp::ir::FusedKind::kDsaSparseMqaFp8Ds),
                 "DSA causal MQA over packed fp8_ds KV cache", 1,
                 ([](ConstNodes n) { return CheckDsaSparseMqaFp8Ds(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RunDsaSparseMqaFp8Ds(launch, n[0]);
                 }))

LLMP_GGML_RECIPE(kGdpRecurrenceF32Name, llmp::ir::Fused(llmp::ir::FusedKind::kGdpRecurrenceF32),
                 "Fused strictly-FP32 Householder-N GDP recurrence", 1,
                 ([](ConstNodes n) { return CheckGdpRecurrenceF32(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGdpRecurrenceF32(launch, n[0]); }))

LLMP_GGML_RECIPE(kFusedL2ClipName, llmp::ir::Fused(llmp::ir::FusedKind::kL2Clip),
                 "L2ClipKernel: optional rms_norm + head_weight mul + l2_clip + post_scale + "
                 "row_scale in one pass with PDL; paired by lowering",
                 0, ([](ConstNodes n) { return CheckFusedL2Clip(n); }),
                 ([](LaunchContext& launch, Nodes n) { return RunFusedL2Clip(launch, n); }))

LLMP_GGML_RECIPE(kRelu2Name, llmp::ir::Fused(llmp::ir::FusedKind::kRelu2),
                 "fused float4-vectorized squared ReLU max(x, 0)^2", 1,
                 ([](ConstNodes n) { return CheckRelu2(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunRelu2(launch, n[0]); }))

LLMP_GGML_RECIPE(kClampedRelu2Name, llmp::ir::Fused(llmp::ir::FusedKind::kClampedRelu2),
                 "fused float4-vectorized tanh-clamped squared ReLU max(0, BF16(c*tanh(x/c)))^2", 1,
                 ([](ConstNodes n) { return CheckClampedRelu2(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunClampedRelu2(launch, n[0]); }))

LLMP_GGML_RECIPE(kWideReadNormName, llmp::ir::Fused(llmp::ir::FusedKind::kWideReadNorm),
                 "fused register-resident float4 wide residual read + RMSNorm (optional dual "
                 "shortcut output)",
                 1, ([](ConstNodes n) { return CheckWideReadNorm(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunWideReadNorm(launch, n[0]); }))

LLMP_GGML_RECIPE(kWideWriteName, llmp::ir::Fused(llmp::ir::FusedKind::kWideWrite),
                 "fused float4 multi-stream wide residual write (in-place safe)", 1,
                 ([](ConstNodes n) { return CheckWideWrite(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunWideWrite(launch, n[0]); }))

LLMP_GGML_RECIPE(kShortConvName, llmp::ir::Fused(llmp::ir::FusedKind::kShortConv),
                 "fused causal depthwise short convolution with optional dynamic per-head taps, "
                 "residual add, scale, and in-place history updates for 1..7 owners",
                 1, ([](ConstNodes n) { return CheckShortConv(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunShortConv(launch, n[0]); }))

LLMP_GGML_RECIPE(kGatedShortConvName, llmp::ir::Fused(llmp::ir::FusedKind::kGatedShortConv),
                 "fused LFM2 gated causal depthwise short convolution (B*x -> conv1d -> C*y) "
                 "with in-place history update (decode/prefill) or read-only bx save (verify)",
                 1, ([](ConstNodes n) { return CheckGatedShortConv(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunGatedShortConv(launch, n[0]); }))

LLMP_GGML_RECIPE(kShortConvKvPrepName, llmp::ir::Fused(llmp::ir::FusedKind::kShortConv),
                 "fused decode K/V short_conv + optional l2_clip/rms_norm + set_rows cache store "
                 "in one launch with PDL; paired by lowering",
                 0, ([](ConstNodes n) { return CheckShortConvKvPrep(n); }),
                 ([](LaunchContext& launch, Nodes n) { return RunShortConvKvPrep(launch, n); }))

LLMP_GGML_RECIPE(kDynamicConvName, llmp::ir::Fused(llmp::ir::FusedKind::kDynamicConv),
                 "fused grouped causal dynamic convolution side within uniform segments", 1,
                 ([](ConstNodes n) { return CheckDynamicConv(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDynamicConv(launch, n[0]); }))

LLMP_GGML_RECIPE(kBiasedAttnName, llmp::ir::Fused(llmp::ir::FusedKind::kBiasedAttention),
                 "fused biased segment attention (relative bias + row sinks): FA2 MMA prefill "
                 "and warp/split-KV online-softmax decode without explicit score materialization",
                 1, ([](ConstNodes n) { return CheckBiasedAttn(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunBiasedAttn(launch, n[0]); }))

LLMP_GGML_RECIPE(kOwnerBiasedAttnName, llmp::ir::Fused(llmp::ir::FusedKind::kOwnerBiasedAttention),
                 "grouped 2..4-owner D=128 biased attention decode: one decode + one combine "
                 "launch writing directly to the joined output, bit-identical to solo decode",
                 0, ([](ConstNodes n) { return CheckOwnerBiasedAttn(n); }),
                 ([](LaunchContext& launch, Nodes n) { return RunOwnerBiasedAttn(launch, n); }))

LLMP_GGML_RECIPE(kStatelessAttnName, llmp::ir::Fused(llmp::ir::FusedKind::kStatelessAttention),
                 "fused packed variable-length stateless self-attention over per-row [start, end) "
                 "sequence bounds without host masks or per-segment launches",
                 1, ([](ConstNodes n) { return CheckStatelessAttn(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunStatelessAttn(launch, n[0]); }))

LLMP_GGML_RECIPE("llmp.selected_mask", llmp::ir::Primitive(llmp::ir::Op::kFill),
                 "duplicate-safe shared bitset and one writer per output half", 1,
                 ([](ConstNodes n) { return CheckSelectedMask(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSelectedMask(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4LidTopKName, llmp::ir::Primitive(llmp::ir::Op::kIndexScore),
                 "LidScoreKernel<R>: R rows' 64 heads a block on mma.sync F16 (F32 sums), 64 keys "
                 "a step; TopKKernel: a block a row, a radix select, ties to the lower row",
                 1, ([](ConstNodes n) { return CheckDsv4LidTopK(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4LidTopK(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnOwnersMlaName, llmp::ir::Fused(llmp::ir::FusedKind::kOwnerAttention),
                 "multi-owner warp-grouped split-KV absorbed MLA decode (D=576/512, NoPE "
                 "D=512/512, and D=320/256, 1..4 owners, bit-exact per-owner split count and "
                 "arithmetic)",
                 1, ([](ConstNodes n) { return CheckFlashAttnOwnersMlaNode(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnOwnersMla(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnOwnersCommonName, llmp::ir::Fused(llmp::ir::FusedKind::kOwnerAttention),
                 "compiled group-one MMA tiles over explicit owner roots and actual GQA", 1,
                 ([](ConstNodes n) { return CheckFlashAttnOwnersCommonNode(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) -> std::expected<void, KernelFailure> {
                   auto inputs = FlashAttnOwnersCommonFromNode(n[0]);
                   if (!inputs) return std::unexpected(inputs.error());
                   return FlashAttnOwnerRootsCommon(launch, *inputs);
                 }))

LLMP_GGML_RECIPE(kFlashAttnOwnersName, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "one to four active F16 independent K/V roots; whole-two/three, "
                 "split-four/eight/twelve or offset-filtered equal-width partial MMA partitions",
                 1, ([](ConstNodes n) { return CheckFlashAttnOwnersNode(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) -> std::expected<void, KernelFailure> {
                   auto inputs = FlashAttnOwnersFromNode(n[0]);
                   if (!inputs) return std::unexpected(inputs.error());
                   return FlashAttnOwnerRoots(launch, *inputs);
                 }))

LLMP_GGML_RECIPE(
    kCausalMaskName, llmp::ir::Primitive(llmp::ir::Op::kFill),
    "packed F16/F32 causal/ring or noncausal block mask from fresh segment I32 positions", 1,
    ([](ConstNodes n) { return CheckCausalMask(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunCausalMask(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kCausalMaskElidedName, llmp::ir::Primitive(llmp::ir::Op::kMaskBuild),
    "elided causal/ring mask whose only consumers classify analytically from 1D positions", 1,
    ([](ConstNodes n) { return CheckCausalMask(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunCausalMaskElided(launch, n[0]); }))

LLMP_GGML_RECIPE(kDecisionMaskName, llmp::ir::Primitive(llmp::ir::Op::kMaskBuild),
                 "packed F16/F32 structured decision mask from 1D (owner_id, q_id) tag pairs", 1,
                 ([](ConstNodes n) { return CheckDecisionMask(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDecisionMask(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kDecisionMaskElidedName, llmp::ir::Primitive(llmp::ir::Op::kMaskBuild),
    "elided decision mask whose only consumers classify analytically from 1D tag pairs", 1,
    ([](ConstNodes n) { return CheckDecisionMaskElided(n[0]); }),
    ([](LaunchContext& launch, Nodes n) { return RunDecisionMaskElided(launch, n[0]); }))

LLMP_GGML_RECIPE(kDsv4SparseMaskName, llmp::ir::Primitive(llmp::ir::Op::kFill),
                 "SparseMaskKernel: a block a row, the window's mask copied, -inf, then the "
                 "selected rows 0",
                 1, ([](ConstNodes n) { return CheckDsv4SparseMask(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunDsv4SparseMask(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnVecQ8Name, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "ggml_cuda_flash_attn_ext_vec_case<D, Q8_0, Q8_0> for D 64, 256, and 512: "
                 "flash_attn_mask_to_KV_max<ncols> from 1,024 query rows, flash_attn_ext_vec<D, "
                 "1 or 2, Q8_0, Q8_0, softcap at D 256>, flash_attn_combine_results<D> over "
                 "parallel blocks; Q to Q8_1 in shared memory; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckFlashAttnVecQuant(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnVecQuant(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnVecQ4Name, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "ggml_cuda_flash_attn_ext_vec_case<D, Q4_0, Q4_0> for D 64 and 256: "
                 "flash_attn_mask_to_KV_max<ncols> from 1,024 query rows, flash_attn_ext_vec<D, "
                 "1 or 2, Q4_0, Q4_0, softcap at D 256>, flash_attn_combine_results<D> over "
                 "parallel blocks; Q to Q8_1 in shared memory; upstream launch configuration",
                 1, ([](ConstNodes n) { return CheckFlashAttnVecQuant(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnVecQuant(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnVecQ4_1Name, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "QuantDecodeMmaKernel/QuantPrefillMmaKernel<D, Q4_1, false> for D 64 and 128: "
                 "GQA-packed split-K FP16 tensor-core MMA over Q4_1 K/V blocks on-chip",
                 1, ([](ConstNodes n) { return CheckFlashAttnVecQuant(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnVecQuant(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnVecNvfp4Name, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "QuantDecodeMmaKernel/QuantPrefillMmaKernel<D, NVFP4, false> for D 64 and 128: "
                 "GQA-packed split-K FP16 tensor-core MMA over NVFP4 K/V blocks on-chip",
                 1, ([](ConstNodes n) { return CheckFlashAttnVecQuant(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnVecQuant(launch, n[0]); }))

LLMP_GGML_RECIPE(kSetRowsQuantName, llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
                 "QuantizedStores: a thread per 32-value block, k_set_rows_quant's indexing, F32 "
                 "rows at I32 or I64 indices into Q8_0 or Q4_0 by the reference quantizers' IEEE "
                 "steps; 256 threads a block, no scratch",
                 1, ([](ConstNodes n) { return CheckSetRowsQuant(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SetRowsQuant(launch, n[0]); }))

LLMP_GGML_RECIPE(kSetRowsQuantGroupName, llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
                 "QuantizedStores over two through sixteen independent stores, a grid row each; "
                 "descriptors in launch arguments; no scratch",
                 0, (&CheckSetRowsQuantGroup), (&SetRowsQuantGroup))

LLMP_GGML_RECIPE(kRopeSetRowsQuantName, llmp::ir::Fused(llmp::ir::FusedKind::kRopeStore),
                 "RopeQuantizedStore<has_ff>: a thread per 32-value block of a token's row, "
                 "rope_neox's rotation (GGML's device flags), then the reference quantizers' IEEE "
                 "steps into Q8_0 or Q4_0; 256 threads a block, no scratch",
                 2, ([](ConstNodes n) { return CheckRopeSetRowsQuant(n[0], n[1]); }),
                 ([](LaunchContext& launch, Nodes n) {
                   return RopeSetRowsQuant(launch, n[0], n[1]);
                 }))

LLMP_GGML_RECIPE(kKvDecodeF16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "KvDecodeF16Kernel: a thread per pair of a block's values, d * q exact in F32 "
                 "rounded once to F16, contiguous Q8_0 or Q4_0 into packed F16; 256 threads a "
                 "block, no scratch",
                 1, ([](ConstNodes n) { return CheckKvDecodeF16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return KvDecodeF16(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnVecFp8Name, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "FlashAttnVecFp8Kernel: direct OCP E4M3 KV decode attention with split-K "
                 "parallelism for D 64/128/256/512, optional positive softcap and F32 sinks",
                 1, ([](ConstNodes n) { return CheckFlashAttnVecFp8(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnVecFp8(launch, n[0]); }))

LLMP_GGML_RECIPE(kFlashAttnMlaFp8Name, llmp::ir::Primitive(llmp::ir::Op::kAttention),
                 "MlaMmaSplitKernel<kFp8=true>: direct OCP E4M3 absorbed-MLA split-KV Tensor-Core "
                 "attention for D 576/512, D 320/256 (1..4 rows), and NoPE D 512/512 (1..65535 "
                 "rows), V a prefix view of K",
                 1, ([](ConstNodes n) { return CheckFlashAttnMlaFp8(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return FlashAttnMlaFp8(launch, n[0]); }))

LLMP_GGML_RECIPE(kSetRowsFp8Name, llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
                 "SetRowsFp8Kernel: F32 rows quantized to OCP E4M3 (__NV_SATFINITE) and stored at "
                 "I32 or I64 row indices; 256 threads a block, no scratch",
                 1, ([](ConstNodes n) { return CheckSetRowsFp8(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return SetRowsFp8(launch, n[0]); }))

LLMP_GGML_RECIPE(kKvDecodeFp8F16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "KvDecodeFp8F16Kernel: contiguous OCP E4M3 decoded to packed F16 via hardware "
                 "fp8x2-to-half2 conversion; 256 threads a block, no scratch",
                 1, ([](ConstNodes n) { return CheckKvDecodeFp8F16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return KvDecodeFp8F16(launch, n[0]); }))

LLMP_GGML_RECIPE(kMlaKvDecodeFp8F16Name, llmp::ir::Primitive(llmp::ir::Op::kConvert),
                 "MlaKvDecodeFp8F16Kernel: split-precision FP8 MLA latent cell (per-128-ch scaled "
                 "E4M3 c_kv + exact F16 k_rope) unpacked to packed F16; no scratch",
                 1, ([](ConstNodes n) { return CheckMlaKvDecodeFp8F16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return MlaKvDecodeFp8F16(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kRmsNormMulRopeScaledName, llmp::ir::Fused(llmp::ir::FusedKind::kRmsNormMulRope),
    "ScaledNormRopeKernel: F32 RMS norm times 1-D weight fused with scaled/proportional "
    "RoPE in one shared-memory pass per head row",
    3, ([](ConstNodes n) { return CheckRmsNormMulRopeScaled(n[0], n[1], n[2]); }),
    ([](LaunchContext& launch, Nodes n) { return RmsNormMulRopeScaled(launch, n[0], n[1], n[2]); }))

LLMP_GGML_RECIPE(kRopeScaledF16Name, llmp::ir::Primitive(llmp::ir::Op::kRope),
                 "ScaledRopeKernel<half>: scaled/query-scaled RoPE writing packed F16 for FA2", 1,
                 ([](ConstNodes n) { return CheckRopeScaledF16(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RopeScaledF16(launch, n[0]); }))

LLMP_GGML_RECIPE(
    kRmsNormMulRopeScaledF16Name, llmp::ir::Fused(llmp::ir::FusedKind::kRmsNormMulRope),
    "ScaledNormRopeKernel<half>: F32 RMS norm times 1-D weight fused with scaled/proportional "
    "RoPE writing packed F16 for FA2",
    3, ([](ConstNodes n) { return CheckRmsNormMulRopeScaledF16(n[0], n[1], n[2]); }),
    ([](LaunchContext& launch, Nodes n) {
      return RmsNormMulRopeScaledF16(launch, n[0], n[1], n[2]);
    }))

LLMP_GGML_RECIPE("llmp.select", llmp::ir::Primitive(llmp::ir::Op::kSelect),
                 "I32 nonzero predicate; literal byte copy from chosen dense scalar branch; "
                 "broadcast without arithmetic or inspection of unselected payload",
                 1, ([](ConstNodes n) { return CheckSelect(n[0]); }),
                 ([](LaunchContext& launch, Nodes n) { return RunSelect(launch, n[0]); }))
