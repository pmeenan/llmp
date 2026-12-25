// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// One explicit row per primitive and fused key. No defaults: a new operation
// must choose its structural metadata here. Shape-dependent constraints remain
// in the inference and decomposition implementations.
// key, name, params, required/max sources, inference handler, parameter validator,
// layout, partition rule, decomposes, decomposition handler, reference path,
// direct write mask, aliased outputs. Handlers are typed in their owning modules;
// missing symbols fail compilation. NoDecomposition and kWhole are explicit.
//
// Names are the identity; order is free. Digests and keys name an operation
// by its name here (graph.cc), never by its row's position, so a row may go
// anywhere (beside its relatives) and rows may be removed: each name is
// unique among primitives and among fused kinds (ir_test.cc), and changing
// one changes every digest that names it.
// Structure.
LLMP_PRIMITIVE(kInput, "input", 0, 0, 0, Leaf, ValidateNone, kStructural, kWhole, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kWeight, "weight", 0, 0, 0, Leaf, ValidateNone, kStructural, kWhole, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kState, "state", 0, 0, 0, Leaf, ValidateNone, kStructural, kWhole, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kBitCast, "bit_cast", 0, 1, 1, InferBitCast, ValidateNone, kStructural, kCustom,
               false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kView, "view", 0, 1, 1, InferView, ValidateNone, kStructural, kView, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kReshape, "reshape", 0, 1, 1, InferReshape, ValidateNone, kStructural, kReshape,
               false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kPermute, "permute", sizeof(PermuteParams), 1, 1, InferPermute, ValidateNone,
               kStructural, kPermute, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kCont, "cont", 0, 1, 1, InferCont, ValidateNone, kFixed, kCont, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kConcat, "concat", sizeof(ConcatParams), 2, 2, InferConcat, ValidateNone, kConcat,
               kConcat, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kRepeat, "repeat", 0, 1, 1, InferRepeat, ValidateNone, kElementwise, kUnary, false,
               NoDecomposition, kDirect, 0, -1, -1)

// a dense tensor into another encoding (a cast)
LLMP_PRIMITIVE(kConvert, "convert", 0, 1, 1, InferConvert, ValidateNone, kElementwise, kUnary,
               false, NoDecomposition, kDirect, 0, -1, -1)

// rows gathered by index
LLMP_PRIMITIVE(kGetRows, "get_rows", 0, 2, 2, InferGetRows, ValidateNone, kFixed, kGetRows, false,
               NoDecomposition, kDirect, 0, -1, -1)
// Products.
LLMP_PRIMITIVE(kMatMul, "mul_mat", sizeof(ProductParams), 2, 2, InferMatMul, ValidateNone, kFixed,
               kMatMul, false, NoDecomposition, kDirect, 0, -1, -1)

// grouped: each row times its selected matrices
LLMP_PRIMITIVE(kMatMulId, "mul_mat_id", sizeof(ProductParams), 3, 3, InferMatMulId, ValidateNone,
               kFixed, kMatMulId, false, NoDecomposition, kDirect, 0, -1, -1)

// activations into a product's input form (a quantization)
LLMP_PRIMITIVE(kPrepare, "prepare", 0, 1, 1, InferPrepare, ValidateNone, kFixed, kPrepare, false,
               NoDecomposition, kDirect, 0, -1, -1)

// routed rows sorted by matrix: a grouped product's worklist
LLMP_PRIMITIVE(kExpertSort, "expert_sort", sizeof(ExpertSortParams), 1, 1, InferExpertSort,
               ValidateNone, kFixed, kWhole, false, NoDecomposition, kDirect, 0, -1, -1)
// Attention and masks.
// AttnParams
LLMP_PRIMITIVE(kAttention, "attention", sizeof(AttnParams), 3, 5, InferAttention, ValidateNone,
               kFixed, kAttention, true, DecomposePrimitiveAttention, kDirect, 0, -1, -1)

// MaskParams
LLMP_PRIMITIVE(kMaskBuild, "mask_build", sizeof(MaskParams), 2, 3, InferMaskBuild, ValidateNone,
               kFixed, kWhole, false, NoDecomposition, kDirect, 0, -1, -1)

// (table F32 [E, H, R], q_pos I32 [R], cell_pos I32 [C]): F32 [C, R, H]
LLMP_PRIMITIVE(kRelativeBias, "relative_bias", 0, 3, 3, InferRelativeBias, ValidateNone, kFixed,
               kWhole, false, NoDecomposition, kDirect, 0, -1, -1)

// rows stored at indices (set_rows)
LLMP_PRIMITIVE(kCacheStore, "cache_store", 0, 3, 3, InferCacheStore, ValidateNone, kFixed,
               kCacheStore, false, NoDecomposition, kDirect, 1, -1, -1)

// sparse attention's cell scores
LLMP_PRIMITIVE(kIndexScore, "index_score", sizeof(RoundedIndexScoreParams), 3, 4, InferIndexScore,
               ValidateNone, kFixed, kCustom, true, DecomposePrimitiveIndexScore, kDirect, 0, -1,
               -1)

// compressed KV pooling
LLMP_PRIMITIVE(kPool, "pool", sizeof(PoolParams), 1, 2, InferPool, ValidateNone, kFixed, kCustom,
               true, DecomposePrimitivePool, kDirect, 0, -1, -1)
// Norms and rotations.
LLMP_PRIMITIVE(kRmsNorm, "rms_norm", sizeof(NormParams), 1, 1, InferNorm, ValidateNone, kFixed,
               kRows, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kL2Norm, "l2_norm", sizeof(NormParams), 1, 1, InferNorm, ValidateNone, kFixed, kRows,
               false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kLayerNorm, "layer_norm", sizeof(NormParams), 1, 1, InferNorm, ValidateNone, kFixed,
               kRows, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kChannelNorm, "channel_norm", sizeof(NormParams), 1, 1, InferNorm, ValidateNone,
               kFixed, kChannelNorm, false, NoDecomposition, kDirect, 0, -1, -1)

// RopeParams
LLMP_PRIMITIVE(kRope, "rope", sizeof(RopeParams), 2, 3, InferRope, ValidateNone, kFixed, kRope,
               false, NoDecomposition, kDirect, 0, -1, -1)

// FwhtParams: normalized Sylvester Walsh-Hadamard transform along axis 0, optional 1D F32 signs
LLMP_PRIMITIVE(kFwht, "fwht", sizeof(FwhtParams), 1, 2, InferFwht, ValidateNone, kFixed, kRows,
               false, NoDecomposition, kDirect, 0, -1, -1)
// Elementwise.
LLMP_PRIMITIVE(kAdd, "add", 0, 2, 2, InferBinary, ValidateNone, kElementwise, kAdditive, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kSub, "sub", 0, 2, 2, InferBinary, ValidateNone, kElementwise, kAdditive, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kMul, "mul", 0, 2, 2, InferBinary, ValidateNone, kElementwise, kMultiply, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kDiv, "div", 0, 2, 2, InferBinary, ValidateNone, kElementwise, kDivide, false,
               NoDecomposition, kDirect, 0, -1, -1)

// x · scale + bias
LLMP_PRIMITIVE(kScale, "scale", sizeof(ScaleParams), 1, 1, InferScale, ValidateNone, kElementwise,
               kScale, false, NoDecomposition, kDirect, 0, -1, -1)

// UnaryParams
LLMP_PRIMITIVE(kUnary, "unary", sizeof(UnaryParams), 1, 1, InferUnary, ValidateNone, kElementwise,
               kUnary, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kClamp, "clamp", sizeof(ClampParams), 1, 1, InferClamp, ValidateNone, kElementwise,
               kUnary, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kFill, "fill", sizeof(FillParams), 0, 0, InferFill, ValidateNone, kFixed, kWhole,
               false, NoDecomposition, kDirect, 0, -1, -1)

// GluParams
LLMP_PRIMITIVE(kGlu, "glu", sizeof(GluParams), 1, 2, InferGlu, ValidateNone, kElementwise, kGlu,
               false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kSoftcap, "softcap", sizeof(SoftcapParams), 1, 1, InferSoftcap, ValidateNone, kFixed,
               kUnary, false, NoDecomposition, kDirect, 0, -1, -1)
// Reductions and selection.
LLMP_PRIMITIVE(kSumRows, "sum_rows", 0, 1, 1, InferSumRows, ValidateNone, kFixed, kRowReduce, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kSoftMax, "soft_max", sizeof(SoftMaxParams), 1, 3, InferSoftMax, ValidateNone,
               kFixed, kSoftMax, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kArgmax, "argmax", sizeof(ArgmaxParams), 1, 1, InferArgmax, ValidateNone, kFixed,
               kArgmax, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kArgsort, "argsort", sizeof(ArgsortParams), 1, 1, InferArgsort, ValidateNone, kFixed,
               kRowReduce, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kTopK, "top_k", sizeof(TopKParams), 1, 1, InferTopK, ValidateNone, kFixed,
               kRowReduce, false, NoDecomposition, kDirect, 0, -1, -1)
// Routing.
// RouteParams: scores into selected experts and weights
LLMP_PRIMITIVE(kRoute, "route", sizeof(RouteParams), 1, 4, InferRoute, ValidateNone, kFixed,
               kCustom, true, DecomposePrimitiveRoute, kDirect, 0, -1, -1)

// the selected experts' outputs, weighted and summed
LLMP_PRIMITIVE(kExpertReduce, "expert_reduce", 0, 2, 4, InferExpertReduce, ValidateNone, kFixed,
               kExpertReduce, true, DecomposePrimitiveExpertReduce, kDirect, 0, -1, -1)
// Recurrences and convolutions.
LLMP_PRIMITIVE(kSsmConv, "ssm_conv", 0, 2, 2, InferSsmConv, ValidateNone, kFixed, kChannelNorm,
               true, DecomposePrimitiveSsmConv, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kGatedDeltaNet, "gated_delta_net", 0, 6, 6, InferGatedDeltaNet, ValidateNone, kFixed,
               kAttention, true, DecomposePrimitiveGatedDeltaNet, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kConv2d, "conv_2d", sizeof(Conv2dParams), 2, 3, InferConv2d, ValidateNone, kFixed,
               kWhole, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kUpsample, "upsample", sizeof(UpsampleParams), 1, 1, InferUpsample, ValidateNone,
               kFixed, kWhole, false, NoDecomposition, kDirect, 0, -1, -1)

// Media's 1-D convolutions and padding (I1): composites with a direct
// reference and a primitive decomposition (op.h).
LLMP_PRIMITIVE(kConv1d, "conv_1d", sizeof(Conv1dParams), 2, 3, InferConv1d, ValidateNone, kFixed,
               kWhole, true, DecomposePrimitiveConv1d, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kConvTranspose1d, "conv_transpose_1d", sizeof(ConvTranspose1dParams), 2, 3,
               InferConvTranspose1d, ValidateNone, kFixed, kWhole, true,
               DecomposePrimitiveConvTranspose1d, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kPad, "pad", sizeof(PadParams), 1, 1, InferPad, ValidatePad, kFixed, kWhole, true,
               DecomposePrimitivePad, kDirect, 0, -1, -1)
// Hyper-connections: composite ops with a mandatory primitive
// decomposition.
// streams folded into one
LLMP_PRIMITIVE(kHcPre, "hc_pre", sizeof(HcParams), 2, 2, InferHcPre, ValidateNone, kFixed, kCustom,
               true, DecomposePrimitiveHcPre, kDirect, 0, -1, -1)

// one output spread back over the streams
LLMP_PRIMITIVE(kHcPost, "hc_post", sizeof(HcParams), 3, 4, InferHcPost, ValidateNone, kFixed,
               kCustom, true, DecomposePrimitiveHcPost, kDirect, 0, -1, -1)

// HcParams: the mixing weights
LLMP_PRIMITIVE(kHcMix, "hc_mix", sizeof(HcParams), 3, 3, InferHcMix, ValidateNone, kFixed, kCustom,
               true, DecomposePrimitiveHcMix, kDirect, 0, -1, -1)
// Sampling and collectives.
LLMP_PRIMITIVE(kSample, "sample", sizeof(SampleParams), 1, 2, InferSample, ValidateNone, kFixed,
               kWhole, false, NoDecomposition, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kAllReduce, "all_reduce", sizeof(CollectiveParams), 1, 1, InferCollectiveCopy,
               ValidateNone, kFixed, kWhole, false, NoDecomposition, kCollective, 0, -1, -1)

LLMP_PRIMITIVE(kAllGather, "all_gather", sizeof(CollectiveParams), 1, 1, InferAllGather,
               ValidateNone, kFixed, kWhole, false, NoDecomposition, kCollective, 0, -1, -1)

LLMP_PRIMITIVE(kAllToAll, "all_to_all", sizeof(CollectiveParams), 1, 1, InferCollectiveCopy,
               ValidateNone, kFixed, kWhole, false, NoDecomposition, kCollective, 0, -1, -1)

LLMP_PRIMITIVE(kSend, "send", sizeof(CollectiveParams), 1, 1, InferSend, ValidateNone, kFixed,
               kWhole, false, NoDecomposition, kCollective, 0, -1, -1)

LLMP_PRIMITIVE(kRecv, "recv", sizeof(CollectiveParams), 0, 0, InferRecv, ValidateNone, kFixed,
               kWhole, false, NoDecomposition, kCollective, 0, -1, -1)
// A pattern's result; FusedKind names it.
LLMP_PRIMITIVE(kFused, "fused", 0, 0, 0, InferInvalid, ValidateNone, kFixed, kWhole, false,
               NoDecomposition, kDecomposition, 0, -1, -1)
// Exact visibility-bounded selection and its bit-preserving mask.
LLMP_PRIMITIVE(kVisibleTopK, "visible_top_k", sizeof(TopKParams), 2, 2, InferVisibleTopK,
               ValidateNone, kFixed, kWhole, true, DecomposePrimitiveVisibleTopK, kDirect, 0, -1,
               -1)

LLMP_PRIMITIVE(kSelectedMask, "selected_mask", sizeof(SelectedMaskParams), 2, 2, InferSelectedMask,
               ValidateNone, kFixed, kWhole, true, DecomposePrimitiveSelectedMask, kDirect, 0, -1,
               -1)

LLMP_PRIMITIVE(kRoundedIndexScore, "rounded_index_score", sizeof(RoundedIndexScoreParams), 4, 4,
               InferRoundedIndexScore, ValidateNone, kFixed, kCustom, true,
               DecomposePrimitiveRoundedIndexScore, kDirect, 0, -1, -1)

LLMP_PRIMITIVE(kPrefixOverwrite, "prefix_overwrite", sizeof(PrefixOverwriteParams), 2, 2,
               InferPrefixOverwrite, ValidateNone, kFixed, kWhole, false, NoDecomposition, kDirect,
               0, -1, -1)

LLMP_PRIMITIVE(kSelect, "select", 0, 3, 3, InferSelect, ValidateNone, kFixed, kWhole, false,
               NoDecomposition, kDirect, 0, -1, -1)

LLMP_FUSED(kNone, "none", 0, 0, 0, InferInvalid, ValidateNone, kFixed, kWhole, false,
           NoDecomposition, kNone, 0, -1, -1)

// (x, w): NormParams: rms_norm(x) · w
LLMP_FUSED(kRmsNormMul, "rms_norm_mul", sizeof(NormParams), 2, 2, InferFused, ValidateNone, kFixed,
           kWhole, true, DecomposeRmsNormMul, kDecomposition, 0, -1, -1)
// (x [D, H, T], pos [T]) or (x [D, H, T], w [D], pos [T], freq?):
// NormRopeParams: rope(rms_norm(x, eps) [· w]).
LLMP_FUSED(kRmsNormMulRope, "rms_norm_mul_rope", sizeof(NormRopeParams), 2, 4, InferFused,
           ValidateNormRope, kFixed, kWhole, true, DecomposeRmsNormMulRope, kDecomposition, 0, -1,
           -1)

// (x, w, r): NormParams: rms_norm(x) · w + r
LLMP_FUSED(kRmsNormMulAdd, "rms_norm_mul_add", sizeof(NormParams), 3, 3, InferFused, ValidateNone,
           kFixed, kWhole, true, DecomposeRmsNormMulAdd, kDecomposition, 0, -1, -1)
// (x [D, H, T], pos, cache [D · H, C], idx [T], freq?): RopeParams: the
// rotated rows stored; the output is a view of cache.
LLMP_FUSED(kRopeStore, "rope_store", sizeof(RopeParams), 4, 5, InferFused, ValidateRope, kFixed,
           kWhole, true, DecomposeRopeStore, kDecomposition, 0, 2, -1)
// (w_gate, w_up, x): GluParams: glu(w_gate · x, w_up · x), the gate's
// product the GLU's gate (GGML's ggml_glu_split(gate, up) over its
// mul_mat(w_gate, x) and mul_mat(w_up, x); the weights first, as
// kMatMulAdd's).
LLMP_FUSED(kMatMulGlu, "mul_mat_glu", sizeof(GluParams), 3, 3, InferFused, ValidateMatMulGlu,
           kFixed, kWhole, true, DecomposeMatMulGlu, kDecomposition, 0, -1, -1)

// (w, x, b): w · x + b
LLMP_FUSED(kMatMulAdd, "mul_mat_add", 0, 3, 3, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeMatMulAdd, kDecomposition, 0, -1, -1)
// (w, gate, up[, b]): GluParams: w · glu(gate, up) [+ b], the GLU of two
// separate sources (not swapped) whose only reader is the product, and a
// sole same-shape add after it (XM4: the GLU folds into the product's input
// preparation, the add into its epilogue).
LLMP_FUSED(kGluMatMul, "glu_mul_mat", sizeof(GluParams), 3, 4, InferFused, ValidateFlag1Reserved2,
           kFixed, kWhole, true, DecomposeGluMatMul, kDecomposition, 0, -1, -1)
// (a [n, U, T], b [n, E], ids I32 [U, T]): a + b[:, ids] (GGML's
// ggml_add_id): each routed slot's row plus its expert's bias, the gathered
// bias never materialized.
LLMP_FUSED(kAddId, "add_id", 0, 3, 3, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeAddId, kDecomposition, 0, -1, -1)
// (q [D, R, H, owners], mask [C, >= R, 1, owners], k0, ..., v0, ...):
// OwnerAttnParams: joined requests' rows, each owner's R rows attending to
// its own cache [D, C_o, Hk, 1] (C_o <= C): owner o's queries q[:, :, :,
// o] and its mask mask[:C_o, :R, 0, o] (the first C_o cells and R rows
// of its own matrix, so each owner keeps its mask's row padding);
// [Dv, H, R, owners], owner o's attention at o. One to four owners.
// With its attention's sinks (F4a) a last source, sinks [H] F32, every
// owner's (the layer's one weight).
// Its cohort and offset (amended 2026-10-09) place the node among a
// step's joined owners when they run as several nodes of up to four
// (GGML's four-root carriers): the cohort is every joined owner, the
// offset the node's first one there. Like a product's accumulation, they
// are hashed choices that do not change the definition (an
// implementation partitions its grid by them); 0 and 0 is a lone node.
LLMP_FUSED(kOwnerAttention, "owner_attention", sizeof(OwnerAttnParams), 4, 11, InferFused,
           ValidateAttention, kFixed, kWhole, true, DecomposeOwnerAttention, kDecomposition, 0, -1,
           -1)
// A batch key, never a node (the builder and verifier refuse one, and it
// has no decomposition): consecutive independent kCacheStore nodes that
// one implementation runs as one launch (planner/pattern.h
// grouped_stores). A capability of it describes one member store
// (cache, src, idx) and declares its batch bound (execution/registry.h
// Capability::batch). Its first form, a node of two or three stores,
// held none of GGML's groups (two to sixteen) and was dropped
// (2026-10-09).
LLMP_FUSED(kGroupedStores, "grouped_stores", 0, 0, 0, InferBatchKey, ValidateNone, kFixed, kWhole,
           false, NoDecomposition, kNone, 0, -1, -1)
// (gate [n, U, T], up [n, U, T], ids [U, T], s_gate [E], s_up [E]):
// GluParams: glu(gate · s_gate[ids], up · s_up[ids]).
LLMP_FUSED(kMoeGlu, "moe_glu", sizeof(GluParams), 5, 5, InferFused, ValidateFlag1Reserved2, kFixed,
           kWhole, true, DecomposeMoeGlu, kDecomposition, 0, -1, -1)
// (down [n, U, T], ids, weights [U, T], shared [n, T], shared_gate? [1, T],
// s_down? [E]): expert_reduce(down, weights, ids, s_down) + shared ·
// sigmoid(shared_gate), or + shared where the shared expert has no gate
// (DeepSeek V4's).
LLMP_FUSED(kMoeCombine, "moe_combine", 0, 4, 6, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeMoeCombine, kDecomposition, 0, -1, -1)
// (x [W, hc, T], w [W · hc]): NormParams: each stream's rms_norm (over W,
// Qwen3.8's llmp.hc.norm), then as [W · hc, T], · w. DeepSeek V4's flat
// norm over all W · hc is kHcNormPost's second output, or rms_norm of the
// reshape.
LLMP_FUSED(kHcNorm, "hc_norm", sizeof(NormParams), 2, 2, InferFused, ValidateNone, kFixed, kWhole,
           true, DecomposeHcNorm, kDecomposition, 0, -1, -1)
// (y, x, post, comb?): HcNormPostParams: two outputs, hc_post's p and
// rms_norm(p as [W · hc, T]).
LLMP_FUSED(kHcNormPost, "hc_norm_post", sizeof(HcNormPostParams), 3, 4, InferFused, ValidateNone,
           kFixed, kWhole, true, DecomposeHcNormPost, kDecomposition, 0, -1, -1)
// (w0, w1, ..., x): an output per product wi · x, up to four; the
// weights first, as kMatMulGlu's and kMatMulAdd's.
LLMP_FUSED(kPreparedProducts, "prepared_products", sizeof(ProductParams), 2, 5, InferFused,
           ValidateNone, kFixed, kWhole, true, DecomposePreparedProducts, kDecomposition, 0, -1, -1)
// (w0, w1, ..., w_{M-1}, x): 2..8 BF16/F16 sibling products wi · x sharing one
// F32 input x, lowered into a single vector-product launch (Track 2CH).
LLMP_FUSED(kBf16SiblingProducts, "bf16_sibling_products", sizeof(ProductParams), 3, 9, InferFused,
           ValidateNone, kFixed, kWhole, true, DecomposePreparedProducts, kDecomposition, 0, -1, -1)
// (w0, w1, ..., w_{M-1}, x): 2..5 MXFP8 sibling products wi · x sharing one
// F32 input x, lowered into a single vector-product launch (Track 2DF).
LLMP_FUSED(kMxfp8SiblingProducts, "mxfp8_sibling_products", sizeof(ProductParams), 3, 6, InferFused,
           ValidateNone, kFixed, kWhole, true, DecomposePreparedProducts, kDecomposition, 0, -1, -1)

// (x, w, z): NormGateParams: rms_norm(x) · w · sigmoid(z) or SiLU(z)
LLMP_FUSED(kNormGate, "norm_gate", sizeof(NormGateParams), 3, 3, InferFused, ValidateNone, kFixed,
           kWhole, true, DecomposeNormGate, kDecomposition, 0, -1, -1)
// (x [D, H, T], dt_b [D|1, H, T|1], a_in [1|D, H, T|1]): KdaDecayGateParams:
// out_scale * sigmoid((x + dt_b) * (a_scale * a_in)), dense F32 [D, H, T].
LLMP_FUSED(kKdaDecayGate, "kda_decay_gate", sizeof(KdaDecayGateParams), 3, 3, InferFused,
           ValidateNone, kFixed, kWhole, true, DecomposeKdaDecayGate, kDecomposition, 0, -1, -1)

// (x [2W, 2H, Co], shortcut [W, H, Ci]): DupUpParams: x plus Qwen-Image's
// DupUp3D of the shortcut at its last kept frame (kernels/ggml/ops_ext.h
// DupUpAddF32): output channel o's sub-pixel (b, d) reads input channel
// (((o · ft + ft - 1) · 2 + b) · 2 + d) / (Co · ft · 4 / Ci).
LLMP_FUSED(kDupUpAdd, "dup_up_add", sizeof(DupUpParams), 2, 2, InferFused, ValidateNone, kFixed,
           kWhole, true, DecomposeDupUpAdd, kDecomposition, 0, -1, -1)
// (q [D, T, H], k [D, T, H], v [D, T, H], rel [D, R, H]): RelativeWindowAttnParams:
// local causal relative-position self-attention over window keys c in [max(0, p + 1 - window), p],
// score = softcap * tanh((q[p] . (k[c] + rel[window - (p - c)])) / softcap),
// softmax over visible keys, output [D, T, H].
LLMP_FUSED(kRelativeWindowAttention, "relative_window_attn", sizeof(RelativeWindowAttnParams), 4, 4,
           InferFused, ValidateNone, kFixed, kWhole, true, DecomposeRelativeWindowAttention,
           kDecomposition, 0, -1, -1)
// (x [W, hc, T], norm [W · hc], inject? [W · hc, hc], out? [W, T],
// logits? [hc, T]): HcNormPostParams: the streams s = x, or with out and
// logits x combined with the last block's output first (kHcCombine); the
// normed streams xn = kHcNorm(s, norm), and with inject the next combine's
// logits inject · xn (from xn in F32). Outputs: xn, then the logits (with
// inject), then s (with out).
LLMP_FUSED(kHcPrep, "hc_prep", sizeof(HcNormPostParams), 2, 5, InferFused, ValidateNone, kFixed,
           kWhole, true, DecomposeHcPrep, kDecomposition, 0, -1, -1)
// (x): ScaledUnaryParams: fn(x · scale).
LLMP_FUSED(kScaledUnary, "scaled_unary", sizeof(ScaledUnaryParams), 1, 1, InferFused,
           ValidateScaledUnary, kFixed, kWhole, true, DecomposeScaledUnary, kDecomposition, 0, -1,
           -1)
// (xn [W · hc, T], gate [W · hc, T]) or (x [W, hc, T], norm [W · hc],
// gate [W · hc, T]): HcFoldParams: (1 / hc) Σ_k xn_k · sigmoid(gate_k)
// over the streams in order (kHcPre's gated fold of xn as [W, hc, T], or
// of kHcNorm(x, norm, eps)), [W, T]; with `prepared` also the result
// prepared into MXFP8 rows (kPrepare's), with `rounded` also rounded to
// BF16, in that order after it.
LLMP_FUSED(kHcFold, "hc_fold", sizeof(HcFoldParams), 2, 3, InferFused, ValidateHcFold, kFixed,
           kWhole, true, DecomposeHcFold, kDecomposition, 0, -1, -1)
// (w_up [K, W · hc], lob [K, T], xn [W · hc, T]): HcFoldParams (prepared == false):
// MatMul(w_up, lob) fused into 4-stream HcFold(xn, gate), returning F32 [W, T]
// or BF16 [W, T] when `rounded` is true (W13B).
LLMP_FUSED(kMatMulHcFold, "mul_mat_hc_fold", sizeof(HcFoldParams), 3, 3, InferFused, ValidateHcFold,
           kFixed, kWhole, true, DecomposeMatMulHcFold, kDecomposition, 0, -1, -1)
// (x [W, hc, T], out [W, T], logits [hc, T]): HcParams: x + out ·
// 2 · sigmoid(logits / hc) on each stream (hc.combine's).
LLMP_FUSED(kHcCombine, "hc_combine", sizeof(HcParams), 3, 3, InferFused, ValidateHcCombine, kFixed,
           kWhole, true, DecomposeHcCombine, kDecomposition, 0, -1, -1)
// (residual [W, hc, T], key_raw [W · hc, T], value [W, T], norm_key [W · hc],
// norm_query [W · hc], norm_conv [W · hc], conv_w [K, W · hc], idx [1],
// hist_0 .. hist_{O-1} [hist · W · hc, 1]): PleMixParams: PLE grouped norms,
// signed-sqrt sigmoid gate, causal depthwise conv (taps K, dilation dil) +
// SiLU, residual add, and in-place history updates for each owner.
LLMP_FUSED(kPleMix, "ple_mix", sizeof(PleMixParams), 9, 12, InferFused, ValidatePleMix, kFixed,
           kWhole, true, DecomposePleMix, kDecomposition, 0xF00, -1, -1)
// (rows [C, T], history [(K - 1) · C], w [K, C]): GdnConvParams: the
// causal depthwise convolution of the rows after the history (tap j of
// channel c at c · (K - 1) + j) and SiLU, [C, T]; its first qk_channels
// channels, heads of `head`, L2-normed as rms_norm(x, eps) · scale.
LLMP_FUSED(kGdnConv, "gdn_conv", sizeof(GdnConvParams), 3, 3, InferFused, ValidateGdnConv, kFixed,
           kWhole, true, DecomposeGdnConv, kDecomposition, 0, -1, -1)
// (rows [C, T], history? [(K - 1) · C]): GdnHistoryParams: the
// convolution's next history, [taps · C, 1]: the last `taps` of the
// history (when given) followed by the rows, each channel's taps
// together.
LLMP_FUSED(kGdnHistory, "gdn_history", sizeof(GdnHistoryParams), 1, 2, InferFused, ValidateNone,
           kFixed, kWhole, true, DecomposeGdnHistory, kDecomposition, 0, -1, -1)
// (q, k, v, g, beta, state [S], idx? [1]): GdnStepParams: kGatedDeltaNet
// over state viewed as [Sk, Sv, H, 1]: its attention, and with `write`
// the new state stored over state at idx (an output that is a view of
// state).
LLMP_FUSED(kGdnStep, "gdn_step", sizeof(GdnStepParams), 6, 7, InferFused, ValidateGdnStep, kFixed,
           kWhole, true, DecomposeGdnStep, kDecomposition, 0, -1, 5)
// (alpha [H, T], beta [H, T], dt_bias [H], a [H]): two outputs, the
// decay's log softplus(alpha + dt_bias) · a and sigmoid(beta), each [1,
// H, T, 1].
LLMP_FUSED(kGdnGates, "gdn_gates", 0, 4, 4, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeGdnGates, kDecomposition, 0, -1, -1)
// (x [K, T], alpha_w [K, H], beta_w [K, H], dt_bias [H], a [H]): the alpha
// and beta products of x, then kGdnGates over them (GDNP3): the decay's log
// and sigmoid(beta), each [1, H, T, 1].
LLMP_FUSED(kGdnGateProducts, "gdn_gate_products", 0, 5, 5, InferFused, ValidateNone, kFixed, kWhole,
           true, DecomposeGdnGateProducts, kDecomposition, 0, -1, -1)
// (rows [C, O · n], w [K, C], idx [1], hist_0 .. hist_{O-1} [(K - 1) · C]):
// GdnOwnersConvParams: an owner cohort's convolutions, owner o's rows the
// columns o · n .. o · n + n - 1: [C, O · n], each owner's columns its
// kGdnConv(rows, hist_o, w); and each history written in place with its
// owner's next history (kGdnHistory's, stored at idx as the per-owner
// chain's cache store). At most kGdnOwnersMax owners.
LLMP_FUSED(kGdnOwnersConv, "gdn_owners_conv", sizeof(GdnOwnersConvParams), 2, 11, InferFused,
           ValidateGdnOwnersConv, kFixed, kWhole, true, DecomposeGdnOwnersConv, kDecomposition,
           0x7F8, -1, -1)
// (conv [C, O · n], g [1, H, O · n], beta [1, H, O · n], idx [1], state_0 ..
// state_{O-1} [S]): GdnOwnersStepParams: an owner cohort's recurrences over
// kGdnOwnersConv's output (q at channel 0, k at k_heads · head, v at 2 ·
// k_heads · head): [head, H, O · n, 1], owner o's rows at o · n, each its
// kGdnStep (write) over state_o, every state written in place.
LLMP_FUSED(kGdnOwnersStep, "gdn_owners_step", sizeof(GdnOwnersStepParams), 3, 11, InferFused,
           ValidateGdnOwnersStep, kFixed, kWhole, true, DecomposeGdnOwnersStep, kDecomposition,
           0x7F0, -1, -1)
// (rows [C, T], history [(K - 1) · C], w [K, C], g [1, H, T, 1], beta [1,
// H, T, 1], state [d, d, H, 1]): GdnChunkParams: kGdnConv(rows, history, w)
// and kGatedDeltaNet over its q (channels 0 ..), k (k_heads · head ..) and v
// (2 · k_heads · head .., H heads of `head`), key head h / (H / k_heads) or h
// % k_heads read by value head h: its two outputs, the attention [d, H, T,
// 1] and the new state [d, d, H, 1]. Gated (GdnChunkParams::gate; z [d, H,
// T, 1] and the norm weight [d] after the state): the attention's place
// holds kNormGate(attention, weight, z).
LLMP_FUSED(kGdnChunk, "gdn_chunk", sizeof(GdnChunkParams), 6, 8, InferFused, ValidateGdnChunk,
           kFixed, kWhole, true, DecomposeGdnChunk, kDecomposition, 0, -1, -1)
// (attn [d · H, T], q [2 · d · H, T]): HeadGateParams: attn times
// sigmoid of each head's gate (q's second d of each head's 2 · d).
LLMP_FUSED(kHeadGate, "head_gate", sizeof(HeadGateParams), 2, 2, InferFused, ValidateNone, kFixed,
           kWhole, true, DecomposeHeadGate, kDecomposition, 0, -1, -1)
// (raw [D, C], blocks [D, N], w [D], block_pos [4 · B], cells [B],
// positions? [4 · T]): BlockPoolParams: the block keys of the first B
// blocks of `ratio` raw rows, each their mean, rms_norm · w, rotated at
// its block's position and rounded to BF16, stored in blocks at cells:
// a view of blocks. An implementation may write only the blocks the
// step's positions complete (the others hold what earlier steps stored):
// a block's key never changes once its rows are written.
LLMP_FUSED(kMeanPoolNormRopeStore, "mean_pool_norm_rope_store", sizeof(BlockPoolParams), 5, 6,
           InferFused, ValidatePoolRope, kFixed, kWhole, true, DecomposeMeanPoolNormRopeStore,
           kDecomposition, 0, 1, -1)
// (q [d, H, T], k [d, C, Hk], v [d, C, Hk], qi [Di, Hi, T], blocks [Di,
// B], causal [C, T] F32, seen [B, T] F32, mask [C, >= T], positions? [4 ·
// T]): BlockSparseAttnParams: block-sparse selection and attention:
// each block's score Σ_h relu(bf16(qi_h) · block), plus 1e9 where `seen`
// hides the block's last position, spread over its `ratio` cells, plus
// `causal`; the `width` best cells kept; attention of q over k and v
// under `mask` and -inf but at the kept cells. [d · H, T].
LLMP_FUSED(kBlockSparseAttention, "block_sparse_attention", sizeof(BlockSparseAttnParams), 8, 9,
           InferFused, ValidateAttention, kFixed, kWhole, true, DecomposeBlockSparseAttention,
           kDecomposition, 0, -1, -1)
// (logits [E, T], x [W, T], gate [W]): RouteParams: kRoute's ids and
// weights, and the shared expert's gate logit Σ x · gate [1, T].
LLMP_FUSED(kMoeRouter, "moe_router", sizeof(RouteParams), 3, 3, InferFused, ValidateFlag1Reserved2,
           kFixed, kWhole, true, DecomposeMoeRouter, kDecomposition, 0, -1, -1)
// (gate_up [W, 2F, E], down [F, W, E], x [W, T], ids [U, T], weights [U,
// T], shared? [W, T], gate? [1, T], s_gate [E], s_up [E], s_down [E]):
// MoeExpertsParams: the routed experts (gate_up's halves, each by its
// expert's scale, the GLU, down) reduced with s_down and the weights,
// optionally plus shared · sigmoid(gate) (shared alone without a gate):
// kMoeCombine over them. With scale_input, the weights scale each slot's
// input instead (x · w, repeated a slot) and the reduce sums unweighted.
LLMP_FUSED(kMoeExperts, "moe_experts", sizeof(MoeExpertsParams), 5, 10, InferFused,
           ValidateMoeExperts, kFixed, kWhole, true, DecomposeMoeExperts, kDecomposition, 0, -1, -1)
// (gate [W, F, E], up [W, F, E], x [W, T], ids [U, T], gate_bias? [F, E],
// up_bias? [F, E]): MoeExpertsParams: glu(gate[ids] · x + gate_bias[ids],
// up[ids] · x + up_bias[ids]), [F, U, T]. With stacked_gate_up the
// weights are the same [W, 2F, E] tensor. With expert_scales the last
// two operands multiply each expert's products before activation.
LLMP_FUSED(kMatMulIdGlu, "mul_mat_id_glu", sizeof(MoeExpertsParams), 4, 6, InferFused,
           ValidateMatMulIdGlu, kFixed, kWhole, true, DecomposeMatMulIdGlu, kDecomposition, 0, -1,
           -1)
// (w [K, N, E], x [K, B1, T], ids [U, T], bias [N, E]): w[ids] · x +
// bias[ids], [N, U, T].
LLMP_FUSED(kMatMulIdAdd, "mul_mat_id_add", 0, 4, 4, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeMatMulIdAdd, kDecomposition, 0, -1, -1)
// (w [F, W, E], x [F, lanes, T], ids [U, T], weights [U, T], shared? [W, T],
// shared_gate? [1, T]): sum_u weights · (w[ids] · x) [+ shared ·
// sigmoid(shared_gate)], [W, T].
LLMP_FUSED(kMatMulIdCombine, "mul_mat_id_combine", 0, 4, 6, InferFused, ValidateNone, kFixed,
           kWhole, true, DecomposeMatMulIdCombine, kDecomposition, 0, -1, -1)
// (gate [W_pad, F_pad, E], up [W_pad, F_pad, E], down [F_pad, W_pad, E],
// x [W, T], ids [U, T], weights [U, T], scale? [E], gate_bias? [F, E],
// up_bias? [F, E], down_bias? [W, E], y_init? [W, T]): MoeExpertsParams: the
// routed experts with separate gate and up, Σ_u weights · scale[ids] ·
// (down[ids] · glu(gate[ids] · x + gate_bias[ids], up[ids] · x +
// up_bias[ids]) + down_bias[ids]) [+ y_init], [W, T] (components/moe.cc
// EmitExperts' unscaled-product form; W <= W_pad and F <= F_pad allow
// 128-padded trellis weights; when optional y_init is present, output 0
// aliases y_init in place).
LLMP_FUSED(kRoutedExperts, "routed_experts", sizeof(MoeExpertsParams), 6, 11, InferFused,
           ValidateRoutedExperts, kFixed, kWhole, true, DecomposeRoutedExperts, kDecomposition, 0,
           10, -1)
// (state_kv [C, S], state_score [C, S], kv [C, T], score [C, T],
// read_idxs [ratio * B * (overlap ? 2 : 1)] I32): CompressorParams:
// each block's rows from [state | current] softmax pooled per channel.
// Without overlap C = D; with overlap C = 2D, each block takes its
// previous rows' first D channels, then its current rows' second D.
// Overlap's source also has a final zero row with score -inf. The
// indices address this source; [D, 1, B] F32 before norm or rotation.
LLMP_FUSED(kSoftmaxPoolCompress, "softmax_pool_compress", sizeof(CompressorParams), 5, 5,
           InferFused, ValidateCompressor, kFixed, kWhole, true, DecomposeSoftmaxPoolCompress,
           kDecomposition, 0, -1, -1)
// (x [W, hc, T], fn [W * hc, (2 + hc) * hc], scale [3],
// base [(2 + hc) * hc], norm [W]): SinkhornPreParams: the full-carry
// Sinkhorn block mix. Outputs are the folded stream's weighted RMSNorm
// [W, T], post [hc, T], and combination [hc, hc, T], all packed F32.
LLMP_FUSED(kSinkhornHcPre, "sinkhorn_hc_pre", sizeof(SinkhornPreParams), 5, 5, InferFused,
           ValidateNone, kFixed, kWhole, true, DecomposeSinkhornHcPre, kDecomposition, 0, -1, -1)
// (x [W, hc, T], fn [W * hc, (2 + hc) * hc], scale [3],
// base [(2 + hc) * hc], norm [W]): SinkhornPreParams: fused 4-stream Sinkhorn
// Init corridor producing packed normed [W, T], post [hc, T], comb [hc, hc, T].
// Optional sixth input is the preceding pre mix [hc,T]. In this shifted
// form the fourth output is the new pre mix for the next sublayer.
LLMP_FUSED(kSinkhornHcInit, "sinkhorn_hc_init", sizeof(SinkhornPreParams), 5, 6, InferFused,
           ValidateNone, kFixed, kWhole, true, DecomposeSinkhornHcPre, kDecomposition, 0, -1, -1)
// (y [W, T], x [W, hc, T], post_in [hc, T], comb_in [hc, hc, T],
//  fn [W * hc, (2 + hc) * hc], scale [3], base [(2 + hc) * hc], norm [W],
//  y_add? [W, T]):
// SinkhornPreParams: fused HcPost (on y [+ y_add]) + full-carry Sinkhorn block
// mix. Outputs are updated streams [W, hc, T], folded stream's weighted RMSNorm
// [W, T], post [hc, T], and combination [hc, hc, T], all packed F32 (plus
// optional F16 normed).
LLMP_FUSED(kSinkhornHcPostPre, "sinkhorn_hc_post_pre", sizeof(SinkhornPreParams), 8, 9, InferFused,
           ValidateNone, kFixed, kWhole, true, DecomposeSinkhornHcPostPre, kDecomposition, 0, -1,
           -1)
// (q [D, T, H], raw [D, 1, A], compressed [D, 1, B], mask?, sinks?):
// AttnParams, unchanged: Attention(q, permute(concat(raw, compressed, 2)),
// the same K as V, mask, sinks). The formula needs no layout fact;
// only zero-copy implementations require a proven contiguous state span.
LLMP_FUSED(kStateBankAttention, "state_bank_attention", sizeof(AttnParams), 3, 5, InferFused,
           ValidateAttention, kFixed, kWhole, true, DecomposeStateBankAttention, kDecomposition, 0,
           -1, -1)
// (q [D,H,T], k [D,1,C], weights [H,T], visible I32 [T], raw F16 [W,T]):
// RoundedIndexMaskParams. RoundedIndexScore -> VisibleTopK -> SelectedMask,
// with the same visible operand throughout. Neither score nor selected IDs
// escape this formula. It does not fuse generic IndexScore/TopK semantics.
LLMP_FUSED(kRoundedIndexMask, "rounded_index_mask", sizeof(RoundedIndexMaskParams), 5, 5,
           InferFused, ValidateNone, kFixed, kWhole, true, DecomposeRoundedIndexMask,
           kDecomposition, 0, -1, -1)
// (w [K,N,G], x [K,G,T]): ProductParams. Each group uses its own
// matrix on its input rows; packed F32 [N,G,T]. The decomposition
// permutes x to [K,T,G], multiplies, permutes back and makes contiguous.
LLMP_FUSED(kGroupedMatMul, "grouped_mul_mat", sizeof(ProductParams), 2, 2, InferFused,
           ValidateProduct, kFixed, kWhole, true, DecomposeGroupedMatMul, kDecomposition, 0, -1, -1)
// (out_a, heads, positions): RopeParams: inverse tail RoPE and staged
// grouped output-A matrix product.
LLMP_FUSED(kInverseRopeGroupedMatMul, "inverse_rope_grouped_mul_mat", sizeof(RopeParams), 3, 3,
           InferFused, ValidateRope, kFixed, kWhole, true, DecomposeInverseRopeGroupedMatMul,
           kDecomposition, 0, -1, -1)
// (x [W, H, C, N], gamma [C]): SpatialNormParams: each pixel's channels
// L2-normed (over C, eps the norm's floor), times scale and gamma, and
// with silu SiLU: the decomposition takes x to channel rows ([C, W, H,
// N]), normalizes and returns to [W, H, C, N].
LLMP_FUSED(kSpatialChannelNorm, "spatial_channel_norm", sizeof(SpatialNormParams), 2, 2, InferFused,
           ValidateSpatialNorm, kFixed, kWhole, true, DecomposeSpatialChannelNorm, kDecomposition,
           0, -1, -1)
// (x [W, H, C, N], weight [C], bias [C]): GroupNormParams: spatial GroupNorm
// over `groups` channel groups (each W * H * (C / groups) elements), per-channel
// affine weight/bias, and optional SiLU.
LLMP_FUSED(kGroupNorm, "group_norm", sizeof(GroupNormParams), 3, 3, InferFused, ValidateGroupNorm,
           kFixed, kWhole, true, DecomposeGroupNorm, kDecomposition, 0, -1, -1)
// (x [D, heads, rows], w [D], pos0 [rows], pos1, pos2): RopeSectionsParams:
// the RMS norm of each head times w (any float encoding, read as F32),
// then `sections` plain rotations, each of its own I32 positions over
// the next dims[i] values of the head (offsets 0, dims[0], dims[0] +
// dims[1]), together the whole head: a multi-axis rotation.
LLMP_FUSED(kRmsNormMulRopeSections, "rms_norm_mul_rope_sections", sizeof(RopeSectionsParams), 3, 5,
           InferFused, ValidateRopeSections, kFixed, kWhole, true, DecomposeRmsNormMulRopeSections,
           kDecomposition, 0, -1, -1)
// (mask F32 [C, R] or [C, R, 1, N]): MaskPackParams: the mask in F16,
// padded with -inf to [cells, rows] (cells >= C, rows >= R), each of its N
// planes (an image batch's, one each image) alike: an attention's mask
// prepared once for every attention of a step that reads it. (An implementation
// may mark a square mask's whole rows, -0 at their first column, for an
// attention whose keys are exactly its columns: kQkAttention's.)
LLMP_FUSED(kAttentionMaskPack, "attention_mask_pack", sizeof(MaskPackParams), 1, 1, InferFused,
           ValidateNone, kFixed, kWhole, true, DecomposeAttentionMaskPack, kDecomposition, 0, -1,
           -1)
// (pos0 [R], pos1, pos2): RopeSectionsParams (normal pairs; eps unused):
// F32 [2, D / 2, R], each pair's cos and sin of the sections' angles
// (kRmsNormMulRopeSections' rotation of (1, 0)): a rotation table.
LLMP_FUSED(kRopeTable, "rope_table", sizeof(RopeSectionsParams), 1, 3, InferFused,
           ValidateRopeSections, kFixed, kWhole, true, DecomposeRopeTable, kDecomposition, 0, -1,
           -1)
// (q [D · H, N · R], wq [D], k [D · Hk, N · R], v [D · Hk, N · R], mask
// [cells, >= R, 1, N], table F32 [2, D / 2, N · R]): QkAttentionParams:
// N images (the mask's planes; one: rows [R]), their rows image after
// image: each image's attention of q's heads, each RMS-normed (eps), times
// wq and rotated by the table (normal pairs), over its own rows of k's and
// v's heads (head h reads h / (H / Hk)) and its mask plane's first R rows
// and columns, scaled: [D · H, N · R], each row's heads in order (the
// channel rows a projection reads).
LLMP_FUSED(kQkAttention, "qk_attention", sizeof(QkAttentionParams), 6, 6, InferFused, ValidateNone,
           kFixed, kWhole, true, DecomposeQkAttention, kDecomposition, 0, -1, -1)
// (x [C, R], s [C]) or (x [C, R], a [C], b [C]): SplitModulateParams:
// LayerNorm(x) · (1 + s), where s is unsplit (2 sources) or row r is a
// where r < split, else b (3 sources). x may be N images' rows [C, R, N],
// each image's rows split alike (an image batch's).
LLMP_FUSED(kLayerNormModulateSplit, "layer_norm_modulate_split", sizeof(SplitModulateParams), 2, 3,
           InferFused, ValidateNone, kFixed, kWhole, true, DecomposeSplitModulate<false>,
           kDecomposition, 0, -1, -1)
// (carry [C, R], branch [C, R], g [C]) or (carry [C, R], branch [C, R],
// a [C], b [C]): SplitModulateParams (eps unused): carry + branch · tanh(g),
// where g is unsplit (3 sources) or row r is a where r < split, else b
// (carry and branch may be N images' rows [C, R, N], split alike).
LLMP_FUSED(kGatedResidualSplit, "gated_residual_split", sizeof(SplitModulateParams), 3, 4,
           InferFused, ValidateSplitModulate, kFixed, kWhole, true, DecomposeSplitModulate<true>,
           kDecomposition, 0, -1, -1)
// (carry [C, R], branch [C, R], g [C], m [C]) or (carry [C, R], branch
// [C, R], ga [C], gb [C], ma [C], mb [C]): SplitModulateParams:
// x = kGatedResidualSplit, then kLayerNormModulateSplit(x) (eps):
// [x, modulated].
LLMP_FUSED(kGatedResidualModulateSplit, "gated_residual_modulate_split",
           sizeof(SplitModulateParams), 4, 6, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeGatedResidualModulateSplit, kDecomposition, 0, -1, -1)
// (c [Sk, H, T, B], b [Sk, H, T, B], x [Sv, H, T, B],
//  g [1 or Sk, H, T, B] or a_head [1, H, 1, 1] when SsmScanParams::mul_a,
//  dt [1, H, T, B], state [Sk, Sv, H, B]): Mamba2 SSD recurrence:
// state = state · exp(gate) + outer(b · dt, x), out = state^T · c: [Sv, H, T, B],
// and the updated state [Sk, Sv, H, B].
LLMP_FUSED(kSsmScan, "ssm_scan", sizeof(SsmScanParams), 6, 6, InferSsmScan, ValidateSsmScan, kFixed,
           kAttention, true, DecomposeSsmScan, kDecomposition, 0, -1, -1)
// (dt_raw [H, T, 1] (strided dim-1 allowed), dt_bias [H]): SsmDtParams:
// clamp(softplus(dt_raw + dt_bias), dt_min, dt_max): [H, T, 1] F32.
LLMP_FUSED(kSsmDt, "ssm_dt", sizeof(SsmDtParams), 2, 2, InferFused, ValidateSsmDt, kFixed, kWhole,
           true, DecomposeSsmDt, kDecomposition, 0, -1, -1)
// (y [D, T], z [D, T] (strided view allowed), norm_w [D]): SsmGateNormParams:
// grouped or ungrouped rms_norm(y · silu(z), eps) · norm_w: [D, T] F32.
LLMP_FUSED(kSsmGateNorm, "ssm_gate_norm", sizeof(SsmGateNormParams), 3, 3, InferFused,
           ValidateSsmGateNorm, kFixed, kWhole, true, DecomposeSsmGateNorm, kDecomposition, 0, -1,
           -1)
// (xbc [C, T] or [C, T, 1] (strided view allowed), history [(K - 1) · C, 1],
// conv_w [K, C], gate [1, H, T, 1] or dt_raw [H, T, 1] (fused_dt),
// dt [1, H, T, 1] or dt_bias [H] (fused_dt), state [Sk, Sv, H, 1],
// d_head [H], conv_bias? [C], a_head? [H] (fused_dt)): SsmChunkParams:
// causal depthwise conv (+ opt bias) + SiLU + (opt fused dt gate) + Mamba2 SSD
// recurrence + skip x · d_head: outputs [Sv, H, T, 1] and updated state
// [Sk, Sv, H, 1].
LLMP_FUSED(kSsmChunk, "ssm_chunk", sizeof(SsmChunkParams), 7, 9, InferFused, ValidateSsmChunk,
           kFixed, kWhole, true, DecomposeSsmChunk, kDecomposition, 0, -1, -1)
// (xbc [C, O · n] or [C, O · n, 1] (strided view allowed), conv_w [K, C],
// idx [1], conv_bias? [C], hist_0 .. hist_{O-1} [(K - 1) · C, 1]):
// SsmOwnersConvParams: per-owner causal depthwise conv (+ opt bias) + SiLU into
// [C, O · n] F32, updating each owner's history in place. At most kSsmOwnersMax.
LLMP_FUSED(kSsmOwnersConv, "ssm_owners_conv", sizeof(SsmOwnersConvParams), 3, 9, InferFused,
           ValidateSsmOwnersConv, kFixed, kWhole, true, DecomposeSsmOwnersConv, kDecomposition,
           0x1F0, -1, -1)
// (conv [C, O · n], gate [1, H, O · n, 1] or dt_raw [H, O · n, 1] (fused_dt),
// dt [1, H, O · n, 1] or dt_bias [H] (fused_dt), d_head [H], idx [1],
// a_head? [H] (fused_dt), state_0 .. state_{O-1} [Sk · Sv · H, 1]):
// SsmOwnersScanParams: per-owner Mamba2 SSD recurrence (+ opt fused dt gate) +
// skip x · d_head over kSsmOwnersConv's output into [Sv, H, O · n, 1] F32,
// updating each owner's state in place.
LLMP_FUSED(kSsmOwnersScan, "ssm_owners_scan", sizeof(SsmOwnersScanParams), 5, 11, InferFused,
           ValidateSsmOwnersScan, kFixed, kWhole, true, DecomposeSsmOwnersScan, kDecomposition,
           0x7C0, -1, -1)
// (xp [4H, T, B], w_hh [H, 4H], h0? [H, B], c0? [H, B]): LstmParams: one
// direction of PyTorch's nn.LSTM (gates i, f, g, o in that order of xp's
// and w_hh's 4H rows; xp is the input product W_ih · x plus both biases,
// an ordinary product before it). Per step t (from T - 1 down with
// `reverse`): z = xp[:, t] + w_hh · h, c = sigmoid(z_f) · c + sigmoid(z_i) ·
// tanh(z_g), h = sigmoid(z_o) · tanh(c), from h0 and c0 (zero when absent);
// the output is every step's h at its own t, [H, T, B]. A bidirectional
// layer is two nodes concatenated on axis 0.
LLMP_FUSED(kLstm, "lstm", sizeof(LstmParams), 2, 4, InferFused, ValidateLstm, kFixed, kWhole, true,
           DecomposeLstm, kDecomposition, 0, -1, -1)
// (x [T, 1, C, N], gb [2C, 1]): InstanceNormAffineParams: per-channel instance
// norm over axis 0 with packed (gamma, beta) affine modulation:
// (gamma_bias + gamma[c]) * ((x - mean) / sqrt(var + eps)) + beta[c].
LLMP_FUSED(kInstanceNormAffine, "instance_norm_affine", sizeof(InstanceNormAffineParams), 2, 2,
           InferFused, ValidateInstanceNormAffine, kFixed, kWhole, true,
           DecomposeInstanceNormAffine, kDecomposition, 0, -1, -1)
// (x [W, H, C, N], alpha [1, 1, C, 1]): linear-alpha Snake1D activation:
// x + (sin(alpha * x)^2) / alpha.
LLMP_FUSED(kSnakeAlpha, "snake_alpha", 0, 2, 2, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeSnakeAlpha, kDecomposition, 0, -1, -1)
// (x [W, H, C, N], alpha [1, 1, C, 1], beta [1, 1, C, 1]): log-space SnakeBeta activation:
// x + (sin(exp(alpha) * x)^2) / (exp(beta) + 1e-9).
LLMP_FUSED(kSnakeBeta, "snake_beta", 0, 3, 3, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeSnakeBeta, kDecomposition, 0, -1, -1)
// (v [inner, outer], g [1, outer]): PyTorch weight_norm(dim=0):
// out[i, o] = v[i, o] * (g[0, o] / sqrt(sum_j v[j, o]^2)).
LLMP_FUSED(kWeightNorm, "weight_norm", 0, 2, 2, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeWeightNorm, kDecomposition, 0, -1, -1)
// (entries [W, N, R], queries [W, Q], partial? [W, R]): BlockMixParams: each
// entry's unweighted RMS norm u_i (eps), softmax over i of q · u_i / sqrt(W),
// and Σ_i p_i u_i (including optional appended partial): [W, Q, R] F32.
LLMP_FUSED(kBlockMix, "block_mix", sizeof(BlockMixParams), 2, 3, InferFused, ValidateBlockMix,
           kFixed, kWhole, true, DecomposeBlockMix, kDecomposition, 0, -1, -1)
// (q [D, R, H], k [D, C, Hk], v [Dv, C, Hk], mask [C, >= R], rel_arg? [E|Dr, H, R],
// q_pos? [R], cell_pos? [C], row_sinks? [H, R], rel_proj? [Dr, E]): BiasedAttnParams:
// F32 [Dv, H, R], softmax(scale * K^T Q + mask + rel_bias; row_sinks) * V.
// When rel_proj is present, rel_arg is rel_states [Dr, H, R] and rel_bias is
// computed on the fly from (rel_states @ rel_proj)[dist]; otherwise rel_arg is
// a pre-materialized rel_table [E, H, R]. At least one of relative bias or
// row_sinks must be valid.
LLMP_FUSED(kBiasedAttention, "biased_attention", sizeof(BiasedAttnParams), 4, 9, InferFused,
           ValidateBiasedAttention, kFixed, kWhole, true, DecomposeBiasedAttention, kDecomposition,
           0, -1, -1)
// (q [D, H, O*R], rel_arg? [E|Dr, H, O*R], q_pos? [O*R], row_sinks? [H, O*R],
// rel_proj? [Dr, E], k0..k_{O-1}, v0..v_{O-1}, mask0..mask_{O-1}[, cell_pos0..cell_pos_{O-1}]):
// OwnerBiasedAttnParams: 2..4 equal-row owners of biased segment attention
// joined along axis 1 into F32 [Dv * H, O * R].
LLMP_FUSED(kOwnerBiasedAttention, "owner_biased_attention", sizeof(OwnerBiasedAttnParams), 1, 21,
           InferFused, ValidateOwnerBiasedAttention, kFixed, kWhole, true,
           DecomposeOwnerBiasedAttention, kDecomposition, 0, -1, -1)
// (r [W, S, R], v0 [W, R], ...): WriteSlotsParams: replace `count` (1..7)
// slots of r with [W, R] values in one pass (last write wins): [W, S, R] F32.
LLMP_FUSED(kWriteSlots, "write_slots", sizeof(WriteSlotsParams), 2, 8, InferFused,
           ValidateWriteSlots, kFixed, kWhole, true, DecomposeWriteSlots, kDecomposition, 0, -1, -1)
// (a [W, R], b [W, R]): NormParams: Concat(RmsNorm(a, eps), RmsNorm(b, eps), 0): [2*W, R] F32.
LLMP_FUSED(kDualRmsNormConcat, "dual_rms_norm_concat", sizeof(NormParams), 2, 2, InferFused,
           ValidateDualRmsNormConcat, kFixed, kWhole, true, DecomposeDualRmsNormConcat,
           kDecomposition, 0, -1, -1)
// (x [W, R], m [W, R], f [W, R], g [W, R]): (x - tanh(f) * x) + tanh(g) * m: [W, R] F32.
LLMP_FUSED(kTanhGateMix, "tanh_gate_mix", 0, 4, 4, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeTanhGateMix, kDecomposition, 0, -1, -1)
// (x [W, R], m [W, R], down [K, R], forget [K, W], gain [K, W]):
// (x - tanh(forget @ down) * x) + tanh(gain @ down) * m: [W, R] F32.
LLMP_FUSED(kDualGateProjTanhMix, "dual_gate_proj_tanh_mix", 0, 5, 5, InferFused, ValidateNone,
           kFixed, kWhole, true, DecomposeDualGateProjTanhMix, kDecomposition, 0, -1, -1)
// (x [D, ...]): L2ClipParams: x / max(1, (|x| + eps) / threshold) along axis 0: same shape F32.
LLMP_FUSED(kL2Clip, "l2_clip", sizeof(L2ClipParams), 1, 1, InferFused, ValidateL2Clip, kFixed,
           kWhole, true, DecomposeL2Clip, kDecomposition, 0, -1, -1)
// (q [D, H, R], pos [R]): Llama4QueryScaleParams: q[d,h,r] *= 1 +
// beta*log1p(floor(pos[r]/orig_ctx)).
LLMP_FUSED(kLlama4QueryScale, "llama4_query_scale", sizeof(Llama4QueryScaleParams), 2, 2,
           InferLlama4QueryScale, ValidateLlama4QueryScale, kFixed, kWhole, false, NoDecomposition,
           kDirect, 0, -1, -1)
// (x): squared ReLU, max(x, 0)^2: same shape F32.
LLMP_FUSED(kRelu2, "relu2", 0, 1, 1, InferFused, ValidateNone, kFixed, kWhole, true, DecomposeRelu2,
           kDecomposition, 0, -1, -1)
// (w [K, N], x [K, R]): MatMul(w, x) followed by squared ReLU, max(y, 0)^2: F32 [N, R].
LLMP_FUSED(kMatMulRelu2, "mul_mat_relu2", 0, 2, 2, InferFused, ValidateNone, kFixed, kWhole, true,
           DecomposeMatMulRelu2, kDecomposition, 0, -1, -1)
// (x): ClampedRelu2Params: tanh-clamped squared ReLU max(0, BF16(c * tanh(x / c)))^2 (c > 0) or
// max(0, x)^2 (c == 0): same shape F32.
LLMP_FUSED(kClampedRelu2, "clamped_relu2", sizeof(ClampedRelu2Params), 1, 1, InferFused,
           ValidateClampedRelu2, kFixed, kWhole, true, DecomposeClampedRelu2, kDecomposition, 0, -1,
           -1)
// (residual [W, S, R], read_logit [S], norm_w [W], sc_logit? [S], sc_norm_w? [W]):
// WideReadNormParams: wide residual read + RMSNorm, returning [W, R] F32 (dual == 0) or
// (stream [W, R], carry [W, R]) F32 (dual == 1).
LLMP_FUSED(kWideReadNorm, "wide_read_norm", sizeof(WideReadNormParams), 3, 5, InferFused,
           ValidateWideReadNorm, kFixed, kWhole, true, DecomposeWideReadNorm, kDecomposition, 0, -1,
           -1)
// (residual [W, S, R], block_out [W, R], write_logit [S], retention_logit [S]): WideWriteParams:
// multi-stream wide residual update R'[s] = BF16(rho_s * R[s] + w_s * u): [W, S, R] F32.
LLMP_FUSED(kWideWrite, "wide_write", sizeof(WideWriteParams), 4, 4, InferFused, ValidateWideWrite,
           kFixed, kWhole, true, DecomposeWideWrite, kDecomposition, 0, -1, -1)
// (x [C, O * n], taps [K, C], idx [1], coeffs? [K, H, O * n], addend? [C, O * n], hist_0 ..
// hist_{O-1} [(K - 1) * C, 1]): ShortConvParams: causal depthwise convolution with optional
// dynamic per-head taps, residual add, scale, optional post-scale addend, and in-place history
// updates for 1..6 equal-row owners: [C, O * n] F32.
LLMP_FUSED(kShortConv, "short_conv", sizeof(ShortConvParams), 3, 11, InferFused, ValidateShortConv,
           kFixed, kWhole, true, DecomposeShortConv, kDecomposition, 0x7E0, -1, -1)
// (bcx [3 * C, O * n], taps [K, C], idx [1], hist_0 .. hist_{O-1} [(K - 1) * C, 1]):
// GatedShortConvParams: LFM2 gated causal depthwise short convolution (B, C_gate, x = split(bcx);
// bx = B * x; y = C_gate * causal_conv1d(bx, taps)). When save_bx == 0, updates histories in place
// and produces [C, O * n] F32; when save_bx == 1, leaves histories read-only and produces
// (y [C, O * n], bx [C, O * n]) F32.
LLMP_FUSED(kGatedShortConv, "gated_short_conv", sizeof(GatedShortConvParams), 4, 9, InferFused,
           ValidateGatedShortConv, kFixed, kWhole, true, DecomposeGatedShortConv, kDecomposition,
           0x1F8, -1, -1)
// (v [W, R], d [2 * taps * (W/group), R], base [W, taps, 2]): DynamicConvParams:
// grouped causal convolution within uniform segments of seg_rows rows: [W, R] F32.
LLMP_FUSED(kDynamicConv, "dynamic_conv", sizeof(DynamicConvParams), 3, 3, InferFused,
           ValidateDynamicConv, kFixed, kWhole, true, DecomposeDynamicConv, kDecomposition, 0, -1,
           -1)

// Explicit block32 I16 activation representation. Prepare stores one 72-byte,
// 8-aligned record per block: float d, uint32 zero padding, int32 hi[8], lo[8].
// d == -1 means raw-F32 fallback; d == +0 and zero codes means a zero block.
// Otherwise d=maxabs/32512 and reconstruction is d*(256*hi+lo), signed bytes.
// Payload shape [72*(K/32), rows], U8 dense, never a generic U8 quantization.
LLMP_FUSED(kPrepareI16, "prepare_i16", 0, 1, 1, InferPrepareI16, ValidateNone, kFixed, kWhole,
           false, NoDecomposition, kNone, 0, -1, -1)
// (Q8_0 weight, raw F32 input, prepared payload). Raw input remains a read
// dependency for fallback. ProductParams must seal block32_i16_f32 arithmetic.
LLMP_FUSED(kPreparedI16Product, "prepared_i16_product", sizeof(ProductParams), 3, 3,
           InferPreparedI16Product, ValidateNone, kFixed, kWhole, false, NoDecomposition, kNone, 0,
           -1, -1)
// (Q8_0 gate weight, Q8_0 up weight, raw F32 input, prepared payload):
// fused block32_i16_f32 gate+up+GLU (exact MultiDot reduction order + Glu).
LLMP_FUSED(kPreparedI16ProductGlu, "prepared_i16_product_glu", sizeof(GluParams), 4, 4,
           InferPreparedI16ProductGlu, ValidateNone, kFixed, kWhole, false, NoDecomposition, kNone,
           0, -1, -1)
// Block-FP8 activation rows (XM1): x F32 dense [K, rows] (K a multiple of
// 128, one batch) quantized per row and 128-value group to E4M3 with an F32
// scale, as a checkpoint declaring FP8 inputs defines it: payload U8 dense
// [ir::Fp8PreparedBytes(K, rows)], the codes [K, rows] then, from the next
// 256-byte boundary, the scales [K / 128, rows]. Shared by every block-FP8
// product of x (the products' own quantization, done once).
LLMP_FUSED(kPrepareFp8Rows, "prepare_fp8_rows", 0, 1, 1, InferPrepareFp8Rows, ValidateNone, kFixed,
           kWhole, false, NoDecomposition, kNone, 0, -1, -1)
// (block-FP8 weight declaring FP8 inputs, raw F32 x, prepare_fp8_rows(x)):
// ProductParams; the product of the weight and x's prepared rows, the same
// value as the MatMul's quantizing implementation. x stays a source (its
// shape and the payload's dependency).
LLMP_FUSED(kPreparedFp8Product, "prepared_fp8_product", sizeof(ProductParams), 3, 3,
           InferPreparedFp8Product, ValidateNone, kFixed, kWhole, false, NoDecomposition, kNone, 0,
           -1, -1)
// Declared-W4A4 NVFP4 activation rows (NV4P): x F32 dense [K, rows] (K a
// multiple of 64, one batch) quantized per row to NVFP4 as a checkpoint
// declaring FP4 inputs runs it (a row scale max |x| / (6 · 448), an E4M3
// scale a 16 values): payload U8 dense [ir::Fp4PreparedBytes(K, rows)], the
// E2M1 codes [K / 2, rows], then from the next 256-byte boundary the scales
// in CUTLASS's scale atoms of the rows padded to 128, then from the next
// 256-byte boundary each padded row's F32 scale. Shared by every
// declared-W4A4 product of x (the products' own quantization, done once).
LLMP_FUSED(kPrepareFp4Rows, "prepare_fp4_rows", 0, 1, 1, InferPrepareFp4Rows, ValidateNone, kFixed,
           kWhole, false, NoDecomposition, kNone, 0, -1, -1)
// (declared-W4A4 NVFP4 weight, raw F32 x, prepare_fp4_rows(x)):
// ProductParams; the product of the weight and x's prepared rows, the same
// value as the MatMul's quantizing implementation. x stays a source.
LLMP_FUSED(kPreparedFp4Product, "prepared_fp4_product", sizeof(ProductParams), 3, 3,
           InferPreparedFp4Product, ValidateNone, kFixed, kWhole, false, NoDecomposition, kNone, 0,
           -1, -1)
// Block-32 INT8 activation rows for Q1_0 / PQ2_0 decode (kPrepareQ8Rows):
// Q8PrepareParams selects the chunk packing layout (Q1 bit-transposed vs PQ2
// stride-4); x F32 dense [K, rows] (K a multiple of 32, rows 1..16, one batch)
// quantized into U8 dense [ir::Q8PreparedBytes(K, rows)], shared by sibling
// Q1_0 or PQ2_0 products.
LLMP_FUSED(kPrepareQ8Rows, "prepare_q8_rows", sizeof(Q8PrepareParams), 1, 1, InferPrepareQ8Rows,
           ValidateQ8Prepare, kFixed, kWhole, false, NoDecomposition, kNone, 0, -1, -1)
// (Q1_0 or PQ2_0 weight, raw F32 x, prepare_q8_rows(x)): ProductParams; the
// vector_q8 product over x's shared prepared rows (bit-identical to kVectorQ8).
LLMP_FUSED(kPreparedQ8Product, "prepared_q8_product", sizeof(ProductParams), 3, 3,
           InferPreparedQ8Product, ValidateNone, kFixed, kWhole, false, NoDecomposition, kNone, 0,
           -1, -1)
// (x F32 dense [K, rows], w F32 dense [K]): NormPrepareParams: rms_norm(x, eps)
// * w quantized per row and 128-value group to block-FP8 prepared rows
// (payload U8 dense [Fp8PreparedBytes(K, rows)]). When emit_norm is set, a
// second output records the normed rows [K, rows] (BF16 if norm_bf16, else F32).
LLMP_FUSED(kRmsNormPrepareFp8, "rms_norm_prepare_fp8", sizeof(NormPrepareParams), 2, 4,
           InferRmsNormPrepareFp8, ValidateNormPrepare, kFixed, kWhole, false, NoDecomposition,
           kNone, 0, -1, -1)
// (x F32 dense [K, rows], w F32 dense [K]): NormPrepareParams: rms_norm(x, eps)
// * w quantized per row to NVFP4 prepared rows (payload U8 dense
// [Fp4PreparedBytes(K, rows)]). When emit_norm is set, a second output records
// the normed rows [K, rows] (BF16 if norm_bf16, else F32).
LLMP_FUSED(kRmsNormPrepareFp4, "rms_norm_prepare_fp4", sizeof(NormPrepareParams), 2, 2,
           InferRmsNormPrepareFp4, ValidateNormPrepare, kFixed, kWhole, false, NoDecomposition,
           kNone, 0, -1, -1)
// (q F32 dense [Kd, H, R], k F32 dense [Kd, Hkv, R], v F32 dense [Vd, Hkv, R],
// bounds I32 dense [2, R]): StatelessAttnParams: packed variable-length
// stateless self-attention over per-row [start, end) sequence bounds: F32 [Vd, H, R].
LLMP_FUSED(kStatelessAttention, "stateless_attention", sizeof(StatelessAttnParams), 4, 4,
           InferStatelessAttention, ValidateStatelessAttention, kFixed, kWhole, false,
           NoDecomposition, kDirect, 0, -1, -1)
// (kva F32 [kv_a_width, R], kv_a_norm F32 [kv_lora_rank], positions I32 [R],
// cache_0 F16 [kd, C0], store_0 I64/I32 [R0], ..., cache_{O-1}, store_{O-1}):
// MlaKvPrepParams: fused MLA latent RMSNorm * gamma + optional RoPE written
// directly into 1..4 owners' F16 latent KV caches. Writes caches at slots
// 3, 5, 7, 9 (mask 0x2A8); returns a 1-element F32 dummy joined output.
LLMP_FUSED(kMlaKvPrep, "mla_kv_prep", sizeof(MlaKvPrepParams), 5, 11, InferFused, ValidateMlaKvPrep,
           kFixed, kWhole, true, DecomposeMlaKvPrep, kDecomposition, 0x2A8, -1, -1)
// (best I32 [top_groups, R], gmask F16 [read_groups|1, R], cm_rows F16 [read|1, R],
// tail_ids? I32 [ratio - 1, R]): IndexerSparseMaskParams: expands group-level TopK
// selections + group mask + optional tail token IDs + causal mask into F16 [read, R].
LLMP_FUSED(kIndexerSparseMask, "indexer_sparse_mask", sizeof(IndexerSparseMaskParams), 3, 4,
           InferFused, ValidateIndexerSparseMask, kFixed, kWhole, true, DecomposeIndexerSparseMask,
           kDecomposition, 0, -1, -1)
// (positions I32 [R], history_0 [taps * C], qkv_0 [C, max_rows], ...,
// history_{O-1}, qkv_{O-1}): GdnOwnersCommitHistParams: multi-owner GDN commit
// history update with runtime per-owner keep count. Writes histories at slots
// 1, 3, 5, 7, 9 (mask 0x2AA); returns a 1-element F32 dummy joined output.
LLMP_FUSED(kGdnOwnersCommitHist, "gdn_owners_commit_hist", sizeof(GdnOwnersCommitHistParams), 3, 11,
           InferGdnOwnersCommitHist, ValidateGdnOwnersCommitHist, kFixed, kWhole, false,
           NoDecomposition, kNone, 0x2AA, -1, -1)
// (positions I32 [R], state_0 [S], conv_0 [C, max_rows], gate_0 [H, max_rows],
// beta_0 [H, max_rows], ..., state_{O-1}, conv_{O-1}, gate_{O-1}, beta_{O-1}):
// GdnOwnersCommitStepParams: multi-owner GDN commit recurrent state update with
// runtime per-owner keep count. Writes states at slots 1, 5, 9, 13 (mask 0x2222);
// returns a 1-element F32 dummy joined output.
LLMP_FUSED(kGdnOwnersCommitStep, "gdn_owners_commit_step", sizeof(GdnOwnersCommitStepParams), 5, 17,
           InferGdnOwnersCommitStep, ValidateGdnOwnersCommitStep, kFixed, kWhole, false,
           NoDecomposition, kNone, 0x2222, -1, -1)
// DSA UE8M0 fp8_ds KV store: (kv_cache I8 [cell_bytes, C], k F32 [D, R],
// v F32 [D, R], cells I64 [R]) -> 1-element F32 dummy (writes slot 0, mask 1).
LLMP_FUSED(kDsaKvStoreFp8Ds, "dsa_kv_store_fp8_ds", sizeof(DsaKvStoreParams), 4, 4,
           InferDsaKvStoreFp8Ds, ValidateDsaKvStoreFp8Ds, kFixed, kWhole, false, NoDecomposition,
           kNone, 1, -1, -1)
// DSA UE8M0 FP8 indexer K store: (idx_cache I8 [idim+4, C], idx_k F32 [idim, R],
// cells I64 [R]) -> 1-element F32 dummy (writes slot 0, mask 1).
LLMP_FUSED(kDsaIndexerStoreFp8, "dsa_indexer_store_fp8", sizeof(DsaIndexerStoreParams), 3, 3,
           InferDsaIndexerStoreFp8, ValidateDsaIndexerStoreFp8, kFixed, kWhole, false,
           NoDecomposition, kNone, 1, -1, -1)
// DSA FP8 lightning indexer + deterministic radix top-K:
// (idx_q F32 [idim, ih, R], idx_w F32 [ih, R], idx_cache I8 [idim+4, C],
// positions I32 [R]) -> I32 [top_k, R].
LLMP_FUSED(kDsaIndexerSelectFp8, "dsa_indexer_select_fp8", sizeof(DsaIndexerSelectParams), 4, 4,
           InferDsaIndexerSelectFp8, ValidateDsaIndexerSelectFp8, kFixed, kWhole, false,
           NoDecomposition, kNone, 0, -1, -1)
// DSA causal MQA over packed fp8_ds KV cache:
// (q F32 [D, H, R], kv_cache I8 [cell_bytes, C], positions I32 [R],
// selected_indices? I32 [top_k, R]) -> F32 [D, H, R].
LLMP_FUSED(kDsaSparseMqaFp8Ds, "dsa_sparse_mqa_fp8_ds", sizeof(DsaSparseMqaParams), 3, 4,
           InferDsaSparseMqaFp8Ds, ValidateDsaSparseMqaFp8Ds, kFixed, kWhole, false,
           NoDecomposition, kNone, 0, -1, -1)
// Fused strictly-FP32 rectangular Householder-N GDP recurrence:
// (conv_in F32 [ch, R], gate F32 [1, hv, R], beta F32 [1, hv*hh, R],
// state F32 [dk, dv, hv]) -> F32 [dv*hv*R + dk*dv*hv] (attn_out | next_state).
LLMP_FUSED(kGdpRecurrenceF32, "gdp_recurrence_f32", sizeof(GdpRecurrenceParams), 4, 4,
           InferGdpRecurrenceF32, ValidateGdpRecurrenceF32, kFixed, kWhole, false, NoDecomposition,
           kDirect, 0, -1, -1)
