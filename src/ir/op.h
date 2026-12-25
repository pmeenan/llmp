// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The graph IR's op set, version 1 (D-107;
// docs/engine-components.md#the-graph-ir): the operations a model's step is
// built from, the fused kinds patterns rewrite subgraphs into, and the
// parameters a node carries. Changing the op set is a reviewed change, like an
// artifact schema: it bumps kOpSetVersion once the version has been released.
//
// An operation's semantics are its op, its parameters and its operands'
// formats; an implementation (execution/registry.h) declares which of
// those it computes. Every fused kind and every composite op has a
// primitive decomposition (ir/decompose.h), so a graph without its pattern
// is still correct (portability.md's primitive-fallback rule). Parameter
// structs are trivially copyable, fit a node's parameter bytes and have no
// implicit padding (their reserved bytes stay zero), so a node's parameter
// bytes are canonical (ir/graph.h's digest hashes them as they are).
//
// Shapes are GGML's order, ne[0] innermost: a row of ne[0] values, ne[1]
// rows, ne[2] · ne[3] matrices. Unless an op says otherwise, a source may
// be any readable format (a quantized operand is read through its
// decoder), a result is F32 and may be recorded in another dense float
// encoding (the value rounded once), and arithmetic is defined in exact
// real arithmetic rounded to the result (kernels/reference/exec.h computes
// in F32 values with wider sums). Where GGML has the op, its semantics are
// GGML's at the locked pin (ggml.c's shape rules, ggml-cuda's kernels);
// llmpalooza's own definitions cite their source. "b broadcasts over a"
// means a.ne[d] % b.ne[d] == 0 and a's index i reads b's i % b.ne[d].
//
// Sources are listed in position order; '?' marks an optional one (an
// absent TensorId at its position). Integer sources (ids, positions,
// indices) are I32 unless stated; an index outside its table is an error.
//
// Structure (no arithmetic):
//   kInput, kWeight, kState  a leaf: no sources; the tensor is bound from
//       outside (an input or constant each step, a weight, a state tensor).
//   kBitCast (a): reinterpret F32 as I32 or vice versa without copying.
//   kView     (a): a view of a's bytes with its own shape, byte strides and
//       offset (the output's TensorDesc): GGML's ggml_view_*.
//   kReshape  (a): a contiguous a, viewed with another shape of the same
//       element count.
//   kPermute  (a): PermuteParams: a view, source axis i at output axis axes[i]
//       (ggml_permute).
//   kCont     (a): a's values in logical order, contiguous, in a's
//       encoding and with any shape of the same element count (ggml_cont_4d).
//   kConcat   (a, b): ConcatParams: along dim, other dims equal, one encoding.
//   kRepeat   (a): a tiled to the output's shape, a multiple of a's.
//   kConvert  (a): a dense tensor into another dense encoding (a cast), or
//       a GGML block tensor decoded into F16.
//   kGetRows  (a [n, R, A2, A3], ids [N, A2, A3]): [n, N, A2, A3], row
//       ids[i, j, k] of matrix (j, k) (ggml_get_rows); I32 when a is I32.
// Products (ProductParams):
//   kMatMul   (a [K, N, A2, A3], b [K, M, B2, B3]): [N, M, B2, B3],
//       out[n, m] = Σ_k a[k, n] · b[k, m]; a broadcasts over b in dims 2 and
//       3 (B2 % A2 == 0: b's matrix i reads a's i / (B2 / A2), ggml_mul_mat).
//   kMatMulId (as [K, N, E], b [K, B1, T], ids [U, T]): [N, U, T], out[:, u,
//       t] = as[ids[u, t]] · b[:, u % B1, t] (ggml_mul_mat_id).
//       On expert shards, id -1 marks a foreign expert. Write zeros for
//       that slot without reading an expert. Other IDs must be in [0, E).
//   A product's accumulation and hint (and attention's, AttnParams) do not
//   change its definition: they are the choices production makes per node
//   (GGML's ggml_prec_set_acc and ggml_mul_mat_set_hint), hashed so that a
//   lowering reproduces them node for node. Accumulate::kF32 requires an
//   implementation to sum in F32 or wider (GGML_PREC_F32); kDefault lets it
//   choose (GGML's F16 tensor-core sums where it takes them). Hint
//   kHadamard says a is a square Hadamard matrix (GGML_HINT_SRC0_IS_HADAMARD,
//   llama.cpp's llama_mul_mat_hadamard), which a backend may apply as a
//   fast transform. kernels/reference/exec.h ignores both.
//   kPrepare  (a): a in the output's encoding, quantized row by row (the
//       encoder's rounding): a product's input form.
//   kExpertSort (ids [U, T]): ExpertSortParams: outputs I32 [U · T], the
//       (token, slot) pairs t · U + u in expert order, token order within an
//       expert; and I32 [E + 1], each expert's first position, then U · T.
// Attention and masks:
//   kAttention (q [D, Nq, H, B], k [D, Nk, Hk, B], v [Dv, Nk, Hk, B],
//       mask? [Nk, >= Nq, M2, M3], sinks? [H]): AttnParams: [Dv, H, Nq, B]
//       (ggml_flash_attn_ext): head h reads KV head h / (H / Hk); a score is
//       q · k · scale, with softcap c: c · tanh(score / c); plus slope · mask
//       (slope 1, or ALiBi's for max_bias); softmax over cells, a sink's
//       exp(sink[h]) joining the denominator. A row that sees no cell and
//       has no sink is zero (GGML's kernels divide 0 by 0 there: a port's
//       comparison skips such rows or the port guards them). AttnParams'
//       accumulate is a product's (above); n_kv_max promises that no mask
//       row leaves more than that many cells finite, so an implementation
//       may gather them sparsely (ggml_flash_attn_ext_set_n_kv_max; a row
//       past the bound is undefined), and sparse_any lets it take that
//       gather at any cache length (llmp_ops.h SetFlashAttnSparseAny). The
//       reference executor ignores all three.
//   kMaskBuild (q_pos [R], cell_pos [C]): MaskParams: F16 or F32 [C, >= R],
//       0 where a query sees a cell, else -inf. A cell holding position c >=
//       0 is seen by a query at p when c <= p (kCausal), and p - c < window
//       (kWindow), or c < (p / block + 1) · block (kBlock: its own block's
//       later positions too). kAhead (amended 2026-10-10, slice G4a): c > p
//       (a later row of the step's own: no cell holds a position past the
//       step's last row) or, with a window, p - c < window (none: every
//       earlier cell): a block drafter's rows, which see one another and
//       the committed positions within their window (DSpark's, llama.cpp's
//       non-causal is_masked_swa). Rows past R and cells below 0 are -inf.
//       With a third source q_end (I32 [R], kCausal and kWindow only; slice
//       I3), a query at p sees c <= q_end[r] instead of c <= p, the window
//       still p - c < window (or p's chunk): the rows of an injected span
//       (an image's) see one another, as llama.cpp's non-causal ubatch with
//       its sliding window on positions does (LLAMA_NON_CAUSAL_TYPE_ALL).
//       kBidirectional (slice EMB): cell >= 0 and (window == 0 or
//       |p - c| < window): a bidirectional encoder's rows see every position
//       within their symmetric window (or every position when window == 0).
//       kDecision (q_tags I32 [2, R], cell_tags I32 [2, C]): structured
//       decision attention via 1D (owner_id, q_id) pairs; query row r sees
//       KV cell c iff (owner_r >= 0) && (owner_r == owner_c) &&
//       (q_r == -2 || q_c < 0 || q_r == q_c). Unused/padding cells use
//       owner_id = -1; state_sees_no_questions state rows use (b, -1);
//       state_sees_all_questions state rows use (b, -2); question q rows use
//       (b, q >= 0); state_sees_own_question read (b, q) uses
//       (unique_read_id(b, q), -2).
//   kRelativeBias (table F32 [E, H, R], q_pos I32 [R], cell_pos I32 [C]):
//       F32 [C, R, H] (added 2026-11-21, slice INK-3): out[c, r, h] =
//       table[q_pos[r] - cell_pos[c], h, r] where cell_pos[c] >= 0 and 0 <=
//       q_pos[r] - cell_pos[c] < E, else +0: learned relative-position
//       logits by query and distance (Inkling 2's Inkling2RelativePositionBias,
//       transformers PR #51050), laid out as explicit attention scores
//       [C, R, H] so a mask [C, R, 1] (kMaskBuild's rows viewed to R)
//       broadcasts over it. An exact bit copy, no arithmetic.
//   kCacheStore (cache [n, C, A2, A3], src [n, R, A2, A3], idx [R, I1, I2],
//       I32 or I64): the output is a view of cache with src's rows stored
//       at rows idx[r, j % I1, k % I2] of matrix (j, k), in cache's encoding
//       (ggml_set_rows).
//   Both index scores use RoundedIndexScoreParams. The FP4 mode quantizes
//   Q/K in groups of 32, rounds head weights and final scores to BF16,
//   and preserves masked -Inf. The following describes the default mode.
//   kIndexScore (q [D, H, T, S], k [D, 1, C, S], w [H, T, 1, S], mask? [C,
//       T, 1, M3]): [C, T, 1, S] = Σ_h w[h, t] · max(q_h · k_c, 0) + mask
//       (ggml_lightning_indexer, DeepSeek V4's lightning indexer).
//   kRoundedIndexScore (q F32 [D,H,T], k F16 [D,1,C], w F32 [H,T],
//       counts I32 [T]): RoundedIndexScoreParams, exact F32 [C,T]. Round q
//       to F16, then sum head weights times ReLU(dot(q_head,k_cell));
//       ReLU maps a NaN dot to +0. Clamp count to [0,C]; cells outside its
//       prefix are literal -Inf. Products/reductions follow the ordinary
//       F32-or-wider numerical convention, not one universal native bit
//       sequence. The independent scalar uses wider sums. The primitive
//       fallback's F32->F16->F32 cast preserves query rounding, with F32
//       intermediates; a differently selected numerical implementation can
//       change scores and near-cutoff selected sets (D-053).
//   kPrefixOverwrite (values F32 [C,T], counts I32 [T]): PrefixOverwriteParams,
//       exact F32 [C,T]. Bit-copy cells below clamp(count,0,C); write the
//       literal fill_bits representation elsewhere. No arithmetic; every
//       F32 bit pattern, including signaling NaNs and signed zero, is valid.
//   kPool     (x [C, R · N, A2, A3], scores? like x): PoolParams: [C, N, A2,
//       A3], each run of R = ratio rows pooled: kMean their sum / R
//       (block keys, llmp.qsa.pool), kSoftmax their sum
//       weighted by softmax(scores) over the run per channel (DeepSeek V4's
//       CSA/HCA compressor, deepseek4.cpp's build_*_compressed_kv; a run of
//       -inf scores pools to 0).
// Norms and rotations (NormParams; over each row of ne[0] unless stated):
//   kRmsNorm   x / sqrt(mean(x²) + eps).
//   kL2Norm    x / max(sqrt(Σ x²), eps).
//   kLayerNorm (x - mean) / sqrt(mean((x - mean)²) + eps).
//   kChannelNorm x / max(sqrt(Σ x²), eps) over ne[1] for each (i0, i2, i3):
//       a pixel's channels (F.normalize; Qwen-Image's VAE).
//   kRope (x [D, H, T, B], pos, freq? [>= dims / 2]): RopeParams: x's shape
//       (ggml_rope_ext, _multi and _ext_back, with ggml_rope_set_offset):
//       channels [offset, offset + dims) rotate, the others pass through.
//       offset is even; freq has one factor a pair (dims for kVision).
//       pos is I32 [T] (kMulti, kInterleavedMulti: [4 · T], a section's
//       positions after another's), or with `table` F32 [2, dims / 2, T]
//       (cos, sin per pair: a precomputed rotation).
//       The angle of pair i (its exponent e: i, or a vision section's own
//       index) is formed in F32 as GGML's CUDA kernel forms it (rope.cu,
//       rope_yarn), each step rounded to F32: s = (float) base^((float)
//       (-2 / dims)) (the host's powf(base, -2.0f / dims)), f = (float)
//       s^e, t = (float) p · f, then t / freq[i], then x = scale · t;
//       with YaRN (ext_factor != 0) r = (1 - clamp((i - lo) / max(
//       0.001, hi - lo), 0, 1)) · ext_factor over ggml_rope_yarn_corr_dims'
//       float lo and hi (with yarn_unrounded, the same lo and hi before
//       its floor and ceil: max(0, lo), min(dims - 1, hi), as HF's
//       truncate = false), x = x · (1 - r) + t · r and the magnitude m =
//       attn_factor · (1 + 0.1 · logf(1 / scale)), else m = attn_factor.
//       The rotation is then exact: cos(x) · m and sin(x) · m (negated sin
//       when inverse) over the F32 x. At long context the F32 angle is the
//       definition: its rounding (about 0.03 radians at position 2^20) is
//       production's, not an error. GGML's own units build with
//       -use_fast_math, so the device's powf (s^e), its FMA contraction of
//       the YaRN mix and its sinf/cosf are approximations of these steps; a
//       port's comparison allows for those, not for another formation.
// Elementwise (b broadcasts over a; the result has a's shape):
//   kAdd, kSub, kMul, kDiv (a, b).
//   kSelect (condition I32, yes, no): exact byte copy from yes where the
//       condition is nonzero, otherwise no. Condition and no broadcast over
//       yes; branches have the same dense scalar encoding. The output has
//       yes's shape/encoding. No arithmetic, conversion or inspection of the
//       unselected value; NaN payloads, signed zero and integers retain bits.
//   kScale (x): ScaleParams: x · scale + bias.
//   kUnary (x): UnaryParams.       kClamp (x): ClampParams (NaN stays NaN;
//       GGML's fminf/fmaxf give a bound, as kSwiGluClamp's do).
//   kFill  (): FillParams: the output's shape, every value one value.
//   kGlu   (gate, up?): GluParams: act(gate) · up; with no up, gate's rows
//       hold gate then up as halves (up first when swapped). kSwiGluClamp:
//       silu(min(gate, limit)) · clamp(up, -limit, limit) (ggml_swiglu_clamp).
//       kSwiGluOai: x · sigmoid(kSwiGluOaiAlpha · x) · (clamp(up, -limit,
//       limit) + 1) with x = min(gate, limit) (gpt-oss's, ggml_swiglu_oai).
//   kSoftcap (x): SoftcapParams: cap · tanh(x / cap).
// Reductions and selection (over each row; ties to the lower index; NaN
// below every number):
//   kSumRows  (x): [1, n1, n2, n3].
//   kSoftMax  (x, mask?, sinks? [n2]): SoftMaxParams: softmax(x · scale +
//       slope · mask) (ggml_soft_max_ext), mask broadcasting over x's
//       matrices and reading its first n1 rows; a row of -inf is zero
//       (GGML's soft_max gives NaN, as attention's).
//   kArgmax   (x [n, R]): ArgmaxParams: I32 [R], the highest value's
//       index. kIgnore: NaN ignored, a row of NaN gives 0 (llmp.argmax's
//       native flavor, draft and verify heads); kFirstColumn: std::
//       max_element's, a NaN in column 0 gives 0 and a later NaN never
//       replaces a number (the host-greedy flavor every greedy head uses).
//   kArgsort  (x): ArgsortParams: I32 of x's shape, a stable sort's order.
//   kTopK     (x): TopKParams: I32 [k, n1, n2, n3], the k highest, highest
//       first. GGML's top_k returns them in no particular order and its
//       argsort is not stable: compare a port's selection by the multiset of
//       selected values (ties at the k-th value, ReLU's zeros, padded -inf
//       cells, a QSA block's shared score, pick either index).
//   kVisibleTopK (scores F32 [C,T], counts I32 [T]): TopKParams, I32
//       [k,T]. Clamp count to [0,C]; rank that prefix by descending numeric
//       value (NaN below every number), ties including signed zero and NaNs
//       by lower cell. Return the chosen IDs in ascending cell order, then
//       -1 to k. Every F32 bit pattern is supported; k may exceed C.
//   kSelectedMask (raw F16 [window,T], ids I32 [k,T]): SelectedMaskParams,
//       F16 [raw_cells + cells,T]. Copy raw half bits exactly, fill all
//       remaining cells with -Inf, set compressed IDs in [0,cells) to +0.
//       Duplicate IDs are idempotent; all other integers are ignored.
// Routing:
//   kRoute (logits [E, T], bias? [E], table? [U, V], tokens? [T]):
//       RouteParams: outputs ids I32 [U, T] and weights F32 [U, T].
//       Probabilities p: softmax (kSoftmaxTopK), sigmoid (kSigmoidTopK),
//       sqrt(softplus) (kSqrtSoftplusBias, kHash). The U highest p + bias
//       (bias optional for kSigmoidTopK, required for kSqrtSoftplusBias),
//       highest first; kHash's ids are table[:, tokens[t]], or without
//       tokens the table itself, [U, T]: each row's ids looked up already
//       (a token-hash side input's; amended 2026-10-10, slice G4a). Weights are
//       p[ids], with normalize divided by max(Σ, 2^-14) (llama.cpp's
//       build_moe_ffn), then times scale. scale is the factor itself and
//       above zero: a checkpoint's "unset" 0 (llama.cpp's
//       expert_weights_scale, which DeepSeek V4's production graph reads as
//       1) is written 1 here, and the verifier refuses 0.
//   kExpertReduce (x [n, U, T], w [U, T], ids? [U, T], scale? [E] or
//       [1, U, T]): [n, T] = Σ_u (x[:, u, t] · s[u, t]) · w[u, t], in slot
//       order, where s is scale[ids[u, t]] for a scale per expert (which
//       needs the ids), scale[0, u, t] for one already gathered per slot
//       (llama.cpp's get_rows of the experts' scales; the ids then only
//       name each slot's expert, as expert parallelism reads them), else 1.
// Recurrences and convolutions:
//   kSsmConv (sx [K - 1 + T, C, S], c [K, C]): [C, T, S], out[ch, t, s] =
//       Σ_j sx[t + j, ch, s] · c[j, ch] (ggml_ssm_conv).
//   kGatedDeltaNet (q [Sk, Hk, T, Bq], k like q, v [Sv, H, T, B], g [1 or
//       Sk, H, T, B], beta [1, H, T, B], state [Sk, Sv, H, B]): outputs the
//       attention [Sv, H, T, B] and the final state [Sk, Sv, H, B]
//       (ggml_gated_delta_net with one snapshot, gated_delta_net.cu). Head
//       h reads q and k head h % Hk of sequence b / (B / Bq). Per token,
//       with S[i][c] = state[i, c, h, b] and d = exp(g) (one value, or one
//       per i): S ← d ⊙ S, then S[i][c] += k[i] · beta · (v[c] - Σ_i S[i][c]
//       · k[i]), and the attention is Σ_i S[i][c] · q[i] / sqrt(Sk).
//   kConv2d (kernel [KW, KH, IC, OC], x [W, H, IC, N], bias? [OC]):
//       Conv2dParams: [W', H', OC, N] (ggml_conv_2d_direct, plus the bias).
//   kUpsample (x [W, H, C, N]): UpsampleParams: nearest, [f · W, f · H, C, N].
//   Media's 1-D convolutions (I1, 2026-11-03; PyTorch's definitions,
//   torch.nn.functional.conv1d and conv_transpose1d, in GGML's order: time
//   innermost, PyTorch's [N, C, T] reversed; g = groups):
//   kConv1d (kernel [K, IC / g, OC], x [T, IC, N], bias? [OC]): Conv1dParams:
//       [T', OC, N], T' = (T + 2p - d · (K - 1) - 1) / s + 1 (floor), out[t,
//       o, n] = bias[o] + Σ_{c, k} kernel[k, c, o] · x[t · s + k · d - p, o /
//       (OC / g) · (IC / g) + c, n], zero outside [0, T). A composite: its
//       decomposition is one product per tap over strided time rows.
//   kConvTranspose1d (kernel [K, OC / g, IC], x [T, IC, N], bias? [OC]):
//       ConvTranspose1dParams: [T', OC, N], T' = (T - 1) · s - 2p + d · (K -
//       1) + output_padding + 1; out[t, o, n] = bias[o] + Σ x[j, i, n] ·
//       kernel[k, o % (OC / g), i] over the group's inputs i and the (j, k)
//       with j · s + k · d - p = t. output_padding < max(s, d), as PyTorch's.
//       A composite: per-tap products, zero-inserted and shifted, summed.
//   kPad (x): PadParams: x's shape plus lo[d] + hi[d] on each axis.
//       kConstant: `value` outside x (F.pad constant, ggml_pad_ext for 0);
//       kReflect: out[i] = x[r(i - lo)], r(j) = -j below 0 and 2 (n - 1) - j
//       past n - 1, lo and hi below n (F.pad reflect, ggml_pad_reflect_1d on
//       axis 0). A composite: concatenations of fills and one-wide views.
// Hyper-connections (HcParams; hc = streams):
//   kHcPre (x [W, hc, T], w): [W, T]. kWeights: w [hc, T], Σ_h x[:, h] · w[h]
//       (ggml_dsv4_hc_pre; scale stays 1); kGated: w [W, hc, T], scale ·
//       Σ_h x[:, h] · sigmoid(w[:, h]) (ggml_dsv4_hc_pre_gated; Qwen3.8's
//       fold, whose x is kHcNorm's output as [W, hc, T] and scale 1 / hc).
//   kHcPost (y [W, T], x [W, hc, T], post [hc, T], comb? [hc, hc, T]): [W,
//       hc, T], out[:, d] = y · post[d] + Σ_s x[:, s] · comb[d, s]
//       (ggml_dsv4_hc_post); without comb, + x[:, d] (Qwen3.8's combine).
//   kHcMix (mixes [(2 + hc) · hc, T], scale [>= 3], base [(2 + hc) · hc]):
//       kSinkhorn: [hc, hc, T], mixes' last hc² (times scale[2], plus base)
//       softmaxed over destinations, plus eps, then normalized over sources
//       and destinations alternately, iterations times
//       (ggml_dsv4_hc_comb); kSigmoid: [hc, 2, T], pre = sigmoid(m · scale[0]
//       + base) + eps and post = 2 · sigmoid(m · scale[1] + base) of the
//       first and second hc (deepseek4.cpp's build_hc_pre).
// Sampling and collectives:
//   kSample (logits [V, R], keys? I64 [3, R]): SampleParams: I32 [R],
//       execution/sampling.h's Greedy, or Sample keyed by (seed, stream,
//       position) per row. The kRows kind takes each row's parameters and
//       key instead (I32 [kSampleRowWords, R], sampling.h's PackSampleRow;
//       the SampleParams' sampling fields unused) and gives each row's
//       record (I32 [kSampleRecordWords, R], sampling.h's SampleRecord):
//       one pass a row for the token, its logprob and the logsumexp (T6a).
//   kAllReduce (x): the sum over the device group, in member order.
//   kAllGather (x): the members' x concatenated along dim, in member order.
//   kAllToAll (x): x split along dim into one part per member; member r
//       gets part r of every member, concatenated in member order.
//   kSend (x): no output; x to peer.  kRecv (): the output from peer.
// Fused kinds: kFused with FusedKind, sources and parameters per kind
// (ir/decompose.h lists each one's decomposition, which is its meaning).

#ifndef LLMP_IR_OP_H_
#define LLMP_IR_OP_H_

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace llmp::ir {

inline constexpr std::uint32_t kOpSetVersion = 1;
// Opaque block32 signed16 preparation payload; schema in op_traits.inc.
inline constexpr std::uint64_t kI16PreparedBlockBytes = 72;
// Block-FP8 prepared rows (kPrepareFp8Rows; schema in op_traits.inc): the
// rows' E4M3 codes, rows · K bytes, then from the next 256-byte boundary
// their F32 scales, K / kFp8PreparedGroup · rows of them. 0 when K is not
// a multiple of the group (or the size would overflow).
inline constexpr std::uint64_t kFp8PreparedGroup = 128;
constexpr std::uint64_t Fp8PreparedScalesOffset(std::uint64_t k, std::uint64_t rows) {
  return ((rows * k) + 255) / 256 * 256;
}
constexpr std::uint64_t Fp8PreparedBytes(std::uint64_t k, std::uint64_t rows) {
  if (k == 0 || rows == 0 || k % kFp8PreparedGroup != 0 || k >= (1ULL << 30) ||
      rows >= (1ULL << 31))
    return 0;
  return Fp8PreparedScalesOffset(k, rows) + ((k / kFp8PreparedGroup) * rows * 4);
}
// Declared-W4A4 NVFP4 prepared rows (kPrepareFp4Rows; schema in
// op_traits.inc): the rows' E2M1 codes, rows · K / 2 bytes; from the next
// 256-byte boundary their E4M3 scales (one per 16 values) in CUTLASS's
// scale atoms of the rows padded to 128, PaddedRows · K / 16 bytes; from
// the next 256-byte boundary each padded row's F32 scale. 0 when K is not
// a multiple of 64 (an atom's columns) or past 2^20, or rows past 2^31.
inline constexpr std::uint64_t kFp4PreparedKMultiple = 64;
constexpr std::uint64_t Fp4PreparedPaddedRows(std::uint64_t rows) {
  return (rows + 127) / 128 * 128;
}
constexpr std::uint64_t Fp4PreparedScalesOffset(std::uint64_t k, std::uint64_t rows) {
  return ((rows * (k / 2)) + 255) / 256 * 256;
}
constexpr std::uint64_t Fp4PreparedRowScalesOffset(std::uint64_t k, std::uint64_t rows) {
  return Fp4PreparedScalesOffset(k, rows) +
         (((Fp4PreparedPaddedRows(rows) * (k / 16)) + 255) / 256 * 256);
}
constexpr std::uint64_t Fp4PreparedBytes(std::uint64_t k, std::uint64_t rows) {
  if (k == 0 || rows == 0 || k % kFp4PreparedKMultiple != 0 || k > (1ULL << 20) ||
      rows >= (1ULL << 31))
    return 0;
  return Fp4PreparedRowScalesOffset(k, rows) +
         (((Fp4PreparedPaddedRows(rows) * 4) + 255) / 256 * 256);
}
// Block-32 INT8 activation rows for Q1_0 / PQ2_0 vector_q8 (kPrepareQ8Rows):
// qs [Align256(rows * K)], then d8_sum_in [2 * Align256(rows * (K / 32) * 4)].
inline constexpr std::uint64_t kQ8PreparedGroup = 32;
constexpr std::uint64_t Q8PreparedBytes(std::uint64_t k, std::uint64_t rows) {
  if (k == 0 || rows == 0 || k % kQ8PreparedGroup != 0 || k >= (1ULL << 30) || rows > 16) return 0;
  const std::uint64_t qs = ((rows * k) + 255U) / 256U * 256U;
  const std::uint64_t d8 = ((rows * (k / kQ8PreparedGroup) * 4U) + 255U) / 256U * 256U;
  return qs + d8 + d8;
}

// Packing layout of kPrepareQ8Rows's 32-element INT8 chunks.
enum class Q8PrepareLayout : std::uint8_t {
  kQ1BitTransposed = 0,  // Q1_0: {0,8,16,24}, {1,9,17,25}, ..., {7,15,23,31}
  kPq2Stride4 = 1,       // PQ2_0: 4-way stride-4 per 16-element half
};
struct Q8PrepareParams {
  Q8PrepareLayout layout = Q8PrepareLayout::kQ1BitTransposed;
};
static_assert(sizeof(Q8PrepareParams) == 1);

enum class Op : std::uint16_t {
#define LLMP_PRIMITIVE(op, ...) op,
#define LLMP_FUSED(kind, ...)
#include "ir/op_traits.inc"
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
};

// Each fused kind's sources (in order), outputs and parameters; its
// decomposition (ir/decompose.h) is its meaning.
enum class FusedKind : std::uint16_t {
#define LLMP_PRIMITIVE(op, ...)
#define LLMP_FUSED(kind, ...) kind,
#include "ir/op_traits.inc"
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
};
// A leaf: a node that computes nothing and holds a tensor bound from
// outside the step (an input or plan constant, a weight, a state).
constexpr bool IsLeaf(Op op) { return op == Op::kInput || op == Op::kWeight || op == Op::kState; }
// Counts are generated too: no separate enum or last-kind edit for a new op.
inline constexpr std::size_t kOpCount = [] {
  std::size_t n = 0;
#define LLMP_PRIMITIVE(...) ++n;
#define LLMP_FUSED(...)
#include "ir/op_traits.inc"
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
  return n;
}();
inline constexpr std::size_t kFusedKindCount = [] {
  std::size_t n = 0;
#define LLMP_PRIMITIVE(...)
#define LLMP_FUSED(...) ++n;
#include "ir/op_traits.inc"
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
  return n;
}();
inline constexpr FusedKind kLastFusedKind = static_cast<FusedKind>(kFusedKindCount - 1);

struct OpKey {
  Op op = Op::kInput;
  FusedKind fused = FusedKind::kNone;
  auto operator<=>(const OpKey&) const = default;
};

constexpr OpKey Primitive(Op op) { return {.op = op, .fused = FusedKind::kNone}; }
constexpr OpKey Fused(FusedKind kind) { return {.op = Op::kFused, .fused = kind}; }

std::string_view OpName(Op op);
std::string_view FusedKindName(FusedKind kind);
// "mul_mat", or "fused.rms_norm_mul".
std::string OpKeyName(OpKey key);

// ---------------------------------------------------------------- parameters

// The largest parameter block: BlockPoolParams (8 + RopeParams).
inline constexpr std::size_t kMaxParamBytes = 80;

// Shared by both index scores. FP4 rounds both operands in groups of 32
// and returns BF16 logits widened exactly into the F32 selection interface.
enum class QueryRounding : std::uint8_t { kF16, kFp4 };
struct RoundedIndexScoreParams {
  QueryRounding query = QueryRounding::kF16;
  std::array<std::uint8_t, 3> reserved{};
};
struct PrefixOverwriteParams {
  std::uint32_t fill_bits = 0;
};
static_assert(sizeof(RoundedIndexScoreParams) == 4);
static_assert(sizeof(PrefixOverwriteParams) == 4);

struct NormParams {
  float eps = 0.0f;
};

// Fused rms_norm_mul + prepare_fp8_rows / prepare_fp4_rows: emit_norm records
// the normed rows as a second output when other readers beside prepared
// products need them (in BF16 when norm_bf16 is set, else F32).
struct NormPrepareParams {
  float eps = 0.0f;
  bool emit_norm = false;
  bool norm_bf16 = false;
  std::array<std::uint8_t, 2> reserved{};
};
static_assert(sizeof(NormPrepareParams) == 8);

// Semantic output activation, preserved by fusion and primitive decomposition.
enum class NormGateFn : std::uint32_t { kSigmoid, kSilu };
struct NormGateParams {
  float eps = 0.0f;
  NormGateFn gate = NormGateFn::kSigmoid;
};
static_assert(sizeof(NormGateParams) == 8);

enum class RopeMode : std::uint8_t {
  kNormal,            // pairs (2i, 2i + 1)
  kNeox,              // pairs (i, i + dims / 2)
  kMulti,             // GGML's MROPE: NEOX pairs, sections' positions in turn
  kVision,            // GGML's VISION: pairs (i, i + dims), two sections
  kInterleavedMulti,  // GGML's IMROPE: NEOX pairs, sections interleaved
  kVideoMulti,        // BailingMM2 video_rope: NEOX pairs, H/W interleaved then T
};
// GGML's rope_ext's parameters, its offset (ggml_rope_set_offset) and its
// inverse (ggml_rope_ext_back).
struct RopeParams {
  RopeMode mode = RopeMode::kNormal;
  bool inverse = false;  // rotate by -theta
  bool table = false;    // pos is an F32 cos/sin table, not positions
  bool llama3 = false;   // Llama 3 smooth frequency scaling
  // YaRN's correction range unrounded (HF's rope_scaling.truncate false,
  // OpenAI's gpt-oss reference): lo and hi as computed, not floored and
  // ceiled as ggml_rope_yarn_corr_dims rounds them. Needs ext_factor > 0.
  bool yarn_unrounded = false;
  std::array<std::uint8_t, 3> reserved{};
  std::uint32_t dims = 0;    // rotated values a head
  std::uint32_t offset = 0;  // the first rotated value (GGML's n_offs)
  std::uint32_t original_context = 0;
  float base = 10000.0f;
  float scale = 1.0f;
  float ext_factor = 0.0f;
  float attn_factor = 1.0f;
  float beta_fast = 32.0f;
  float beta_slow = 1.0f;
  std::array<std::uint32_t, 4> sections{};  // the multi-section modes'
  // UINT32_MAX: rotate every pair. Otherwise rotate the first rotated_dims/2
  // pairs with the full dims denominator and pairing span; other values pass
  // through unchanged (proportional RoPE, including zero active pairs).
  std::uint32_t rotated_dims = UINT32_MAX;
  // Llama4 / Ministral3 query scaling fused into RoPE (Q only):
  // x[d, h, t] *= 1 + beta * log1p(floor(pos[t] / orig_ctx)) for pos[t] >= orig_ctx.
  float llama4_scaling_beta = 0.0f;
  std::uint32_t llama4_scaling_orig_ctx = 0;
};

// Block-wise normalized Sylvester Walsh-Hadamard transform along axis 0:
// block_size is a power of two dividing x.ne[0], scaled by 1 / sqrt(block_size).
// Optional 1D F32 signs [x.ne[0]]: applied before the transform when
// signs_after is false (H(D x), folded weight input), or after when true
// (D H(x), inverse latent lookup).
struct FwhtParams {
  std::uint32_t block_size = 0;
  bool signs_after = false;
  std::array<std::uint8_t, 3> reserved{};
};

enum class MaskKind : std::uint8_t { kCausal, kWindow, kBlock, kAhead, kBidirectional, kDecision };
struct MaskParams {
  MaskKind kind = MaskKind::kCausal;
  // The mask has exactly the segment's rows (an attention that reads masks
  // of the query's rows, as llmp's QSA kernels and GGML's flash attention
  // at the pin do); otherwise its producer may pad them (op.h kMaskBuild).
  bool exact_rows = false;
  bool chunked = false;
  std::array<std::uint8_t, 1> reserved{};
  std::uint32_t window =
      0;  // kWindow, kAhead, kBidirectional: positions seen (0: full for kAhead/kBidirectional)
  std::uint32_t block = 0;  // kBlock: positions a block
};

// A product's accumulation (see the op set's products above).
enum class Accumulate : std::uint8_t {
  kDefault,  // the implementation's choice (GGML_PREC_UNDEFINED)
  kF32,      // F32 or wider (GGML_PREC_F32)
};
enum class ProductHint : std::uint8_t {
  kNone,
  kHadamard,  // a is a square Hadamard matrix (GGML_HINT_SRC0_IS_HADAMARD)
};
// Numerical contract preserved through sharing, CSE and final selection.
// Convert/Prepare still explicitly describes the operand's representation.
enum class ProductArithmetic : std::uint8_t {
  kImplementation,
  kBf16F32,          // BF16 RNE input, F32 accumulation, declared output storage
  kBlock32Q8SumF32,  // Block32 max-abs, FP16 scale/sum, roundf int8,
                     // pad512 zero tail and original vector reduction into F32
  kBlock32I16F32,    // FP32 maxabs/32512, signed16 planes, fixed scalar DP4A reduction
  kTf32F32,          // a float product computed with both multiplicands rounded to TF32
                     // (cuBLAS's CUBLAS_COMPUTE_32F_FAST_TF32), F32 accumulation and output
  kMxfp8F32,         // MXFP8 E4M3 activation quantization (1x32 E8M0 scales), F32 accumulation
                     // and output (D-126 product.selected_mxfp8_input)
};
std::string_view ProductArithmeticName(ProductArithmetic arithmetic);
struct ProductParams {
  Accumulate accumulate = Accumulate::kDefault;
  ProductHint hint = ProductHint::kNone;
  std::array<std::uint8_t, 2> reserved{};
  ProductArithmetic arithmetic = ProductArithmetic::kImplementation;
  std::array<std::uint8_t, 3> arithmetic_reserved{};
};

struct AttnParams {
  float scale = 1.0f;
  float softcap = 0.0f;   // 0: none
  float max_bias = 0.0f;  // ALiBi's; 0: none
  // The cells a row may see, which its mask already enforces (so a mask is
  // required); an implementation may skip the cells the mask hides. 0:
  // the whole cache.
  std::uint32_t window = 0;
  bool sinks = false;  // a learned sink per head (source 4)
  Accumulate accumulate = Accumulate::kDefault;
  bool sparse_any = false;  // the sparse gather at any length (needs n_kv_max)
  bool tf32 = false;        // TF32 Tensor Core MMA operands with F32 softmax/acc (D-126)
  // At most this many finite cells in any mask row (needs the mask); 0: no
  // bound.
  std::uint32_t n_kv_max = 0;
};

enum class UnaryFn : std::uint8_t {
  kSilu,
  // GGML's GELU is the tanh form; the erf form is its GELU_ERF. Named by
  // form so a GGML name never maps to the other one.
  kGeluErf,   // x · Φ(x) (GGML's GELU_ERF)
  kGeluTanh,  // the tanh approximation (GGML's GELU, Gemma's, Qwen-Image's)
  kSigmoid,
  kTanh,
  kRelu,
  kExp,
  kSoftplus,  // log(1 + exp(x))
  kSqrt,
  kSqr,
  kNeg,
  kAbs,
  kSgn,
  kSin,  // sin(x) (GGML's ggml_sin; media's SnakeBeta, sources and phases)
  kCos,  // cos(x) (ggml_cos)
  kLog,  // natural log ln(x) (ggml_log): -inf at 0, NaN below (Inkling 2's
         // log scaling of attention by position)
};
inline constexpr UnaryFn kLastUnaryFn = UnaryFn::kLog;
struct UnaryParams {
  UnaryFn fn = UnaryFn::kSilu;
};

// kGeGluErf is GGML's GEGLU_ERF; kGeGluTanh is GGML's GEGLU (ggml_geglu_split,
// every Gemma FFN). kSigmoidMul (sigmoid(gate) * up) is fused.glu_mul_mat's
// gated output projection (not primitive Op::kGlu). The typed GluParams
// distinguish the arithmetic.
enum class GluKind : std::uint8_t {
  kSwiGlu,
  kGeGluErf,
  kGeGluTanh,
  kSwiGluClamp,
  kSwiGluOai,
  kSwiGluSoftcap,
  kSigmoidMul,
  kRelu2,
};
// kSwiGluOai's sigmoid gain (OpenAI's gpt-oss, ggml_swiglu_oai's alpha).
inline constexpr float kSwiGluOaiAlpha = 1.702f;
struct GluParams {
  GluKind kind = GluKind::kSwiGlu;
  bool swapped = false;  // a single source's halves: up, then gate
  ProductArithmetic arithmetic = ProductArithmetic::kImplementation;
  std::uint8_t reserved = 0;
  float limit = 0.0f;     // kSwiGluClamp's, kSwiGluOai's, and kSwiGluSoftcap's gate cap
  float up_limit = 0.0f;  // kSwiGluSoftcap's up cap
};

struct ScaleParams {
  float scale = 1.0f;
  float bias = 0.0f;
};

struct ClampParams {
  float min = 0.0f;
  float max = 0.0f;
};

struct FillParams {
  float value = 0.0f;
};

struct SoftcapParams {
  float cap = 0.0f;
};

struct SoftMaxParams {
  float scale = 1.0f;
  float max_bias = 0.0f;
};

enum class ArgmaxNan : std::uint8_t { kIgnore, kFirstColumn };
struct ArgmaxParams {
  ArgmaxNan nan = ArgmaxNan::kIgnore;
};

struct ArgsortParams {
  bool descending = false;
};

struct TopKParams {
  std::uint32_t k = 0;
};

struct RoundedIndexMaskParams {
  std::uint32_t top = 0;
  std::uint32_t raw_cells = 0;
  std::uint32_t cells = 0;
};

struct SelectedMaskParams {
  std::uint32_t raw_cells = 0;
  std::uint32_t cells = 0;
};

struct ExpertSortParams {
  std::uint32_t experts = 0;
};

enum class RouteKind : std::uint8_t { kSoftmaxTopK, kSigmoidTopK, kSqrtSoftplusBias, kHash };
struct RouteParams {
  RouteKind kind = RouteKind::kSoftmaxTopK;
  bool normalize = false;       // the selected weights scaled to sum to 1
  std::uint8_t n_group = 0;     // 0 or 1: flat top-k; >1: group-limited top-k (top-2 sum per group)
  std::uint8_t topk_group = 0;  // groups kept when n_group > 1
  std::uint32_t experts = 0;
  std::uint32_t used = 0;
  float scale = 1.0f;  // then multiplied by this
};

enum class HcMixKind : std::uint8_t { kSigmoid, kSinkhorn };
enum class HcFold : std::uint8_t { kWeights, kGated };
struct HcParams {
  HcMixKind mix = HcMixKind::kSigmoid;  // kHcMix's
  HcFold fold = HcFold::kWeights;       // kHcPre's
  std::array<std::uint8_t, 2> reserved{};
  std::uint32_t streams = 0;
  std::uint32_t iterations = 0;   // kSinkhorn's
  float eps = 0.0f;               // kHcMix's
  float scale = 1.0f;             // kHcPre's
  std::uint16_t mix_offset = 0;   // kHcMix's offset in mixes/base (0: auto)
  std::uint16_t scale_index = 0;  // kHcMix's index in scale (0: auto)
};

struct ConcatParams {
  std::uint8_t dim = 0;
};

struct PermuteParams {
  std::array<std::uint8_t, 4> axes{0, 1, 2, 3};
};

struct Conv2dParams {
  std::uint32_t stride = 1;
  std::uint32_t padding = 0;
  std::uint32_t dilation = 1;
};

struct UpsampleParams {
  std::uint32_t factor = 2;
};

// Media's 1-D convolutions (op set above); groups divide both channel counts.
struct Conv1dParams {
  std::uint32_t stride = 1;
  std::uint32_t padding = 0;  // zeros on both sides of time
  std::uint32_t dilation = 1;
  std::uint32_t groups = 1;
};
struct ConvTranspose1dParams {
  std::uint32_t stride = 1;
  std::uint32_t padding = 0;         // cropped from both ends of the full output
  std::uint32_t output_padding = 0;  // added past the end
  std::uint32_t dilation = 1;
  std::uint32_t groups = 1;
};

enum class PadMode : std::uint8_t { kConstant, kReflect };
inline constexpr PadMode kLastPadMode = PadMode::kReflect;
struct PadParams {
  PadMode mode = PadMode::kConstant;
  std::array<std::uint8_t, 3> reserved{};
  float value = 0.0f;  // kConstant's
  std::array<std::uint32_t, 4> lo{};
  std::array<std::uint32_t, 4> hi{};
};

enum class PoolKind : std::uint8_t { kMean, kSoftmax };
struct PoolParams {
  std::uint32_t ratio = 1;  // cache rows pooled into one
  PoolKind kind = PoolKind::kMean;
  std::array<std::uint8_t, 3> reserved{};
};

enum class SampleKind : std::uint8_t { kGreedy, kSeeded, kRows };
// The rows kind's words a row in and out (execution/sampling.h's
// kSampleRowWords and kSampleRecordWords, which the lowering asserts).
inline constexpr std::uint64_t kSampleRowWords = 12;
inline constexpr std::uint64_t kSampleRecordWords = 50;
struct SampleParams {
  SampleKind kind = SampleKind::kGreedy;
  std::array<std::uint8_t, 3> reserved{};
  float temperature = 1.0f;
  std::uint32_t top_k = 0;
  float top_p = 1.0f;
  float min_p = 0.0f;
};

struct CollectiveParams {
  std::uint32_t group = 0;  // the partition's device group
  std::uint32_t peer = 0;   // kSend's and kRecv's
  std::uint8_t dim = 0;     // kAllGather's and kAllToAll's
  std::array<std::uint8_t, 3> reserved{};
};

// The fused kinds' own parameters.
struct NormRopeParams {
  float eps = 0.0f;
  RopeParams rope{};
};

struct CompressorParams {
  std::uint32_t ratio = 0;
  bool overlap = false;
  std::array<std::uint8_t, 3> reserved{};
};

// The most owners a step joins under kOwnerAttention's groups.
inline constexpr std::uint32_t kMaxOwnerCohort = 255;
struct OwnerAttnParams {
  AttnParams attn{};
  std::uint32_t owners = 0;
  // The joined owners the node is a group of (0: its own owners) and its
  // first owner's place among them; offset + owners <= cohort.
  std::uint32_t cohort = 0;
  std::uint32_t offset = 0;
};

struct HcNormPostParams {
  float eps = 0.0f;
  std::uint32_t streams = 0;
};

inline constexpr std::uint32_t kShiftedHcMinRows = 33;
// Measured dispatch interval in docs/experiments/w7d2-kernels.md.
inline constexpr std::uint32_t kShiftedHcMaxRows = 288;
constexpr bool ShiftedHcCorridorRows(std::uint64_t rows) {
  return rows >= kShiftedHcMinRows && rows <= kShiftedHcMaxRows;
}

struct SinkhornPreParams {
  std::uint32_t streams = 0;
  float eps = 0.0F;
  float hc_eps = 0.0F;
  std::uint32_t iterations = 0;
  bool dual_normed = false;
  std::array<std::uint8_t, 3> reserved{};
};

struct DupUpParams {
  std::uint32_t factor_t = 1;
};

struct RelativeWindowAttnParams {
  std::uint32_t window = 0;
  float softcap = 0.0f;
};

struct SpatialNormParams {
  float eps = 0.0f;
  float scale = 1.0f;
  bool silu = false;
  std::array<std::uint8_t, 3> reserved{};
};

struct GroupNormParams {
  std::uint32_t groups = 0;
  float eps = 0.0f;
  bool silu = false;
  std::array<std::uint8_t, 3> reserved{};
};

struct RopeSectionsParams {
  float eps = 0.0f;
  float base = 10000.0f;
  RopeMode mode = RopeMode::kNormal;  // kNormal or kNeox, every section's
  std::uint8_t sections = 0;          // 1 to 3
  std::array<std::uint8_t, 2> reserved{};
  std::array<std::uint32_t, 3> dims{};  // each section's rotated values
};

struct MaskPackParams {
  std::uint32_t cells = 0;
  std::uint32_t rows = 0;
};

struct SplitModulateParams {
  float eps = 0.0f;
  std::uint32_t split = 0;
};

struct QkAttentionParams {
  float eps = 0.0f;
  float scale = 1.0f;
};

struct ScaledUnaryParams {
  float scale = 1.0f;
  UnaryFn fn = UnaryFn::kSilu;
  std::array<std::uint8_t, 3> reserved{};
};

struct KdaDecayGateParams {
  float out_scale = 1.0f;
  float a_scale = 1.0f;
};

struct HcFoldParams {
  std::uint32_t streams = 0;
  bool prepared = false;  // an output in MXFP8 rows (format::kMxfp8 scale atoms)
  bool rounded = false;   // an output in BF16
  std::array<std::uint8_t, 2> reserved{};
  float eps = 0.0f;  // 3-source norm's eps
};

inline constexpr std::uint32_t kPleOwnersMax = 4;

struct PleMixParams {
  float eps = 0.0f;
  std::uint32_t conv = 0;
  std::uint32_t dil = 0;
  std::uint32_t owners = 0;
};

struct GdnConvParams {
  float eps = 0.0f;
  float scale = 1.0f;
  std::uint32_t qk_channels = 0;
  std::uint32_t head = 0;
};

struct GdnHistoryParams {
  std::uint32_t taps = 0;
};

struct GdnStepParams {
  bool write = false;
  bool state_only = false;
  bool grouped = false;
  std::uint8_t reserved = 0;
};

// The owner cohort's convolution (kGdnOwnersConv): each owner's kGdnConv
// with `conv`'s parameters, over `owners` owners of equal rows.
struct GdnOwnersConvParams {
  GdnConvParams conv{};
  std::uint32_t owners = 0;
  bool read_only = false;
  std::array<std::uint8_t, 3> reserved{};
};

// The owner cohort's recurrence (kGdnOwnersStep): `owners` owners, the
// convolution's `k_heads` key heads of `head` channels; with `grouped`
// value head h reads key head h / (v_heads / k_heads) (the checkpoint's
// key-grouped order), else h % k_heads (tiled). With `read_only`, each
// owner's recurrent state is read without updating it in place (MTP verify).
struct GdnOwnersStepParams {
  std::uint32_t owners = 0;
  std::uint32_t k_heads = 0;
  std::uint32_t head = 0;
  bool grouped = false;
  bool read_only = false;
  std::array<std::uint8_t, 2> reserved{};
};

// A Gated DeltaNet prefill's convolution and recurrence (kGdnChunk): the
// convolution's parameters (kGdnConv's; its q and k heads are the
// recurrence's key heads) and, with `grouped`, value head h reads key head
// h / (v_heads / k_heads) (the checkpoint's key-grouped order), else
// h % k_heads (tiled). With `gate` (GDNP3: 1 sigmoid, 2 SiLU; sources z and
// the norm weight after the state), the attention output is kNormGate of it
// (norm_eps; kNormGate's eps) instead: the gated norm in the recurrence.
struct GdnChunkParams {
  GdnConvParams conv{};
  bool grouped = false;
  std::uint8_t gate = 0;
  std::array<std::uint8_t, 2> reserved{};
  float norm_eps = 0.0f;
};

// Multi-owner GDN commit history update (kGdnOwnersCommitHist): `owners`
// (1..kGdnOwnersCommitHistMax) owners, each with `max_rows` saved qkv rows and
// runtime `keep = positions[(first_owner + o) * max_rows]`. Sources: positions,
// then interleaved (history_o, qkv_o).
struct GdnOwnersCommitHistParams {
  std::uint32_t owners = 0;
  std::uint32_t max_rows = 0;
  std::uint32_t first_owner = 0;
  std::uint32_t taps = 0;
};

// Multi-owner GDN commit recurrent state update (kGdnOwnersCommitStep):
// `owners` (1..kGdnOwnersCommitStepMax) owners, each with `max_rows` saved
// conv/gate/beta rows and runtime `keep = positions[(first_owner + o) * max_rows]`.
// Sources: positions, then interleaved (state_o, conv_o, gate_o, beta_o).
struct GdnOwnersCommitStepParams {
  std::uint32_t owners = 0;
  std::uint32_t k_heads = 0;
  std::uint32_t head = 0;
  std::uint32_t max_rows = 0;
  std::uint32_t first_owner = 0;
  bool grouped = false;
  std::array<std::uint8_t, 3> reserved{};
};

// The most owners one cohort node takes: its fixed sources (kGdnOwnersStep's
// four) and a state each within kMaxSources (graph.h).
inline constexpr std::uint32_t kGdnOwnersMax = 7;
inline constexpr std::uint32_t kGdnOwnersCommitHistMax = 5;
inline constexpr std::uint32_t kGdnOwnersCommitStepMax = 4;

// Fused MLA latent KV cache preparation (kMlaKvPrep): up to 4 owners in one
// launch (3 fixed sources + 2 sources per owner = 11 <= GGML_MAX_SRC = 12).
// Computes RMSNorm(kva[0:kv_lora_rank]) * kv_a_norm and optional RoPE(kva[kv_lora_rank:])
// and stores directly into each owner's F16 latent KV cache at its store indices.
inline constexpr std::uint32_t kMlaKvPrepOwnersMax = 4;

struct MlaKvPrepParams {
  std::uint32_t kv_lora_rank = 0;
  std::uint32_t qk_rope_dim = 0;
  std::uint32_t original_context = 0;
  float eps = 1e-6f;
  float rope_base = 10000.0f;
  float rope_scale = 1.0f;
  float ext_factor = 0.0f;
  float attn_factor = 1.0f;
  float beta_fast = 32.0f;
  float beta_slow = 1.0f;
  RopeMode rope_mode = RopeMode::kNormal;
  bool nope = false;
  std::array<std::uint8_t, 2> reserved{};
};

// Fused MLA DSA indexer sparse mask expansion (kIndexerSparseMask):
// expands best I32 [top_groups, rows] + gmask F16 [read_groups|1, rows] +
// cm_rows F16 [read|1, rows] (+ optional tail_ids I32 [ratio - 1, rows])
// into F16 [read, rows].
struct IndexerSparseMaskParams {
  std::uint32_t ratio = 0;
  std::uint32_t read = 0;
  std::uint32_t read_groups = 0;
  std::uint32_t select_tail = 0;
};

// Mistral 5 / DeepSeek Sparse Attention (DSA) UE8M0 FP8 KV cache + lightning
// indexer operations (backed by kernels/ggml/dsa_ops.cu on CUDA).
struct DsaKvStoreParams {
  std::uint32_t head_dim = 0;
};
struct DsaIndexerStoreParams {
  std::uint32_t index_dim = 0;
};
struct DsaIndexerSelectParams {
  std::uint32_t index_dim = 0;
  std::uint32_t indexer_heads = 0;
  std::uint32_t top_k = 0;
  std::uint32_t read_cells = 0;
};
struct DsaSparseMqaParams {
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t top_k = 0;
  std::uint32_t read_cells = 0;
};
// Default per-block dynamic shared memory ceiling across CUDA devices (48 KiB)
// used by `kGdpRecurrenceF32` to stage the FP32 state matrix `S[dk, dv]` without
// opting into extended dynamic shared memory.
inline constexpr std::uint64_t kGdpRecurrenceMaxSmemBytes = 48ULL * 1024ULL;
struct GdpRecurrenceParams {
  std::uint32_t k_heads = 0;
  std::uint32_t v_heads = 0;
  std::uint32_t k_head_dim = 0;
  std::uint32_t v_head_dim = 0;
  std::uint32_t householder = 1;
  std::uint32_t grouped = 0;  // 0: h % hk, 1: h / (hv / hk)
};

// Mamba2 SSM fusions: grouped gated RMSNorm, fused prefill chunk, and
// multi-owner decode conv/scan cohorts (up to 5 owners within kMaxSources = 11
// when kSsmOwnersScan carries its optional fused-dt A parameter at slot 5).
inline constexpr std::uint32_t kSsmOwnersMax = 5;

struct SsmScanParams {
  bool mul_a = false;
  std::array<std::uint8_t, 3> reserved{};
};

struct SsmDtParams {
  float dt_min = 0.0f;
  float dt_max = 0.0f;
  bool has_clamp = false;
  std::array<std::uint8_t, 3> reserved{};
};

struct SsmGateNormParams {
  float eps = 0.0f;
  std::uint32_t groups = 1;
};

struct SsmChunkParams {
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t state_size = 0;
  std::uint32_t groups = 0;
  std::uint32_t conv = 0;
  bool has_bias = false;
  bool fused_dt = false;
  bool has_dt_clamp = false;
  std::uint8_t reserved = 0;
  float dt_min = 0.0f;
  float dt_max = 0.0f;
};

struct SsmOwnersConvParams {
  std::uint32_t owners = 0;
  bool has_bias = false;
  std::array<std::uint8_t, 3> reserved{};
};

struct SsmOwnersScanParams {
  std::uint32_t owners = 0;
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t state_size = 0;
  std::uint32_t groups = 0;
  bool fused_dt = false;
  bool has_dt_clamp = false;
  std::array<std::uint8_t, 2> reserved{};
  float dt_min = 0.0f;
  float dt_max = 0.0f;
};

struct HeadGateParams {
  std::uint32_t head = 0;
};

struct BlockPoolParams {
  float eps = 0.0f;
  std::uint32_t ratio = 0;
  RopeParams rope{};
};

struct BlockSparseAttnParams {
  AttnParams attn{};
  std::uint32_t width = 0;  // cells kept
  std::uint32_t ratio = 0;  // cells a block
};

struct MoeExpertsParams {
  GluParams glu{};
  std::uint32_t hidden = 0;  // F
  // kMoeExperts only (zero elsewhere): the weights (operand 4) scale each
  // slot's input before its products, and the reduce sums the slots
  // unweighted (components/moe.cc EmitExperts' scale_expert_input).
  bool scale_input = false;
  // kMoeExperts only (zero elsewhere): ungated squared-ReLU experts
  // (up_experts [W, F, E] -> up_scale -> relu^2 -> down_experts [F, W, E]).
  bool ungated_relu2 = false;
  // kMatMulIdGlu only. Stacked products share one weight. Operands 4/5
  // are multiplicative expert scales instead of additive biases when scaled.
  bool stacked_gate_up = false;
  bool expert_scales = false;
};

// fused.lstm's (op_traits.inc): one direction of PyTorch's nn.LSTM layer.
struct LstmParams {
  bool reverse = false;  // run from the last step to the first
  std::array<std::uint8_t, 3> reserved{};
  std::uint32_t hidden = 0;  // H
};

// fused.instance_norm_affine's (op_traits.inc): per-channel 1-D instance norm
// over [T, 1, C, N] with packed [2*C, 1] (gamma, beta) affine modulation:
// (gamma_bias + gamma[c]) * ((x - mean) / sqrt(var + eps)) + beta[c].
struct InstanceNormAffineParams {
  float eps = 1e-5f;
  float gamma_bias = 0.0f;
};

// fused.block_mix's (op_traits.inc): learned-query softmax mix over
// unweighted-RMS-normed entries [W, N, R] by queries [W, Q] -> [W, Q, R].
struct BlockMixParams {
  float eps = 1e-6f;
};

// fused.biased_attention's (op_traits.inc): segment attention with optional
// relative-position bias (rel_table, q_pos, cell_pos) and optional per-row
// sinks (row_sinks) -> F32 [Dv, H, R].
struct BiasedAttnParams {
  float scale = 1.0f;
};

inline constexpr std::uint32_t kOwnerBiasedAttnMax = 4;

// fused.owner_biased_attention's (op_traits.inc): 2..4 equal-row owners of
// biased segment attention over joined Q F32[D, H, O*R], optional joined
// rel_arg F32[E|Dr, H, O*R], q_pos I32[O*R], row_sinks F32[H, O*R], shared
// rel_proj F32[Dr, E], and per-owner k_o, v_o, mask_o[, cell_pos_o] ->
// joined F32[Dv * H, O*R].
struct OwnerBiasedAttnParams {
  float scale = 1.0f;
  std::uint32_t owners = 0;
};

// fused.stateless_attention's (op_traits.inc): packed variable-length stateless
// self-attention over contiguous Q F32[Kd, H, R], K F32[Kd, Hkv, R],
// V F32[Vd, Hkv, R], and per-row segment bounds I32[2, R] ([start, end) per
// query row) -> F32[Vd, H, R].
struct StatelessAttnParams {
  float scale = 1.0f;
  float softcap = 0.0f;
  std::uint32_t window = 0;        // 0: full; >0: bidirectional |q-k|<window, causal q-k<window
  std::uint8_t bidirectional = 0;  // 0: causal, 1: bidirectional
  std::array<std::uint8_t, 3> reserved{};
};

// fused.write_slots's (op_traits.inc): replace `count` (1..7) slots of
// streams [W, S, R] with [W, R] values in one pass (last write wins on
// duplicate slot indices; unused entries in `slots` must be zero).
struct WriteSlotsParams {
  std::uint8_t count = 0;
  std::array<std::uint8_t, 7> slots{};
};

// fused.l2_clip's (op_traits.inc): per-row L2 norm clip
// x / max(1, (|x| + eps) / threshold) along axis 0.
struct L2ClipParams {
  float threshold = 0.0f;
  float eps = 1e-6f;
};

// fused.llama4_query_scale's (op_traits.inc): Ministral3/Llama4 query scaling
// q[d, h, r] *= 1 + beta * log(1 + floor(max(0, pos[r]) / orig_ctx)).
struct Llama4QueryScaleParams {
  float beta = 0.0f;
  std::uint32_t orig_ctx = 0;
};

// fused.short_conv's (op_traits.inc): causal depthwise short convolution over
// 1..6 equal-row owners' [C, O * n] rows with static taps [K, C], optional
// dynamic per-head taps [K, H, O * n], optional post-scale addend [C, O * n],
// optional residual add, output scale, and in-place history updates.
inline constexpr std::size_t kShortConvOwnersMax = 6;
struct ShortConvParams {
  float scale = 1.0f;
  std::uint32_t dynamic_heads = 0;  // 0 = static only
  std::uint8_t owners = 1;          // 1..6
  std::uint8_t residual = 0;        // 0 or 1
  std::array<std::uint8_t, 2> reserved{};
};

// fused.gated_short_conv's (op_traits.inc): LFM2 gated causal depthwise short
// convolution over 1..6 equal-row owners' [3 * C, O * n] projected (B, C, x)
// rows with static taps [K, C]. Computes bx = B * x, causal depthwise conv1d
// over [history, bx], and y = C * conv_out. When save_bx == 0, updates each
// owner's history [(K - 1) * C, 1] in place and returns 1 output (y [C, O * n]);
// when save_bx == 1 (kVerify), leaves histories read-only and returns 2 outputs
// (y [C, O * n], bx [C, O * n]) so kCommit can commit the accepted prefix.
inline constexpr std::size_t kGatedShortConvOwnersMax = 6;
struct GatedShortConvParams {
  std::uint8_t owners = 1;   // 1..6
  std::uint8_t save_bx = 0;  // 0 or 1
  std::array<std::uint8_t, 2> reserved{};
};

// Dynamic grouped causal convolution side (components/dynamic_conv.cc):
// inputs (v [W, R], d [2 * taps * (W / group), R], base [W, taps, 2]) F32.
struct DynamicConvParams {
  std::uint32_t side = 0;
  std::uint32_t taps = 0;
  std::uint32_t group = 0;
  std::uint32_t seg_rows = 0;
};

// fused.clamped_relu2's (op_traits.inc): tanh-clamped squared ReLU
// max(0, BF16(clamp_scale * tanh(x / clamp_scale)))^2 when clamp_scale > 0,
// else max(0, x)^2.
struct ClampedRelu2Params {
  float clamp_scale = 0.0f;
};

// fused.wide_read_norm's (op_traits.inc): multi-stream wide residual read +
// RMSNorm, with optional simultaneous shortcut read (dual == 1) producing two
// packed F32 [W, R] outputs from one pass over residual [W, S, R].
struct WideReadNormParams {
  float eps = 0.0f;
  std::uint8_t dual = 0;  // 0: 3 sources -> 1 output; 1: 5 sources -> 2 outputs
  std::array<std::uint8_t, 3> reserved{};
};

// fused.wide_write's (op_traits.inc): multi-stream wide residual update
// R'[s] = BF16(rho_s * R[s] + w_s * u) from residual [W, S, R] and block_out [W, R].
struct WideWriteParams {
  float max_forget = 0.1f;
};

// What a step input (a kInput leaf of Role::kInput) holds where a pass
// reads it as more than its values: its parameters, which the graph's
// digest includes (names it does not). kNone: nothing beyond its format.
enum class InputFact : std::uint8_t {
  kNone,
  // I32 [sections · rows]: each row's position, `sections` copies one
  // after another (a multi-section rotation's positions).
  kPositions,
};
inline constexpr InputFact kLastInputFact = InputFact::kPositions;
struct InputParams {
  InputFact fact = InputFact::kNone;
  std::uint8_t sections = 0;
  std::array<std::uint8_t, 2> reserved{};
  bool operator==(const InputParams&) const = default;
};

template <typename P>
inline constexpr bool kIsParams = std::is_trivially_copyable_v<P> && sizeof(P) <= kMaxParamBytes;

static_assert(
    kIsParams<NormParams> && kIsParams<RopeParams> && kIsParams<MaskParams> &&
    kIsParams<ProductParams> && kIsParams<AttnParams> && kIsParams<UnaryParams> &&
    kIsParams<GluParams> && kIsParams<ScaleParams> && kIsParams<ClampParams> &&
    kIsParams<FillParams> && kIsParams<SoftcapParams> && kIsParams<SoftMaxParams> &&
    kIsParams<ArgmaxParams> && kIsParams<ArgsortParams> && kIsParams<TopKParams> &&
    kIsParams<RoundedIndexMaskParams> && kIsParams<SelectedMaskParams> &&
    kIsParams<RoundedIndexScoreParams> && kIsParams<PrefixOverwriteParams> &&
    kIsParams<ExpertSortParams> && kIsParams<RouteParams> && kIsParams<HcParams> &&
    kIsParams<ConcatParams> && kIsParams<PermuteParams> && kIsParams<Conv2dParams> &&
    kIsParams<UpsampleParams> && kIsParams<PoolParams> && kIsParams<SampleParams> &&
    kIsParams<CollectiveParams> && kIsParams<NormRopeParams> && kIsParams<OwnerAttnParams> &&
    kIsParams<HcNormPostParams> && kIsParams<DupUpParams> && kIsParams<RelativeWindowAttnParams> &&
    kIsParams<ScaledUnaryParams> && kIsParams<KdaDecayGateParams> && kIsParams<HcFoldParams> &&
    kIsParams<PleMixParams> && kIsParams<GdnConvParams> && kIsParams<GdnHistoryParams> &&
    kIsParams<GdnStepParams> && kIsParams<GdnOwnersConvParams> && kIsParams<GdnOwnersStepParams> &&
    kIsParams<GdnOwnersCommitHistParams> && kIsParams<GdnOwnersCommitStepParams> &&
    kIsParams<GdnChunkParams> && kIsParams<HeadGateParams> && kIsParams<BlockPoolParams> &&
    kIsParams<BlockSparseAttnParams> && kIsParams<MoeExpertsParams> &&
    kIsParams<CompressorParams> && kIsParams<SinkhornPreParams> && kIsParams<SpatialNormParams> &&
    kIsParams<GroupNormParams> && kIsParams<RopeSectionsParams> && kIsParams<MaskPackParams> &&
    kIsParams<QkAttentionParams> && kIsParams<SplitModulateParams> && kIsParams<InputParams> &&
    kIsParams<Conv1dParams> && kIsParams<ConvTranspose1dParams> && kIsParams<PadParams> &&
    kIsParams<LstmParams> && kIsParams<InstanceNormAffineParams> && kIsParams<BlockMixParams> &&
    kIsParams<BiasedAttnParams> && kIsParams<WriteSlotsParams> && kIsParams<L2ClipParams> &&
    kIsParams<Llama4QueryScaleParams> && kIsParams<ShortConvParams> &&
    kIsParams<DynamicConvParams> && kIsParams<ClampedRelu2Params> &&
    kIsParams<WideReadNormParams> && kIsParams<WideWriteParams> && kIsParams<SsmScanParams> &&
    kIsParams<SsmDtParams> && kIsParams<SsmGateNormParams> && kIsParams<SsmChunkParams> &&
    kIsParams<SsmOwnersConvParams> && kIsParams<SsmOwnersScanParams> && kIsParams<FwhtParams>);
static_assert(sizeof(DynamicConvParams) == 16 && sizeof(ClampedRelu2Params) == 4 &&
              sizeof(WideReadNormParams) == 8 && sizeof(WideWriteParams) == 4);
static_assert(sizeof(CompressorParams) == 8 && sizeof(ScaledUnaryParams) == 8 &&
              sizeof(KdaDecayGateParams) == 8 && sizeof(HcFoldParams) == 12 &&
              sizeof(PleMixParams) == 16 && sizeof(GdnConvParams) == 16 &&
              sizeof(GdnStepParams) == 4 && sizeof(GdnOwnersConvParams) == 24 &&
              sizeof(GdnOwnersStepParams) == 16 && sizeof(GdnOwnersCommitHistParams) == 16 &&
              sizeof(GdnOwnersCommitStepParams) == 24 && sizeof(GdnChunkParams) == 24 &&
              sizeof(SsmScanParams) == 4 && sizeof(SsmDtParams) == 12 &&
              sizeof(SsmGateNormParams) == 8 && sizeof(SsmChunkParams) == 32 &&
              sizeof(SsmOwnersConvParams) == 8 && sizeof(SsmOwnersScanParams) == 32 &&
              sizeof(BlockPoolParams) == 8 + sizeof(RopeParams) &&
              sizeof(BlockSparseAttnParams) == sizeof(AttnParams) + 8 &&
              sizeof(MoeExpertsParams) == sizeof(GluParams) + 8);
static_assert(sizeof(SinkhornPreParams) == 20 && sizeof(SpatialNormParams) == 12 &&
              sizeof(GroupNormParams) == 12 && sizeof(RopeSectionsParams) == 24 &&
              sizeof(MaskPackParams) == 8 && sizeof(QkAttentionParams) == 8 &&
              sizeof(SplitModulateParams) == 8);

// No implicit padding: each struct's size is the sum of its fields'.
static_assert(sizeof(RopeParams) == 4 + 4 + (4 * 4) + (6 * 4) + 16 + 8);
static_assert(sizeof(MaskParams) == 4 + 4 + 4);
static_assert(sizeof(ProductParams) == 8);
static_assert(sizeof(AttnParams) == (4 * 4) + 4 + 4);
static_assert(sizeof(GluParams) == 4 + 4 + 4);
static_assert(sizeof(BlockMixParams) == 4);
static_assert(sizeof(BiasedAttnParams) == 4);
static_assert(sizeof(WriteSlotsParams) == 8);
static_assert(sizeof(L2ClipParams) == 8);
static_assert(sizeof(ShortConvParams) == 12);
static_assert(sizeof(FwhtParams) == 8);
static_assert(sizeof(RouteParams) == 4 + (3 * 4));
static_assert(sizeof(HcParams) == 4 + (5 * 4));
static_assert(sizeof(PoolParams) == 4 + 4);
static_assert(sizeof(SampleParams) == 4 + (4 * 4));
static_assert(sizeof(CollectiveParams) == (2 * 4) + 4);
static_assert(sizeof(NormRopeParams) == 4 + sizeof(RopeParams));
static_assert(sizeof(OwnerAttnParams) == sizeof(AttnParams) + (std::size_t{3} * 4));
static_assert(sizeof(InputParams) == 4);
static_assert(sizeof(Conv1dParams) == std::size_t{4} * 4 &&
              sizeof(ConvTranspose1dParams) == std::size_t{5} * 4);
static_assert(sizeof(PadParams) == 4 + 4 + (8 * 4) && sizeof(LstmParams) == 4 + 4 &&
              sizeof(InstanceNormAffineParams) == 4 + 4);

}  // namespace llmp::ir

#endif  // LLMP_IR_OP_H_
