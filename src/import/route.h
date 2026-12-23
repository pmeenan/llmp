// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_IMPORT_ROUTE_H_
#define LLMP_IMPORT_ROUTE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "import/checkpoint.h"
#include "import/transforms.h"

namespace llmp::import {
// Sink offsets are relative to one private output part. Borrowed bytes must
// be consumed synchronously. Publication also requires source authentication;
// route completion alone is not a successful import receipt.
using PartSink =
    std::function<std::expected<void, Error>(std::uint64_t, std::span<const std::byte>)>;
class PartRoutePlan;

// A merged MLA kv_b (heads * (nope + v) rows of `lora` elements, each head's
// nope K rows then its v V rows) read as the output of one split role
// (`values` false: k_b, per head `lora` rows of `nope` elements; true: v_b,
// per head `v` rows of `lora`), element size 2 or 4.
struct KvbSplitGeometry {
  std::uint64_t heads = 0, nope = 0, v = 0, lora = 0, element_bytes = 0;
  bool values = false;
  bool operator==(const KvbSplitGeometry&) const = default;
};

// A small dense table's transpose (spec::SourceRelayout): the source holds
// `rows` rows of `cols` elements (element (r, c) at r * cols + c) and the
// output element c * rows + r is source (r, c), or (reversed) source
// (rows - 1 - r, c), widened exactly to F32.
struct DenseTranspose {
  std::uint64_t rows = 0, cols = 0;
  bool reversed = false;
  bool operator==(const DenseTranspose&) const = default;
};

// NOLINTBEGIN(readability-redundant-member-init)
struct CsfExecution {
  std::shared_ptr<const std::vector<std::uint32_t>> exceptions{};
  std::shared_ptr<const std::vector<std::uint8_t>> mxfp4_scales{};
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  std::uint64_t step_in = 0;
  std::uint64_t step_out = 0;
  std::uint64_t step_rows = 0;
  std::uint64_t buffered_in = 0;
  CsfCodec codec = CsfCodec::kNvfp4Csf;
  bool scale_atoms = false;
};

struct AffineUnpackExecution {
  AffinePackInfo info{};
  // kTransposePlanes: the plane being received and the output rows it
  // gathers, held by the cursor (not the shared workspace) so a fused
  // table's gate and up halves can read one source run at once. Allocated
  // with the first byte, released with the last.
  std::unique_ptr<std::byte[]> plane{}, rows{}, atoms{};  // NOLINT(modernize-avoid-c-arrays)
};
// NOLINTEND(readability-redundant-member-init)

class PartRouteExecution {
 public:
  PartRouteExecution(const PartRouteExecution&) = delete;
  PartRouteExecution& operator=(const PartRouteExecution&) = delete;
  PartRouteExecution(PartRouteExecution&& other) noexcept;
  PartRouteExecution& operator=(PartRouteExecution&& other) noexcept;
  ~PartRouteExecution();

  // Exactly the next source-relative offset, with no gaps or duplicates.
  // Every Consume error is terminal, including a sink error after partial private
  // writes. Workspace and input must be disjoint and stable through the call.
  std::expected<void, Error> Consume(std::uint64_t offset, std::span<const std::byte> input,
                                     const PartSink& sink);
  // Observational completeness check; an incomplete Finish does not poison
  // the cursor. No source authentication/publication is implied by success.
  std::expected<void, Error> Finish() const;
  void Cancel() { failed_ = true; }
  std::uint64_t received() const { return received_; }
  // Whether this cursor holds a span of the publication's shared workspace
  // (routes whose plan needs none, such as a row deinterleave, do not).
  bool borrows_workspace() const { return !workspace_.empty(); }
  // Memory the cursor allocates itself while it streams, outside the
  // workspace (a plane transpose's plane, band and atoms); 0 for the others.
  std::uint64_t held_bytes() const;
  // Deferred Mistral MXFP4 scale attachment (releases peak host RAM across
  // 29,696 routed expert tensors in writer.cc).
  bool needs_mistral_mxfp4_scales() const;
  std::expected<void, Error> SetMistralMxfp4Scales(
      std::shared_ptr<const std::vector<std::uint8_t>> scales);
  void ClearMistralMxfp4Scales();

 private:
  friend class PartRoutePlan;
  PartRouteExecution() = default;
  std::uint64_t input_bytes_ = 0, output_bytes_ = 0, received_ = 0, acknowledged_ = 0;
  std::optional<HeadPermutationCursor> permutation_;
  std::optional<ScalarFold> fold_;
  format::Encoding source_encoding_ = format::Encoding::kBF16;
  float divisor_ = 1.0F;           // ScalarFold::kDivide's (in the padding before the next word)
  std::uint64_t atom_blocks_ = 0;  // a scale-atom route's scales a row
  // A strided route's row bytes, output row stride and offset in a row;
  // for a stacked scale-atom slice (atom_blocks_ != 0 && row_bytes_ != 0),
  // row_bytes_ holds total_rows and lane_ holds row_offset (stride_ stays 0).
  std::uint64_t row_bytes_ = 0, stride_ = 0, lane_ = 0;
  std::optional<KvbSplitGeometry> kvb_;
  std::unique_ptr<CsfExecution> csf_;
  std::unique_ptr<AffineUnpackExecution> affine_unpack_;
  std::span<std::byte> workspace_;
  std::array<std::byte, 4> carry_{};
  std::uint8_t carried_ = 0;
  bool failed_ = false, busy_ = false, trim_zero_tail_ = false;
  // A transposing fold's (TransposeFold): 1 in row order, 2 rows reversed;
  // its rows in lane_ and its columns in row_bytes_ (a strided route's
  // otherwise; stride_ stays 0). One byte, so a cursor stays its size.
  std::uint8_t transpose_ = 0;
  std::uint8_t quantize_target_ = 0;  // 0: none, 1..3: Q4, 4: UE8M0, 5: MXFP8, 6: MXFP4 GGML blocks
  std::uint16_t quantize_carried_ = 0;
  std::uint32_t repeat_ = 0;  // a broadcast route's copies of its 4 bytes
};

// Constant-size checked geometry, without a source identity or permission to
// transform any model. Only an owned normalization mapping may bind a route
// to an authenticated source part and canonical output. Current mappings
// still issue copy routes only.
class PartRoutePlan {
 public:
  static std::expected<PartRoutePlan, Error> Copy(std::uint64_t bytes);
  // Copies the first `output_bytes` of `input_bytes` unchanged and verifies
  // that every trailing byte in [output_bytes, input_bytes) is zero (used to
  // trim 128-aligned zero padding from EXL3 companion bias vectors).
  static std::expected<PartRoutePlan, Error> TrimZeroTail(std::uint64_t input_bytes,
                                                          std::uint64_t output_bytes);
  static std::expected<PartRoutePlan, Error> Permute(const HeadPermutationPlan& plan,
                                                     format::PartRole part);
  // Scalar fold to F32 (kBF16, kF16, or kF32 source). Reuses FoldScalar's
  // exact numerical and refusal contract.
  static std::expected<PartRoutePlan, Error> Fold(
      ScalarFold fold, std::uint64_t elements,
      format::Encoding source_encoding = format::Encoding::kBF16, float divisor = 1.0F);
  // A fold under a head permutation of the source (`plan`'s format):
  // a small part (at most 8192 elements) buffered whole in the workspace,
  // then each permuted run folded to its F32 place (the fold commutes with
  // the reorder).
  static std::expected<PartRoutePlan, Error> PermuteFold(const HeadPermutationPlan& plan,
                                                         format::PartRole part, ScalarFold fold);
  // A small dense table transposed (DenseTranspose) and widened exactly to
  // F32 (FoldScalar kIdentity; a kBF16, kF16 or kF32 source of at most
  // 262,144 elements): each element is widened to its transposed place in
  // the workspace (the whole output), which is emitted once complete.
  static std::expected<PartRoutePlan, Error> TransposeFold(const DenseTranspose& transpose,
                                                           format::Encoding source_encoding);
  // A matrix's row-major one-byte block scales (`rows` rows of `blocks`)
  // into the scale atoms of format::Layout::kScaleAtoms, losslessly and at
  // the same size: `total_rows` (default `rows`) whole atoms (a multiple of
  // 128), `rows` and `row_offset` multiples of 32, and `blocks` a multiple
  // of 4. Complete 128-row bands emit whole; partial bands (e.g. a stacked
  // gate/up whose halves split a 128-row band) emit disjoint sub-band runs
  // within the shared `total_rows * blocks` span.
  static std::expected<PartRoutePlan, Error> ScaleAtoms(std::uint64_t rows, std::uint64_t blocks,
                                                        std::uint64_t row_offset = 0,
                                                        std::uint64_t total_rows = 0,
                                                        std::uint64_t experts = 1);
  // Permute split MXFP8 scales, then emit scale atoms. The scale plane is
  // buffered (codes never are), plus one output band; all workspace is
  // explicit, checked and funded by the publication plan.
  static std::expected<PartRoutePlan, Error> PermuteScaleAtoms(
      const HeadPermutationPlan& permutation);
  // Row-major rows of `row_bytes` into every `stride`-th byte run at `lane`
  // in its row (format::Layout::kRowInterleaved: one part's rows beside
  // another's, each source routed into its lane), written as they arrive.
  // The route writes rows · row_bytes bytes over a span of rows · stride;
  // its sibling lanes cover the rest of the span.
  static std::expected<PartRoutePlan, Error> Strided(std::uint64_t rows, std::uint64_t row_bytes,
                                                     std::uint64_t stride, std::uint64_t lane);
  // One of a merged kv_b's two split outputs (KvbSplitGeometry). The source
  // is read whole by each of the pair (shares_source); k_b buffers one head's
  // K rows and its transpose in the workspace (2 * nope * lora elements),
  // v_b buffers nothing. Lossless: the elements move, none changes.
  static std::expected<PartRoutePlan, Error> KvbSplit(const KvbSplitGeometry& geometry);
  // One 4-byte tensor scale written `count` times in a row: a routed-expert
  // table's one scalar scale gathered into its per-expert F32 vector (at
  // most 64 Ki experts).
  static std::expected<PartRoutePlan, Error> Broadcast(std::uint64_t count);
  // Decodes CSF compressed scale streams directly into uncompressed row-major
  // or scale-atom block scales with exceptions applied.
  static std::expected<PartRoutePlan, Error> Csf(CsfCodec codec, std::uint64_t rows,
                                                 std::uint64_t cols, bool scale_atoms,
                                                 std::vector<std::uint32_t> exceptions = {});
  // Unpacks and transposes packed AWQ and GPTQ codes and zero points, and
  // transposes scales, into canonical affine layout.
  static std::expected<PartRoutePlan, Error> AffineUnpack(
      const AffinePackInfo& info, std::optional<HeadPermutationPlan> permutation = std::nullopt);
  // Opt-in lossy row-wise quantization (D-108 Clause 4) of a dense 2D
  // F16/BF16/F32 weight matrix (`rows` rows of `cols` elements) into GGML
  // `kQ4_K` (cols % 256 == 0, 144 B/block), `kQ4_0` (cols % 32 == 0,
  // 18 B/block), or `kQ4_1` (cols % 32 == 0, 20 B/block) blocks.
  static std::expected<PartRoutePlan, Error> Quantize(format::Encoding source_encoding,
                                                      format::Encoding target_encoding,
                                                      std::uint64_t rows, std::uint64_t cols);
  // Mistral 5 `.qscale_weight` F32 positive normal powers of two -> raw E8M0
  // exponent bytes (validates every word; 4 B in -> 1 B out). When `blocks`
  // is non-zero, writes UE8M0 bytes in `Layout::kScaleAtoms` order (optionally
  // stacked at `row_offset` within `total_rows`, matching `ScaleAtoms`).
  static std::expected<PartRoutePlan, Error> MistralUe8m0(std::uint64_t elements,
                                                          std::uint64_t rows = 0,
                                                          std::uint64_t blocks = 0,
                                                          std::uint64_t row_offset = 0,
                                                          std::uint64_t total_rows = 0);
  // Mistral 5 master BF16 `.weight` + validated F32 power-of-two scale words ->
  // E4M3FN codes (lossy declared-quantization conversion; refuses NaN/Inf BF16).
  static std::expected<PartRoutePlan, Error> MistralMxfp8Codes(
      std::uint64_t elements, std::shared_ptr<const std::vector<std::uint32_t>> qscales);
  // Mistral 5 packed MXFP4 expert codes + validated E8M0 scale bytes ->
  // 17-byte Layout::kGgmlBlocks (`GGML_TYPE_MXFP4`) blocks via PackMxfp4Block.
  static std::expected<PartRoutePlan, Error> MistralMxfp4Blocks(
      std::uint64_t code_bytes, std::shared_ptr<const std::vector<std::uint8_t>> scales);
  // Same as MistralMxfp4Blocks, but attaches scales lazily per cursor in
  // writer.cc so ~2.9 GB of expert scales are never held simultaneously.
  static std::expected<PartRoutePlan, Error> MistralMxfp4BlocksDeferred(std::uint64_t code_bytes,
                                                                        std::uint64_t scale_bytes);
  std::uint64_t input_bytes() const { return input_bytes_; }
  // The bytes it writes, and the output range they lie in (a strided
  // route's rows · stride; otherwise the same).
  std::uint64_t output_bytes() const { return output_bytes_; }
  std::uint64_t span() const {
    if (atom_blocks_ != 0) return row_bytes_ != 0 ? row_bytes_ * atom_blocks_ : output_bytes_;
    return stride_ != 0 ? input_bytes_ / row_bytes_ * stride_ : output_bytes_;
  }
  std::uint64_t lane() const { return lane_; }
  // A kv_b split route: its source also feeds the other output of the pair.
  const std::optional<KvbSplitGeometry>& kvb_split() const { return kvb_; }
  // A transposing route's geometry (TransposeFold); nullopt for the others.
  const std::optional<DenseTranspose>& transpose() const { return transpose_; }
  // No allocation: caller owns/funds workspace and keeps it alive through
  // execution. A fold needs >=4 bytes and uses at most 64 KiB; a permuted
  // fold its input and output (4 * 16 KiB = 64 KiB); a scale-atom
  // route two bands (256 * blocks bytes) and keeps a partial band there between
  // Consume calls; a permuted scale-atom route needs the whole scale plane
  // plus one band; a transposing fold its whole output. No other route may use the workspace until
  // it finishes (the writer streams one route at a time); other routes 0.
  std::expected<PartRouteExecution, Error> Start(std::span<std::byte> workspace = {}) const;
  // The least workspace Start accepts (above).
  std::uint64_t workspace_bytes() const;
  format::Encoding source_encoding() const { return source_encoding_; }
  // An input-order route's whole output (format::PartRole::kInputOrder,
  // D-133): the K entries it writes as little-endian U32 once its g_idx
  // re-reads to this same order; null for every other route.
  const std::vector<std::uint32_t>* input_order() const {
    return affine_pack_ && affine_pack_->kind == AffinePackKind::kInputOrder
               ? affine_pack_->input_order.get()
               : nullptr;
  }

 private:
  PartRoutePlan() = default;
  std::uint64_t input_bytes_ = 0, output_bytes_ = 0;
  std::optional<HeadPermutationCursor> permutation_;
  std::optional<ScalarFold> fold_;
  format::Encoding source_encoding_ = format::Encoding::kBF16;
  float divisor_ = 1.0F;  // ScalarFold::kDivide's (in the padding before the next word)
  std::uint64_t atom_blocks_ = 0;
  std::uint64_t repeat_ = 0;
  std::uint64_t row_bytes_ = 0, stride_ = 0, lane_ = 0;
  std::optional<KvbSplitGeometry> kvb_;
  std::optional<DenseTranspose> transpose_;
  bool is_csf_ = false;
  bool trim_zero_tail_ = false;
  CsfCodec csf_codec_ = CsfCodec::kNvfp4Csf;
  bool csf_scale_atoms_ = false;
  std::uint8_t quantize_target_ = 0;  // 0: none, 1..3: Q4, 4: UE8M0, 5: MXFP8, 6: MXFP4 GGML blocks
  std::uint64_t csf_rows_ = 0;
  std::uint64_t csf_cols_ = 0;
  // Disjoint auxiliary payload: CSF exceptions (u32), Mistral MXFP8 qscales (u32),
  // or Mistral MXFP4 expert E8M0 scales (u8). Kept as one shared_ptr so
  // sizeof(PartRoutePlan) stays within writer.cc's Copy size bound.
  std::shared_ptr<const void> csf_exceptions_;
  std::optional<AffinePackInfo> affine_pack_;
};
}  // namespace llmp::import
#endif  // LLMP_IMPORT_ROUTE_H_
