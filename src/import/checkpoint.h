// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A checkpoint as a container reader normalizes it (D-108, D-109;
// docs/engine-components.md#the-importer): its files, with what identifies
// each (files.h); every tensor as a tensor format (an encoding, its parameters,
// a layout and a logical shape in GGML's order), the part of that format
// it holds and the byte extent that holds it; and the source metadata as
// typed key/values. Where a quantization pairs several container tensors
// into one logical tensor (a ModelOpt NVFP4 weight's codes, block scales
// and tensor scale), each keeps its own extent and carries the pair's
// format with its own part, as spec::SourceTensor does. `scalar_storage`
// records a narrower physical scalar when canonical F32 is needed. Nothing is
// relayed out or converted here: the bytes are the checkpoint's.
//
// SourceOf and ValuesOf give exactly what spec::Synthesize reads, so an
// architecture's mapping applies to a checkpoint as it applies to a v0
// artifact (spec/mapping.h).
//
// The output is deterministic: tensors in file order (a split GGUF's
// files in split order, a sharded checkpoint's shards by name) and, in a
// file, by offset; metadata by key.

#ifndef LLMP_IMPORT_CHECKPOINT_H_
#define LLMP_IMPORT_CHECKPOINT_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "base/sha256.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "import/error.h"
#include "import/files.h"
#include "import/transforms.h"
#include "spec/mapping.h"

namespace llmp::import {

// Caps of every reader.
inline constexpr std::size_t kMaxSourceFiles = 4096 + 16;  // shards and kept documents
inline constexpr std::size_t kMaxTensors = std::size_t{1} << 20U;
inline constexpr std::size_t kMaxMetadata = std::size_t{1} << 16U;
inline constexpr std::size_t kMaxNameBytes = 512;  // a tensor name
inline constexpr std::size_t kMaxKeyBytes = 1024;  // a metadata key
inline constexpr std::size_t kMaxArchitecture = 200;

// A metadata value: JSON null, none (what the metadata cannot hold: a
// GGUF u64 above INT64_MAX, a JSON array of mixed kinds or of objects), an
// integer, a real, a flag, a string, or a list of integers, reals or
// strings. A GGUF bool array, and a JSON array of flags, is a list of
// integers 0 and 1.
using MetaValue =
    std::variant<std::monostate, std::nullptr_t, std::int64_t, double, bool, std::string,
                 std::vector<std::int64_t>, std::vector<double>, std::vector<std::string>>;

// NOLINTBEGIN(readability-redundant-member-init)
struct MetaEntry {
  std::string key{};
  MetaValue value{};
  bool operator==(const MetaEntry&) const = default;
};

// A file of the checkpoint: its name (relative to the checkpoint: a GGUF's
// file name, a shard's), and, as its reader opened it, its absolute path
// (none for a checkpoint parsed from memory), size and identity.
struct SourceFile {
  std::string name{};
  std::filesystem::path path{};
  std::uint64_t bytes = 0;
  std::uint64_t device = 0;
  std::uint64_t inode = 0;
  ParsedPrefix parsed{};
  // When true, this kept document is a byte slice [subrange_offset, subrange_offset + bytes)
  // inside `path` (e.g. an asset tensor embedded in a split-pack safetensors file).
  std::uint64_t subrange_offset = 0;
  bool is_subrange = false;
  // When true, this file was resolved externally (e.g. shared DeepSeek-V4.1
  // Engram shards 47/48) outside the checkpoint directory and archive variant.
  bool external = false;
  std::optional<base::Sha256Digest> expected_sha256{};
  // When non-empty, synthesized derived metadata bytes (e.g. DSENGR01 token
  // map generated natively from tokenizer.json + config.json when absent).
  std::vector<std::byte> embedded_bytes{};
};

// A file a reader would have kept verbatim but left out because it
// resolves outside the checkpoint (files.h ResolvesInside): its name
// relative to the checkpoint, as the directory listed it (UTF-8 without
// control characters), and a static reason. Reported, never a refusal.
struct SkippedFile {
  std::string name{};
  std::string_view reason{};
};

struct SkippedTensor {
  std::string name{};
  std::uint32_t file = 0;
  std::string_view reason{};
  std::vector<std::uint64_t> dims{};
};

enum class CsfCodec : std::uint8_t { kNvfp4Csf, kMxfp4Csf };

struct CsfScaleInfo {
  CsfCodec codec = CsfCodec::kNvfp4Csf;
  std::optional<std::size_t> exceptions_tensor_index{};
  std::vector<std::uint32_t> exceptions{};
};

enum class AffinePackKind : std::uint8_t {
  kAwqCodes,
  kAwqZeros,
  kGptqCodes,
  kGptqZeros,
  kTransposeScales,
  kRowPackedCodes,
  kDeinterleaveRows,
  // A stacked table of `planes` planes of 2k rows of `n` elements (each
  // `scale_bytes` wide) whose rows interleave two halves (row 2i of the
  // first, row 2i + 1 of the second: a fused gate-and-up's w1 and w3),
  // written plane by plane as the first half's k rows then the second's:
  // the same bytes, reordered.
  kDeinterleavePlanes,
  // A g_idx (K I32 group indices) into the kInputOrder part of
  // format::Layout::kPermutedSplit: K U32, `input_order` itself.
  kInputOrder,
  // A stacked input-major byte table (ModelOpt's NVFP4 experts: codes
  // [planes, K / 2, N] and block scales [planes, K / 16, N], one plane a
  // matrix) transposed into output-major rows [planes, N, K / 2 or K / 16],
  // of the columns [col_begin, col_begin + cols_taken) of each plane (a
  // fused gate-and-up's half), optionally written in scale atoms. k is a
  // plane's input rows, n its input columns.
  kTransposePlanes,
  // One 4-byte F32 tensor scale of a stacked table, written `planes` times
  // (its one scalar for every expert, as the table's per-expert part).
  kBroadcastScalar,
};

struct AffinePackInfo {
  AffinePackKind kind = AffinePackKind::kAwqCodes;
  std::uint64_t k = 0;
  std::uint64_t n = 0;
  std::uint32_t group = 0;
  std::uint8_t bits = 4;
  std::uint8_t scale_bytes = 2;
  bool gptq_v1_offset = false;
  bool row_packed_zeros = false;
  bool odd_rows = false;
  // kTransposePlanes: matrices stacked, the columns taken from each (from
  // col_begin), and whether the output is whole 128-row scale atoms (the
  // routed-expert relayout, D-108).
  std::uint64_t planes = 1, col_begin = 0, cols_taken = 0;
  bool scale_atoms = false;
  std::optional<std::size_t> g_idx_tensor_index{};
  std::optional<base::Sha256Digest> g_idx_sha256{};
  // An act-order weight's input order (format::Layout::kPermutedSplit):
  // entry i the source input column stored at position i, from its g_idx
  // (GidxInputOrder). Codes routes store their K axis in this order; the
  // kInputOrder route checks its g_idx gives the same order and writes it.
  std::shared_ptr<const std::vector<std::uint32_t>> input_order{};
};

struct Extent {
  std::uint32_t file = 0;
  std::uint64_t offset = 0;  // in the file
  std::uint64_t bytes = 0;
  bool operator==(const Extent&) const = default;
};

struct Tensor {
  std::string name{};
  format::TensorFormat format{};  // the logical tensor's
  format::PartRole part = format::PartRole::kData;
  bool experts = false;  // every expert's matrix as one tensor (ne[2] experts)
  Extent extent{};
  // As the container writes it: a GGML type's encoding name or a
  // safetensors dtype, and its dimensions in the container's order (GGUF's
  // innermost first, safetensors' outermost first). The name is static
  // (a format or reader table's): it outlives every parser's own state.
  std::string_view dtype{};
  std::vector<std::uint64_t> dims{};
  // A small scale part may have a narrower physical source encoding than
  // its canonical logical format: F16/BF16 NVFP4 tensor scales and HF
  // block-FP8 block scales (`weight_scale_inv`) only; import emits an
  // authenticated, lossless conversion to canonical F32.
  std::optional<format::Encoding> scalar_storage{};
  std::optional<ScalarFold> scalar_fold{};
  // ScalarFold::kDivide: the source tensor (an index into the reader's
  // tensors) whose one F32 value divides each element, and that value's
  // bits, read when the import is planned (NVFP4 amax over ModelOpt's
  // outer_scale_denominator).
  std::optional<std::size_t> scalar_divisor_tensor{};
  std::optional<std::uint32_t> scalar_divisor{};
  // A tensor another's fold reads (its divisor): consumed, not imported.
  bool divisor = false;
  // Mistral 5 / NemoChonk master BF16 `.weight` + F32 power-of-two
  // `.qscale_weight` converted at import to block-32 MXFP8 (D-108 lossy
  // declared-quantization conversion, NOT a lossless relayout).
  bool mistral_bf16_mxfp8 = false;
  // Validated F32 power-of-two scale words accompanying a kCodes tensor when
  // mistral_bf16_mxfp8 is true (loaded during planning, used by PartRoutePlan).
  std::shared_ptr<const std::vector<std::uint32_t>> mistral_qscales{};
  // Mistral 5 / NemoChonk packed U8 MXFP4 routed experts (`w1`/`w2`,
  // `PackMxfp4RoutedExperts: true`) losslessly repacked via PackMxfp4Block
  // into Layout::kGgmlBlocks (`GGML_TYPE_MXFP4`, 17 B/block).
  bool mistral_mxfp4_packed = false;
  // Validated E8M0 scale bytes accompanying a kCodes tensor when
  // mistral_mxfp4_packed is true (in-memory for unit tests, or loaded lazily
  // from `mistral_mxfp4_scale_extent` in writer.cc to avoid holding ~2.9 GB in RAM).
  std::shared_ptr<const std::vector<std::uint8_t>> mistral_mxfp4_scales{};
  std::optional<Extent> mistral_mxfp4_scale_extent{};
  std::optional<CsfScaleInfo> csf{};
  std::optional<AffinePackInfo> affine_pack{};
  // When true, this tensor is a huge external row table (e.g. DeepSeek-V4.1
  // Engram `embed.{weight,scale}`) referenced in place rather than copied into
  // resident artifact shards.
  bool external_row_table = false;
};
// NOLINTEND(readability-redundant-member-init)

// Physical source bytes, validating any scalar-storage override separately
// from the canonical logical format. A missing result denotes invalid metadata.
std::optional<std::uint64_t> SourcePartBytes(const Tensor& tensor);

// Whether two tensors of one identical source extent may overlap: either is
// a pack whose halves read the same bytes (a deinterleave), or both transpose
// planes of one source (columns of one stacked run).
inline bool MaySharePayload(const Tensor& a, const Tensor& b) {
  const auto halves = [](const Tensor& t) {
    return t.affine_pack && t.affine_pack->kind == AffinePackKind::kDeinterleaveRows;
  };
  const auto planes = [](const Tensor& t) {
    return t.affine_pack && t.affine_pack->kind == AffinePackKind::kTransposePlanes;
  };
  const auto fitq_in_signs = [](const Tensor& t) {
    return (t.format.encoding == format::Encoding::kFitqTrellis ||
            t.format.encoding == format::Encoding::kTfq6) &&
           t.part == format::PartRole::kInputSigns;
  };
  const auto fp8_shared_scale = [](const Tensor& t) {
    return t.format.encoding == format::Encoding::kFp8Scaled &&
           t.part == format::PartRole::kBlockScales;
  };
  return halves(a) || halves(b) || (planes(a) && planes(b)) ||
         (fitq_in_signs(a) && fitq_in_signs(b)) || (fp8_shared_scale(a) && fp8_shared_scale(b));
}

// Whether a GPTQ g_idx companion tensor's bytes follow static group order
// (`g_idx[i] == i / group` for `0 <= i < k`).
bool HasStaticGidxOrder(std::span<const std::byte> bytes, std::uint64_t k, std::uint32_t group);

// The input order of an act-order g_idx (GPTQ desc_act, compressed-tensors
// actorder group): its K columns sorted stably by group, so stored
// position i holds source column order[i] and group i / group. Nullopt
// unless every entry is a group in [0, K / group) and each group holds
// exactly `group` columns (the static order gives the identity).
std::optional<std::vector<std::uint32_t>> GidxInputOrder(std::span<const std::byte> bytes,
                                                         std::uint64_t k, std::uint32_t group);

// A diffusers pipeline (container "diffusers"; readers/diffusers.h) is a
// checkpoint of components, each a checkpoint of its own with its role
// (D-089), and holds no tensors itself: its files are model_index.json
// and the files of its components that hold no weights (a scheduler's, a
// processor's), its metadata model_index.json's.
// NOLINTBEGIN(readability-redundant-member-init)
struct Checkpoint {
  // A pipeline component's role (model_index.json's name for it,
  // [a-z][a-z0-9_]{0,63}, also its directory); empty for any other.
  std::string role{};
  // "gguf", "safetensors", "mlx", "exl3" or "diffusers".
  std::string container{};
  // GGUF general.architecture; config.json model_type, or a diffusers
  // component's _class_name; a pipeline's model_index.json _class_name.
  std::string architecture{};
  // The recognized quantization ("modelopt NVFP4", "modelopt
  // MIXED_PRECISION", "mlx affine", "exl3"), or empty.
  std::string quantization{};
  std::vector<SourceFile> files{};
  std::vector<Tensor> tensors{};
  std::vector<MetaEntry> metadata{};     // sorted by key, keys unique
  std::vector<Checkpoint> components{};  // a pipeline's, sorted by role
  std::vector<SkippedTensor> skipped_tensors{};
  std::vector<SkippedFile> skipped{};  // a pipeline's, its components' included
  // NOLINTEND(readability-redundant-member-init)

  const Tensor* FindTensor(std::string_view name) const;
  const MetaValue* FindValue(std::string_view key) const;
  // Reads `out.size()` bytes of an extent's file at `offset` within the
  // extent (kBounds past it). The file is opened again for the read and
  // closed after it: kIo if it is no longer the file its reader read (by
  // device and inode), if it shrank, or for a checkpoint parsed from
  // memory.
  std::expected<void, Error> Read(const Extent& extent, std::uint64_t offset,
                                  std::span<std::byte> out) const;
};

// Whether text holds no control character (below 0x20, 0x7F, or C1's
// U+0080 to U+009F in UTF-8): what a tensor name and an architecture must
// be, besides UTF-8.
bool NoControlCharacters(std::string_view text);

// The parent of a flattened array element: `key` for `key.0`, `key.1`, ...
// (a reader flattens a small config array to its elements beside the whole
// list, readers/safetensors.h FlattenMetadata), so an element is classified
// as its parent is. None when the last dot-separated component is not all
// decimal digits, or `key` has no non-empty parent.
std::optional<std::string_view> FlattenedArrayParent(std::string_view key);

// The checkpoint as a mapping's source: every tensor's name, format, part
// and whether it is an expert array.
spec::Source SourceOf(const Checkpoint& checkpoint);

// The metadata a mapping can read: integers, reals, flags, strings and
// lists of integers or reals of at most spec::kMaxList values, under keys
// spec::IsSourceKey admits; everything else is left out.
std::vector<spec::SourceValue> ValuesOf(const Checkpoint& checkpoint);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_CHECKPOINT_H_
