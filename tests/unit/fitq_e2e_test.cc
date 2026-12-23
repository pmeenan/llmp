// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// End-to-end Chunk C3 test:
//   WriteIndexed (heterogeneous FITQ 1.0/2.0 ExpertArray)
//     -> Artifact::Open
//     -> ExpertSlabsOf (variable_stride = true)
//     -> LayOutSlab (variable-size VMM offsets)
//     -> execution::Registry + DecodeResidentSelectedSource()
//     -> Lower / Bind / Run for:
//          1) llmp.decode.grouped.fitq.tiles (mixed-code MoE vs CPU reference)
//          2) llmp.decode.vector.fitq.tiles  (M <= 16 GEMV vs CPU reference)
//          3) llmp.decode.matrix.fitq.tiles  (M > 16 MMA vs CPU reference)
//          4) llmp.decode.rows.fitq.rows     (short-ring d = 128 packedrow vs CPU reference)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/sha256.h"
#include "engine/expert_slab.h"
#include "engine/paged_weights.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/fitq.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/indexed_parts.h"
#include "import/writer.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/selected_operation.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/selected_grouped.h"
#include "kernels/decode/selected_source.h"
#include "kernels/reference/decode_fitq.h"
#include "providers/device_runtime.h"
#include "spec/spec.h"

namespace llmp::kernels::decode {
namespace {

using format::AffineScale;
using format::Encoding;
using format::FitqCode;
using format::Layout;
using format::PartRole;
namespace ref = kernels::reference::fitq;
namespace ex = execution;

struct Rng {
  std::uint32_t s = 0xC3F17001U;
  std::uint32_t Next() {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
  }
  float Uniform(float lo, float hi) {
    return lo + (hi - lo) * (static_cast<float>(Next() & 0xFFFFFFU) / 16777216.0F);
  }
};

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  std::size_t count = 0;
  explicit DeviceBuf(std::size_t n) : count(n) {
    if (n > 0) {
      EXPECT_EQ(cudaMalloc(&ptr, n * sizeof(T)), cudaSuccess);
    }
  }
  ~DeviceBuf() {
    if (ptr) cudaFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  void Upload(std::span<const T> data) {
    if (!data.empty()) {
      ASSERT_EQ(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess);
    }
  }
  void Zero() {
    if (count > 0) ASSERT_EQ(cudaMemset(ptr, 0, count * sizeof(T)), cudaSuccess);
  }
  std::vector<T> Download() const {
    std::vector<T> out(count);
    if (count > 0) {
      EXPECT_EQ(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    return out;
  }
};

struct HandleStore {
  std::vector<std::unique_ptr<TensorFacts>> facts;
  TensorRef Make(TensorFacts f) {
    auto p = std::make_unique<TensorFacts>(f);
    const void* raw = p.get();
    facts.push_back(std::move(p));
    return TensorRef(raw, +[](const void* h) { return *static_cast<const TensorFacts*>(h); });
  }
};

TensorFacts DenseFacts(StorageType type, std::uint64_t elem_bytes, std::array<std::int64_t, 4> ne,
                       void* data) {
  TensorFacts f{};
  f.type = type;
  f.ne = ne;
  f.nb[0] = elem_bytes;
  f.nb[1] = f.nb[0] * static_cast<std::uint64_t>(ne[0]);
  f.nb[2] = f.nb[1] * static_cast<std::uint64_t>(ne[1]);
  f.nb[3] = f.nb[2] * static_cast<std::uint64_t>(ne[2]);
  f.data = data;
  f.bytes = f.nb[3] * static_cast<std::uint64_t>(ne[3]);
  f.elements = static_cast<std::int64_t>(ne[0] * ne[1] * ne[2] * ne[3]);
  f.row_bytes = f.nb[1];
  f.element_bytes = elem_bytes;
  f.contiguous = true;
  f.current = true;
  f.extent = f.bytes;
  return f;
}

TensorFacts ByteSpanFacts(std::uint64_t bytes, void* data) {
  TensorFacts f{};
  f.type = StorageType::kI8;
  f.ne = {static_cast<std::int64_t>(bytes), 1, 1, 1};
  f.nb = {1, bytes, bytes, bytes};
  f.data = data;
  f.bytes = bytes;
  f.elements = static_cast<std::int64_t>(bytes);
  f.row_bytes = bytes;
  f.element_bytes = 1;
  f.contiguous = true;
  f.current = true;
  f.extent = bytes;
  return f;
}

float MaxAbsDiff(std::span<const float> a, std::span<const float> b) {
  EXPECT_EQ(a.size(), b.size());
  float m = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_TRUE(std::isfinite(a[i])) << "non-finite gpu output at " << i;
    EXPECT_TRUE(std::isfinite(b[i])) << "non-finite ref output at " << i;
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

float MaxAbsVal(std::span<const float> a) {
  float m = 0.0F;
  for (float v : a) {
    EXPECT_TRUE(std::isfinite(v));
    m = std::max(m, std::fabs(v));
  }
  return m;
}

void AssertAllFinite(std::span<const float> a, std::string_view label) {
  for (std::size_t i = 0; i < a.size(); ++i) {
    ASSERT_TRUE(std::isfinite(a[i])) << label << " non-finite at " << i;
  }
}

bool A16MatVecRef(FitqCode code, std::size_t n, std::size_t k, bool input_major, float unit,
                  AffineScale scale_dtype, std::size_t rot_in, std::size_t rot_out,
                  std::span<const std::byte> codes, std::span<const std::byte> s_row,
                  std::span<const std::uint32_t> in_signs, std::span<const std::uint32_t> out_signs,
                  std::span<const float> x, std::span<float> y) {
  std::vector<float> x_rot(x.begin(), x.end());
  if (!ref::ApplyInputRotation(x_rot, rot_in, in_signs)) return false;
  std::vector<float> w_rot(n * k);
  if (code == FitqCode::kPlain8) {
    std::vector<std::uint8_t> u8(codes.size());
    std::memcpy(u8.data(), codes.data(), codes.size());
    if (!ref::DecodePlain8Rotated(n, k, scale_dtype, u8, s_row, w_rot)) return false;
  } else {
    if (!ref::DecodeMatrixRotated(code, n, k, input_major, unit, scale_dtype, codes, s_row, w_rot))
      return false;
  }
  for (std::size_t r = 0; r < n; ++r) {
    float acc = 0.0F;
    for (std::size_t c = 0; c < k; ++c) acc += w_rot[r * k + c] * x_rot[c];
    y[r] = acc;
  }
  return ref::ApplyOutputRotationInverse(y, rot_out, out_signs);
}

TEST(FitqE2eTest, RegistryContainsOnlyExpectedFitqDeclarations) {
  auto source = DecodeResidentSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const auto impls = (*source)->Implementations();
  std::vector<std::string> fitq_names;
  for (const auto& impl : impls) {
    if (impl.name.find("fitq") != std::string::npos) {
      fitq_names.push_back(impl.name);
    }
  }
  std::ranges::sort(fitq_names);
  const std::vector<std::string> expected{
      "llmp.decode.grouped.fitq.tiles", "llmp.decode.grouped_glu.fitq.tiles",
      "llmp.decode.matrix.fitq.tiles",  "llmp.decode.rows.fitq.rows",
      "llmp.decode.vector.fitq.tiles",
  };
  EXPECT_EQ(fitq_names, expected);

  // Routed GroupedSelectedSource must not expose grouped.fitq.tiles or grouped_glu.fitq.tiles
  // (resident-only).
  auto routed = GroupedSelectedSource();
  ASSERT_TRUE(routed) << routed.error();
  for (const auto& impl : (*routed)->Implementations()) {
    EXPECT_NE(impl.name, "llmp.decode.grouped.fitq.tiles");
    EXPECT_NE(impl.name, "llmp.decode.grouped_glu.fitq.tiles");
  }

  // Verify capability gating (no SKU or arch==121 lock-in) & row invariance flags.
  for (const auto& impl : impls) {
    if (impl.name == "llmp.decode.matrix.fitq.tiles") {
      EXPECT_EQ(impl.capability->device.needs, ex::kInt8Mma | ex::kBf16Mma);
      EXPECT_EQ(impl.capability->shape.min_rows, 17U);
      EXPECT_FALSE(impl.capability->row_invariant);
    } else if (impl.name == "llmp.decode.vector.fitq.tiles") {
      EXPECT_EQ(impl.capability->device.needs, ex::kDp4a);
      EXPECT_GE(impl.capability->shape.max_rows, 17U);
      EXPECT_TRUE(impl.capability->row_invariant);
    } else if (impl.name == "llmp.decode.grouped.fitq.tiles") {
      EXPECT_EQ(impl.capability->device.needs, ex::kDp4a);
    } else if (impl.name == "llmp.decode.grouped_glu.fitq.tiles") {
      EXPECT_EQ(impl.capability->device.needs, ex::kDp4a);
      EXPECT_EQ(impl.capability->shape.min_rows, 1U);
      EXPECT_EQ(impl.capability->shape.k_multiple, 16U);
      EXPECT_EQ(impl.capability->shape.n_multiple, 16U);
    } else if (impl.name == "llmp.decode.rows.fitq.rows") {
      EXPECT_EQ(impl.capability->device.needs, 0U);
      EXPECT_EQ(impl.capability->shape.k_multiple, 32U);
    }
  }

  // Verify planner selection across rows 1, 8, 12 (policy.vector_rows=8 gap), 16, 17
  // for both row_invariant=false and row_invariant=true.
  auto reg = ex::Registry::Create(impls);
  ASSERT_TRUE(reg) << reg.error().detail;
  format::TensorFormat w_fmt{};
  w_fmt.encoding = Encoding::kFitqTrellis;
  w_fmt.layout = Layout::kFitqTiles;
  w_fmt.shape = ir::ShapeOf({256, 128});
  w_fmt.stacked = 1;
  w_fmt.params.fitq_code = FitqCode::kT4;
  w_fmt.params.fitq_scale = AffineScale::kF32;
  w_fmt.params.rot_in = 128;
  w_fmt.params.rot_out = 64;
  w_fmt.params.unit_bits = std::bit_cast<std::uint32_t>(0.04F);
  const std::uint32_t full_features = ex::FeaturesForArch(121);
  auto select_for = [&](std::uint64_t rows, bool row_invariant,
                        std::uint64_t vector_rows) -> std::string {
    std::array<ex::OperandFormat, 3> ops{{
        {.operand = 0,
         .stacked = 1,
         .encoding = w_fmt.encoding,
         .layout = w_fmt.layout,
         .params = w_fmt.params,
         .ne = w_fmt.shape.ne},
        {.operand = 1,
         .encoding = Encoding::kF32,
         .layout = Layout::kDense,
         .ne = {256, rows, 1, 1}},
        {.operand = ex::kOutputOperand,
         .encoding = Encoding::kF32,
         .layout = Layout::kDense,
         .ne = {128, rows, 1, 1}},
    }};
    ex::CapabilityQuery q{};
    q.op = ir::Primitive(ir::Op::kMatMul);
    q.arch = 121;
    q.features = full_features;
    q.rows = rows;
    q.k = 256;
    q.n = 128;
    q.row_invariant = row_invariant;
    q.policy.vector_rows = vector_rows;
    q.operands = ops;
    const auto picked = ex::BestCandidate(*reg, q);
    return picked ? reg->at(*picked).name : std::string{};
  };
  EXPECT_EQ(select_for(1, false, 8), "llmp.decode.vector.fitq.tiles");
  EXPECT_EQ(select_for(8, false, 8), "llmp.decode.vector.fitq.tiles");
  EXPECT_EQ(select_for(12, false, 8), "llmp.decode.vector.fitq.tiles");
  EXPECT_EQ(select_for(16, false, 8), "llmp.decode.vector.fitq.tiles");
  EXPECT_EQ(select_for(17, false, 8), "llmp.decode.matrix.fitq.tiles");
  EXPECT_EQ(select_for(1, true, 8), "llmp.decode.vector.fitq.tiles");
  EXPECT_EQ(select_for(16, true, 8), "llmp.decode.vector.fitq.tiles");
  EXPECT_EQ(select_for(17, true, 8), "llmp.decode.vector.fitq.tiles");
}

TEST(FitqE2eTest, MixedCodeArtifactWriteReopenSlabAndPlannedExecution) {
  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev) << dev.error().detail;
  const auto stream_id = dev->execution->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  const auto stream = dev->execution->Submission(*stream_id);
  ASSERT_TRUE(stream) << stream.error().detail;

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 128;
  constexpr std::uint16_t kRotIn = 128;
  constexpr std::uint16_t kRotOut = 64;
  constexpr std::uint32_t kExperts = 4;
  constexpr std::uint32_t kTokens = 3;
  constexpr std::uint32_t kUsed = 2;
  const std::array<FitqCode, kExperts> codes{FitqCode::kT2, FitqCode::kT4, FitqCode::kFq3p5,
                                             FitqCode::kPlain8};
  const std::array<float, kExperts> units{0.05F, 0.04F, 0.03F, 1.0F};

  Rng rng;
  const auto tmp = std::filesystem::temp_directory_path() / "llmp-fitq-e2e-test";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);
  const auto src_path = tmp / "synthetic.fitq";
  const auto store_dir = tmp / "store";

  // Build synthetic raw payload bytes for 4 heterogeneous experts.
  std::vector<std::byte> raw;
  auto append_bytes = [&](std::span<const std::byte> b) -> std::uint64_t {
    while ((raw.size() % 16U) != 0U) raw.push_back(std::byte{0});
    const std::uint64_t off = raw.size();
    raw.insert(raw.end(), b.begin(), b.end());
    return off;
  };

  struct ExpData {
    std::vector<std::byte> code_bytes;
    std::vector<float> s_row;
    std::vector<std::uint32_t> in_signs;
    std::vector<std::uint32_t> out_signs;
    format::TensorFormat fmt;
    std::uint64_t off_codes = 0, off_scales = 0, off_in = 0, off_out = 0;
  };
  std::vector<ExpData> exps(kExperts);
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    auto& ed = exps[e];
    ed.fmt.encoding = Encoding::kFitqTrellis;
    ed.fmt.layout = Layout::kFitqTiles;
    ed.fmt.shape = ir::ShapeOf({kK, kN});
    ed.fmt.stacked = 1;
    ed.fmt.params.fitq_code = codes[e];
    ed.fmt.params.fitq_scale = AffineScale::kF32;
    ed.fmt.params.rot_in = kRotIn;
    ed.fmt.params.rot_out = kRotOut;
    ed.fmt.params.unit_bits =
        codes[e] == FitqCode::kPlain8 ? 0U : std::bit_cast<std::uint32_t>(units[e]);
    ed.fmt.params.fitq_input_major = false;
    ed.fmt.params.fitq_a16_only = false;
    ed.fmt.params.fitq_a8_block_size = 0;

    const auto cb = codes[e] == FitqCode::kPlain8 ? *format::FitqPlain8Bytes(kK, kN)
                                                  : *format::FitqTileStreamBytes(codes[e], kK, kN);
    ed.code_bytes.resize(cb);
    for (std::size_t i = 0; i < cb; ++i) ed.code_bytes[i] = std::byte(rng.Next() & 0xFFU);
    ed.s_row.resize(kN);
    for (auto& v : ed.s_row) v = rng.Uniform(0.5F, 1.5F);
    ed.in_signs.resize(kK / 32);
    for (auto& v : ed.in_signs) v = rng.Next();
    ed.out_signs.resize(kN / 32);
    for (auto& v : ed.out_signs) v = rng.Next();

    ed.off_codes = append_bytes(ed.code_bytes);
    ed.off_scales = append_bytes(std::as_bytes(std::span(ed.s_row)));
    ed.off_in = append_bytes(std::as_bytes(std::span(ed.in_signs)));
    ed.off_out = append_bytes(std::as_bytes(std::span(ed.out_signs)));
  }

  // Write the synthetic raw source file.
  {
    std::ofstream ofs(src_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    ASSERT_TRUE(ofs.good());
  }

  // Build import::Checkpoint + IndexedPartPlan for a single heterogeneous 4-expert MoE projection.
  import::Checkpoint ckpt;
  ckpt.container = "fitq";
  ckpt.architecture = "qwen4exp";
  struct stat st{};
  ASSERT_EQ(::stat(src_path.c_str(), &st), 0);
  import::SourceFile sf;
  sf.name = "synthetic.fitq";
  sf.path = src_path.string();
  sf.bytes = raw.size();
  sf.device = static_cast<std::uint64_t>(st.st_dev);
  sf.inode = static_cast<std::uint64_t>(st.st_ino);
  sf.parsed = {.bytes = raw.size(), .sha256 = base::Sha256().Update(raw).Finish()};
  ckpt.files.push_back(std::move(sf));

  auto push_tensor = [&](std::string name, std::uint64_t off, std::uint64_t bytes,
                         const format::TensorFormat& fmt, PartRole role) -> std::uint32_t {
    import::Tensor t;
    t.name = std::move(name);
    t.dtype = "U8";
    t.dims = {static_cast<std::uint64_t>(kN), static_cast<std::uint64_t>(kK)};
    t.extent = {.file = 0, .offset = off, .bytes = bytes};
    t.format = fmt;
    t.part = role;
    const auto idx = static_cast<std::uint32_t>(ckpt.tensors.size());
    ckpt.tensors.push_back(std::move(t));
    return idx;
  };

  std::vector<std::uint32_t> code_ids, scale_ids, in_ids, out_ids;
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    const auto& ed = exps[e];
    code_ids.push_back(push_tensor("blk.0.ffn_down." + std::to_string(e) + ".codes", ed.off_codes,
                                   ed.code_bytes.size(), ed.fmt, PartRole::kCodes));
    scale_ids.push_back(push_tensor("blk.0.ffn_down." + std::to_string(e) + ".scales",
                                    ed.off_scales, ed.s_row.size() * 4, ed.fmt,
                                    PartRole::kBlockScales));
    in_ids.push_back(push_tensor("blk.0.ffn_down." + std::to_string(e) + ".in_signs", ed.off_in,
                                 ed.in_signs.size() * 4, ed.fmt, PartRole::kInputSigns));
    out_ids.push_back(push_tensor("blk.0.ffn_down." + std::to_string(e) + ".out_signs", ed.off_out,
                                  ed.out_signs.size() * 4, ed.fmt, PartRole::kOutputSigns));
  }

  std::vector<import::SourceDisposition> disps(ckpt.tensors.size());
  for (auto& d : disps) d = {.kind = import::SourceDispositionKind::kRouted, .rule = 0};

  std::vector<format::TensorFormat> slice_formats;
  slice_formats.reserve(kExperts);
  for (std::uint32_t e = 0; e < kExperts; ++e) slice_formats.push_back(exps[e].fmt);
  auto out_fmt = exps[0].fmt;
  out_fmt.shape = ir::ShapeOf({kK, kN, kExperts});

  std::array<import::TensorAssembly, 1> outputs{{
      {.name = "blk.0.ffn_down.weight",
       .format = out_fmt,
       .parts = {{.part = PartRole::kCodes,
                  .kind = import::PartAssemblyKind::kMatrices,
                  .sources = code_ids},
                 {.part = PartRole::kBlockScales,
                  .kind = import::PartAssemblyKind::kMatrices,
                  .sources = scale_ids},
                 {.part = PartRole::kInputSigns,
                  .kind = import::PartAssemblyKind::kMatrices,
                  .sources = in_ids},
                 {.part = PartRole::kOutputSigns,
                  .kind = import::PartAssemblyKind::kMatrices,
                  .sources = out_ids}},
       .slice_formats = std::move(slice_formats)},
  }};

  auto bound = import::IndexedPartPlan::Bound(ckpt, outputs);
  ASSERT_TRUE(bound) << bound.error().reason;
  auto part_plan = import::IndexedPartPlan::Make(std::move(ckpt), outputs, disps, *bound);
  ASSERT_TRUE(part_plan) << part_plan.error().reason;

  spec::Source canonical;
  canonical.architecture = "qwen4exp";
  spec::ModelSpec model;
  model.stages.push_back(spec::Stage{
      .name = "target", .role = spec::StageRole::kTarget, .artifact = 0, .context = 256});
  spec::Stage drafter;
  drafter.name = "drafter";
  drafter.role = spec::StageRole::kDrafter;
  drafter.artifact = 1;
  drafter.context = 256;
  spec::ComponentRef comp;
  comp.kind = "ffn.moe";
  spec::Layer layer;
  std::vector<import::NormalizedPartBinding> bindings;
  const std::array<std::tuple<std::string, std::string, PartRole>, 4> role_names{{
      {"down_codes", "blk.0.ffn_down.weight.codes", PartRole::kCodes},
      {"down_in_signs", "blk.0.ffn_down.weight.in_signs", PartRole::kInputSigns},
      {"down_out_signs", "blk.0.ffn_down.weight.out_signs", PartRole::kOutputSigns},
      {"down_scales", "blk.0.ffn_down.weight.scales", PartRole::kBlockScales},
  }};
  for (std::uint32_t i = 0; i < 4; ++i) {
    const auto& [role_name, tensor_name, part_role] = role_names[i];
    bindings.push_back({.output = 0, .part = part_role});
    auto fmt3 = exps[0].fmt;
    fmt3.shape = ir::ShapeOf({kK, kN, kExperts});
    canonical.tensors.push_back(
        {.name = tensor_name, .format = fmt3, .part = part_role, .experts = true});
    comp.weights.push_back(spec::WeightBinding{
        .role = role_name, .tensor = tensor_name, .part = part_role, .experts = true});
  }
  layer.components.push_back(std::move(comp));
  drafter.layers.push_back(std::move(layer));
  model.stages.push_back(std::move(drafter));
  ASSERT_TRUE(spec::Validate(model)) << spec::Validate(model).error();

  import::WriteOptions wopts;
  wopts.store = store_dir;
  wopts.build = "fitq-e2e-test";
  wopts.check_free_space = false;
  wopts.metadata_bytes = 512ULL << 20;
  auto written = import::publication_detail::WriteIndexed(*part_plan, canonical, model, raw.size(),
                                                          bindings, {}, {}, {}, wopts);
  ASSERT_TRUE(written) << written.error().reason << ": " << written.error().detail.view();

  // Reopen the published artifact and verify heterogeneous ExpertArray metadata.
  auto opened = artifact::Artifact::Open(written->path);
  ASSERT_TRUE(opened) << opened.error().ToString();
  const auto arrays = opened->expert_arrays();
  ASSERT_EQ(arrays.size(), 4U);
  for (const auto& arr : arrays) {
    ASSERT_TRUE(arr.is_heterogeneous()) << arr.name;
    ASSERT_EQ(arr.count, kExperts);
    ASSERT_EQ(arr.slices.size(), kExperts);
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      EXPECT_EQ(arr.slice_format_at(e).params.fitq_code, codes[e]);
    }
  }

  // ExpertSlabsOf + LayOutSlab with variable-size per-expert strides!
  auto slabs = engine::ExpertSlabsOf(*opened, 16);
  ASSERT_TRUE(slabs) << slabs.error();
  ASSERT_EQ(slabs->slabs.size(), 1U);
  for (bool vs : slabs->variable_stride) EXPECT_TRUE(vs);
  const auto& slab_spec = slabs->slabs[0];
  ASSERT_EQ(slab_spec.strides.size(), kExperts);

  std::vector<std::uint32_t> shard_ids(kExperts);
  std::vector<std::uint64_t> file_offsets(kExperts);
  std::vector<std::uint64_t> stored_bytes(kExperts);
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    const auto& grp = opened->groups()[slab_spec.first_group + e];
    shard_ids[e] = grp.shard;
    file_offsets[e] = grp.offset.value();
    stored_bytes[e] = grp.stored.value();
  }
  auto laid = engine::LayOutSlab(shard_ids, file_offsets, stored_bytes, slab_spec.strides, 16);
  ASSERT_TRUE(laid) << laid.error();
  ASSERT_EQ(laid->offsets.size(), kExperts);

  // Materialize the slab on GPU using LayOutSlab's exact variable-size offsets.
  std::uint64_t slab_bytes = 0;
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    slab_bytes = std::max(slab_bytes, laid->offsets[e] + stored_bytes[e]);
  }
  std::vector<std::byte> host_slab(slab_bytes, std::byte{0});
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    const auto& grp = opened->groups()[slab_spec.first_group + e];
    const auto& sh = opened->shards()[grp.shard];
    std::ifstream ifs(written->path / sh.path, std::ios::binary);
    ASSERT_TRUE(ifs.is_open());
    ifs.seekg(static_cast<std::streamoff>(sh.data_offset.value() + grp.offset.value()));
    ifs.read(reinterpret_cast<char*>(host_slab.data() + laid->offsets[e]),
             static_cast<std::streamsize>(grp.stored.value()));
    ASSERT_TRUE(ifs.good());
  }
  DeviceBuf<std::byte> d_slab(slab_bytes);
  d_slab.Upload(host_slab);

  // Build DecodeResidentSelectedSource & verify registry resolution.
  auto source = DecodeResidentSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  DeviceBuf<std::byte> d_persist(std::max<std::uint64_t>(256ULL, persist_bytes));
  const SelectedWorkspace persist_ws{
      .base = persist_bytes > 0 ? reinterpret_cast<std::uint64_t>(d_persist.ptr) : 0ULL,
      .bytes = persist_bytes};
  const auto impls = (*source)->Implementations();
  auto registry = ex::Registry::Create(impls);
  ASSERT_TRUE(registry) << registry.error().detail;
  const auto find_impl = [&](std::string_view name) -> const ex::Implementation* {
    const auto idx = registry->Find(name);
    return idx ? &registry->at(*idx) : nullptr;
  };
  const auto* grouped_impl = find_impl("llmp.decode.grouped.fitq.tiles");
  ASSERT_NE(grouped_impl, nullptr);

  // Prepare routed inputs: tokens=3, used=2 -> pairs=6 (expert 2 unused, expert 1 repeated).
  std::vector<float> x(kTokens * kK);
  for (auto& v : x) v = rng.Uniform(-1.0F, 1.0F);
  const std::vector<std::int32_t> ids{0, 1, 1, 3, 0, 3};
  DeviceBuf<float> d_x(x.size());
  DeviceBuf<std::int32_t> d_ids(ids.size());
  DeviceBuf<float> d_y(kTokens * kUsed * kN);
  d_x.Upload(x);
  d_ids.Upload(ids);
  d_y.Zero();

  // Build SelectedOperand with relative SelectedExpertSlice offsets matching LayOutSlab.
  HandleStore handles;
  std::vector<SelectedPart> w_parts;
  for (const auto& arr : arrays) {
    std::uint64_t min_off = UINT64_MAX;
    std::uint64_t max_end = 0;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      const std::uint64_t off = laid->offsets[e] + arr.slice_offset(e).value();
      const std::uint64_t rd = arr.slice_readable_at(e).value();
      min_off = std::min(min_off, off);
      max_end = std::max(max_end, off + rd);
    }
    std::vector<SelectedExpertSlice> rel;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      const std::uint64_t off = laid->offsets[e] + arr.slice_offset(e).value();
      rel.push_back(SelectedExpertSlice{.offset = off - min_off,
                                        .bytes = arr.slice_bytes_at(e).value(),
                                        .readable = arr.slice_readable_at(e).value(),
                                        .format = arr.slice_format_at(e)});
    }
    w_parts.push_back(
        SelectedPart{.role = arr.part,
                     .tensor = handles.Make(ByteSpanFacts(max_end - min_off, d_slab.ptr + min_off)),
                     .expert_slices = std::move(rel)});
  }

  ir::TensorDesc w_desc{};
  w_desc.format = exps[0].fmt;
  w_desc.format.shape = ir::ShapeOf({kK, kN, kExperts});
  w_desc.nb = {1, 1, 1, 1};
  ir::TensorDesc x_desc{};
  x_desc.format = {
      .encoding = Encoding::kF32, .layout = Layout::kDense, .shape = ir::ShapeOf({kK, 1, kTokens})};
  x_desc.nb = {4, 4 * kK, 4 * kK, 4 * kK * kTokens};
  ir::TensorDesc ids_desc{};
  ids_desc.format = {
      .encoding = Encoding::kI32, .layout = Layout::kDense, .shape = ir::ShapeOf({kUsed, kTokens})};
  ids_desc.nb = {4, 4 * kUsed, 4 * kUsed * kTokens, 4 * kUsed * kTokens};
  ir::TensorDesc y_desc{};
  y_desc.format = {.encoding = Encoding::kF32,
                   .layout = Layout::kDense,
                   .shape = ir::ShapeOf({kN, kUsed, kTokens})};
  y_desc.nb = {4, 4 * kN, 4 * kN * kUsed, 4 * kN * kUsed * kTokens};

  const std::array<SelectedOperand, 3> inputs{{
      SelectedOperand{.id = ir::TensorId{0},
                      .desc = w_desc,
                      .tensor = {},
                      .parts = std::move(w_parts),
                      .expert_weight = ir::WeightRef{.stage = 0, .layer = 0, .expert_array = true}},
      SelectedOperand{
          .id = ir::TensorId{1},
          .desc = x_desc,
          .tensor = handles.Make(DenseFacts(StorageType::kF32, 4, {kK, 1, kTokens, 1}, d_x.ptr)),
          .parts = {}},
      SelectedOperand{.id = ir::TensorId{2},
                      .desc = ids_desc,
                      .tensor = handles.Make(
                          DenseFacts(StorageType::kI32, 4, {kUsed, kTokens, 1, 1}, d_ids.ptr)),
                      .parts = {}},
  }};
  const std::array<SelectedOperand, 1> outs{{
      SelectedOperand{.id = ir::TensorId{3},
                      .desc = y_desc,
                      .tensor = handles.Make(
                          DenseFacts(StorageType::kF32, 4, {kN, kUsed, kTokens, 1}, d_y.ptr)),
                      .parts = {}},
  }};
  ir::Node node{};
  node.key = ir::Primitive(ir::Op::kMatMulId);
  node.nsrc = 3;
  node.nout = 1;

  auto call = (*source)->Lower(*grouped_impl, node, inputs, outs);
  ASSERT_TRUE(call) << call.error().detail;
  auto launch = (*source)->Launch(0, *dev->execution, *stream_id, persist_ws);
  ASSERT_TRUE(launch) << launch.error().detail;
  const std::uint64_t scratch_need = ((*call)->scratch_bytes() + 255ULL) & ~255ULL;
  DeviceBuf<std::byte> d_scratch(scratch_need);
  auto bound_call =
      (*call)->Bind(*grouped_impl, **launch,
                    SelectedWorkspace{.base = reinterpret_cast<std::uint64_t>(d_scratch.ptr),
                                      .bytes = scratch_need});
  ASSERT_TRUE(bound_call) << bound_call.error().detail;
  auto ran = (*bound_call)->Run(*stream);
  ASSERT_TRUE(ran) << ran.error().detail;
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Compare every (token, slot) output against exact CPU reference!
  const auto y_gpu = d_y.Download();
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    for (std::uint32_t u = 0; u < kUsed; ++u) {
      const auto e = static_cast<std::uint32_t>(ids[t * kUsed + u]);
      const auto& ed = exps[e];
      std::vector<float> y_ref(kN);
      const std::span<const float> x_row(x.data() + t * kK, kK);
      const bool ref_ok = ref::A8MatVec(
          codes[e], kN, kK, false, units[e], AffineScale::kF32, kRotIn, kRotOut, 0, ed.code_bytes,
          std::as_bytes(std::span(ed.s_row)), ed.in_signs, ed.out_signs, x_row, y_ref);
      ASSERT_TRUE(ref_ok);
      const auto got = std::span<const float>(y_gpu).subspan((t * kUsed + u) * kN, kN);
      AssertAllFinite(got, "mixed_grouped");
      const float scale = std::max(1.0F, MaxAbsVal(y_ref));
      EXPECT_LT(MaxAbsDiff(got, y_ref), 1e-3F * scale) << "t=" << t << " u=" << u << " e=" << e;
    }
  }

  std::filesystem::remove_all(tmp);
}

TEST(FitqE2eTest, GroupedSharedInSignsMixedA16ValidationAndGraphCapture) {
  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev) << dev.error().detail;
  const auto stream_id = dev->execution->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  const auto stream = dev->execution->Submission(*stream_id);
  ASSERT_TRUE(stream) << stream.error().detail;

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 128;
  constexpr std::uint16_t kRotIn = 128;
  constexpr std::uint16_t kRotOut = 64;
  constexpr std::uint32_t kExperts = 4;
  constexpr std::uint32_t kTokens = 2;
  constexpr std::uint32_t kUsed = 2;
  const std::array<FitqCode, kExperts> codes{FitqCode::kT2, FitqCode::kT4, FitqCode::kFq3p5,
                                             FitqCode::kPlain8};
  const std::array<float, kExperts> units{0.05F, 0.04F, 0.03F, 1.0F};
  const std::array<bool, kExperts> a16_flags{false, true, false, true};

  Rng rng{0x5A17BEEFU};
  std::vector<std::byte> buf;
  auto push_aligned = [&](std::span<const std::byte> b, std::size_t align = 16) -> std::uint64_t {
    while ((buf.size() % align) != 0U) buf.push_back(std::byte{0});
    const std::uint64_t off = buf.size();
    buf.insert(buf.end(), b.begin(), b.end());
    return off;
  };

  // Single SHARED in_signs buffer across all 4 experts (regression test for P0-1!).
  std::vector<std::uint32_t> shared_in(kK / 32);
  for (auto& v : shared_in) v = rng.Next() | 0x55AA00FFU;
  const std::uint64_t shared_in_off = push_aligned(std::as_bytes(std::span(shared_in)));

  struct Exp {
    std::vector<std::byte> codes;
    std::vector<float> s_row;
    std::vector<std::uint32_t> out_signs;
    format::TensorFormat fmt;
    std::uint64_t off_codes = 0, off_scales = 0, off_out = 0;
  };
  std::vector<Exp> exps(kExperts);
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    auto& ed = exps[e];
    ed.fmt.encoding = Encoding::kFitqTrellis;
    ed.fmt.layout = Layout::kFitqTiles;
    ed.fmt.shape = ir::ShapeOf({kK, kN});
    ed.fmt.stacked = 1;
    ed.fmt.params.fitq_code = codes[e];
    ed.fmt.params.fitq_scale = AffineScale::kF32;
    ed.fmt.params.rot_in = kRotIn;
    ed.fmt.params.rot_out = kRotOut;
    ed.fmt.params.unit_bits =
        codes[e] == FitqCode::kPlain8 ? 0U : std::bit_cast<std::uint32_t>(units[e]);
    ed.fmt.params.fitq_a16_only = a16_flags[e];
    const auto cb = codes[e] == FitqCode::kPlain8 ? *format::FitqPlain8Bytes(kK, kN)
                                                  : *format::FitqTileStreamBytes(codes[e], kK, kN);
    ed.codes.resize(cb);
    for (auto& b : ed.codes) b = std::byte(rng.Next() & 0xFFU);
    ed.s_row.resize(kN);
    for (auto& v : ed.s_row) v = rng.Uniform(0.5F, 1.5F);
    ed.out_signs.resize(kN / 32);
    for (auto& v : ed.out_signs) v = rng.Next();
    ed.off_codes = push_aligned(ed.codes);
    ed.off_scales = push_aligned(std::as_bytes(std::span(ed.s_row)));
    ed.off_out = push_aligned(std::as_bytes(std::span(ed.out_signs)));
  }

  DeviceBuf<std::byte> d_buf(buf.size());
  d_buf.Upload(buf);

  std::vector<float> x(kTokens * kK);
  for (auto& v : x) v = rng.Uniform(-1.0F, 1.0F);
  const std::vector<std::int32_t> ids{0, 1, 2, 3};
  DeviceBuf<float> d_x(x.size());
  DeviceBuf<std::int32_t> d_ids(ids.size());
  DeviceBuf<float> d_y(kTokens * kUsed * kN);
  d_x.Upload(x);
  d_ids.Upload(ids);
  d_y.Zero();

  auto source = DecodeResidentSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  DeviceBuf<std::byte> d_persist(std::max<std::uint64_t>(256ULL, persist_bytes));
  const SelectedWorkspace persist_ws{
      .base = persist_bytes > 0 ? reinterpret_cast<std::uint64_t>(d_persist.ptr) : 0ULL,
      .bytes = persist_bytes};
  auto reg = ex::Registry::Create((*source)->Implementations());
  ASSERT_TRUE(reg) << reg.error().detail;
  const auto gidx = reg->Find("llmp.decode.grouped.fitq.tiles");
  ASSERT_TRUE(gidx);
  const auto& grouped_impl = reg->at(*gidx);

  auto make_part = [&](HandleStore& handles, PartRole role, auto offset_fn) -> SelectedPart {
    std::uint64_t min_off = UINT64_MAX;
    std::uint64_t max_end = 0;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      const auto [off, bytes] = offset_fn(e);
      min_off = std::min(min_off, off);
      max_end = std::max(max_end, off + bytes);
    }
    std::vector<SelectedExpertSlice> rel;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      const auto [off, bytes] = offset_fn(e);
      rel.push_back(
          {.offset = off - min_off, .bytes = bytes, .readable = bytes, .format = exps[e].fmt});
    }
    return {.role = role,
            .tensor = handles.Make(ByteSpanFacts(max_end - min_off, d_buf.ptr + min_off)),
            .expert_slices = std::move(rel)};
  };

  auto run_bind = [&](std::vector<SelectedPart> w_parts) {
    HandleStore handles;
    ir::TensorDesc w_desc{};
    w_desc.format = exps[0].fmt;
    w_desc.format.shape = ir::ShapeOf({kK, kN, kExperts});
    w_desc.nb = {1, 1, 1, 1};
    ir::TensorDesc x_desc{};
    x_desc.format = {.encoding = Encoding::kF32,
                     .layout = Layout::kDense,
                     .shape = ir::ShapeOf({kK, 1, kTokens})};
    x_desc.nb = {4, 4 * kK, 4 * kK, 4 * kK * kTokens};
    ir::TensorDesc ids_desc{};
    ids_desc.format = {.encoding = Encoding::kI32,
                       .layout = Layout::kDense,
                       .shape = ir::ShapeOf({kUsed, kTokens})};
    ids_desc.nb = {4, 4 * kUsed, 4 * kUsed * kTokens, 4 * kUsed * kTokens};
    ir::TensorDesc y_desc{};
    y_desc.format = {.encoding = Encoding::kF32,
                     .layout = Layout::kDense,
                     .shape = ir::ShapeOf({kN, kUsed, kTokens})};
    y_desc.nb = {4, 4 * kN, 4 * kN * kUsed, 4 * kN * kUsed * kTokens};
    std::array<SelectedOperand, 3> inputs{{
        {.id = ir::TensorId{0},
         .desc = w_desc,
         .parts = std::move(w_parts),
         .expert_weight = ir::WeightRef{.stage = 0, .layer = 0, .expert_array = true}},
        {.id = ir::TensorId{1},
         .desc = x_desc,
         .tensor = handles.Make(DenseFacts(StorageType::kF32, 4, {kK, 1, kTokens, 1}, d_x.ptr)),
         .parts = {}},
        {.id = ir::TensorId{2},
         .desc = ids_desc,
         .tensor =
             handles.Make(DenseFacts(StorageType::kI32, 4, {kUsed, kTokens, 1, 1}, d_ids.ptr)),
         .parts = {}},
    }};
    std::array<SelectedOperand, 1> outs{{
        {.id = ir::TensorId{3},
         .desc = y_desc,
         .tensor = handles.Make(DenseFacts(StorageType::kF32, 4, {kN, kUsed, kTokens, 1}, d_y.ptr)),
         .parts = {}},
    }};
    ir::Node node{};
    node.key = ir::Primitive(ir::Op::kMatMulId);
    node.nsrc = 3;
    node.nout = 1;
    auto call = (*source)->Lower(grouped_impl, node, inputs, outs);
    EXPECT_TRUE(call) << call.error().detail;
    auto launch = (*source)->Launch(0, *dev->execution, *stream_id, persist_ws);
    EXPECT_TRUE(launch) << launch.error().detail;
    const std::uint64_t need = ((*call)->scratch_bytes() + 255ULL) & ~255ULL;
    auto scratch = std::make_unique<DeviceBuf<std::byte>>(need);
    auto bound = (*call)->Bind(
        grouped_impl, **launch,
        SelectedWorkspace{.base = reinterpret_cast<std::uint64_t>(scratch->ptr), .bytes = need});
    return std::make_tuple(std::move(call), std::move(launch), std::move(scratch), std::move(bound),
                           std::move(handles));
  };

  HandleStore valid_handles;
  std::vector<SelectedPart> valid_parts{
      make_part(
          valid_handles, PartRole::kCodes,
          [&](std::uint32_t e) { return std::pair{exps[e].off_codes, exps[e].codes.size()}; }),
      make_part(
          valid_handles, PartRole::kBlockScales,
          [&](std::uint32_t e) { return std::pair{exps[e].off_scales, exps[e].s_row.size() * 4}; }),
      make_part(valid_handles, PartRole::kInputSigns,
                [&](std::uint32_t) { return std::pair{shared_in_off, shared_in.size() * 4}; }),
      make_part(valid_handles, PartRole::kOutputSigns,
                [&](std::uint32_t e) {
                  return std::pair{exps[e].off_out, exps[e].out_signs.size() * 4};
                }),
  };

  // Negative checks (P0-2): misaligned codes pointer, cross-part scale mismatch, overlap.
  {
    HandleStore bad_h;
    auto bad_parts = valid_parts;
    bad_parts[0].tensor =
        bad_h.Make(ByteSpanFacts(bad_parts[0].tensor.facts().bytes, d_buf.ptr + 1));
    auto res = run_bind(std::move(bad_parts));
    EXPECT_FALSE(std::get<3>(res));
  }
  {
    auto bad_parts = valid_parts;
    // Mutate fitq_code on scales slice (same byte size, so Parts() passes and
    // Bind()'s cross-part consistency check catches it).
    bad_parts[1].expert_slices[0].format.params.fitq_code = FitqCode::kT4;
    auto res = run_bind(std::move(bad_parts));
    EXPECT_FALSE(std::get<3>(res));
  }
  {
    auto bad_parts = valid_parts;
    bad_parts[0].expert_slices[1].offset = bad_parts[0].expert_slices[0].offset + 16;
    auto res = run_bind(std::move(bad_parts));
    EXPECT_FALSE(std::get<3>(res));
  }

  // Clone before moving for pure all-A8 shared-in_signs regression check (P1-2: mixed_a16=false).
  auto all_a8_parts = valid_parts;
  for (auto& part : all_a8_parts) {
    for (auto& sl : part.expert_slices) sl.format.params.fitq_a16_only = false;
  }

  // Valid bind with shared in_signs + mixed A8/A16.
  auto [call, launch, scratch, bound, call_handles] = run_bind(std::move(valid_parts));
  ASSERT_TRUE(bound) << bound.error().detail;

  // Capture MUST succeed before any eager Run() or BeforeReplay() (XM3c),
  // while BeforeReplay() inside capture MUST refuse.
  auto* const cuda_stream = static_cast<cudaStream_t>(stream->handle);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
  auto refused_before_replay = (*launch)->BeforeReplay();
  EXPECT_FALSE(refused_before_replay);
  auto captured_run = (*bound)->Run(*stream);
  ASSERT_TRUE(captured_run) << captured_run.error().detail;
  ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
  cudaGraphExec_t graph_exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);

  // Now upload persistent descriptors via BeforeReplay() outside capture, and replay!
  auto ready = (*launch)->BeforeReplay();
  ASSERT_TRUE(ready) << ready.error().detail;

  for (int replay = 0; replay < 2; ++replay) {
    d_y.Zero();
    ASSERT_EQ(cudaGraphLaunch(graph_exec, cuda_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto y_gpu = d_y.Download();
    AssertAllFinite(y_gpu, "shared_in_mixed_a16");
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::uint32_t u = 0; u < kUsed; ++u) {
        const auto e = static_cast<std::uint32_t>(ids[t * kUsed + u]);
        const auto& ed = exps[e];
        std::vector<float> y_ref(kN);
        const std::span<const float> x_row(x.data() + t * kK, kK);
        const bool ok =
            a16_flags[e]
                ? A16MatVecRef(codes[e], kN, kK, false, units[e], AffineScale::kF32, kRotIn,
                               kRotOut, ed.codes, std::as_bytes(std::span(ed.s_row)), shared_in,
                               ed.out_signs, x_row, y_ref)
                : ref::A8MatVec(codes[e], kN, kK, false, units[e], AffineScale::kF32, kRotIn,
                                kRotOut, 0, ed.codes, std::as_bytes(std::span(ed.s_row)), shared_in,
                                ed.out_signs, x_row, y_ref);
        ASSERT_TRUE(ok);
        const auto got = std::span<const float>(y_gpu).subspan((t * kUsed + u) * kN, kN);
        const float tol = (a16_flags[e] ? 1e-4F : 1e-3F) * std::max(1.0F, MaxAbsVal(y_ref));
        EXPECT_LT(MaxAbsDiff(got, y_ref), tol)
            << "replay=" << replay << " t=" << t << " u=" << u << " e=" << e;
      }
    }
  }
  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);

  // Pure all-A8 with shared in_signs (mixed_a16 == false, per_expert_in_signs == false):
  // directly exercises the shared-rotation path reading op.in_signs (P0-1 regression).
  {
    auto [c8, l8, s8, b8, h8] = run_bind(std::move(all_a8_parts));
    ASSERT_TRUE(b8) << b8.error().detail;
    d_y.Zero();
    auto ran = (*b8)->Run(*stream);
    ASSERT_TRUE(ran) << ran.error().detail;
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto y_gpu = d_y.Download();
    AssertAllFinite(y_gpu, "shared_in_all_a8");
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::uint32_t u = 0; u < kUsed; ++u) {
        const auto e = static_cast<std::uint32_t>(ids[t * kUsed + u]);
        const auto& ed = exps[e];
        std::vector<float> y_ref(kN);
        ASSERT_TRUE(ref::A8MatVec(codes[e], kN, kK, false, units[e], AffineScale::kF32, kRotIn,
                                  kRotOut, 0, ed.codes, std::as_bytes(std::span(ed.s_row)),
                                  shared_in, ed.out_signs,
                                  std::span<const float>(x.data() + t * kK, kK), y_ref));
        const auto got = std::span<const float>(y_gpu).subspan((t * kUsed + u) * kN, kN);
        const float tol = 1e-3F * std::max(1.0F, MaxAbsVal(y_ref));
        EXPECT_LT(MaxAbsDiff(got, y_ref), tol) << "all_a8 t=" << t << " u=" << u << " e=" << e;
      }
    }
  }
}

TEST(FitqE2eTest, VectorMatrixRowInvarianceAndRowsThroughLowerBindRun) {
  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev) << dev.error().detail;
  const auto stream_id = dev->execution->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  const auto stream = dev->execution->Submission(*stream_id);
  ASSERT_TRUE(stream) << stream.error().detail;

  auto source = DecodeResidentSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  DeviceBuf<std::byte> d_persist(std::max<std::uint64_t>(256ULL, persist_bytes));
  const SelectedWorkspace persist_ws{
      .base = persist_bytes > 0 ? reinterpret_cast<std::uint64_t>(d_persist.ptr) : 0ULL,
      .bytes = persist_bytes};
  auto reg = ex::Registry::Create((*source)->Implementations());
  ASSERT_TRUE(reg) << reg.error().detail;
  const auto find = [&](std::string_view name) -> const ex::Implementation& {
    const auto idx = reg->Find(name);
    EXPECT_TRUE(idx.has_value()) << name;
    return reg->at(*idx);
  };

  Rng rng{0xF170C302U};

  // 1) vector.fitq.tiles (rows=1, 16, 17 forced GEMV) and matrix.fitq.tiles (rows=17 MMA).
  {
    constexpr std::uint64_t kK = 256;
    constexpr std::uint64_t kN = 128;
    constexpr std::uint16_t kRotIn = 128;
    constexpr std::uint16_t kRotOut = 64;
    constexpr FitqCode kCode = FitqCode::kT4;
    constexpr float kUnit = 0.04F;
    format::TensorFormat fmt{};
    fmt.encoding = Encoding::kFitqTrellis;
    fmt.layout = Layout::kFitqTiles;
    fmt.shape = ir::ShapeOf({kK, kN});
    fmt.stacked = 1;
    fmt.params.fitq_code = kCode;
    fmt.params.fitq_scale = AffineScale::kF32;
    fmt.params.rot_in = kRotIn;
    fmt.params.rot_out = kRotOut;
    fmt.params.unit_bits = std::bit_cast<std::uint32_t>(kUnit);

    std::vector<std::byte> codes(*format::FitqTileStreamBytes(kCode, kK, kN));
    for (auto& b : codes) b = std::byte(rng.Next() & 0xFFU);
    std::vector<float> s_row(kN);
    for (auto& v : s_row) v = rng.Uniform(0.5F, 1.5F);
    std::vector<std::uint32_t> in_signs(kK / 32), out_signs(kN / 32);
    for (auto& v : in_signs) v = rng.Next();
    for (auto& v : out_signs) v = rng.Next();

    DeviceBuf<std::byte> d_codes(codes.size());
    DeviceBuf<float> d_scales(s_row.size());
    DeviceBuf<std::uint32_t> d_in(in_signs.size()), d_out(out_signs.size());
    d_codes.Upload(codes);
    d_scales.Upload(s_row);
    d_in.Upload(in_signs);
    d_out.Upload(out_signs);

    std::vector<float> x17(17 * kK);
    for (auto& v : x17) v = rng.Uniform(-1.0F, 1.0F);
    DeviceBuf<float> d_x(x17.size());
    d_x.Upload(x17);

    auto run_linear = [&](std::string_view impl_name, std::uint64_t rows) -> std::vector<float> {
      DeviceBuf<float> d_y(rows * kN);
      d_y.Zero();
      HandleStore h;
      ir::TensorDesc w_desc{};
      w_desc.format = fmt;
      w_desc.nb = {1, 1, 1, 1};
      ir::TensorDesc x_desc{};
      x_desc.format = {
          .encoding = Encoding::kF32, .layout = Layout::kDense, .shape = ir::ShapeOf({kK, rows})};
      x_desc.nb = {4, 4 * kK, 4 * kK * rows, 4 * kK * rows};
      ir::TensorDesc y_desc{};
      y_desc.format = {
          .encoding = Encoding::kF32, .layout = Layout::kDense, .shape = ir::ShapeOf({kN, rows})};
      y_desc.nb = {4, 4 * kN, 4 * kN * rows, 4 * kN * rows};
      std::array<SelectedPart, 4> w_parts{{
          {.role = PartRole::kCodes, .tensor = h.Make(ByteSpanFacts(codes.size(), d_codes.ptr))},
          {.role = PartRole::kBlockScales,
           .tensor = h.Make(ByteSpanFacts(s_row.size() * 4, d_scales.ptr))},
          {.role = PartRole::kInputSigns,
           .tensor = h.Make(ByteSpanFacts(in_signs.size() * 4, d_in.ptr))},
          {.role = PartRole::kOutputSigns,
           .tensor = h.Make(ByteSpanFacts(out_signs.size() * 4, d_out.ptr))},
      }};
      std::array<SelectedOperand, 2> inputs{{
          {.id = ir::TensorId{0},
           .desc = w_desc,
           .parts = std::vector<SelectedPart>(w_parts.begin(), w_parts.end())},
          {.id = ir::TensorId{1},
           .desc = x_desc,
           .tensor = h.Make(DenseFacts(StorageType::kF32, 4,
                                       {kK, static_cast<std::int64_t>(rows), 1, 1}, d_x.ptr)),
           .parts = {}},
      }};
      std::array<SelectedOperand, 1> outs{{
          {.id = ir::TensorId{2},
           .desc = y_desc,
           .tensor = h.Make(DenseFacts(StorageType::kF32, 4,
                                       {kN, static_cast<std::int64_t>(rows), 1, 1}, d_y.ptr)),
           .parts = {}},
      }};
      ir::Node node{};
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      node.nout = 1;
      const auto& impl = find(impl_name);
      auto call = (*source)->Lower(impl, node, inputs, outs);
      EXPECT_TRUE(call) << impl_name << ": " << call.error().detail;
      EXPECT_EQ((*call)->launches(), rows == 1 ? 4U : 3U);
      auto launch = (*source)->Launch(0, *dev->execution, *stream_id, persist_ws);
      EXPECT_TRUE(launch) << impl_name << ": " << launch.error().detail;
      const std::uint64_t need = ((*call)->scratch_bytes() + 255ULL) & ~255ULL;
      DeviceBuf<std::byte> d_scratch(need);
      auto bound = (*call)->Bind(
          impl, **launch,
          SelectedWorkspace{.base = reinterpret_cast<std::uint64_t>(d_scratch.ptr), .bytes = need});
      EXPECT_TRUE(bound) << impl_name << ": " << bound.error().detail;
      auto ran = (*bound)->Run(*stream);
      EXPECT_TRUE(ran) << impl_name << ": " << ran.error().detail;
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      auto out = d_y.Download();
      AssertAllFinite(out, impl_name);
      return out;
    };

    const auto y_vec1 = run_linear("llmp.decode.vector.fitq.tiles", 1);
    const auto y_vec16 = run_linear("llmp.decode.vector.fitq.tiles", 16);
    const auto y_vec17 = run_linear("llmp.decode.vector.fitq.tiles", 17);
    const auto y_mat17 = run_linear("llmp.decode.matrix.fitq.tiles", 17);

    // Exact bit-for-bit row invariance on vector.fitq.tiles across 1, 16, and 17 rows!
    EXPECT_EQ(MaxAbsDiff(y_vec1, std::span<const float>(y_vec16).first(kN)), 0.0F);
    EXPECT_EQ(MaxAbsDiff(y_vec1, std::span<const float>(y_vec17).first(kN)), 0.0F);
    EXPECT_EQ(MaxAbsDiff(y_vec16, std::span<const float>(y_vec17).first(16 * kN)), 0.0F);

    for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{16}}) {
      std::vector<float> y_ref(kN);
      ASSERT_TRUE(ref::A8MatVec(kCode, kN, kK, false, kUnit, AffineScale::kF32, kRotIn, kRotOut, 0,
                                codes, std::as_bytes(std::span(s_row)), in_signs, out_signs,
                                std::span<const float>(x17).subspan(r * kK, kK), y_ref));
      const float tol = 1e-3F * std::max(1.0F, MaxAbsVal(y_ref));
      if (r == 0) EXPECT_LT(MaxAbsDiff(y_vec1, y_ref), tol);
      EXPECT_LT(MaxAbsDiff(std::span<const float>(y_vec17).subspan(r * kN, kN), y_ref), tol)
          << "vec17 row=" << r;
      EXPECT_LT(MaxAbsDiff(std::span<const float>(y_mat17).subspan(r * kN, kN), y_ref), tol)
          << "mat17 row=" << r;
    }
  }

  // 2) llmp.decode.rows.fitq.rows (short-ring d = 128 packedrow).
  {
    constexpr std::uint64_t kD = 128;
    constexpr std::uint64_t kTableRows = 4;
    constexpr FitqCode kCode = FitqCode::kT4;
    constexpr float kUnit = 0.05F;
    format::TensorFormat fmt{};
    fmt.encoding = Encoding::kFitqTrellis;
    fmt.layout = Layout::kSplit;
    fmt.shape = ir::ShapeOf({kD, kTableRows});
    fmt.stacked = 1;
    fmt.params.fitq_code = kCode;
    fmt.params.fitq_scale = AffineScale::kF16;
    fmt.params.unit_bits = std::bit_cast<std::uint32_t>(kUnit);

    const auto code_bytes = *format::FitqPackedRowStreamBytes(kCode, kD, kTableRows);
    const std::size_t row_words = (code_bytes / kTableRows) / 4;
    std::vector<std::uint32_t> codes(code_bytes / 4);
    for (auto& w : codes) w = rng.Next();
    std::vector<std::uint16_t> scales(kTableRows);
    for (auto& s : scales) s = __half_as_ushort(__float2half(rng.Uniform(0.25F, 1.25F)));
    const std::vector<std::int32_t> ids{2, 0, 3};

    DeviceBuf<std::uint32_t> d_codes(codes.size());
    DeviceBuf<std::uint16_t> d_scales(scales.size());
    DeviceBuf<std::int32_t> d_ids(ids.size());
    DeviceBuf<float> d_out(ids.size() * kD);
    d_codes.Upload(codes);
    d_scales.Upload(scales);
    d_ids.Upload(ids);
    d_out.Zero();

    HandleStore h;
    ir::TensorDesc w_desc{};
    w_desc.format = fmt;
    w_desc.nb = {1, 1, 1, 1};
    ir::TensorDesc ids_desc{};
    ids_desc.format = {
        .encoding = Encoding::kI32, .layout = Layout::kDense, .shape = ir::ShapeOf({ids.size()})};
    ids_desc.nb = {4, 4 * ids.size(), 4 * ids.size(), 4 * ids.size()};
    ir::TensorDesc y_desc{};
    y_desc.format = {.encoding = Encoding::kF32,
                     .layout = Layout::kDense,
                     .shape = ir::ShapeOf({kD, ids.size()})};
    y_desc.nb = {4, 4 * kD, 4 * kD * ids.size(), 4 * kD * ids.size()};
    std::array<SelectedPart, 2> w_parts{{
        {.role = PartRole::kCodes, .tensor = h.Make(ByteSpanFacts(code_bytes, d_codes.ptr))},
        {.role = PartRole::kBlockScales,
         .tensor = h.Make(ByteSpanFacts(scales.size() * 2, d_scales.ptr))},
    }};
    std::array<SelectedOperand, 2> inputs{{
        {.id = ir::TensorId{0},
         .desc = w_desc,
         .parts = std::vector<SelectedPart>(w_parts.begin(), w_parts.end())},
        {.id = ir::TensorId{1},
         .desc = ids_desc,
         .tensor = h.Make(DenseFacts(StorageType::kI32, 4,
                                     {static_cast<std::int64_t>(ids.size()), 1, 1, 1}, d_ids.ptr)),
         .parts = {}},
    }};
    std::array<SelectedOperand, 1> outs{{
        {.id = ir::TensorId{2},
         .desc = y_desc,
         .tensor = h.Make(DenseFacts(StorageType::kF32, 4,
                                     {kD, static_cast<std::int64_t>(ids.size()), 1, 1}, d_out.ptr)),
         .parts = {}},
    }};
    ir::Node node{};
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;
    const auto& impl = find("llmp.decode.rows.fitq.rows");
    auto call = (*source)->Lower(impl, node, inputs, outs);
    ASSERT_TRUE(call) << call.error().detail;
    auto launch = (*source)->Launch(0, *dev->execution, *stream_id, persist_ws);
    ASSERT_TRUE(launch) << launch.error().detail;
    auto bound = (*call)->Bind(impl, **launch, {});
    ASSERT_TRUE(bound) << bound.error().detail;
    ASSERT_TRUE((*bound)->Run(*stream));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto out = d_out.Download();
    AssertAllFinite(out, "fitq_rows");
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::vector<float> y_ref(kD);
      const auto r = static_cast<std::size_t>(ids[i]);
      ASSERT_TRUE(ref::DecodePackedRow(
          kCode, std::span<const std::uint32_t>(codes).subspan(r * row_words, row_words), kD, kUnit,
          scales[r], y_ref));
      EXPECT_LT(MaxAbsDiff(std::span<const float>(out).subspan(i * kD, kD), y_ref), 1e-5F);
    }
  }

  // 3) int8_sym_row_group through llmp.decode.rows.affine.split.
  {
    constexpr std::uint64_t kD = 128;
    constexpr std::uint64_t kTableRows = 4;
    format::TensorFormat fmt{};
    fmt.encoding = Encoding::kAffine;
    fmt.layout = Layout::kSplit;
    fmt.shape = ir::ShapeOf({kD, kTableRows});
    fmt.stacked = 1;
    fmt.params.bits = 8;
    fmt.params.group = kD;
    fmt.params.scale = AffineScale::kF16;
    fmt.params.zero_point = true;
    fmt.params.symmetric = true;

    std::vector<std::uint8_t> codes(kTableRows * kD);
    for (auto& c : codes) c = static_cast<std::uint8_t>(rng.Next() & 0xFFU);
    std::vector<std::uint16_t> scales(kTableRows);
    for (auto& s : scales) s = __half_as_ushort(__float2half(rng.Uniform(0.1F, 0.5F)));
    const std::vector<std::int32_t> ids{1, 3};

    DeviceBuf<std::uint8_t> d_codes(codes.size());
    DeviceBuf<std::uint16_t> d_scales(scales.size());
    DeviceBuf<std::int32_t> d_ids(ids.size());
    DeviceBuf<float> d_out(ids.size() * kD);
    d_codes.Upload(codes);
    d_scales.Upload(scales);
    d_ids.Upload(ids);
    d_out.Zero();

    HandleStore h;
    ir::TensorDesc w_desc{};
    w_desc.format = fmt;
    w_desc.nb = {1, 1, 1, 1};
    ir::TensorDesc ids_desc{};
    ids_desc.format = {
        .encoding = Encoding::kI32, .layout = Layout::kDense, .shape = ir::ShapeOf({ids.size()})};
    ids_desc.nb = {4, 4 * ids.size(), 4 * ids.size(), 4 * ids.size()};
    ir::TensorDesc y_desc{};
    y_desc.format = {.encoding = Encoding::kF32,
                     .layout = Layout::kDense,
                     .shape = ir::ShapeOf({kD, ids.size()})};
    y_desc.nb = {4, 4 * kD, 4 * kD * ids.size(), 4 * kD * ids.size()};
    std::array<SelectedPart, 2> w_parts{{
        {.role = PartRole::kCodes, .tensor = h.Make(ByteSpanFacts(codes.size(), d_codes.ptr))},
        {.role = PartRole::kBlockScales,
         .tensor = h.Make(ByteSpanFacts(scales.size() * 2, d_scales.ptr))},
    }};
    std::array<SelectedOperand, 2> inputs{{
        {.id = ir::TensorId{0},
         .desc = w_desc,
         .parts = std::vector<SelectedPart>(w_parts.begin(), w_parts.end())},
        {.id = ir::TensorId{1},
         .desc = ids_desc,
         .tensor = h.Make(DenseFacts(StorageType::kI32, 4,
                                     {static_cast<std::int64_t>(ids.size()), 1, 1, 1}, d_ids.ptr)),
         .parts = {}},
    }};
    std::array<SelectedOperand, 1> outs{{
        {.id = ir::TensorId{2},
         .desc = y_desc,
         .tensor = h.Make(DenseFacts(StorageType::kF32, 4,
                                     {kD, static_cast<std::int64_t>(ids.size()), 1, 1}, d_out.ptr)),
         .parts = {}},
    }};
    ir::Node node{};
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;
    const auto& impl = find("llmp.decode.rows.affine.split");
    auto call = (*source)->Lower(impl, node, inputs, outs);
    ASSERT_TRUE(call) << call.error().detail;
    auto launch = (*source)->Launch(0, *dev->execution, *stream_id, persist_ws);
    ASSERT_TRUE(launch) << launch.error().detail;
    auto bound = (*call)->Bind(impl, **launch, {});
    ASSERT_TRUE(bound) << bound.error().detail;
    ASSERT_TRUE((*bound)->Run(*stream));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto out = d_out.Download();
    AssertAllFinite(out, "int8_sym_row_group");
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::vector<float> y_ref(kD);
      const auto r = static_cast<std::size_t>(ids[i]);
      ASSERT_TRUE(ref::DecodeInt8Row(std::span<const std::uint8_t>(codes).subspan(r * kD, kD),
                                     scales[r], y_ref));
      EXPECT_LT(MaxAbsDiff(std::span<const float>(out).subspan(i * kD, kD), y_ref), 1e-5F);
    }
  }
}

TEST(FitqE2eTest, MultiBlockRowInvarianceAndGroupedGluCudaGraph) {
  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev) << dev.error().detail;
  const auto stream_id = dev->execution->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  const auto stream = dev->execution->Submission(*stream_id);
  ASSERT_TRUE(stream) << stream.error().detail;
  auto cuda_stream = static_cast<cudaStream_t>(stream->handle);

  auto source = DecodeResidentSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  DeviceBuf<std::byte> d_persist(std::max<std::uint64_t>(256ULL, persist_bytes));
  const SelectedWorkspace persist_ws{
      .base = persist_bytes > 0 ? reinterpret_cast<std::uint64_t>(d_persist.ptr) : 0ULL,
      .bytes = persist_bytes};
  auto reg = ex::Registry::Create((*source)->Implementations());
  ASSERT_TRUE(reg) << reg.error().detail;
  const auto find = [&](std::string_view name) -> const ex::Implementation& {
    const auto idx = reg->Find(name);
    EXPECT_TRUE(idx.has_value()) << name;
    return reg->at(*idx);
  };

  Rng rng{0xF170C401U};

  // 1) Multi-block bit-exact (0.0F) row invariance for a8_block_size = 64, 128 on BOTH trellis
  // (kFq4) and kPlain8, comparing rows=1 (Split-K) vs rows=3 (sequential).
  for (const FitqCode code : {FitqCode::kFq4, FitqCode::kPlain8}) {
    for (const std::uint16_t blk : {std::uint16_t{64}, std::uint16_t{128}}) {
      constexpr std::uint64_t kK = 256;
      constexpr std::uint64_t kN = 128;
      constexpr std::uint16_t kRotIn = 128;
      constexpr std::uint16_t kRotOut = 128;
      const bool imaj = code != FitqCode::kPlain8;
      format::TensorFormat fmt{};
      fmt.encoding = Encoding::kFitqTrellis;
      fmt.layout = Layout::kFitqTiles;
      fmt.shape = ir::ShapeOf({kK, kN});
      fmt.stacked = 1;
      fmt.params.fitq_code = code;
      fmt.params.fitq_scale = AffineScale::kF32;
      fmt.params.fitq_input_major = imaj;
      fmt.params.fitq_a8_block_size = blk;
      fmt.params.rot_in = kRotIn;
      fmt.params.rot_out = kRotOut;
      fmt.params.unit_bits = code == FitqCode::kPlain8 ? 0U : std::bit_cast<std::uint32_t>(0.04F);

      const auto code_bytes = code == FitqCode::kPlain8
                                  ? *format::FitqPlain8Bytes(kK, kN)
                                  : *format::FitqTileStreamBytes(code, kK, kN);
      std::vector<std::byte> codes(code_bytes);
      for (auto& b : codes) b = std::byte(rng.Next() & 0xFFU);
      std::vector<float> s_row(kN);
      for (auto& v : s_row) v = rng.Uniform(0.5F, 1.5F);
      std::vector<std::uint32_t> in_signs(kK / 32), out_signs(kN / 32);
      for (auto& v : in_signs) v = rng.Next();
      for (auto& v : out_signs) v = rng.Next();
      std::vector<float> x3(3 * kK);
      for (auto& v : x3) v = rng.Uniform(-1.0F, 1.0F);

      DeviceBuf<std::byte> d_codes(codes.size());
      DeviceBuf<float> d_scales(s_row.size());
      DeviceBuf<std::uint32_t> d_in(in_signs.size()), d_out(out_signs.size());
      DeviceBuf<float> d_x(x3.size());
      d_codes.Upload(codes);
      d_scales.Upload(s_row);
      d_in.Upload(in_signs);
      d_out.Upload(out_signs);
      d_x.Upload(x3);

      auto run_vec = [&](std::uint64_t rows) -> std::vector<float> {
        DeviceBuf<float> d_y(rows * kN);
        d_y.Zero();
        HandleStore h;
        ir::TensorDesc w_desc{};
        w_desc.format = fmt;
        w_desc.nb = {1, 1, 1, 1};
        ir::TensorDesc x_desc{};
        x_desc.format = {
            .encoding = Encoding::kF32, .layout = Layout::kDense, .shape = ir::ShapeOf({kK, rows})};
        x_desc.nb = {4, 4 * kK, 4 * kK * rows, 4 * kK * rows};
        ir::TensorDesc y_desc{};
        y_desc.format = {
            .encoding = Encoding::kF32, .layout = Layout::kDense, .shape = ir::ShapeOf({kN, rows})};
        y_desc.nb = {4, 4 * kN, 4 * kN * rows, 4 * kN * rows};
        std::array<SelectedPart, 4> w_parts{{
            {.role = PartRole::kCodes, .tensor = h.Make(ByteSpanFacts(codes.size(), d_codes.ptr))},
            {.role = PartRole::kBlockScales,
             .tensor = h.Make(ByteSpanFacts(s_row.size() * 4, d_scales.ptr))},
            {.role = PartRole::kInputSigns,
             .tensor = h.Make(ByteSpanFacts(in_signs.size() * 4, d_in.ptr))},
            {.role = PartRole::kOutputSigns,
             .tensor = h.Make(ByteSpanFacts(out_signs.size() * 4, d_out.ptr))},
        }};
        std::array<SelectedOperand, 2> inputs{{
            {.id = ir::TensorId{0},
             .desc = w_desc,
             .parts = std::vector<SelectedPart>(w_parts.begin(), w_parts.end())},
            {.id = ir::TensorId{1},
             .desc = x_desc,
             .tensor = h.Make(DenseFacts(StorageType::kF32, 4,
                                         {kK, static_cast<std::int64_t>(rows), 1, 1}, d_x.ptr)),
             .parts = {}},
        }};
        std::array<SelectedOperand, 1> outs{{
            {.id = ir::TensorId{2},
             .desc = y_desc,
             .tensor = h.Make(DenseFacts(StorageType::kF32, 4,
                                         {kN, static_cast<std::int64_t>(rows), 1, 1}, d_y.ptr)),
             .parts = {}},
        }};
        ir::Node node{};
        node.key = ir::Primitive(ir::Op::kMatMul);
        node.nsrc = 2;
        node.nout = 1;
        const auto& impl = find("llmp.decode.vector.fitq.tiles");
        auto call = (*source)->Lower(impl, node, inputs, outs);
        EXPECT_TRUE(call) << call.error().detail;
        EXPECT_EQ((*call)->launches(), rows == 1 ? 3U : 2U);
        auto launch = (*source)->Launch(0, *dev->execution, *stream_id, persist_ws);
        EXPECT_TRUE(launch) << launch.error().detail;
        const std::uint64_t need = ((*call)->scratch_bytes() + 255ULL) & ~255ULL;
        DeviceBuf<std::byte> d_scratch(need);
        auto bound =
            (*call)->Bind(impl, **launch,
                          SelectedWorkspace{.base = reinterpret_cast<std::uint64_t>(d_scratch.ptr),
                                            .bytes = need});
        EXPECT_TRUE(bound) << bound.error().detail;
        EXPECT_TRUE((*bound)->Run(*stream));
        EXPECT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        return d_y.Download();
      };

      const auto y1 = run_vec(1);
      const auto y3 = run_vec(3);
      EXPECT_EQ(MaxAbsDiff(y1, std::span<const float>(y3).first(kN)), 0.0F)
          << "code=" << static_cast<int>(code) << " blk=" << blk;
    }
  }

  // 2) llmp.decode.grouped_glu.fitq.tiles Lower/Bind/Run + CUDA graph capture & replay.
  {
    constexpr std::uint32_t kExperts = 3;
    constexpr std::uint32_t kTokens = 1;
    constexpr std::uint32_t kUsed = 2;
    constexpr std::uint64_t kK = 128;
    constexpr std::uint64_t kN = 128;
    constexpr std::uint16_t kRotIn = 128;
    constexpr std::uint16_t kRotOut = 128;
    constexpr std::uint16_t kBlk = 128;
    const std::array<FitqCode, kExperts> g_codes = {FitqCode::kFq4, FitqCode::kFq3p5,
                                                    FitqCode::kFq4p5};
    const std::array<FitqCode, kExperts> u_codes = {FitqCode::kFq3p5, FitqCode::kFq4,
                                                    FitqCode::kFq4};
    struct DevExp {
      std::vector<std::byte> codes;
      std::vector<float> s_row;
      std::vector<std::uint32_t> in_signs;
      std::vector<std::uint32_t> out_signs;
      float unit = 0.04F;
      std::unique_ptr<DeviceBuf<std::byte>> d_codes;
      std::unique_ptr<DeviceBuf<float>> d_srow;
      std::unique_ptr<DeviceBuf<std::uint32_t>> d_in, d_out;
    };
    auto make_exps = [&](const std::array<FitqCode, kExperts>& cs) {
      std::vector<DevExp> out(kExperts);
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        auto& ed = out[e];
        ed.codes.resize(*format::FitqTileStreamBytes(cs[e], kK, kN));
        for (auto& b : ed.codes) b = std::byte(rng.Next() & 0xFFU);
        ed.s_row.resize(kN);
        for (auto& v : ed.s_row) v = rng.Uniform(0.5F, 1.5F);
        ed.in_signs.resize(kK / 32);
        ed.out_signs.resize(kN / 32);
        for (auto& v : ed.in_signs) v = rng.Next();
        for (auto& v : ed.out_signs) v = rng.Next();
        ed.unit = rng.Uniform(0.02F, 0.06F);
        ed.d_codes = std::make_unique<DeviceBuf<std::byte>>(ed.codes.size());
        ed.d_codes->Upload(ed.codes);
        ed.d_srow = std::make_unique<DeviceBuf<float>>(ed.s_row.size());
        ed.d_srow->Upload(ed.s_row);
        ed.d_in = std::make_unique<DeviceBuf<std::uint32_t>>(ed.in_signs.size());
        ed.d_in->Upload(ed.in_signs);
        ed.d_out = std::make_unique<DeviceBuf<std::uint32_t>>(ed.out_signs.size());
        ed.d_out->Upload(ed.out_signs);
      }
      return out;
    };
    auto g_exps = make_exps(g_codes);
    auto u_exps = make_exps(u_codes);
    std::vector<float> x(kTokens * kK);
    for (auto& v : x) v = rng.Uniform(-1.0F, 1.0F);
    const std::vector<std::int32_t> ids{0, 2};
    DeviceBuf<float> d_x(x.size()), d_y(kUsed * kTokens * kN);
    DeviceBuf<std::int32_t> d_ids(ids.size());
    d_x.Upload(x);
    d_ids.Upload(ids);
    d_y.Zero();

    auto make_fmt = [&](FitqCode c, float unit) {
      format::TensorFormat f{};
      f.encoding = Encoding::kFitqTrellis;
      f.layout = Layout::kFitqTiles;
      f.shape = ir::ShapeOf({kK, kN});
      f.stacked = 1;
      f.params.fitq_code = c;
      f.params.fitq_scale = AffineScale::kF32;
      f.params.fitq_input_major = true;
      f.params.fitq_a8_block_size = kBlk;
      f.params.rot_in = kRotIn;
      f.params.rot_out = kRotOut;
      f.params.unit_bits = std::bit_cast<std::uint32_t>(unit);
      return f;
    };

    HandleStore h;
    std::vector<std::unique_ptr<DeviceBuf<std::byte>>> role_bufs;
    auto pack_role = [&](PartRole role, const std::vector<DevExp>& exps,
                         const std::array<FitqCode, kExperts>& cs, auto bytes_fn) -> SelectedPart {
      std::vector<SelectedExpertSlice> slices;
      std::vector<std::byte> packed;
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        const auto ef = make_fmt(cs[e], exps[e].unit);
        const std::span<const std::byte> src = bytes_fn(exps[e]);
        const std::uint64_t off = (packed.size() + 15ULL) & ~15ULL;
        packed.resize(off + src.size());
        std::memcpy(packed.data() + off, src.data(), src.size());
        slices.push_back(SelectedExpertSlice{
            .offset = off, .bytes = src.size(), .readable = src.size(), .format = ef});
      }
      auto dev_buf = std::make_unique<DeviceBuf<std::byte>>(packed.size());
      dev_buf->Upload(packed);
      auto* ptr = dev_buf->ptr;
      role_bufs.push_back(std::move(dev_buf));
      return SelectedPart{.role = role,
                          .tensor = h.Make(ByteSpanFacts(packed.size(), ptr)),
                          .expert_slices = std::move(slices)};
    };
    auto make_parts = [&](const std::vector<DevExp>& exps,
                          const std::array<FitqCode, kExperts>& cs) {
      std::vector<SelectedPart> parts;
      parts.push_back(pack_role(PartRole::kCodes, exps, cs, [](const DevExp& e) {
        return std::span<const std::byte>(e.codes);
      }));
      parts.push_back(pack_role(PartRole::kBlockScales, exps, cs,
                                [](const DevExp& e) { return std::as_bytes(std::span(e.s_row)); }));
      parts.push_back(pack_role(PartRole::kInputSigns, exps, cs, [](const DevExp& e) {
        return std::as_bytes(std::span(e.in_signs));
      }));
      parts.push_back(pack_role(PartRole::kOutputSigns, exps, cs, [](const DevExp& e) {
        return std::as_bytes(std::span(e.out_signs));
      }));
      return parts;
    };

    auto g_fmt = make_fmt(g_codes[0], g_exps[0].unit);
    g_fmt.shape = ir::ShapeOf({kK, kN, kExperts});
    auto u_fmt = make_fmt(u_codes[0], u_exps[0].unit);
    u_fmt.shape = ir::ShapeOf({kK, kN, kExperts});
    ir::TensorDesc g_desc{.format = g_fmt, .nb = {1, 1, 1, 1}};
    ir::TensorDesc u_desc{.format = u_fmt, .nb = {1, 1, 1, 1}};
    ir::TensorDesc x_desc{.format = {.encoding = Encoding::kF32,
                                     .layout = Layout::kDense,
                                     .shape = ir::ShapeOf({kK, kTokens})},
                          .nb = {4, 4 * kK, 4 * kK * kTokens, 4 * kK * kTokens}};
    ir::TensorDesc ids_desc{.format = {.encoding = Encoding::kI32,
                                       .layout = Layout::kDense,
                                       .shape = ir::ShapeOf({kUsed, kTokens})},
                            .nb = {4, 4 * kUsed, 4 * kUsed * kTokens, 4 * kUsed * kTokens}};
    ir::TensorDesc y_desc{.format = {.encoding = Encoding::kF32,
                                     .layout = Layout::kDense,
                                     .shape = ir::ShapeOf({kN, kUsed, kTokens})},
                          .nb = {4, 4 * kN, 4 * kN * kUsed, 4 * kN * kUsed * kTokens}};

    std::array<SelectedOperand, 4> inputs{{
        {.id = ir::TensorId{0},
         .desc = g_desc,
         .tensor = {},
         .parts = make_parts(g_exps, g_codes),
         .expert_weight = ir::WeightRef{.stage = 0, .layer = 0, .expert_array = true}},
        {.id = ir::TensorId{1},
         .desc = u_desc,
         .tensor = {},
         .parts = make_parts(u_exps, u_codes),
         .expert_weight = ir::WeightRef{.stage = 0, .layer = 0, .expert_array = true}},
        {.id = ir::TensorId{2},
         .desc = x_desc,
         .tensor = h.Make(DenseFacts(StorageType::kF32, 4, {kK, kTokens, 1, 1}, d_x.ptr)),
         .parts = {}},
        {.id = ir::TensorId{3},
         .desc = ids_desc,
         .tensor = h.Make(DenseFacts(StorageType::kI32, 4, {kUsed, kTokens, 1, 1}, d_ids.ptr)),
         .parts = {}},
    }};
    std::array<SelectedOperand, 1> outs{{
        {.id = ir::TensorId{4},
         .desc = y_desc,
         .tensor = h.Make(DenseFacts(StorageType::kF32, 4, {kN, kUsed, kTokens, 1}, d_y.ptr)),
         .parts = {}},
    }};
    ir::Node node{};
    node.key = ir::Fused(ir::FusedKind::kMatMulIdGlu);
    node.nsrc = 4;
    node.nout = 1;
    node.SetParams(ir::MoeExpertsParams{.glu = {.kind = ir::GluKind::kSwiGlu},
                                        .hidden = static_cast<std::uint32_t>(kN)});
    const auto& impl = find("llmp.decode.grouped_glu.fitq.tiles");
    auto call = (*source)->Lower(impl, node, inputs, outs);
    ASSERT_TRUE(call) << call.error().detail;
    auto launch = (*source)->Launch(0, *dev->execution, *stream_id, persist_ws);
    ASSERT_TRUE(launch) << launch.error().detail;
    const std::uint64_t need = ((*call)->scratch_bytes() + 255ULL) & ~255ULL;
    DeviceBuf<std::byte> d_scratch(need);
    auto bound = (*call)->Bind(
        impl, **launch,
        SelectedWorkspace{.base = reinterpret_cast<std::uint64_t>(d_scratch.ptr), .bytes = need});
    ASSERT_TRUE(bound) << bound.error().detail;
    // Warm run uploads descriptor tables outside capture; then capture & replay.
    ASSERT_TRUE((*bound)->Run(*stream));
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_TRUE((*bound)->Run(*stream));
    ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);
    d_y.Zero();
    ASSERT_EQ(cudaGraphLaunch(graph_exec, cuda_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto y_gpu = d_y.Download();
    AssertAllFinite(y_gpu, "grouped_glu_graph");
    for (std::uint32_t u = 0; u < kUsed; ++u) {
      const auto e = static_cast<std::uint32_t>(ids[u]);
      std::vector<float> g_ref(kN), u_ref(kN), ref_out(kN);
      ASSERT_TRUE(ref::A8MatVec(g_codes[e], kN, kK, true, g_exps[e].unit, AffineScale::kF32, kRotIn,
                                kRotOut, kBlk, g_exps[e].codes,
                                std::as_bytes(std::span(g_exps[e].s_row)), g_exps[e].in_signs,
                                g_exps[e].out_signs, x, g_ref));
      ASSERT_TRUE(ref::A8MatVec(u_codes[e], kN, kK, true, u_exps[e].unit, AffineScale::kF32, kRotIn,
                                kRotOut, kBlk, u_exps[e].codes,
                                std::as_bytes(std::span(u_exps[e].s_row)), u_exps[e].in_signs,
                                u_exps[e].out_signs, x, u_ref));
      for (std::uint64_t i = 0; i < kN; ++i) {
        ref_out[i] = (g_ref[i] / (1.0F + std::exp(-g_ref[i]))) * u_ref[i];
      }
      const float tol = 1.5e-3F * std::max(1.0F, MaxAbsVal(ref_out));
      EXPECT_LT(MaxAbsDiff(std::span<const float>(y_gpu).subspan(u * kN, kN), ref_out), tol)
          << "u=" << u << " e=" << e;
    }
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
  }
}

}  // namespace
}  // namespace llmp::kernels::decode
