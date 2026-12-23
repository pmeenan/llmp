// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/decode/selected_tfq6.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "format/tfq6.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/tfq6_moe.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::decode {
namespace {

using Failure = KernelFailure;
using format::Encoding;
using format::Layout;
using format::PartRole;

constexpr std::uint64_t kMaxRows = 65536ULL;
constexpr std::uint32_t kMaxExperts = 512U;
constexpr std::uint64_t kSlotBytes =
    ((static_cast<std::uint64_t>(kMaxExperts) * sizeof(Tfq6ExpertDesc)) + 255ULL) & ~255ULL;
constexpr std::uint32_t kMaxSlots = 128U;
constexpr std::uint64_t kPersistentBytes = kSlotBytes * kMaxSlots;

std::unexpected<Failure> Reject(std::string detail) {
  return std::unexpected(Failure{.detail = std::move(detail)});
}

std::uint64_t Align256(std::uint64_t bytes) noexcept { return (bytes + 255ULL) & ~255ULL; }

std::uint64_t AddressOfPart(const TensorRef& t) { return t ? AddressOf(t.facts()) : 0U; }

constexpr std::array<Encoding, 1> kTfq6Enc = {Encoding::kTfq6};
constexpr std::array<Layout, 1> kTfq6Lay = {Layout::kTfq6Tiles};
constexpr std::array<Encoding, 1> kF32Enc = {Encoding::kF32};
constexpr std::array<Encoding, 1> kI32Enc = {Encoding::kI32};
constexpr std::array<Layout, 1> kDenseLay = {Layout::kDense};

constexpr std::array<execution::OperandRule, 3> kMatMulRules = {{
    {.operand = 0, .encodings = kTfq6Enc, .layouts = kTfq6Lay},
    {.operand = 1, .encodings = kF32Enc, .layouts = kDenseLay},
    {.operand = execution::kOutputOperand, .encodings = kF32Enc, .layouts = kDenseLay},
}};

constexpr std::array<execution::OperandRule, 7> kMoeRules = {{
    {.operand = 0, .encodings = kTfq6Enc, .layouts = kTfq6Lay},
    {.operand = 1, .encodings = kTfq6Enc, .layouts = kTfq6Lay},
    {.operand = 2, .encodings = kTfq6Enc, .layouts = kTfq6Lay},
    {.operand = 3, .encodings = kF32Enc, .layouts = kDenseLay},
    {.operand = 4, .encodings = kI32Enc, .layouts = kDenseLay},
    {.operand = 5, .encodings = kF32Enc, .layouts = kDenseLay},
    {.operand = execution::kOutputOperand, .encodings = kF32Enc, .layouts = kDenseLay},
}};

bool MapActivation(const ir::GluParams& glu, Tfq6MoeActMode& out_mode, float& p0, float& p1) {
  if (glu.swapped) return false;
  p0 = glu.limit;
  p1 = 0.0F;
  switch (glu.kind) {
    case ir::GluKind::kSwiGluClamp:
      out_mode = Tfq6MoeActMode::kSwigluClamp;
      return true;
    case ir::GluKind::kSwiGlu:
      out_mode = Tfq6MoeActMode::kSwigluPlain;
      return true;
    case ir::GluKind::kRelu2:
      out_mode = Tfq6MoeActMode::kRelu2;
      return true;
    default:
      return false;
  }
}

bool ValidTfq6Weight(const SelectedOperand& w) {
  return w.desc.format.encoding == Encoding::kTfq6 && w.desc.format.layout == Layout::kTfq6Tiles &&
         format::Validate(w.desc.format) && w.desc.ne(0) >= 128U && (w.desc.ne(0) % 128U) == 0U &&
         w.desc.ne(1) >= 128U && (w.desc.ne(1) % 128U) == 0U &&
         format::Tfq6ValidRateX2(w.desc.format.params.tfq6_rate_x2);
}

bool DenseContig(const SelectedOperand& o, Encoding enc) {
  return static_cast<bool>(o.tensor) && o.parts.empty() && o.desc.format.encoding == enc &&
         o.desc.format.layout == Layout::kDense && ir::IsContiguous(o.desc) && o.desc.ne(2) == 1 &&
         o.desc.ne(3) == 1;
}

bool DenseRowPitched4B(const SelectedOperand& o, Encoding enc, std::uint64_t& out_stride_elems) {
  if (!static_cast<bool>(o.tensor) || !o.parts.empty() || o.desc.format.encoding != enc ||
      o.desc.format.layout != Layout::kDense || o.desc.ne(2) != 1 || o.desc.ne(3) != 1) {
    return false;
  }
  const std::uint64_t cols = o.desc.ne(0);
  const std::uint64_t rows = o.desc.ne(1);
  if (cols == 0 || rows == 0) return false;
  const auto facts = o.tensor.facts();
  if (o.desc.nb[0] != 4 || facts.nb[0] != 4 || (o.desc.view_offset % 4) != 0) return false;
  const std::uint64_t pitch_bytes = rows > 1 ? o.desc.nb[1] : cols * 4ULL;
  if (rows > 1 &&
      (pitch_bytes < cols * 4ULL || (pitch_bytes % 4) != 0 || facts.nb[1] != pitch_bytes)) {
    return false;
  }
  std::uint64_t span_bytes = 0;
  std::uint64_t col_bytes = 0;
  if (__builtin_mul_overflow(rows - 1ULL, pitch_bytes, &span_bytes) ||
      __builtin_mul_overflow(cols, 4ULL, &col_bytes) ||
      __builtin_add_overflow(span_bytes, col_bytes, &span_bytes)) {
    return false;
  }
  if (!facts.extent.has_value() || *facts.extent < span_bytes) return false;
  const std::uint64_t stride_elems = pitch_bytes / 4ULL;
  if (stride_elems > std::numeric_limits<std::uint32_t>::max()) return false;
  out_stride_elems = stride_elems;
  return true;
}

const SelectedPart* FindPart(const SelectedOperand& w, PartRole role) {
  const auto it = std::ranges::find(w.parts, role, &SelectedPart::role);
  return it == w.parts.end() ? nullptr : &*it;
}

struct PendingUpload {
  std::uint64_t dst = 0;
  void* pinned = nullptr;  // owned host-pinned staging held until Runtime teardown
  std::uint32_t count = 0;
};

class Runtime final : public SelectedLaunch {
 public:
  Runtime(const SelectedSource* owner, providers::NativeStream native, int device,
          providers::StreamId stream, std::uint64_t persistent_base)
      : SelectedLaunch(owner, native),
        device_(device),
        stream_(stream),
        persistent_base_(persistent_base) {}

  ~Runtime() override {
    for (void* ptr : held_pinned_) {
      Tfq6FreePinned(ptr);
    }
    for (const auto& up : pending_) {
      Tfq6FreePinned(up.pinned);
    }
  }

  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  bool faulted() const override { return failed_.load(std::memory_order_acquire); }
  bool capturable() const override { return !faulted(); }
  int device() const noexcept { return device_; }
  providers::StreamId stream_id() const noexcept { return stream_; }
  void SetFailed() noexcept { failed_.store(true, std::memory_order_release); }

  std::expected<void, Failure> BeforeReplay() override {
    return FlushPending(/*require_not_capturing=*/true);
  }

  std::expected<std::uint64_t, Failure> ReserveExperts(std::span<const Tfq6ExpertDesc> descs) {
    if (descs.empty() || descs.size() > kMaxExperts) {
      return Reject("TFQ6 expert descriptor count out of bounds");
    }
    const std::size_t bytes = descs.size() * sizeof(Tfq6ExpertDesc);
    const std::string key(reinterpret_cast<const char*>(descs.data()), bytes);
    const std::scoped_lock lock(mu_);
    if (const auto it = slots_.find(key); it != slots_.end()) {
      return it->second;
    }
    if (next_slot_ >= kMaxSlots) {
      return Reject("TFQ6 persistent expert descriptor pool exhausted");
    }
    void* pinned = Tfq6AllocPinned(bytes);
    if (pinned == nullptr) {
      return std::unexpected(
          Failure{.error = KernelError::kUnknown,
                  .detail = "TFQ6 failed to allocate host-pinned descriptor staging"});
    }
    std::memcpy(pinned, descs.data(), bytes);
    const std::uint64_t addr =
        persistent_base_ + (static_cast<std::uint64_t>(next_slot_) * kSlotBytes);
    ++next_slot_;
    slots_.emplace(key, addr);
    pending_.push_back(PendingUpload{
        .dst = addr, .pinned = pinned, .count = static_cast<std::uint32_t>(descs.size())});
    return addr;
  }

  // Flushes pending persistent descriptor uploads on the owned stream.
  // Mirrors EXL3's FlushPendingTables: never records cudaMemcpyAsync inside a
  // CUDA graph capture (leaves pending until BeforeReplay or next eager Run).
  std::expected<void, Failure> FlushPending(bool require_not_capturing) {
    {
      const std::scoped_lock lock(mu_);
      if (pending_.empty()) return {};
    }
    if (faulted()) {
      return Reject("TFQ6 launch context faulted earlier; awaiting recovery");
    }
    bool capturing = false;
    if (Tfq6IsStreamCapturing(stream().handle, capturing) != 0) {
      SetFailed();
      return std::unexpected(Failure{.error = KernelError::kUnknown,
                                     .detail = "TFQ6 failed querying stream capture state"});
    }
    if (capturing) {
      if (require_not_capturing) {
        return Reject("TFQ6 persistent expert tables cannot be initialized inside a capture");
      }
      return {};
    }
    std::vector<PendingUpload> uploads;
    {
      const std::scoped_lock lock(mu_);
      uploads.swap(pending_);
    }
    for (std::size_t i = 0; i < uploads.size(); ++i) {
      const auto& up = uploads[i];
      // NOLINTNEXTLINE(performance-no-int-to-ptr): device address.
      auto* dst = reinterpret_cast<Tfq6ExpertDesc*>(up.dst);
      const int rc = UploadTfq6Experts(dst, static_cast<const Tfq6ExpertDesc*>(up.pinned), up.count,
                                       stream().handle);
      if (rc != 0) {
        SetFailed();
        const std::scoped_lock lock(mu_);
        // Retain remaining pinned buffers (0..i-1 were already pushed).
        for (std::size_t j = i; j < uploads.size(); ++j) {
          held_pinned_.push_back(uploads[j].pinned);
        }
        return std::unexpected(
            Failure{.error = KernelError::kUnknown, .detail = "TFQ6 expert table upload failed"});
      }
      const std::scoped_lock lock(mu_);
      held_pinned_.push_back(up.pinned);
    }
    return {};
  }

 private:
  int device_ = 0;
  providers::StreamId stream_{};
  std::uint64_t persistent_base_ = 0;
  std::mutex mu_;
  std::uint32_t next_slot_ = 0;
  std::map<std::string, std::uint64_t, std::less<>> slots_;
  std::vector<PendingUpload> pending_;
  std::vector<void*> held_pinned_;
  std::atomic<bool> failed_{false};
};

class BoundMatMul final : public BoundSelectedCall {
 public:
  BoundMatMul(Runtime& runtime, Tfq6MatrixDesc mat, TensorRef x, TensorRef y, std::uint32_t rows,
              Tfq6KernelMode mode)
      : runtime_(runtime),
        mat_(mat),
        x_(std::move(x)),
        y_(std::move(y)),
        rows_(rows),
        mode_(mode) {}

  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    if (runtime_.faulted() || !runtime_.OwnsStream(stream)) {
      return Reject("TFQ6 MatMul stream or runtime state invalid");
    }
    const auto* x = static_cast<const float*>(x_.facts().data);
    auto* y = static_cast<float*>(y_.facts().data);
    if (!x || !y) return Reject("TFQ6 MatMul received null activation buffer");
    const int rc = LaunchTfq6MatMul(runtime_.device(), mat_, x, y, rows_, mode_, stream.handle);
    if (rc != 0) {
      runtime_.SetFailed();
      return std::unexpected(
          Failure{.error = KernelError::kUnknown, .detail = "LaunchTfq6MatMul failed"});
    }
    return {};
  }

 private:
  Runtime& runtime_;
  Tfq6MatrixDesc mat_{};
  TensorRef x_;
  TensorRef y_;
  std::uint32_t rows_ = 0;
  Tfq6KernelMode mode_ = Tfq6KernelMode::kAuto;
};

class BoundMoe final : public BoundSelectedCall {
 public:
  BoundMoe(Runtime& runtime, std::uint64_t experts_dev, std::uint32_t num_experts, TensorRef x,
           TensorRef ids, TensorRef weights, TensorRef out, std::uint64_t inter_dev,
           std::uint64_t down_dev, std::uint64_t packed_ids_dev, std::uint64_t packed_weights_dev,
           std::uint32_t ids_stride_elems, std::uint32_t weights_stride_elems,
           std::uint32_t num_tokens, std::uint32_t top_k, std::uint32_t hidden_dim,
           std::uint32_t inter_dim, Tfq6MoeActMode act_mode, float act_p0, float act_p1,
           Tfq6KernelMode mode)
      : runtime_(runtime),
        experts_dev_(experts_dev),
        num_experts_(num_experts),
        x_(std::move(x)),
        ids_(std::move(ids)),
        weights_(std::move(weights)),
        out_(std::move(out)),
        inter_dev_(inter_dev),
        down_dev_(down_dev),
        packed_ids_dev_(packed_ids_dev),
        packed_weights_dev_(packed_weights_dev),
        ids_stride_elems_(ids_stride_elems),
        weights_stride_elems_(weights_stride_elems),
        num_tokens_(num_tokens),
        top_k_(top_k),
        hidden_dim_(hidden_dim),
        inter_dim_(inter_dim),
        act_mode_(act_mode),
        act_p0_(act_p0),
        act_p1_(act_p1),
        mode_(mode) {}

  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    if (runtime_.faulted() || !runtime_.OwnsStream(stream)) {
      return Reject("TFQ6 MoE stream or runtime state invalid");
    }
    if (auto flushed = runtime_.FlushPending(/*require_not_capturing=*/false); !flushed) {
      return flushed;
    }
    // NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
    const auto* experts = reinterpret_cast<const Tfq6ExpertDesc*>(experts_dev_);
    auto* inter = reinterpret_cast<float*>(inter_dev_);
    auto* down = reinterpret_cast<float*>(down_dev_);
    auto* packed_ids = reinterpret_cast<std::int32_t*>(packed_ids_dev_);
    auto* packed_wt = reinterpret_cast<float*>(packed_weights_dev_);
    // NOLINTEND(performance-no-int-to-ptr)
    const auto* x = static_cast<const float*>(x_.facts().data);
    const auto* ids = static_cast<const std::int32_t*>(ids_.facts().data);
    const auto* wt = static_cast<const float*>(weights_.facts().data);
    auto* out = static_cast<float*>(out_.facts().data);
    if (!experts || !x || !ids || !wt || !out || !inter || !down) {
      return Reject("TFQ6 MoE received null buffer");
    }
    if (packed_ids != nullptr || packed_wt != nullptr) {
      const int pack_rc =
          LaunchTfq6PackRouting(ids, ids_stride_elems_, wt, weights_stride_elems_, packed_ids,
                                packed_wt, num_tokens_, top_k_, stream.handle);
      if (pack_rc != 0) {
        runtime_.SetFailed();
        return std::unexpected(
            Failure{.error = KernelError::kUnknown, .detail = "LaunchTfq6PackRouting failed"});
      }
      if (packed_ids != nullptr) ids = packed_ids;
      if (packed_wt != nullptr) wt = packed_wt;
    }
    const int rc = LaunchTfq6MoeForward(
        runtime_.device(), experts, num_experts_, x, ids, wt, inter, down, out, num_tokens_, top_k_,
        hidden_dim_, inter_dim_, act_mode_, act_p0_, act_p1_, mode_, stream.handle,
        UseTfq6SplitDecode(mode_, static_cast<std::uint64_t>(num_tokens_) * top_k_)
            ? reinterpret_cast<void*>(down_dev_ + Align256(static_cast<std::uint64_t>(num_tokens_) *
                                                           top_k_ * hidden_dim_ * 4))
            : nullptr);
    if (rc != 0) {
      runtime_.SetFailed();
      return std::unexpected(
          Failure{.error = KernelError::kUnknown, .detail = "LaunchTfq6MoeForward failed"});
    }
    return {};
  }

 private:
  Runtime& runtime_;
  std::uint64_t experts_dev_ = 0;
  std::uint32_t num_experts_ = 0;
  TensorRef x_, ids_, weights_, out_;
  std::uint64_t inter_dev_ = 0, down_dev_ = 0;
  std::uint64_t packed_ids_dev_ = 0, packed_weights_dev_ = 0;
  std::uint32_t ids_stride_elems_ = 0, weights_stride_elems_ = 0;
  std::uint32_t num_tokens_ = 0, top_k_ = 0, hidden_dim_ = 0, inter_dim_ = 0;
  Tfq6MoeActMode act_mode_ = Tfq6MoeActMode::kSwigluClamp;
  float act_p0_ = 0.0F, act_p1_ = 0.0F;
  Tfq6KernelMode mode_ = Tfq6KernelMode::kAuto;
};

struct MatrixParts {
  std::array<TensorRef, 4> tensors{};
  std::array<std::vector<std::uint64_t>, 4> slice_addrs{};
  std::vector<std::uint8_t> slice_rates{};
  std::uint32_t rows = 0, cols = 0, rate_x2 = 0;
  bool a8_eligible = true;
};

std::expected<MatrixParts, Failure> ExtractParts(const SelectedOperand& w) {
  constexpr std::array<PartRole, 4> kRoles = {PartRole::kCodes, PartRole::kBlockScales,
                                              PartRole::kInputSigns, PartRole::kOutputSigns};
  MatrixParts mp;
  mp.cols = static_cast<std::uint32_t>(w.desc.ne(0));
  mp.rows = static_cast<std::uint32_t>(w.desc.ne(1));
  mp.rate_x2 = w.desc.format.params.tfq6_rate_x2;
  mp.a8_eligible = w.desc.format.params.tfq6_a8;
  for (std::size_t i = 0; i < 4; ++i) {
    const SelectedPart* p = FindPart(w, kRoles[i]);
    if (!p || !p->tensor) return Reject("TFQ6 weight missing required part");
    mp.tensors[i] = p->tensor;
    if (!p->slice_addresses.empty()) {
      mp.slice_addrs[i] = p->slice_addresses;
      if (i == 0) mp.slice_rates = p->slice_k2;
    }
  }
  return mp;
}

class MatMulCall final : public SelectedCall {
 public:
  MatMulCall(const SelectedSource* owner, base::Sha256Digest identity, MatrixParts parts,
             TensorRef x, TensorRef y, std::uint32_t rows, Tfq6KernelMode mode)
      : SelectedCall(owner),
        identity_(identity),
        parts_(std::move(parts)),
        x_(std::move(x)),
        y_(std::move(y)),
        rows_(rows),
        mode_(mode) {}

  std::uint64_t scratch_bytes() const override { return 0; }
  std::uint64_t host_bytes() const override {
    return sizeof(MatMulCall) + sizeof(BoundMatMul) + 128;
  }
  std::uint64_t launches() const override { return 1; }

  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& impl, SelectedLaunch& launch,
      SelectedWorkspace /*workspace*/) const override {
    if (launch.owner() != owner() || execution::IdentityOf(impl) != identity_) {
      return Reject("TFQ6 MatMul identity or launch owner mismatch");
    }
    const std::uint64_t w_addr = AddressOfPart(parts_.tensors[0]);
    const std::uint64_t sc_addr = AddressOfPart(parts_.tensors[1]);
    const std::uint64_t su_addr = AddressOfPart(parts_.tensors[2]);
    const std::uint64_t sv_addr = AddressOfPart(parts_.tensors[3]);
    if (w_addr == 0 || sc_addr == 0 || su_addr == 0 || sv_addr == 0) {
      return Reject("TFQ6 MatMul received zero weight part device address");
    }
    if (mode_ != Tfq6KernelMode::kA16 && !parts_.a8_eligible) {
      return Reject("TFQ6 A8 MatMul mode refused for non-A8 weight");
    }
    Tfq6MatrixDesc desc{};
    // NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
    desc.words = reinterpret_cast<const std::uint32_t*>(w_addr);
    desc.scales = reinterpret_cast<const std::uint16_t*>(sc_addr);
    desc.su = reinterpret_cast<const std::uint16_t*>(su_addr);
    desc.sv = reinterpret_cast<const std::uint16_t*>(sv_addr);
    // NOLINTEND(performance-no-int-to-ptr)
    desc.rows = parts_.rows;
    desc.cols = parts_.cols;
    desc.rate_x2 = parts_.rate_x2;
    desc.a8_eligible = parts_.a8_eligible;
    return std::make_unique<BoundMatMul>(static_cast<Runtime&>(launch), desc, x_, y_, rows_, mode_);
  }

 private:
  base::Sha256Digest identity_;
  MatrixParts parts_;
  TensorRef x_, y_;
  std::uint32_t rows_ = 0;
  Tfq6KernelMode mode_ = Tfq6KernelMode::kAuto;
};

class MoeCall final : public SelectedCall {
 public:
  MoeCall(const SelectedSource* owner, base::Sha256Digest identity,
          std::array<MatrixParts, 3> projs, TensorRef x, TensorRef ids, TensorRef weights,
          TensorRef out, std::uint32_t num_experts, std::uint32_t num_tokens, std::uint32_t top_k,
          std::uint32_t ids_stride_elems, std::uint32_t weights_stride_elems,
          std::uint32_t hidden_dim, std::uint32_t inter_dim, Tfq6MoeActMode act_mode, float act_p0,
          float act_p1, Tfq6KernelMode mode)
      : SelectedCall(owner),
        identity_(identity),
        projs_(std::move(projs)),
        x_(std::move(x)),
        ids_(std::move(ids)),
        weights_(std::move(weights)),
        out_(std::move(out)),
        num_experts_(num_experts),
        num_tokens_(num_tokens),
        top_k_(top_k),
        ids_stride_elems_(ids_stride_elems),
        weights_stride_elems_(weights_stride_elems),
        hidden_dim_(hidden_dim),
        inter_dim_(inter_dim),
        act_mode_(act_mode),
        act_p0_(act_p0),
        act_p1_(act_p1),
        mode_(mode) {}

  std::uint64_t scratch_bytes() const override {
    const std::uint64_t slots = static_cast<std::uint64_t>(num_tokens_) * top_k_;
    std::uint64_t bytes = Align256(slots * inter_dim_ * sizeof(float)) +
                          Align256(slots * hidden_dim_ * sizeof(float));
    if (UseTfq6SplitDecode(mode_, slots))
      bytes += Align256(Tfq6DecodeBytes(slots, num_tokens_, hidden_dim_, inter_dim_));
    if (ids_stride_elems_ != top_k_) bytes += Align256(slots * sizeof(std::int32_t));
    if (weights_stride_elems_ != top_k_) bytes += Align256(slots * sizeof(float));
    return bytes;
  }
  std::uint64_t host_bytes() const override {
    return sizeof(MoeCall) + sizeof(BoundMoe) +
           (static_cast<std::uint64_t>(num_experts_) * sizeof(Tfq6ExpertDesc)) + 256;
  }
  std::uint64_t launches() const override {
    const std::uint64_t pack =
        (ids_stride_elems_ != top_k_ || weights_stride_elems_ != top_k_) ? 1U : 0U;
    return pack + 3U;
  }

  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& impl, SelectedLaunch& launch,
      SelectedWorkspace workspace) const override {
    if (launch.owner() != owner() || execution::IdentityOf(impl) != identity_) {
      return Reject("TFQ6 MoE identity or launch owner mismatch");
    }
    if (workspace.base == 0 || workspace.bytes < scratch_bytes()) {
      return Reject("TFQ6 MoE workspace too small");
    }
    auto& rt = static_cast<Runtime&>(launch);
    std::vector<Tfq6ExpertDesc> descs(num_experts_);
    for (std::uint32_t e = 0; e < num_experts_; ++e) {
      auto fill = [&](const MatrixParts& mp,
                      Tfq6MatrixDesc& out_m) -> std::expected<void, Failure> {
        if (mode_ != Tfq6KernelMode::kA16 && !mp.a8_eligible) {
          return Reject("TFQ6 A8 MoE mode refused for non-A8 expert projection");
        }
        std::array<std::uint64_t, 4> addrs{};
        std::uint32_t rate = mp.rate_x2;
        if (!mp.slice_addrs[0].empty()) {
          if (mp.slice_addrs[0].size() != num_experts_ ||
              mp.slice_addrs[1].size() != num_experts_ ||
              mp.slice_addrs[2].size() != num_experts_ ||
              mp.slice_addrs[3].size() != num_experts_ || mp.slice_rates.size() != num_experts_) {
            return Reject("TFQ6 heterogeneous expert slice table size mismatch");
          }
          for (std::size_t p = 0; p < 4; ++p) addrs[p] = mp.slice_addrs[p][e];
          rate = mp.slice_rates[e];
        } else {
          for (std::size_t p = 0; p < 4; ++p) {
            const auto facts = mp.tensors[p].facts();
            const std::uint64_t base_addr = AddressOf(facts);
            if (base_addr == 0) {
              return Reject("TFQ6 MoE received zero weight part device address");
            }
            const std::uint64_t pitch =
                num_experts_ > 1 ? facts.nb[1] : static_cast<std::uint64_t>(facts.bytes);
            addrs[p] = base_addr + (static_cast<std::uint64_t>(e) * pitch);
          }
        }
        for (std::size_t p = 0; p < 4; ++p) {
          if (addrs[p] == 0) {
            return Reject("TFQ6 expert slice has zero device address");
          }
        }
        if (!format::Tfq6ValidRateX2(rate)) {
          return Reject("TFQ6 expert slice has invalid rate_x2");
        }
        // NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
        out_m.words = reinterpret_cast<const std::uint32_t*>(addrs[0]);
        out_m.scales = reinterpret_cast<const std::uint16_t*>(addrs[1]);
        out_m.su = reinterpret_cast<const std::uint16_t*>(addrs[2]);
        out_m.sv = reinterpret_cast<const std::uint16_t*>(addrs[3]);
        // NOLINTEND(performance-no-int-to-ptr)
        out_m.rows = mp.rows;
        out_m.cols = mp.cols;
        out_m.rate_x2 = rate;
        out_m.a8_eligible = mp.a8_eligible;
        return {};
      };
      if (auto ok = fill(projs_[0], descs[e].gate); !ok) return std::unexpected(ok.error());
      if (auto ok = fill(projs_[1], descs[e].up); !ok) return std::unexpected(ok.error());
      if (auto ok = fill(projs_[2], descs[e].down); !ok) return std::unexpected(ok.error());
    }
    auto experts_dev = rt.ReserveExperts(descs);
    if (!experts_dev) return std::unexpected(experts_dev.error());
    const std::uint64_t slots = static_cast<std::uint64_t>(num_tokens_) * top_k_;
    const std::uint64_t inter_bytes = Align256(slots * inter_dim_ * sizeof(float));
    const std::uint64_t down_bytes = Align256(slots * hidden_dim_ * sizeof(float));
    std::uint64_t cursor = workspace.base + inter_bytes + down_bytes;
    if (UseTfq6SplitDecode(mode_, slots))
      cursor += Align256(Tfq6DecodeBytes(slots, num_tokens_, hidden_dim_, inter_dim_));
    std::uint64_t packed_ids_dev = 0;
    if (ids_stride_elems_ != top_k_) {
      packed_ids_dev = cursor;
      cursor += Align256(slots * sizeof(std::int32_t));
    }
    std::uint64_t packed_weights_dev = 0;
    if (weights_stride_elems_ != top_k_) {
      packed_weights_dev = cursor;
    }
    return std::make_unique<BoundMoe>(rt, *experts_dev, num_experts_, x_, ids_, weights_, out_,
                                      workspace.base, workspace.base + inter_bytes, packed_ids_dev,
                                      packed_weights_dev, ids_stride_elems_, weights_stride_elems_,
                                      num_tokens_, top_k_, hidden_dim_, inter_dim_, act_mode_,
                                      act_p0_, act_p1_, mode_);
  }

 private:
  base::Sha256Digest identity_;
  std::array<MatrixParts, 3> projs_;
  TensorRef x_, ids_, weights_, out_;
  std::uint32_t num_experts_ = 0, num_tokens_ = 0, top_k_ = 0;
  std::uint32_t ids_stride_elems_ = 0, weights_stride_elems_ = 0;
  std::uint32_t hidden_dim_ = 0, inter_dim_ = 0;
  Tfq6MoeActMode act_mode_ = Tfq6MoeActMode::kSwigluClamp;
  float act_p0_ = 0.0F, act_p1_ = 0.0F;
  Tfq6KernelMode mode_ = Tfq6KernelMode::kAuto;
};

bool AcceptsTfq6MatMulImpl(const execution::CapabilityQuery& q, bool require_a8) {
  if (!CompiledFor(q.arch) || q.op != ir::Primitive(ir::Op::kMatMul) || q.rows < 1 ||
      q.rows > kMaxRows) {
    return false;
  }
  const auto find_op = [&](std::uint8_t idx) -> const execution::OperandFormat* {
    const auto it = std::ranges::find(q.operands, idx, &execution::OperandFormat::operand);
    return it == q.operands.end() ? nullptr : &*it;
  };
  const auto* w = find_op(0);
  if (!w || w->encoding != Encoding::kTfq6 || w->layout != Layout::kTfq6Tiles ||
      !format::Tfq6ValidRateX2(w->params.tfq6_rate_x2)) {
    return false;
  }
  if (require_a8 && !w->params.tfq6_a8) return false;
  if (w->ne[0] != 0) {
    if ((w->ne[0] % 128U) != 0U || (w->ne[1] % 128U) != 0U || w->ne[2] != 1U || w->ne[3] != 1U) {
      return false;
    }
  }
  return true;
}

bool AcceptsTfq6MatMulA8(const execution::CapabilityQuery& q) {
  return AcceptsTfq6MatMulImpl(q, /*require_a8=*/true);
}

bool AcceptsTfq6MatMulA16(const execution::CapabilityQuery& q) {
  return AcceptsTfq6MatMulImpl(q, /*require_a8=*/false);
}

bool AcceptsTfq6MoeImpl(const execution::CapabilityQuery& q, bool require_a8) {
  if (!CompiledFor(q.arch) || q.op != ir::Fused(ir::FusedKind::kRoutedExperts) || q.rows < 1 ||
      q.rows > kMaxRows || q.params.size() < sizeof(ir::MoeExpertsParams)) {
    return false;
  }
  // Explicitly reject optional operands 6..10 (expert scale, biases, y_init).
  for (const auto& op : q.operands) {
    if (op.operand >= 6U && op.operand < execution::kOutputOperand) return false;
  }
  ir::MoeExpertsParams params{};
  std::memcpy(&params, q.params.data(), sizeof(params));
  Tfq6MoeActMode mode{};
  float p0 = 0.0F, p1 = 0.0F;
  if (!MapActivation(params.glu, mode, p0, p1)) return false;
  const auto find_op = [&](std::uint8_t idx) -> const execution::OperandFormat* {
    const auto it = std::ranges::find(q.operands, idx, &execution::OperandFormat::operand);
    return it == q.operands.end() ? nullptr : &*it;
  };
  for (std::uint8_t idx = 0; idx < 3; ++idx) {
    const auto* w = find_op(idx);
    if (!w || w->encoding != Encoding::kTfq6 || w->layout != Layout::kTfq6Tiles ||
        !format::Tfq6ValidRateX2(w->params.tfq6_rate_x2)) {
      return false;
    }
    if (require_a8 && !w->params.tfq6_a8) return false;
    if (w->ne[2] > kMaxExperts) return false;
  }
  return true;
}

bool AcceptsTfq6MoeA8(const execution::CapabilityQuery& q) {
  return AcceptsTfq6MoeImpl(q, /*require_a8=*/true);
}

bool AcceptsTfq6MoeA16(const execution::CapabilityQuery& q) {
  return AcceptsTfq6MoeImpl(q, /*require_a8=*/false);
}

execution::Implementation MakeDecl(std::string name, ir::OpKey op,
                                   std::span<const execution::OperandRule> rules,
                                   std::uint32_t needs_features, std::uint64_t min_rows,
                                   std::uint16_t priority,
                                   bool (*accepts)(const execution::CapabilityQuery&),
                                   std::string variant) {
  const std::string_view mod_digest = ModuleSourcesDigest();
  execution::Implementation impl;
  impl.name = std::move(name);
  impl.operation = op;
  impl.source = "llmp.decode";
  impl.revision = std::string(mod_digest);
  impl.build = "tfq6";
  impl.variant = std::move(variant);
  impl.version = 1;
  impl.capability = execution::Capability{
      .op = op,
      .operands = rules,
      .device = {.needs = needs_features},
      .shape = {.min_rows = min_rows, .max_rows = kMaxRows, .k_multiple = 128U, .n_multiple = 128U},
      .rung = execution::Rung::kOnChipDecode,
      .expansion = execution::Expansion::kNone,
      .row_invariant = true,
      .capturable = true,
      .priority = priority,
      .needs_tuning = false,
      .accepts = accepts,
  };
  return impl;
}

class Source final : public SelectedSource {
 public:
  Source() {
    decls_.push_back(MakeDecl("llmp.decode.vector.tfq6.tfq6_tiles", ir::Primitive(ir::Op::kMatMul),
                              kMatMulRules, execution::kDp4a, 1U, 10U, &AcceptsTfq6MatMulA8,
                              "TFQ6 IH-4 SWAR A8 dp4a matvec"));
    decls_.push_back(MakeDecl("llmp.decode.matrix.tfq6.tfq6_tiles", ir::Primitive(ir::Op::kMatMul),
                              kMatMulRules, execution::kInt8Mma | execution::kBf16Mma, 16U, 12U,
                              &AcceptsTfq6MatMulA8, "TFQ6 IH-4 SWAR A8 m16n8k32 INT8 MMA"));
    decls_.push_back(MakeDecl("llmp.decode.vector.tfq6.tfq6_tiles.a16",
                              ir::Primitive(ir::Op::kMatMul), kMatMulRules, 0U, 1U, 2U,
                              &AcceptsTfq6MatMulA16, "TFQ6 IH-4 SWAR A16 FP32 fallback"));
    decls_.push_back(MakeDecl("llmp.decode.moe.tfq6.tfq6_tiles",
                              ir::Fused(ir::FusedKind::kRoutedExperts), kMoeRules, execution::kDp4a,
                              1U, 10U, &AcceptsTfq6MoeA8, "TFQ6 IH-4 SWAR A8 dp4a grouped MoE"));
    decls_.push_back(
        MakeDecl("llmp.decode.moe.tfq6.tfq6_tiles.mma", ir::Fused(ir::FusedKind::kRoutedExperts),
                 kMoeRules, execution::kInt8Mma | execution::kBf16Mma, 16U, 12U, &AcceptsTfq6MoeA8,
                 "TFQ6 IH-4 SWAR A8 m16n8k32 INT8 MMA grouped MoE"));
    decls_.push_back(MakeDecl("llmp.decode.moe.tfq6.tfq6_tiles.a16",
                              ir::Fused(ir::FusedKind::kRoutedExperts), kMoeRules, 0U, 1U, 2U,
                              &AcceptsTfq6MoeA16, "TFQ6 IH-4 SWAR A16 FP32 fallback grouped MoE"));
    base::Sha256 h;
    h.Update("llmp-decode-selected-tfq6-v2");
    for (const auto& d : decls_) {
      const auto id = execution::IdentityOf(d);
      h.Update(std::as_bytes(std::span(id)));
    }
    identity_ = h.Finish();
  }

  std::vector<execution::Implementation> Implementations() const override { return decls_; }
  std::vector<execution::TunedShape> Tuning(std::uint32_t /*device*/) const override { return {}; }
  bool Owns(std::string_view name) const override {
    return std::ranges::contains(decls_, name, &execution::Implementation::name);
  }
  std::uint64_t persistent_bytes() const override { return kPersistentBytes; }
  std::optional<base::Sha256Digest> ExecutionIdentity() const override { return identity_; }

  std::expected<std::unique_ptr<SelectedLaunch>, Failure> Launch(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent) const override {
    if (persistent.base == 0 || persistent.bytes != kPersistentBytes ||
        persistent.base % 256 != 0) {
      return Reject("TFQ6 persistent descriptor workspace invalid");
    }
    auto native = execution.Submission(stream);
    if (!native) return Reject(native.error().detail);
    return std::make_unique<Runtime>(this, *native, device, stream, persistent.base);
  }

  std::expected<std::unique_ptr<SelectedCall>, Failure> Lower(
      const execution::Implementation& impl, const ir::Node& node,
      std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs) const override {
    const auto it = std::ranges::find(decls_, impl.name, &execution::Implementation::name);
    if (it == decls_.end() || execution::IdentityOf(*it) != execution::IdentityOf(impl)) {
      return Reject("foreign or changed TFQ6 declaration");
    }
    Tfq6KernelMode mode = Tfq6KernelMode::kA8Dp4a;
    if (impl.name.ends_with(".a16")) {
      mode = Tfq6KernelMode::kA16;
    } else if (impl.name.starts_with("llmp.decode.matrix.") || impl.name.ends_with(".mma")) {
      mode = Tfq6KernelMode::kA8Mma;
    }
    const auto identity = execution::IdentityOf(impl);
    if (node.key == ir::Primitive(ir::Op::kMatMul)) {
      if (inputs.size() != 2 || outputs.size() != 1 || !ValidTfq6Weight(inputs[0]) ||
          inputs[0].desc.ne(2) != 1 || inputs[0].desc.ne(3) != 1 ||
          !DenseContig(inputs[1], Encoding::kF32) || !DenseContig(outputs[0], Encoding::kF32)) {
        return Reject("TFQ6 MatMul operand mismatch");
      }
      if (mode != Tfq6KernelMode::kA16 && !inputs[0].desc.format.params.tfq6_a8) {
        return Reject("TFQ6 A8 MatMul requires tfq6_a8=true weight");
      }
      auto mp = ExtractParts(inputs[0]);
      if (!mp) return std::unexpected(mp.error());
      if (inputs[1].desc.ne(0) != mp->cols || outputs[0].desc.ne(0) != mp->rows ||
          inputs[1].desc.ne(1) != outputs[0].desc.ne(1)) {
        return Reject("TFQ6 MatMul shape mismatch");
      }
      return std::make_unique<MatMulCall>(this, identity, std::move(*mp), inputs[1].tensor,
                                          outputs[0].tensor,
                                          static_cast<std::uint32_t>(inputs[1].desc.ne(1)), mode);
    }
    if (node.key == ir::Fused(ir::FusedKind::kRoutedExperts)) {
      const bool optional_empty =
          inputs.size() >= 6 && inputs.size() <= 11 &&
          std::all_of(inputs.begin() + 6, inputs.end(), [](const SelectedOperand& o) {
            return !static_cast<bool>(o.tensor) && o.parts.empty();
          });
      std::uint64_t ids_stride_elems = 0;
      std::uint64_t weights_stride_elems = 0;
      const bool ids_ok =
          inputs.size() > 4 && DenseRowPitched4B(inputs[4], Encoding::kI32, ids_stride_elems);
      const bool weights_ok =
          inputs.size() > 5 && DenseRowPitched4B(inputs[5], Encoding::kF32, weights_stride_elems);
      if (!optional_empty || outputs.size() != 1 || !ValidTfq6Weight(inputs[0]) ||
          !ValidTfq6Weight(inputs[1]) || !ValidTfq6Weight(inputs[2]) ||
          !DenseContig(inputs[3], Encoding::kF32) || !ids_ok || !weights_ok ||
          !DenseContig(outputs[0], Encoding::kF32)) {
        std::string why = "TFQ6 MoE rejected:";
        if (!optional_empty) why += std::format(" opt(nsrc={})", inputs.size());
        if (outputs.size() != 1) why += std::format(" nout={}", outputs.size());
        for (std::size_t i = 0; i < std::min<std::size_t>(3, inputs.size()); ++i) {
          if (!ValidTfq6Weight(inputs[i])) {
            why += std::format(" w{}(enc={},lay={},ne=[{},{}],r2={},parts={})", i,
                               static_cast<int>(inputs[i].desc.format.encoding),
                               static_cast<int>(inputs[i].desc.format.layout), inputs[i].desc.ne(0),
                               inputs[i].desc.ne(1), inputs[i].desc.format.params.tfq6_rate_x2,
                               inputs[i].parts.size());
          }
        }
        const auto desc_op = [&](const char* label, const SelectedOperand& o, bool ok) {
          if (!ok) {
            why += std::format(
                " {}(has={},enc={},lay={},contig={},ne=[{},{},{}],nb=[{},{},{}])", label,
                static_cast<bool>(o.tensor), static_cast<int>(o.desc.format.encoding),
                static_cast<int>(o.desc.format.layout), ir::IsContiguous(o.desc), o.desc.ne(0),
                o.desc.ne(1), o.desc.ne(2), o.desc.nb[0], o.desc.nb[1], o.desc.nb[2]);
          }
        };
        if (inputs.size() > 3) desc_op("x", inputs[3], DenseContig(inputs[3], Encoding::kF32));
        if (inputs.size() > 4) desc_op("ids", inputs[4], ids_ok);
        if (inputs.size() > 5) desc_op("weights", inputs[5], weights_ok);
        if (!outputs.empty()) desc_op("out", outputs[0], DenseContig(outputs[0], Encoding::kF32));
        return Reject(std::move(why));
      }
      const auto params = node.Params<ir::MoeExpertsParams>();
      Tfq6MoeActMode act_mode{};
      float p0 = 0.0F, p1 = 0.0F;
      if (!MapActivation(params.glu, act_mode, p0, p1)) {
        return Reject("TFQ6 MoE unsupported activation or swapped GLU");
      }
      std::array<MatrixParts, 3> projs;
      for (std::size_t j = 0; j < 3; ++j) {
        if (mode != Tfq6KernelMode::kA16 && !inputs[j].desc.format.params.tfq6_a8) {
          return Reject("TFQ6 A8 MoE requires tfq6_a8=true on all expert projections");
        }
        auto mp = ExtractParts(inputs[j]);
        if (!mp) return std::unexpected(mp.error());
        projs[j] = std::move(*mp);
      }
      const auto num_experts = static_cast<std::uint32_t>(inputs[0].desc.ne(2));
      const auto hidden_dim = static_cast<std::uint32_t>(inputs[0].desc.ne(0));
      const auto inter_dim = static_cast<std::uint32_t>(inputs[0].desc.ne(1));
      const auto top_k = static_cast<std::uint32_t>(inputs[4].desc.ne(0));
      const auto num_tokens = static_cast<std::uint32_t>(inputs[4].desc.ne(1));
      if (num_experts == 0 || num_experts > kMaxExperts || inputs[1].desc.ne(2) != num_experts ||
          inputs[2].desc.ne(2) != num_experts || inputs[1].desc.ne(0) != hidden_dim ||
          inputs[1].desc.ne(1) != inter_dim || inputs[2].desc.ne(0) != inter_dim ||
          inputs[2].desc.ne(1) != hidden_dim || inputs[3].desc.ne(0) != hidden_dim ||
          inputs[3].desc.ne(1) != num_tokens || inputs[5].desc.ne(0) != top_k ||
          inputs[5].desc.ne(1) != num_tokens || outputs[0].desc.ne(0) != hidden_dim ||
          outputs[0].desc.ne(1) != num_tokens) {
        return Reject("TFQ6 MoE geometry mismatch");
      }
      return std::make_unique<MoeCall>(this, identity, std::move(projs), inputs[3].tensor,
                                       inputs[4].tensor, inputs[5].tensor, outputs[0].tensor,
                                       num_experts, num_tokens, top_k,
                                       static_cast<std::uint32_t>(ids_stride_elems),
                                       static_cast<std::uint32_t>(weights_stride_elems), hidden_dim,
                                       inter_dim, act_mode, p0, p1, mode);
    }
    return Reject("TFQ6 unsupported operation");
  }

 private:
  std::vector<execution::Implementation> decls_;
  base::Sha256Digest identity_;
};

}  // namespace

std::expected<std::shared_ptr<const SelectedSource>, std::string> Tfq6SelectedSource() {
  return std::make_shared<Source>();
}

}  // namespace llmp::kernels::decode
