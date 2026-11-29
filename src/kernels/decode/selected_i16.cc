// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "kernels/decode/selected_i16.h"

#include <algorithm>
#include <array>
#include <span>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "kernels/decode/i16_products.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/product_rows.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::decode {
namespace {
using Failure = KernelFailure;
std::unexpected<Failure> Reject(const char* text) {
  return std::unexpected(Failure{.detail = text});
}
struct Geometry {
  TensorRef x, prepared;
  std::array<std::int64_t, 4> x_ne{}, p_ne{};
  std::array<std::uint64_t, 4> x_nb{}, p_nb{};
  std::uint64_t k = 0, rows = 0, x_bytes = 0, p_bytes = 0;
  bool Current() const {
    if (!x || !prepared) return false;
    const auto a = x.facts();
    const auto p = prepared.facts();
    if (!a.current || !p.current || !a.extent || !p.extent || a.type != StorageType::kF32 ||
        p.type != StorageType::kI8 || !p.contiguous || a.ne != x_ne || a.nb != x_nb ||
        p.ne != p_ne || p.nb != p_nb || a.bytes < x_bytes || *a.extent < x_bytes ||
        p.bytes < p_bytes || *p.extent < p_bytes || !AddressOf(a) || AddressOf(a) % 16 ||
        !AddressOf(p) || AddressOf(p) % 8 || a.bytes > UINT64_MAX - AddressOf(a) ||
        p.bytes > UINT64_MAX - AddressOf(p))
      return false;
    return AddressOf(a) >= AddressOf(p) + p.bytes || AddressOf(p) >= AddressOf(a) + a.bytes;
  }
};
class Runtime final : public SelectedLaunch {
 public:
  Runtime(const SelectedSource* source, providers::NativeStream stream)
      : SelectedLaunch(source, stream) {}
  bool faulted() const override { return failed; }
  bool capturable() const override { return true; }
  bool failed = false;
};
class Bound final : public BoundSelectedCall {
 public:
  Bound(Runtime& runtime, Geometry geometry) : runtime_(runtime), geometry_(geometry) {}
  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    if (runtime_.failed || !runtime_.OwnsStream(stream) || !geometry_.Current())
      return Reject("I16 prepare stream or current bindings differ");
    const auto& g = geometry_;
    auto status = i16::RunPrepare({.x = static_cast<const float*>(g.x.facts().data),
                                   .k = g.k,
                                   .rows = g.rows,
                                   .stride = g.x_nb[1] / 4},
                                  g.prepared.facts().data, g.p_bytes, stream.handle);
    if (!status) {
      runtime_.failed = true;
      return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = status.error()});
    }
    return {};
  }

 private:
  Runtime& runtime_;
  const Geometry geometry_;
};
class Call final : public SelectedCall {
 public:
  Call(const SelectedSource* source, Geometry geometry, base::Sha256Digest identity)
      : SelectedCall(source), geometry_(geometry), identity_(identity) {}
  std::uint64_t scratch_bytes() const override { return 0; }
  std::uint64_t host_bytes() const override { return sizeof(Call) + sizeof(Bound) + 128; }
  std::uint64_t launches() const override { return 1; }
  bool lane_safe() const override { return true; }
  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& impl, SelectedLaunch& launch,
      SelectedWorkspace /*workspace*/) const override {
    if (launch.owner() != owner() || execution::IdentityOf(impl) != identity_ ||
        !geometry_.Current())
      return Reject("I16 prepare identity or bindings differ");
    return std::make_unique<Bound>(static_cast<Runtime&>(launch), geometry_);
  }

 private:
  const Geometry geometry_;
  const base::Sha256Digest identity_;
};
class Source final : public SelectedSource {
 public:
  explicit Source(std::vector<execution::Implementation> impls)
      : implementations_(std::move(impls)) {
    base::Sha256 hash;
    hash.Update("explicit-paid-I16-prepare72-align8-one-launch-v1");
    for (const auto& impl : implementations_) {
      const auto identity = execution::IdentityOf(impl);
      hash.Update(std::as_bytes(std::span(identity)));
    }
    identity_ = hash.Finish();
  }
  std::vector<execution::Implementation> Implementations() const override {
    return implementations_;
  }
  std::vector<execution::TunedShape> Tuning(std::uint32_t /*device*/) const override { return {}; }
  bool Owns(std::string_view name) const override {
    return std::ranges::any_of(implementations_, [&](const auto& i) { return i.name == name; });
  }
  bool LaneSafe(std::string_view name) const override { return Owns(name); }
  std::uint64_t persistent_bytes() const override { return 0; }
  std::optional<base::Sha256Digest> ExecutionIdentity() const override { return identity_; }
  std::expected<std::unique_ptr<SelectedCall>, Failure> Lower(
      const execution::Implementation& impl, const ir::Node& node,
      std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs) const override {
    const auto at =
        std::ranges::find(implementations_, impl.name, &execution::Implementation::name);
    if (at == implementations_.end() || execution::IdentityOf(*at) != execution::IdentityOf(impl) ||
        node.key != ir::Fused(ir::FusedKind::kPrepareI16) || node.nsrc != 1 || node.nout != 1 ||
        inputs.size() != 1 || outputs.size() != 1)
      return Reject("I16 prepare declaration or operation differs");
    const auto& x = inputs[0];
    const auto& p = outputs[0];
    Geometry g;
    g.k = x.desc.ne(0);
    g.rows = x.desc.ne(1);
    if (x.desc.format.encoding != format::Encoding::kF32 ||
        x.desc.format.layout != format::Layout::kDense || !x.parts.empty() || !p.parts.empty() ||
        !x.tensor || !p.tensor || !g.k || g.k >= (1ULL << 30) || g.k % 32 || !g.rows ||
        g.rows > 16 || x.desc.ne(2) != 1 || x.desc.ne(3) != 1 ||
        p.desc.format.encoding != format::Encoding::kU8 ||
        p.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(p.desc) ||
        p.desc.shape().ne != ir::ShapeOf({72 * (g.k / 32), g.rows}).ne)
      return Reject("I16 prepare requires ordinary F32 and exact dense byte schema");
    const auto extent = ProductRowsExtent(x.desc.shape().ne, x.desc.nb);
    if (!extent) return Reject("I16 prepare input pitch differs");
    g.x = x.tensor;
    g.prepared = p.tensor;
    g.x_bytes = *extent;
    g.p_bytes = 72 * (g.k / 32) * g.rows;
    const auto xf = g.x.facts();
    const auto pf = g.prepared.facts();
    g.x_ne = xf.ne;
    g.x_nb = xf.nb;
    g.p_ne = pf.ne;
    g.p_nb = pf.nb;
    for (std::size_t d = 0; d < 4; ++d)
      if (xf.ne[d] <= 0 || pf.ne[d] <= 0 || static_cast<std::uint64_t>(xf.ne[d]) != x.desc.ne(d) ||
          static_cast<std::uint64_t>(pf.ne[d]) != p.desc.ne(d) || xf.nb[d] != x.desc.nb[d] ||
          pf.nb[d] != p.desc.nb[d])
        return Reject("I16 prepare physical descriptor differs");
    return std::make_unique<Call>(this, g, execution::IdentityOf(impl));
  }
  std::expected<std::unique_ptr<SelectedLaunch>, Failure> Launch(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent) const override {
    const auto facts = providers::QueryDeviceFacts(device);
    if (!facts || !CompiledFor(facts->architecture / 10) || persistent.bytes)
      return Reject("I16 prepare device or persistent workspace differs");
    const auto native = execution.Submission(stream);
    if (!native) return Reject("I16 prepare submission stream unavailable");
    return std::make_unique<Runtime>(this, *native);
  }

 private:
  std::vector<execution::Implementation> implementations_;
  base::Sha256Digest identity_{};
};
}  // namespace
std::expected<std::shared_ptr<const SelectedSource>, std::string> I16PrepareSelectedSource() {
  std::vector<execution::Implementation> impls;
  for (const auto& impl : decode::Implementations()) {
    const auto bound = decode::Bind(impl);
    if (bound && bound->tmpl == Template::kPrepareI16) impls.push_back(impl);
  }
  if (impls.empty()) return std::unexpected("I16 prepare implementation missing");
  return std::make_shared<Source>(std::move(impls));
}
}  // namespace llmp::kernels::decode
