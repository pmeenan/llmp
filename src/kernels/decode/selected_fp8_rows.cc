// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "kernels/decode/selected_fp8_rows.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/product_rows.h"
#include "kernels/decode/products.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::decode {
namespace {
using Failure = KernelFailure;
std::unexpected<Failure> Reject(const char* text) {
  return std::unexpected(Failure{.detail = text});
}
// The prepared rows' kind: block-FP8 (XM1) or declared-W4A4 NVFP4 (NV4P).
struct Kind {
  Template tmpl;
  ir::FusedKind op;
  std::uint64_t (*bytes)(std::uint64_t, std::uint64_t);
  Status (*run)(const float*, std::uint64_t, std::uint64_t, std::uint64_t, void*, std::uint64_t,
                Stream);
  const char* identity;
};
constexpr std::uint64_t Fp8Bytes(std::uint64_t k, std::uint64_t rows) {
  return ir::Fp8PreparedBytes(k, rows);
}
constexpr std::uint64_t Fp4Bytes(std::uint64_t k, std::uint64_t rows) {
  return ir::Fp4PreparedBytes(k, rows);
}
constexpr std::uint64_t Q8Bytes(std::uint64_t k, std::uint64_t rows) {
  return ir::Q8PreparedBytes(k, rows);
}
constexpr Kind kFp8Rows{Template::kPrepareFp8Rows, ir::FusedKind::kPrepareFp8Rows, &Fp8Bytes,
                        &RunFp8Prepare,
                        "fp8-rows-prepare-codes-then-scales256-align16-one-launch-v1"};
constexpr Kind kFp4Rows{Template::kPrepareFp4Rows, ir::FusedKind::kPrepareFp4Rows, &Fp4Bytes,
                        &RunFp4Prepare,
                        "fp4-rows-prepare-codes-atoms-rowscales256-align16-one-launch-v1"};
constexpr Kind kQ8Rows{Template::kPrepareQ8Rows, ir::FusedKind::kPrepareQ8Rows, &Q8Bytes, nullptr,
                       "q8-rows-prepare-q1-pq2-align16-one-launch-v2"};
struct Geometry {
  const Kind* kind = nullptr;
  ir::Q8PrepareLayout q8_layout = ir::Q8PrepareLayout::kQ1BitTransposed;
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
        !AddressOf(p) || AddressOf(p) % 16 || a.bytes > UINT64_MAX - AddressOf(a) ||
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
      return Reject("FP8 rows prepare stream or current bindings differ");
    const auto& g = geometry_;
    auto status = g.kind->op == ir::FusedKind::kPrepareQ8Rows
                      ? RunQ8Prepare(static_cast<const float*>(g.x.facts().data), g.rows,
                                     g.rows == 1 ? g.k : g.x_nb[1] / sizeof(float), g.k,
                                     g.prepared.facts().data, g.p_bytes, g.q8_layout, stream.handle)
                      : g.kind->run(static_cast<const float*>(g.x.facts().data), g.rows,
                                    g.rows == 1 ? g.k : g.x_nb[1] / sizeof(float), g.k,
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
      return Reject("FP8 rows prepare identity or bindings differ");
    return std::make_unique<Bound>(static_cast<Runtime&>(launch), geometry_);
  }

 private:
  const Geometry geometry_;
  const base::Sha256Digest identity_;
};
class Source final : public SelectedSource {
 public:
  Source(const Kind& kind, std::vector<execution::Implementation> impls)
      : kind_(kind), implementations_(std::move(impls)) {
    base::Sha256 hash;
    hash.Update(kind_.identity);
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
        node.key != ir::Fused(kind_.op) || node.nsrc != 1 || node.nout != 1 || inputs.size() != 1 ||
        outputs.size() != 1)
      return Reject("FP8 rows prepare declaration or operation differs");
    const auto& x = inputs[0];
    const auto& p = outputs[0];
    Geometry g;
    g.kind = &kind_;
    if (kind_.op == ir::FusedKind::kPrepareQ8Rows) {
      if (node.params.size() < sizeof(ir::Q8PrepareParams))
        return Reject("Q8 rows prepare parameters differ");
      g.q8_layout = node.Params<ir::Q8PrepareParams>().layout;
      const auto bound = decode::Bind(*at);
      const bool ok_layout = bound && ((bound->gate == DecoderId::kQ1_0Blocks &&
                                        g.q8_layout == ir::Q8PrepareLayout::kQ1BitTransposed) ||
                                       (bound->gate == DecoderId::kPq2_0Blocks &&
                                        g.q8_layout == ir::Q8PrepareLayout::kPq2Stride4));
      if (!ok_layout) return Reject("Q8 rows prepare layout and implementation differ");
    }
    g.k = x.desc.ne(0);
    g.rows = x.desc.ne(1);
    if (x.desc.format.encoding != format::Encoding::kF32 ||
        x.desc.format.layout != format::Layout::kDense || !x.parts.empty() || !p.parts.empty() ||
        !x.tensor || !p.tensor || kind_.bytes(g.k, g.rows) == 0 || g.rows > kMaxMatrixRows ||
        x.desc.ne(2) != 1 || x.desc.ne(3) != 1 || p.desc.format.encoding != format::Encoding::kU8 ||
        p.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(p.desc) ||
        p.desc.shape().ne != ir::ShapeOf({kind_.bytes(g.k, g.rows)}).ne)
      return Reject("FP8 rows prepare requires one batch of F32 rows and its exact byte schema");
    const auto extent = ProductRowsExtent(x.desc.shape().ne, x.desc.nb);
    if (!extent) return Reject("FP8 rows prepare input pitch differs");
    g.x = x.tensor;
    g.prepared = p.tensor;
    g.x_bytes = *extent;
    g.p_bytes = kind_.bytes(g.k, g.rows);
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
        return Reject("FP8 rows prepare physical descriptor differs");
    return std::make_unique<Call>(this, g, execution::IdentityOf(impl));
  }
  std::expected<std::unique_ptr<SelectedLaunch>, Failure> Launch(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent) const override {
    const auto facts = providers::QueryDeviceFacts(device);
    if (!facts || !CompiledFor(facts->architecture / 10) || persistent.bytes)
      return Reject("FP8 rows prepare device or persistent workspace differs");
    const auto native = execution.Submission(stream);
    if (!native) return Reject("FP8 rows prepare submission stream unavailable");
    return std::make_unique<Runtime>(this, *native);
  }

 private:
  const Kind& kind_;
  std::vector<execution::Implementation> implementations_;
  base::Sha256Digest identity_{};
};
std::expected<std::shared_ptr<const SelectedSource>, std::string> RowsPrepareSource(
    const Kind& kind) {
  std::vector<execution::Implementation> impls;
  for (const auto& impl : decode::Implementations()) {
    const auto bound = decode::Bind(impl);
    if (bound && bound->tmpl == kind.tmpl) impls.push_back(impl);
  }
  if (impls.empty()) return std::unexpected("rows prepare implementation missing");
  return std::make_shared<Source>(kind, std::move(impls));
}

struct NormKind {
  Template tmpl;
  ir::FusedKind op;
  std::uint64_t (*bytes)(std::uint64_t, std::uint64_t);
  Status (*run)(const float*, std::uint64_t, std::uint64_t, const float*, float, std::uint64_t,
                void*, std::uint64_t, void*, bool, Stream);
  const char* identity;
};
constexpr NormKind kNormFp8{Template::kRmsNormPrepareFp8, ir::FusedKind::kRmsNormPrepareFp8,
                            &Fp8Bytes, &RunRmsNormFp8Prepare,
                            "rms-norm-fp8-rows-prepare-codes-scales256-opt-norm-bf16-v2"};
constexpr NormKind kNormFp4{Template::kRmsNormPrepareFp4, ir::FusedKind::kRmsNormPrepareFp4,
                            &Fp4Bytes, &RunRmsNormFp4Prepare,
                            "rms-norm-fp4-rows-prepare-codes-atoms-rowscales256-opt-norm-bf16-v1"};

struct NormGeometry {
  const NormKind* kind = nullptr;
  TensorRef x, w, prepared, normed;
  TensorRef w0, w1, y0, y1;
  std::array<std::int64_t, 4> x_ne{}, w_ne{}, p_ne{}, n_ne{};
  std::array<std::uint64_t, 4> x_nb{}, w_nb{}, p_nb{}, n_nb{};
  std::array<std::int64_t, 4> w0_ne{}, w1_ne{}, y0_ne{}, y1_ne{};
  std::array<std::uint64_t, 4> w0_nb{}, w1_nb{}, y0_nb{}, y1_nb{};
  std::uint64_t k = 0, rows = 0, x_bytes = 0, w_bytes = 0, p_bytes = 0, n_bytes = 0;
  std::uint64_t n0 = 0, n1 = 0, w0_bytes = 0, w1_bytes = 0, y0_bytes = 0, y1_bytes = 0;
  float eps = 0.0F;
  bool emit_norm = false;
  bool norm_bf16 = false;
  bool bf16_projs = false;
  bool Current() const {
    if (!x || !w || !prepared || (emit_norm && !normed) ||
        (bf16_projs && (!w0 || !w1 || !y0 || !y1)))
      return false;
    const auto a = x.facts();
    const auto wf = w.facts();
    const auto p = prepared.facts();
    if (!a.current || !wf.current || !p.current || !a.extent || !wf.extent || !p.extent ||
        a.type != StorageType::kF32 || wf.type != StorageType::kF32 || !wf.contiguous ||
        p.type != StorageType::kI8 || !p.contiguous || a.ne != x_ne || a.nb != x_nb ||
        wf.ne != w_ne || wf.nb != w_nb || p.ne != p_ne || p.nb != p_nb || a.bytes < x_bytes ||
        *a.extent < x_bytes || wf.bytes < w_bytes || *wf.extent < w_bytes || p.bytes < p_bytes ||
        *p.extent < p_bytes || !AddressOf(a) || AddressOf(a) % 16 || !AddressOf(wf) ||
        AddressOf(wf) % 16 || !AddressOf(p) || AddressOf(p) % 16 ||
        a.bytes > UINT64_MAX - AddressOf(a) || wf.bytes > UINT64_MAX - AddressOf(wf) ||
        p.bytes > UINT64_MAX - AddressOf(p))
      return false;
    const auto apart = [](std::uint64_t u, std::uint64_t ub, std::uint64_t v, std::uint64_t vb) {
      return u >= v + vb || v >= u + ub;
    };
    if (!apart(AddressOf(a), a.bytes, AddressOf(p), p.bytes) ||
        !apart(AddressOf(wf), wf.bytes, AddressOf(p), p.bytes))
      return false;
    if (emit_norm) {
      const auto n = normed.facts();
      const StorageType want_type = norm_bf16 ? StorageType::kBF16 : StorageType::kF32;
      if (!n.current || !n.extent || n.type != want_type || !n.contiguous || n.ne != n_ne ||
          n.nb != n_nb || n.bytes < n_bytes || *n.extent < n_bytes || !AddressOf(n) ||
          AddressOf(n) % 16 || n.bytes > UINT64_MAX - AddressOf(n))
        return false;
      if (!apart(AddressOf(a), a.bytes, AddressOf(n), n.bytes) ||
          !apart(AddressOf(wf), wf.bytes, AddressOf(n), n.bytes) ||
          !apart(AddressOf(p), p.bytes, AddressOf(n), n.bytes))
        return false;
    }
    if (bf16_projs) {
      const auto f_w0 = w0.facts();
      const auto f_w1 = w1.facts();
      const auto f_y0 = y0.facts();
      const auto f_y1 = y1.facts();
      const auto ok_f =
          [](const TensorFacts& f, StorageType t, const std::array<std::int64_t, 4>& ne,
             const std::array<std::uint64_t, 4>& nb, std::uint64_t bytes, std::uint64_t align) {
            return f.current && f.extent && f.type == t && f.contiguous && f.ne == ne &&
                   f.nb == nb && f.bytes >= bytes && *f.extent >= bytes && AddressOf(f) != 0 &&
                   AddressOf(f) % align == 0 && f.bytes <= UINT64_MAX - AddressOf(f);
          };
      if (!ok_f(f_w0, StorageType::kBF16, w0_ne, w0_nb, w0_bytes, 16) ||
          !ok_f(f_w1, StorageType::kBF16, w1_ne, w1_nb, w1_bytes, 16) ||
          !ok_f(f_y0, StorageType::kF32, y0_ne, y0_nb, y0_bytes, 4) ||
          !ok_f(f_y1, StorageType::kF32, y1_ne, y1_nb, y1_bytes, 4))
        return false;
    }
    return true;
  }
};
class NormBound final : public BoundSelectedCall {
 public:
  NormBound(Runtime& runtime, NormGeometry geometry) : runtime_(runtime), geometry_(geometry) {}
  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    if (runtime_.failed || !runtime_.OwnsStream(stream) || !geometry_.Current())
      return Reject("rms_norm prepare stream or current bindings differ");
    const auto& g = geometry_;
    Status status;
    if (g.bf16_projs) {
      status = RunRmsNormFp8PrepareBf16Projs(static_cast<const float*>(g.x.facts().data), g.rows,
                                             g.rows == 1 ? g.k : g.x_nb[1] / sizeof(float),
                                             static_cast<const float*>(g.w.facts().data), g.eps,
                                             g.k, g.prepared.facts().data, g.p_bytes,
                                             g.w0.facts().data, g.n0, g.w1.facts().data, g.n1,
                                             static_cast<float*>(g.y0.facts().data),
                                             static_cast<float*>(g.y1.facts().data), stream.handle);
    } else {
      status = g.kind->run(
          static_cast<const float*>(g.x.facts().data), g.rows,
          g.rows == 1 ? g.k : g.x_nb[1] / sizeof(float),
          static_cast<const float*>(g.w.facts().data), g.eps, g.k, g.prepared.facts().data,
          g.p_bytes, g.emit_norm ? g.normed.facts().data : nullptr, g.norm_bf16, stream.handle);
    }
    if (!status) {
      runtime_.failed = true;
      return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = status.error()});
    }
    return {};
  }

 private:
  Runtime& runtime_;
  const NormGeometry geometry_;
};
class NormCall final : public SelectedCall {
 public:
  NormCall(const SelectedSource* source, NormGeometry geometry, base::Sha256Digest identity)
      : SelectedCall(source), geometry_(geometry), identity_(identity) {}
  std::uint64_t scratch_bytes() const override { return 0; }
  std::uint64_t host_bytes() const override { return sizeof(NormCall) + sizeof(NormBound) + 128; }
  std::uint64_t launches() const override { return 1; }
  bool lane_safe() const override { return true; }
  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& impl, SelectedLaunch& launch,
      SelectedWorkspace /*workspace*/) const override {
    if (launch.owner() != owner() || execution::IdentityOf(impl) != identity_ ||
        !geometry_.Current())
      return Reject("rms_norm prepare identity or bindings differ");
    return std::make_unique<NormBound>(static_cast<Runtime&>(launch), geometry_);
  }

 private:
  const NormGeometry geometry_;
  const base::Sha256Digest identity_;
};
class NormSource final : public SelectedSource {
 public:
  NormSource(const NormKind& kind, std::vector<execution::Implementation> impls)
      : kind_(kind), implementations_(std::move(impls)) {
    base::Sha256 hash;
    hash.Update(kind_.identity);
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
    const bool bf16_projs =
        kind_.op == ir::FusedKind::kRmsNormPrepareFp8 && node.nsrc == 4 && inputs.size() == 4;
    if (at == implementations_.end() || execution::IdentityOf(*at) != execution::IdentityOf(impl) ||
        node.key != ir::Fused(kind_.op) || (!bf16_projs && (node.nsrc != 2 || inputs.size() != 2)))
      return Reject("rms_norm prepare declaration or operation differs");
    const auto params = node.Params<ir::NormPrepareParams>();
    const std::size_t want_out = bf16_projs ? 3U : (params.emit_norm ? 2U : 1U);
    if (node.nout != want_out || outputs.size() != want_out ||
        (bf16_projs && (params.emit_norm || params.norm_bf16)))
      return Reject("rms_norm prepare output count differs");
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const auto& p = outputs[0];
    NormGeometry g;
    g.kind = &kind_;
    g.k = x.desc.ne(0);
    g.rows = x.desc.ne(1);
    g.eps = params.eps;
    if (!(g.eps > 0.0F) || !std::isfinite(g.eps))
      return Reject("rms_norm prepare requires positive finite eps");
    g.emit_norm = params.emit_norm;
    g.norm_bf16 = params.norm_bf16;
    g.bf16_projs = bf16_projs;
    const std::uint64_t p_bytes = kind_.bytes(g.k, g.rows);
    if (x.desc.format.encoding != format::Encoding::kF32 ||
        x.desc.format.layout != format::Layout::kDense || !x.parts.empty() || !w.parts.empty() ||
        !p.parts.empty() || !x.tensor || !w.tensor || !p.tensor || p_bytes == 0 ||
        g.rows > kMaxMatrixRows || x.desc.ne(2) != 1 || x.desc.ne(3) != 1 ||
        w.desc.format.encoding != format::Encoding::kF32 ||
        w.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(w.desc) ||
        w.desc.shape().ne != ir::ShapeOf({g.k}).ne ||
        p.desc.format.encoding != format::Encoding::kU8 ||
        p.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(p.desc) ||
        p.desc.shape().ne != ir::ShapeOf({p_bytes}).ne)
      return Reject("rms_norm prepare requires F32 rows, 1D F32 weight and exact payload");
    const auto extent = ProductRowsExtent(x.desc.shape().ne, x.desc.nb);
    if (!extent) return Reject("rms_norm prepare input pitch differs");
    g.x = x.tensor;
    g.w = w.tensor;
    g.prepared = p.tensor;
    g.x_bytes = *extent;
    g.w_bytes = g.k * sizeof(float);
    g.p_bytes = p_bytes;
    const auto match_desc = [](const TensorFacts& f, const ir::TensorDesc& d,
                               std::array<std::int64_t, 4>& ne, std::array<std::uint64_t, 4>& nb) {
      ne = f.ne;
      nb = f.nb;
      for (std::size_t i = 0; i < 4; ++i)
        if (f.ne[i] <= 0 || static_cast<std::uint64_t>(f.ne[i]) != d.ne(i) || f.nb[i] != d.nb[i])
          return false;
      return true;
    };
    if (!match_desc(g.x.facts(), x.desc, g.x_ne, g.x_nb) ||
        !match_desc(g.w.facts(), w.desc, g.w_ne, g.w_nb) ||
        !match_desc(g.prepared.facts(), p.desc, g.p_ne, g.p_nb))
      return Reject("rms_norm prepare physical descriptor differs");
    if (g.bf16_projs) {
      const auto& w0 = inputs[2];
      const auto& w1 = inputs[3];
      const auto& y0 = outputs[1];
      const auto& y1 = outputs[2];
      const auto ok_w = [&](const SelectedOperand& op) {
        return op.parts.empty() && op.tensor &&
               op.desc.format.encoding == format::Encoding::kBF16 &&
               op.desc.format.layout == format::Layout::kDense && ir::IsContiguous(op.desc) &&
               op.desc.ne(0) == g.k && op.desc.ne(1) > 0 && op.desc.ne(1) % 8 == 0 &&
               op.desc.ne(2) == 1 && op.desc.ne(3) == 1;
      };
      const auto ok_y = [&](const SelectedOperand& op, std::uint64_t n) {
        return op.parts.empty() && op.tensor && op.desc.format.encoding == format::Encoding::kF32 &&
               op.desc.format.layout == format::Layout::kDense && ir::IsContiguous(op.desc) &&
               op.desc.shape().ne == ir::ShapeOf({n, g.rows}).ne;
      };
      if (!ok_w(w0) || !ok_w(w1) || w0.desc.ne(1) + w1.desc.ne(1) > 128 ||
          !ok_y(y0, w0.desc.ne(1)) || !ok_y(y1, w1.desc.ne(1)))
        return Reject(
            "rms_norm prepare bf16 projs requires contiguous BF16 weights and F32 outputs");
      g.w0 = w0.tensor;
      g.w1 = w1.tensor;
      g.y0 = y0.tensor;
      g.y1 = y1.tensor;
      g.n0 = w0.desc.ne(1);
      g.n1 = w1.desc.ne(1);
      g.w0_bytes = g.k * g.n0 * 2;
      g.w1_bytes = g.k * g.n1 * 2;
      g.y0_bytes = g.rows * g.n0 * 4;
      g.y1_bytes = g.rows * g.n1 * 4;
      if (!match_desc(g.w0.facts(), w0.desc, g.w0_ne, g.w0_nb) ||
          !match_desc(g.w1.facts(), w1.desc, g.w1_ne, g.w1_nb) ||
          !match_desc(g.y0.facts(), y0.desc, g.y0_ne, g.y0_nb) ||
          !match_desc(g.y1.facts(), y1.desc, g.y1_ne, g.y1_nb))
        return Reject("rms_norm prepare bf16 projs physical descriptor differs");
    }
    if (g.emit_norm) {
      const auto& n = outputs[1];
      const auto want_enc = g.norm_bf16 ? format::Encoding::kBF16 : format::Encoding::kF32;
      if (!n.parts.empty() || !n.tensor || n.desc.format.encoding != want_enc ||
          n.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(n.desc) ||
          n.desc.shape().ne != x.desc.shape().ne)
        return Reject("rms_norm prepare normed output must be contiguous matching x and encoding");
      g.normed = n.tensor;
      g.n_bytes = g.rows * g.k * (g.norm_bf16 ? 2 : 4);
      if (!match_desc(g.normed.facts(), n.desc, g.n_ne, g.n_nb))
        return Reject("rms_norm prepare normed physical descriptor differs");
    }
    return std::make_unique<NormCall>(this, g, execution::IdentityOf(impl));
  }
  std::expected<std::unique_ptr<SelectedLaunch>, Failure> Launch(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent) const override {
    const auto facts = providers::QueryDeviceFacts(device);
    if (!facts || !CompiledFor(facts->architecture / 10) || persistent.bytes)
      return Reject("rms_norm prepare device or persistent workspace differs");
    const auto native = execution.Submission(stream);
    if (!native) return Reject("rms_norm prepare submission stream unavailable");
    return std::make_unique<Runtime>(this, *native);
  }

 private:
  const NormKind& kind_;
  std::vector<execution::Implementation> implementations_;
  base::Sha256Digest identity_{};
};
std::expected<std::shared_ptr<const SelectedSource>, std::string> NormPrepareSource(
    const NormKind& kind) {
  std::vector<execution::Implementation> impls;
  for (const auto& impl : decode::Implementations()) {
    const auto bound = decode::Bind(impl);
    if (bound && bound->tmpl == kind.tmpl) impls.push_back(impl);
  }
  if (impls.empty()) return std::unexpected("rms_norm prepare implementation missing");
  return std::make_shared<NormSource>(kind, std::move(impls));
}
}  // namespace
std::expected<std::shared_ptr<const SelectedSource>, std::string> Fp8RowsPrepareSelectedSource() {
  return RowsPrepareSource(kFp8Rows);
}
std::expected<std::shared_ptr<const SelectedSource>, std::string> Fp4RowsPrepareSelectedSource() {
  return RowsPrepareSource(kFp4Rows);
}
std::expected<std::shared_ptr<const SelectedSource>, std::string>
RmsNormFp8PrepareSelectedSource() {
  return NormPrepareSource(kNormFp8);
}
std::expected<std::shared_ptr<const SelectedSource>, std::string>
RmsNormFp4PrepareSelectedSource() {
  return NormPrepareSource(kNormFp4);
}
std::expected<std::shared_ptr<const SelectedSource>, std::string> Q8RowsPrepareSelectedSource() {
  return RowsPrepareSource(kQ8Rows);
}
}  // namespace llmp::kernels::decode
