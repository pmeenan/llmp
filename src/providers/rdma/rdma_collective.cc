// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/rdma/rdma_collective.h"

#include <cstring>
namespace llmp::providers {
std::unique_ptr<CollectiveProvider> MakeRoceProvider(unsigned rank, CollectiveLimits limits,
                                                     std::array<std::string, 2> names) {
  return std::make_unique<RdmaCollectiveProvider>(rank, limits, std::move(names));
}
uint64_t RdmaCollectiveProvider::PoolBytes(CollectiveLimits l) const {
  if (l.world_size != 2 || l.pipeline_depth != 2 || l.ring_slots != 4 || !l.max_chunk_bytes ||
      l.max_chunk_bytes % 16 || l.max_chunk_bytes > UINT32_MAX)
    return 0;
  return sizeof(CollectiveRing) + 8 * l.max_chunk_bytes;
}
std::expected<void, Failure> RdmaCollectiveProvider::Register(CollectivePool p) {
  std::lock_guard lock(lifecycle_);
  auto bytes = PoolBytes(limits_);
  if (pool_.host && pool_.host == p.host && pool_.device == p.device && p.bytes >= bytes) return {};
  if (pool_.host || rank_ > 1 || !p.host || !p.device || !bytes || p.bytes < bytes ||
      (reinterpret_cast<uint64_t>(p.host) | p.device) % 64)
    return std::unexpected(Failure{ProviderError::kInvalid, "invalid pool"});
  p.bytes = bytes;
  for (unsigned i = 0; i < 2; ++i)
    if (!link_.rails[i].Open(names_[i], p, link_.local.endpoints[i])) {
      link_.Close();
      return std::unexpected(Failure{ProviderError::kFailed, "open RoCE rail"});
    }
  pool_ = p;
  proxy_.ring = new (p.host) CollectiveRing{};
  proxy_.completed = 0;
  return {};
}
std::expected<std::vector<std::byte>, Failure> RdmaCollectiveProvider::Offer(uint16_t session) {
  std::lock_guard lock(lifecycle_);
  if (!pool_.host || proxy_.worker.joinable() || proxy_.CurrentError() != CollectiveError::kNone ||
      offered_ || session <= max_session_)
    return std::unexpected(Failure{ProviderError::kInvalid, "bad session"});
  max_session_ = session;
  offered_ = true;
  proxy_.ring->session = session;
  auto& o = link_.local;
  o.version = 1;
  o.session = session;
  o.rank = rank_;
  o.addr = reinterpret_cast<uint64_t>(pool_.host);
  o.chunk = limits_.max_chunk_bytes;
  auto bytes = std::as_bytes(std::span(&o, 1));
  return std::vector<std::byte>(bytes.begin(), bytes.end());
}
std::expected<void, Failure> RdmaCollectiveProvider::Connect(std::span<const std::byte> bytes) {
  std::lock_guard lock(lifecycle_);
  auto& o = link_.peer;
  if (!offered_ || bytes.size() != sizeof(o))
    return std::unexpected(Failure{ProviderError::kInvalid, "bad offer"});
  memcpy(&o, bytes.data(), sizeof(o));
  if (o.version != 1 || o.session != max_session_ || o.rank != 1 - rank_ ||
      o.chunk != limits_.max_chunk_bytes || !o.addr || o.addr % 64 ||
      o.addr > UINT64_MAX - pool_.bytes)
    return std::unexpected(Failure{ProviderError::kInvalid, "peer mismatch"});
  offered_ = false;
  for (unsigned i = 0; i < 2; ++i)
    if (!link_.rails[i].Connect(o.endpoints[i])) {
      proxy_.Abort(CollectiveError::kLinkDown);
      return std::unexpected(Failure{ProviderError::kFailed, "connect RoCE"});
    }
  proxy_.running = true;
  proxy_.worker = std::jthread([this](std::stop_token stop) {
    proxy_.Run(stop, link_);
    proxy_.running = false;
  });
  return {};
}
std::expected<void, Failure> RdmaCollectiveProvider::Queue(NativeStream stream,
                                                           const CollectiveCall& c) {
  std::lock_guard lock(lifecycle_);
  if (!proxy_.running || proxy_.CurrentError() != CollectiveError::kNone)
    return std::unexpected(Failure{ProviderError::kFailed, "link disconnected"});
  const bool needs_input = c.op != CollectiveOp::kBroadcast || rank_ == c.root;
  auto p = PlanChunks(c, limits_);
  if (!p ||
      (c.op == CollectiveOp::kVocabArgmax && (c.input | c.output) % alignof(VocabCandidate)) ||
      (needs_input && c.input > UINT64_MAX - p->bytes) ||
      c.output > UINT64_MAX - p->bytes * (c.op == CollectiveOp::kAllGather ? 2u : 1u) || !c.phase ||
      c.phase % 64 || (p->bytes && ((needs_input && !c.input) || !c.output)) ||
      (c.op == CollectiveOp::kAllReduceSum && c.element == CollectiveElement::kByte))
    return std::unexpected(Failure{ProviderError::kInvalid, "bad call"});
  if (!LaunchCollective(stream, c, *p, pool_.device, rank_, limits_.max_chunk_bytes)) {
    proxy_.Abort(CollectiveError::kLocalAbort);
    return std::unexpected(Failure{ProviderError::kFailed, "launch"});
  }
  return {};
}
LinkHealth RdmaCollectiveProvider::Health() const {
  std::lock_guard lock(lifecycle_);
  if (!proxy_.ring) return {};
  const bool running = proxy_.running;
  const auto error = proxy_.CurrentError();
  return {running && error == CollectiveError::kNone, error, max_session_, proxy_.completed.load()};
}
void RdmaCollectiveProvider::Abort(CollectiveError e) {
  std::lock_guard lock(lifecycle_);
  if (proxy_.ring) proxy_.Abort(e);
}
void RdmaCollectiveProvider::Disconnect() {
  std::lock_guard lock(lifecycle_);
  // Request a final scan and join before transitioning the QPs to ERR.
  proxy_.worker = {};
  link_.Close();
  proxy_.ring = nullptr;
  pool_ = {};
  offered_ = false;
}
}  // namespace llmp::providers
