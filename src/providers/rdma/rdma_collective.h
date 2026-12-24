// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RDMA_RDMA_COLLECTIVE_H_
#define LLMP_RDMA_RDMA_COLLECTIVE_H_
#include <mutex>

#include "providers/rdma/rdma_proxy.h"
#include "providers/roce.h"
namespace llmp::providers {
class RdmaCollectiveProvider final : public CollectiveProvider {
 public:
  RdmaCollectiveProvider(unsigned rank, CollectiveLimits limits, std::array<std::string, 2> names)
      : rank_(rank), limits_(limits), names_(std::move(names)) {}
  ~RdmaCollectiveProvider() override { Disconnect(); }
  CollectiveFacts Facts() const override { return {"roce-v1", rank_, 2, true, true, limits_}; }
  uint64_t PoolBytes(CollectiveLimits) const override;
  std::expected<void, Failure> Register(CollectivePool) override;
  std::expected<std::vector<std::byte>, Failure> Offer(uint16_t) override;
  std::expected<void, Failure> Connect(std::span<const std::byte>) override;
  std::expected<void, Failure> Queue(NativeStream, const CollectiveCall&) override;
  LinkHealth Health() const override;
  void Abort(CollectiveError) override;
  void Disconnect() override;

 private:
  unsigned rank_;
  CollectiveLimits limits_;
  std::array<std::string, 2> names_;
  CollectivePool pool_{};
  VerbsLink link_;
  RdmaProxy proxy_;
  mutable std::mutex lifecycle_;
  uint16_t max_session_{};
  bool offered_{};
};
}  // namespace llmp::providers
#endif
