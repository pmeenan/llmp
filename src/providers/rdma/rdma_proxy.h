// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RDMA_RDMA_PROXY_H_
#define LLMP_RDMA_RDMA_PROXY_H_
#include <atomic>
#include <thread>

#include "providers/rdma/verbs_link.h"
namespace llmp::providers {
struct RdmaProxy {
  CollectiveRing* ring{};
  std::atomic<uint64_t> completed{};
  std::atomic<bool> running{};
  std::jthread worker;
  CollectiveError CurrentError() const;
  void Abort(CollectiveError error);
  void Run(std::stop_token stop, VerbsLink& link);
};
}  // namespace llmp::providers
#endif
