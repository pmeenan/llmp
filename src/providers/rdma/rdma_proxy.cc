// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/rdma/rdma_proxy.h"

#include <chrono>

#include "platform/thread_affinity.h"
namespace llmp::providers {
CollectiveError RdmaProxy::CurrentError() const {
  auto host = std::atomic_ref(ring->host_error).load(std::memory_order_acquire);
  return static_cast<CollectiveError>(
      host ? host : std::atomic_ref(ring->gpu_error).load(std::memory_order_acquire));
}
void RdmaProxy::Abort(CollectiveError error) {
  unsigned clear = 0;
  std::atomic_ref(ring->host_error)
      .compare_exchange_strong(clear, static_cast<unsigned>(error), std::memory_order_release);
}
void RdmaProxy::Run(std::stop_token stop, VerbsLink& link) {
  platform::PinCurrentThread();
  uint64_t seen[4]{};
  unsigned pending[4]{};
  using Clock = std::chrono::steady_clock;
  auto deadline = Clock::time_point::max();
  while (CurrentError() == CollectiveError::kNone) {
    // The stream has retired before stop. Scan all slots at least once
    // after observing the request, even if no writes were pending.
    const bool draining = stop.stop_requested();
    if (draining) {
      if (deadline == Clock::time_point::max()) deadline = Clock::now() + std::chrono::seconds(5);
      if (Clock::now() >= deadline) return Abort(CollectiveError::kTimeout);
    }
    for (unsigned i = 0; i < 4; ++i) {
      auto& slot = ring->slots[i];
      auto seq = std::atomic_ref(slot.doorbell).load(std::memory_order_acquire);
      if (seq == seen[i]) continue;
      if (pending[i] || seq <= seen[i] || SeqSession(seq) != ring->session ||
          slot.bytes > link.local.chunk)
        return Abort(CollectiveError::kDesync);
      seen[i] = seq;
      pending[i] = slot.bytes > kStripeThreshold ? 2 : 1;
      for (unsigned r = 0; r < pending[i]; ++r)
        if (!link.Post(r, i, seq, static_cast<unsigned>(slot.bytes)))
          return Abort(CollectiveError::kLinkDown);
    }
    if (draining && !pending[0] && !pending[1] && !pending[2] && !pending[3]) return;
    for (auto& rail : link.rails) {
      ibv_wc wc{};
      int n = ibv_poll_cq(rail.cq, 1, &wc);
      if (!n) continue;
      if (n < 0 || wc.status != IBV_WC_SUCCESS) return Abort(CollectiveError::kLinkDown);
      unsigned i = wc.wr_id % 4;
      if (wc.wr_id != seen[i] || !pending[i]) return Abort(CollectiveError::kDesync);
      if (!--pending[i]) {
        std::atomic_ref(ring->slots[i].tx_free_seq).store(wc.wr_id, std::memory_order_release);
        ++completed;
      }
    }
  }
}
}  // namespace llmp::providers
