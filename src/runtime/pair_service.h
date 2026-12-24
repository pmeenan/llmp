// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_RUNTIME_PAIR_SERVICE_H_
#define LLMP_RUNTIME_PAIR_SERVICE_H_
#include "runtime/pair_serving.h"
namespace llmp::runtime::pair {
class Service {
 public:
  Service(Server&, const config::DevPair&);
  ~Service();
  Status Open();
  bool Follow(int stop_fd);
  Status Release();
  bool active() const { return ready() && root_ && root_->active(); }
  std::uint16_t session() const { return transport_session_; }
  void Poll();
  void RequestReset() { *reset_ = true; }
  auto ResetCallback() const {
    return [reset = reset_] { *reset = true; };
  }
  bool ready() const { return ready_.load() && !reset_->load(); }
  Status Activate(Served&);
  bool Shutdown();
  bool CoordinateEntry(Verb verb, const PairEntry& entry);

 private:
  Server& server_;
  const config::DevPair& config_;
  Identity identity_;
  Timeout timeout_;
  ServingHooks hooks_;
  std::unique_ptr<TcpPairLink> listener_, link_;
  std::optional<Conductor> root_;
  std::uint16_t transport_session_ = 0;
  std::uint64_t sequence_ = 0;
  Deadline heartbeat_{};
  std::atomic<bool> ready_{false};
  std::shared_ptr<std::atomic<bool>> reset_ = std::make_shared<std::atomic<bool>>(false);
};
}  // namespace llmp::runtime::pair
#endif
