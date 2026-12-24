// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_PAIR_LINK_H_
#define LLMP_RUNTIME_PAIR_LINK_H_

#include <chrono>
#include <memory>

#include "config/node_config.h"
#include "runtime/pair_protocol.h"
namespace llmp::runtime::pair {
using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
class PairTransport {
 public:
  virtual ~PairTransport() = default;
  virtual bool Readable(Deadline) = 0;
  virtual bool Send(const Message&, Deadline) = 0;
  // Empty on timeout or broken link. A partial frame failure breaks the link.
  virtual std::optional<Message> Receive(Deadline) = 0;
  virtual void Close() = 0;
};
class TcpPairLink final : public PairTransport {
 public:
  static std::unique_ptr<TcpPairLink> Listen(const config::DevPair&);
  static std::unique_ptr<TcpPairLink> Connect(const config::DevPair&, Deadline, int stop_fd = -1);
  std::unique_ptr<TcpPairLink> Accept(Deadline);
  ~TcpPairLink() override;
  TcpPairLink(const TcpPairLink&) = delete;
  TcpPairLink& operator=(const TcpPairLink&) = delete;
  bool Readable(Deadline) override;
  bool Send(const Message&, Deadline) override;
  std::optional<Message> Receive(Deadline) override;
  void Close() override;

 private:
  explicit TcpPairLink(int fd) : fd_(fd) {}
  static std::unique_ptr<TcpPairLink> Open(const config::DevPair&, Deadline, bool listener,
                                           int stop_fd = -1);
  int stop_fd_ = -1;
  int fd_;
  std::string expected_ip_;
};
}  // namespace llmp::runtime::pair
#endif  // LLMP_RUNTIME_PAIR_LINK_H_
