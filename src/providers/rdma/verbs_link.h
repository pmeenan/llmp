// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RDMA_VERBS_LINK_H_
#define LLMP_RDMA_VERBS_LINK_H_
#include <infiniband/verbs.h>

#include <array>

#include "providers/collective_ring.h"
namespace llmp::providers {
struct VerbsLink {
  struct Endpoint {
    ibv_gid gid;
    uint32_t qp, key;
  };
  // v1 is a same-endian two-rank exchange. Fixed-size fields only.
  struct OfferData {
    uint64_t version, session, rank, addr, chunk;
    Endpoint endpoints[2];
  };
  static_assert(sizeof(OfferData) == 88);
  struct Rail {
    ibv_context* context{};
    ibv_pd* pd{};
    ibv_cq* cq{};
    ibv_qp* qp{};
    ibv_mr* mr{};
    uint8_t index{};
    bool Open(const std::string&, CollectivePool, Endpoint&);
    bool Connect(Endpoint);
    void Close();
  };
  Rail rails[2]{};
  OfferData local{}, peer{};
  bool Post(unsigned rail, unsigned slot, uint64_t seq, unsigned bytes);
  void Close();
};
}  // namespace llmp::providers
#endif
