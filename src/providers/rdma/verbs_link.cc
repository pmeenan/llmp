// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/rdma/verbs_link.h"
namespace llmp::providers {
bool VerbsLink::Rail::Open(const std::string& name, CollectivePool pool, Endpoint& ep) {
  auto list = ibv_get_device_list(nullptr);
  if (!list) return false;
  for (auto p = list; *p; ++p)
    if (name == ibv_get_device_name(*p)) {
      context = ibv_open_device(*p);
      break;
    }
  ibv_free_device_list(list);
  ibv_port_attr port{};
  if (!context || ibv_query_port(context, 1, &port) || port.state != IBV_PORT_ACTIVE ||
      port.active_mtu < IBV_MTU_4096)
    return false;
  ibv_gid_entry entry{};
  int i = 0;
  for (; i < port.gid_tbl_len; ++i)
    if (!ibv_query_gid_ex(context, 1, static_cast<unsigned>(i), &entry, 0) &&
        entry.gid_type == IBV_GID_TYPE_ROCE_V2)
      break;
  if (i == port.gid_tbl_len || i > 255) return false;
  index = static_cast<uint8_t>(i);
  pd = ibv_alloc_pd(context);
  cq = ibv_create_cq(context, 32, nullptr, nullptr, 0);
  if (!pd || !cq) return false;
  mr = ibv_reg_mr(pd, pool.host, pool.bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  ibv_qp_init_attr init{};
  init.send_cq = init.recv_cq = cq;
  init.qp_type = IBV_QPT_RC;
  init.cap = {16, 1, 1, 1, 8};
  qp = ibv_create_qp(pd, &init);
  if (!mr || !qp) return false;
  ep = {entry.gid, qp->qp_num, mr->rkey};
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_INIT;
  a.port_num = 1;
  a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
  return !ibv_modify_qp(qp, &a,
                        IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS);
}
bool VerbsLink::Rail::Connect(Endpoint ep) {
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = IBV_MTU_4096;
  a.dest_qp_num = ep.qp;
  a.ah_attr.port_num = 1;
  a.ah_attr.is_global = 1;
  a.ah_attr.grh.dgid = ep.gid;
  a.ah_attr.grh.sgid_index = index;
  a.ah_attr.grh.hop_limit = 1;
  if (ibv_modify_qp(qp, &a,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                        IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
    return false;
  a.qp_state = IBV_QPS_RTS;
  a.timeout = 14;
  a.retry_cnt = 7;
  a.rnr_retry = 7;
  return !ibv_modify_qp(qp, &a,
                        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                            IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
}
void VerbsLink::Rail::Close() {
  if (qp) {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_ERR;
    ibv_modify_qp(qp, &a, IBV_QP_STATE);
    ibv_wc wc{};
    while (ibv_poll_cq(cq, 1, &wc) > 0) {
    }
    ibv_destroy_qp(qp);
  }
  if (mr) ibv_dereg_mr(mr);
  if (cq) ibv_destroy_cq(cq);
  if (pd) ibv_dealloc_pd(pd);
  if (context) ibv_close_device(context);
  *this = {};
}
void VerbsLink::Close() {
  for (auto& r : rails) r.Close();
}
bool VerbsLink::Post(unsigned rail, unsigned slot, uint64_t seq, unsigned bytes) {
  auto& r = rails[rail];
  unsigned split = bytes > kStripeThreshold ? bytes / 2 : bytes;
  unsigned start = rail ? split : 0;
  auto offset = sizeof(CollectiveRing) + slot * local.chunk + start;
  ibv_sge payload{local.addr + offset, rail ? bytes - split : split, r.mr->lkey};
  ibv_sge tag{reinterpret_cast<uint64_t>(&seq), 8, 0};
  ibv_send_wr data{}, flag{}, *bad = nullptr;
  data.next = &flag;
  data.sg_list = &payload;
  flag.sg_list = &tag;
  data.num_sge = flag.num_sge = 1;
  data.opcode = flag.opcode = IBV_WR_RDMA_WRITE;
  data.wr.rdma.rkey = flag.wr.rdma.rkey = peer.endpoints[rail].key;
  data.wr.rdma.remote_addr = peer.addr + offset + 4 * local.chunk;
  flag.wr.rdma.remote_addr = peer.addr + offsetof(CollectiveRing, slots) +
                             slot * sizeof(RingSlotControl) + offsetof(RingSlotControl, rx) +
                             rail * 8;
  flag.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
  flag.wr_id = seq;
  return !ibv_post_send(r.qp, bytes ? &data : &flag, &bad);
}
}  // namespace llmp::providers
