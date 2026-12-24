// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/pair_service.h"

#include <poll.h>

#include "base/build_info.h"
#include "engine/file_transfers.h"
#include "runtime/pair_follower.h"
namespace llmp::runtime::pair {
Service::Service(Server& server, const config::DevPair& cfg)
    : server_(server),
      config_(cfg),
      identity_{std::string(base::GetBuildInfo().version),
                static_cast<std::uint64_t>(Clock::now().time_since_epoch().count())},
      timeout_(std::chrono::seconds(cfg.ready_timeout_seconds)),
      hooks_(server.node(), cfg.rank, [&server](Served* m) {
        server.SetResident(m);
        server.DeactivateIdleModels();
      }) {
  hooks_.notify = [&server](spill::EntryId id, MissReason reason) {
    server.NotifyStoreEnded(id, reason);
  };
  hooks_.open_files = [&server](Llm& m) { return server.ActivateFiles(m); };
}
Service::~Service() {
  if (config_.rank == 0 && hooks_.collective)
    for (const auto& item : server_.models())
      if (item->llm()) {
        auto& model = static_cast<Llm&>(*item);
        model.runner().SetStepCoordinator({});
        model.runner().SetStateCoordinator({});
        model.SetPairStore({}, 0, {});
      }
  (void)Shutdown();
  server_.pair_service_ = nullptr;
}
Status Service::Open() {
  hooks_.collective = server_.pair_collective_;
  hooks_.store = server_.entry_store();
  if (auto* io = server_.entry_io_.get(); io && io->usable_slots())
    hooks_.verification_slot = {io->memory(0), io->slot_bytes()};
  for (const auto& item : server_.models()) {
    if (!item->llm()) return std::unexpected("pair requires a text model");
    auto& m = static_cast<Llm&>(*item);
    if (config_.rank == 0 && hooks_.collective) {
      m.runner().SetStateCoordinator([this, &m](engine::ModelRunner::StateAction action,
                                                std::span<const std::uint32_t> ids,
                                                std::uint32_t keep) -> Status {
        if (!active() || server_.resident() != &m) return std::unexpected("paired model inactive");
        auto result = hooks_.CoordinateState(*root_, sequence_, action, ids, keep);
        if (!root_->pair_ready()) ready_ = false;
        return result;
      });
      m.runner().SetStepCoordinator(
          [this, &m](const engine::StepRequest& request) -> engine::ModelRunner::StepResult {
            if (!active() || server_.resident() != &m)
              return std::unexpected(engine::StepRefusal{"paired model inactive"});
            auto result = hooks_.RunStep(*root_, sequence_, request);
            if (!root_->pair_ready()) ready_ = false;
            return result;
          });
    }
    auto partition = m.cell_partition();
    if (!partition) {
      auto summary = ShallowCheckArtifact(server_.roles_.installed / m.artifact_content());
      if (summary) partition = summary->partition;
    }
    if (!partition || partition->rank != config_.rank || partition->world_size != 2)
      return std::unexpected("missing or mismatched rank artifact");
    const auto& p = *partition;
    std::string composition = std::format("spec={}:rows={}:stages={}", m.speculative(),
                                          m.drafter_verify_rows(), m.runner().slots().stages());
    composition += ":placement:" + m.placement();
    if (!m.cell_index().empty())
      composition += ":index:" + m.cell_index() + ":placement_sha256:" + p.assignment_sha256;
    if (m.speculative() || m.paired_drafter())
      composition += std::format(":depth={}:vocab={}:exact={}", m.settings().draft_rows.value,
                                 m.settings().draft_vocab.value, m.settings().exact_verify.value);
    if (m.paired_drafter()) {
      auto d = ShallowCheckArtifact(server_.roles_.installed / *m.paired_drafter());
      if (!d) return std::unexpected("missing paired drafter");
      if (d->partition) {
        if (d->partition->rank != config_.rank || d->partition->world_size != 2)
          return std::unexpected("mismatched drafter rank");
        composition +=
            ":partition:" + d->partition->base_model_id + ":" + d->partition->assignment_sha256;
      } else
        composition += ":replicated:" + *m.paired_drafter();
    }
    if (hooks_.collective) {
      Llm::PairAction action;
      if (config_.rank == 0)
        action = [this, &m](Verb verb, const PairEntry& entry) {
          return (verb == Verb::kDrop || server_.resident() == &m) && CoordinateEntry(verb, entry);
        };
      m.SetPairStore(p.base_model_id + p.assignment_sha256 + composition, config_.rank,
                     std::move(action));
    }
    auto schema = base::ToHex(
        base::Sha256()
            .Update(std::format("step-record/4:{}:{}:{}:{}", composition, m.architecture(),
                                m.logit_width(), m.choice_vocabulary()))
            .Finish());
    if (!hooks_.Add({&m,
                     {0, config_.rank, p.base_model_id, p.assignment_sha256, m.artifact_content(),
                      m.KeptLayout(), schema, m.context(), m.slots(), 0}}))
      return std::unexpected("invalid or duplicate pair shard");
  }
  if (config_.rank == 0) {
    listener_ = TcpPairLink::Listen(config_);
    if (!listener_) return std::unexpected("cannot listen on pair link");
    root_.emplace(hooks_, identity_, timeout_);
  }
  server_.pair_service_ = this;
  return {};
}
bool Service::Follow(int stop_fd) {
  auto end = Clock::now() + timeout_;
  do {
    link_ = TcpPairLink::Connect(config_, end, stop_fd);
    if (link_) return Follower(hooks_, identity_, timeout_).Run(*link_);
    pollfd stop{stop_fd, POLLIN, 0};
    if (::poll(&stop, 1, 100) > 0) return false;
  } while (Clock::now() < end);
  return false;
}
void Service::Poll() {
  if (!root_) return;
  if (reset_->load()) {
    ready_ = false;
    hooks_.StopIntakeAndDrain();
    if (!hooks_.FenceAfterStop()) return;
    if (link_) link_->Close();
    if (!root_->peer_held()) {
      root_.emplace(hooks_, identity_, timeout_);
      link_.reset();
    }
    *reset_ = false;
  }
  if (!root_->pair_ready()) {
    if (!listener_->Readable(Clock::now() + Timeout(1))) return;
    if (!hooks_.FenceAfterStop()) return;
    auto next = listener_->Accept(Clock::now() + timeout_);
    if (next && transport_session_ != UINT16_MAX &&
        root_->Rendezvous(*next, ++transport_session_)) {
      link_ = std::move(next);
      ready_ = true;
      heartbeat_ = Clock::now() + std::chrono::seconds(10);
    }
  } else if (Clock::now() >= heartbeat_) {
    ready_ = root_->Ping(++sequence_);
    heartbeat_ = Clock::now() + std::chrono::seconds(10);
  }
}
Status Service::Activate(Served& m) {
  const auto* r = hooks_.Lookup(m);
  if (!ready() || !r || !root_) return std::unexpected("pair unavailable");
  ++sequence_;
  if (!root_->Swap({sequence_, r->base_model_id, r->assignment_sha256, sequence_})) {
    ready_ = root_->pair_ready();
    if (!ready_) {
      if (link_) link_->Close();
      (void)hooks_.FenceAfterStop();
    }
    server_.DeactivateIdleModels();
    return std::unexpected("coordinated activation refused");
  }
  return {};
}
Status Service::Release() {
  if (root_ ? root_->ReleaseActive(++sequence_) : hooks_.FenceAfterStop()) return {};
  ready_ = false;
  return std::unexpected("cannot release paired shard");
}
bool Service::CoordinateEntry(Verb verb, const PairEntry& entry) {
  if (!active()) return false;
  bool ok = hooks_.CoordinateEntry(*root_, sequence_, verb, entry);
  if (!root_->pair_ready()) ready_ = false;
  return ok;
}
bool Service::Shutdown() {
  ready_ = false;
  if (!root_) return true;
  bool ok = root_->Shutdown();
  root_.reset();
  return ok;
}
}  // namespace llmp::runtime::pair
