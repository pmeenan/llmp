// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The fit memo (P3a-3c; docs/runtime-serving.md, "Images fitted to the
// context"): the most pixels an image was fitted to in its conversation,
// remembered once the reply to the turn that sent it is known, by
// chat::FitMemoKey (the conversation through that turn and that reply,
// which only its own later turns carry, and the image's own position and
// bytes' digest, so each image of a turn has its own entry), so a later turn that resends the
// image keeps its size, its rows and its media key, and the conversation's
// state stays reusable (D-019, D-031). Two conversations that share a
// prefix and then diverge never share an entry. An entry unused for the
// model's retention (`[memory] retention_hours`, as the state it keeps
// reusable) is dropped; nothing else limits it (D-102). Each entry is
// charged to the node's request memory (kEntryBytes), so the memo counts
// in the host memory the reclaim order works within; it is not itself
// reclaimable (an entry costs less than any reclaim would free, and losing
// one costs a conversation its state's reuse). Thread-safe.

#ifndef LLMP_RUNTIME_FIT_MEMO_H_
#define LLMP_RUNTIME_FIT_MEMO_H_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

namespace llmp::runtime {

class RequestMemory;

class FitMemo {
 public:
  using Clock = std::chrono::steady_clock;
  using Key = std::array<std::uint8_t, 32>;
  struct Fit {
    std::uint64_t most = 0;  // the image's fit_pixels
    double scale = 1.0;      // the context's scale it was fitted at
  };

  FitMemo() = default;
  FitMemo(const FitMemo&) = delete;
  FitMemo& operator=(const FitMemo&) = delete;
  FitMemo(FitMemo&&) = delete;
  FitMemo& operator=(FitMemo&&) = delete;
  ~FitMemo();

  // The fit remembered under `key`, unless it is older than `retention`
  // (then dropped); a recall keeps it in use.
  std::optional<Fit> Recall(const Key& key, Clock::duration retention,
                            Clock::time_point now = Clock::now());
  // Remembers `fit` under `key` (replacing what a regenerated reply with
  // the same digest left there: the latest completion's fit is the one its
  // conversation goes on from), charged to `pool` (the node's request
  // memory; the first pool given is kept, and the memo's entries are
  // charged to it from then on).
  void Remember(const Key& key, Fit fit, Clock::duration retention,
                const std::shared_ptr<RequestMemory>& pool, Clock::time_point now = Clock::now());

  std::size_t size() const;
  // What its entries are charged to the pool now.
  std::uint64_t charged() const;

 private:
  struct Entry {
    Fit fit{};
    Clock::time_point used{};
  };
  struct KeyHash {
    std::size_t operator()(const Key& key) const noexcept {
      std::size_t h = 0;
      std::memcpy(&h, key.data(), sizeof h);
      return h;
    }
  };

 public:
  // An entry's bytes, an upper estimate: its key and value, the node's
  // link and the allocator's header, and its bucket's slot.
  static constexpr std::uint64_t kEntryBytes =
      sizeof(std::pair<const Key, Entry>) + (4 * sizeof(void*));

 private:
  // The pool's charge made equal to the entries'.
  void SettleLocked();

  mutable std::mutex mutex_;
  std::unordered_map<Key, Entry, KeyHash> entries_;
  std::size_t swept_ = 0;  // entries after the last sweep
  std::shared_ptr<RequestMemory> pool_;
  std::uint64_t charged_ = 0;
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_FIT_MEMO_H_
