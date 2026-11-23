// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// How many images an image wave takes (slice IMGB; AGENTS.md rule 11: a
// speed-only feature runs only where it wins). Waves are a speed feature:
// a wave of k images is chosen for an output size only where its measured
// cost an image-step is at most 1/1.05 of the single image's at that model,
// size and step count;
// elsewhere the images run one at a time. The costs are this node's own
// measurements of its waves (seconds a wave's denoising run took, over its
// images and steps), learned as requests run: a size first runs one image
// alone, then the wave the queue offers, each until it has two samples (the
// first run of a geometry pays its plans; the best sample counts), then
// keeps whichever is cheaper. No size table: the costs decide.

#ifndef LLMP_RUNTIME_IMAGE_WAVE_POLICY_H_
#define LLMP_RUNTIME_IMAGE_WAVE_POLICY_H_

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace llmp::runtime {

class ImageWavePolicy {
 public:
  // A model's output size and step count: costs are never shared across
  // models (one node serves several), and a run's fixed parts (prompt
  // encoding, decoding) weigh differently an image-step at another count.
  struct Key {
    std::string model;
    std::uint32_t width = 0, height = 0, steps = 0;
    bool is_edit = false;
    auto operator<=>(const Key&) const = default;
  };
  // The wave's measured gain a speed feature needs (AGENTS.md rule 11).
  static constexpr double kMinGain = 1.05;
  // Samples of a wave size before it is judged.
  static constexpr std::uint32_t kSamples = 2;

  // The images the next wave of `key` takes, `waiting` of them queued and at
  // most `capacity` in one wave.
  std::size_t Choose(const Key& key, std::size_t waiting, std::size_t capacity) const {
    const std::size_t n = std::min(waiting, capacity);
    if (n <= 1) return n;
    const std::scoped_lock lock(mutex_);
    const auto found = costs_.find(key);
    if (found == costs_.end()) return 1;  // learn the single image first
    const auto& sizes = found->second;
    const auto one = sizes.find(1);
    if (one == sizes.end() || one->second.samples < kSamples) return 1;
    // The cheapest measured wave of at most n images that wins.
    std::size_t best = 1;
    double best_cost = one->second.best / kMinGain;
    for (const auto& [images, cost] : sizes) {
      if (images < 2 || images > n || cost.samples < kSamples) continue;
      if (cost.best <= best_cost) {
        best = images;
        best_cost = cost.best;
      }
    }
    // A wave of n not yet measured is tried, unless a measured wave already
    // lost at this key (a wave's gain is the weight read once against
    // compute-bound rows; it does not come back at other widths), which
    // bounds the exploration to one losing wave size, sampled twice.
    const bool lost = std::ranges::any_of(sizes, [&](const auto& entry) {
      return entry.first >= 2 && entry.second.samples >= kSamples &&
             entry.second.best > one->second.best / kMinGain;
    });
    const auto at_n = sizes.find(n);
    if (!lost && (at_n == sizes.end() || at_n->second.samples < kSamples)) return n;
    return best;
  }

  // A completed wave of `images` images of `key`: its denoising run's
  // seconds over its images and steps.
  void Record(const Key& key, std::size_t images, double seconds_per_image_step) {
    if (images == 0 || !(seconds_per_image_step > 0)) return;
    const std::scoped_lock lock(mutex_);
    auto& cost = costs_[key][images];
    cost.best = std::min(cost.best, seconds_per_image_step);
    if (cost.samples < std::numeric_limits<std::uint32_t>::max()) ++cost.samples;
  }

 private:
  struct Cost {
    double best = std::numeric_limits<double>::infinity();
    std::uint32_t samples = 0;
  };
  mutable std::mutex mutex_;
  std::map<Key, std::map<std::size_t, Cost>> costs_;
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_IMAGE_WAVE_POLICY_H_
