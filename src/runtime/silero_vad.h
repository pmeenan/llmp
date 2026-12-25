// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_SILERO_VAD_H_
#define LLMP_RUNTIME_SILERO_VAD_H_

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llmp::runtime::api {
class SileroVad {
 public:
  struct State {
    std::array<float, 64> context{};
    std::array<float, 128> hidden{}, cell{};
    std::array<float, 48> tail{};
  };
  static std::shared_ptr<const SileroVad> Load(const std::string& path);
  float Predict(State& state, std::span<const float, 512> samples) const;
  float PredictPcm24(State& state, std::span<const std::uint8_t, 1536> bytes) const;

 private:
  std::vector<float> basis_, ih_, hh_, bi_, bh_, decoder_, bias_;
  std::array<std::vector<float>, 4> kernels_, biases_;
};
}  // namespace llmp::runtime::api
#endif
