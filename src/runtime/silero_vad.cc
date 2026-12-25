// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/silero_vad.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <numeric>

#include "base/sha256.h"

namespace llmp::runtime::api {
namespace {
float Sigmoid(float x) { return 1.F / (1.F + std::exp(-x)); }

template <std::size_t In, std::size_t Out, std::size_t Steps, std::size_t Stride>
auto Conv(const std::array<std::array<float, In>, Steps>& input, const std::vector<float>& kernel,
          const std::vector<float>& bias) {
  std::array<std::array<float, Out>, (Steps + Stride - 1) / Stride> output{};
  for (std::size_t t = 0; t < output.size(); ++t)
    for (std::size_t o = 0; o < Out; ++o) {
      float sum = bias[o];
      for (std::size_t i = 0; i < In; ++i)
        for (std::size_t k = 0; k < 3; ++k) {
          const auto index = (t * Stride) + k;
          if (index && index <= Steps)
            sum += input[index - 1][i] * kernel[(((o * In) + i) * 3) + k];
        }
      output[t][o] = std::max(sum, 0.F);
    }
  return output;
}
}  // namespace

std::shared_ptr<const SileroVad> SileroVad::Load(const std::string& path) {
  std::error_code ec;
  if (path.empty() || !std::filesystem::is_regular_file(path, ec)) return {};
  std::ifstream file(path, std::ios::binary);
  if (!file) return {};
  std::string bytes(2327524, '\0');
  if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size())) || file.peek() != EOF ||
      base::ToHex(base::Sha256().Update(bytes).Finish()) !=
          "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f")
    return {};
  // Fixed raw_data ranges of the authenticated v5.1.2 ONNX then_branch.
  // No protobuf interpretation, external tensor resolution or graph execution.
  static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
  auto tensor = [&]<std::size_t Offset, std::size_t Count>() {
    static_assert(Offset + (Count * sizeof(float)) <= 2327524);
    std::vector<float> out(Count);
    std::memcpy(out.data(), bytes.data() + Offset, Count * sizeof(float));
    return out;
  };
  auto m = std::make_shared<SileroVad>();
  m->basis_ = tensor.operator()<1015921, 258 * 256>();
  m->kernels_ = {
      tensor.operator()<1280249, 128 * 129 * 3>(), tensor.operator()<1479163, 64 * 128 * 3>(),
      tensor.operator()<1577979, 64 * 64 * 3>(), tensor.operator()<1627644, 128 * 64 * 3>()};
  m->biases_ = {tensor.operator()<1478516, 128>(), tensor.operator()<1577589, 64>(),
                tensor.operator()<1627253, 64>(), tensor.operator()<1726071, 128>()};
  m->ih_ = tensor.operator()<1726701, 512 * 128>();
  m->hh_ = tensor.operator()<1988963, 512 * 128>();
  m->bi_ = tensor.operator()<2251214, 512>();
  m->bh_ = tensor.operator()<2253369, 512>();
  m->decoder_ = tensor.operator()<2255538, 128>();
  m->bias_ = tensor.operator()<2256158, 1>();
  return m;
}

float SileroVad::Predict(State& state, std::span<const float, 512> samples) const {
  std::array<float, 640> padded{};
  std::ranges::copy(state.context, padded.begin());
  std::ranges::copy(samples, padded.begin() + 64);
  std::ranges::copy(samples.last<64>(), state.context.begin());
  for (std::size_t i = 0; i < 64; ++i) padded[576 + i] = samples[510 - i];
  std::array<std::array<float, 129>, 4> magnitude{};
  for (std::size_t t = 0; t < 4; ++t) {
    auto dot = [&](std::size_t bin) {
      return std::inner_product(padded.begin() + (128 * t), padded.begin() + (128 * t) + 256,
                                basis_.data() + (256 * bin), 0.F);
    };
    for (std::size_t k = 0; k < 129; ++k) {
      float re = dot(k);
      float im = dot(k + 129);
      magnitude[t][k] = std::sqrt((re * re) + (im * im));
    }
  }
  auto a = Conv<129, 128, 4, 1>(magnitude, kernels_[0], biases_[0]);
  auto b = Conv<128, 64, 4, 2>(a, kernels_[1], biases_[1]);
  auto c = Conv<64, 64, 2, 2>(b, kernels_[2], biases_[2]);
  auto d = Conv<64, 128, 1, 1>(c, kernels_[3], biases_[3]);
  // Stored LSTMCell parameters use IFGO order, before ONNX's gate permutation.
  std::array<float, 512> gates{};
  for (std::size_t i = 0; i < 512; ++i)
    gates[i] = std::inner_product(d[0].begin(), d[0].end(), ih_.data() + (128 * i), bi_[i]) +
               std::inner_product(state.hidden.begin(), state.hidden.end(), hh_.data() + (128 * i),
                                  bh_[i]);
  float logit = bias_[0];
  for (std::size_t i = 0; i < 128; ++i) {
    state.cell[i] =
        (Sigmoid(gates[i + 128]) * state.cell[i]) + (Sigmoid(gates[i]) * std::tanh(gates[i + 256]));
    state.hidden[i] = Sigmoid(gates[i + 384]) * std::tanh(state.cell[i]);
    logit += decoder_[i] * std::max(0.F, state.hidden[i]);
  }
  return Sigmoid(logit);
}

float SileroVad::PredictPcm24(State& state, std::span<const std::uint8_t, 1536> bytes) const {
  // Causal two-phase windowed sinc, 24 input samples of delay. Each
  // 32 ms frame ends at the same phase so only FIR history crosses frames.
  static const auto taps = [] {
    std::array<std::array<float, 49>, 2> filters{};
    for (std::size_t phase = 0; phase < 2; ++phase) {
      auto& filter = filters[phase];
      for (std::size_t i = 0; i < 49; ++i) {
        double x = static_cast<double>(i) - 24. - (0.5 * static_cast<double>(phase));
        double angle = std::numbers::pi * x;
        filter[i] = static_cast<float>((x == 0 ? 0.6 : std::sin(0.6 * angle) / angle) *
                                       (0.5 + (0.5 * std::cos(angle / 24.))));
      }
      float sum = std::accumulate(filter.begin(), filter.end(), 0.F);
      for (auto& value : filter) value /= sum;
    }
    return filters;
  }();
  std::array<float, 816> input{};
  std::ranges::copy(state.tail, input.begin());
  for (std::size_t i = 0; i < 768; ++i) {
    auto bits = static_cast<std::uint16_t>(bytes[2 * i] | (bytes[(2 * i) + 1] << 8));
    input[48 + i] = static_cast<float>(std::bit_cast<std::int16_t>(bits)) / 32768.F;
  }
  std::copy_n(input.end() - 48, 48, state.tail.begin());
  std::array<float, 512> samples{};
  for (std::size_t i = 0; i < 512; ++i) {
    const auto& filter = taps[i % 2];
    samples[i] = std::inner_product(filter.begin(), filter.end(), input.begin() + (3 * i / 2), 0.F);
  }
  return Predict(state, samples);
}
}  // namespace llmp::runtime::api
