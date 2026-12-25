// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/silero_vad.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>

#include "support/golden.h"

namespace {
using llmp::runtime::api::SileroVad;

TEST(SileroVad, RejectsMissingOrWrongCheckpoint) {
  EXPECT_FALSE(SileroVad::Load(""));
  EXPECT_FALSE(SileroVad::Load(__FILE__));
}

TEST(SileroVad, SpeechAndSilence) {
  const auto* path = std::getenv("LLMP_VAD_MODEL");  // NOLINT(concurrency-mt-unsafe)
  if (!path) GTEST_SKIP() << "Set LLMP_VAD_MODEL to Silero v5.1.2";
  auto model = SileroVad::Load(path);
  ASSERT_TRUE(model);
  SileroVad::State state;
  float worst = 0;
  std::size_t count = 0;
  auto check = [&](std::span<const float, 512> audio, float expected) {
    float p = model->Predict(state, audio);
    ASSERT_GE(p, 0);
    ASSERT_LE(p, 1);
    worst = std::max(worst, std::abs(p - expected));
    ++count;
  };
  if (const auto* reference = std::getenv("LLMP_VAD_REFERENCE")) {  // NOLINT(concurrency-mt-unsafe)
    // 512 normalized samples followed by the Python OnnxWrapper probability.
    std::ifstream input(reference, std::ios::binary);
    ASSERT_TRUE(input);
    std::array<float, 513> record{};
    while (input.read(reinterpret_cast<char*>(record.data()), sizeof(record)))
      check(std::span(record).first<512>(), record.back());
    EXPECT_EQ(input.gcount(), 0);
    EXPECT_GT(count, 0U);
  } else {
    // Official v5.1.2 OnnxWrapper on lights.wav, 16 leading silent frames,
    // zero pad the final frame, then 32 silent frames.
    auto golden = llmp::test_support::golden::LoadJson("silero-vad", "lights.json");
    ASSERT_TRUE(golden) << golden.error();
    auto frames = golden->root();
    ASSERT_EQ(frames.size(), 167U);
    std::ifstream input(LLMP_VAD_CLIP, std::ios::binary);
    ASSERT_TRUE(input);
    input.seekg(44);
    while (count < frames.size()) {
      auto expected = frames.at(count).float64();
      if (!expected) {
        FAIL() << "Missing probability for frame " << count;
      }
      std::array<std::int16_t, 512> pcm{};
      if (count >= 16) input.read(reinterpret_cast<char*>(pcm.data()), sizeof(pcm));
      std::array<float, 512> audio{};
      for (std::size_t i = 0; i < 512; ++i) audio[i] = static_cast<float>(pcm[i]) / 32768.F;
      check(audio, static_cast<float>(*expected));
    }
  }
  std::cout << "frames=" << count << " max absolute error=" << worst << '\n';
  EXPECT_LT(worst, 1e-4F);
}
}  // namespace
