// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice P4's host audio against its references (docs/experiments/
// m35-p4-audio, bounds-p4.json, written before any native run):
//
// - the log-mel features of every committed clip's every 30 s window
//   (chat::LogMelFeatures over chat::AudioWindows) against transformers'
//   Gemma4AudioFeatureExtractor's (the HF golden, audio_gemma4_golden.py
//   encode): the same frames, every value within the bound;
// - the resampler (chat::Resample) against soxr VHQ on the 24 kHz clips and
//   the synthetic sweeps and tones (the resample golden): soxr's sample
//   count, and a relative RMS within soxr's own distance to scipy's
//   resample_poly on that source. Its distance to resample_poly is printed.
//
// The goldens are kept on the Sparks (the `models` label: their provenance
// names archived checkpoints, or the standing references directory).

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

#include "chat/audio.h"
#include "support/audio_golden.h"

namespace {
namespace au = llmp::test_support::audio;
namespace chat = llmp::chat;

TEST(AudioReference, LogMelFeaturesMatchTransformersExtractor) {
  auto bounds = au::Bounds();
  ASSERT_TRUE(bounds) << bounds.error();
  const double bound = *bounds->root().find("features")->find("max_abs")->float64();
  auto golden = au::Standing("m35-p4-audio-hf", "audio_hf.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  const chat::MelSpec spec;
  const auto& names = au::ClipNames();
  for (std::size_t i = 0; i < names.size(); ++i) {
    SCOPED_TRACE(names[i]);
    auto samples = au::ClipSamples(names[i]);
    ASSERT_TRUE(samples) << samples.error();
    const auto windows = chat::AudioWindows(samples->size(), spec);
    for (std::size_t w = 0; w < windows.size(); ++w) {
      auto theirs = au::Floats(*golden, std::format("f32.features.{}.{}", i, w));
      ASSERT_TRUE(theirs) << theirs.error();
      auto ours = chat::LogMelFeatures(
          std::span(*samples).subspan(windows[w].start, windows[w].end - windows[w].start), spec);
      ASSERT_TRUE(ours) << ours.error();
      ASSERT_EQ(ours->size(), theirs->size()) << "window " << w << ": other frames";
      const auto s = au::Compare(*ours, *theirs, spec.bins);
      std::printf("features %s#%zu: %zu frames, max |d| %.3g, rel RMS %.3g\n", names[i].c_str(), w,
                  theirs->size() / spec.bins, s.max_abs, s.rel_rms);
      EXPECT_LE(s.max_abs, bound) << "window " << w;
    }
    // No window left over: the golden has none past the last.
    EXPECT_FALSE(au::Floats(*golden, std::format("f32.features.{}.{}", i, windows.size())));
  }
}

TEST(AudioReference, ResamplerWithinSoxrsDistanceToResamplePoly) {
  auto bounds = au::Bounds();
  ASSERT_TRUE(bounds) << bounds.error();
  const auto per_source = *bounds->root().find("resampler");
  auto golden = au::Standing("m35-p4-audio-resample", "audio_resample.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  const std::vector<std::pair<std::string, std::uint32_t>> sources{
      {"lights.24k.wav", 24000}, {"library.24k.wav", 24000}, {"sweep8k", 8000},
      {"sweep22k", 22050},       {"tones44k", 44100},        {"sweep48k", 48000}};
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const auto& [name, rate] = sources[i];
    SCOPED_TRACE(name);
    std::vector<float> input;
    if (name.ends_with(".wav")) {
      auto clip = au::Clip(name);
      ASSERT_TRUE(clip) << clip.error();
      ASSERT_EQ(clip->header.rate, rate);
      input = clip->mono;
      auto stored = au::Floats(*golden, std::format("resample.source.{}", i));
      ASSERT_TRUE(stored) << stored.error();
      ASSERT_EQ(*stored, input) << "the reference read other samples";
    } else {
      auto stored = au::Floats(*golden, std::format("resample.source.{}", i));
      ASSERT_TRUE(stored) << stored.error();
      input = *stored;
    }
    auto soxr = au::Floats(*golden, std::format("resample.soxr.{}", i));
    auto poly = au::Floats(*golden, std::format("resample.poly.{}", i));
    ASSERT_TRUE(soxr && poly);
    auto ours = chat::Resample(input, rate, 16000);
    ASSERT_TRUE(ours) << ours.error();
    ASSERT_EQ(ours->size(), soxr->size()) << "soxr's sample count";
    const auto vs_soxr = au::Compare(*ours, *soxr, ours->size());
    const auto n = std::min(ours->size(), poly->size());
    const auto vs_poly = au::Compare(std::span(*ours).first(n), std::span(*poly).first(n), n);
    const double bound = *per_source.find(name)->find("max_rel_rms")->float64();
    std::printf(
        "resample %s %u -> 16000: rel RMS vs soxr %.3g (bound %.3g), vs resample_poly %.3g\n",
        name.c_str(), rate, vs_soxr.rel_rms, bound, vs_poly.rel_rms);
    EXPECT_LE(vs_soxr.rel_rms, bound);
  }
}

}  // namespace
