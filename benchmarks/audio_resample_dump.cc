// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// llmpalooza's resampler output as files (slice P4b's resampled-score re-gate,
// docs/experiments/m35-p4-audio): each WAV decoded and downmixed as serving
// does (chat::DecodeAudio), resampled to 16 kHz (chat::Resample), its F32
// samples written as OUT_DIR/<name>.<rate>.llmp16.f32 (<name> the file's
// first dotted part) for transformers to read.
//
//   llmp_audio_resample_dump OUT_DIR WAV...

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "chat/audio.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s OUT_DIR WAV...\n", argv[0]);
    return 2;
  }
  const std::filesystem::path out = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::filesystem::path path = argv[i];
    std::ifstream in(path, std::ios::binary);
    const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                          std::istreambuf_iterator<char>());
    auto decoded = llmp::chat::DecodeAudio(bytes);
    if (!decoded) {
      std::fprintf(stderr, "%s: %s\n", path.c_str(), decoded.error().c_str());
      return 1;
    }
    auto resampled = llmp::chat::Resample(decoded->mono, decoded->header.rate, 16000);
    if (!resampled) {
      std::fprintf(stderr, "%s: %s\n", path.c_str(), resampled.error().c_str());
      return 1;
    }
    const std::string stem = path.filename().string();
    const auto name =
        std::format("{}.{}.llmp16.f32", stem.substr(0, stem.find('.')), decoded->header.rate);
    std::ofstream f(out / name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(resampled->data()),
            static_cast<std::streamsize>(resampled->size() * sizeof(float)));
    std::printf("{\"clip\": \"%s\", \"rate\": %u, \"samples\": %zu, \"resampler\": \"%s\"}\n",
                name.c_str(), decoded->header.rate, resampled->size(),
                std::string(llmp::chat::kResamplerIdentity).c_str());
  }
  return 0;
}
