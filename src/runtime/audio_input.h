// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// An audio encoder stage's input contract as its stored spec states it
// (slice P4): its first component, audio.input (components/audio_blocks.cc),
// whose parameters are the log-mel front end serving's host preprocessing
// (chat/audio.h) follows, the encoder's window and the most frames a window
// holds (the stage's largest geometry).

#ifndef LLMP_RUNTIME_AUDIO_INPUT_H_
#define LLMP_RUNTIME_AUDIO_INPUT_H_

#include <cstdint>
#include <expected>
#include <string>

#include "chat/audio.h"
#include "spec/spec.h"

namespace llmp::runtime {

struct AudioInput {
  chat::MelSpec mel;
  std::uint32_t max_frames = 0;
  std::string media_begin, media_end;  // UTF-8; empty where the spec states none
  // The model's transcription instruction (UTF-8; empty: none), and
  // whether it precedes the clip.
  std::string transcribe;
  bool transcribe_before = false;
  // A clip's windows in one wrap (`wrap` "clip"), not each in its own.
  bool wrap_clip = false;
};

// `stage`'s audio.input (its first layer's first component), or why the
// stage takes no audio.
std::expected<AudioInput, std::string> AudioInputOf(const spec::Stage& stage);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_AUDIO_INPUT_H_
