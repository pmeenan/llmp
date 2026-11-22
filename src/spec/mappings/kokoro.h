// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_KOKORO_H_
#define LLMP_SPEC_MAPPINGS_KOKORO_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// Kokoro-82M Stage 0 (`--component predictor`): PL-BERT (12 shared ALBERT layers),
// bert_encoder, DurationEncoder (3x BiLSTM + AdaLayerNorm), duration predictor,
// and parallel TextEncoder (embedding + 3x Conv1d/LN/LeakyReLU + BiLSTM).
const Mapping& KokoroPredictorMapping();

// Kokoro-82M Stage 1 (`--component acoustic`): ProsodyPredictor.shared BiLSTM,
// F0 and N AdainResBlk1d branches, and Decoder trunk (F0_conv, N_conv, asr_res,
// encode, decode.0..3).
const Mapping& KokoroAcousticMapping();

// Kokoro-82M Stage 2 (`--component source`): SourceModuleHnNSF harmonic merge
// linear + tanh.
const Mapping& KokoroSourceMapping();

// Kokoro-82M Stage 3 (`--component generator`): ISTFTNet Generator (noise_convs,
// noise_res, ups, reflection_pad, resblocks, conv_post, signal.istft).
const Mapping& KokoroGeneratorMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_KOKORO_H_
