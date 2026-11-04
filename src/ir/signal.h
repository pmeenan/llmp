// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Signal recipes built from the op set's primitives (I1): the inverse STFT
// that ISTFTNet vocoders end with (Kokoro's TorchSTFT.inverse, torch.istft
// with center=True). No FFT op: an inverse-DFT basis product, a transposed
// 1-D convolution as the overlap-add, and a division by the window's
// envelope, whose constants are computed here once per shape.

#ifndef LLMP_IR_SIGNAL_H_
#define LLMP_IR_SIGNAL_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "ir/builder.h"
#include "ir/graph.h"

namespace llmp::ir {

// torch.istft's constants for n_fft, hop and window (n_fft values, the
// window torch.istft is given; center=True, onesided, no length):
// - basis F32 [2 · F, n_fft], F = n_fft / 2 + 1: row n of the frame is
//   Σ_k basis[k, n] · re[k] + basis[F + k, n] · im[k], the windowed
//   inverse real DFT, (w[n] / n_fft) · c_k · (cos, -sin)(2π k n / n_fft),
//   c_k 1 for the DC and (even n_fft) Nyquist bins, else 2, so the
//   imaginary parts of those bins drop out as irfft drops them;
// - overlap F32 [n_fft, 1, n_fft]: the identity kernel whose transposed
//   convolution with stride hop and padding n_fft / 2 overlap-adds the
//   frames and crops the centre padding;
// - envelope F32 [L], L = hop · (frames - 1) + n_fft - 2 · (n_fft / 2): the
//   overlap-added squared window at each output, which torch.istft divides
//   by (and refuses where it is at most 1e-11, as here).
struct IstftConstants {
  std::uint32_t n_fft = 0, hop = 0, frames = 0;
  std::vector<float> basis, overlap, envelope;
};
std::expected<IstftConstants, std::string> MakeIstftConstants(std::uint32_t n_fft,
                                                              std::uint32_t hop,
                                                              std::span<const float> window,
                                                              std::uint32_t frames);

// The iSTFT of `re` and `im` [F, frames] (a spectrum's real and imaginary
// parts, frames along ne[1]) over the constants' tensors (bound from
// MakeIstftConstants'): the signal [L, 1, 1].
TensorId Istft(Builder& b, TensorId re, TensorId im, TensorId basis, TensorId overlap,
               TensorId envelope, std::uint32_t n_fft, std::uint32_t hop);

}  // namespace llmp::ir

#endif  // LLMP_IR_SIGNAL_H_
