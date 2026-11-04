// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_GGML_LEGACY_ROW_GEOMETRY_H_
#define LLMP_KERNELS_GGML_LEGACY_ROW_GEOMETRY_H_

// The fixed geometry of the legacy fast kernels that DeepSeek V4's graph uses
// (hc_norm.cu, hca_tokentile.cu, ops_ext.cu). Each kernel was written for one
// row width and unrolls its loops over it; the launch gates compare against
// these names. Only HcNormF16Kernel's block shape (kHcNormThreads,
// kHcNormPerThread) is shared with its kernel; the kernel bodies still spell
// their row strides and 1/N means as literals (16384, 4096), so a change here
// must change them too. The HCA wide case is the envelope measured for that
// kernel, not a template parameter. This file is a dimension table
// (tools/llmp_boundaries.py, DIMENSION_TABLE_FILES): its literals are the
// reason it exists. Generalizing these fast paths by capability is owed by
// M9's full-engine optimization pass.

namespace llmp::kernels::ggml {

// HcNormF16Kernel: kHcNormThreads threads, each kHcNormPerThread values of
// one flattened HC row.
inline constexpr int kHcNormThreads = 1024;
inline constexpr int kHcNormPerThread = 16;
inline constexpr long long kHcNormColumns =
    static_cast<long long>(kHcNormThreads) * kHcNormPerThread;  // 16384

// HcPostNormF16Kernel: one hidden row of kHcPostWidth features over
// kHcPostStreams HC streams (kHcNormColumns flattened).
inline constexpr long long kHcPostWidth = 4096;
inline constexpr long long kHcPostStreams = 4;

// The HCA token-tile kernel's wide compressed-cell case (chunks of up to
// kHcaWideMaxTokens rows).
inline constexpr long long kHcaWideCompressed = 1024;
inline constexpr long long kHcaWideMaxTokens = 2048;

// LayerNormModulateRows4096Kernel and its gated-residual twin: 256 threads,
// four float4 per thread over one row of kModulateRowWidth.
inline constexpr long long kModulateRowWidth = 4096;

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_LEGACY_ROW_GEOMETRY_H_
