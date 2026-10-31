// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_FORMAT_COVERAGE_H_
#define LLMP_EXECUTION_FORMAT_COVERAGE_H_

#include <cstdint>
#include <string>
#include <vector>

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"

namespace llmp::execution {

enum class CoverageRole : std::uint8_t {
  kWeight,
  kState,
};

struct FormatCoverageRow {
  CoverageRole role = CoverageRole::kWeight;
  format::TensorFormat format{};
  std::string decode_impl;  // implementation chosen at rows = 1
  Rung decode_rung = Rung::kNative;
  std::string prefill_impl;  // implementation chosen at rows = 64
  Rung prefill_rung = Rung::kNative;
};

std::vector<FormatCoverageRow> FormatCoverage(const Registry& registry, std::uint32_t arch,
                                              std::uint32_t features);

std::string FormatCoverageText(const Registry& registry, std::uint32_t arch,
                               std::uint32_t features);

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_FORMAT_COVERAGE_H_
