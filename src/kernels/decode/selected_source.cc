// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/decode/selected_source.h"

#include <array>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "kernels/common/composite_source.h"
#include "kernels/decode/fp4_gemm.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/decode/selected_fp8_rows.h"
#include "kernels/decode/selected_grouped.h"
#include "kernels/decode/selected_i16.h"
#include "kernels/decode/selected_products.h"
#include "kernels/decode/selected_rows.h"
#include "kernels/decode/selected_tfq6.h"

namespace llmp::kernels::decode {
namespace {

using Child = std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string>;

// The grouped, rows and products children that serve the encoding. A child
// that serves it must construct: its failure (the build lacks its
// declarations) is the source's, never a silently smaller source.
std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> Decode(
    std::optional<format::Encoding> encoding, Child (*grouped)(std::optional<format::Encoding>)) {
  const std::array<Child (*)(std::optional<format::Encoding>), 3> children{
      grouped, &RowsSelectedSource, &ProductsSelectedSource};
  std::vector<std::shared_ptr<const kernels::SelectedSource>> sources;
  for (const auto child : children) {
    auto made = child(encoding);
    if (!made) return std::unexpected("a decode source failed: " + made.error());
    sources.push_back(std::move(*made));
  }
  if (!encoding || *encoding == format::Encoding::kQ8_0) {
    auto prep = I16PrepareSelectedSource();
    if (!prep) return std::unexpected(prep.error());
    sources.push_back(std::move(*prep));
  }
  // XM1: block-FP8 rows prepared once for sibling products, where the build
  // has the FP8 GEMM (implementations.cc declares it only then).
  if ((!encoding || *encoding == format::Encoding::kFp8Scaled) && fp8::Available()) {
    auto prep = Fp8RowsPrepareSelectedSource();
    if (!prep) return std::unexpected(prep.error());
    sources.push_back(std::move(*prep));
    auto norm_prep = RmsNormFp8PrepareSelectedSource();
    if (!norm_prep) return std::unexpected(norm_prep.error());
    sources.push_back(std::move(*norm_prep));
  }
  // NV4P: declared-W4A4 NVFP4 rows likewise.
  if ((!encoding || *encoding == format::Encoding::kNvfp4) && fp4::Available()) {
    auto prep = Fp4RowsPrepareSelectedSource();
    if (!prep) return std::unexpected(prep.error());
    sources.push_back(std::move(*prep));
    auto norm_prep = RmsNormFp4PrepareSelectedSource();
    if (!norm_prep) return std::unexpected(norm_prep.error());
    sources.push_back(std::move(*norm_prep));
  }
  if (!encoding || *encoding == format::Encoding::kQ1_0) {
    auto prep = Q8RowsPrepareSelectedSource();
    if (!prep) return std::unexpected(prep.error());
    sources.push_back(std::move(*prep));
  }
  if (!encoding || *encoding == format::Encoding::kTfq6) {
    auto tfq6 = Tfq6SelectedSource();
    if (!tfq6) return std::unexpected(tfq6.error());
    sources.push_back(std::move(*tfq6));
  }
  if (sources.empty()) {
    return std::unexpected("no decode sources available for requested encoding");
  }
  return CompositeSelectedSource(std::move(sources));
}

}  // namespace

std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> DecodeSelectedSource(
    std::optional<format::Encoding> encoding) {
  return Decode(encoding, &GroupedSelectedSource);
}

std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string>
DecodeResidentSelectedSource(std::optional<format::Encoding> encoding) {
  return Decode(encoding, &ResidentGroupedSelectedSource);
}

}  // namespace llmp::kernels::decode
