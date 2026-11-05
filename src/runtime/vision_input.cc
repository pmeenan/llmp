// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/vision_input.h"

#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <variant>

namespace llmp::runtime {
namespace {

std::expected<std::int64_t, std::string> Int(const spec::ComponentRef& c, std::string_view name,
                                             std::int64_t fallback, bool required) {
  const spec::Param* p = c.Find(name);
  if (p == nullptr) {
    if (required) return std::unexpected(std::format("image.input states no {}", name));
    return fallback;
  }
  if (!std::holds_alternative<std::int64_t>(p->value))
    return std::unexpected(std::format("image.input's {} is not an integer", name));
  return std::get<std::int64_t>(p->value);
}

std::expected<std::string_view, std::string> Name(const spec::ComponentRef& c,
                                                  std::string_view name) {
  const spec::Param* p = c.Find(name);
  if (p == nullptr || !std::holds_alternative<std::string>(p->value))
    return std::unexpected(std::format("image.input states no {}", name));
  return std::string_view(std::get<std::string>(p->value));
}

}  // namespace

std::expected<chat::ImageInputSpec, std::string> VisionInputOf(const spec::Stage& stage) {
  if (stage.layers.empty() || stage.layers.front().components.empty() ||
      stage.layers.front().components.front().kind != "image.input")
    return std::unexpected(std::format("stage {} does not take an image", stage.name));
  const auto& c = stage.layers.front().components.front();
  auto width = Int(c, "width", 0, true);
  auto height = Int(c, "height", 0, true);
  auto filter_name = Name(c, "filter");
  auto pad_name = Name(c, "pad");
  if (!width || !height || !filter_name || !pad_name)
    return std::unexpected(!width         ? width.error()
                           : !height      ? height.error()
                           : !filter_name ? filter_name.error()
                                          : pad_name.error());
  auto filter = chat::ResizeFilterNamed(*filter_name);
  auto pad = chat::ResizePadNamed(*pad_name);
  if (!filter) return std::unexpected(filter.error());
  if (!pad) return std::unexpected(pad.error());
  if (*width < 1 || *height < 1 || *width > 65536 || *height > 65536)
    return std::unexpected("image.input's geometry is out of range");
  chat::ImageInputSpec out{.width = static_cast<std::uint32_t>(*width),
                           .height = static_cast<std::uint32_t>(*height),
                           .filter = *filter,
                           .pad = *pad};
  constexpr std::string_view kPad[3] = {"pad_r", "pad_g", "pad_b"};
  for (std::size_t i = 0; i < 3; ++i) {
    auto v = Int(c, kPad[i], 0, false);
    if (!v || *v < 0 || *v > 255) return std::unexpected("image.input's pad color is out of range");
    out.pad_color[i] = static_cast<std::uint8_t>(*v);
  }
  return out;
}

}  // namespace llmp::runtime
