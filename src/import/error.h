// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Why a checkpoint was refused (D-009, D-066): the rule it broke, a static
// reason, and where: in a pipeline, which component (its role's index in
// model_index.json's sorted roles); which of its files (in the
// checkpoint's, or that component's, file order) and which item in it, a
// byte offset, a tensor, a metadata key or a shard, by index. As with the
// artifact reader, nothing from the checkpoint's own text (a name, a key, a
// value) is copied into an error, so a hostile name cannot reach a log or
// a terminal through one.

#ifndef LLMP_IMPORT_ERROR_H_
#define LLMP_IMPORT_ERROR_H_

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>

namespace llmp::import {

class ErrorDetail {
 public:
  ErrorDetail() = default;
  explicit ErrorDetail(std::string text)
      : text_(text.empty() ? nullptr : std::make_unique<const std::string>(std::move(text))) {}
  ErrorDetail(const ErrorDetail& other)
      : text_(other.text_ ? std::make_unique<const std::string>(*other.text_) : nullptr) {}
  ErrorDetail& operator=(const ErrorDetail& other) {
    if (this != &other) {
      text_ = other.text_ ? std::make_unique<const std::string>(*other.text_) : nullptr;
    }
    return *this;
  }
  ErrorDetail(ErrorDetail&&) noexcept = default;
  ErrorDetail& operator=(ErrorDetail&&) noexcept = default;
  ~ErrorDetail() = default;

  bool empty() const noexcept { return !text_ || text_->empty(); }
  std::string_view view() const noexcept {
    return text_ ? std::string_view(*text_) : std::string_view{};
  }
  bool operator==(const ErrorDetail& other) const noexcept { return view() == other.view(); }

 private:
  std::unique_ptr<const std::string> text_;
};

enum class Rule : std::uint8_t {
  kIo,            // a system call failed, or a file changed while it was read
  kEscape,        // a path that leaves the checkpoint where it must stay inside it
  kFileType,      // not a regular file or directory, or absent
  kContainer,     // the container's structure: truncation, types, offsets, alignment, overlap
  kBounds,        // beyond one of the reader's caps
  kUnsupported,   // a type, dtype or quantization the format layer cannot describe
  kShards,        // a split GGUF's or a sharded checkpoint's files disagree
  kConfig,        // config.json, the shard index or a quantization config is invalid
  kQuantization,  // a quantized tensor's parts do not pair as its scheme says
};

std::string_view RuleName(Rule rule);

inline constexpr std::uint64_t kNoItem = std::numeric_limits<std::uint64_t>::max();

enum class ItemKind : std::uint8_t { kNone, kByte, kTensor, kKey, kShard };

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them breaks -Werror=missing-field-initializers
// in callers using designated initializers.
struct Error {
  Rule rule = Rule::kContainer;
  std::string_view reason{};     // static text
  std::uint64_t file = kNoItem;  // the file's index in the checkpoint's order
  ItemKind kind = ItemKind::kNone;
  std::uint64_t item = kNoItem;
  std::uint64_t component = kNoItem;  // a pipeline's component, by role index
  ErrorDetail detail{};

  // "container: a tensor's data past the end of its file (file 1, tensor 17)",
  // in a pipeline "(component 2, file 1, tensor 17)".
  std::string ToString() const;
};
// NOLINTEND(readability-redundant-member-init)

}  // namespace llmp::import

#endif  // LLMP_IMPORT_ERROR_H_
