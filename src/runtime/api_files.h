// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_RUNTIME_API_FILES_H_
#define LLMP_RUNTIME_API_FILES_H_
#include <functional>

#include "runtime/api.h"
namespace llmp::runtime::api {
struct Upload {
  std::string filename, mime, data;
};
using FileReader = std::function<std::expected<Upload, Error>(std::string_view, MemoryCharge&)>;
class FileScope {
 public:
  explicit FileScope(const FileReader& reader) : previous_(std::exchange(current_, &reader)) {}
  ~FileScope() { current_ = previous_; }
  static std::expected<Upload, Error> Read(std::string_view id, MemoryCharge& charge);

 private:
  inline static thread_local const FileReader* current_ = nullptr;
  const FileReader* previous_;
};
std::expected<chat::MessagePart, Error> ParseVisualPart(const base::json::Value& part,
                                                        const std::string& where, bool video,
                                                        RequestMemory* memory,
                                                        MemoryCharge& charge);
std::expected<chat::ImagePart, Error> FileImage(
    std::string_view id, MemoryCharge& charge, chat::ImageDetail detail = chat::ImageDetail::kAuto);
std::expected<std::vector<chat::DocumentPart>, Error> FileDocument(std::string_view id,
                                                                   RequestMemory* memory,
                                                                   MemoryCharge& charge,
                                                                   chat::DocumentFields fields = {},
                                                                   bool page_images = true);
}  // namespace llmp::runtime::api
#endif
