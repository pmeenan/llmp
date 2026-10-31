// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Safe non-executing PyTorch zip archive reader (D-009). Reads uncompressed
// torch.save .pth and .pt archives with restricted pickle protocol 2-5
// reconstruction.
#ifndef LLMP_IMPORT_READERS_PYTORCH_ZIP_H_
#define LLMP_IMPORT_READERS_PYTORCH_ZIP_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>

#include "import/checkpoint.h"
#include "import/error.h"

namespace llmp::import {

// Parses an uncompressed PyTorch zip archive from memory.
std::expected<Checkpoint, Error> ParsePytorchZip(std::span<const std::byte> bytes,
                                                 std::uint32_t file_index = 0);

// Reads a single PyTorch zip checkpoint (.pth or .pt file).
std::expected<Checkpoint, Error> ReadPytorchZipFile(const std::filesystem::path& file);

// Reads a Kokoro checkpoint directory (config.json + kokoro-v1_0.pth + voices/*.pt).
std::expected<Checkpoint, Error> ReadKokoroDirectory(const std::filesystem::path& directory);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_READERS_PYTORCH_ZIP_H_
