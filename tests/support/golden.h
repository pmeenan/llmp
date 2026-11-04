// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Golden values from independent references, the only way a test reads them
// (docs/reference-comparisons.md, "Golden values").
//
// A generator `tools/reference/<family>_<what>.py` runs the pinned upstream
// implementation in a pinned reference image on archived checkpoints and
// writes `docs/experiments/<exp>/golden/<file>.{json,safetensors}` with
// `provenance.json` beside them (tools/reference/golden.py):
//
//   {"format": "llmp-golden-provenance/1",
//    "generator": "tools/reference/...", "command": "...",
//    "image": "<name>@sha256:<digest>", "source_pin": "...",
//    "host": "...", "date": "<UTC ISO-8601>",
//    "checkpoints": [{"repo": "<org>/<name>", "revision": "<40 hex>",
//                     "files": [{"path": "...", "size": N, "sha256": "..."}]}],
//    "outputs": {"<file>": {"bytes": N, "sha256": "..."}}}
//
// Loading a golden checks that the provenance exists and is complete, that
// its generator is a file of the source tree and its image is registered in
// tools/reference/images/images.json (Paths::source_root), that
// the golden file's bytes are the ones the generator wrote (SHA-256), and,
// for every checkpoint the provenance names, that the archive holds that
// revision (`<archive>/hf/<repo>@<revision>/llmp-archive.json` names the same
// repository and commit) and that every input file the generator read is
// present there with the recorded size and SHA-256 (the manifest's, and the
// file's size on disk). A golden whose provenance names checkpoints needs the
// archive mounted, so its test carries the `models` label.

#ifndef LLMP_TESTS_SUPPORT_GOLDEN_H_
#define LLMP_TESTS_SUPPORT_GOLDEN_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"

namespace llmp::test_support::golden {

inline constexpr std::string_view kProvenanceFormat = "llmp-golden-provenance/1";

struct CheckpointFile {
  std::string path;  // relative to the revision's directory
  std::uint64_t size = 0;
  std::string sha256;  // lower-case hex
};

struct Checkpoint {
  std::string repo;      // <org>/<name>
  std::string revision;  // the 40-hex commit
  std::vector<CheckpointFile> files;
  std::filesystem::path dir;  // <archive>/hf/<repo>@<revision>, once verified
};

struct Provenance {
  std::string generator;
  std::string command;
  std::string image;  // <name>@sha256:<64 hex>
  std::string source_pin;
  std::string host;
  std::string date;
  std::vector<Checkpoint> checkpoints;
};

struct Paths {
  // The source tree: the provenance's generator must exist under it and its
  // image must be registered in tools/reference/images/images.json (an image
  // built there by image_id, or a base digest it records, or its
  // "allowed_images" list). LLMP_GOLDEN_SOURCE_ROOT overrides the build's.
  std::filesystem::path source_root;
  // docs/experiments; LLMP_GOLDEN_ROOT overrides the source tree's.
  std::filesystem::path experiments;
  // The model archive's `checkpoints` root; LLMP_CHECKPOINTS overrides
  // /mnt/llm/checkpoints.
  std::filesystem::path archive;
};
Paths DefaultPaths();

// Reads and checks `<experiments>/<experiment>/golden/provenance.json` and
// the archive revisions it names. `output` is the golden file the caller
// loads; its bytes must match the provenance's record of it.
std::expected<Provenance, std::string> LoadProvenance(const Paths& paths,
                                                      std::string_view experiment,
                                                      std::string_view output);

// A JSON golden. `checkpoint(repo)` returns the verified archive revision.
class JsonGolden {
 public:
  base::json::Value root() const { return document_.root(); }
  const Provenance& provenance() const { return provenance_; }
  std::expected<const Checkpoint*, std::string> checkpoint(std::string_view repo) const;

 private:
  friend std::expected<JsonGolden, std::string> LoadJson(const Paths& paths,
                                                         std::string_view experiment,
                                                         std::string_view file);
  base::json::Document document_;
  Provenance provenance_;
};

std::expected<JsonGolden, std::string> LoadJson(const Paths& paths, std::string_view experiment,
                                                std::string_view file);
inline std::expected<JsonGolden, std::string> LoadJson(std::string_view experiment,
                                                       std::string_view file) {
  return LoadJson(DefaultPaths(), experiment, file);
}

// A safetensors golden: tensors in the file's own dtype, read as doubles.
enum class DType : std::uint8_t { kF64, kF32, kF16, kBF16, kI64, kI32, kI16, kI8, kU8, kBool };

struct Tensor {
  std::string name;
  DType dtype = DType::kF32;
  std::vector<std::uint64_t> shape;
  std::vector<std::byte> bytes;  // little-endian, as stored
  std::uint64_t elements() const;
  // Every element widened exactly to double (an I64 beyond 2^53 is refused).
  std::expected<std::vector<double>, std::string> AsDoubles() const;
  std::expected<std::vector<float>, std::string> AsFloats() const;  // F32/F16/BF16 only
};

class TensorGolden {
 public:
  const Provenance& provenance() const { return provenance_; }
  const std::vector<Tensor>& tensors() const { return tensors_; }
  std::expected<const Tensor*, std::string> find(std::string_view name) const;
  std::expected<const Checkpoint*, std::string> checkpoint(std::string_view repo) const;
  const std::vector<std::pair<std::string, std::string>>& metadata() const { return metadata_; }

 private:
  friend std::expected<TensorGolden, std::string> LoadSafetensors(const Paths& paths,
                                                                  std::string_view experiment,
                                                                  std::string_view file);
  Provenance provenance_;
  std::vector<Tensor> tensors_;
  std::vector<std::pair<std::string, std::string>> metadata_;
};

std::expected<TensorGolden, std::string> LoadSafetensors(const Paths& paths,
                                                         std::string_view experiment,
                                                         std::string_view file);
inline std::expected<TensorGolden, std::string> LoadSafetensors(std::string_view experiment,
                                                                std::string_view file) {
  return LoadSafetensors(DefaultPaths(), experiment, file);
}

// Parses a safetensors image (exposed for the loader's tests).
std::expected<std::vector<Tensor>, std::string> ParseSafetensors(
    std::span<const std::byte> bytes,
    std::vector<std::pair<std::string, std::string>>* metadata = nullptr);

}  // namespace llmp::test_support::golden

#endif  // LLMP_TESTS_SUPPORT_GOLDEN_H_
