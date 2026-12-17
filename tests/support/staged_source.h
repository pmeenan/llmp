// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The one resolver for tests that read a staged source checkpoint (SelfArt-2,
// AGENTS.md rule 14). Our engine serves from published artifacts and never
// reads `<models dir>/models/`; a test whose purpose is the importer on a real
// checkpoint, or a reference comparison, reads the staged source, and skips
// with the command that stages it when it is absent: never a silent fallback,
// never a read of the NAS inside a GPU job (the stage copy is its own
// `spark-job --shared` job queued before the GPU job). The message is
// tools/require-staged's.
//
//   const auto path = Models() / "models/ORG/REPO@REV8/file.gguf";
//   LLMP_SKIP_UNLESS_STAGED(path);   // GTEST_SKIP with the stage command
//

#ifndef LLMP_TESTS_SUPPORT_STAGED_SOURCE_H_
#define LLMP_TESTS_SUPPORT_STAGED_SOURCE_H_

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

namespace llmp::test_support {

// The `ORG/REPO@REV` revision a path under `models/` names, or empty.
inline std::string StagedRevisionOf(const std::filesystem::path& path) {
  std::string two_back;
  std::string one_back;
  for (const auto& part : path) {
    const std::string name = part.string();
    if (two_back == "models" && name.find('@') != std::string::npos) return one_back + "/" + name;
    two_back = one_back;
    one_back = name;
  }
  return "";
}

// What a skipped test prints: the revision, where it was looked for, and the
// staging job (the same text tools/require-staged prints). A source outside
// `models/` (reference-models/, a curated local copy of an archived file) has
// no staging command: it is restored from the NAS archive.
inline std::string StageMessage(const std::filesystem::path& path) {
  const std::string revision = StagedRevisionOf(path);
  if (revision.empty()) {
    return "model absent: needs the local source " + path.string() +
           ", absent (a copy of an archived checkpoint outside models/: restore it from the NAS "
           "archive, docs/model-archive.md)";
  }
  std::string name = revision.substr(revision.find('/') + 1);
  name = name.substr(0, name.find('@')).substr(0, 24);
  return "model absent: needs the staged source " + revision + " (" + path.string() +
         " is absent). Stage with: ~/.local/bin/spark-job start --shared --timeout 7200 --name "
         "stage-" +
         name + " -- ~/.local/bin/mise run stage -- " + revision +
         "   # in the checkout, queued before the GPU job (tools/require-staged prints it)";
}

inline bool StagedSourceMissing(const std::filesystem::path& path) {
  std::error_code error;
  return !std::filesystem::exists(path, error);
}

}  // namespace llmp::test_support

#define LLMP_SKIP_UNLESS_STAGED(path)                                          \
  do {                                                                         \
    if (::llmp::test_support::StagedSourceMissing(path))                       \
      GTEST_SKIP() << ::llmp::test_support::StageMessage(path);                \
  } while (false)

#endif  // LLMP_TESTS_SUPPORT_STAGED_SOURCE_H_
