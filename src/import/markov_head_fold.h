// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Explicit importer fold for Inkling DSpark's Markov head (M3.5 review #18):
// folds `lm_head @ hidden_out.{weight,bias}` in FP64 into BF16 `fold_weight`
// ([rank, vocab_rows]) and F32 `fold_bias` ([vocab_rows]), matching upstream
// vLLM's `Inkling2MarkovHead.fold`. Lives in `src/import/` rather than CLI
// glue so every importer caller gets the same bounded, validated fold.

#ifndef LLMP_IMPORT_MARKOV_HEAD_FOLD_H_
#define LLMP_IMPORT_MARKOV_HEAD_FOLD_H_

#include <expected>
#include <filesystem>
#include <utility>

#include "artifact/artifact.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "spec/spec.h"

namespace llmp::import {

// RAII owner for the temporary backing file produced by FoldDsparkMarkovHead.
class FoldedMarkovHeadFile {
 public:
  FoldedMarkovHeadFile() = default;
  FoldedMarkovHeadFile(const FoldedMarkovHeadFile&) = delete;
  FoldedMarkovHeadFile& operator=(const FoldedMarkovHeadFile&) = delete;
  FoldedMarkovHeadFile(FoldedMarkovHeadFile&& other) noexcept
      : path_(std::exchange(other.path_, {})) {}
  FoldedMarkovHeadFile& operator=(FoldedMarkovHeadFile&& other) noexcept;
  ~FoldedMarkovHeadFile();

  const std::filesystem::path& path() const { return path_; }
  void Reset(std::filesystem::path next = {});

 private:
  std::filesystem::path path_{};
};

// Replaces `markov_head.hidden_out.{weight,bias}` in `input` with
// `markov_head.fold_weight` (BF16) and `markov_head.fold_bias` (F32) backed by
// a temporary file in `scratch_dir` owned by `temp_out`. Returns true when the
// fold ran, false when `input` does not carry the foldable Markov head pair.
std::expected<bool, Error> FoldDsparkMarkovHead(const artifact::Artifact& target_artifact,
                                                const std::filesystem::path& target_root,
                                                const spec::ModelSpec& target_model,
                                                const std::filesystem::path& scratch_dir,
                                                Checkpoint& input,
                                                FoldedMarkovHeadFile& temp_out);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_MARKOV_HEAD_FOLD_H_
