// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/markov_head_fold.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/artifact.h"
#include "base/sha256.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

float Bf16ToF32(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::uint16_t F32ToBf16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U) {
    return static_cast<std::uint16_t>((bits >> 16U) | 0x0040U);
  }
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  bits += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(bits >> 16U);
}

}  // namespace

FoldedMarkovHeadFile& FoldedMarkovHeadFile::operator=(FoldedMarkovHeadFile&& other) noexcept {
  if (this != &other) {
    Reset(std::exchange(other.path_, {}));
  }
  return *this;
}

FoldedMarkovHeadFile::~FoldedMarkovHeadFile() { Reset(); }

void FoldedMarkovHeadFile::Reset(std::filesystem::path next) {
  if (!path_.empty()) {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }
  path_ = std::move(next);
}

std::expected<bool, Error> FoldDsparkMarkovHead(const artifact::Artifact& target_artifact,
                                                const std::filesystem::path& target_root,
                                                const spec::ModelSpec& target_model,
                                                const std::filesystem::path& scratch_dir,
                                                Checkpoint& input, FoldedMarkovHeadFile& temp_out) {
  const auto find_tensor = [&](std::string_view name) -> std::optional<std::size_t> {
    for (std::size_t i = 0; i < input.tensors.size(); ++i) {
      if (input.tensors[i].name == name) return i;
    }
    return std::nullopt;
  };
  const auto w_idx = find_tensor("markov_head.hidden_out.weight");
  const auto b_idx = find_tensor("markov_head.hidden_out.bias");
  if (!w_idx || !b_idx) return false;
  const Tensor& tw = input.tensors[*w_idx];
  const Tensor& tb = input.tensors[*b_idx];
  if (tw.format.encoding != format::Encoding::kBF16 || tw.format.shape.rank != 2 ||
      tb.format.encoding != format::Encoding::kBF16 || tb.format.shape.rank != 1) {
    return false;
  }
  const auto checked_mul = [](std::uint64_t a, std::uint64_t b) -> std::optional<std::uint64_t> {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return std::nullopt;
    return a * b;
  };
  constexpr std::uint64_t kMaxFoldBytes = std::uint64_t{1} << 30;    // 1 GiB
  constexpr std::uint64_t kMaxLmHeadBytes = std::uint64_t{4} << 30;  // 4 GiB

  const std::uint64_t rank = tw.format.shape.ne[0];
  const std::uint64_t width = tw.format.shape.ne[1];
  if (rank == 0 || width == 0 || tb.format.shape.ne[0] != width) return false;
  if (tw.extent.file >= input.files.size() || tb.extent.file >= input.files.size()) {
    return std::unexpected(
        Error{.rule = Rule::kConfig, .reason = "markov head extent file out of range"});
  }

  const auto res_idx = target_artifact.FindResource("unembed.weight");
  if (!res_idx) return false;
  const artifact::Resource& res = target_artifact.resources()[*res_idx];
  if (!res.format || res.format->encoding != format::Encoding::kBF16 ||
      res.format->shape.rank != 2 || res.format->shape.ne[0] != width) {
    return false;
  }
  std::uint64_t vocab_rows = res.format->shape.ne[1];
  if (vocab_rows == 0) return false;
  if (!target_model.stages.empty() && target_model.stages.front().heads.output) {
    if (const auto* rows_p = target_model.stages.front().heads.output->Find("rows")) {
      if (const auto* r = std::get_if<std::int64_t>(&rows_p->value);
          r != nullptr && *r > 0 && static_cast<std::uint64_t>(*r) <= vocab_rows) {
        vocab_rows = static_cast<std::uint64_t>(*r);
      }
    }
  }
  const auto w_elems = checked_mul(width, rank);
  const auto w_src_bytes = w_elems ? checked_mul(*w_elems, sizeof(std::uint16_t)) : std::nullopt;
  const auto b_src_bytes = checked_mul(width, sizeof(std::uint16_t));
  const auto lm_elems = checked_mul(vocab_rows, width);
  const auto lm_src_bytes = lm_elems ? checked_mul(*lm_elems, sizeof(std::uint16_t)) : std::nullopt;
  const auto fold_w_elems = checked_mul(vocab_rows, rank);
  const auto w_bytes_opt =
      fold_w_elems ? checked_mul(*fold_w_elems, sizeof(std::uint16_t)) : std::nullopt;
  const auto b_bytes_opt = checked_mul(vocab_rows, sizeof(float));
  if (!w_src_bytes || !b_src_bytes || !lm_src_bytes || !w_bytes_opt || !b_bytes_opt) {
    return std::unexpected(
        Error{.rule = Rule::kConfig, .reason = "markov head fold size overflow"});
  }
  if (tw.extent.bytes < *w_src_bytes || tb.extent.bytes < *b_src_bytes) {
    return std::unexpected(
        Error{.rule = Rule::kConfig, .reason = "markov head extent shorter than shape"});
  }
  if (*w_bytes_opt > kMaxFoldBytes || *b_bytes_opt > kMaxFoldBytes ||
      *lm_src_bytes > kMaxLmHeadBytes) {
    return std::unexpected(
        Error{.rule = Rule::kConfig, .reason = "markov head fold exceeds host allocation cap"});
  }
  const auto placement = target_artifact.ResourcePlacement(*res_idx);
  if (!placement) {
    return std::unexpected(
        Error{.rule = Rule::kIo, .reason = "cannot locate target unembed.weight"});
  }
  if (placement->bytes.value() < *lm_src_bytes) {
    return std::unexpected(Error{.rule = Rule::kConfig,
                                 .reason = "target unembed.weight shorter than expected shape"});
  }
  const artifact::Group& group = target_artifact.groups()[placement->group];
  const artifact::Shard& shard = target_artifact.shards()[group.shard];
  const std::filesystem::path shard_path = target_root / shard.path;
  const std::uint64_t unembed_offset =
      shard.data_offset.value() + group.offset.value() + placement->offset.value();

  const auto read_bf16 = [](const std::filesystem::path& path, std::uint64_t offset,
                            std::size_t count) -> std::expected<std::vector<std::uint16_t>, Error> {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      return std::unexpected(
          Error{.rule = Rule::kIo, .reason = "cannot open tensor file for folding"});
    }
    in.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::uint16_t> buf(count);
    if (!in.read(reinterpret_cast<char*>(buf.data()),
                 static_cast<std::streamsize>(count * sizeof(std::uint16_t)))) {
      return std::unexpected(
          Error{.rule = Rule::kIo, .reason = "short read while folding markov head"});
    }
    return buf;
  };

  auto h_weight = read_bf16(input.files[tw.extent.file].path, tw.extent.offset,
                            static_cast<std::size_t>(*w_elems));
  if (!h_weight) return std::unexpected(h_weight.error());
  auto h_bias = read_bf16(input.files[tb.extent.file].path, tb.extent.offset,
                          static_cast<std::size_t>(width));
  if (!h_bias) return std::unexpected(h_bias.error());
  auto lm_head = read_bf16(shard_path, unembed_offset, static_cast<std::size_t>(*lm_elems));
  if (!lm_head) return std::unexpected(lm_head.error());

  std::vector<double> proj_f64(static_cast<std::size_t>(*w_elems));
  for (std::size_t i = 0; i < proj_f64.size(); ++i) proj_f64[i] = Bf16ToF32((*h_weight)[i]);
  std::vector<double> bias_f64(static_cast<std::size_t>(width));
  for (std::size_t i = 0; i < bias_f64.size(); ++i) bias_f64[i] = Bf16ToF32((*h_bias)[i]);

  std::vector<std::uint16_t> fold_w(static_cast<std::size_t>(*fold_w_elems));
  std::vector<float> fold_b(static_cast<std::size_t>(vocab_rows));
  const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
  const std::size_t n_threads = std::min<std::size_t>(
      hw, static_cast<std::size_t>(std::max<std::uint64_t>(1, vocab_rows / 256)));
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (std::size_t t = 0; t < n_threads; ++t) {
    const std::uint64_t v0 = (vocab_rows * t) / n_threads;
    const std::uint64_t v1 = (vocab_rows * (t + 1)) / n_threads;
    workers.emplace_back([&, v0, v1]() {
      std::vector<double> acc(static_cast<std::size_t>(rank));
      for (std::uint64_t v = v0; v < v1; ++v) {
        const std::uint16_t* row = lm_head->data() + (v * width);
        std::ranges::fill(acc, 0.0);
        double b_acc = 0.0;
        for (std::uint64_t k = 0; k < width; ++k) {
          const double h = static_cast<double>(Bf16ToF32(row[k]));
          b_acc += h * bias_f64[k];
          const double* pk = proj_f64.data() + (k * rank);
          for (std::uint64_t r = 0; r < rank; ++r) acc[r] += h * pk[r];
        }
        fold_b[v] = static_cast<float>(b_acc);
        std::uint16_t* dst = fold_w.data() + (v * rank);
        for (std::uint64_t r = 0; r < rank; ++r) dst[r] = F32ToBf16(static_cast<float>(acc[r]));
      }
    });
  }
  for (auto& w : workers) w.join();

  std::string tmpl = (scratch_dir / ".llmp-dspark-fold-XXXXXX").string();
  const int fd = ::mkstemp(tmpl.data());
  if (fd < 0) {
    return std::unexpected(
        Error{.rule = Rule::kIo, .reason = "failed creating temp file for fold"});
  }
  const std::filesystem::path tmp(tmpl);
  temp_out.Reset(tmp);
  const std::uint64_t w_bytes = *w_bytes_opt;
  const std::uint64_t b_bytes = *b_bytes_opt;
  const auto write_all = [fd](const void* data, std::uint64_t bytes) -> bool {
    const auto* ptr = static_cast<const char*>(data);
    std::uint64_t done = 0;
    while (done < bytes) {
      const ssize_t n = ::write(fd, ptr + done, static_cast<std::size_t>(bytes - done));
      if (n <= 0) return false;
      done += static_cast<std::uint64_t>(n);
    }
    return true;
  };
  const bool wrote = write_all(fold_w.data(), w_bytes) && write_all(fold_b.data(), b_bytes);
  struct stat st{};
  const int stat_rc = wrote ? ::fstat(fd, &st) : -1;
  const int close_rc = ::close(fd);
  if (!wrote || stat_rc != 0 || close_rc != 0) {
    return std::unexpected(Error{.rule = Rule::kIo, .reason = "failed writing folded markov head"});
  }
  base::Sha256 fold_hash;
  fold_hash.Update(std::as_bytes(std::span(fold_w)));
  fold_hash.Update(std::as_bytes(std::span(fold_b)));
  const auto file_idx = static_cast<std::uint32_t>(input.files.size());
  input.files.push_back({.name = "markov_fold.bin",
                         .path = tmp,
                         .bytes = static_cast<std::uint64_t>(st.st_size),
                         .device = static_cast<std::uint64_t>(st.st_dev),
                         .inode = static_cast<std::uint64_t>(st.st_ino),
                         .parsed = {.bytes = w_bytes + b_bytes, .sha256 = fold_hash.Finish()}});

  std::erase_if(input.tensors, [](const Tensor& t) {
    return t.name == "markov_head.hidden_out.weight" || t.name == "markov_head.hidden_out.bias";
  });
  input.tensors.push_back({.name = "markov_head.fold_weight",
                           .format = {.encoding = format::Encoding::kBF16,
                                      .shape = {.ne = {rank, vocab_rows, 1, 1}, .rank = 2}},
                           .part = format::PartRole::kData,
                           .experts = false,
                           .extent = {.file = file_idx, .offset = 0, .bytes = w_bytes},
                           .dtype = "BF16",
                           .dims = {vocab_rows, rank}});
  input.tensors.push_back({.name = "markov_head.fold_bias",
                           .format = {.encoding = format::Encoding::kF32,
                                      .shape = {.ne = {vocab_rows, 1, 1, 1}, .rank = 1}},
                           .part = format::PartRole::kData,
                           .experts = false,
                           .extent = {.file = file_idx, .offset = w_bytes, .bytes = b_bytes},
                           .dtype = "F32",
                           .dims = {vocab_rows}});
  return true;
}

}  // namespace llmp::import
