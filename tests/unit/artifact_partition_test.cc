// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <fstream>

#include "import/external_engram.h"
#include "import_fixtures.h"
namespace llmp::import {
namespace {
class ArtifactPartitionTest : public fixtures::ScratchTest {};
TEST_F(ArtifactPartitionTest, UnequalHeadRangesHaveUniformZeroPaddedRows) {
  auto source = dir_ / "test.safetensors";
  std::string data(33 * 10, ' ');
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<char>(i % 127 + 1);
  std::ofstream(source, std::ios::binary) << data;
  artifact::ExternalTableRef ref{.name = "table",
                                 .shard_filename = "test.safetensors",
                                 .file_bytes = artifact::Bytes(data.size()),
                                 .file_sha256 = base::Sha256().Update(data).Finish(),
                                 .rows = 10,
                                 .row_data_bytes = 320,
                                 .data_row_bytes = 32,
                                 .scale_offset = 320,
                                 .scale_bytes = 10,
                                 .scale_row_bytes = 1};
  std::array<std::uint64_t, 5> boundaries{0, 1, 4, 6, 10};
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    auto local = WriteSlicedExternalEngramTable(ref, source, dir_, boundaries, rank, 2);
    ASSERT_TRUE(local) << local.error().ToString();
    ASSERT_TRUE(artifact::ValidateExternalTableRef(*local));
    std::array<std::uint64_t, 3> subheads{0, 2, 4};
    EXPECT_FALSE(WriteSlicedExternalEngramTable(
        *local, artifact::SharedExternalTablePath(dir_, local->file_sha256), dir_, subheads, 0, 2));
    ASSERT_EQ(local->segments.size(), 1U);
    const auto& segment = local->segments.front();
    EXPECT_EQ(segment.first_head, rank * 2);
    EXPECT_EQ(local->rows, 6U);
    EXPECT_EQ(segment.valid_rows, rank ? 6U : 4U);
    EXPECT_EQ(segment.offsets,
              (rank ? std::vector<std::uint64_t>{0, 2, 6} : std::vector<std::uint64_t>{0, 1, 4}));
    std::ifstream file(artifact::SharedExternalTablePath(dir_, local->file_sha256),
                       std::ios::binary);
    std::string bytes(std::istreambuf_iterator<char>(file), {});
    EXPECT_EQ(bytes, data.substr(rank * 128, segment.valid_rows * 32) +
                         std::string((6 - segment.valid_rows) * 32, '\0') +
                         data.substr(320 + rank * 4, segment.valid_rows) +
                         std::string(6 - segment.valid_rows, '\0'));
  }
  // Even corruption outside the requested rank must prevent publication.
  data.back() ^= 1;
  std::ofstream(source, std::ios::binary) << data;
  auto corrupt = WriteSlicedExternalEngramTable(ref, source, dir_, boundaries, 0, 2);
  ASSERT_FALSE(corrupt);
  EXPECT_EQ(corrupt.error().rule, Rule::kContainer);
  EXPECT_TRUE(std::filesystem::is_empty(dir_ / ".staging"));
}
}  // namespace
}  // namespace llmp::import
