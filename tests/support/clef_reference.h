// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "support/clef_head_oracle.h"

namespace llmp::test_support {

// Test-only config parser and safetensors header inspector/loader for Clef's
// JointSchemaHead checkpoints.
std::expected<ClefHeadConfig, std::string> ParseClefHeadConfig(std::string_view json_text);

std::expected<void, std::string> InspectClefJointHeadSafetensors(std::string_view path,
                                                                 const ClefHeadConfig& cfg);

std::expected<ClefJointHeadWeights, std::string> LoadClefJointHeadSafetensors(
    std::string_view path, const ClefHeadConfig& cfg);

// Scalar CPU reference for Clef's JointSchemaHead, used by tests to verify
// BuildClefJointHeadGraph / ExecuteClefJointHeadGraph against independent scalar
// arithmetic and PyTorch fixtures (D-107).
std::expected<ClefRecordDecision, std::string> EvaluateClefJointHead(
    const ClefJointHeadWeights& weights, const ClefHeadConfig& config,
    std::span<const float> hidden_states, std::uint32_t seq_len,
    std::span<const std::int32_t> input_ids, const ClefEncodedRecord& record,
    std::span<const float> output_embedding_table, std::size_t vocab_size);

std::expected<std::vector<ClefRecordDecision>, std::string> EvaluateClefJointHeadBatch(
    const ClefJointHeadWeights& weights, const ClefHeadConfig& config,
    std::span<const ClefBatchItem> batch, std::span<const float> output_embedding_table,
    std::size_t vocab_size);

}  // namespace llmp::test_support
