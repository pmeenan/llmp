// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/clef_pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/verify.h"
#include "kernels/reference/exec.h"

namespace llmp::model {
namespace {

constexpr std::string_view kSystemPrompt =
    "Read the complete state and schema. Decide every field jointly. Each answer "
    "must be exactly one of that field's allowed options.";

constexpr std::string_view kVisionPlaceholder = "<|vision_start|><|image_pad|><|vision_end|>";
constexpr std::string_view kVideoPlaceholder = "<|vision_start|><|video_pad|><|vision_end|>";

std::size_t EscapedJsonSize(std::string_view s) noexcept {
  std::size_t len = s.size();
  for (char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\' || c == '\b' || c == '\f' || c == '\n' || c == '\r' || c == '\t') {
      ++len;
    } else if (c < 0x20U) {
      len += 5;
    }
  }
  return len;
}

void AppendEscapedJson(std::string& out, std::string_view s) {
  constexpr char kHex[] = "0123456789abcdef";
  for (char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '"') {
      out += "\\\"";
    } else if (c == '\\') {
      out += "\\\\";
    } else if (c == '\b') {
      out += "\\b";
    } else if (c == '\f') {
      out += "\\f";
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c < 0x20U) {
      out += "\\u00";
      out += kHex[(c >> 4U) & 0x0FU];
      out += kHex[c & 0x0FU];
    } else {
      out += ch;
    }
  }
}

std::string BuildOptionSemanticsJson(std::string_view opt_id, std::string_view desc) {
  std::string out;
  if (desc.empty()) {
    constexpr std::string_view kPrefix = R"({"option_id":")";
    constexpr std::string_view kSuffix = R"("})";
    out.reserve(kPrefix.size() + EscapedJsonSize(opt_id) + kSuffix.size());
    out.append(kPrefix);
    AppendEscapedJson(out, opt_id);
    out.append(kSuffix);
  } else {
    constexpr std::string_view kPrefix = R"({"description":")";
    constexpr std::string_view kMid = R"(","option_id":")";
    constexpr std::string_view kSuffix = R"("})";
    out.reserve(kPrefix.size() + EscapedJsonSize(desc) + kMid.size() + EscapedJsonSize(opt_id) +
                kSuffix.size());
    out.append(kPrefix);
    AppendEscapedJson(out, desc);
    out.append(kMid);
    AppendEscapedJson(out, opt_id);
    out.append(kSuffix);
  }
  return out;
}

}  // namespace

std::vector<std::pair<std::string, std::string>> BuildClefNoulOptions(
    std::optional<std::string_view> true_criteria, std::optional<std::string_view> false_criteria) {
  std::string t =
      true_criteria ? std::string(*true_criteria) : "The proposition is true or the answer is yes.";
  std::string f = false_criteria ? std::string(*false_criteria)
                                 : "The proposition is false or the answer is no.";
  return {{"true", std::move(t)}, {"false", std::move(f)}};
}

std::vector<std::pair<std::string, std::string>> BuildClefChoiceOptions(
    std::span<const std::pair<std::string_view, std::string_view>> criteria) {
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(criteria.size());
  for (const auto& [k, v] : criteria) {
    out.emplace_back(std::string(k), std::string(v));
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  return out;
}

std::vector<std::pair<std::string, std::string>> BuildClefScoreOptions(
    std::span<const std::string_view> criteria) {
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(criteria.size());
  for (std::size_t i = 0; i < criteria.size(); ++i) {
    out.emplace_back(std::to_string(i), std::string(criteria[i]));
  }
  return out;
}

std::expected<ClefEncodedRecord, std::string> EncodeClefRecord(
    const ClefTokenizeFn& tokenize, std::string_view record_id, std::string_view state_text,
    std::span<const ClefQuestionSpec> questions, std::uint32_t num_images, std::uint32_t num_videos,
    std::uint32_t max_length, std::optional<std::uint32_t> max_state_tokens) {
  if (questions.empty()) {
    return std::unexpected("record produced no model input or questions");
  }

  std::vector<std::int32_t> schema_ids;
  schema_ids.reserve(max_length);
  const auto append_schema = [&](std::vector<std::int32_t> toks) -> bool {
    const bool ok = toks.size() <= max_length && schema_ids.size() <= max_length - toks.size();
    if (ok) {
      schema_ids.insert(schema_ids.end(), toks.begin(), toks.end());
    }
    std::vector<std::int32_t>().swap(toks);
    return ok;
  };
  const auto schema_too_long = [max_length]() {
    return std::unexpected(std::format("schema exceeds max_length ({})", max_length));
  };
  if (!append_schema(tokenize("\n\nSCHEMA FIELDS:\n"))) return schema_too_long();

  std::vector<ClefEncodedQuestion> encoded_questions;
  encoded_questions.reserve(questions.size());

  for (std::size_t q_idx = 0; q_idx < questions.size(); ++q_idx) {
    const auto& q = questions[q_idx];
    std::string_view type_str;
    switch (q.type) {
      case ClefQuestionType::kNoul:
        type_str = "noul";
        break;
      case ClefQuestionType::kChoice:
        type_str = "choice";
        break;
      case ClefQuestionType::kScore:
        type_str = "score";
        break;
    }

    {
      const std::string idx_str = std::to_string(q_idx + 1);
      constexpr std::string_view kFieldPrefix = "\nFIELD ";
      constexpr std::string_view kIdPrefix = "\nID: ";
      constexpr std::string_view kTypePrefix = "\nTYPE: ";
      constexpr std::string_view kInstrPrefix = "\nINSTRUCTION: ";
      std::string field_hdr;
      field_hdr.reserve(kFieldPrefix.size() + idx_str.size() + kIdPrefix.size() +
                        q.question_id.size() + kTypePrefix.size() + type_str.size() +
                        kInstrPrefix.size());
      field_hdr.append(kFieldPrefix);
      field_hdr.append(idx_str);
      field_hdr.append(kIdPrefix);
      field_hdr.append(q.question_id);
      field_hdr.append(kTypePrefix);
      field_hdr.append(type_str);
      field_hdr.append(kInstrPrefix);
      if (!append_schema(tokenize(field_hdr))) return schema_too_long();
    }

    const auto question_start = static_cast<std::uint32_t>(schema_ids.size());
    const std::string_view instr = q.instructions.empty() ? q.question_id : q.instructions;
    if (!append_schema(tokenize(instr))) return schema_too_long();
    const auto question_end = static_cast<std::uint32_t>(schema_ids.size());

    if (!append_schema(tokenize("\nALLOWED OPTIONS:\n"))) return schema_too_long();

    std::vector<std::pair<std::uint32_t, std::uint32_t>> option_spans;
    std::vector<std::string> option_ids;
    option_spans.reserve(q.options.size());
    option_ids.reserve(q.options.size());

    for (std::size_t opt_idx = 0; opt_idx < q.options.size(); ++opt_idx) {
      const auto& [opt_id, desc] = q.options[opt_idx];
      {
        const std::string opt_hdr = std::format("OPTION {}: ", opt_idx + 1);
        if (!append_schema(tokenize(opt_hdr))) return schema_too_long();
      }

      const auto opt_start = static_cast<std::uint32_t>(schema_ids.size());
      {
        const std::string semantics = BuildOptionSemanticsJson(opt_id, desc);
        if (!append_schema(tokenize(semantics))) return schema_too_long();
      }
      const auto opt_end = static_cast<std::uint32_t>(schema_ids.size());

      option_spans.emplace_back(opt_start, opt_end);
      option_ids.push_back(opt_id);

      if (!append_schema(tokenize("\n"))) return schema_too_long();
    }

    if (!append_schema(tokenize("END FIELD\n"))) return schema_too_long();

    encoded_questions.push_back({
        .question_id = q.question_id,
        .type = q.type,
        .question_span = {question_start, question_end},
        .option_spans = std::move(option_spans),
        .option_ids = std::move(option_ids),
    });
  }

  if (schema_ids.capacity() > schema_ids.size()) {
    std::vector<std::int32_t> exact_schema(schema_ids.begin(), schema_ids.end());
    schema_ids.swap(exact_schema);
  }

  std::vector<std::int32_t> prefix_ids;
  {
    constexpr std::string_view kPrefixStart = "<|im_start|>system\n";
    constexpr std::string_view kPrefixMid = "<|im_end|>\n<|im_start|>user\nSTATE:\n";
    std::string prefix_text;
    const std::size_t media_bytes =
        (num_images > 0 || num_videos > 0)
            ? (num_images * kVisionPlaceholder.size() + num_videos * kVideoPlaceholder.size() + 1)
            : 0;
    prefix_text.reserve(kPrefixStart.size() + kSystemPrompt.size() + kPrefixMid.size() +
                        media_bytes);
    prefix_text.append(kPrefixStart);
    prefix_text.append(kSystemPrompt);
    prefix_text.append(kPrefixMid);
    if (num_images > 0 || num_videos > 0) {
      for (std::uint32_t i = 0; i < num_images; ++i) {
        prefix_text.append(kVisionPlaceholder);
      }
      for (std::uint32_t i = 0; i < num_videos; ++i) {
        prefix_text.append(kVideoPlaceholder);
      }
      prefix_text.push_back('\n');
    }
    prefix_ids = tokenize(prefix_text);
  }
  if (prefix_ids.capacity() > prefix_ids.size()) {
    std::vector<std::int32_t> exact_prefix(prefix_ids.begin(), prefix_ids.end());
    prefix_ids.swap(exact_prefix);
  }
  if (prefix_ids.size() > max_length || schema_ids.size() > max_length - prefix_ids.size()) {
    return std::unexpected(
        std::format("schema requires {} tokens before state, which exceeds max_length ({})",
                    prefix_ids.size() + schema_ids.size(), max_length));
  }

  constexpr std::string_view kSuffixText =
      "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";
  auto suffix_ids = tokenize(kSuffixText);
  if (suffix_ids.capacity() > suffix_ids.size()) {
    std::vector<std::int32_t> exact_suffix(suffix_ids.begin(), suffix_ids.end());
    suffix_ids.swap(exact_suffix);
  }

  const std::size_t fixed_length = prefix_ids.size() + schema_ids.size() + suffix_ids.size();
  if (fixed_length > max_length) {
    return std::unexpected(
        std::format("schema requires {} tokens before state, which exceeds max_length ({})",
                    fixed_length, max_length));
  }

  std::size_t max_state = max_length - fixed_length;
  if (max_state_tokens.has_value()) {
    max_state = std::min<std::size_t>(max_state, *max_state_tokens);
  }
  auto state_ids = tokenize(state_text);
  const std::size_t kept_state = std::min<std::size_t>(state_ids.size(), max_state);
  if (state_ids.capacity() > kept_state) {
    std::vector<std::int32_t> truncated(
        state_ids.begin(), state_ids.begin() + static_cast<std::ptrdiff_t>(kept_state));
    state_ids.swap(truncated);
  }

  const auto schema_offset = static_cast<std::uint32_t>(prefix_ids.size() + state_ids.size());
  for (auto& eq : encoded_questions) {
    eq.question_span.first += schema_offset;
    eq.question_span.second += schema_offset;
    for (auto& osp : eq.option_spans) {
      osp.first += schema_offset;
      osp.second += schema_offset;
    }
  }

  const std::size_t total_len =
      prefix_ids.size() + state_ids.size() + schema_ids.size() + suffix_ids.size();
  std::vector<std::int32_t> input_ids;
  input_ids.reserve(total_len);
  input_ids.insert(input_ids.end(), prefix_ids.begin(), prefix_ids.end());
  std::vector<std::int32_t>().swap(prefix_ids);
  input_ids.insert(input_ids.end(), state_ids.begin(), state_ids.end());
  std::vector<std::int32_t>().swap(state_ids);
  input_ids.insert(input_ids.end(), schema_ids.begin(), schema_ids.end());
  std::vector<std::int32_t>().swap(schema_ids);
  input_ids.insert(input_ids.end(), suffix_ids.begin(), suffix_ids.end());
  std::vector<std::int32_t>().swap(suffix_ids);

  if (input_ids.empty() || encoded_questions.empty()) {
    return std::unexpected("record produced no model input or questions");
  }

  return ClefEncodedRecord{
      .record_id = std::string(record_id),
      .input_ids = std::move(input_ids),
      .questions = std::move(encoded_questions),
      .num_images = num_images,
      .num_videos = num_videos,
  };
}

std::uint64_t ClefEvaluationWorkspaceBytes(const ClefHeadConfig& config, std::uint32_t seq_len,
                                           const ClefEncodedRecord& record) {
  const std::uint64_t n_seq = seq_len;
  const std::uint64_t n_q = record.questions.size();
  std::uint64_t n_opt = 0;
  for (const auto& q : record.questions) {
    n_opt += q.option_spans.size();
  }
  const std::uint64_t h = config.hidden_size;
  const std::uint64_t w = config.width;
  const std::uint64_t ff = config.feedforward;

  // Persistent vectors held across EvaluateClefJointHead:
  // seq_hidden, memory, question_vectors, option_contexts, lexical_options,
  // routed_options, base_fields, option_summaries, norm_summaries, gv_proj,
  // fields, final_fields.
  const std::uint64_t persistent_floats =
      n_seq * h + n_seq * w + n_q * h + 2 * n_opt * h + n_opt * w + 5 * n_q * w + w;

  // Peak per-layer workspace across evidence routing layers and decoder layers:
  const std::uint64_t routing_layer_floats = 5 * n_opt * w + 3 * n_seq * w + n_seq + n_opt * ff;
  const std::uint64_t decoder_layer_floats =
      6 * n_q * w + 2 * n_seq * w + std::max(n_q, n_seq) + n_q * ff;
  const std::uint64_t scoring_floats = 3 * h + 6 * w + n_opt * 2;
  const std::uint64_t peak_temp_floats =
      std::max({routing_layer_floats, decoder_layer_floats, scoring_floats});

  const std::uint64_t container_overhead = (3 * n_q + 2 * n_opt) * sizeof(std::vector<float>) +
                                           2 * n_q * sizeof(std::vector<std::vector<float>>);
  return (persistent_floats + peak_temp_floats) * sizeof(float) + container_overhead;
}

std::expected<ClefJointHeadGraphPlan, std::string> BuildClefJointHeadGraph(
    const ClefHeadConfig& config, std::uint32_t seq_len, const ClefEncodedRecord& record,
    std::size_t vocab_size) {
  if (seq_len == 0) {
    return std::unexpected("empty sequence length for Clef graph");
  }
  if (config.hidden_size == 0 || config.width == 0 || config.heads == 0 ||
      config.width % config.heads != 0 || config.feedforward == 0) {
    return std::unexpected("invalid ClefHeadConfig dimensions");
  }
  if (record.questions.empty()) {
    return std::unexpected("record has no questions for Clef graph");
  }
  if (vocab_size == 0) {
    return std::unexpected("vocab_size must be positive for Clef graph");
  }

  const std::uint64_t H = config.hidden_size;
  const std::uint64_t W = config.width;
  const std::uint64_t FF = config.feedforward;
  const std::uint64_t heads = config.heads;
  const std::uint64_t head_dim = W / heads;
  const std::uint64_t num_questions = record.questions.size();

  std::uint64_t total_options = 0;
  for (std::size_t q = 0; q < num_questions; ++q) {
    const auto& question = record.questions[q];
    auto [q_start, q_end] = question.question_span;
    if (q_start >= q_end || q_end > seq_len) {
      return std::unexpected(
          std::format("invalid question_span [{}, {}) for seq_len {}", q_start, q_end, seq_len));
    }
    if (question.option_spans.empty()) {
      return std::unexpected(std::format("question {} has no options", q));
    }
    for (auto [opt_start, opt_end] : question.option_spans) {
      if (opt_start >= opt_end || opt_end > seq_len) {
        return std::unexpected(std::format("invalid option_span [{}, {}) for seq_len {}", opt_start,
                                           opt_end, seq_len));
      }
    }
    total_options += question.option_spans.size();
  }

  ir::Builder b;
  b.SetJoined();

  const auto f32_1d = [](std::uint64_t d0) {
    return ir::Dense(format::Encoding::kF32, ir::ShapeOf({d0}));
  };
  const auto f32_2d = [](std::uint64_t d0, std::uint64_t d1) {
    return ir::Dense(format::Encoding::kF32, ir::ShapeOf({d0, d1}));
  };
  const auto i32_1d = [](std::uint64_t d0) {
    return ir::Dense(format::Encoding::kI32, ir::ShapeOf({d0}));
  };

  // Step inputs:
  const ir::TensorId hidden_states = b.Input(f32_2d(H, seq_len), "hidden_states");
  const ir::TensorId input_ids = b.Input(i32_1d(seq_len), "input_ids");
  const ir::TensorId question_type_ids = b.Input(i32_1d(num_questions), "question_type_ids");

  std::uint16_t next_role = 0;
  const auto add_weight = [&](const format::TensorFormat& fmt, std::string_view name) {
    return b.Weight(fmt, ir::WeightRef{.stage = 0, .component = 0, .role = next_role++, .layer = 0},
                    name);
  };

  const ir::TensorId output_embedding_table =
      add_weight(f32_2d(H, vocab_size), "backbone.output_embedding_table");

  const ir::TensorId hidden_norm_weight = add_weight(f32_1d(H), "hidden_norm.weight");
  const ir::TensorId hidden_norm_bias = add_weight(f32_1d(H), "hidden_norm.bias");
  const ir::TensorId memory_projection_weight =
      add_weight(f32_2d(H, W), "memory_projection.weight");
  const ir::TensorId question_projection_weight =
      add_weight(f32_2d(H, W), "question_projection.weight");
  const ir::TensorId option_question_projection_weight =
      add_weight(f32_2d(H, W), "option_question_projection.weight");
  const ir::TensorId global_projection_weight =
      add_weight(f32_2d(H, W), "global_projection.weight");
  const ir::TensorId option_context_projection_weight =
      add_weight(f32_2d(H, W), "option_context_projection.weight");
  const ir::TensorId option_lexical_projection_weight =
      add_weight(f32_2d(H, W), "option_lexical_projection.weight");
  const ir::TensorId type_embedding_weight = add_weight(f32_2d(W, 3), "type_embedding.weight");

  std::vector<ClefEvidenceLayerTensorIds> evidence_layers(config.routing_layers);
  for (std::uint32_t l = 0; l < config.routing_layers; ++l) {
    auto& el = evidence_layers[l];
    const std::string p = std::format("evidence_layers.{}.", l);
    el.query_norm_weight = add_weight(f32_1d(W), p + "query_norm.weight");
    el.query_norm_bias = add_weight(f32_1d(W), p + "query_norm.bias");
    el.memory_norm_weight = add_weight(f32_1d(W), p + "memory_norm.weight");
    el.memory_norm_bias = add_weight(f32_1d(W), p + "memory_norm.bias");
    el.attention_in_proj_weight = add_weight(f32_2d(W, 3 * W), p + "attention.in_proj_weight");
    el.attention_in_proj_bias = add_weight(f32_1d(3 * W), p + "attention.in_proj_bias");
    el.attention_out_proj_weight = add_weight(f32_2d(W, W), p + "attention.out_proj.weight");
    el.attention_out_proj_bias = add_weight(f32_1d(W), p + "attention.out_proj.bias");
    el.feedforward_norm_weight = add_weight(f32_1d(W), p + "feedforward_norm.weight");
    el.feedforward_norm_bias = add_weight(f32_1d(W), p + "feedforward_norm.bias");
    el.feedforward_0_weight = add_weight(f32_2d(W, FF), p + "feedforward.0.weight");
    el.feedforward_0_bias = add_weight(f32_1d(FF), p + "feedforward.0.bias");
    el.feedforward_3_weight = add_weight(f32_2d(FF, W), p + "feedforward.3.weight");
    el.feedforward_3_bias = add_weight(f32_1d(W), p + "feedforward.3.bias");
  }

  const ir::TensorId option_summary_norm_weight =
      add_weight(f32_1d(W), "option_summary_norm.weight");
  const ir::TensorId option_summary_norm_bias = add_weight(f32_1d(W), "option_summary_norm.bias");

  std::vector<ClefDecoderLayerTensorIds> layers(config.layers);
  for (std::uint32_t l = 0; l < config.layers; ++l) {
    auto& dl = layers[l];
    const std::string p = std::format("layers.{}.", l);
    dl.norm1_weight = add_weight(f32_1d(W), p + "norm1.weight");
    dl.norm1_bias = add_weight(f32_1d(W), p + "norm1.bias");
    dl.self_attn_in_proj_weight = add_weight(f32_2d(W, 3 * W), p + "self_attn.in_proj_weight");
    dl.self_attn_in_proj_bias = add_weight(f32_1d(3 * W), p + "self_attn.in_proj_bias");
    dl.self_attn_out_proj_weight = add_weight(f32_2d(W, W), p + "self_attn.out_proj.weight");
    dl.self_attn_out_proj_bias = add_weight(f32_1d(W), p + "self_attn.out_proj.bias");
    dl.norm2_weight = add_weight(f32_1d(W), p + "norm2.weight");
    dl.norm2_bias = add_weight(f32_1d(W), p + "norm2.bias");
    dl.multihead_attn_in_proj_weight =
        add_weight(f32_2d(W, 3 * W), p + "multihead_attn.in_proj_weight");
    dl.multihead_attn_in_proj_bias = add_weight(f32_1d(3 * W), p + "multihead_attn.in_proj_bias");
    dl.multihead_attn_out_proj_weight =
        add_weight(f32_2d(W, W), p + "multihead_attn.out_proj.weight");
    dl.multihead_attn_out_proj_bias = add_weight(f32_1d(W), p + "multihead_attn.out_proj.bias");
    dl.norm3_weight = add_weight(f32_1d(W), p + "norm3.weight");
    dl.norm3_bias = add_weight(f32_1d(W), p + "norm3.bias");
    dl.linear1_weight = add_weight(f32_2d(W, FF), p + "linear1.weight");
    dl.linear1_bias = add_weight(f32_1d(FF), p + "linear1.bias");
    dl.linear2_weight = add_weight(f32_2d(FF, W), p + "linear2.weight");
    dl.linear2_bias = add_weight(f32_1d(W), p + "linear2.bias");
  }

  const ir::TensorId field_norm_weight = add_weight(f32_1d(W), "field_norm.weight");
  const ir::TensorId field_norm_bias = add_weight(f32_1d(W), "field_norm.bias");
  const ir::TensorId option_norm_weight = add_weight(f32_1d(W), "option_norm.weight");
  const ir::TensorId option_norm_bias = add_weight(f32_1d(W), "option_norm.bias");
  const ir::TensorId residual_scorer_0_weight =
      add_weight(f32_2d(4 * W, W), "residual_scorer.0.weight");
  const ir::TensorId residual_scorer_0_bias = add_weight(f32_1d(W), "residual_scorer.0.bias");
  const ir::TensorId residual_scorer_3_weight =
      add_weight(f32_2d(W, 1), "residual_scorer.3.weight");
  const ir::TensorId residual_scorer_3_bias = add_weight(f32_1d(1), "residual_scorer.3.bias");
  const ir::TensorId prior_logit_scale = add_weight(f32_1d(1), "prior_logit_scale");
  const ir::TensorId joint_logit_scale = add_weight(f32_1d(1), "joint_logit_scale");
  const ir::TensorId residual_gate = add_weight(f32_1d(1), "residual_gate");

  const auto layer_norm = [&](ir::TensorId x, ir::TensorId w, ir::TensorId bias) {
    return b.Add(b.Mul(b.LayerNorm(x, 1e-5f), w), bias);
  };
  const auto linear_bias = [&](ir::TensorId x, ir::TensorId w, ir::TensorId bias) {
    return b.Add(b.MatMul(w, x), bias);
  };
  const auto view_rows = [&](ir::TensorId src, std::uint64_t width, std::uint64_t row_start,
                             std::uint64_t row_count) {
    const auto shape = ir::ShapeOf({width, row_count});
    const auto strides = ir::NaturalStrides(ir::Dense(format::Encoding::kF32, shape));
    return b.View(src, shape, strides, row_start * width * sizeof(float));
  };
  const auto view_1d = [&](ir::TensorId src, std::uint64_t elem_start, std::uint64_t elem_count) {
    const auto shape = ir::ShapeOf({elem_count});
    const auto strides = ir::NaturalStrides(ir::Dense(format::Encoding::kF32, shape));
    return b.View(src, shape, strides, elem_start * sizeof(float));
  };
  const auto pool_mean_span = [&](ir::TensorId seq_tensor, std::uint32_t start, std::uint32_t end) {
    const std::uint32_t span_len = end - start;
    const ir::TensorId slice = view_rows(seq_tensor, H, start, span_len);
    return b.Pool(slice, {}, {.ratio = span_len, .kind = ir::PoolKind::kMean});
  };
  const auto mha = [&](ir::TensorId query, std::uint64_t n_q, ir::TensorId kv, std::uint64_t n_kv,
                       ir::TensorId in_proj_w, ir::TensorId in_proj_b, ir::TensorId out_proj_w,
                       ir::TensorId out_proj_b) {
    const ir::TensorId qw = view_rows(in_proj_w, W, 0, W);
    const ir::TensorId kw = view_rows(in_proj_w, W, W, W);
    const ir::TensorId vw = view_rows(in_proj_w, W, 2 * W, W);
    const ir::TensorId qb = view_1d(in_proj_b, 0, W);
    const ir::TensorId kb = view_1d(in_proj_b, W, W);
    const ir::TensorId vb = view_1d(in_proj_b, 2 * W, W);

    const ir::TensorId q_proj = linear_bias(query, qw, qb);
    const ir::TensorId k_proj = linear_bias(kv, kw, kb);
    const ir::TensorId v_proj = linear_bias(kv, vw, vb);

    const ir::TensorId q_heads =
        b.Permute(b.Reshape(q_proj, ir::ShapeOf({head_dim, heads, n_q, 1})), {0, 2, 1, 3});
    const ir::TensorId k_heads =
        b.Permute(b.Reshape(k_proj, ir::ShapeOf({head_dim, heads, n_kv, 1})), {0, 2, 1, 3});
    const ir::TensorId v_heads =
        b.Permute(b.Reshape(v_proj, ir::ShapeOf({head_dim, heads, n_kv, 1})), {0, 2, 1, 3});

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const ir::TensorId attn_out =
        b.Attention(q_heads, k_heads, v_heads, {}, {}, {.scale = attn_scale});
    const ir::TensorId merged = b.Reshape(attn_out, ir::ShapeOf({W, n_q}));
    return linear_bias(merged, out_proj_w, out_proj_b);
  };

  // 1. LayerNorm on sequence hidden states -> [H, seq_len]
  const ir::TensorId seq_hidden = layer_norm(hidden_states, hidden_norm_weight, hidden_norm_bias);

  // 2. Memory projection -> [W, seq_len]
  const ir::TensorId memory = b.MatMul(memory_projection_weight, seq_hidden);

  // 3. Global vector (last token) -> [H, 1]
  const ir::TensorId global_vector = view_rows(seq_hidden, H, seq_len - 1, 1);

  // 4. Lexical sequence embeddings -> [H, seq_len]
  const ir::TensorId seq_lex = b.GetRows(output_embedding_table, input_ids);

  // 5. Span pooling for questions and options
  ir::TensorId question_vectors{};
  ir::TensorId all_opt_ctx{};
  ir::TensorId all_opt_lex{};
  ir::TensorId all_opt_q_proj{};

  for (std::size_t q = 0; q < num_questions; ++q) {
    const auto& question = record.questions[q];
    auto [q_start, q_end] = question.question_span;
    const ir::TensorId q_vec = pool_mean_span(seq_hidden, q_start, q_end);
    question_vectors = question_vectors.valid() ? b.Concat(question_vectors, q_vec, 1) : q_vec;

    const std::uint64_t num_opts = question.option_spans.size();
    const ir::TensorId oq_single = b.MatMul(option_question_projection_weight, q_vec);
    const ir::TensorId oq_rep =
        num_opts > 1 ? b.Repeat(oq_single, ir::ShapeOf({W, num_opts})) : oq_single;
    all_opt_q_proj = all_opt_q_proj.valid() ? b.Concat(all_opt_q_proj, oq_rep, 1) : oq_rep;

    for (std::size_t opt = 0; opt < num_opts; ++opt) {
      auto [opt_start, opt_end] = question.option_spans[opt];
      const ir::TensorId opt_ctx = pool_mean_span(seq_hidden, opt_start, opt_end);
      const ir::TensorId opt_lex = pool_mean_span(seq_lex, opt_start, opt_end);
      all_opt_ctx = all_opt_ctx.valid() ? b.Concat(all_opt_ctx, opt_ctx, 1) : opt_ctx;
      all_opt_lex = all_opt_lex.valid() ? b.Concat(all_opt_lex, opt_lex, 1) : opt_lex;
    }
  }

  const ir::TensorId oc_proj = b.MatMul(option_context_projection_weight, all_opt_ctx);
  const ir::TensorId ol_proj = b.MatMul(option_lexical_projection_weight, all_opt_lex);
  ir::TensorId routed_options = b.Add(b.Add(oc_proj, ol_proj), all_opt_q_proj);

  // 6. Evidence routing layers
  for (std::uint32_t l = 0; l < config.routing_layers; ++l) {
    const auto& el = evidence_layers[l];
    const ir::TensorId norm_q =
        layer_norm(routed_options, el.query_norm_weight, el.query_norm_bias);
    const ir::TensorId norm_m = layer_norm(memory, el.memory_norm_weight, el.memory_norm_bias);
    const ir::TensorId ca =
        mha(norm_q, total_options, norm_m, seq_len, el.attention_in_proj_weight,
            el.attention_in_proj_bias, el.attention_out_proj_weight, el.attention_out_proj_bias);
    routed_options = b.Add(routed_options, ca);

    const ir::TensorId norm_ff =
        layer_norm(routed_options, el.feedforward_norm_weight, el.feedforward_norm_bias);
    const ir::TensorId ff_h =
        b.Unary(linear_bias(norm_ff, el.feedforward_0_weight, el.feedforward_0_bias),
                ir::UnaryFn::kGeluErf);
    const ir::TensorId ff_out = linear_bias(ff_h, el.feedforward_3_weight, el.feedforward_3_bias);
    routed_options = b.Add(routed_options, ff_out);
  }

  // 7. Base fields and option summary routing
  const ir::TensorId base_fields = b.MatMul(question_projection_weight, question_vectors);
  const float routing_scale = 1.0f / std::sqrt(static_cast<float>(W));

  ir::TensorId option_summaries{};
  std::uint64_t opt_offset = 0;
  for (std::size_t q = 0; q < num_questions; ++q) {
    const std::uint64_t num_opts = record.questions[q].option_spans.size();
    const ir::TensorId opts_q = view_rows(routed_options, W, opt_offset, num_opts);
    const ir::TensorId bf_q = view_rows(base_fields, W, q, 1);
    const ir::TensorId scores_q = b.MatMul(opts_q, bf_q);
    const ir::TensorId weights_q = b.SoftMax(scores_q, {}, {}, {.scale = routing_scale});
    const ir::TensorId w_col = b.Reshape(weights_q, ir::ShapeOf({1, num_opts}));
    const ir::TensorId weighted_opts = b.Mul(opts_q, w_col);
    const ir::TensorId mean_q =
        b.Pool(weighted_opts, {},
               {.ratio = static_cast<std::uint32_t>(num_opts), .kind = ir::PoolKind::kMean});
    const ir::TensorId summary_q = b.Scale(mean_q, static_cast<float>(num_opts));
    option_summaries =
        option_summaries.valid() ? b.Concat(option_summaries, summary_q, 1) : summary_q;
    opt_offset += num_opts;
  }

  const ir::TensorId norm_summaries =
      layer_norm(option_summaries, option_summary_norm_weight, option_summary_norm_bias);
  const ir::TensorId gv_proj = b.MatMul(global_projection_weight, global_vector);
  const ir::TensorId type_embs = b.GetRows(type_embedding_weight, question_type_ids);
  ir::TensorId fields = b.Add(b.Add(b.Add(base_fields, norm_summaries), type_embs), gv_proj);

  // 8. TransformerDecoderLayers (norm_first=True)
  for (std::uint32_t l = 0; l < config.layers; ++l) {
    const auto& dl = layers[l];
    const ir::TensorId norm1_f = layer_norm(fields, dl.norm1_weight, dl.norm1_bias);
    const ir::TensorId sa =
        mha(norm1_f, num_questions, norm1_f, num_questions, dl.self_attn_in_proj_weight,
            dl.self_attn_in_proj_bias, dl.self_attn_out_proj_weight, dl.self_attn_out_proj_bias);
    fields = b.Add(fields, sa);

    const ir::TensorId norm2_f = layer_norm(fields, dl.norm2_weight, dl.norm2_bias);
    const ir::TensorId ca = mha(norm2_f, num_questions, memory, seq_len,
                                dl.multihead_attn_in_proj_weight, dl.multihead_attn_in_proj_bias,
                                dl.multihead_attn_out_proj_weight, dl.multihead_attn_out_proj_bias);
    fields = b.Add(fields, ca);

    const ir::TensorId norm3_f = layer_norm(fields, dl.norm3_weight, dl.norm3_bias);
    const ir::TensorId ff_h =
        b.Unary(linear_bias(norm3_f, dl.linear1_weight, dl.linear1_bias), ir::UnaryFn::kGeluErf);
    const ir::TensorId ff_out = linear_bias(ff_h, dl.linear2_weight, dl.linear2_bias);
    fields = b.Add(fields, ff_out);
  }

  // 9. Field norm on final fields -> [W, num_questions]
  const ir::TensorId final_fields = layer_norm(fields, field_norm_weight, field_norm_bias);

  // 10. Scoring
  const float max_log_scale = std::log(100.0f);
  const ir::TensorId prior_scale =
      b.Unary(b.Clamp(prior_logit_scale, -1e9f, max_log_scale), ir::UnaryFn::kExp);
  const ir::TensorId joint_scale =
      b.Unary(b.Clamp(joint_logit_scale, -1e9f, max_log_scale), ir::UnaryFn::kExp);
  const ir::TensorId gate_sigmoid = b.Unary(residual_gate, ir::UnaryFn::kSigmoid);

  const ir::TensorId q_plus_g = b.Add(question_vectors, global_vector);
  const ir::TensorId anchors = b.L2Norm(q_plus_g, 1e-12f);
  const ir::TensorId all_lex_norm = b.L2Norm(all_opt_lex, 1e-12f);
  const ir::TensorId all_opt_norm =
      layer_norm(routed_options, option_norm_weight, option_norm_bias);

  std::vector<ClefQuestionOutputTensorIds> question_outputs(num_questions);
  std::uint64_t routed_opt_idx = 0;

  for (std::size_t q = 0; q < num_questions; ++q) {
    const std::uint64_t num_opts = record.questions[q].option_spans.size();
    const ir::TensorId anchor_q = view_rows(anchors, H, q, 1);
    const ir::TensorId lex_norm_q = view_rows(all_lex_norm, H, routed_opt_idx, num_opts);
    const ir::TensorId prior_dots_q = b.MatMul(lex_norm_q, anchor_q);
    const ir::TensorId prior_q = b.Mul(prior_dots_q, prior_scale);

    const ir::TensorId field_q = view_rows(final_fields, W, q, 1);
    const ir::TensorId opt_norm_q = view_rows(all_opt_norm, W, routed_opt_idx, num_opts);

    const ir::TensorId field_l2_q = b.L2Norm(field_q, 1e-8f);
    const ir::TensorId opt_l2_q = b.L2Norm(opt_norm_q, 1e-8f);
    const ir::TensorId cos_sim_q = b.MatMul(opt_l2_q, field_l2_q);

    const ir::TensorId expanded_field_q =
        num_opts > 1 ? b.Repeat(field_q, ir::ShapeOf({W, num_opts})) : field_q;
    const ir::TensorId prod_q = b.Mul(expanded_field_q, opt_norm_q);
    const ir::TensorId diff_abs_q = b.Unary(b.Sub(expanded_field_q, opt_norm_q), ir::UnaryFn::kAbs);
    const ir::TensorId feat_01 = b.Concat(expanded_field_q, opt_norm_q, 0);
    const ir::TensorId feat_23 = b.Concat(prod_q, diff_abs_q, 0);
    const ir::TensorId features_q = b.Concat(feat_01, feat_23, 0);

    const ir::TensorId res_h_q =
        b.Unary(linear_bias(features_q, residual_scorer_0_weight, residual_scorer_0_bias),
                ir::UnaryFn::kGeluErf);
    const ir::TensorId res_out_q =
        linear_bias(res_h_q, residual_scorer_3_weight, residual_scorer_3_bias);
    const ir::TensorId residual_q = b.Reshape(res_out_q, ir::ShapeOf({num_opts, 1}));

    const ir::TensorId joint_q = b.Add(b.Mul(cos_sim_q, joint_scale), residual_q);
    const ir::TensorId logits_q = b.Add(prior_q, b.Mul(joint_q, gate_sigmoid));
    const ir::TensorId probs_q = b.SoftMax(logits_q, {}, {}, {});

    b.Output(logits_q);
    b.Output(probs_q);
    question_outputs[q] = {.logits = logits_q, .probabilities = probs_q};
    routed_opt_idx += num_opts;
  }

  auto graph_res = std::move(b).Finish();
  if (!graph_res) {
    return std::unexpected(
        std::format("BuildClefJointHeadGraph failed at node {}: {} ({})", graph_res.error().node,
                    ir::GraphErrorName(graph_res.error().error), graph_res.error().detail));
  }
  return ClefJointHeadGraphPlan{
      .graph = std::move(*graph_res),
      .hidden_states = hidden_states,
      .input_ids = input_ids,
      .question_type_ids = question_type_ids,
      .output_embedding_table = output_embedding_table,
      .hidden_norm_weight = hidden_norm_weight,
      .hidden_norm_bias = hidden_norm_bias,
      .memory_projection_weight = memory_projection_weight,
      .question_projection_weight = question_projection_weight,
      .option_question_projection_weight = option_question_projection_weight,
      .global_projection_weight = global_projection_weight,
      .option_context_projection_weight = option_context_projection_weight,
      .option_lexical_projection_weight = option_lexical_projection_weight,
      .type_embedding_weight = type_embedding_weight,
      .evidence_layers = std::move(evidence_layers),
      .option_summary_norm_weight = option_summary_norm_weight,
      .option_summary_norm_bias = option_summary_norm_bias,
      .layers = std::move(layers),
      .field_norm_weight = field_norm_weight,
      .field_norm_bias = field_norm_bias,
      .option_norm_weight = option_norm_weight,
      .option_norm_bias = option_norm_bias,
      .residual_scorer_0_weight = residual_scorer_0_weight,
      .residual_scorer_0_bias = residual_scorer_0_bias,
      .residual_scorer_3_weight = residual_scorer_3_weight,
      .residual_scorer_3_bias = residual_scorer_3_bias,
      .prior_logit_scale = prior_logit_scale,
      .joint_logit_scale = joint_logit_scale,
      .residual_gate = residual_gate,
      .question_outputs = std::move(question_outputs),
  };
}

std::expected<ClefRecordDecision, std::string> ExecuteClefJointHeadGraph(
    const ClefJointHeadWeights& weights, const ClefHeadConfig& config,
    std::span<const float> hidden_states, std::uint32_t seq_len,
    std::span<const std::int32_t> input_ids, const ClefEncodedRecord& record,
    std::span<const float> output_embedding_table, std::size_t vocab_size) {
  if (seq_len == 0) {
    return std::unexpected("empty sequence length for Clef evaluation");
  }
  if (hidden_states.size() != static_cast<std::size_t>(seq_len) * config.hidden_size) {
    return std::unexpected("hidden_states size does not match seq_len * hidden_size");
  }
  if (input_ids.size() != seq_len) {
    return std::unexpected("input_ids size does not match seq_len");
  }
  if (record.questions.empty()) {
    return std::unexpected("record has no questions to evaluate");
  }
  if (output_embedding_table.size() < vocab_size * config.hidden_size) {
    return std::unexpected("output_embedding_table size smaller than vocab_size * hidden_size");
  }
  for (std::size_t q = 0; q < record.questions.size(); ++q) {
    const auto& question = record.questions[q];
    auto [q_start, q_end] = question.question_span;
    if (q_start >= q_end || q_end > seq_len) {
      return std::unexpected(
          std::format("invalid question_span [{}, {}) for seq_len {}", q_start, q_end, seq_len));
    }
    for (auto [opt_start, opt_end] : question.option_spans) {
      if (opt_start >= opt_end || opt_end > seq_len) {
        return std::unexpected(std::format("invalid option_span [{}, {}) for seq_len {}", opt_start,
                                           opt_end, seq_len));
      }
      for (std::uint32_t t = opt_start; t < opt_end; ++t) {
        const auto tok_id = input_ids[t];
        if (tok_id < 0 || static_cast<std::size_t>(tok_id) >= vocab_size) {
          return std::unexpected(
              std::format("token_id {} out of vocab bounds {}", tok_id, vocab_size));
        }
      }
    }
  }

  auto plan_res = BuildClefJointHeadGraph(config, seq_len, record, vocab_size);
  if (!plan_res) {
    return std::unexpected(plan_res.error());
  }
  const auto& plan = *plan_res;
  if (auto verify_res = ir::Verify(plan.graph); !verify_res) {
    return std::unexpected(std::format(
        "Clef IR graph verification failed at node {}: {} ({})", verify_res.error().node,
        ir::GraphErrorName(verify_res.error().error), verify_res.error().detail));
  }

  auto exec_res = kernels::reference::Executor::Create(plan.graph);
  if (!exec_res) {
    return std::unexpected(exec_res.error().detail);
  }
  auto& exec = *exec_res;
  const auto bind = [&](ir::TensorId id, std::span<const float> vals) {
    return exec.BindValues(id, vals);
  };

  std::vector<std::int64_t> input_ids_i64(input_ids.begin(), input_ids.end());
  std::vector<std::int64_t> q_type_ids(record.questions.size());
  for (std::size_t q = 0; q < record.questions.size(); ++q) {
    q_type_ids[q] = static_cast<std::int64_t>(record.questions[q].type);
  }

  const std::span<const float> embed_span =
      output_embedding_table.subspan(0, vocab_size * config.hidden_size);

  if (auto r = bind(plan.hidden_states, hidden_states); !r)
    return std::unexpected(r.error().detail);
  if (auto r = exec.BindInts(plan.input_ids, input_ids_i64); !r)
    return std::unexpected(r.error().detail);
  if (auto r = exec.BindInts(plan.question_type_ids, q_type_ids); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.output_embedding_table, embed_span); !r)
    return std::unexpected(r.error().detail);

  if (auto r = bind(plan.hidden_norm_weight, weights.hidden_norm_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.hidden_norm_bias, weights.hidden_norm_bias); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.memory_projection_weight, weights.memory_projection_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.question_projection_weight, weights.question_projection_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r =
          bind(plan.option_question_projection_weight, weights.option_question_projection_weight);
      !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.global_projection_weight, weights.global_projection_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r =
          bind(plan.option_context_projection_weight, weights.option_context_projection_weight);
      !r)
    return std::unexpected(r.error().detail);
  if (auto r =
          bind(plan.option_lexical_projection_weight, weights.option_lexical_projection_weight);
      !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.type_embedding_weight, weights.type_embedding_weight); !r)
    return std::unexpected(r.error().detail);

  if (weights.evidence_layers.size() != plan.evidence_layers.size() ||
      weights.layers.size() != plan.layers.size()) {
    return std::unexpected("Clef weight layer counts do not match ClefHeadConfig");
  }

  for (std::size_t l = 0; l < plan.evidence_layers.size(); ++l) {
    const auto& el_ids = plan.evidence_layers[l];
    const auto& el_w = weights.evidence_layers[l];
    if (auto r = bind(el_ids.query_norm_weight, el_w.query_norm_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.query_norm_bias, el_w.query_norm_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.memory_norm_weight, el_w.memory_norm_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.memory_norm_bias, el_w.memory_norm_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.attention_in_proj_weight, el_w.attention_in_proj_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.attention_in_proj_bias, el_w.attention_in_proj_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.attention_out_proj_weight, el_w.attention_out_proj_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.attention_out_proj_bias, el_w.attention_out_proj_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.feedforward_norm_weight, el_w.feedforward_norm_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.feedforward_norm_bias, el_w.feedforward_norm_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.feedforward_0_weight, el_w.feedforward_0_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.feedforward_0_bias, el_w.feedforward_0_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.feedforward_3_weight, el_w.feedforward_3_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(el_ids.feedforward_3_bias, el_w.feedforward_3_bias); !r)
      return std::unexpected(r.error().detail);
  }

  if (auto r = bind(plan.option_summary_norm_weight, weights.option_summary_norm_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.option_summary_norm_bias, weights.option_summary_norm_bias); !r)
    return std::unexpected(r.error().detail);

  for (std::size_t l = 0; l < plan.layers.size(); ++l) {
    const auto& dl_ids = plan.layers[l];
    const auto& dl_w = weights.layers[l];
    if (auto r = bind(dl_ids.norm1_weight, dl_w.norm1_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.norm1_bias, dl_w.norm1_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.self_attn_in_proj_weight, dl_w.self_attn_in_proj_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.self_attn_in_proj_bias, dl_w.self_attn_in_proj_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.self_attn_out_proj_weight, dl_w.self_attn_out_proj_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.self_attn_out_proj_bias, dl_w.self_attn_out_proj_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.norm2_weight, dl_w.norm2_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.norm2_bias, dl_w.norm2_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.multihead_attn_in_proj_weight, dl_w.multihead_attn_in_proj_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.multihead_attn_in_proj_bias, dl_w.multihead_attn_in_proj_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.multihead_attn_out_proj_weight, dl_w.multihead_attn_out_proj_weight);
        !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.multihead_attn_out_proj_bias, dl_w.multihead_attn_out_proj_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.norm3_weight, dl_w.norm3_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.norm3_bias, dl_w.norm3_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.linear1_weight, dl_w.linear1_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.linear1_bias, dl_w.linear1_bias); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.linear2_weight, dl_w.linear2_weight); !r)
      return std::unexpected(r.error().detail);
    if (auto r = bind(dl_ids.linear2_bias, dl_w.linear2_bias); !r)
      return std::unexpected(r.error().detail);
  }

  if (auto r = bind(plan.field_norm_weight, weights.field_norm_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.field_norm_bias, weights.field_norm_bias); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.option_norm_weight, weights.option_norm_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.option_norm_bias, weights.option_norm_bias); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.residual_scorer_0_weight, weights.residual_scorer_0_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.residual_scorer_0_bias, weights.residual_scorer_0_bias); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.residual_scorer_3_weight, weights.residual_scorer_3_weight); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.residual_scorer_3_bias, weights.residual_scorer_3_bias); !r)
    return std::unexpected(r.error().detail);

  const float prior_scale_arr[1] = {weights.prior_logit_scale};
  const float joint_scale_arr[1] = {weights.joint_logit_scale};
  const float res_gate_arr[1] = {weights.residual_gate};
  if (auto r = bind(plan.prior_logit_scale, prior_scale_arr); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.joint_logit_scale, joint_scale_arr); !r)
    return std::unexpected(r.error().detail);
  if (auto r = bind(plan.residual_gate, res_gate_arr); !r) return std::unexpected(r.error().detail);

  if (auto r = exec.Run(); !r) {
    return std::unexpected(r.error().detail);
  }

  ClefRecordDecision decision;
  decision.record_id = record.record_id;
  decision.questions.reserve(record.questions.size());
  for (std::size_t q = 0; q < record.questions.size(); ++q) {
    auto logits = exec.Values(plan.question_outputs[q].logits);
    if (!logits) return std::unexpected(logits.error().detail);
    auto probs = exec.Values(plan.question_outputs[q].probabilities);
    if (!probs) return std::unexpected(probs.error().detail);
    decision.questions.push_back(ClefQuestionDecision{
        .question_id = record.questions[q].question_id,
        .option_ids = record.questions[q].option_ids,
        .logits = std::move(*logits),
        .probabilities = std::move(*probs),
    });
  }
  return decision;
}

std::expected<std::vector<ClefRecordDecision>, std::string> ExecuteClefJointHeadGraphBatch(
    const ClefJointHeadWeights& weights, const ClefHeadConfig& config,
    std::span<const ClefBatchItem> batch, std::span<const float> output_embedding_table,
    std::size_t vocab_size) {
  std::vector<ClefRecordDecision> results;
  results.reserve(batch.size());
  for (std::size_t i = 0; i < batch.size(); ++i) {
    const auto& item = batch[i];
    if (item.record == nullptr) {
      return std::unexpected(std::format("batch item {} has null record", i));
    }
    auto res =
        ExecuteClefJointHeadGraph(weights, config, item.hidden_states, item.seq_len, item.input_ids,
                                  *item.record, output_embedding_table, vocab_size);
    if (!res) {
      return std::unexpected(std::format("batch item {} evaluation failed: {}", i, res.error()));
    }
    results.push_back(std::move(*res));
  }
  return results;
}

}  // namespace llmp::model
