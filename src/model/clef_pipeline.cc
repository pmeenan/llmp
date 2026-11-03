// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/clef_pipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"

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

float Bf16ToF32(std::uint16_t u) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(u) << 16U;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

float F16ToF32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
  const std::uint32_t exponent = (bits >> 10U) & 0x1FU;
  const std::uint32_t fraction = bits & 0x03FFU;
  std::uint32_t encoded = sign;
  if (exponent == 31) {
    encoded |= 0x7F800000U;
    if (fraction != 0) {
      encoded |= (fraction << 13U) | (1U << 22U);
    }
  } else if (exponent != 0) {
    encoded |= ((exponent + 112U) << 23U) | (fraction << 13U);
  } else if (fraction != 0) {
    const auto high = static_cast<unsigned>(31 - std::countl_zero(fraction));
    encoded |= (static_cast<std::uint32_t>(high + 103U) << 23U) |
               ((fraction ^ (1U << high)) << (23U - high));
  }
  float f = 0.0f;
  std::memcpy(&f, &encoded, sizeof(float));
  return f;
}

inline float Gelu(float x) noexcept {
  return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
}

void LayerNorm(std::span<const float> in, std::span<const float> weight,
               std::span<const float> bias, std::span<float> out, float eps = 1e-5f) {
  const std::size_t size = in.size();
  float sum = 0.0f;
  for (std::size_t i = 0; i < size; ++i) {
    sum += in[i];
  }
  const float mean = sum / static_cast<float>(size);
  float var_sum = 0.0f;
  for (std::size_t i = 0; i < size; ++i) {
    const float diff = in[i] - mean;
    var_sum += diff * diff;
  }
  const float inv_std = 1.0f / std::sqrt((var_sum / static_cast<float>(size)) + eps);
  for (std::size_t i = 0; i < size; ++i) {
    out[i] = (in[i] - mean) * inv_std * weight[i] + bias[i];
  }
}

void LinearNoBias(std::span<const float> in, std::span<const float> weight, std::span<float> out,
                  std::size_t in_features, std::size_t out_features) {
  for (std::size_t o = 0; o < out_features; ++o) {
    const float* w_row = weight.data() + o * in_features;
    float sum = 0.0f;
    for (std::size_t i = 0; i < in_features; ++i) {
      sum += w_row[i] * in[i];
    }
    out[o] = sum;
  }
}

void LinearWithBias(std::span<const float> in, std::span<const float> weight,
                    std::span<const float> bias, std::span<float> out, std::size_t in_features,
                    std::size_t out_features) {
  for (std::size_t o = 0; o < out_features; ++o) {
    const float* w_row = weight.data() + o * in_features;
    float sum = bias[o];
    for (std::size_t i = 0; i < in_features; ++i) {
      sum += w_row[i] * in[i];
    }
    out[o] = sum;
  }
}

void MultiheadCrossAttention(std::span<const float> query,  // [num_q * width]
                             std::size_t num_q,
                             std::span<const float> key,    // [num_k * width]
                             std::span<const float> value,  // [num_k * width]
                             std::size_t num_k, std::uint32_t width, std::uint32_t heads,
                             std::span<const float> in_proj_weight,   // [3 * width, width]
                             std::span<const float> in_proj_bias,     // [3 * width]
                             std::span<const float> out_proj_weight,  // [width, width]
                             std::span<const float> out_proj_bias,    // [width]
                             std::span<float> out) {                  // [num_q * width]
  const std::size_t head_dim = width / heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::vector<float> proj_q(num_q * width);
  for (std::size_t q = 0; q < num_q; ++q) {
    LinearWithBias(query.subspan(q * width, width), in_proj_weight.subspan(0, width * width),
                   in_proj_bias.subspan(0, width),
                   std::span<float>(proj_q).subspan(q * width, width), width, width);
  }

  std::vector<float> proj_k(num_k * width);
  for (std::size_t k = 0; k < num_k; ++k) {
    LinearWithBias(key.subspan(k * width, width),
                   in_proj_weight.subspan(width * width, width * width),
                   in_proj_bias.subspan(width, width),
                   std::span<float>(proj_k).subspan(k * width, width), width, width);
  }

  std::vector<float> proj_v(num_k * width);
  for (std::size_t k = 0; k < num_k; ++k) {
    LinearWithBias(value.subspan(k * width, width),
                   in_proj_weight.subspan(2 * width * width, width * width),
                   in_proj_bias.subspan(2 * width, width),
                   std::span<float>(proj_v).subspan(k * width, width), width, width);
  }

  std::vector<float> context(num_q * width, 0.0f);
  std::vector<float> scores(num_k);

  for (std::size_t h = 0; h < heads; ++h) {
    const std::size_t h_offset = h * head_dim;
    for (std::size_t q = 0; q < num_q; ++q) {
      const float* q_ptr = proj_q.data() + q * width + h_offset;
      float max_score = -1e30f;
      for (std::size_t k = 0; k < num_k; ++k) {
        const float* k_ptr = proj_k.data() + k * width + h_offset;
        float dot = 0.0f;
        for (std::size_t d = 0; d < head_dim; ++d) {
          dot += q_ptr[d] * k_ptr[d];
        }
        scores[k] = dot * scale;
        if (scores[k] > max_score) {
          max_score = scores[k];
        }
      }

      float exp_sum = 0.0f;
      for (std::size_t k = 0; k < num_k; ++k) {
        scores[k] = std::exp(scores[k] - max_score);
        exp_sum += scores[k];
      }
      const float inv_exp_sum = 1.0f / (exp_sum > 0.0f ? exp_sum : 1.0f);
      for (std::size_t k = 0; k < num_k; ++k) {
        scores[k] *= inv_exp_sum;
      }

      float* c_ptr = context.data() + q * width + h_offset;
      for (std::size_t d = 0; d < head_dim; ++d) {
        float val = 0.0f;
        for (std::size_t k = 0; k < num_k; ++k) {
          val += scores[k] * proj_v[k * width + h_offset + d];
        }
        c_ptr[d] = val;
      }
    }
  }

  for (std::size_t q = 0; q < num_q; ++q) {
    LinearWithBias(std::span<const float>(context).subspan(q * width, width), out_proj_weight,
                   out_proj_bias, out.subspan(q * width, width), width, width);
  }
}

void NormalizeL2(std::span<const float> in, std::span<float> out, float eps = 1e-12f) {
  float sum_sq = 0.0f;
  for (float v : in) {
    sum_sq += v * v;
  }
  const float inv_norm = 1.0f / std::max(std::sqrt(sum_sq), eps);
  for (std::size_t i = 0; i < in.size(); ++i) {
    out[i] = in[i] * inv_norm;
  }
}

float CosineSimilarity(std::span<const float> a, std::span<const float> b, float eps = 1e-8f) {
  float dot = 0.0f;
  float a_sq = 0.0f;
  float b_sq = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += a[i] * b[i];
    a_sq += a[i] * a[i];
    b_sq += b[i] * b[i];
  }
  const float denom = std::sqrt(a_sq) * std::sqrt(b_sq);
  return dot / std::max(denom, eps);
}

std::vector<float> Softmax(std::span<const float> in) {
  std::vector<float> out(in.size());
  if (in.empty()) return out;
  float max_val = in[0];
  for (float v : in) {
    if (v > max_val) max_val = v;
  }
  float sum = 0.0f;
  for (std::size_t i = 0; i < in.size(); ++i) {
    out[i] = std::exp(in[i] - max_val);
    sum += out[i];
  }
  const float inv_sum = 1.0f / (sum > 0.0f ? sum : 1.0f);
  for (std::size_t i = 0; i < in.size(); ++i) {
    out[i] *= inv_sum;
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

std::expected<ClefHeadConfig, std::string> ParseClefHeadConfig(std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) {
    return std::unexpected("invalid JSON in joint_head_config.json");
  }
  const auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("root of joint_head_config.json is not an object");
  }

  ClefHeadConfig cfg;
  auto hs = root.find("hidden_size");
  if (!hs || !hs->is_number() || !hs->int64() || *hs->int64() <= 0 || *hs->int64() > 65536) {
    return std::unexpected("missing or invalid hidden_size in joint_head_config.json");
  }
  cfg.hidden_size = static_cast<std::uint32_t>(*hs->int64());

  auto w = root.find("width");
  if (!w || !w->is_number() || !w->int64() || *w->int64() <= 0 || *w->int64() > 65536) {
    return std::unexpected("missing or invalid width in joint_head_config.json");
  }
  cfg.width = static_cast<std::uint32_t>(*w->int64());

  auto rl = root.find("routing_layers");
  if (!rl || !rl->is_number() || !rl->int64() || *rl->int64() <= 0 || *rl->int64() > 256) {
    return std::unexpected("missing or invalid routing_layers in joint_head_config.json");
  }
  cfg.routing_layers = static_cast<std::uint32_t>(*rl->int64());

  auto ly = root.find("layers");
  if (!ly || !ly->is_number() || !ly->int64() || *ly->int64() <= 0 || *ly->int64() > 256) {
    return std::unexpected("missing or invalid layers in joint_head_config.json");
  }
  cfg.layers = static_cast<std::uint32_t>(*ly->int64());

  auto h = root.find("heads");
  if (!h || !h->is_number() || !h->int64() || *h->int64() <= 0 || *h->int64() > 1024 ||
      cfg.width % static_cast<std::uint32_t>(*h->int64()) != 0) {
    return std::unexpected("missing or invalid heads in joint_head_config.json");
  }
  cfg.heads = static_cast<std::uint32_t>(*h->int64());

  auto ff = root.find("feedforward");
  if (!ff || !ff->is_number() || !ff->int64() || *ff->int64() <= 0 || *ff->int64() > 262144) {
    return std::unexpected("missing or invalid feedforward in joint_head_config.json");
  }
  cfg.feedforward = static_cast<std::uint32_t>(*ff->int64());

  if (auto dr = root.find("dropout"); dr && dr->is_number() && dr->float64()) {
    cfg.dropout = static_cast<float>(*dr->float64());
  }

  return cfg;
}

namespace {

std::expected<void, std::string> ValidateClefHeadConfig(const ClefHeadConfig& cfg) {
  if (cfg.hidden_size == 0 || cfg.hidden_size > 65536 || cfg.width == 0 || cfg.width > 65536 ||
      cfg.routing_layers == 0 || cfg.routing_layers > 256 || cfg.layers == 0 || cfg.layers > 256 ||
      cfg.heads == 0 || cfg.heads > 1024 || cfg.width % cfg.heads != 0 || cfg.feedforward == 0 ||
      cfg.feedforward > 262144) {
    return std::unexpected("invalid ClefHeadConfig dimensions");
  }
  return {};
}

struct ExpectedTensor {
  std::string name;
  std::vector<std::uint32_t> shape;
};

std::vector<ExpectedTensor> BuildExpectedTensors(const ClefHeadConfig& cfg) {
  std::vector<ExpectedTensor> list;
  list.reserve(10 + 14 * static_cast<std::size_t>(cfg.routing_layers) +
               18 * static_cast<std::size_t>(cfg.layers) + 11);

  list.push_back({"hidden_norm.weight", {cfg.hidden_size}});
  list.push_back({"hidden_norm.bias", {cfg.hidden_size}});
  list.push_back({"memory_projection.weight", {cfg.width, cfg.hidden_size}});
  list.push_back({"question_projection.weight", {cfg.width, cfg.hidden_size}});
  list.push_back({"option_question_projection.weight", {cfg.width, cfg.hidden_size}});
  list.push_back({"global_projection.weight", {cfg.width, cfg.hidden_size}});
  list.push_back({"option_context_projection.weight", {cfg.width, cfg.hidden_size}});
  list.push_back({"option_lexical_projection.weight", {cfg.width, cfg.hidden_size}});
  list.push_back({"type_embedding.weight", {3, cfg.width}});

  for (std::uint32_t l = 0; l < cfg.routing_layers; ++l) {
    const std::string p = std::format("evidence_layers.{}.", l);
    list.push_back({p + "query_norm.weight", {cfg.width}});
    list.push_back({p + "query_norm.bias", {cfg.width}});
    list.push_back({p + "memory_norm.weight", {cfg.width}});
    list.push_back({p + "memory_norm.bias", {cfg.width}});
    list.push_back({p + "attention.in_proj_weight", {3 * cfg.width, cfg.width}});
    list.push_back({p + "attention.in_proj_bias", {3 * cfg.width}});
    list.push_back({p + "attention.out_proj.weight", {cfg.width, cfg.width}});
    list.push_back({p + "attention.out_proj.bias", {cfg.width}});
    list.push_back({p + "feedforward_norm.weight", {cfg.width}});
    list.push_back({p + "feedforward_norm.bias", {cfg.width}});
    list.push_back({p + "feedforward.0.weight", {cfg.feedforward, cfg.width}});
    list.push_back({p + "feedforward.0.bias", {cfg.feedforward}});
    list.push_back({p + "feedforward.3.weight", {cfg.width, cfg.feedforward}});
    list.push_back({p + "feedforward.3.bias", {cfg.width}});
  }

  list.push_back({"option_summary_norm.weight", {cfg.width}});
  list.push_back({"option_summary_norm.bias", {cfg.width}});

  for (std::uint32_t l = 0; l < cfg.layers; ++l) {
    const std::string p = std::format("layers.{}.", l);
    list.push_back({p + "norm1.weight", {cfg.width}});
    list.push_back({p + "norm1.bias", {cfg.width}});
    list.push_back({p + "self_attn.in_proj_weight", {3 * cfg.width, cfg.width}});
    list.push_back({p + "self_attn.in_proj_bias", {3 * cfg.width}});
    list.push_back({p + "self_attn.out_proj.weight", {cfg.width, cfg.width}});
    list.push_back({p + "self_attn.out_proj.bias", {cfg.width}});
    list.push_back({p + "norm2.weight", {cfg.width}});
    list.push_back({p + "norm2.bias", {cfg.width}});
    list.push_back({p + "multihead_attn.in_proj_weight", {3 * cfg.width, cfg.width}});
    list.push_back({p + "multihead_attn.in_proj_bias", {3 * cfg.width}});
    list.push_back({p + "multihead_attn.out_proj.weight", {cfg.width, cfg.width}});
    list.push_back({p + "multihead_attn.out_proj.bias", {cfg.width}});
    list.push_back({p + "norm3.weight", {cfg.width}});
    list.push_back({p + "norm3.bias", {cfg.width}});
    list.push_back({p + "linear1.weight", {cfg.feedforward, cfg.width}});
    list.push_back({p + "linear1.bias", {cfg.feedforward}});
    list.push_back({p + "linear2.weight", {cfg.width, cfg.feedforward}});
    list.push_back({p + "linear2.bias", {cfg.width}});
  }

  list.push_back({"field_norm.weight", {cfg.width}});
  list.push_back({"field_norm.bias", {cfg.width}});
  list.push_back({"option_norm.weight", {cfg.width}});
  list.push_back({"option_norm.bias", {cfg.width}});
  list.push_back({"residual_scorer.0.weight", {cfg.width, 4 * cfg.width}});
  list.push_back({"residual_scorer.0.bias", {cfg.width}});
  list.push_back({"residual_scorer.3.weight", {1, cfg.width}});
  list.push_back({"residual_scorer.3.bias", {1}});
  list.push_back({"prior_logit_scale", {}});
  list.push_back({"joint_logit_scale", {}});
  list.push_back({"residual_gate", {}});

  return list;
}

std::expected<void, std::string> ValidateClefSafetensorsHeader(
    const base::SafetensorsFileHeader& parsed, const ClefHeadConfig& cfg) {
  if (auto ok = ValidateClefHeadConfig(cfg); !ok) {
    return std::unexpected(ok.error());
  }

  const auto expected = BuildExpectedTensors(cfg);
  if (parsed.tensors.size() != expected.size()) {
    return std::unexpected(std::format("expected {} tensors in joint_head.safetensors, found {}",
                                       expected.size(), parsed.tensors.size()));
  }

  for (const auto& exp : expected) {
    const auto* th = parsed.FindTensor(exp.name);
    if (!th) {
      return std::unexpected(std::format("missing tensor '{}' in safetensors header", exp.name));
    }

    if (th->dtype != "BF16" && th->dtype != "F16" && th->dtype != "F32") {
      return std::unexpected(
          std::format("unsupported dtype '{}' for tensor '{}'", th->dtype, exp.name));
    }

    if (th->shape.size() != exp.shape.size()) {
      return std::unexpected(std::format("rank mismatch for tensor '{}': expected {}, found {}",
                                         exp.name, exp.shape.size(), th->shape.size()));
    }

    for (std::size_t d = 0; d < exp.shape.size(); ++d) {
      if (th->shape[d] != exp.shape[d]) {
        return std::unexpected(
            std::format("dimension mismatch for tensor '{}' at axis {}: expected {}, found {}",
                        exp.name, d, exp.shape[d], th->shape[d]));
      }
    }
  }

  return {};
}

}  // namespace

std::expected<void, std::string> InspectClefJointHeadSafetensors(std::string_view path,
                                                                 const ClefHeadConfig& cfg) {
  auto parsed = base::ReadSafetensorsFileHeader(path);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  return ValidateClefSafetensorsHeader(*parsed, cfg);
}

std::expected<ClefJointHeadWeights, std::string> LoadClefJointHeadSafetensors(
    std::string_view path, const ClefHeadConfig& cfg) {
  auto parsed = base::ReadSafetensorsFileHeader(path);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  if (auto ok = ValidateClefSafetensorsHeader(*parsed, cfg); !ok) {
    return std::unexpected(ok.error());
  }

  std::ifstream file(std::string(path), std::ios::binary);
  if (!file.is_open()) {
    return std::unexpected(std::format("failed to open safetensors file: {}", path));
  }

  const std::uint64_t data_base = parsed->data_base;
  const std::uint64_t file_size = parsed->file_size;

  auto load_tensor = [&](std::string_view name, std::vector<float>& target,
                         std::size_t expected_elements) -> std::expected<void, std::string> {
    const auto* th = parsed->FindTensor(name);
    if (!th) {
      return std::unexpected(std::format("missing tensor '{}' in safetensors", name));
    }
    const std::string_view dtype = th->dtype;
    std::uint64_t elem_bytes = 0;
    if (dtype == "BF16" || dtype == "F16") {
      elem_bytes = 2;
    } else if (dtype == "F32") {
      elem_bytes = 4;
    } else {
      return std::unexpected(std::format("unsupported dtype '{}' for tensor '{}'", dtype, name));
    }

    std::uint64_t expected_bytes = 0;
    if (__builtin_mul_overflow(static_cast<std::uint64_t>(expected_elements), elem_bytes,
                               &expected_bytes)) {
      return std::unexpected(std::format("byte size overflow for tensor '{}'", name));
    }

    const std::uint64_t begin_u = th->data_begin;
    const std::uint64_t end_u = th->data_end;
    if (end_u < begin_u || end_u - begin_u != expected_bytes) {
      return std::unexpected(std::format("byte length mismatch for {} tensor '{}'", dtype, name));
    }
    if (data_base > file_size || end_u > file_size - data_base) {
      return std::unexpected(std::format("tensor '{}' offsets exceed safetensors file size", name));
    }

    const std::uint64_t file_offset = data_base + begin_u;
    file.seekg(static_cast<std::streamoff>(file_offset));
    if (!file.good()) {
      return std::unexpected(
          std::format("failed to seek to tensor '{}' at offset {}", name, file_offset));
    }

    std::vector<std::uint8_t> raw(static_cast<std::size_t>(expected_bytes));
    file.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(expected_bytes));
    if (static_cast<std::uint64_t>(file.gcount()) != expected_bytes) {
      return std::unexpected(
          std::format("failed to read {} bytes for tensor '{}'", expected_bytes, name));
    }

    target.resize(expected_elements);
    if (dtype == "BF16") {
      const auto* u16 = reinterpret_cast<const std::uint16_t*>(raw.data());
      for (std::size_t i = 0; i < expected_elements; ++i) {
        target[i] = Bf16ToF32(u16[i]);
      }
    } else if (dtype == "F16") {
      const auto* u16 = reinterpret_cast<const std::uint16_t*>(raw.data());
      for (std::size_t i = 0; i < expected_elements; ++i) {
        target[i] = F16ToF32(u16[i]);
      }
    } else {
      std::memcpy(target.data(), raw.data(), static_cast<std::size_t>(expected_bytes));
    }

    return {};
  };

  ClefJointHeadWeights weights;

  if (auto r = load_tensor("hidden_norm.weight", weights.hidden_norm_weight, cfg.hidden_size); !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("hidden_norm.bias", weights.hidden_norm_bias, cfg.hidden_size); !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("memory_projection.weight", weights.memory_projection_weight,
                           cfg.width * cfg.hidden_size);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("question_projection.weight", weights.question_projection_weight,
                           cfg.width * cfg.hidden_size);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("option_question_projection.weight",
                           weights.option_question_projection_weight, cfg.width * cfg.hidden_size);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("global_projection.weight", weights.global_projection_weight,
                           cfg.width * cfg.hidden_size);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("option_context_projection.weight",
                           weights.option_context_projection_weight, cfg.width * cfg.hidden_size);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("option_lexical_projection.weight",
                           weights.option_lexical_projection_weight, cfg.width * cfg.hidden_size);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("type_embedding.weight", weights.type_embedding_weight, 3 * cfg.width);
      !r)
    return std::unexpected(r.error());

  weights.evidence_layers.resize(cfg.routing_layers);
  for (std::uint32_t l = 0; l < cfg.routing_layers; ++l) {
    const std::string p = std::format("evidence_layers.{}.", l);
    auto& el = weights.evidence_layers[l];
    if (auto r = load_tensor(p + "query_norm.weight", el.query_norm_weight, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "query_norm.bias", el.query_norm_bias, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "memory_norm.weight", el.memory_norm_weight, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "memory_norm.bias", el.memory_norm_bias, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "attention.in_proj_weight", el.attention_in_proj_weight,
                             3 * cfg.width * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r =
            load_tensor(p + "attention.in_proj_bias", el.attention_in_proj_bias, 3 * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "attention.out_proj.weight", el.attention_out_proj_weight,
                             cfg.width * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "attention.out_proj.bias", el.attention_out_proj_bias, cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "feedforward_norm.weight", el.feedforward_norm_weight, cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "feedforward_norm.bias", el.feedforward_norm_bias, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "feedforward.0.weight", el.feedforward_0_weight,
                             cfg.feedforward * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "feedforward.0.bias", el.feedforward_0_bias, cfg.feedforward); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "feedforward.3.weight", el.feedforward_3_weight,
                             cfg.width * cfg.feedforward);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "feedforward.3.bias", el.feedforward_3_bias, cfg.width); !r)
      return std::unexpected(r.error());
  }

  if (auto r =
          load_tensor("option_summary_norm.weight", weights.option_summary_norm_weight, cfg.width);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("option_summary_norm.bias", weights.option_summary_norm_bias, cfg.width);
      !r)
    return std::unexpected(r.error());

  weights.layers.resize(cfg.layers);
  for (std::uint32_t l = 0; l < cfg.layers; ++l) {
    const std::string p = std::format("layers.{}.", l);
    auto& dl = weights.layers[l];
    if (auto r = load_tensor(p + "norm1.weight", dl.norm1_weight, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "norm1.bias", dl.norm1_bias, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "self_attn.in_proj_weight", dl.self_attn_in_proj_weight,
                             3 * cfg.width * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r =
            load_tensor(p + "self_attn.in_proj_bias", dl.self_attn_in_proj_bias, 3 * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "self_attn.out_proj.weight", dl.self_attn_out_proj_weight,
                             cfg.width * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "self_attn.out_proj.bias", dl.self_attn_out_proj_bias, cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "norm2.weight", dl.norm2_weight, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "norm2.bias", dl.norm2_bias, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "multihead_attn.in_proj_weight", dl.multihead_attn_in_proj_weight,
                             3 * cfg.width * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "multihead_attn.in_proj_bias", dl.multihead_attn_in_proj_bias,
                             3 * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "multihead_attn.out_proj.weight",
                             dl.multihead_attn_out_proj_weight, cfg.width * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "multihead_attn.out_proj.bias", dl.multihead_attn_out_proj_bias,
                             cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "norm3.weight", dl.norm3_weight, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "norm3.bias", dl.norm3_bias, cfg.width); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "linear1.weight", dl.linear1_weight, cfg.feedforward * cfg.width);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "linear1.bias", dl.linear1_bias, cfg.feedforward); !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "linear2.weight", dl.linear2_weight, cfg.width * cfg.feedforward);
        !r)
      return std::unexpected(r.error());
    if (auto r = load_tensor(p + "linear2.bias", dl.linear2_bias, cfg.width); !r)
      return std::unexpected(r.error());
  }

  if (auto r = load_tensor("field_norm.weight", weights.field_norm_weight, cfg.width); !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("field_norm.bias", weights.field_norm_bias, cfg.width); !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("option_norm.weight", weights.option_norm_weight, cfg.width); !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("option_norm.bias", weights.option_norm_bias, cfg.width); !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("residual_scorer.0.weight", weights.residual_scorer_0_weight,
                           cfg.width * 4 * cfg.width);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("residual_scorer.0.bias", weights.residual_scorer_0_bias, cfg.width); !r)
    return std::unexpected(r.error());
  if (auto r =
          load_tensor("residual_scorer.3.weight", weights.residual_scorer_3_weight, 1 * cfg.width);
      !r)
    return std::unexpected(r.error());
  if (auto r = load_tensor("residual_scorer.3.bias", weights.residual_scorer_3_bias, 1); !r)
    return std::unexpected(r.error());

  std::vector<float> scalar_buf(1);
  if (auto r = load_tensor("prior_logit_scale", scalar_buf, 1); !r)
    return std::unexpected(r.error());
  weights.prior_logit_scale = scalar_buf[0];

  if (auto r = load_tensor("joint_logit_scale", scalar_buf, 1); !r)
    return std::unexpected(r.error());
  weights.joint_logit_scale = scalar_buf[0];

  if (auto r = load_tensor("residual_gate", scalar_buf, 1); !r) return std::unexpected(r.error());
  weights.residual_gate = scalar_buf[0];

  return weights;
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

std::expected<ClefRecordDecision, std::string> EvaluateClefJointHead(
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

  // 1. LayerNorm on sequence hidden states
  std::vector<float> seq_hidden(static_cast<std::size_t>(seq_len) * config.hidden_size);
  for (std::uint32_t t = 0; t < seq_len; ++t) {
    LayerNorm(hidden_states.subspan(t * config.hidden_size, config.hidden_size),
              weights.hidden_norm_weight, weights.hidden_norm_bias,
              std::span<float>(seq_hidden).subspan(t * config.hidden_size, config.hidden_size));
  }

  // 2. Memory projection
  std::vector<float> memory(static_cast<std::size_t>(seq_len) * config.width);
  for (std::uint32_t t = 0; t < seq_len; ++t) {
    LinearNoBias(
        std::span<const float>(seq_hidden).subspan(t * config.hidden_size, config.hidden_size),
        weights.memory_projection_weight,
        std::span<float>(memory).subspan(t * config.width, config.width), config.hidden_size,
        config.width);
  }

  // 3. Global vector (last token)
  std::span<const float> global_vector =
      std::span<const float>(seq_hidden)
          .subspan((seq_len - 1) * config.hidden_size, config.hidden_size);

  const std::size_t num_questions = record.questions.size();

  // 4. Question vectors and Option contexts/lexicals
  std::vector<std::vector<float>> question_vectors(num_questions,
                                                   std::vector<float>(config.hidden_size, 0.0f));
  std::vector<std::vector<std::vector<float>>> option_contexts(num_questions);
  std::vector<std::vector<std::vector<float>>> lexical_options(num_questions);

  for (std::size_t q = 0; q < num_questions; ++q) {
    const auto& question = record.questions[q];
    auto [q_start, q_end] = question.question_span;
    if (q_start >= q_end || q_end > seq_len) {
      return std::unexpected(
          std::format("invalid question_span [{}, {}) for seq_len {}", q_start, q_end, seq_len));
    }
    const float inv_q_len = 1.0f / static_cast<float>(q_end - q_start);
    for (std::size_t d = 0; d < config.hidden_size; ++d) {
      float sum = 0.0f;
      for (std::uint32_t t = q_start; t < q_end; ++t) {
        sum += seq_hidden[t * config.hidden_size + d];
      }
      question_vectors[q][d] = sum * inv_q_len;
    }

    const std::size_t num_opts = question.option_spans.size();
    option_contexts[q].resize(num_opts, std::vector<float>(config.hidden_size, 0.0f));
    lexical_options[q].resize(num_opts, std::vector<float>(config.hidden_size, 0.0f));

    for (std::size_t opt = 0; opt < num_opts; ++opt) {
      auto [opt_start, opt_end] = question.option_spans[opt];
      if (opt_start >= opt_end || opt_end > seq_len) {
        return std::unexpected(std::format("invalid option_span [{}, {}) for seq_len {}", opt_start,
                                           opt_end, seq_len));
      }
      const float inv_opt_len = 1.0f / static_cast<float>(opt_end - opt_start);

      for (std::size_t d = 0; d < config.hidden_size; ++d) {
        float sum = 0.0f;
        for (std::uint32_t t = opt_start; t < opt_end; ++t) {
          sum += seq_hidden[t * config.hidden_size + d];
        }
        option_contexts[q][opt][d] = sum * inv_opt_len;
      }

      for (std::size_t d = 0; d < config.hidden_size; ++d) {
        float sum = 0.0f;
        for (std::uint32_t t = opt_start; t < opt_end; ++t) {
          const auto tok_id = input_ids[t];
          if (tok_id < 0 || static_cast<std::size_t>(tok_id) >= vocab_size) {
            return std::unexpected(
                std::format("token_id {} out of vocab bounds {}", tok_id, vocab_size));
          }
          sum += output_embedding_table[static_cast<std::size_t>(tok_id) * config.hidden_size + d];
        }
        lexical_options[q][opt][d] = sum * inv_opt_len;
      }
    }
  }

  // 5. Option queries
  std::size_t total_options = 0;
  for (std::size_t q = 0; q < num_questions; ++q) {
    total_options += record.questions[q].option_spans.size();
  }
  if (total_options == 0) {
    return std::unexpected("record has no options across all questions");
  }

  std::vector<float> routed_options(total_options * config.width);
  std::size_t current_opt_idx = 0;

  for (std::size_t q = 0; q < num_questions; ++q) {
    std::vector<float> oq(config.width);
    LinearNoBias(question_vectors[q], weights.option_question_projection_weight, oq,
                 config.hidden_size, config.width);

    const std::size_t num_opts = record.questions[q].option_spans.size();
    for (std::size_t opt = 0; opt < num_opts; ++opt) {
      std::vector<float> oc(config.width);
      LinearNoBias(option_contexts[q][opt], weights.option_context_projection_weight, oc,
                   config.hidden_size, config.width);

      std::vector<float> ol(config.width);
      LinearNoBias(lexical_options[q][opt], weights.option_lexical_projection_weight, ol,
                   config.hidden_size, config.width);

      float* opt_row = routed_options.data() + current_opt_idx * config.width;
      for (std::size_t d = 0; d < config.width; ++d) {
        opt_row[d] = oc[d] + ol[d] + oq[d];
      }
      ++current_opt_idx;
    }
  }

  // 6. Evidence routing layers
  for (std::uint32_t l = 0; l < config.routing_layers; ++l) {
    const auto& el = weights.evidence_layers[l];

    std::vector<float> norm_queries(total_options * config.width);
    for (std::size_t opt = 0; opt < total_options; ++opt) {
      LayerNorm(std::span<const float>(routed_options).subspan(opt * config.width, config.width),
                el.query_norm_weight, el.query_norm_bias,
                std::span<float>(norm_queries).subspan(opt * config.width, config.width));
    }

    std::vector<float> norm_mem(static_cast<std::size_t>(seq_len) * config.width);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
      LayerNorm(std::span<const float>(memory).subspan(t * config.width, config.width),
                el.memory_norm_weight, el.memory_norm_bias,
                std::span<float>(norm_mem).subspan(t * config.width, config.width));
    }

    std::vector<float> cross_attn(total_options * config.width);
    MultiheadCrossAttention(norm_queries, total_options, norm_mem, norm_mem, seq_len, config.width,
                            config.heads, el.attention_in_proj_weight, el.attention_in_proj_bias,
                            el.attention_out_proj_weight, el.attention_out_proj_bias, cross_attn);

    for (std::size_t i = 0; i < routed_options.size(); ++i) {
      routed_options[i] += cross_attn[i];
    }

    std::vector<float> norm_ff(total_options * config.width);
    for (std::size_t opt = 0; opt < total_options; ++opt) {
      LayerNorm(std::span<const float>(routed_options).subspan(opt * config.width, config.width),
                el.feedforward_norm_weight, el.feedforward_norm_bias,
                std::span<float>(norm_ff).subspan(opt * config.width, config.width));
    }

    std::vector<float> ff_h(total_options * config.feedforward);
    for (std::size_t opt = 0; opt < total_options; ++opt) {
      LinearWithBias(std::span<const float>(norm_ff).subspan(opt * config.width, config.width),
                     el.feedforward_0_weight, el.feedforward_0_bias,
                     std::span<float>(ff_h).subspan(opt * config.feedforward, config.feedforward),
                     config.width, config.feedforward);
      for (std::size_t d = 0; d < config.feedforward; ++d) {
        ff_h[opt * config.feedforward + d] = Gelu(ff_h[opt * config.feedforward + d]);
      }
    }

    std::vector<float> ff_out(total_options * config.width);
    for (std::size_t opt = 0; opt < total_options; ++opt) {
      LinearWithBias(
          std::span<const float>(ff_h).subspan(opt * config.feedforward, config.feedforward),
          el.feedforward_3_weight, el.feedforward_3_bias,
          std::span<float>(ff_out).subspan(opt * config.width, config.width), config.feedforward,
          config.width);
    }

    for (std::size_t i = 0; i < routed_options.size(); ++i) {
      routed_options[i] += ff_out[i];
    }
  }

  // 7. Base fields and option summaries
  std::vector<std::vector<float>> base_fields(num_questions,
                                              std::vector<float>(config.width, 0.0f));
  for (std::size_t q = 0; q < num_questions; ++q) {
    LinearNoBias(question_vectors[q], weights.question_projection_weight, base_fields[q],
                 config.hidden_size, config.width);
  }

  std::vector<std::vector<float>> option_summaries(num_questions,
                                                   std::vector<float>(config.width, 0.0f));
  std::size_t opt_offset = 0;

  for (std::size_t q = 0; q < num_questions; ++q) {
    const std::size_t num_opts = record.questions[q].option_spans.size();
    const float* opts_ptr = routed_options.data() + opt_offset * config.width;
    const auto& bf = base_fields[q];
    const float scale = 1.0f / std::sqrt(static_cast<float>(config.width));

    std::vector<float> routing_scores(num_opts);
    for (std::size_t opt = 0; opt < num_opts; ++opt) {
      const float* row = opts_ptr + opt * config.width;
      float dot = 0.0f;
      for (std::size_t d = 0; d < config.width; ++d) {
        dot += row[d] * bf[d];
      }
      routing_scores[opt] = dot * scale;
    }

    auto weights_vec = Softmax(routing_scores);
    for (std::size_t opt = 0; opt < num_opts; ++opt) {
      const float* row = opts_ptr + opt * config.width;
      const float w = weights_vec[opt];
      for (std::size_t d = 0; d < config.width; ++d) {
        option_summaries[q][d] += w * row[d];
      }
    }
    opt_offset += num_opts;
  }

  std::vector<float> norm_summaries(num_questions * config.width);
  for (std::size_t q = 0; q < num_questions; ++q) {
    LayerNorm(option_summaries[q], weights.option_summary_norm_weight,
              weights.option_summary_norm_bias,
              std::span<float>(norm_summaries).subspan(q * config.width, config.width));
  }

  std::vector<float> gv_proj(config.width);
  LinearNoBias(global_vector, weights.global_projection_weight, gv_proj, config.hidden_size,
               config.width);

  std::vector<float> fields(num_questions * config.width);
  for (std::size_t q = 0; q < num_questions; ++q) {
    const auto q_type_id = static_cast<std::uint8_t>(record.questions[q].type);
    const float* type_emb = weights.type_embedding_weight.data() + q_type_id * config.width;
    const float* norm_sum = norm_summaries.data() + q * config.width;

    float* f_row = fields.data() + q * config.width;
    for (std::size_t d = 0; d < config.width; ++d) {
      f_row[d] = base_fields[q][d] + norm_sum[d] + gv_proj[d] + type_emb[d];
    }
  }

  // 8. TransformerDecoderLayers (norm_first=True)
  for (std::uint32_t l = 0; l < config.layers; ++l) {
    const auto& dl = weights.layers[l];

    // Sub-block 1: self-attention
    std::vector<float> norm1_f(num_questions * config.width);
    for (std::size_t q = 0; q < num_questions; ++q) {
      LayerNorm(std::span<const float>(fields).subspan(q * config.width, config.width),
                dl.norm1_weight, dl.norm1_bias,
                std::span<float>(norm1_f).subspan(q * config.width, config.width));
    }

    std::vector<float> sa_out(num_questions * config.width);
    MultiheadCrossAttention(norm1_f, num_questions, norm1_f, norm1_f, num_questions, config.width,
                            config.heads, dl.self_attn_in_proj_weight, dl.self_attn_in_proj_bias,
                            dl.self_attn_out_proj_weight, dl.self_attn_out_proj_bias, sa_out);

    for (std::size_t i = 0; i < fields.size(); ++i) {
      fields[i] += sa_out[i];
    }

    // Sub-block 2: cross-attention to memory
    std::vector<float> norm2_f(num_questions * config.width);
    for (std::size_t q = 0; q < num_questions; ++q) {
      LayerNorm(std::span<const float>(fields).subspan(q * config.width, config.width),
                dl.norm2_weight, dl.norm2_bias,
                std::span<float>(norm2_f).subspan(q * config.width, config.width));
    }

    std::vector<float> ca_out(num_questions * config.width);
    MultiheadCrossAttention(norm2_f, num_questions, memory, memory, seq_len, config.width,
                            config.heads, dl.multihead_attn_in_proj_weight,
                            dl.multihead_attn_in_proj_bias, dl.multihead_attn_out_proj_weight,
                            dl.multihead_attn_out_proj_bias, ca_out);

    for (std::size_t i = 0; i < fields.size(); ++i) {
      fields[i] += ca_out[i];
    }

    // Sub-block 3: feedforward
    std::vector<float> norm3_f(num_questions * config.width);
    for (std::size_t q = 0; q < num_questions; ++q) {
      LayerNorm(std::span<const float>(fields).subspan(q * config.width, config.width),
                dl.norm3_weight, dl.norm3_bias,
                std::span<float>(norm3_f).subspan(q * config.width, config.width));
    }

    std::vector<float> ff_h(num_questions * config.feedforward);
    for (std::size_t q = 0; q < num_questions; ++q) {
      LinearWithBias(std::span<const float>(norm3_f).subspan(q * config.width, config.width),
                     dl.linear1_weight, dl.linear1_bias,
                     std::span<float>(ff_h).subspan(q * config.feedforward, config.feedforward),
                     config.width, config.feedforward);
      for (std::size_t d = 0; d < config.feedforward; ++d) {
        ff_h[q * config.feedforward + d] = Gelu(ff_h[q * config.feedforward + d]);
      }
    }

    std::vector<float> ff_out(num_questions * config.width);
    for (std::size_t q = 0; q < num_questions; ++q) {
      LinearWithBias(
          std::span<const float>(ff_h).subspan(q * config.feedforward, config.feedforward),
          dl.linear2_weight, dl.linear2_bias,
          std::span<float>(ff_out).subspan(q * config.width, config.width), config.feedforward,
          config.width);
    }

    for (std::size_t i = 0; i < fields.size(); ++i) {
      fields[i] += ff_out[i];
    }
  }

  // 9. Field norm on final fields
  std::vector<float> final_fields(num_questions * config.width);
  for (std::size_t q = 0; q < num_questions; ++q) {
    LayerNorm(std::span<const float>(fields).subspan(q * config.width, config.width),
              weights.field_norm_weight, weights.field_norm_bias,
              std::span<float>(final_fields).subspan(q * config.width, config.width));
  }

  // 10. Scoring
  const float prior_scale = std::exp(std::min(weights.prior_logit_scale, std::log(100.0f)));
  const float joint_scale = std::exp(std::min(weights.joint_logit_scale, std::log(100.0f)));
  const float residual_gate_sigmoid = 1.0f / (1.0f + std::exp(-weights.residual_gate));

  ClefRecordDecision decision;
  decision.record_id = record.record_id;
  decision.questions.reserve(num_questions);

  std::size_t routed_opt_idx = 0;

  for (std::size_t q = 0; q < num_questions; ++q) {
    const auto& question = record.questions[q];
    const std::size_t num_opts = question.option_spans.size();

    std::vector<float> q_plus_g(config.hidden_size);
    for (std::size_t d = 0; d < config.hidden_size; ++d) {
      q_plus_g[d] = question_vectors[q][d] + global_vector[d];
    }
    std::vector<float> anchor(config.hidden_size);
    NormalizeL2(q_plus_g, anchor);

    const float* field_ptr = final_fields.data() + q * config.width;
    std::span<const float> field_span(field_ptr, config.width);

    std::vector<float> logits(num_opts);

    for (std::size_t opt = 0; opt < num_opts; ++opt) {
      // Prior
      std::vector<float> lex_norm(config.hidden_size);
      NormalizeL2(lexical_options[q][opt], lex_norm);
      float prior_dot = 0.0f;
      for (std::size_t d = 0; d < config.hidden_size; ++d) {
        prior_dot += lex_norm[d] * anchor[d];
      }
      const float prior = prior_scale * prior_dot;

      // Joint
      const float* opt_routed_ptr = routed_options.data() + (routed_opt_idx + opt) * config.width;
      std::vector<float> opt_norm(config.width);
      LayerNorm(std::span<const float>(opt_routed_ptr, config.width), weights.option_norm_weight,
                weights.option_norm_bias, opt_norm);

      const float cos_sim = CosineSimilarity(field_span, opt_norm);

      // Residual features: [field, opt_norm, field * opt_norm, abs(field - opt_norm)]
      std::vector<float> features(4 * config.width);
      for (std::size_t d = 0; d < config.width; ++d) {
        features[0 * config.width + d] = field_ptr[d];
        features[1 * config.width + d] = opt_norm[d];
        features[2 * config.width + d] = field_ptr[d] * opt_norm[d];
        features[3 * config.width + d] = std::abs(field_ptr[d] - opt_norm[d]);
      }

      std::vector<float> res_h(config.width);
      LinearWithBias(features, weights.residual_scorer_0_weight, weights.residual_scorer_0_bias,
                     res_h, 4 * config.width, config.width);
      for (std::size_t d = 0; d < config.width; ++d) {
        res_h[d] = Gelu(res_h[d]);
      }

      std::vector<float> res_out(1);
      LinearWithBias(res_h, weights.residual_scorer_3_weight, weights.residual_scorer_3_bias,
                     res_out, config.width, 1);

      const float residual = res_out[0];
      const float joint = joint_scale * cos_sim + residual;

      logits[opt] = prior + residual_gate_sigmoid * joint;
    }

    routed_opt_idx += num_opts;

    auto probabilities = Softmax(logits);
    decision.questions.push_back({
        .question_id = question.question_id,
        .option_ids = question.option_ids,
        .logits = std::move(logits),
        .probabilities = std::move(probabilities),
    });
  }

  return decision;
}

std::expected<std::vector<ClefRecordDecision>, std::string> EvaluateClefJointHeadBatch(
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
        EvaluateClefJointHead(weights, config, item.hidden_states, item.seq_len, item.input_ids,
                              *item.record, output_embedding_table, vocab_size);
    if (!res) {
      return std::unexpected(std::format("batch item {} evaluation failed: {}", i, res.error()));
    }
    results.push_back(std::move(*res));
  }

  return results;
}

}  // namespace llmp::model
