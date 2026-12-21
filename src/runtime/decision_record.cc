// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/decision_record.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llmp::runtime {
namespace {
namespace json = base::json;

std::unexpected<api::Error> Bad(std::string message, std::string param = "questions") {
  api::Error e;
  e.status = 400;
  e.type = "invalid_request_error";
  e.message = std::move(message);
  e.param = std::move(param);
  return std::unexpected(std::move(e));
}

// Python's json.encoder with ensure_ascii=False: '"', '\\', and the C0
// controls (\b \f \n \r \t by name, the rest \u00XX).
void AppendPythonString(std::string_view s, std::string& out) {
  constexpr std::string_view kHex = "0123456789abcdef";
  out += '"';
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20U) {
          out += "\\u00";
          out += kHex[c >> 4U];
          out += kHex[c & 0x0FU];
        } else {
          out += ch;
        }
    }
  }
  out += '"';
}

// Python's float repr: the shortest round-trip digits, fixed notation for
// decimal exponents in [-4, 16), else d.ddde+XX (at least two exponent
// digits), always with a '.' or an exponent.
std::string PythonFloat(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return std::signbit(v) ? "-Infinity" : "Infinity";
  if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";
  std::array<char, 64> buf{};
  auto [end, ec] =
      std::to_chars(buf.data(), buf.data() + buf.size(), v, std::chars_format::scientific);
  if (ec != std::errc()) return "0.0";
  std::string sci(buf.data(), end);  // [-]d[.ddd]e[+-]XX
  const bool negative = sci.front() == '-';
  if (negative) sci.erase(0, 1);
  const auto e = sci.find('e');
  if (e == std::string::npos) return negative ? "-" + sci : sci;
  std::string digits = sci.substr(0, e);
  std::erase(digits, '.');
  int exponent = 0;
  std::string_view exp_sv(sci.data() + e + 1, sci.size() - e - 1);
  if (exp_sv.starts_with('+')) exp_sv.remove_prefix(1);
  const auto [exp_end, exp_ec] =
      std::from_chars(exp_sv.data(), exp_sv.data() + exp_sv.size(), exponent);
  if (exp_ec != std::errc() || exp_end != exp_sv.data() + exp_sv.size()) {
    return negative ? "-" + sci : sci;
  }
  std::string out = negative ? "-" : "";
  if (exponent >= -4 && exponent < 16) {
    if (exponent < 0) {
      out += "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') + digits;
    } else if (static_cast<std::size_t>(exponent) + 1 >= digits.size()) {
      out +=
          digits + std::string(static_cast<std::size_t>(exponent) + 1 - digits.size(), '0') + ".0";
    } else {
      out += digits.substr(0, static_cast<std::size_t>(exponent) + 1) + "." +
             digits.substr(static_cast<std::size_t>(exponent) + 1);
    }
    return out;
  }
  out += digits.substr(0, 1);
  if (digits.size() > 1) out += "." + digits.substr(1);
  out += std::format("e{}{:02}", exponent < 0 ? '-' : '+', std::abs(exponent));
  return out;
}

void AppendPython(json::Value v, std::string& out) {
  if (v.is_null()) {
    out += "null";
  } else if (v.is_bool()) {
    out += v.boolean() ? "true" : "false";
  } else if (v.is_string()) {
    AppendPythonString(v.string(), out);
  } else if (v.is_integer()) {
    // json.loads keeps an integer's text value exactly (Python ints).
    std::string text;
    json::AppendValue(v, text);
    if (text == "-0") text = "0";
    out += text;
  } else if (v.is_number()) {
    out += PythonFloat(v.float64().value_or(0.0));
  } else if (v.is_array()) {
    out += '[';
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (i > 0) out += ',';
      AppendPython(v.at(i), out);
    }
    out += ']';
  } else {
    std::vector<std::size_t> order(v.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::ranges::stable_sort(order,
                             [&](std::size_t a, std::size_t b) { return v.key(a) < v.key(b); });
    out += '{';
    for (std::size_t i = 0; i < order.size(); ++i) {
      if (i > 0) out += ',';
      AppendPythonString(v.key(order[i]), out);
      out += ':';
      AppendPython(v.member(order[i]), out);
    }
    out += '}';
  }
}

std::string_view TypeName(api::SystemOneQuestionType type) {
  switch (type) {
    case api::SystemOneQuestionType::kNoul:
      return "noul";
    case api::SystemOneQuestionType::kChoice:
      return "choice";
    case api::SystemOneQuestionType::kScore:
      return "score";
  }
  return "noul";
}

// render() of a value as sent (minimal JSON text): a string's text, any
// other value json.dumps'd; nullopt for null.
std::optional<std::string> Rendered(std::string_view text) {
  const json::Limits limits{.max_bytes = text.size() + 1,
                            .max_depth = api::kMaxJsonDepth,
                            .max_values = text.size() + 1,
                            .max_string_bytes = text.size() + 1};
  auto document = json::Parse(text, limits);
  if (!document || document->root().is_null()) return std::nullopt;
  if (document->root().is_string()) return std::string(document->root().string());
  std::string out;
  AppendPython(document->root(), out);
  return out;
}

// A description as json.dumps writes it inside the option's semantics
// (a string quoted, any other value as JSON); nullopt for null.
std::optional<std::string> Described(std::string_view text) {
  const json::Limits limits{.max_bytes = text.size() + 1,
                            .max_depth = api::kMaxJsonDepth,
                            .max_values = text.size() + 1,
                            .max_string_bytes = text.size() + 1};
  auto document = json::Parse(text, limits);
  if (!document || document->root().is_null()) return std::nullopt;
  std::string out;
  AppendPython(document->root(), out);
  return out;
}
std::string Quoted(std::string_view text) {
  std::string out;
  AppendPythonString(text, out);
  return out;
}

}  // namespace

std::expected<std::vector<DecisionOption>, api::Error> DecisionOptions(
    const spec::DecisionTemplate& form, const api::SystemOneQuestion& q) {
  std::vector<DecisionOption> out;
  switch (q.type) {
    case api::SystemOneQuestionType::kNoul:
      out = {{"true",
              q.true_json.empty() ? std::optional(Quoted(form.noul_true)) : Described(q.true_json)},
             {"false", q.false_json.empty() ? std::optional(Quoted(form.noul_false))
                                            : Described(q.false_json)}};
      break;
    case api::SystemOneQuestionType::kChoice:
      // Every option's description as sent (null: named alone).
      if (q.option_json.size() != q.options.size() || q.options.empty())
        return Bad(std::format("{}: criteria must not be empty", q.id), "criteria");
      for (std::size_t i = 0; i < q.options.size(); ++i)
        out.emplace_back(q.options[i], Described(q.option_json[i]));
      std::ranges::sort(out, {}, &DecisionOption::first);
      break;
    case api::SystemOneQuestionType::kScore:
      // Upstream reads the levels' descriptions from `criteria`; a score
      // stated by its level count alone has none (systemone() refuses it).
      if (q.option_json.size() != q.options.size() || q.options.empty())
        return Bad(std::format("{}: criteria must not be empty", q.id), "criteria");
      for (std::size_t i = 0; i < q.options.size(); ++i)
        out.emplace_back(std::to_string(i), Described(q.option_json[i]));
      break;
  }
  return out;
}

std::string RenderPythonJson(json::Value value) {
  std::string out;
  AppendPython(value, out);
  return out;
}

std::expected<DecisionRecord, api::Error> EncodeDecisionRecord(
    const tokenizer::Tokenizer& tokenizer, const spec::DecisionTemplate& form,
    const api::SystemOneRequest& request, std::uint32_t max_length,
    std::span<const std::uint32_t> image_rows,
    std::span<const std::vector<std::uint32_t>> audio_rows) {
  const tokenizer::EncodeOptions options{.special = tokenizer::SpecialTokens::kParse,
                                         .max_bytes = std::size_t{1} << 30U,
                                         .max_tokens = std::size_t{1} << 30U};
  std::optional<api::Error> failed;
  const auto append = [&](std::string_view text, std::vector<std::int32_t>& out) {
    if (failed) return;
    if (auto encoded = tokenizer.Encode(text, options, out); !encoded) {
      api::Error e;
      e.status = 400;
      e.type = "invalid_request_error";
      e.message = "the decision record does not tokenize";
      e.param = "state";
      failed = std::move(e);
    }
  };
  if (request.questions.empty()) return Bad("at least one question is required");
  DecisionRecord record;
  std::vector<std::int32_t> schema;
  append(form.schema, schema);
  for (std::size_t index = 0; index < request.questions.size(); ++index) {
    const auto& q = request.questions[index];
    append(std::format("{}{}{}{}{}{}{}", form.field, index + 1, form.field_id, q.id,
                       form.field_type, TypeName(q.type), form.instruction),
           schema);
    components::DecisionQuestion spans{.type = static_cast<std::uint8_t>(q.type)};
    spans.span.first = static_cast<std::uint32_t>(schema.size());
    // upstream: None or "" means the question's ID (the parser's
    // prompt/question/text aliases are not upstream's and are not read).
    std::string instructions = [&] {
      if (q.instructions_json) return Rendered(*q.instructions_json).value_or(q.id);
      if (q.instructions && !q.instructions->empty()) return *q.instructions;
      return q.id;
    }();
    append(instructions, schema);
    spans.span.second = static_cast<std::uint32_t>(schema.size());
    append(form.options, schema);
    auto& ids = record.option_ids.emplace_back();
    auto listed = DecisionOptions(form, q);
    if (!listed) return std::unexpected(listed.error());
    const auto& opts = *listed;
    for (std::size_t o = 0; o < opts.size(); ++o) {
      append(std::format("{}{}{}", form.option, o + 1, form.option_colon), schema);
      const auto first = static_cast<std::uint32_t>(schema.size());
      std::string semantics = "{";
      if (const auto& desc = opts[o].second) {
        semantics += "\"description\":";
        semantics += *desc;
        semantics += ',';
      }
      semantics += "\"option_id\":";
      AppendPythonString(opts[o].first, semantics);
      semantics += '}';
      append(semantics, schema);
      spans.options.emplace_back(first, static_cast<std::uint32_t>(schema.size()));
      ids.push_back(opts[o].first);
      append(form.option_end, schema);
    }
    append(form.field_end, schema);
    if (spans.span.first == spans.span.second)
      return Bad(std::format("{}: its instruction tokenizes to nothing", q.id));
    record.spans.push_back(std::move(spans));
  }
  std::vector<std::int32_t> prefix;
  std::vector<std::int32_t> suffix;
  std::vector<std::int32_t> state;
  append(form.prefix, prefix);
  append(form.suffix, suffix);
  // upstream's _encode_media: after the prefix, each image's placeholder
  // (its begin token, its rows, its end token), with media_after after each
  // image when media_after_each is set or once after all images otherwise.
  if (image_rows.size() != request.images.size())
    return Bad("the request's images and their rows differ", "images");
  if (!image_rows.empty()) {
    if (form.media_begin.empty())
      return Bad("this decision model's record takes no images", "images");
    std::vector<std::int32_t> begin;
    std::vector<std::int32_t> end;
    append(form.media_begin, begin);
    append(form.media_end, end);
    if (failed) return std::unexpected(std::move(*failed));
    if (begin.size() != 1) return Bad("the record's image placeholder is not one token", "images");
    for (const std::uint32_t rows : image_rows) {
      if (rows == 0) return Bad("an image takes no rows", "images");
      // At most the record's length: bounded before its rows are written.
      if (prefix.size() + begin.size() + end.size() + rows > max_length)
        return Bad(
            std::format("an image's {} rows exceed the record's {} tokens", rows, max_length),
            "images");
      prefix.insert(prefix.end(), begin.begin(), begin.end());
      record.media_first.push_back(static_cast<std::uint32_t>(prefix.size()));
      record.media_rows.push_back(rows);
      prefix.insert(prefix.end(), rows, begin.front());
      prefix.insert(prefix.end(), end.begin(), end.end());
      if (form.media_after_each) append(form.media_after, prefix);
    }
    if (!form.media_after_each) append(form.media_after, prefix);
  }
  if (audio_rows.size() != request.audio.size())
    return Bad("the request's audio clips and their rows differ", "audio");
  if (!audio_rows.empty()) {
    if (form.audio_begin.empty())
      return Bad("this decision model's record takes no audio", "audio");
    std::vector<std::int32_t> begin;
    std::vector<std::int32_t> end;
    append(form.audio_begin, begin);
    append(form.audio_end, end);
    if (failed) return std::unexpected(std::move(*failed));
    if (begin.size() != 1) return Bad("the record's audio placeholder is not one token", "audio");
    for (const auto& clip_spans : audio_rows) {
      if (clip_spans.empty()) return Bad("an audio clip takes no rows", "audio");
      std::uint64_t clip_total = 0;
      for (const std::uint32_t rows : clip_spans) {
        if (rows == 0) return Bad("an audio span takes no rows", "audio");
        clip_total += rows;
      }
      if (prefix.size() + begin.size() + end.size() + clip_total > max_length)
        return Bad(std::format("an audio clip's {} rows exceed the record's {} tokens", clip_total,
                               max_length),
                   "audio");
      prefix.insert(prefix.end(), begin.begin(), begin.end());
      for (const std::uint32_t rows : clip_spans) {
        record.media_first.push_back(static_cast<std::uint32_t>(prefix.size()));
        record.media_rows.push_back(rows);
        prefix.insert(prefix.end(), rows, begin.front());
      }
      prefix.insert(prefix.end(), end.begin(), end.end());
      append(form.audio_after, prefix);
    }
  }
  if (request.state_json) {
    std::string rendered;
    const json::Limits limits{.max_bytes = request.state.size() + 1,
                              .max_depth = api::kMaxJsonDepth,
                              .max_values = request.state.size() + 1,
                              .max_string_bytes = request.state.size() + 1};
    auto document = json::Parse(request.state, limits);
    if (!document) return Bad("state is not JSON", "state");
    AppendPython(document->root(), rendered);
    append(rendered, state);
  } else {
    append(request.state, state);
  }
  if (failed) return std::unexpected(std::move(*failed));
  const std::uint64_t fixed = prefix.size() + schema.size() + suffix.size();
  if (fixed > max_length)
    return Bad(
        std::format("schema requires {} tokens before state; maximum is {}", fixed, max_length),
        "questions");
  state.resize(std::min<std::uint64_t>(state.size(), max_length - fixed));
  const auto offset = static_cast<std::uint32_t>(prefix.size() + state.size());
  for (auto& q : record.spans) {
    q.span.first += offset;
    q.span.second += offset;
    for (auto& o : q.options) {
      o.first += offset;
      o.second += offset;
    }
  }
  record.tokens = std::move(prefix);
  record.tokens.insert(record.tokens.end(), state.begin(), state.end());
  record.tokens.insert(record.tokens.end(), schema.begin(), schema.end());
  record.tokens.insert(record.tokens.end(), suffix.begin(), suffix.end());
  return record;
}

api::SystemOneResult DecisionAnswers(const api::SystemOneRequest& request,
                                     const DecisionRecord& record, std::span<const double> logits) {
  api::SystemOneResult out;
  std::size_t at = 0;
  for (std::size_t q = 0; q < request.questions.size(); ++q) {
    const auto n = record.option_ids[q].size();
    const auto own = logits.subspan(at, n);
    at += n;
    api::SystemOneAnswer a;
    a.question_id = request.questions[q].id;
    a.type = request.questions[q].type;
    double best = -std::numeric_limits<double>::infinity();
    for (const double v : own) best = std::max(best, v);
    double sum = 0;
    for (const double v : own) sum += std::exp(v - best);
    for (const double v : own) a.probabilities.push_back(std::exp(v - best) / sum);
    const auto top = std::ranges::max_element(a.probabilities) - a.probabilities.begin();
    a.top_probability = a.probabilities[static_cast<std::size_t>(top)];
    const double uniform = 1.0 / static_cast<double>(n);
    switch (a.type) {
      case api::SystemOneQuestionType::kNoul:
        // Options true, false.
        a.noul_true = a.probabilities[0] >= 0.5;
        a.noul_probability = a.probabilities[0];
        a.confidence = std::clamp((a.top_probability - 0.5) / 0.5, 0.0, 1.0);
        break;
      case api::SystemOneQuestionType::kChoice:
        a.choice_answer = record.option_ids[q][static_cast<std::size_t>(top)];
        a.confidence =
            n > 1 ? std::clamp((a.top_probability - uniform) / (1.0 - uniform), 0.0, 1.0) : 1.0;
        break;
      case api::SystemOneQuestionType::kScore: {
        // TypeSafe's published score confidence (docs.typesafe.ai
        // confidence.md, as llama.cpp v0.6.0's /v1/systemone reports it):
        // max(0, 1 - sum p_i |i - m| / MAD_unif), m the likeliest level and
        // MAD_unif = (1/n) sum |i - (n - 1)/2|.
        double mean = 0;
        double spread = 0;
        double uniform_mad = 0;
        const auto mode = static_cast<double>(top);
        for (std::size_t i = 0; i < n; ++i) {
          const auto level = static_cast<double>(i);
          mean += level * a.probabilities[i];
          spread += a.probabilities[i] * std::abs(level - mode);
          uniform_mad += std::abs(level - ((static_cast<double>(n) - 1.0) / 2.0));
        }
        uniform_mad /= static_cast<double>(n);
        a.score_value = mean;
        a.confidence = uniform_mad > 0 ? std::max(0.0, 1.0 - (spread / uniform_mad)) : 1.0;
        a.legend = request.questions[q].options;
        break;
      }
    }
    out.answers.push_back(std::move(a));
  }
  out.usage.prompt_tokens = static_cast<std::uint32_t>(record.tokens.size());
  out.usage.completion_tokens = 0;
  return out;
}

std::string DecisionJson(std::string_view model, const api::SystemOneRequest& request,
                         const api::SystemOneResult& result) {
  std::string out = "{\"model\":";
  json::AppendQuoted(model, out);
  out += ",\"answers\":{";
  for (std::size_t i = 0; i < result.answers.size(); ++i) {
    const auto& a = result.answers[i];
    const auto& q = request.questions[i];
    if (i > 0) out += ',';
    json::AppendQuoted(a.question_id, out);
    out += R"(:{"type":")";
    out += TypeName(a.type);
    out += '"';
    const auto probabilities = [&](const std::vector<std::string>& keys) {
      out += ",\"probabilities\":{";
      for (std::size_t k = 0; k < keys.size(); ++k) {
        if (k > 0) out += ',';
        json::AppendQuoted(keys[k], out);
        out += std::format(":{}", a.probabilities[k]);
      }
      out += '}';
    };
    switch (a.type) {
      case api::SystemOneQuestionType::kNoul:
        out += std::format(",\"noul\":{}", a.noul_probability.value_or(a.top_probability));
        break;
      case api::SystemOneQuestionType::kChoice: {
        out += ",\"choice\":";
        json::AppendQuoted(a.choice_answer.value_or(""), out);
        out += std::format(",\"confidence\":{}", a.confidence);
        // Keys in the request's order, as upstream lists them.
        std::vector<std::string> keys = q.options;
        std::vector<std::string> sorted = keys;
        if (!a.probabilities_in_request_order) std::ranges::sort(sorted);
        out += ",\"probabilities\":{";
        for (std::size_t k = 0; k < keys.size(); ++k) {
          if (k > 0) out += ',';
          const auto index = a.probabilities_in_request_order
                                 ? k
                                 : static_cast<std::size_t>(std::ranges::find(sorted, keys[k]) -
                                                            sorted.begin());
          json::AppendQuoted(keys[k], out);
          out += std::format(":{}", a.probabilities[index]);
        }
        out += '}';
        break;
      }
      case api::SystemOneQuestionType::kScore: {
        out += std::format(R"(,"score":{},"confidence":{})", a.score_value.value_or(0.0),
                           a.confidence);
        std::vector<std::string> levels;
        out += ",\"legend\":{";
        for (std::size_t k = 0; k < a.legend.size(); ++k) {
          levels.push_back(std::to_string(k));
          if (k > 0) out += ',';
          out += std::format("\"{}\":", k);
          if (k < q.option_json.size())
            out += q.option_json[k];  // the level's criteria as sent
          else
            json::AppendQuoted(a.legend[k], out);
        }
        out += '}';
        probabilities(levels);
        break;
      }
    }
    out += '}';
  }
  out += std::format(R"(}},"usage":{{"input_tokens":{},"output_tokens":{}}}}})",
                     result.usage.prompt_tokens, result.usage.completion_tokens);
  return out;
}

}  // namespace llmp::runtime
