// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/decision.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#include "base/json.h"

namespace llmp::spec {
namespace {

std::unexpected<std::string> Refuse(std::string_view reason) {
  return std::unexpected(std::format("decision config: {}", reason));
}

bool ValidatePositiveInt(const base::json::Value& obj, std::string_view key, std::uint32_t& out) {
  const auto v = obj.find(key);
  if (!v || !v->is_integer()) return false;
  const auto n = v->uint64();
  if (!n || *n == 0 || *n > std::numeric_limits<std::uint32_t>::max()) return false;
  out = static_cast<std::uint32_t>(*n);
  return true;
}

bool ValidateLabelList(const base::json::Value& obj, std::string_view key,
                       std::vector<std::string>& out, std::string& err) {
  const auto v = obj.find(key);
  if (!v || !v->is_array() || v->size() == 0) {
    err = std::format("labels.{} must be a non-empty array of strings", key);
    return false;
  }
  out.clear();
  out.reserve(v->size());
  std::unordered_set<std::string_view> seen;
  seen.reserve(v->size());
  for (std::size_t i = 0; i < v->size(); ++i) {
    const auto elem = v->at(i);
    if (!elem.is_string() || elem.string().empty()) {
      err = std::format("labels.{}[{}] must be a non-empty string", key, i);
      return false;
    }
    if (!seen.insert(elem.string()).second) {
      err = std::format("labels.{} contains duplicate entry '{}'", key, elem.string());
      return false;
    }
    out.emplace_back(elem.string());
  }
  return true;
}

bool ValidateTemp(const base::json::Value& obj, std::string_view key, double& out,
                  std::string& err) {
  const auto v = obj.find(key);
  if (!v) return true;
  if (!v->is_number()) {
    err = std::format("temperature.{} must be a number", key);
    return false;
  }
  const auto d = v->float64();
  if (!d || !std::isfinite(*d) || !(*d > 0.0)) {
    err = std::format("temperature.{} must be finite and positive", key);
    return false;
  }
  out = *d;
  return true;
}

// Python's float repr: shortest round-trip digits, fixed notation for
// decimal exponents in [-4, 16), else d.ddde+XX (at least two exponent
// digits), always with a '.' or an exponent.
std::string FormatPythonFloat(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return std::signbit(v) ? "-Infinity" : "Infinity";
  if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";
  std::array<char, 64> buf{};
  auto [end, ec] =
      std::to_chars(buf.data(), buf.data() + buf.size(), v, std::chars_format::scientific);
  if (ec != std::errc()) return "0.0";
  std::string sci(buf.data(), end);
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

bool IsWs(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

void SkipWs(std::string_view& s) {
  while (!s.empty() && IsWs(s.front())) s.remove_prefix(1);
}

bool Consume(std::string_view& s, std::string_view prefix) {
  if (s.starts_with(prefix)) {
    s.remove_prefix(prefix.size());
    return true;
  }
  return false;
}

bool ConsumeTagOpen(std::string_view& s) { return Consume(s, "{%-") || Consume(s, "{%"); }
bool ConsumeTagClose(std::string_view& s) { return Consume(s, "-%}") || Consume(s, "%}"); }
bool ConsumeExprOpen(std::string_view& s) { return Consume(s, "{{-") || Consume(s, "{{"); }
bool ConsumeExprClose(std::string_view& s) { return Consume(s, "-}}") || Consume(s, "}}"); }

std::expected<std::string, std::string> ConsumeJinjaStringLiteral(std::string_view& s) {
  if (s.empty() || (s.front() != '\'' && s.front() != '"')) {
    return Refuse("expected quoted string literal in decision_template.jinja");
  }
  const char quote = s.front();
  s.remove_prefix(1);
  std::string out;
  while (!s.empty()) {
    const char c = s.front();
    s.remove_prefix(1);
    if (c == quote) return out;
    if (c == '\\') {
      if (s.empty()) {
        return Refuse("unterminated escape sequence in decision_template.jinja");
      }
      const char next = s.front();
      s.remove_prefix(1);
      switch (next) {
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '\'':
          out.push_back('\'');
          break;
        case '"':
          out.push_back('"');
          break;
        default:
          return Refuse("unsupported escape sequence in decision_template.jinja");
      }
    } else {
      out.push_back(c);
    }
  }
  return Refuse("unterminated string literal in decision_template.jinja");
}

bool ConsumeIfGuard(std::string_view& s, std::string_view excluded_part) {
  SkipWs(s);
  if (!ConsumeTagOpen(s)) return false;
  SkipWs(s);
  if (!Consume(s, "if") || s.empty() || !IsWs(s.front())) return false;
  SkipWs(s);
  if (!Consume(s, "decision_part")) return false;
  SkipWs(s);
  if (!Consume(s, "!=")) return false;
  SkipWs(s);
  if (s.empty() || (s.front() != '\'' && s.front() != '"')) return false;
  const char q = s.front();
  s.remove_prefix(1);
  if (!Consume(s, excluded_part) || !Consume(s, std::string_view(&q, 1))) return false;
  SkipWs(s);
  return ConsumeTagClose(s);
}

bool ConsumeEndIf(std::string_view& s) {
  SkipWs(s);
  if (!ConsumeTagOpen(s)) return false;
  SkipWs(s);
  if (!Consume(s, "endif")) return false;
  SkipWs(s);
  return ConsumeTagClose(s);
}

std::expected<std::string, std::string> ConsumeExprLiteral(std::string_view& s) {
  SkipWs(s);
  if (!ConsumeExprOpen(s)) {
    return Refuse("expected Jinja output expression in decision_template.jinja");
  }
  SkipWs(s);
  auto literal = ConsumeJinjaStringLiteral(s);
  if (!literal) return std::unexpected(literal.error());
  SkipWs(s);
  if (!ConsumeExprClose(s)) {
    return Refuse("unexpected content inside Jinja output expression in decision_template.jinja");
  }
  return literal;
}

bool ConsumeContentExpr(std::string_view& s) {
  SkipWs(s);
  if (!ConsumeExprOpen(s)) return false;
  SkipWs(s);
  if (!Consume(s, "decision_content")) return false;
  SkipWs(s);
  return ConsumeExprClose(s);
}

void AppendOptionList(std::span<const DecisionOptionSpec> options, std::string& out) {
  out += '[';
  for (std::size_t i = 0; i < options.size(); ++i) {
    if (i > 0) out += ", ";
    out += "{\"code\": ";
    base::json::AppendQuoted(options[i].code, out);
    out += ", \"label\": ";
    base::json::AppendQuoted(options[i].label, out);
    out += ", \"meaning\": ";
    if (options[i].meaning_json != nullptr) {
      PythonJsonDumps(*options[i].meaning_json, out);
    } else {
      base::json::AppendQuoted(options[i].meaning, out);
    }
    out += '}';
  }
  out += ']';
}

}  // namespace

std::string_view DecisionAttentionLayoutName(DecisionAttentionLayout layout) {
  switch (layout) {
    case DecisionAttentionLayout::kStateSeesOwnQuestion:
      return "state_sees_own_question";
    case DecisionAttentionLayout::kStateSeesNoQuestions:
      return "state_sees_no_questions";
    case DecisionAttentionLayout::kStateSeesAllQuestions:
      return "state_sees_all_questions";
  }
  return "state_sees_own_question";
}

std::optional<DecisionAttentionLayout> ParseDecisionAttentionLayout(std::string_view name) {
  if (name == "state_sees_own_question") {
    return DecisionAttentionLayout::kStateSeesOwnQuestion;
  }
  if (name == "state_sees_no_questions") {
    return DecisionAttentionLayout::kStateSeesNoQuestions;
  }
  if (name == "state_sees_all_questions") {
    return DecisionAttentionLayout::kStateSeesAllQuestions;
  }
  return std::nullopt;
}

void AppendPythonJsonString(std::string_view text, std::string& out) {
  base::json::AppendQuoted(text, out);
}

void PythonJsonDumps(base::json::Value value, std::string& out) {
  struct Frame {
    base::json::Value container;
    std::size_t next;
  };
  std::vector<Frame> open;
  for (;;) {
    switch (value.kind()) {
      case base::json::Kind::kNull:
        out += "null";
        break;
      case base::json::Kind::kFalse:
        out += "false";
        break;
      case base::json::Kind::kTrue:
        out += "true";
        break;
      case base::json::Kind::kNumber:
        if (value.is_integer()) {
          const std::string_view text = value.number();
          out += (text == "-0") ? std::string_view("0") : text;
        } else {
          out += FormatPythonFloat(value.float64().value_or(0.0));
        }
        break;
      case base::json::Kind::kString:
        base::json::AppendQuoted(value.string(), out);
        break;
      case base::json::Kind::kArray:
      case base::json::Kind::kObject:
        out += value.is_object() ? '{' : '[';
        open.push_back({value, 0});
        break;
    }
    for (;;) {
      if (open.empty()) return;
      auto& top = open.back();
      if (top.next == top.container.size()) {
        out += top.container.is_object() ? '}' : ']';
        open.pop_back();
        continue;
      }
      if (top.next != 0) out += ", ";
      if (top.container.is_object()) {
        base::json::AppendQuoted(top.container.key(top.next), out);
        out += ": ";
        value = top.container.member(top.next);
      } else {
        value = top.container.at(top.next);
      }
      ++top.next;
      break;
    }
  }
}

std::string PythonJsonDumps(base::json::Value value) {
  std::string out;
  PythonJsonDumps(value, out);
  return out;
}

std::string BuildDecisionStateContent(base::json::Value state_value) {
  std::string out = "{\"state\": ";
  PythonJsonDumps(state_value, out);
  return out;
}

std::string BuildDecisionQuestionSuffix(std::string_view instructions,
                                        std::span<const DecisionOptionSpec> options) {
  std::string out = ", \"question\": ";
  base::json::AppendQuoted(instructions, out);
  out += ", \"options\": ";
  AppendOptionList(options, out);
  out += '}';
  return out;
}

std::string BuildDecisionQuestionSuffix(const base::json::Value& instructions,
                                        std::span<const DecisionOptionSpec> options) {
  std::string out = ", \"question\": ";
  PythonJsonDumps(instructions, out);
  out += ", \"options\": ";
  AppendOptionList(options, out);
  out += '}';
  return out;
}

std::string BuildDecisionFullContent(base::json::Value state_value, std::string_view instructions,
                                     std::span<const DecisionOptionSpec> options) {
  std::string out = BuildDecisionStateContent(state_value);
  out += BuildDecisionQuestionSuffix(instructions, options);
  return out;
}

std::string BuildDecisionFullContent(base::json::Value state_value,
                                     const base::json::Value& instructions,
                                     std::span<const DecisionOptionSpec> options) {
  std::string out = BuildDecisionStateContent(state_value);
  out += BuildDecisionQuestionSuffix(instructions, options);
  return out;
}

std::expected<DecisionLmHeadTemplate, std::string> ParseDecisionLmHeadTemplate(
    std::string_view jinja_text) {
  if (jinja_text.empty()) {
    return Refuse("decision_template.jinja is empty");
  }
  std::string_view cur = jinja_text;
  if (!ConsumeIfGuard(cur, "question")) {
    return Refuse("decision_template.jinja must start with {% if decision_part != 'question' %}");
  }
  auto prefix = ConsumeExprLiteral(cur);
  if (!prefix) return std::unexpected(prefix.error());
  if (!ConsumeEndIf(cur)) {
    return Refuse("decision_template.jinja prefix block must close with {% endif %}");
  }
  if (!ConsumeContentExpr(cur)) {
    return Refuse("decision_template.jinja must emit bare {{ decision_content }} between blocks");
  }
  if (!ConsumeIfGuard(cur, "state")) {
    return Refuse(
        "decision_template.jinja suffix block must start with {% if decision_part != 'state' %}");
  }
  auto suffix = ConsumeExprLiteral(cur);
  if (!suffix) return std::unexpected(suffix.error());
  if (!ConsumeEndIf(cur)) {
    return Refuse("decision_template.jinja suffix block must close with {% endif %}");
  }
  SkipWs(cur);
  if (!cur.empty()) {
    return Refuse("decision_template.jinja contains unexpected trailing content");
  }
  return DecisionLmHeadTemplate{.prefix = std::move(*prefix), .suffix = std::move(*suffix)};
}

std::expected<DecisionLmHeadConfig, std::string> ParseDecisionLmHeadConfig(
    std::string_view decision_json, std::string_view template_jinja) {
  auto doc = base::json::Parse(decision_json);
  if (!doc) {
    return Refuse(std::format("invalid JSON: {}", doc.error().ToString()));
  }
  const base::json::Value root = doc->root();
  if (!root.is_object()) {
    return Refuse("root must be a JSON object");
  }
  DecisionLmHeadConfig cfg;

  if (const auto fmt = root.find("decision_format"); fmt) {
    if (!fmt->is_string() || fmt->string() != "systemone") {
      return Refuse("decision_format must be \"systemone\"");
    }
    cfg.decision_format = std::string(fmt->string());
  }

  const auto layout_val = root.find("decision_attention_layout");
  if (!layout_val || !layout_val->is_string()) {
    return Refuse("missing or non-string decision_attention_layout");
  }
  const auto parsed_layout = ParseDecisionAttentionLayout(layout_val->string());
  if (!parsed_layout) {
    return Refuse(std::format("unknown decision_attention_layout '{}'", layout_val->string()));
  }
  cfg.attention_layout = *parsed_layout;

  const auto readout_val = root.find("readout_token_id");
  if (!readout_val || !readout_val->is_integer()) {
    return Refuse("missing or non-integer readout_token_id");
  }
  const auto readout_id = readout_val->int64();
  if (!readout_id || *readout_id < 0 || *readout_id > std::numeric_limits<std::int32_t>::max()) {
    return Refuse("readout_token_id out of range");
  }
  cfg.readout_token_id = static_cast<std::int32_t>(*readout_id);

  if (const auto sep_val = root.find("state_end_token_id"); sep_val && !sep_val->is_null()) {
    if (!sep_val->is_integer()) {
      return Refuse("state_end_token_id must be an integer or null");
    }
    const auto sep_id = sep_val->int64();
    if (!sep_id || *sep_id < 0 || *sep_id > std::numeric_limits<std::int32_t>::max() ||
        static_cast<std::int32_t>(*sep_id) == cfg.readout_token_id) {
      return Refuse("state_end_token_id must be a distinct non-negative int32 token ID");
    }
    cfg.state_end_token_id = static_cast<std::int32_t>(*sep_id);
  }
  if (!cfg.state_end_token_id &&
      cfg.attention_layout != DecisionAttentionLayout::kStateSeesOwnQuestion) {
    return Refuse("shared-state decision_attention_layout requires state_end_token_id");
  }

  if (!ValidatePositiveInt(root, "max_questions", cfg.max_questions)) {
    return Refuse("max_questions must be a positive integer");
  }
  if (const auto max_opt = root.find("max_options_per_question"); max_opt) {
    if (!ValidatePositiveInt(root, "max_options_per_question", cfg.max_options_per_question)) {
      return Refuse("max_options_per_question must be a positive integer");
    }
  }
  if (root.find("max_total_options")) {
    if (!ValidatePositiveInt(root, "max_total_options", cfg.max_total_options)) {
      return Refuse("max_total_options must be a positive integer");
    }
  } else if (!ValidatePositiveInt(root, "max_candidates_per_read", cfg.max_total_options)) {
    return Refuse("max_candidates_per_read (or max_total_options) must be a positive integer");
  }
  if (const auto max_in = root.find("max_input_tokens"); max_in) {
    if (!ValidatePositiveInt(root, "max_input_tokens", cfg.max_input_tokens)) {
      return Refuse("max_input_tokens must be a positive integer");
    }
  }

  const auto noul_opts = root.find("noul_options");
  if (!noul_opts || !noul_opts->is_array() || noul_opts->size() != 2 ||
      !noul_opts->at(0).is_string() || !noul_opts->at(1).is_string() ||
      noul_opts->at(0).string() != "false" || noul_opts->at(1).string() != "true") {
    return Refuse("noul_options must be [\"false\", \"true\"]");
  }
  cfg.noul_options = {std::string(noul_opts->at(0).string()),
                      std::string(noul_opts->at(1).string())};

  if (const auto noul_desc = root.find("noul_descriptions"); noul_desc) {
    if (noul_desc->is_object()) {
      const auto f = noul_desc->find("false");
      const auto t = noul_desc->find("true");
      if (!f || !f->is_string() || !t || !t->is_string()) {
        return Refuse("noul_descriptions object must contain string \"false\" and \"true\"");
      }
      cfg.noul_descriptions = {std::string(f->string()), std::string(t->string())};
    } else if (noul_desc->is_array() && noul_desc->size() == 2 &&
               noul_desc->at(0).is_string() && noul_desc->at(1).is_string()) {
      cfg.noul_descriptions = {std::string(noul_desc->at(0).string()),
                               std::string(noul_desc->at(1).string())};
    } else {
      return Refuse("noul_descriptions must be {\"false\": ..., \"true\": ...} or a 2-string array");
    }
  }

  const auto temp_val = root.find("temperature");
  if (!temp_val || !temp_val->is_object()) {
    return Refuse("missing or non-object temperature");
  }
  std::string err;
  if (!ValidateTemp(*temp_val, "choice", cfg.temperature.choice, err) ||
      !ValidateTemp(*temp_val, "score", cfg.temperature.score, err) ||
      !ValidateTemp(*temp_val, "noul", cfg.temperature.noul, err)) {
    return Refuse(err);
  }

  const auto labels_val = root.find("labels");
  if (!labels_val || !labels_val->is_object()) {
    return Refuse("missing or non-object labels");
  }
  if (!ValidateLabelList(*labels_val, "choice", cfg.labels.choice, err) ||
      !ValidateLabelList(*labels_val, "score", cfg.labels.score, err) ||
      !ValidateLabelList(*labels_val, "noul", cfg.labels.noul, err)) {
    return Refuse(err);
  }
  if (cfg.labels.noul.size() < 2) {
    return Refuse("labels.noul must contain at least 2 entries");
  }

  auto tmpl = ParseDecisionLmHeadTemplate(template_jinja);
  if (!tmpl) return std::unexpected(tmpl.error());
  cfg.prompt_template = std::move(*tmpl);
  return cfg;
}

}  // namespace llmp::spec
