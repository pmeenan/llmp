// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/grammar_constraint.h"

#include <utility>

#include "base/json.h"
#include "grammar/schema_validator.h"

namespace llmp::runtime {

GrammarConstraint::GrammarConstraint(grammar::GrammarMatcher matcher, std::int32_t vocab_size)
    : matcher_(std::move(matcher)), bitmask_(vocab_size) {}

std::expected<GrammarConstraint, std::string> GrammarConstraint::Create(
    const grammar::CompiledGrammarHandle& compiled, grammar::MatcherOptions options) {
  auto matcher = grammar::GrammarMatcher::Create(compiled, std::move(options));
  if (!matcher) {
    return std::unexpected(std::move(matcher.error().message));
  }
  const std::int32_t vocab = matcher->vocab_size();
  return GrammarConstraint(std::move(*matcher), vocab);
}

bool GrammarConstraint::PrepareNextBitmask() {
  if (!bitmask_ready_) {
    bitmask_active_ = matcher_.FillNextTokenBitmask(bitmask_);
    bitmask_ready_ = true;
  }
  return bitmask_active_;
}

bool GrammarConstraint::MaskLogits(std::span<float> logits) {
  if (!PrepareNextBitmask()) {
    return false;
  }
  grammar::ApplyBitmaskToLogits(logits, bitmask_.view());
  return true;
}

bool GrammarConstraint::FillBitmask(grammar::BitmaskBuffer& out) {
  return matcher_.FillNextTokenBitmask(out);
}

bool GrammarConstraint::AcceptToken(std::int32_t token_id) {
  bitmask_ready_ = false;
  bitmask_active_ = false;
  return matcher_.AcceptToken(token_id);
}

std::expected<void, grammar::Error> GrammarConstraint::Rollback(int num_tokens) {
  bitmask_ready_ = false;
  bitmask_active_ = false;
  return matcher_.Rollback(num_tokens);
}

void GrammarConstraint::Reset() {
  bitmask_ready_ = false;
  bitmask_active_ = false;
  refused_ = false;
  matcher_.Reset();
}

namespace {

bool IsToolStrict(const base::json::Value& tool_val) {
  const auto fn = tool_val.find("function");
  if (!fn || !fn->is_object()) return false;
  const auto strict = fn->find("strict");
  return strict && strict->is_bool() && strict->boolean();
}

std::optional<std::string_view> ToolName(const base::json::Value& tool_val) {
  const auto fn = tool_val.find("function");
  if (!fn || !fn->is_object()) return std::nullopt;
  const auto name = fn->find("name");
  if (!name || !name->is_string()) return std::nullopt;
  return name->string();
}

}  // namespace

std::optional<api::Error> ValidateStrictToolChoice(const api::ChatRequest& request) {
  if (!request.tools) return std::nullopt;
  const auto& tool_req = request.tools->request;
  const auto& choice = tool_req.choice();
  if (choice.kind == chat::ToolChoiceKind::kNone) return std::nullopt;

  const auto tools = tool_req.TemplateTools();
  bool any_strict = false;
  bool named_strict = false;
  for (const auto& tool_val : tools) {
    if (!IsToolStrict(tool_val)) continue;
    any_strict = true;
    if (choice.kind == chat::ToolChoiceKind::kNamed) {
      if (auto name = ToolName(tool_val); name && *name == choice.name) {
        named_strict = true;
      }
    }
  }
  if (!any_strict) return std::nullopt;

  const bool single_strict_selected =
      (choice.kind == chat::ToolChoiceKind::kNamed && named_strict) ||
      (choice.kind == chat::ToolChoiceKind::kRequired && tools.size() == 1);
  if (choice.kind == chat::ToolChoiceKind::kNamed && !named_strict) {
    return std::nullopt;
  }
  if (!single_strict_selected) {
    return api::Error{
        .status = 400,
        .type = "invalid_request_error",
        .message =
            "strict: true tools require tool_choice to select a single tool "
            "(named tool or required with one tool)",
        .param = "tool_choice",
        .code = "unsupported_strict_tool_choice",
    };
  }
  if (request.structured_output.has_value()) {
    return api::Error{
        .status = 400,
        .type = "invalid_request_error",
        .message = "strict: true tools cannot be combined with structured output constraints",
        .param = "tool_choice",
        .code = "unsupported_strict_tool_choice",
    };
  }
  return std::nullopt;
}

bool ValidateStrictToolArguments(const grammar::CompiledGrammarHandle& compiled,
                                 std::string_view arguments_json) {
  const std::string_view schema = compiled.canonical_schema();
  if (schema.empty()) {
    auto doc = base::json::Parse(arguments_json);
    return doc.has_value() && doc->root().is_object();
  }
  return grammar::ValidateJsonValueAgainstSchema(arguments_json, schema, compiled.strict_mode())
      .has_value();
}

std::optional<grammar::GrammarSpec> BuildGrammarSpec(const api::ChatRequest& request) {
  if (request.structured_output) {
    const auto& so = *request.structured_output;
    if (so.kind == api::ResponseFormatKind::kRegex)
      return grammar::GrammarSpec{.kind = grammar::GrammarKind::kRegex,
                                  .schema_json = so.canonical_schema_json};
    if (so.kind == api::ResponseFormatKind::kEbnf)
      return grammar::GrammarSpec{.kind = grammar::GrammarKind::kEbnf,
                                  .schema_json = so.canonical_schema_json};
    if (so.kind == api::ResponseFormatKind::kJsonObject) {
      return grammar::GrammarSpec{.kind = grammar::GrammarKind::kJsonObject,
                                  .schema_json = {},
                                  .strict_mode = true,
                                  .any_whitespace = true};
    }
    if (so.kind == api::ResponseFormatKind::kJsonSchema) {
      return grammar::GrammarSpec{.kind = grammar::GrammarKind::kJsonSchema,
                                  .schema_json = so.canonical_schema_json,
                                  .strict_mode = so.strict,
                                  .any_whitespace = true};
    }
  }
  if (request.tools) {
    const auto& tool_req = request.tools->request;
    const auto& choice = tool_req.choice();
    const auto tools = tool_req.TemplateTools();
    const auto extract_strict_schema = [](const base::json::Value& tool_val)
        -> std::optional<std::pair<std::string_view, std::string>> {
      const auto fn = tool_val.find("function");
      if (!fn || !fn->is_object()) return std::nullopt;
      const auto strict = fn->find("strict");
      if (!strict || !strict->is_bool() || !strict->boolean()) return std::nullopt;
      const auto name = fn->find("name");
      if (!name || !name->is_string()) return std::nullopt;
      std::string schema = "{}";
      if (const auto params = fn->find("parameters"); params && params->is_object()) {
        schema.clear();
        base::json::AppendValue(*params, schema);
      }
      return std::pair{name->string(), std::move(schema)};
    };
    if (choice.kind == chat::ToolChoiceKind::kNamed) {
      for (const auto& tool_val : tools) {
        if (auto found = extract_strict_schema(tool_val); found && found->first == choice.name) {
          return grammar::GrammarSpec{.kind = grammar::GrammarKind::kStrictToolArguments,
                                      .schema_json = std::move(found->second),
                                      .strict_mode = true,
                                      .any_whitespace = true};
        }
      }
    } else if (choice.kind == chat::ToolChoiceKind::kRequired && tools.size() == 1) {
      if (auto found = extract_strict_schema(tools.front()); found) {
        return grammar::GrammarSpec{.kind = grammar::GrammarKind::kStrictToolArguments,
                                    .schema_json = std::move(found->second),
                                    .strict_mode = true,
                                    .any_whitespace = true};
      }
    }
  }
  return std::nullopt;
}

grammar::MatcherOptions BuildMatcherOptions(const api::ChatRequest& request,
                                            std::string_view reasoning_end_marker) {
  grammar::MatcherOptions opts;
  const bool thinking_disabled = (request.enable_thinking && !*request.enable_thinking) ||
                                 (request.reasoning_effort && *request.reasoning_effort == "none");
  if (!reasoning_end_marker.empty() && !thinking_disabled) {
    opts.trigger_sequence = std::string(reasoning_end_marker);
  }
  return opts;
}

grammar::GrammarCompiler& SharedGrammarCompiler() {
  static grammar::GrammarCompiler compiler(grammar::CompilerConfig{});
  return compiler;
}

}  // namespace llmp::runtime
