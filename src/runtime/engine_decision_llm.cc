// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/engine_decision_llm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/xxh3.h"
#include "engine/model_runner.h"
#include "execution/step_shape.h"
#include "planner/plan.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {
namespace {

namespace json = base::json;

api::Error DecisionError(int status, std::string message, std::string code = {},
                         std::string param = {}) {
  return {.status = status,
          .type = status >= 500 ? "server_error" : "invalid_request_error",
          .message = std::move(message),
          .param = std::move(param),
          .code = std::move(code)};
}

std::expected<std::string, std::string> ReadFileText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected(std::format("cannot open {}", path.string()));
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof()) return std::unexpected(std::format("failed reading {}", path.string()));
  return ss.str();
}

std::expected<json::Document, std::string> ParseJsonString(std::string_view text) {
  const std::size_t bytes = text.size() + 1;
  const json::Limits limits{
      .max_bytes = bytes, .max_depth = api::kMaxJsonDepth, .max_values = bytes, .max_string_bytes = bytes};
  auto doc = json::Parse(text, limits);
  if (!doc) return std::unexpected(doc.error().ToString());
  return std::move(*doc);
}

// Encodes a trusted template string (prefix/suffix from decision_template.jinja)
// interpreting control/special tokens, while user content uses SpecialTokens::kNone.
std::expected<std::vector<std::int32_t>, std::string> EncodeTrustedTemplate(
    const tokenizer::Tokenizer& tok, std::string_view text) {
  std::vector<std::int32_t> ids;
  const tokenizer::EncodeOptions opts{
      .special = tokenizer::SpecialTokens::kParse, .add_bos_eos = false};
  if (auto ok = tok.Encode(text, opts, ids); !ok) {
    return std::unexpected(std::format("template encode failed: {}", ok.error().ToString()));
  }
  return ids;
}

// Encodes untrusted user text with pure BPE (SpecialTokens::kNone), splitting
// first at every added-token boundary (control and user-defined) so spoofed
// tokens (<|im_end|>, <SPECIAL_100>, <SPECIAL_101>, <think>, <tool_call>, etc.)
// are tokenized as literal text AND BPE merges cannot cross those boundaries
// (matching transformers sanitize_control_tokens=True).
std::expected<std::vector<std::int32_t>, std::string> EncodeUserText(
    const tokenizer::Tokenizer& tok, std::string_view text) {
  std::vector<std::int32_t> ids;
  const tokenizer::EncodeOptions opts{
      .special = tokenizer::SpecialTokens::kNone, .add_bos_eos = false};
  auto spans = tok.AddedTokenSpans(text);
  if (!spans) {
    return std::unexpected(std::format("added-token scan failed: {}", spans.error().ToString()));
  }
  std::size_t pos = 0;
  for (const auto& s : *spans) {
    if (s.offset > pos) {
      if (auto ok = tok.Encode(text.substr(pos, s.offset - pos), opts, ids); !ok) {
        return std::unexpected(std::format("text encode failed: {}", ok.error().ToString()));
      }
    }
    if (auto ok = tok.Encode(text.substr(s.offset, s.length), opts, ids); !ok) {
      return std::unexpected(std::format("text encode failed: {}", ok.error().ToString()));
    }
    pos = s.offset + s.length;
  }
  if (pos < text.size()) {
    if (auto ok = tok.Encode(text.substr(pos), opts, ids); !ok) {
      return std::unexpected(std::format("text encode failed: {}", ok.error().ToString()));
    }
  }
  return ids;
}

// Canonical row bucket rounding to maximize plan cache reuse across request
// lengths while keeping padding bounded.
std::uint32_t PadDecisionRows(std::uint32_t actual, std::uint32_t cap) {
  std::uint32_t step = 512U;
  if (actual <= 512U) {
    step = 64U;
  } else if (actual <= 2048U) {
    step = 128U;
  } else if (actual <= 8192U) {
    step = 256U;
  }
  const std::uint64_t rounded = ((std::uint64_t{actual} + step - 1U) / step) * step;
  if (cap > 0U && rounded > cap) {
    return std::max(actual, cap);
  }
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(rounded, UINT32_MAX));
}

// Canonical selected candidate label row count for head.linear.
std::uint32_t PickDecisionLabelBucket(std::size_t unique_count) {
  if (unique_count == 0U) return 0U;
  if (unique_count <= 64U) return 64U;
  if (unique_count <= 128U) return 128U;
  if (unique_count <= 256U) return 256U;
  return 0U;
}

// Pad a packed wave's vectors to a 64-row (FA2 kBlockM) boundary with owner_id = -1
// dummy rows so no query tile straddles two independent owners.
std::size_t PackedOwnerAlignPad(std::size_t current_rows) {
  constexpr std::size_t kTileM = 64U;
  const std::size_t rem = current_rows % kTileM;
  return rem == 0U ? 0U : (kTileM - rem);
}

void AppendPaddingRows(std::size_t count, std::vector<std::int32_t>& tokens,
                       std::vector<std::int32_t>& positions, std::vector<std::int32_t>& q_tags) {
  for (std::size_t i = 0; i < count; ++i) {
    tokens.push_back(0);
    positions.push_back(0);
    q_tags.push_back(-1);
    q_tags.push_back(-1);
  }
}

}  // namespace

// Canonical output readout bucket rounding (also ensures outputs >= 16 when
// rows >= 16 so narrowed attention stays tile-friendly), capped by rows so
// outputs <= rows always holds.
std::uint32_t LlmDecisionModel::PadDecisionOutputs(std::uint32_t actual, std::uint32_t rows) {
  std::uint32_t padded = actual;
  for (const std::uint32_t b : {16U, 32U, 64U, 128U, 256U, 512U}) {
    if (actual <= b) {
      padded = b;
      break;
    }
  }
  return std::min(padded, rows);
}

LlmDecisionModel::LlmDecisionModel(engine::PagedNode& node, const config::ModelEntry& entry,
                                   const ModelSettings& settings, const config::RuntimeRoles& roles,
                                   int index, LlmBuild build, StartupReaderLoan reader,
                                   std::filesystem::path artifact_dir)
    : Llm(node, entry, settings, roles, index, std::move(build), std::move(reader)),
      artifact_dir_(std::move(artifact_dir)) {
  if (artifact_dir_.empty() && entry.artifact && !entry.artifact->empty()) {
    artifact_dir_ = roles.installed / *entry.artifact;
  }
}

std::uint32_t LlmDecisionModel::step_cap() const {
  const std::uint32_t ctx = usable_context();
  const std::uint32_t mr = max_rows();
  if (ctx == 0) return mr;
  if (mr == 0) return ctx;
  return std::min(ctx, mr);
}

std::size_t LlmDecisionModel::batch_capacity() const {
  std::ignore = EnsureLoaded();
  std::scoped_lock lock(load_mu_);
  return std::max<std::size_t>(std::min<std::size_t>(config_.max_questions, 64U), 1U);
}

std::uint32_t LlmDecisionModel::max_input_tokens() const {
  std::ignore = EnsureLoaded();
  std::scoped_lock lock(load_mu_);
  const std::uint32_t step = step_cap();
  const std::uint32_t cfg = config_.max_input_tokens;
  if (step == 0) return cfg;
  return cfg == 0 ? step : std::min(step, cfg);
}

Status LlmDecisionModel::RecoverInPlace() {
  ClearStateCache();
  return Llm::RecoverInPlace();
}

void LlmDecisionModel::ReleaseCachedState(bool clear_slots) {
  ClearStateCache();
  if (!clear_slots || !has_paged()) return;
  const std::uint32_t total = runner().slots().slots();
  for (std::uint32_t s = 0; s < total; ++s) {
    if (runner().slots().positions(s) != 0) {
      std::ignore = runner().slots().Clear(s);
    }
  }
}

std::expected<void, api::Error> LlmDecisionModel::EnsureLoaded() const {
  std::scoped_lock lock(load_mu_);
  if (loaded_) {
    if (!load_error_.empty()) {
      return std::unexpected(DecisionError(500, load_error_, "server_error"));
    }
    return {};
  }
  if (!has_paged()) {
    return std::unexpected(
        DecisionError(500, std::format("decision model {} is not set up", name()), "server_error"));
  }
  const std::uint32_t vocab = logit_width();
  if (vocab == 0) {
    load_error_ = std::format("decision model {} has zero logit width", name());
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  const auto meta = artifact_dir_ / "meta";
  auto decision_json = ReadFileText(meta / "decision.json");
  if (!decision_json) {
    load_error_ = std::format("missing meta/decision.json: {}", decision_json.error());
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  auto template_jinja = ReadFileText(meta / "decision_template.jinja");
  if (!template_jinja) {
    load_error_ = std::format("missing meta/decision_template.jinja: {}", template_jinja.error());
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  auto cfg = spec::ParseDecisionLmHeadConfig(*decision_json, *template_jinja);
  if (!cfg) {
    load_error_ = std::format("invalid decision config: {}", cfg.error());
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  if (cfg->readout_token_id < 0 || static_cast<std::uint32_t>(cfg->readout_token_id) >= vocab) {
    load_error_ = std::format("readout_token_id {} outside [0, {})", cfg->readout_token_id, vocab);
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  if (cfg->state_end_token_id &&
      (*cfg->state_end_token_id < 0 ||
       static_cast<std::uint32_t>(*cfg->state_end_token_id) >= vocab)) {
    load_error_ =
        std::format("state_end_token_id {} outside [0, {})", *cfg->state_end_token_id, vocab);
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  auto resolved = spec::ResolveDecisionLabels(*cfg, [&](std::string_view label) {
    return EncodeUserText(tokenizer(), label);
  });
  if (!resolved) {
    load_error_ = std::format("failed resolving decision labels: {}", resolved.error());
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  const auto check_ids = [&](std::span<const std::int32_t> ids, std::string_view kind) -> bool {
    for (const std::int32_t id : ids) {
      if (id < 0 || static_cast<std::uint32_t>(id) >= vocab) {
        load_error_ = std::format("{} label token id {} outside [0, {})", kind, id, vocab);
        loaded_ = true;
        return false;
      }
    }
    return true;
  };
  if (!check_ids(resolved->choice, "choice") || !check_ids(resolved->score, "score") ||
      !check_ids(resolved->noul, "noul")) {
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  auto prefix_ids = EncodeTrustedTemplate(tokenizer(), cfg->prompt_template.prefix);
  if (!prefix_ids) {
    load_error_ = prefix_ids.error();
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  auto suffix_ids = EncodeTrustedTemplate(tokenizer(), cfg->prompt_template.suffix);
  if (!suffix_ids) {
    load_error_ = suffix_ids.error();
    loaded_ = true;
    return std::unexpected(DecisionError(500, load_error_, "server_error"));
  }
  true_noul_index_ = 1;
  for (std::size_t i = 0; i < cfg->noul_options.size(); ++i) {
    if (cfg->noul_options[i] == "true") true_noul_index_ = i;
  }
  config_ = std::move(*cfg);
  labels_ = std::move(*resolved);
  prefix_tokens_ = std::move(*prefix_ids);
  suffix_tokens_ = std::move(*suffix_ids);
  loaded_ = true;
  return {};
}

std::expected<void, api::Error> LlmDecisionModel::ValidateRequestRules(
    const api::SystemOneRequest& request, const spec::DecisionLmHeadConfig& cfg,
    spec::DecisionAttentionLayout layout) {
  const std::size_t q_count = request.questions.size();
  if (q_count == 0 || (cfg.max_questions > 0 && q_count > cfg.max_questions)) {
    return std::unexpected(DecisionError(
        400, std::format("question count {} outside [1, {}]", q_count, cfg.max_questions),
        "too_many_questions", "questions"));
  }
  std::uint64_t total_options = 0;
  for (const api::SystemOneQuestion& q : request.questions) {
    std::size_t n = 0;
    if (q.type == api::SystemOneQuestionType::kNoul) {
      if (q.criteria.has_value() && q.true_json.empty()) {
        return std::unexpected(DecisionError(
            400, std::format("{}: noul criteria must be an object or null, not a string", q.id),
            "invalid_criteria", "criteria"));
      }
      n = 2;
    } else if (q.type == api::SystemOneQuestionType::kChoice) {
      if (q.criteria.has_value()) {
        return std::unexpected(DecisionError(
            400, std::format("{}: choice criteria must be an object or array, not a string", q.id),
            "invalid_criteria", "criteria"));
      }
      n = q.options.size();
      if (n < 2) {
        return std::unexpected(DecisionError(
            400, std::format("{}: choice option count {} must be at least 2", q.id, n),
            "invalid_options", "options"));
      }
    } else {
      n = q.options.size();
      if (n < 2) {
        return std::unexpected(DecisionError(
            400, std::format("{}: score level count {} must be at least 2", q.id, n),
            "invalid_options", "criteria"));
      }
    }
    if (cfg.max_options_per_question > 0 && n > cfg.max_options_per_question) {
      return std::unexpected(DecisionError(
          400,
          std::format("{}: option count {} exceeds max_options_per_question {}", q.id, n,
                      cfg.max_options_per_question),
          "too_many_options", "questions"));
    }
    if (cfg.max_total_options > 0) {
      if (layout == spec::DecisionAttentionLayout::kStateSeesOwnQuestion) {
        if (n > cfg.max_total_options) {
          return std::unexpected(DecisionError(
              400,
              std::format("{}: option count {} exceeds max_candidates_per_read {}", q.id, n,
                          cfg.max_total_options),
              "too_many_options", "questions"));
        }
      } else {
        total_options += n;
        if (total_options > cfg.max_total_options) {
          return std::unexpected(DecisionError(
              400,
              std::format("total options {} exceeds max_candidates_per_read {}", total_options,
                          cfg.max_total_options),
              "too_many_options", "questions"));
        }
      }
    }
  }
  return {};
}

std::expected<LlmDecisionModel::PreparedRequest, api::Error> LlmDecisionModel::Prepare(
    const api::SystemOneRequest& request) const {
  if (auto ok = EnsureLoaded(); !ok) return std::unexpected(ok.error());
  if (!request.images.empty()) {
    return std::unexpected(DecisionError(
        400, std::format("model '{}' does not accept images", name()), "unsupported_media",
        "images"));
  }
  if (!request.audio.empty()) {
    return std::unexpected(DecisionError(
        400, std::format("model '{}' does not accept audio", name()), "unsupported_media",
        "audio"));
  }

  PreparedRequest prep;
  prep.layout = config_.attention_layout;
  if (request.decision_attention_layout) {
    const auto parsed = spec::ParseDecisionAttentionLayout(*request.decision_attention_layout);
    if (!parsed) {
      return std::unexpected(DecisionError(
          400,
          std::format("unsupported decision_attention_layout '{}'",
                      *request.decision_attention_layout),
          "invalid_layout", "decision_attention_layout"));
    }
    prep.layout = *parsed;
  }

  if (auto rules = ValidateRequestRules(request, config_, prep.layout); !rules) {
    return std::unexpected(rules.error());
  }
  const std::size_t q_count = request.questions.size();

  // Build state content: `{"state": <python_dumps(state)>` (no trailing '}').
  std::string state_content;
  std::optional<json::Document> state_doc;
  if (request.state_json) {
    auto parsed = ParseJsonString(request.state);
    if (!parsed) {
      return std::unexpected(DecisionError(400, std::format("invalid state JSON: {}", parsed.error()),
                                           "invalid_state", "state"));
    }
    state_doc = std::move(*parsed);
    state_content = spec::BuildDecisionStateContent(state_doc->root());
  } else {
    state_content = "{\"state\": ";
    spec::AppendPythonJsonString(request.state, state_content);
  }
  auto state_body_ids = EncodeUserText(tokenizer(), state_content);
  if (!state_body_ids) {
    return std::unexpected(DecisionError(400, state_body_ids.error(), "tokenize_error", "state"));
  }
  prep.state_ids = prefix_tokens_;
  prep.state_ids.insert(prep.state_ids.end(), state_body_ids->begin(), state_body_ids->end());
  if (config_.state_end_token_id) {
    // Surprise #1 from the golden suite: even state_sees_own_question appends
    // state_end_token_id (101) when non-null in decision.json.
    prep.state_ids.push_back(*config_.state_end_token_id);
  }

  const std::uint32_t max_tok = max_input_tokens();
  std::uint64_t total_suffix_len = 0;

  prep.suffix_ids.reserve(q_count);
  prep.candidate_ids.reserve(q_count);
  prep.question_types.reserve(q_count);
  prep.question_ids.reserve(q_count);
  prep.option_keys.reserve(q_count);

  for (std::size_t qi = 0; qi < q_count; ++qi) {
    const api::SystemOneQuestion& q = request.questions[qi];
    const auto* label_ids = [&]() -> const std::vector<std::int32_t>* {
      switch (q.type) {
        case api::SystemOneQuestionType::kNoul:
          return &labels_.noul;
        case api::SystemOneQuestionType::kChoice:
          return &labels_.choice;
        case api::SystemOneQuestionType::kScore:
          return &labels_.score;
      }
      return nullptr;
    }();
    const auto* label_strs = [&]() -> const std::vector<std::string>* {
      switch (q.type) {
        case api::SystemOneQuestionType::kNoul:
          return &config_.labels.noul;
        case api::SystemOneQuestionType::kChoice:
          return &config_.labels.choice;
        case api::SystemOneQuestionType::kScore:
          return &config_.labels.score;
      }
      return nullptr;
    }();

    std::vector<spec::DecisionOptionSpec> opt_specs;
    std::vector<std::string> opt_keys;
    std::vector<json::Document> meaning_docs;
    std::vector<json::Value> meaning_vals;

    if (q.type == api::SystemOneQuestionType::kNoul) {
      opt_keys = {config_.noul_options[0], config_.noul_options[1]};
      meaning_docs.reserve(2);
      meaning_vals.reserve(2);
      opt_specs.reserve(2);
      for (std::size_t oi = 0; oi < 2; ++oi) {
        const std::string& key = opt_keys[oi];
        const std::string& raw_json = (key == "true") ? q.true_json : q.false_json;
        const std::string_view default_desc = config_.noul_descriptions[oi];
        spec::DecisionOptionSpec spec_opt{.code = (*label_strs)[oi], .label = key};
        if (!raw_json.empty()) {
          // Explicit criteria provided (including explicit `null` -> "meaning": null).
          auto doc = ParseJsonString(raw_json);
          if (!doc) {
            return std::unexpected(
                DecisionError(400, std::format("{}: invalid noul criteria JSON", q.id),
                              "invalid_criteria", "criteria"));
          }
          meaning_docs.push_back(std::move(*doc));
          meaning_vals.push_back(meaning_docs.back().root());
          spec_opt.meaning_json = &meaning_vals.back();
        } else {
          spec_opt.meaning = default_desc;
        }
        opt_specs.push_back(spec_opt);
      }
    } else if (q.type == api::SystemOneQuestionType::kChoice) {
      const std::size_t n = q.options.size();
      if (n < 2 || n > label_ids->size()) {
        return std::unexpected(DecisionError(
            400,
            std::format("{}: choice option count {} outside [2, {}]", q.id, n, label_ids->size()),
            "invalid_options", "options"));
      }
      opt_keys = q.options;
      meaning_docs.reserve(n);
      meaning_vals.reserve(n);
      opt_specs.reserve(n);
      for (std::size_t oi = 0; oi < n; ++oi) {
        spec::DecisionOptionSpec spec_opt{.code = (*label_strs)[oi], .label = opt_keys[oi]};
        if (oi < q.option_json.size() && !q.option_json[oi].empty()) {
          auto doc = ParseJsonString(q.option_json[oi]);
          if (!doc) {
            return std::unexpected(
                DecisionError(400, std::format("{}: invalid option JSON", q.id),
                              "invalid_options", "options"));
          }
          meaning_docs.push_back(std::move(*doc));
          meaning_vals.push_back(meaning_docs.back().root());
          spec_opt.meaning_json = &meaning_vals.back();
        } else if (oi < q.option_descriptions.size()) {
          spec_opt.meaning = q.option_descriptions[oi];
        }
        opt_specs.push_back(spec_opt);
      }
    } else {
      // Score: 0-based level keys matching DecisionAnswers / decision_utils.py.
      const std::size_t n = q.options.size();
      if (n < 2 || n > label_ids->size()) {
        return std::unexpected(DecisionError(
            400,
            std::format("{}: score level count {} outside [2, {}]", q.id, n, label_ids->size()),
            "invalid_options", "criteria"));
      }
      meaning_docs.reserve(n);
      meaning_vals.reserve(n);
      opt_specs.reserve(n);
      opt_keys.reserve(n);
      for (std::size_t oi = 0; oi < n; ++oi) {
        opt_keys.push_back(std::to_string(oi));
        spec::DecisionOptionSpec spec_opt{.code = (*label_strs)[oi], .label = opt_keys.back()};
        if (oi < q.option_json.size() && !q.option_json[oi].empty()) {
          auto doc = ParseJsonString(q.option_json[oi]);
          if (!doc) {
            return std::unexpected(
                DecisionError(400, std::format("{}: invalid score level JSON", q.id),
                              "invalid_options", "criteria"));
          }
          meaning_docs.push_back(std::move(*doc));
          meaning_vals.push_back(meaning_docs.back().root());
          spec_opt.meaning_json = &meaning_vals.back();
        } else {
          spec_opt.meaning = q.options[oi];
        }
        opt_specs.push_back(spec_opt);
      }
    }

    std::string q_suffix_text;
    if (q.instructions_json) {
      auto inst_doc = ParseJsonString(*q.instructions_json);
      if (!inst_doc) {
        return std::unexpected(
            DecisionError(400, std::format("{}: invalid instructions JSON", q.id),
                          "invalid_instructions", "instructions"));
      }
      q_suffix_text = spec::BuildDecisionQuestionSuffix(inst_doc->root(), opt_specs);
    } else {
      const std::string_view inst = q.instructions ? std::string_view(*q.instructions)
                                                   : std::string_view(q.prompt);
      q_suffix_text = spec::BuildDecisionQuestionSuffix(inst, opt_specs);
    }

    auto q_body_ids = EncodeUserText(tokenizer(), q_suffix_text);
    if (!q_body_ids) {
      return std::unexpected(DecisionError(400, q_body_ids.error(), "tokenize_error", "questions"));
    }
    q_body_ids->insert(q_body_ids->end(), suffix_tokens_.begin(), suffix_tokens_.end());
    if (q_body_ids->empty() || q_body_ids->back() != config_.readout_token_id) {
      return std::unexpected(
          DecisionError(500, "decision suffix did not end with readout_token_id", "server_error"));
    }

    const std::uint64_t single_read_len = prep.state_ids.size() + q_body_ids->size();
    if (single_read_len > max_tok) {
      return std::unexpected(DecisionError(
          400,
          std::format("question '{}' read length {} exceeds max_input_tokens {}", q.id,
                      single_read_len, max_tok),
          "context_length_exceeded", "questions"));
    }
    total_suffix_len += q_body_ids->size();

    std::vector<std::int32_t> cands(label_ids->begin(),
                                    label_ids->begin() + static_cast<std::ptrdiff_t>(opt_keys.size()));
    prep.suffix_ids.push_back(std::move(*q_body_ids));
    prep.candidate_ids.push_back(std::move(cands));
    prep.question_types.push_back(q.type);
    prep.question_ids.push_back(q.id);
    prep.option_keys.push_back(std::move(opt_keys));
  }

  if (prep.layout == spec::DecisionAttentionLayout::kStateSeesOwnQuestion) {
    prep.input_tokens = static_cast<std::uint32_t>(
        (prep.state_ids.size() * q_count) + total_suffix_len);
  } else if (prep.layout == spec::DecisionAttentionLayout::kStateSeesAllQuestions) {
    const std::uint64_t packed_len = prep.state_ids.size() + total_suffix_len;
    if (packed_len > max_tok) {
      return std::unexpected(DecisionError(
          400,
          std::format("packed input length {} exceeds max_input_tokens {}", packed_len, max_tok),
          "context_length_exceeded", "questions"));
    }
    if (q_count > kMaxDecisionOutputRows) {
      return std::unexpected(DecisionError(
          400,
          std::format("question count {} exceeds single-pass output row cap {}", q_count,
                      kMaxDecisionOutputRows),
          "too_many_questions", "questions"));
    }
    prep.input_tokens = static_cast<std::uint32_t>(packed_len);
  } else {
    // state_sees_no_questions splits across waves automatically in Decide()
    // when state + all questions exceed max_step or kMaxDecisionOutputRows.
    prep.input_tokens = static_cast<std::uint32_t>(prep.state_ids.size() + total_suffix_len);
  }
  return prep;
}

std::uint64_t LlmDecisionModel::HashState(std::span<const std::int32_t> state_ids) const {
  base::Xxh3 h;
  h.Update(std::as_bytes(state_ids));
  const std::uint64_t v = h.Finish64();
  return v == 0 ? 1ULL : v;
}

std::optional<std::uint32_t> LlmDecisionModel::FindCachedState(
    std::span<const std::int32_t> state_ids) {
  const std::uint64_t h = HashState(state_ids);
  for (auto it = state_cache_.begin(); it != state_cache_.end(); ++it) {
    if (it->hash == h && it->state_len == state_ids.size() &&
        std::equal(it->state_ids.begin(), it->state_ids.end(), state_ids.begin())) {
      const std::uint32_t slot = it->slot;
      if (runner().slots().positions(slot) == it->state_len) {
        state_cache_.splice(state_cache_.begin(), state_cache_, it);
        return slot;
      }
      state_cache_.erase(it);
      return std::nullopt;
    }
  }
  return std::nullopt;
}

std::uint32_t LlmDecisionModel::PickScratchSlot() const { return 0U; }

std::uint32_t LlmDecisionModel::PickCacheSlot() {
  const std::uint32_t total = runner().slots().slots();
  if (total <= 1) return 0U;
  // Reserve slot 0 for scratch (own_question / all_questions / multi-state batches).
  std::vector<bool> used(total, false);
  used[0] = true;
  for (const auto& entry : state_cache_) {
    if (entry.slot < total) used[entry.slot] = true;
  }
  for (std::uint32_t s = 1; s < total; ++s) {
    if (!used[s]) return s;
  }
  const std::uint32_t evicted = state_cache_.back().slot;
  state_cache_.pop_back();
  return evicted;
}

void LlmDecisionModel::StoreCachedState(std::uint32_t slot, std::vector<std::int32_t> state_ids) {
  InvalidateSlot(slot);
  const auto len = static_cast<std::uint32_t>(state_ids.size());
  const std::uint64_t h = HashState(state_ids);
  state_cache_.push_front({.hash = h, .state_ids = std::move(state_ids), .slot = slot, .state_len = len});
}

void LlmDecisionModel::InvalidateSlot(std::uint32_t slot) {
  std::erase_if(state_cache_, [slot](const CachedState& e) { return e.slot == slot; });
}

std::expected<std::vector<std::vector<float>>, api::Error> LlmDecisionModel::RunDecisionStep(
    std::uint32_t slot, std::uint32_t past, std::span<const std::int32_t> state_history,
    std::span<const std::int32_t> tokens, std::span<const std::int32_t> positions,
    std::span<const std::int32_t> output_rows, std::span<const std::int32_t> q_tags,
    std::span<const std::int32_t> cell_tags, std::uint32_t read_cells,
    std::span<const std::span<const std::int32_t>> wave_candidates, std::uint32_t row_cap) {
  const auto actual_rows = static_cast<std::uint32_t>(tokens.size());
  const auto actual_outputs = static_cast<std::uint32_t>(output_rows.size());
  const std::uint32_t vocab = logit_width();
  if (actual_rows == 0 || actual_outputs == 0 || vocab == 0 ||
      wave_candidates.size() != actual_outputs) {
    return std::unexpected(
        DecisionError(500, "decision step has invalid rows/outputs/vocab/candidates", "server_error"));
  }
  if (actual_outputs > kMaxDecisionOutputRows) {
    return std::unexpected(DecisionError(
        500,
        std::format("decision step output count {} exceeds cap {}", actual_outputs,
                    kMaxDecisionOutputRows),
        "server_error"));
  }

  // Canonical (rows, outputs) padding (dummy rows carry owner_id = -1;
  // dummy readout rows repeat output_rows[0] and are ignored on extraction).
  const std::uint32_t max_rows_cap =
      row_cap > 0U ? std::min(row_cap, read_cells > past ? read_cells - past : actual_rows)
                   : (read_cells > past ? read_cells - past : actual_rows);
  const std::uint32_t rows = PadDecisionRows(actual_rows, max_rows_cap);
  const std::uint32_t outputs = PadDecisionOutputs(actual_outputs, rows);

  std::vector<std::int32_t> padded_tokens;
  std::vector<std::int32_t> padded_positions;
  std::vector<std::int32_t> padded_q_tags;
  std::span<const std::int32_t> run_tokens = tokens;
  std::span<const std::int32_t> run_positions = positions;
  std::span<const std::int32_t> run_q_tags = q_tags;
  if (rows > actual_rows) {
    const std::size_t pad = rows - actual_rows;
    padded_tokens.assign(tokens.begin(), tokens.end());
    padded_positions.assign(positions.begin(), positions.end());
    padded_q_tags.assign(q_tags.begin(), q_tags.end());
    AppendPaddingRows(pad, padded_tokens, padded_positions, padded_q_tags);
    run_tokens = padded_tokens;
    run_positions = padded_positions;
    run_q_tags = padded_q_tags;
  }

  std::vector<std::int32_t> padded_output_rows;
  std::span<const std::int32_t> run_output_rows = output_rows;
  if (outputs > actual_outputs) {
    padded_output_rows.assign(output_rows.begin(), output_rows.end());
    padded_output_rows.resize(outputs, output_rows.front());
    run_output_rows = padded_output_rows;
  }

  // Deduplicate candidate label token IDs across all questions in this wave so
  // head.linear gathers only unique label rows instead of streaming the full
  // vocabulary matrix.
  std::vector<std::int32_t> unique_labels;
  std::vector<std::vector<std::uint32_t>> cand_label_indices(actual_outputs);
  bool label_ids_ok = true;
  for (std::uint32_t r = 0; r < actual_outputs; ++r) {
    const auto cands = wave_candidates[r];
    cand_label_indices[r].reserve(cands.size());
    for (const std::int32_t tok_id : cands) {
      if (tok_id < 0 || static_cast<std::uint32_t>(tok_id) >= vocab) {
        return std::unexpected(DecisionError(
            500, std::format("candidate label token id {} outside [0, {})", tok_id, vocab),
            "server_error"));
      }
      const auto it = std::ranges::find(unique_labels, tok_id);
      if (it != unique_labels.end()) {
        cand_label_indices[r].push_back(static_cast<std::uint32_t>(it - unique_labels.begin()));
      } else {
        cand_label_indices[r].push_back(static_cast<std::uint32_t>(unique_labels.size()));
        unique_labels.push_back(tok_id);
      }
    }
  }
  const std::uint32_t label_count =
      runner().head_supports_label_gather(0) ? PickDecisionLabelBucket(unique_labels.size()) : 0U;
  if (label_count == 0U) label_ids_ok = false;
  std::vector<std::int32_t> padded_labels;
  if (label_ids_ok) {
    padded_labels = unique_labels;
    padded_labels.resize(label_count, 0);
  }

  // Bug #1 fix: on warm hits (past > 0), step_transaction.cc requires
  // work[0].history to hold the owner's full [0, past + rows) token sequence.
  std::vector<std::int32_t> full_history;
  std::span<const std::int32_t> run_history = run_tokens;
  if (past > 0U) {
    if (state_history.size() < past) {
      return std::unexpected(
          DecisionError(500, "decision warm hit missing cached state token history", "server_error"));
    }
    full_history.reserve(std::size_t{past} + run_tokens.size());
    full_history.insert(full_history.end(), state_history.begin(),
                        state_history.begin() + static_cast<std::ptrdiff_t>(past));
    full_history.insert(full_history.end(), run_tokens.begin(), run_tokens.end());
    run_history = full_history;
  }

  engine::PagedNode* const node = paged_node();
  const auto stream = paged().stream();
  struct RequestGuard {
    engine::PagedNode* node = nullptr;
    std::uint32_t stream = 0;
    bool opened = false;
    RequestGuard(engine::PagedNode* n, std::uint32_t s) : node(n), stream(s) {}
    RequestGuard(const RequestGuard&) = delete;
    RequestGuard& operator=(const RequestGuard&) = delete;
    ~RequestGuard() {
      if (opened && node != nullptr && node->InRequest(stream)) {
        std::ignore = node->EndRequest(stream);
      }
    }
  } guard{node, stream};

  const auto prepare_request = [&]() -> std::expected<void, api::Error> {
    const std::array<std::uint32_t, 1> active_slots{slot};
    if (auto selected = runner().slots().SelectSlots(active_slots); !selected) {
      return std::unexpected(DecisionError(
          500, std::format("failed to select decision slot {}: {}", slot, selected.error()),
          "server_error"));
    }
    if (node != nullptr) {
      if (node->InRequest(stream)) {
        if (auto refreshed = node->RefreshRequest(stream, request_closure()); !refreshed) {
          return std::unexpected(DecisionError(
              500, std::format("failed to refresh decision request: {}", refreshed.error()),
              "server_error"));
        }
      } else {
        if (auto begun =
                node->BeginRequest(stream, request_closure(), std::format("{} decision", name()));
            !begun) {
          return std::unexpected(DecisionError(
              500, std::format("failed to begin decision request: {}", begun.error()),
              "server_error"));
        }
        guard.opened = true;
      }
    }
    if (past == 0U && runner().slots().positions(slot) != 0U) {
      if (auto cleared = runner().slots().Clear(slot); !cleared) {
        return std::unexpected(DecisionError(
            500, std::format("failed to clear decision slot {}: {}", slot, cleared.error()),
            "server_error"));
      }
    }
    return {};
  };

  if (auto ok = prepare_request(); !ok) return std::unexpected(ok.error());

  planner::StepShape shape{};
  shape.stage = 0;
  shape.phase = planner::Phase::kPrefill;
  shape.read_align = 256U;
  shape.segments.push_back({.slot = static_cast<std::uint8_t>(slot),
                            .rows = rows,
                            .past = past,
                            .read_cells = read_cells,
                            .outputs = outputs,
                            .want_head = true,
                            .greedy = false,
                            .decision = true,
                            .label_count = label_ids_ok ? label_count : 0U});

  std::array<engine::SegmentWork, 1> work{};
  work[0].tokens = run_tokens;
  work[0].history = run_history;
  work[0].positions = run_positions;
  work[0].output_rows = run_output_rows;
  work[0].q_tags = run_q_tags;
  work[0].cell_tags = cell_tags;
  if (label_ids_ok) {
    work[0].label_ids = padded_labels;
  }

  const engine::StepRequest req{.shape = shape, .work = work, .advance = false, .ahead = {}};

  // Bug #2 fix: if VRAM is tight on discrete GPUs (12/16 GiB) and RunStep fails
  // with capacity_refused, evict LRU cached states (clearing their KV backing)
  // and retry cleanly instead of failing with HTTP 500.
  std::vector<std::uint32_t> evicted_victims;
  auto already_evicted = [&](std::uint32_t s) {
    return std::ranges::find(evicted_victims, s) != evicted_victims.end();
  };
  auto evict_one_lru = [&]() -> std::expected<bool, api::Error> {
    auto close_and_clear = [&](std::uint32_t victim) -> std::expected<void, api::Error> {
      if (guard.opened && node != nullptr && node->InRequest(stream)) {
        if (auto ended = node->EndRequest(stream); !ended) {
          return std::unexpected(DecisionError(
              500,
              std::format("failed to end decision request before evicting slot {}: {}", victim,
                          ended.error()),
              "server_error"));
        }
        guard.opened = false;
      }
      if (auto cleared = runner().slots().ClearIdle(victim, /*may_write=*/false); !cleared) {
        if (auto forced = runner().slots().Clear(victim); !forced) {
          return std::unexpected(DecisionError(
              500,
              std::format("failed to clear evicted decision slot {}: {} (idle: {})", victim,
                          forced.error(), cleared.error()),
              "server_error"));
        }
      }
      return {};
    };
    for (auto it = state_cache_.end(); it != state_cache_.begin();) {
      --it;
      if (it->slot == slot || already_evicted(it->slot)) continue;
      const std::uint32_t victim = it->slot;
      state_cache_.erase(it);
      evicted_victims.push_back(victim);
      if (auto ok = close_and_clear(victim); !ok) return std::unexpected(ok.error());
      return true;
    }
    const std::uint32_t total = runner().slots().slots();
    for (std::uint32_t s = 0; s < total; ++s) {
      if (s == slot || already_evicted(s)) continue;
      if (runner().slots().positions(s) == 0U && runner().slots().used_bytes(s) == 0U) continue;
      evicted_victims.push_back(s);
      if (auto ok = close_and_clear(s); !ok) return std::unexpected(ok.error());
      return true;
    }
    return false;
  };

  auto ran = runner().RunStep(req);
  while (!ran && ran.error().clean &&
         (ran.error().capacity_refused || ran.error().state_refused)) {
    auto evicted = evict_one_lru();
    if (!evicted) return std::unexpected(evicted.error());
    if (!*evicted) break;
    if (auto ok = prepare_request(); !ok) return std::unexpected(ok.error());
    ran = runner().RunStep(req);
  }
  if (!ran) {
    return std::unexpected(
        DecisionError(500, std::format("decision forward pass failed: {}", ran.error().what),
                      "server_error"));
  }
  if (ran->outputs.empty()) {
    return std::unexpected(
        DecisionError(500, "decision forward pass returned no outputs", "server_error"));
  }
  const std::uint32_t out_width = label_ids_ok ? label_count : vocab;
  const engine::HostBuffer& buf = ran->outputs[0];
  const std::size_t expected_bytes = static_cast<std::size_t>(outputs) * out_width * sizeof(float);
  if (buf.size() < expected_bytes) {
    return std::unexpected(DecisionError(
        500, std::format("decision output buffer too small: {} < {}", buf.size(), expected_bytes),
        "server_error"));
  }
  // Extract ONLY each question's candidate label logits immediately.
  std::vector<std::vector<float>> cand_out(actual_outputs);
  for (std::uint32_t r = 0; r < actual_outputs; ++r) {
    const auto cands = wave_candidates[r];
    cand_out[r].resize(cands.size());
    const std::byte* row_bytes =
        buf.data() + (static_cast<std::size_t>(r) * out_width * sizeof(float));
    for (std::size_t ci = 0; ci < cands.size(); ++ci) {
      const std::size_t col = label_ids_ok ? cand_label_indices[r][ci]
                                           : static_cast<std::size_t>(cands[ci]);
      float val = 0.0F;
      std::memcpy(&val, row_bytes + (col * sizeof(float)), sizeof(float));
      if (!std::isfinite(val)) {
        return std::unexpected(
            DecisionError(500, "decision forward pass produced non-finite logits", "server_error"));
      }
      cand_out[r][ci] = val;
    }
  }
  return cand_out;
}

std::expected<api::SystemOneResult, api::Error> LlmDecisionModel::ScoreCandidateLogits(
    std::string_view model_name, const api::SystemOneRequest& req, const PreparedRequest& prep,
    const spec::DecisionLmHeadConfig& cfg, std::size_t true_noul_index,
    std::span<const std::span<const float>> q_candidate_logits) {
  if (q_candidate_logits.size() != prep.question_ids.size()) {
    return std::unexpected(
        DecisionError(500, "decision question/logit count mismatch", "server_error"));
  }
  api::SystemOneResult out;
  out.model = std::string(model_name);
  out.usage.prompt_tokens = prep.input_tokens;
  out.usage.completion_tokens = 0;
  out.answers.reserve(prep.question_ids.size());
  for (std::size_t qi = 0; qi < prep.question_ids.size(); ++qi) {
    const auto q_type = prep.question_types[qi];
    const double temp = [&] {
      switch (q_type) {
        case api::SystemOneQuestionType::kNoul:
          return cfg.temperature.noul;
        case api::SystemOneQuestionType::kChoice:
          return cfg.temperature.choice;
        case api::SystemOneQuestionType::kScore:
          return cfg.temperature.score;
      }
      return 1.0;
    }();
    const double inv_temp = (temp > 0.0) ? (1.0 / temp) : 1.0;
    const auto& cands = prep.candidate_ids[qi];
    const auto logits = q_candidate_logits[qi];
    const std::size_t n = cands.size();
    if (n == 0 || logits.size() != n) {
      return std::unexpected(
          DecisionError(500, "decision candidate/logit length mismatch", "server_error"));
    }

    api::SystemOneAnswer a;
    a.question_id = prep.question_ids[qi];
    a.type = q_type;
    std::vector<double> scaled(n);
    double max_l = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
      const float raw = logits[i];
      if (!std::isfinite(raw)) {
        return std::unexpected(
            DecisionError(500, "decision forward pass produced non-finite logits", "server_error"));
      }
      const double s = static_cast<double>(raw) * inv_temp;
      if (!std::isfinite(s)) {
        return std::unexpected(
            DecisionError(500, "decision temperature scaling produced non-finite logit",
                          "server_error"));
      }
      scaled[i] = s;
      max_l = std::max(max_l, s);
    }
    double sum = 0.0;
    a.probabilities.resize(n, 0.0);
    a.probabilities_in_request_order = true;
    for (std::size_t i = 0; i < n; ++i) {
      a.probabilities[i] = std::exp(scaled[i] - max_l);
      sum += a.probabilities[i];
    }
    if (!(sum > 0.0 && std::isfinite(sum))) {
      return std::unexpected(
          DecisionError(500, "decision softmax produced non-finite sum", "server_error"));
    }
    for (double& p : a.probabilities) p /= sum;
    const auto top = std::ranges::max_element(a.probabilities) - a.probabilities.begin();
    a.top_probability = a.probabilities[static_cast<std::size_t>(top)];
    const double uniform = 1.0 / static_cast<double>(n);

    switch (q_type) {
      case api::SystemOneQuestionType::kNoul: {
        const std::size_t ti = std::min(true_noul_index, n - 1);
        a.noul_probability = a.probabilities[ti];
        a.noul_true = *a.noul_probability >= 0.5;
        a.confidence = std::clamp((a.top_probability - 0.5) / 0.5, 0.0, 1.0);
        break;
      }
      case api::SystemOneQuestionType::kChoice:
        a.choice_answer = prep.option_keys[qi][static_cast<std::size_t>(top)];
        a.confidence =
            n > 1 ? std::clamp((a.top_probability - uniform) / (1.0 - uniform), 0.0, 1.0) : 1.0;
        break;
      case api::SystemOneQuestionType::kScore: {
        double mean = 0.0;
        double spread = 0.0;
        double uniform_mad = 0.0;
        const auto mode = static_cast<double>(top);
        for (std::size_t i = 0; i < n; ++i) {
          const auto lvl = static_cast<double>(i);
          mean += lvl * a.probabilities[i];
          spread += a.probabilities[i] * std::abs(lvl - mode);
          uniform_mad += std::abs(lvl - ((static_cast<double>(n) - 1.0) / 2.0));
        }
        uniform_mad /= static_cast<double>(n);
        a.score_value = mean;
        a.confidence = uniform_mad > 0.0 ? std::max(0.0, 1.0 - (spread / uniform_mad)) : 1.0;
        a.legend = req.questions[qi].options;
        break;
      }
    }
    out.answers.push_back(std::move(a));
  }
  return out;
}

std::expected<std::vector<api::SystemOneResult>, api::Error> LlmDecisionModel::Decide(
    std::span<const api::SystemOneRequest* const> requests,
    std::span<const PreparedRequest* const> prepared, const std::function<bool()>& go_on) {
  if (auto ok = EnsureLoaded(); !ok) return std::unexpected(ok.error());
  if (requests.size() != prepared.size()) {
    return std::unexpected(
        DecisionError(500, "decision request/prepared size mismatch", "server_error"));
  }
  if (requests.empty()) return std::vector<api::SystemOneResult>{};

  const std::uint32_t ctx = usable_context();
  const std::uint32_t max_step = step_cap();
  if (max_step == 0) {
    return std::unexpected(
        DecisionError(500, "decision runner has zero step capacity", "server_error"));
  }
  const auto check_cancelled = [&]() -> std::expected<void, api::Error> {
    if (go_on && !go_on()) {
      return std::unexpected(DecisionError(499, "decision cancelled", "cancelled"));
    }
    return {};
  };
  const auto build_wave_cands =
      [&](std::span<const std::pair<std::size_t, std::size_t>> wave_refs) {
        std::vector<std::span<const std::int32_t>> cands;
        cands.reserve(wave_refs.size());
        for (const auto [ri, qi] : wave_refs) {
          cands.emplace_back(prepared[ri]->candidate_ids[qi]);
        }
        return cands;
      };

  // Collect per-(req, q) logit vectors.
  std::vector<std::vector<std::vector<float>>> collected(requests.size());
  for (std::size_t ri = 0; ri < requests.size(); ++ri) {
    collected[ri].resize(prepared[ri]->question_ids.size());
  }

  // Group identical (kStateSeesNoQuestions, state_ids) requests together for
  // intra-batch state deduplication and LRU shared-state KV cache reuse.
  struct NoQGroup {
    std::uint64_t hash = 0;
    std::vector<std::size_t> req_indices;
  };
  std::vector<NoQGroup> no_q_groups;
  std::vector<std::size_t> packed_reqs;

  for (std::size_t ri = 0; ri < requests.size(); ++ri) {
    const PreparedRequest& p = *prepared[ri];
    if (p.layout == spec::DecisionAttentionLayout::kStateSeesNoQuestions) {
      const std::uint64_t h = HashState(p.state_ids);
      bool merged = false;
      for (auto& g : no_q_groups) {
        if (g.hash == h) {
          const auto& rep = *prepared[g.req_indices.front()];
          if (rep.state_ids == p.state_ids) {
            g.req_indices.push_back(ri);
            merged = true;
            break;
          }
        }
      }
      if (!merged) no_q_groups.push_back({.hash = h, .req_indices = {ri}});
    } else {
      packed_reqs.push_back(ri);
    }
  }

  // Helper to run one cold or warm single-state kStateSeesNoQuestions group.
  auto run_no_q_group = [&](const NoQGroup& g) -> std::expected<void, api::Error> {
    if (auto ok = check_cancelled(); !ok) return ok;
    const auto& state_ids = prepared[g.req_indices.front()]->state_ids;
    const auto state_len = static_cast<std::uint32_t>(state_ids.size());

    std::vector<std::pair<std::size_t, std::size_t>> q_refs;
    std::uint64_t total_q_tokens = 0;
    for (const std::size_t ri : g.req_indices) {
      for (std::size_t qi = 0; qi < prepared[ri]->suffix_ids.size(); ++qi) {
        q_refs.emplace_back(ri, qi);
        total_q_tokens += prepared[ri]->suffix_ids[qi].size();
      }
    }

    auto run_warm_waves = [&](std::uint32_t slot,
                              std::size_t next) -> std::expected<void, api::Error> {
      const std::uint32_t warm_ctx_room =
          ctx > 0 ? (ctx > state_len ? ctx - state_len : 0U) : max_step;
      const std::uint32_t warm_row_cap = std::min(max_step, warm_ctx_room);
      if (warm_row_cap == 0) {
        return std::unexpected(DecisionError(
            400,
            std::format("state length {} leaves no context room for questions (ctx={})", state_len,
                        ctx),
            "context_length_exceeded", "state"));
      }
      while (next < q_refs.size()) {
        if (auto ok = check_cancelled(); !ok) return ok;
        std::vector<std::int32_t> tokens;
        std::vector<std::int32_t> positions;
        std::vector<std::int32_t> output_rows;
        std::vector<std::int32_t> q_tags;
        std::vector<std::pair<std::size_t, std::size_t>> wave_refs;
        std::int32_t q_id = 0;
        while (next < q_refs.size()) {
          const auto [ri, qi] = q_refs[next];
          const auto& sfx = prepared[ri]->suffix_ids[qi];
          if (!wave_refs.empty() && (tokens.size() + sfx.size() > warm_row_cap ||
                                     output_rows.size() >= kMaxDecisionOutputRows)) {
            break;
          }
          if (sfx.size() > warm_row_cap) {
            return std::unexpected(DecisionError(
                400,
                std::format("question suffix length {} exceeds remaining context capacity {}",
                            sfx.size(), warm_row_cap),
                "context_length_exceeded", "questions"));
          }
          for (std::size_t k = 0; k < sfx.size(); ++k) {
            tokens.push_back(sfx[k]);
            positions.push_back(static_cast<std::int32_t>(state_len + k));
            q_tags.push_back(0);
            q_tags.push_back(q_id);
          }
          output_rows.push_back(static_cast<std::int32_t>(tokens.size() - 1));
          wave_refs.emplace_back(ri, qi);
          ++q_id;
          ++next;
        }
        const std::uint64_t total_cells_needed = std::uint64_t{state_len} + tokens.size();
        if (total_cells_needed > std::numeric_limits<std::uint32_t>::max()) {
          return std::unexpected(
              DecisionError(400, "decision read cell count overflows uint32",
                            "context_length_exceeded", "questions"));
        }
        const std::uint32_t read_cells = execution::ReadCellsFor(
            static_cast<std::uint32_t>(total_cells_needed), 256U, 0U, ctx);
        if (total_cells_needed > read_cells) {
          return std::unexpected(DecisionError(
              400,
              std::format("state + wave length {} exceeds context read_cells {}",
                          total_cells_needed, read_cells),
              "context_length_exceeded", "questions"));
        }
        std::vector<std::int32_t> cell_tags(std::size_t{read_cells} * 2U, -1);
        for (std::uint32_t c = 0; c < state_len; ++c) {
          cell_tags[(std::size_t{c} * 2U) + 0U] = 0;
          cell_tags[(std::size_t{c} * 2U) + 1U] = -1;
        }
        for (std::size_t k = 0; k < tokens.size(); ++k) {
          const std::size_t c = state_len + k;
          cell_tags[(c * 2U) + 0U] = q_tags[(k * 2U) + 0U];
          cell_tags[(c * 2U) + 1U] = q_tags[(k * 2U) + 1U];
        }
        const auto wave_cands = build_wave_cands(wave_refs);
        auto ran = RunDecisionStep(slot, state_len, state_ids, tokens, positions, output_rows,
                                   q_tags, cell_tags, read_cells, wave_cands, warm_row_cap);
        if (!ran) return std::unexpected(ran.error());
        for (std::size_t w = 0; w < wave_refs.size(); ++w) {
          collected[wave_refs[w].first][wave_refs[w].second] = std::move((*ran)[w]);
        }
      }
      return {};
    };

    auto cached_slot = FindCachedState(state_ids);
    if (cached_slot) {
      // Warm hit: bind cached [0, S) State KV (past = S), run ONLY question suffixes!
      ++state_cache_hits_;
      return run_warm_waves(*cached_slot, 0U);
    }

    // Cold miss: run [S, first_wave] in one forward pass (weights stream once!)
    // writing uncontaminated [0, S) State KV, commit SetPositions(slot, S),
    // and execute any remaining waves as warm hits on `slot`.
    ++state_cache_misses_;
    const std::uint32_t slot = PickCacheSlot();
    InvalidateSlot(slot);
    std::vector<std::int32_t> tokens;
    std::vector<std::int32_t> positions;
    std::vector<std::int32_t> output_rows;
    std::vector<std::int32_t> q_tags;
    std::vector<std::pair<std::size_t, std::size_t>> wave_refs;
    const std::size_t reserve_q =
        std::min<std::size_t>(static_cast<std::size_t>(total_q_tokens),
                              max_step > state_len ? max_step - state_len : 0U);
    tokens.reserve(state_len + reserve_q);
    positions.reserve(state_len + reserve_q);
    q_tags.reserve((state_len + reserve_q) * 2U);
    for (std::uint32_t i = 0; i < state_len; ++i) {
      tokens.push_back(state_ids[i]);
      positions.push_back(static_cast<std::int32_t>(i));
      q_tags.push_back(0);
      q_tags.push_back(-1);
    }
    std::size_t next = 0;
    std::int32_t q_id = 0;
    while (next < q_refs.size()) {
      const auto [ri, qi] = q_refs[next];
      const auto& sfx = prepared[ri]->suffix_ids[qi];
      if (!wave_refs.empty() && (tokens.size() + sfx.size() > max_step ||
                                 output_rows.size() >= kMaxDecisionOutputRows)) {
        break;
      }
      if (state_len + sfx.size() > max_step) {
        return std::unexpected(DecisionError(
            400,
            std::format("state + question ({}) exceeds runner max_step ({})",
                        state_len + sfx.size(), max_step),
            "context_length_exceeded", "questions"));
      }
      for (std::size_t k = 0; k < sfx.size(); ++k) {
        tokens.push_back(sfx[k]);
        positions.push_back(static_cast<std::int32_t>(state_len + k));
        q_tags.push_back(0);
        q_tags.push_back(q_id);
      }
      output_rows.push_back(static_cast<std::int32_t>(tokens.size() - 1));
      wave_refs.emplace_back(ri, qi);
      ++q_id;
      ++next;
    }
    const std::uint32_t read_cells =
        execution::ReadCellsFor(static_cast<std::uint32_t>(tokens.size()), 256U, 0U, ctx);
    if (tokens.size() > read_cells) {
      return std::unexpected(DecisionError(
          400,
          std::format("state + wave length {} exceeds context read_cells {}", tokens.size(),
                      read_cells),
          "context_length_exceeded", "questions"));
    }
    std::vector<std::int32_t> cell_tags(std::size_t{read_cells} * 2U, -1);
    std::copy(q_tags.begin(), q_tags.end(), cell_tags.begin());
    const auto wave_cands = build_wave_cands(wave_refs);
    auto ran = RunDecisionStep(slot, 0U, {}, tokens, positions, output_rows, q_tags, cell_tags,
                               read_cells, wave_cands, max_step);
    if (!ran) return std::unexpected(ran.error());
    for (std::size_t w = 0; w < wave_refs.size(); ++w) {
      collected[wave_refs[w].first][wave_refs[w].second] = std::move((*ran)[w]);
    }
    // Commit [0, S) State KV so subsequent warm hits (and overflow waves) skip state prefill!
    if (auto pos_ok = runner().slots().SetPositions(slot, state_len); pos_ok) {
      StoreCachedState(slot, state_ids);
    } else if (next < q_refs.size()) {
      return std::unexpected(DecisionError(
          500, std::format("failed to commit decision state cache slot {}: {}", slot, pos_ok.error()),
          "server_error"));
    }
    if (next < q_refs.size()) {
      return run_warm_waves(slot, next);
    }
    return {};
  };

  // Pack multiple distinct cold kStateSeesNoQuestions groups together when
  // there are >= 2 distinct uncached groups (weights stream ONCE per batch!).
  std::vector<std::size_t> cold_multi;
  for (std::size_t gi = 0; gi < no_q_groups.size(); ++gi) {
    if (FindCachedState(prepared[no_q_groups[gi].req_indices.front()]->state_ids)) {
      if (auto ok = run_no_q_group(no_q_groups[gi]); !ok) return std::unexpected(ok.error());
    } else {
      const auto& g = no_q_groups[gi];
      std::size_t g_len = prepared[g.req_indices.front()]->state_ids.size();
      std::size_t g_q = 0;
      for (const std::size_t ri : g.req_indices) {
        g_q += prepared[ri]->suffix_ids.size();
        for (const auto& sfx : prepared[ri]->suffix_ids) g_len += sfx.size();
      }
      if (g_len > max_step || g_q > kMaxDecisionOutputRows) {
        // Split oversized single-state group into cold prefill + warm waves.
        if (auto ok = run_no_q_group(g); !ok) return std::unexpected(ok.error());
      } else {
        cold_multi.push_back(gi);
      }
    }
  }
  if (cold_multi.size() == 1) {
    if (auto ok = run_no_q_group(no_q_groups[cold_multi.front()]); !ok) {
      return std::unexpected(ok.error());
    }
  } else if (cold_multi.size() > 1) {
    // Pack distinct cold states into one joined forward pass (owner_id = 0..B-1)
    // on scratch slot 0 so weights stream once across the batch.
    std::size_t next_g = 0;
    while (next_g < cold_multi.size()) {
      if (auto ok = check_cancelled(); !ok) return std::unexpected(ok.error());
      std::vector<std::int32_t> tokens;
      std::vector<std::int32_t> positions;
      std::vector<std::int32_t> output_rows;
      std::vector<std::int32_t> q_tags;
      std::vector<std::pair<std::size_t, std::size_t>> wave_refs;
      std::int32_t owner_id = 0;
      while (next_g < cold_multi.size()) {
        const auto& g = no_q_groups[cold_multi[next_g]];
        const auto& state_ids = prepared[g.req_indices.front()]->state_ids;
        std::size_t g_len = state_ids.size();
        std::size_t g_q = 0;
        for (const std::size_t ri : g.req_indices) {
          g_q += prepared[ri]->suffix_ids.size();
          for (const auto& sfx : prepared[ri]->suffix_ids) g_len += sfx.size();
        }
        const std::size_t align_pad = owner_id > 0 ? PackedOwnerAlignPad(tokens.size()) : 0U;
        if (owner_id > 0 && (tokens.size() + align_pad + g_len > max_step ||
                             output_rows.size() + g_q > kMaxDecisionOutputRows)) {
          break;
        }
        AppendPaddingRows(align_pad, tokens, positions, q_tags);
        const auto state_len = static_cast<std::uint32_t>(state_ids.size());
        for (std::uint32_t i = 0; i < state_len; ++i) {
          tokens.push_back(state_ids[i]);
          positions.push_back(static_cast<std::int32_t>(i));
          q_tags.push_back(owner_id);
          q_tags.push_back(-1);
        }
        std::int32_t q_id = 0;
        for (const std::size_t ri : g.req_indices) {
          for (std::size_t qi = 0; qi < prepared[ri]->suffix_ids.size(); ++qi) {
            const auto& sfx = prepared[ri]->suffix_ids[qi];
            for (std::size_t k = 0; k < sfx.size(); ++k) {
              tokens.push_back(sfx[k]);
              positions.push_back(static_cast<std::int32_t>(state_len + k));
              q_tags.push_back(owner_id);
              q_tags.push_back(q_id);
            }
            output_rows.push_back(static_cast<std::int32_t>(tokens.size() - 1));
            wave_refs.emplace_back(ri, qi);
            ++q_id;
          }
        }
        ++owner_id;
        ++next_g;
      }
      const std::uint32_t slot = PickScratchSlot();
      InvalidateSlot(slot);
      const std::uint32_t read_cells =
          execution::ReadCellsFor(static_cast<std::uint32_t>(tokens.size()), 256U, 0U, ctx);
      if (tokens.size() > read_cells) {
        return std::unexpected(DecisionError(
            400,
            std::format("decision wave length {} exceeds context read_cells {}", tokens.size(),
                        read_cells),
            "context_length_exceeded", "questions"));
      }
      std::vector<std::int32_t> cell_tags(std::size_t{read_cells} * 2U, -1);
      std::copy(q_tags.begin(), q_tags.end(), cell_tags.begin());
      const auto wave_cands = build_wave_cands(wave_refs);
      auto ran = RunDecisionStep(slot, 0U, {}, tokens, positions, output_rows, q_tags, cell_tags,
                                 read_cells, wave_cands, max_step);
      if (!ran) return std::unexpected(ran.error());
      for (std::size_t w = 0; w < wave_refs.size(); ++w) {
        collected[wave_refs[w].first][wave_refs[w].second] = std::move((*ran)[w]);
      }
    }
  }

  // Pack all state_sees_own_question and state_sees_all_questions requests into
  // joined waves (owner_id isolates every independent read/request).
  if (!packed_reqs.empty()) {
    struct Unit {
      std::size_t req_idx = 0;
      std::optional<std::size_t> q_idx;  // set for state_sees_own_question
      std::size_t len = 0;
      std::size_t outputs = 0;
    };
    std::vector<Unit> units;
    for (const std::size_t ri : packed_reqs) {
      const PreparedRequest& p = *prepared[ri];
      if (p.layout == spec::DecisionAttentionLayout::kStateSeesOwnQuestion) {
        for (std::size_t qi = 0; qi < p.suffix_ids.size(); ++qi) {
          units.push_back({.req_idx = ri,
                           .q_idx = qi,
                           .len = p.state_ids.size() + p.suffix_ids[qi].size(),
                           .outputs = 1U});
        }
      } else {
        std::size_t len = p.state_ids.size();
        for (const auto& sfx : p.suffix_ids) len += sfx.size();
        units.push_back(
            {.req_idx = ri, .q_idx = std::nullopt, .len = len, .outputs = p.suffix_ids.size()});
      }
    }
    std::size_t next_u = 0;
    while (next_u < units.size()) {
      if (auto ok = check_cancelled(); !ok) return std::unexpected(ok.error());
      std::vector<std::int32_t> tokens;
      std::vector<std::int32_t> positions;
      std::vector<std::int32_t> output_rows;
      std::vector<std::int32_t> q_tags;
      std::vector<std::pair<std::size_t, std::size_t>> wave_refs;
      std::int32_t owner_id = 0;
      while (next_u < units.size()) {
        const Unit& u = units[next_u];
        const std::size_t align_pad = owner_id > 0 ? PackedOwnerAlignPad(tokens.size()) : 0U;
        if (owner_id > 0 && (tokens.size() + align_pad + u.len > max_step ||
                             output_rows.size() + u.outputs > kMaxDecisionOutputRows)) {
          break;
        }
        AppendPaddingRows(align_pad, tokens, positions, q_tags);
        if (u.len > max_step) {
          return std::unexpected(DecisionError(
              400, std::format("decision read length {} exceeds max_rows {}", u.len, max_step),
              "context_length_exceeded", "questions"));
        }
        if (u.outputs > kMaxDecisionOutputRows) {
          return std::unexpected(DecisionError(
              400,
              std::format("decision read outputs {} exceed output row cap {}", u.outputs,
                          kMaxDecisionOutputRows),
              "too_many_questions", "questions"));
        }
        const PreparedRequest& p = *prepared[u.req_idx];
        const auto state_len = static_cast<std::uint32_t>(p.state_ids.size());
        if (u.q_idx) {
          // state_sees_own_question: full bidirectional within (S + Q_q), zero cross-read leakage.
          const std::size_t qi = *u.q_idx;
          const auto& sfx = p.suffix_ids[qi];
          for (std::uint32_t i = 0; i < state_len; ++i) {
            tokens.push_back(p.state_ids[i]);
            positions.push_back(static_cast<std::int32_t>(i));
            q_tags.push_back(owner_id);
            q_tags.push_back(-2);
          }
          for (std::size_t k = 0; k < sfx.size(); ++k) {
            tokens.push_back(sfx[k]);
            positions.push_back(static_cast<std::int32_t>(state_len + k));
            q_tags.push_back(owner_id);
            q_tags.push_back(-2);
          }
          output_rows.push_back(static_cast<std::int32_t>(tokens.size() - 1));
          wave_refs.emplace_back(u.req_idx, qi);
        } else {
          // state_sees_all_questions: state has (owner_id, -2), question q has (owner_id, q).
          for (std::uint32_t i = 0; i < state_len; ++i) {
            tokens.push_back(p.state_ids[i]);
            positions.push_back(static_cast<std::int32_t>(i));
            q_tags.push_back(owner_id);
            q_tags.push_back(-2);
          }
          for (std::size_t qi = 0; qi < p.suffix_ids.size(); ++qi) {
            const auto& sfx = p.suffix_ids[qi];
            for (std::size_t k = 0; k < sfx.size(); ++k) {
              tokens.push_back(sfx[k]);
              positions.push_back(static_cast<std::int32_t>(state_len + k));
              q_tags.push_back(owner_id);
              q_tags.push_back(static_cast<std::int32_t>(qi));
            }
            output_rows.push_back(static_cast<std::int32_t>(tokens.size() - 1));
            wave_refs.emplace_back(u.req_idx, qi);
          }
        }
        ++owner_id;
        ++next_u;
      }
      const std::uint32_t slot = PickScratchSlot();
      InvalidateSlot(slot);
      const std::uint32_t read_cells =
          execution::ReadCellsFor(static_cast<std::uint32_t>(tokens.size()), 256U, 0U, ctx);
      if (tokens.size() > read_cells) {
        return std::unexpected(DecisionError(
            400,
            std::format("decision wave length {} exceeds context read_cells {}", tokens.size(),
                        read_cells),
            "context_length_exceeded", "questions"));
      }
      std::vector<std::int32_t> cell_tags(std::size_t{read_cells} * 2U, -1);
      std::copy(q_tags.begin(), q_tags.end(), cell_tags.begin());
      const auto wave_cands = build_wave_cands(wave_refs);
      auto ran = RunDecisionStep(slot, 0U, {}, tokens, positions, output_rows, q_tags, cell_tags,
                                 read_cells, wave_cands, max_step);
      if (!ran) return std::unexpected(ran.error());
      for (std::size_t w = 0; w < wave_refs.size(); ++w) {
        collected[wave_refs[w].first][wave_refs[w].second] = std::move((*ran)[w]);
      }
    }
  }

  std::vector<api::SystemOneResult> results;
  results.reserve(requests.size());
  for (std::size_t ri = 0; ri < requests.size(); ++ri) {
    std::vector<std::span<const float>> views;
    views.reserve(collected[ri].size());
    for (const auto& v : collected[ri]) views.emplace_back(v);
    auto scored =
        ScoreCandidateLogits(name(), *requests[ri], *prepared[ri], config_, true_noul_index_, views);
    if (!scored) return std::unexpected(scored.error());
    results.push_back(std::move(*scored));
  }
  return results;
}

std::expected<api::SystemOneResult, api::Error> LlmDecisionModel::DecideOne(
    const api::SystemOneRequest& request) {
  auto prep = Prepare(request);
  if (!prep) return std::unexpected(prep.error());
  const std::array reqs{&request};
  const std::array preps{&*prep};
  auto out = Decide(reqs, preps);
  if (!out) return std::unexpected(out.error());
  return std::move(out->front());
}

}  // namespace llmp::runtime
