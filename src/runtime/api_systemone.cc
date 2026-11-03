// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "runtime/api.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::ChargeParser;
using detail::Ignored;

}  // namespace

std::expected<SystemOneRequest, Error> ParseSystemOneRequest(std::string_view body,
                                                             RequestMemory* memory) {
  MemoryCharge charge;
  if (memory != nullptr) {
    const std::uint64_t working =
        std::uint64_t{json::ParseWorkingBytes(body)} + (std::uint64_t{2} * body.size());
    if (!charge.Add(*memory, working)) {
      return std::unexpected(MemoryRefusal(*memory, working, "the request body"));
    }
  }
  const std::size_t bytes = std::min<std::size_t>(body.size(), config::kMaxBodyCeiling);
  const json::Limits limits{.max_bytes = static_cast<std::size_t>(config::kMaxBodyCeiling),
                            .max_depth = kMaxJsonDepth,
                            .max_values = bytes + 1,
                            .max_string_bytes = bytes + 1};
  auto document = json::Parse(body, limits);
  if (!document) {
    return Bad(std::format("the body is not valid JSON: {}", document.error().ToString()));
  }
  const json::Value root = document->root();
  if (!root.is_object()) {
    return Bad("the body must be a JSON object");
  }
  SystemOneRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_state = false;
  std::optional<json::Value> questions_node;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "state") {
      has_state = true;
      if (v.is_string()) {
        request.state = std::string(v.string());
      } else {
        json::AppendValue(v, request.state);
      }
    } else if (key == "questions") {
      questions_node = v;
    } else if (key == "stream") {
      if (!v.is_bool()) {
        return Bad("stream must be a boolean", "stream");
      }
      if (v.boolean()) {
        return Bad("streaming is not supported on /v1/systemone", "stream");
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    return Bad("model is required", "model");
  }
  if (!has_state) {
    return Bad("state is required", "state");
  }
  if (!questions_node) {
    return Bad("questions is required", "questions");
  }
  if (!questions_node->is_object() && !questions_node->is_array()) {
    return Bad("questions must be an object or an array", "questions");
  }
  if (questions_node->size() == 0) {
    return Bad("questions must not be empty", "questions");
  }

  std::set<std::string> seen_ids;
  for (std::size_t i = 0; i < questions_node->size(); ++i) {
    std::string_view q_id_sv;
    json::Value q_val =
        questions_node->is_object() ? questions_node->member(i) : questions_node->at(i);
    if (questions_node->is_object()) {
      q_id_sv = questions_node->key(i);
    } else {
      if (!q_val.is_object()) {
        return Bad("question element must be an object", "questions");
      }
      auto id_node = q_val.find("id");
      if (!id_node || !id_node->is_string()) {
        return Bad("question id is required and must be a string", "questions");
      }
      q_id_sv = id_node->string();
    }

    if (q_id_sv.empty()) {
      return Bad("question id must not be empty", "questions");
    }
    std::string q_id(q_id_sv);
    if (!seen_ids.insert(q_id).second) {
      return Bad(std::format("duplicate question id: {}", q_id), "questions");
    }
    if (!q_val.is_object()) {
      return Bad("question must be an object", "questions");
    }

    SystemOneQuestion q;
    q.id = std::move(q_id);
    std::optional<std::string_view> type_sv;
    std::optional<json::Value> criteria_node;
    std::optional<json::Value> options_node;
    std::optional<json::Value> legend_node;

    for (std::size_t m = 0; m < q_val.size(); ++m) {
      const std::string_view key = q_val.key(m);
      const json::Value val = q_val.member(m);
      if (key == "id") {
        // already handled
      } else if (key == "type" || key == "kind") {
        if (!val.is_string()) {
          return Bad("question type must be a string", "type");
        }
        type_sv = val.string();
      } else if (key == "prompt" || key == "question" || key == "text") {
        if (!val.is_null() && !val.is_string()) {
          return Bad("question prompt must be a string", "questions");
        }
        if (val.is_string()) {
          q.prompt = std::string(val.string());
        }
      } else if (key == "instructions") {
        if (!val.is_null() && !val.is_string()) {
          return Bad("question instructions must be a string", "questions");
        }
        if (val.is_string()) {
          q.instructions = std::string(val.string());
        }
      } else if (key == "criteria") {
        if (!val.is_null()) {
          criteria_node = val;
        }
      } else if (key == "options") {
        options_node = val;
      } else if (key == "legend") {
        legend_node = val;
      } else if (key == "levels") {
        if (val.is_integer()) {
          auto lvl = val.int64();
          if (lvl && *lvl >= 2 && *lvl <= 10) {
            q.levels = static_cast<std::uint32_t>(*lvl);
          } else {
            return Bad("levels must be an integer between 2 and 10", "levels");
          }
        } else {
          return Bad("levels must be an integer between 2 and 10", "levels");
        }
      } else {
        ignored.Add(std::format("questions.{}.", q.id), key);
      }
    }

    if (!type_sv || *type_sv == "noul" || *type_sv == "boolean" || *type_sv == "bool") {
      q.type = SystemOneQuestionType::kNoul;
    } else if (*type_sv == "choice" || *type_sv == "multiple_choice") {
      q.type = SystemOneQuestionType::kChoice;
    } else if (*type_sv == "score" || *type_sv == "scale" || *type_sv == "rating") {
      q.type = SystemOneQuestionType::kScore;
    } else {
      return Bad(std::format("unsupported question type: {}", *type_sv), "type");
    }

    if (q.type == SystemOneQuestionType::kNoul) {
      if (criteria_node) {
        if (criteria_node->is_string()) {
          q.criteria = std::string(criteria_node->string());
        } else if (criteria_node->is_object()) {
          for (std::size_t ci = 0; ci < criteria_node->size(); ++ci) {
            const std::string_view ckey = criteria_node->key(ci);
            const json::Value cval = criteria_node->member(ci);
            if (!cval.is_string()) {
              return Bad("noul criteria object values must be strings", "criteria");
            }
            if (ckey == "true") {
              q.criteria = std::string(cval.string());
            } else if (ckey == "false") {
              q.false_criteria = std::string(cval.string());
            } else {
              return Bad(std::format("unsupported noul criteria key: {}", ckey), "criteria");
            }
          }
        } else {
          return Bad("noul question criteria must be a string or an object", "criteria");
        }
      }
      q.options = {"false", "true"};
    } else if (q.type == SystemOneQuestionType::kChoice) {
      if (criteria_node && criteria_node->is_string()) {
        q.criteria = std::string(criteria_node->string());
      }
      if (!options_node && criteria_node && criteria_node->is_object()) {
        const std::size_t num_opts = criteria_node->size();
        if (num_opts < 2 || num_opts > kMaxSystemOneOptions) {
          return Bad(std::format("choice options must have between 2 and {} elements",
                                 kMaxSystemOneOptions),
                     "criteria");
        }
        std::set<std::string> seen_opts;
        for (std::size_t opt_idx = 0; opt_idx < num_opts; ++opt_idx) {
          const std::string_view opt_key = criteria_node->key(opt_idx);
          const json::Value opt_val = criteria_node->member(opt_idx);
          if (opt_key.empty() || !opt_val.is_string() || opt_val.string().empty()) {
            return Bad("choice criteria keys and descriptions must be non-empty strings",
                       "criteria");
          }
          std::string opt_id(opt_key);
          if (!seen_opts.insert(opt_id).second) {
            return Bad(std::format("duplicate choice option: {}", opt_id), "criteria");
          }
          q.options.push_back(std::move(opt_id));
          q.option_descriptions.push_back(std::string(opt_val.string()));
        }
      } else {
        const auto& arr_node =
            options_node
                ? options_node
                : (criteria_node && criteria_node->is_array() ? criteria_node : std::nullopt);
        if (!arr_node || !arr_node->is_array()) {
          return Bad("choice question requires an options array or criteria object", "options");
        }
        const std::size_t num_opts = arr_node->size();
        if (num_opts < 2 || num_opts > kMaxSystemOneOptions) {
          return Bad(std::format("choice options must have between 2 and {} elements",
                                 kMaxSystemOneOptions),
                     "options");
        }
        std::set<std::string> seen_opts;
        for (std::size_t opt_idx = 0; opt_idx < num_opts; ++opt_idx) {
          const json::Value opt_val = arr_node->at(opt_idx);
          std::string opt_id;
          std::string opt_desc;
          if (opt_val.is_string() && !opt_val.string().empty()) {
            opt_id = std::string(opt_val.string());
            opt_desc = opt_id;
          } else if (opt_val.is_object()) {
            auto id_f = opt_val.find("id");
            if (!id_f) id_f = opt_val.find("name");
            auto desc_f = opt_val.find("description");
            if (!desc_f) desc_f = opt_val.find("criteria");
            if (!id_f || !id_f->is_string() || id_f->string().empty()) {
              return Bad("choice option object requires a non-empty string id", "options");
            }
            opt_id = std::string(id_f->string());
            opt_desc = (desc_f && desc_f->is_string() && !desc_f->string().empty())
                           ? std::string(desc_f->string())
                           : opt_id;
          } else {
            return Bad("choice options must be non-empty strings or option objects", "options");
          }
          if (!seen_opts.insert(opt_id).second) {
            return Bad(std::format("duplicate choice option: {}", opt_id), "options");
          }
          q.options.push_back(std::move(opt_id));
          q.option_descriptions.push_back(std::move(opt_desc));
        }
      }
      if (criteria_node && criteria_node->is_object() && options_node) {
        // When both options array and criteria object are present, apply descriptions by id.
        for (std::size_t opt_idx = 0; opt_idx < q.options.size(); ++opt_idx) {
          if (auto desc_v = criteria_node->find(q.options[opt_idx]);
              desc_v && desc_v->is_string() && !desc_v->string().empty()) {
            if (q.option_descriptions.size() <= opt_idx) {
              q.option_descriptions.resize(q.options.size());
            }
            q.option_descriptions[opt_idx] = std::string(desc_v->string());
          }
        }
      }
    } else if (q.type == SystemOneQuestionType::kScore) {
      if (criteria_node && criteria_node->is_string()) {
        q.criteria = std::string(criteria_node->string());
      } else if (criteria_node && !criteria_node->is_array()) {
        return Bad("score question criteria must be a string or an array", "criteria");
      }
      const auto& list_node =
          legend_node
              ? legend_node
              : (options_node
                     ? options_node
                     : (criteria_node && criteria_node->is_array() ? criteria_node : std::nullopt));
      if (list_node) {
        if (!list_node->is_array()) {
          return Bad("score legend/options must be an array", "legend");
        }
        const std::size_t num_lvls = list_node->size();
        if (num_lvls < 2 || num_lvls > 10) {
          return Bad("score levels must be between 2 and 10", "legend");
        }
        if (q.levels && *q.levels != num_lvls) {
          return Bad("levels count must match legend/options array length", "levels");
        }
        q.levels = static_cast<std::uint32_t>(num_lvls);
        for (std::size_t lvl_idx = 0; lvl_idx < num_lvls; ++lvl_idx) {
          const json::Value lvl_val = list_node->at(lvl_idx);
          if (!lvl_val.is_string() || lvl_val.string().empty()) {
            return Bad("score legend/options elements must be non-empty strings", "legend");
          }
          q.options.push_back(std::string(lvl_val.string()));
        }
      } else if (q.levels) {
        for (std::uint32_t lvl = 1; lvl <= *q.levels; ++lvl) {
          q.options.push_back(std::to_string(lvl));
        }
      } else {
        return Bad("score question requires levels (2..10) or a legend/options/criteria array",
                   "levels");
      }
    }

    request.questions.push_back(std::move(q));
  }

  const std::uint64_t total_needed =
      std::uint64_t{json::ParseWorkingBytes(body)} + RequestBytes(request);
  if (total_needed > charge.bytes()) {
    if (auto err = ChargeParser(memory, charge, total_needed - charge.bytes(),
                                "the parsed systemone request")) {
      return std::unexpected(*err);
    }
  }
  return request;
}

SystemOneAnswer EvaluateSystemOneQuestion(const SystemOneQuestion& question,
                                          std::span<const double> option_logits) {
  SystemOneAnswer answer;
  answer.question_id = question.id;
  answer.type = question.type;
  const std::size_t n = option_logits.size();
  if (n == 0) {
    return answer;
  }

  double max_logit = -std::numeric_limits<double>::infinity();
  for (double x : option_logits) {
    if (x > max_logit) {
      max_logit = x;
    }
  }

  double sum_exp = 0.0;
  answer.probabilities.resize(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double e = std::exp(option_logits[i] - max_logit);
    answer.probabilities[i] = e;
    sum_exp += e;
  }

  if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
    for (std::size_t i = 0; i < n; ++i) {
      answer.probabilities[i] /= sum_exp;
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      answer.probabilities[i] = 1.0 / static_cast<double>(n);
    }
  }

  std::size_t best_idx = 0;
  double top_p = -1.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (answer.probabilities[i] > top_p) {
      top_p = answer.probabilities[i];
      best_idx = i;
    }
  }
  answer.top_probability = top_p;

  if (question.type == SystemOneQuestionType::kNoul) {
    const double p_true = (n >= 2) ? answer.probabilities[1] : answer.probabilities[0];
    answer.noul_true = (p_true >= 0.5);
    answer.confidence = std::clamp((answer.top_probability - 0.5) / 0.5, 0.0, 1.0);
  } else if (question.type == SystemOneQuestionType::kChoice) {
    if (best_idx < question.options.size()) {
      answer.choice_answer = question.options[best_idx];
    }
    if (n > 1) {
      const double unif = 1.0 / static_cast<double>(n);
      answer.confidence = std::clamp((answer.top_probability - unif) / (1.0 - unif), 0.0, 1.0);
    } else {
      answer.confidence = 1.0;
    }
  } else if (question.type == SystemOneQuestionType::kScore) {
    answer.legend = question.options;
    double mu = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      mu += static_cast<double>(i + 1) * answer.probabilities[i];
    }
    answer.score_value = mu;
    double mad = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      mad += answer.probabilities[i] * std::abs(static_cast<double>(i + 1) - mu);
    }
    if (n > 1) {
      const double max_mad = static_cast<double>(n - 1) / 2.0;
      answer.confidence = std::clamp(1.0 - (mad / max_mad), 0.0, 1.0);
    } else {
      answer.confidence = 1.0;
    }
  }

  return answer;
}

SystemOneRenderedPrompt RenderSystemOnePrompt(const SystemOneRequest& request) {
  SystemOneRenderedPrompt prompt;
  prompt.state_span.first = prompt.text.size();
  prompt.text += request.state;
  prompt.state_span.second = prompt.text.size();

  for (const SystemOneQuestion& q : request.questions) {
    prompt.text += "\n\nQuestion " + q.id + ": ";
    const std::size_t q_start = prompt.text.size();
    if (!q.prompt.empty()) {
      prompt.text += q.prompt;
    }
    if (q.instructions && !q.instructions->empty()) {
      if (prompt.text.size() > q_start) {
        prompt.text += "\n";
      }
      prompt.text += *q.instructions;
    }
    if (q.criteria && !q.criteria->empty()) {
      if (prompt.text.size() > q_start) {
        prompt.text += "\n";
      }
      prompt.text += *q.criteria;
    }
    if (prompt.text.size() == q_start) {
      prompt.text += q.id;
    }
    const std::size_t q_end = prompt.text.size();
    prompt.question_spans.push_back({q_start, q_end});

    std::vector<std::pair<std::size_t, std::size_t>> opt_spans;
    for (const std::string& opt : q.options) {
      prompt.text += "\nOption: ";
      const std::size_t opt_start = prompt.text.size();
      prompt.text += opt;
      const std::size_t opt_end = prompt.text.size();
      opt_spans.push_back({opt_start, opt_end});
    }
    prompt.option_spans.push_back(std::move(opt_spans));
  }

  return prompt;
}

std::string SystemOneJson(std::string_view id, std::string_view model,
                          const SystemOneResult& result) {
  std::string out;
  out.reserve(512 + result.answers.size() * 128);
  out += "{\"id\":";
  json::AppendQuoted(id, out);
  out += ",\"model\":";
  json::AppendQuoted(model, out);
  out += ",\"answers\":[";
  for (std::size_t i = 0; i < result.answers.size(); ++i) {
    if (i > 0) {
      out += ",";
    }
    const auto& ans = result.answers[i];
    out += "{\"id\":";
    json::AppendQuoted(ans.question_id, out);
    out += ",\"type\":";
    switch (ans.type) {
      case SystemOneQuestionType::kNoul:
        out += "\"noul\"";
        break;
      case SystemOneQuestionType::kChoice:
        out += "\"choice\"";
        break;
      case SystemOneQuestionType::kScore:
        out += "\"score\"";
        break;
    }
    out += std::format(",\"confidence\":{:.6f},\"top_probability\":{:.6f},\"probabilities\":[",
                       ans.confidence, ans.top_probability);
    for (std::size_t j = 0; j < ans.probabilities.size(); ++j) {
      if (j > 0) {
        out += ",";
      }
      out += std::format("{:.6f}", ans.probabilities[j]);
    }
    out += "]";
    if (ans.type == SystemOneQuestionType::kNoul) {
      const bool val = ans.noul_true.value_or(false);
      out += std::format(",\"value\":{},\"answer\":{}", val ? "true" : "false",
                         val ? "true" : "false");
    } else if (ans.type == SystemOneQuestionType::kChoice) {
      if (ans.choice_answer) {
        out += ",\"value\":";
        json::AppendQuoted(*ans.choice_answer, out);
        out += ",\"answer\":";
        json::AppendQuoted(*ans.choice_answer, out);
      }
    } else if (ans.type == SystemOneQuestionType::kScore) {
      if (ans.score_value) {
        out +=
            std::format(",\"value\":{:.4f},\"answer\":{:.4f}", *ans.score_value, *ans.score_value);
      }
      out += ",\"legend\":[";
      for (std::size_t j = 0; j < ans.legend.size(); ++j) {
        if (j > 0) {
          out += ",";
        }
        json::AppendQuoted(ans.legend[j], out);
      }
      out += "]";
    }
    out += "}";
  }
  out += "],\"usage\":";
  out += std::format(
      R"({{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}})",
      result.usage.prompt_tokens, result.usage.completion_tokens,
      std::uint64_t{result.usage.prompt_tokens} + std::uint64_t{result.usage.completion_tokens});
  out += "}";
  return out;
}

}  // namespace llmp::runtime::api
