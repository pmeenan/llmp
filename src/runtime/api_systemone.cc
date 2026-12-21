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
#include "base/media.h"
#include "chat/media_intake.h"
#include "runtime/api.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::ChargeParser;
using detail::Ignored;

bool HasNonFiniteNumber(json::Value v) {
  if (v.is_number() && !v.is_integer()) {
    const auto d = v.float64();
    return !d || !std::isfinite(*d);
  }
  if (v.is_array()) {
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (HasNonFiniteNumber(v.at(i))) return true;
    }
    return false;
  }
  if (v.is_object()) {
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (HasNonFiniteNumber(v.member(i))) return true;
    }
    return false;
  }
  return false;
}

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
      if (HasNonFiniteNumber(v)) {
        return Bad("state must not contain non-finite numbers", "state");
      }
      has_state = true;
      if (v.is_string()) {
        request.state = std::string(v.string());
      } else {
        json::AppendValue(v, request.state);
        request.state_json = true;
      }
    } else if (key == "questions") {
      questions_node = v;
    } else if (key == "images") {
      // Upstream's record images (slice P1c), as Jev and llama.cpp's
      // /v1/systemone take them: base64 data URLs (or raw base64), each
      // decoded here within the request memory; remote URLs are refused
      // (D-014). Their pixels are bounded where they are decoded, by memory
      // and the record's length (D-102): no count or size cap here.
      if (v.is_null()) continue;
      if (!v.is_array()) return Bad("images must be an array of data URLs", "images");
      request.images.reserve(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        const json::Value item = v.at(i);
        if (!item.is_string() || item.string().empty())
          return Bad(std::format("images[{}] must be a base64 data URL", i), "images");
        const std::string_view value = item.string();
        const auto comma = value.find(',');
        const std::string_view payload =
            comma == std::string_view::npos ? value : value.substr(comma + 1);
        if (auto err = ChargeParser(memory, charge, base::Base64DecodedByteBound(payload),
                                    "a decision image"))
          return std::unexpected(*err);
        auto parsed = chat::ParseMediaSource(value, "image/png", 0, false);
        if (!parsed || parsed->bytes.empty())
          return Bad(std::format("images[{}] is not a base64 image{}{}", i, parsed ? "" : ": ",
                                 parsed ? std::string() : parsed.error()),
                     "images");
        if (!parsed->media_type.starts_with("image/"))
          return Bad(std::format("images[{}] is {}, not an image", i, parsed->media_type),
                     "images");
        request.images.push_back(
            {.media_type = std::move(parsed->media_type), .bytes = std::move(parsed->bytes)});
      }
    } else if (key == "audio") {
      // Upstream's Clef-Omni record audio: base64 data URLs (or raw base64),
      // each decoded here within request memory; remote URLs are refused
      // (D-014). Models without an audio encoder refuse non-empty audio at
      // Prepare() with HTTP 400.
      if (v.is_null()) continue;
      if (!v.is_array()) return Bad("audio must be an array of data URLs", "audio");
      request.audio.reserve(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        const json::Value item = v.at(i);
        if (!item.is_string() || item.string().empty())
          return Bad(std::format("audio[{}] must be a base64 data URL", i), "audio");
        const std::string_view value = item.string();
        const auto comma = value.find(',');
        const std::string_view payload =
            comma == std::string_view::npos ? value : value.substr(comma + 1);
        if (auto err = ChargeParser(memory, charge, base::Base64DecodedByteBound(payload),
                                    "a decision audio clip"))
          return std::unexpected(*err);
        auto parsed = chat::ParseMediaSource(value, "audio/wav", 0, false);
        if (!parsed || parsed->bytes.empty())
          return Bad(std::format("audio[{}] is not a base64 audio clip{}{}", i, parsed ? "" : ": ",
                                 parsed ? std::string() : parsed.error()),
                     "audio");
        if (!parsed->media_type.starts_with("audio/"))
          return Bad(std::format("audio[{}] is {}, not audio", i, parsed->media_type), "audio");
        request.audio.push_back(
            {.media_type = std::move(parsed->media_type), .bytes = std::move(parsed->bytes)});
      }
    } else if (key == "videos") {
      // Upstream's record videos: not served yet (P5's video input); an
      // empty list is no video.
      if (v.is_null() || (v.is_array() && v.size() == 0)) continue;
      return Bad("videos are not supported on /v1/systemone yet", "videos", "unsupported_media");
    } else if (key == "decision_attention_layout") {
      if (!v.is_null()) {
        if (!v.is_string() || v.string().empty()) {
          return Bad("decision_attention_layout must be a non-empty string",
                     "decision_attention_layout");
        }
        request.decision_attention_layout = std::string(v.string());
      }
    } else if (key == "read_kwargs") {
      if (!v.is_null()) {
        if (!v.is_object()) {
          return Bad("read_kwargs must be an object", "read_kwargs");
        }
        for (std::size_t ri = 0; ri < v.size(); ++ri) {
          const std::string_view rkey = v.key(ri);
          const json::Value rval = v.member(ri);
          if (rkey == "decision_attention_layout") {
            if (!rval.is_null()) {
              if (!rval.is_string() || rval.string().empty()) {
                return Bad("read_kwargs.decision_attention_layout must be a non-empty string",
                           "read_kwargs");
              }
              if (!request.decision_attention_layout) {
                request.decision_attention_layout = std::string(rval.string());
              }
            }
          } else {
            ignored.Add("read_kwargs.", rkey);
          }
        }
      }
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
    const std::string_view fallback = DefaultModelScope::Current();
    if (!fallback.empty()) {
      request.model = std::string(fallback);
      has_model = true;
    } else {
      return Bad("model is required", "model");
    }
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
        if (HasNonFiniteNumber(val)) {
          return Bad("question instructions must not contain non-finite numbers", "instructions");
        }
        if (val.is_string()) {
          q.instructions = std::string(val.string());
        } else if (val.is_object() || val.is_array()) {
          q.instructions_json.emplace();
          json::AppendValue(val, *q.instructions_json);
        } else if (!val.is_null()) {
          return Bad("question instructions must be a string, an object or an array", "questions");
        }
      } else if (key == "criteria") {
        if (HasNonFiniteNumber(val)) {
          return Bad("question criteria must not contain non-finite numbers", "criteria");
        }
        if (!val.is_null()) {
          criteria_node = val;
        }
      } else if (key == "options") {
        if (HasNonFiniteNumber(val)) {
          return Bad("question options must not contain non-finite numbers", "options");
        }
        options_node = val;
      } else if (key == "legend") {
        if (HasNonFiniteNumber(val)) {
          return Bad("question legend must not contain non-finite numbers", "legend");
        }
        legend_node = val;
      } else if (key == "levels") {
        if (val.is_integer()) {
          auto lvl = val.int64();
          // A count, not descriptions (no level list is made of it): any
          // positive 32-bit count; what serves it reads the criteria.
          if (lvl && *lvl >= 1 && std::cmp_less_equal(*lvl, UINT32_MAX)) {
            q.levels = static_cast<std::uint32_t>(*lvl);
          } else {
            return Bad("levels must be a positive integer", "levels");
          }
        } else {
          return Bad("levels must be a positive integer", "levels");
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
            if (cval.is_number() || cval.is_bool()) {
              return Bad("noul criteria values must be strings, objects, arrays or null",
                         "criteria");
            }
            std::string text;
            json::AppendValue(cval, text);
            if (ckey == "true") {
              if (cval.is_string()) q.criteria = std::string(cval.string());
              q.true_json = std::move(text);
            } else if (ckey == "false") {
              if (cval.is_string()) q.false_criteria = std::string(cval.string());
              q.false_json = std::move(text);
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
        // No count cap (D-102): the request's bytes bound it.
        if (num_opts < 1) {
          return Bad("choice criteria must not be empty", "criteria");
        }
        std::set<std::string> seen_opts;
        for (std::size_t opt_idx = 0; opt_idx < num_opts; ++opt_idx) {
          const std::string_view opt_key = criteria_node->key(opt_idx);
          const json::Value opt_val = criteria_node->member(opt_idx);
          // TypeSafe's criteria: a description (string, object or array),
          // or null for a choice named alone.
          if (opt_key.empty() || opt_val.is_number() || opt_val.is_bool()) {
            return Bad(
                "choice criteria keys must be non-empty and their descriptions strings, "
                "objects, arrays or null",
                "criteria");
          }
          std::string opt_id(opt_key);
          if (!seen_opts.insert(opt_id).second) {
            return Bad(std::format("duplicate choice option: {}", opt_id), "criteria");
          }
          q.options.push_back(std::move(opt_id));
          q.option_descriptions.push_back(opt_val.is_string() ? std::string(opt_val.string())
                                                              : std::string());
          json::AppendValue(opt_val, q.option_json.emplace_back());
        }
      } else {
        const json::Value* arr_node = [&]() -> const json::Value* {
          if (options_node) return &*options_node;
          if (criteria_node && criteria_node->is_array()) return &*criteria_node;
          return nullptr;
        }();
        if (arr_node == nullptr || !arr_node->is_array()) {
          return Bad("choice question requires an options array or criteria object", "options");
        }
        const std::size_t num_opts = arr_node->size();
        if (num_opts < 1) {
          return Bad("choice options must not be empty", "options");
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
          // As sent: a choice named alone has no description (upstream's
          // criteria {"id": null}); an object's description as written.
          std::string described = "null";
          if (opt_val.is_object()) {
            auto given = opt_val.find("description");
            if (!given) given = opt_val.find("criteria");
            if (given && !given->is_null()) {
              described.clear();
              json::AppendValue(*given, described);
            }
          }
          q.option_json.push_back(std::move(described));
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
            if (opt_idx < q.option_json.size()) {
              q.option_json[opt_idx].clear();
              json::AppendValue(*desc_v, q.option_json[opt_idx]);
            }
          }
        }
      }
    } else if (q.type == SystemOneQuestionType::kScore) {
      if (criteria_node && criteria_node->is_string()) {
        q.criteria = std::string(criteria_node->string());
      } else if (criteria_node && !criteria_node->is_array()) {
        return Bad("score question criteria must be a string or an array", "criteria");
      }
      const json::Value* list_node = [&]() -> const json::Value* {
        if (legend_node) return &*legend_node;
        if (options_node) return &*options_node;
        if (criteria_node && criteria_node->is_array()) return &*criteria_node;
        return nullptr;
      }();
      if (list_node != nullptr) {
        if (!list_node->is_array()) {
          return Bad("score legend/options must be an array", "legend");
        }
        const std::size_t num_lvls = list_node->size();
        if (num_lvls < 1) {
          return Bad("score criteria must not be empty", "legend");
        }
        if (q.levels && *q.levels != num_lvls) {
          return Bad("levels count must match legend/options array length", "levels");
        }
        q.levels = static_cast<std::uint32_t>(num_lvls);
        for (std::size_t lvl_idx = 0; lvl_idx < num_lvls; ++lvl_idx) {
          const json::Value lvl_val = list_node->at(lvl_idx);
          if (!lvl_val.is_string() && !lvl_val.is_object() && !lvl_val.is_array()) {
            return Bad("score levels must be strings, objects or arrays", "legend");
          }
          std::string text;
          json::AppendValue(lvl_val, text);
          q.options.push_back(lvl_val.is_string() ? std::string(lvl_val.string()) : text);
          q.option_json.push_back(std::move(text));
        }
      } else if (!q.levels) {
        return Bad("score question requires criteria (or a legend/options array, or levels)",
                   "criteria");
      }
      // levels alone names no level: a decision model refuses it
      // (runtime/decision_record.h DecisionOptions), as upstream does.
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
    max_logit = std::max(max_logit, x);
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
    answer.noul_probability = p_true;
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
    prompt.question_spans.emplace_back(q_start, q_end);

    std::vector<std::pair<std::size_t, std::size_t>> opt_spans;
    for (const std::string& opt : q.options) {
      prompt.text += "\nOption: ";
      const std::size_t opt_start = prompt.text.size();
      prompt.text += opt;
      const std::size_t opt_end = prompt.text.size();
      opt_spans.emplace_back(opt_start, opt_end);
    }
    prompt.option_spans.push_back(std::move(opt_spans));
  }

  return prompt;
}

}  // namespace llmp::runtime::api
