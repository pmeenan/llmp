// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// How far exact repeats reach on a recorded agent workload (M3.5 slice
// HDraft-a; docs/experiments/m35-hdraft/). Offline and CPU-only.
//
//   llmp_history_reach tokenize SOURCE CONVERSATIONS.jsonl OUT.bin
//     SOURCE: a GGUF file (its tokenizer and chat template) or a Hugging Face
//     directory (tokenizer.json, tokenizer_config.json, chat_template.jinja).
//     Renders each conversation (extract_transcripts.py's form) through the
//     model's own template, splits it at the template's message boundaries
//     and tokenizes each message; an assistant message's generation header
//     stays context and the rest is the decoded span.
//   llmp_history_reach analyze TOKENS.bin [DEPTH [DRAFTER_TOKENS_PER_STEP [ROW_COST]]]
//     DEPTH and DRAFTER_TOKENS_PER_STEP model the drafter (its verify rows are
//     DEPTH + 1); ROW_COST is one more verify row's cost in drafter steps.
//     Replays every conversation's decode positions in timestamp order, as a
//     node would see them, and asks history-copy proposals (n-grams 8 down
//     to 4, unanimous continuation, ProposeHistoryCopyDrafts' rule) from
//     several scopes: the 4,096-token window, the whole own context (all
//     occurrences, or the 8 most recent), and a node-wide index over every
//     other conversation's tokens seen so far. Prints statistics as JSON.
//
// The token files hold the transcripts' content in token form: they stay in
// the scratchpad and never enter Git. The analysis prints counts only.

#include <fcntl.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "chat/chat.h"
#include "tokenizer/gguf.h"
#include "tokenizer/hf.h"
#include "tokenizer/tokenizer.h"

namespace {

namespace fs = std::filesystem;
namespace tok = llmp::tokenizer;
namespace chat = llmp::chat;
namespace json = llmp::base::json;

using Result = std::expected<void, std::string>;
// A fixed date for templates that print one (Llama 3's), so renderings repeat.
constexpr chat::jinja::CivilTime kNow{
    .year = 2026, .month = 11, .day = 14, .weekday = 6, .yearday = 317};
using Token = std::int32_t;

std::expected<std::string, std::string> Read(const fs::path& path, std::uintmax_t cap) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected("cannot open " + path.string());
  std::string data;
  data.resize(static_cast<std::size_t>(std::min<std::uintmax_t>(cap, fs::file_size(path))));
  in.read(data.data(), static_cast<std::streamsize>(data.size()));
  if (!in) return std::unexpected("cannot read " + path.string());
  return data;
}

// ---------------------------------------------------------------------------
// tokenize

enum class Role : std::uint8_t { kSystem, kUser, kAssistant, kTool };

struct Loaded {
  std::optional<tok::Tokenizer> tokenizer;
  std::optional<chat::ChatTemplate> chat_template;
};

std::expected<Loaded, std::string> Load(const fs::path& source, const chat::jinja::Limits& limits) {
  Loaded loaded;
  std::string template_text;
  if (fs::is_directory(source)) {
    auto tokenizer_json = Read(source / "tokenizer.json", 256U << 20U);
    if (!tokenizer_json) return std::unexpected(tokenizer_json.error());
    auto spec = tok::ReadHfTokenizer(*tokenizer_json);
    if (!spec) return std::unexpected(spec.error().ToString());
    if (fs::exists(source / "tokenizer_config.json")) {
      auto config = Read(source / "tokenizer_config.json", 64U << 20U);
      if (!config) return std::unexpected(config.error());
      if (auto applied = tok::ApplyHfTokenizerConfig(*config, *spec); !applied)
        return std::unexpected(applied.error().ToString());
    }
    auto text = Read(source / "chat_template.jinja", 4U << 20U);
    if (!text) return std::unexpected(text.error());
    template_text = std::move(*text);
    auto created = tok::Tokenizer::Create(std::move(*spec));
    if (!created) return std::unexpected(created.error().ToString());
    loaded.tokenizer.emplace(std::move(*created));
  } else {
    auto prefix = Read(source, 128U << 20U);
    if (!prefix) return std::unexpected(prefix.error());
    auto parsed = tok::ReadGgufTokenizer(std::as_bytes(std::span(*prefix)));
    if (!parsed) return std::unexpected(parsed.error().ToString());
    if (!parsed->has_chat_template) return std::unexpected("the GGUF has no chat template");
    template_text = std::move(parsed->chat_template);
    auto created = tok::Tokenizer::Create(std::move(parsed->spec));
    if (!created) return std::unexpected(created.error().ToString());
    loaded.tokenizer.emplace(std::move(*created));
  }
  auto model_template =
      chat::ChatTemplate::ForText(template_text, chat::TokenFacts::From(*loaded.tokenizer), limits);
  if (!model_template) return std::unexpected(model_template.error());
  loaded.chat_template.emplace(std::move(*model_template));
  return loaded;
}

struct Writer {
  std::FILE* file = nullptr;
  template <typename T>
  void Put(const T& value) {
    std::fwrite(&value, sizeof(T), 1, file);
  }
  void Tokens(std::span<const Token> tokens) {
    Put(static_cast<std::uint32_t>(tokens.size()));
    std::fwrite(tokens.data(), sizeof(Token), tokens.size(), file);
  }
};

std::uint64_t Fnv(std::string_view text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const char c : text) hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
  return hash;
}

// Encodes rendered[begin, end) with the template's control spans inside it.
std::expected<std::vector<Token>, std::string> EncodeRange(const tok::Tokenizer& tokenizer,
                                                           const chat::Rendered& rendered,
                                                           std::size_t begin, std::size_t end) {
  std::vector<tok::SpecialSpan> spans;
  for (const auto& span : rendered.specials) {
    if (span.offset >= begin && span.offset + span.length <= end)
      spans.push_back({.offset = span.offset - begin, .length = span.length});
  }
  std::vector<tok::TokenId> ids;
  const std::string_view text = std::string_view(rendered.text).substr(begin, end - begin);
  if (auto encoded = tokenizer.EncodeMarked(
          text, spans, {.max_bytes = std::size_t{1} << 30U, .max_tokens = std::size_t{1} << 28U},
          ids);
      !encoded)
    return std::unexpected("a message did not encode");  // no detail: it may quote content
  return std::vector<Token>(ids.begin(), ids.end());
}

Result Tokenize(const fs::path& source, const fs::path& input, const fs::path& output) {
  chat::jinja::Limits limits;
  limits.max_output_bytes = std::size_t{256} << 20U;
  limits.max_string_bytes = std::size_t{256} << 20U;
  limits.max_live_bytes = std::size_t{2} << 30U;
  auto loaded = Load(source, limits);
  if (!loaded) return std::unexpected(loaded.error());
  const tok::Tokenizer& tokenizer = *loaded->tokenizer;
  const chat::ChatTemplate& model_template = *loaded->chat_template;

  // The generation prompt's text, which every assistant message's rendering
  // begins with (or shares a prefix with): context, not decoded.
  std::string header;
  {
    chat::Conversation probe;
    probe.enable_thinking = false;
    probe.messages.push_back({.role = chat::Role::kUser, .content = std::string("x")});
    auto rendered = model_template.Render(probe, kNow);
    if (!rendered) return std::unexpected("probe: " + rendered.error().ToString());
    for (const auto& boundary : rendered->boundaries)
      if (boundary.kind == chat::BoundaryKind::kGenerationPrompt)
        header = rendered->text.substr(boundary.offset);
    if (header.empty()) return std::unexpected("the template marks no generation prompt");
  }

  std::ifstream in(input);
  if (!in) return std::unexpected("cannot open " + input.string());
  // The token file holds the transcripts' content: private from creation.
  const int fd = ::open(output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  std::FILE* out = fd < 0 ? nullptr : ::fdopen(fd, "wb");
  if (out == nullptr) return std::unexpected("cannot create " + output.string());
  Writer writer{out};
  std::size_t conversations = 0;
  std::size_t refused = 0;
  std::size_t boundary_mismatch = 0;
  std::size_t header_partial = 0;
  std::uint64_t tokens_total = 0;
  std::uint64_t decoded_total = 0;
  json::Limits json_limits;
  json_limits.max_bytes = std::size_t{256} << 20U;
  json_limits.max_values = std::size_t{1} << 26U;
  std::string line;
  while (std::getline(in, line)) {
    auto document = std::make_shared<json::Document>();
    {
      auto parsed = json::Parse(line, json_limits);
      if (!parsed) return std::unexpected("a conversation line is not valid JSON");
      *document = std::move(*parsed);
    }
    const json::Value root = document->root();
    const auto messages = root.find("messages");
    const auto group = root.find("group");
    const auto subagent = root.find("subagent");
    if (!messages || !group) return std::unexpected("conversation without messages or group");
    chat::Conversation conversation;
    conversation.enable_thinking = false;
    conversation.add_generation_prompt = false;
    conversation.max_render_bytes = limits.max_output_bytes;
    std::vector<std::int64_t> stamps;
    std::vector<Role> roles;
    for (std::size_t i = 0; i < messages->size(); ++i) {
      const json::Value message = messages->at(i);
      const std::string_view role = message.find("role")->string();
      const auto content = message.find("content");
      const auto stamp = message.find("ts");
      stamps.push_back(stamp && stamp->is_integer() ? stamp->int64().value_or(0) : 0);
      chat::Message m;
      std::string text = content && content->is_string() ? std::string(content->string()) : "";
      if (role == "user") {
        m.role = chat::Role::kUser;
        m.content = std::move(text);
        roles.push_back(Role::kUser);
      } else if (role == "tool") {
        m.role = chat::Role::kTool;
        m.content = std::move(text);
        m.tool_call_id = std::string(message.find("tool_call_id")->string());
        roles.push_back(Role::kTool);
      } else {
        m.role = chat::Role::kAssistant;
        m.content = text.empty() ? chat::Content(std::nullopt) : chat::Content(std::move(text));
        if (const auto calls = message.find("tool_calls")) {
          for (std::size_t c = 0; c < calls->size(); ++c) {
            const json::Value call = calls->at(c);
            m.tool_calls.push_back({.name = std::string(call.find("name")->string()),
                                    .arguments = *call.find("arguments"),
                                    .id = std::string(call.find("id")->string()),
                                    .owner = document});
          }
        }
        roles.push_back(Role::kAssistant);
      }
      conversation.messages.push_back(std::move(m));
    }
    auto rendered = model_template.Render(conversation, kNow);
    if (!rendered) {
      // The rule and the renderer's static reason only, never ToString():
      // a message may quote the conversation.
      if (refused++ < 8)
        std::println(stderr, "refused: rule {} ({}), template line {}",
                     static_cast<int>(rendered.error().rule), rendered.error().reason,
                     rendered.error().template_line);
      continue;
    }
    std::vector<std::size_t> ends;
    for (const auto& boundary : rendered->boundaries)
      if (boundary.kind == chat::BoundaryKind::kMessageEnd) ends.push_back(boundary.offset);
    if (ends.size() != roles.size()) {
      ++boundary_mismatch;
      continue;
    }
    ends.back() = rendered->text.size();  // trailing template text belongs to the last message
    writer.Put(Fnv(group->string()));
    writer.Put(static_cast<std::uint8_t>(subagent && subagent->boolean()));
    writer.Put(static_cast<std::uint32_t>(roles.size()));
    std::size_t begin = 0;
    for (std::size_t i = 0; i < roles.size(); ++i) {
      const std::size_t end = std::max(begin, ends[i]);
      std::size_t split = end;  // where the decoded span starts; end: none
      if (roles[i] == Role::kAssistant) {
        const std::string_view segment =
            std::string_view(rendered->text).substr(begin, end - begin);
        std::size_t common = 0;
        while (common < segment.size() && common < header.size() &&
               segment[common] == header[common])
          ++common;
        if (common < header.size()) ++header_partial;
        split = begin + common;
      }
      auto context = EncodeRange(tokenizer, *rendered, begin, split);
      auto decoded = EncodeRange(tokenizer, *rendered, split, end);
      if (!context) return std::unexpected(context.error());
      if (!decoded) return std::unexpected(decoded.error());
      writer.Put(static_cast<std::uint8_t>(roles[i]));
      writer.Put(stamps[i]);
      writer.Tokens(*context);
      writer.Tokens(*decoded);
      tokens_total += context->size() + decoded->size();
      decoded_total += decoded->size();
      begin = end;
    }
    ++conversations;
  }
  if (std::ferror(out) != 0 || std::fclose(out) != 0)
    return std::unexpected("cannot write " + output.string());
  std::println(R"({{"renderer":"{}","conversations":{},"refused":{},"boundary_mismatch":{},)"
               R"("header_partial":{},"tokens":{},"decoded":{}}})",
               model_template.name(), conversations, refused, boundary_mismatch, header_partial,
               tokens_total, decoded_total);
  return {};
}

// ---------------------------------------------------------------------------
// analyze

struct Message {
  Role role = Role::kUser;
  std::int64_t stamp = 0;
  std::vector<Token> context;
  std::vector<Token> decoded;
};

struct Conversation {
  std::uint64_t group = 0;
  bool subagent = false;
  std::vector<Message> messages;
  std::size_t length = 0;
};

std::expected<std::vector<Conversation>, std::string> LoadTokens(const fs::path& path) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) return std::unexpected("cannot open " + path.string());
  std::vector<Conversation> out;
  auto get = [&](auto& value) { return std::fread(&value, sizeof(value), 1, file) == 1; };
  auto tokens = [&](std::vector<Token>& v) {
    std::uint32_t n = 0;
    if (!get(n)) return false;
    v.resize(n);
    return std::fread(v.data(), sizeof(Token), n, file) == n;
  };
  for (;;) {
    Conversation c;
    std::uint8_t subagent = 0;
    std::uint32_t count = 0;
    if (!get(c.group)) break;
    if (!get(subagent) || !get(count)) return std::unexpected("truncated token file");
    c.subagent = subagent != 0;
    c.messages.resize(count);
    for (auto& m : c.messages) {
      std::uint8_t role = 0;
      if (!get(role) || !get(m.stamp) || !tokens(m.context) || !tokens(m.decoded))
        return std::unexpected("truncated token file");
      m.role = static_cast<Role>(role);
      c.length += m.context.size() + m.decoded.size();
    }
    out.push_back(std::move(c));
  }
  std::fclose(file);
  return out;
}

constexpr std::size_t kMinN = 4;
constexpr std::size_t kMaxN = 8;
constexpr std::size_t kNs = kMaxN - kMinN + 1;
constexpr std::size_t kCap = 64;               // longest proposal measured
constexpr std::size_t kWindow = 4096;          // kDefaultHistoryWindow
constexpr std::size_t kRecent = 8;             // the "recent" scopes' unanimity set
constexpr std::size_t kScanLimit = 1U << 16U;  // chain entries one query may visit
constexpr Token kSentinel = -1;

std::uint64_t HashGram(const Token* last, std::size_t n) {
  std::uint64_t h = 0x9E3779B97F4A7C15ULL * (n + 1);
  for (std::size_t k = 0; k < n; ++k) {
    h ^= static_cast<std::uint32_t>(*(last - k));
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31U;
  }
  return h;
}

// Every n-gram (n = 4..8) ending at each position of one token stream, as
// hash chains: head[n][bucket] is the latest end + 1, prev[n][end] the one
// before it in the same bucket (0: none).
class Index {
 public:
  explicit Index(std::size_t capacity) {
    const std::size_t buckets = std::bit_ceil(std::max<std::size_t>(capacity, 1024));
    mask_ = buckets - 1;
    for (std::size_t n = 0; n < kNs; ++n) {
      head_[n].assign(buckets, 0);
      prev_[n].assign(capacity, 0);
    }
    tokens_.reserve(capacity);
  }
  void Append(Token token) {
    tokens_.push_back(token);
    const std::size_t end = tokens_.size() - 1;
    for (std::size_t n = kMinN; n <= kMaxN; ++n) {
      if (end + 1 < n) break;
      const Token* last = tokens_.data() + end;
      bool sentinel = false;
      for (std::size_t k = 0; k < n; ++k) sentinel |= *(last - k) == kSentinel;
      if (sentinel) continue;
      const std::size_t bucket = HashGram(last, n) & mask_;
      auto& head = head_[n - kMinN][bucket];
      prev_[n - kMinN][end] = head;
      head = static_cast<std::uint32_t>(end + 1);
    }
  }
  std::span<const Token> tokens() const { return tokens_; }
  std::uint32_t Head(std::size_t n, std::uint64_t hash) const {
    return head_[n - kMinN][hash & mask_];
  }
  std::uint32_t Prev(std::size_t n, std::size_t end) const { return prev_[n - kMinN][end]; }

 private:
  std::size_t mask_ = 0;
  std::array<std::vector<std::uint32_t>, kNs> head_;
  std::array<std::vector<std::uint32_t>, kNs> prev_;
  std::vector<Token> tokens_;
};

struct Proposal {
  std::size_t length = 0;       // 0: none
  std::size_t source = 0;       // the most recent match's end, in its stream
  bool any_occurrence = false;  // some n-gram (n >= 4) occurred in scope
  bool truncated = false;
};

// ProposeHistoryCopyDrafts' rule over a hash-chained stream: the longest
// suffix n-gram (8 down to 4) with an earlier occurrence in scope, proposing
// the most recent occurrence's continuation cut to the common prefix of every
// in-scope occurrence's (or of the `recent` most recent ones'); an ambiguous
// longest n-gram proposes nothing. `query` is the suffix (its last token is
// query.back()); `stop` is the exclusive end of the searchable continuation;
// `window_start` the oldest allowed n-gram start; `accept(end)` filters
// occurrences (cross-conversation scope).
template <typename Accept>
Proposal Propose(const Index& index, std::span<const Token> query, std::size_t stop,
                 std::size_t window_start, std::size_t recent, Accept accept) {
  Proposal result;
  const auto tokens = index.tokens();
  if (query.size() < kMinN) return result;
  for (std::size_t n = std::min(kMaxN, query.size()); n >= kMinN; --n) {
    const Token* last = query.data() + query.size() - 1;
    const std::size_t min_end = window_start + n - 1;
    std::uint32_t link = index.Head(n, HashGram(last, n));
    std::size_t visited = 0;
    std::optional<std::size_t> first;
    std::size_t count = 0;
    std::size_t agreeing = 0;
    while (link != 0) {
      const std::size_t end = link - 1;
      link = index.Prev(n, end);
      if (++visited > kScanLimit) {
        result.truncated = true;
        break;
      }
      if (end < min_end) break;  // chains run newest first
      if (end + 1 >= stop || end + 1 < n) continue;
      if (!std::equal(last - (n - 1), last + 1, tokens.data() + end - (n - 1))) continue;
      if (!accept(end)) continue;
      result.any_occurrence = true;
      if (!first) {
        first = end;
        count = 0;
        while (count < kCap && end + 1 + count < stop && tokens[end + 1 + count] != kSentinel)
          ++count;
        if (count == 0) {
          first.reset();
          continue;
        }
      } else {
        std::size_t common = 0;
        while (common < count && tokens[end + 1 + common] == tokens[*first + 1 + common]) ++common;
        count = common;
        if (count == 0) return result;  // ambiguous longest n-gram
      }
      if (++agreeing >= recent) break;
    }
    if (first) {
      result.length = count;
      result.source = *first;
      return result;
    }
  }
  return result;
}

std::size_t Accepted(std::span<const Token> proposal_source, std::span<const Token> truth) {
  std::size_t a = 0;
  while (a < proposal_source.size() && a < truth.size() && proposal_source[a] == truth[a]) ++a;
  return a;
}

enum Scope : std::size_t { kWin, kWhole, kRecentOwn, kCross, kScopes };
constexpr std::array<std::string_view, kScopes> kScopeNames = {"window4096", "whole_all",
                                                               "whole_recent8", "cross_recent8"};
// Reach of a proposal's source: same message, earlier within 4,096 tokens,
// earlier beyond them, another conversation of the same session, another session.
enum Reach : std::size_t { kSameMessage, kNear, kFar, kSameGroup, kOtherGroup, kReaches };
constexpr std::array<std::string_view, kReaches> kReachNames = {
    "same_message", "own_within_4096", "own_beyond_4096", "other_conv_same_session",
    "other_session"};
constexpr std::array<std::size_t, 9> kBucketEdges = {1, 2, 3, 4, 8, 16, 32, 64, 65};

struct Stats {
  std::uint64_t proposing = 0;
  std::uint64_t proposed = 0;
  std::uint64_t accepted = 0;
  std::uint64_t truncated = 0;
  std::array<std::uint64_t, kBucketEdges.size()> length_hist{};    // proposal length
  std::array<std::uint64_t, kBucketEdges.size()> accepted_hist{};  // accepted length
  std::array<std::uint64_t, kReaches> reach_positions{};           // proposing positions
  std::array<std::uint64_t, kReaches> reach_accepted{};            // accepted tokens
  std::array<std::uint64_t, kReaches> reach_long{};                // accepted >= 4 positions
  // Walks.
  std::uint64_t solo_steps = 0;   // drafterless, 7 rows
  std::uint64_t solo_steps3 = 0;  // drafterless, 3 rows
  // Beside a drafter, two policies: a history step wherever the proposal is
  // longer than the drafter's depth ([0]), or only at its full 8 ([1]).
  std::array<double, 2> beside_steps_drafter{};
  std::array<std::uint64_t, 2> beside_steps_history{};
  std::array<std::uint64_t, 2> beside_tokens_history{};
  std::array<std::uint64_t, 2> beside_failed{};  // history steps committing <= depth + 1
  std::array<double, 2> beside_cost_history{};   // in drafter-step units
};

std::size_t Bucket(std::size_t value) {
  std::size_t b = 0;
  while (b + 1 < kBucketEdges.size() && value >= kBucketEdges[b]) ++b;
  return value == 0 ? 0 : b;
}

Result Analyze(const fs::path& path, std::size_t depth, double drafter_tokens, double row_cost) {
  auto loaded = LoadTokens(path);
  if (!loaded) return std::unexpected(loaded.error());
  auto& conversations = *loaded;
  struct Event {
    std::int64_t stamp;
    std::uint32_t conversation;
    std::uint32_t message;
  };
  std::vector<Event> events;
  std::size_t global_capacity = 0;
  std::uint64_t positions = 0;
  for (std::uint32_t c = 0; c < conversations.size(); ++c) {
    std::int64_t last = std::numeric_limits<std::int64_t>::min();
    for (std::uint32_t m = 0; m < conversations[c].messages.size(); ++m) {
      auto& message = conversations[c].messages[m];
      last = std::max(last, message.stamp);  // a conversation's own order is kept
      events.push_back({last, c, m});
      global_capacity += message.context.size() + message.decoded.size() + 1;
      positions += message.decoded.size();
    }
  }
  std::ranges::stable_sort(events,
                           [](const Event& a, const Event& b) { return a.stamp < b.stamp; });

  Index global(global_capacity);
  std::vector<std::uint32_t> owner;  // conversation of each global position
  owner.reserve(global_capacity);
  std::vector<std::unique_ptr<Index>> own(conversations.size());
  std::vector<std::uint32_t> remaining(conversations.size());
  for (std::size_t c = 0; c < conversations.size(); ++c)
    remaining[c] = static_cast<std::uint32_t>(conversations[c].messages.size());

  // [0] every decode position; [1] those at a context of at most 262,144
  // tokens (the targets' context), and the messages that start within it.
  std::array<std::array<Stats, kScopes>, 2> population{};
  constexpr std::size_t kContext = 262144;
  std::uint64_t over_262k = 0;
  std::vector<std::array<std::uint8_t, kScopes>> length(1), accepted(1);

  for (const Event& event : events) {
    const std::uint32_t c = event.conversation;
    Conversation& conversation = conversations[c];
    if (!own[c]) own[c] = std::make_unique<Index>(conversation.length);
    Index& index = *own[c];
    const Message& message = conversation.messages[event.message];
    auto append = [&](Token token) {
      index.Append(token);
      global.Append(token);
      owner.push_back(c);
    };
    for (const Token token : message.context) append(token);
    const std::size_t message_start = index.tokens().size() - message.context.size();
    const auto& decoded = message.decoded;
    length.assign(decoded.size(), {});
    accepted.assign(decoded.size(), {});
    for (std::size_t p = 0; p < decoded.size(); ++p) {
      const std::size_t t = index.tokens().size();
      if (t > 262144) ++over_262k;
      const auto query = index.tokens();
      const std::span<const Token> truth = std::span(decoded).subspan(p);
      const std::size_t window_start = t > kWindow ? t - kWindow : 0;
      auto all = [](std::size_t) { return true; };
      std::array<Proposal, kScopes> proposal;
      proposal[kWin] = Propose(index, query, t, window_start, SIZE_MAX, all);
      proposal[kWhole] = Propose(index, query, t, 0, SIZE_MAX, all);
      proposal[kRecentOwn] = Propose(index, query, t, 0, kRecent, all);
      proposal[kCross] = proposal[kRecentOwn];
      bool cross = false;
      if (!proposal[kRecentOwn].any_occurrence && query.size() >= kMinN) {
        // Nothing of this suffix in the own context: ask the node-wide index,
        // with the suffix's tokens, about other conversations only.
        const std::span<const Token> suffix =
            query.subspan(query.size() - std::min(kMaxN, query.size()));
        proposal[kCross] = Propose(global, suffix, global.tokens().size(), 0, kRecent,
                                   [&](std::size_t end) { return owner[end] != c; });
        cross = proposal[kCross].length > 0;
      }
      for (std::size_t s = 0; s < kScopes; ++s) {
        for (std::size_t g = 0; g < (t <= kContext ? 2U : 1U); ++g) {
          auto& stats = population[g];
          const Proposal& pr = proposal[s];
          stats[s].truncated += pr.truncated;
          if (pr.length == 0) continue;
          const bool from_global = s == kCross && cross;
          const auto& source_tokens = from_global ? global.tokens() : index.tokens();
          const std::size_t a = Accepted(source_tokens.subspan(pr.source + 1, pr.length), truth);
          length[p][s] = static_cast<std::uint8_t>(pr.length);
          accepted[p][s] = static_cast<std::uint8_t>(a);
          Stats& st = stats[s];
          ++st.proposing;
          st.proposed += pr.length;
          st.accepted += a;
          ++st.length_hist[Bucket(pr.length)];
          ++st.accepted_hist[Bucket(a)];
          std::size_t reach = kOtherGroup;
          if (from_global) {
            reach = conversations[owner[pr.source]].group == conversation.group ? kSameGroup
                                                                                : kOtherGroup;
          } else if (pr.source >= message_start) {
            reach = kSameMessage;
          } else {
            reach = t - pr.source <= kWindow ? kNear : kFar;
          }
          ++st.reach_positions[reach];
          st.reach_accepted[reach] += a;
          st.reach_long[reach] += a > depth;
        }
      }
      append(decoded[p]);
    }
    // Walks over this message's decoded span.
    for (std::size_t s = 0; s < kScopes; ++s) {
      for (std::size_t g = 0; g < (message_start <= kContext ? 2U : 1U); ++g) {
        Stats& st = population[g][s];
        for (std::size_t width : {std::size_t{7}, std::size_t{3}}) {
          std::size_t p = 0;
          std::uint64_t steps = 0;
          while (p < decoded.size()) {
            p += 1 + std::min<std::size_t>(accepted[p][s], width);
            ++steps;
          }
          (width == 7 ? st.solo_steps : st.solo_steps3) += steps;
        }
        for (std::size_t policy = 0; policy < 2; ++policy) {
          const std::size_t threshold = policy == 0 ? depth + 1 : 8;
          double q = 0;
          while (q < static_cast<double>(decoded.size())) {
            const auto p = static_cast<std::size_t>(q);
            if (length[p][s] >= threshold) {
              const std::size_t width = std::min<std::size_t>(length[p][s], 8);
              const std::size_t a = std::min<std::size_t>(accepted[p][s], width);
              ++st.beside_steps_history[policy];
              st.beside_tokens_history[policy] += a + 1;
              st.beside_failed[policy] += a <= depth;
              st.beside_cost_history[policy] +=
                  1.0 + row_cost * (static_cast<double>(width) - static_cast<double>(depth));
              q = static_cast<double>(p + a + 1);
            } else {
              st.beside_steps_drafter[policy] += 1;
              q += drafter_tokens;
            }
          }
        }
      }
    }
    // Close the message in the global stream so continuations never run
    // across conversations.
    global.Append(kSentinel);
    owner.push_back(c);
    if (--remaining[c] == 0) {
      own[c].reset();
    }
  }

  std::println(
      "{{\"positions\":{},\"over_262144\":{},\"conversations\":{},"
      "\"drafter_depth\":{},\"drafter_tokens_per_step\":{},\"row_cost\":{},\"populations\":{{",
      positions, over_262k, conversations.size(), depth, drafter_tokens, row_cost);
  for (std::size_t g = 0; g < 2; ++g) {
    std::println("\"{}\":{{", g == 0 ? "all" : "within_262144");
    for (std::size_t s = 0; s < kScopes; ++s) {
      const Stats& st = population[g][s];
      auto list = [](const auto& values) {
        std::string out = "[";
        for (std::size_t i = 0; i < values.size(); ++i)
          out += (i ? "," : "") + std::to_string(values[i]);
        return out + "]";
      };
      std::println(
          "\"{}\":{{\"proposing\":{},\"proposed\":{},\"accepted\":{},\"truncated\":{},"
          "\"length_hist\":{},\"accepted_hist\":{},\"reach_positions\":{},\"reach_accepted\":{},"
          "\"reach_long\":{},\"solo_steps7\":{},\"solo_steps3\":{},\"beside_drafter_steps\":{},"
          "\"beside_history_steps\":{},\"beside_history_tokens\":{},\"beside_failed\":{},"
          "\"beside_history_cost\":{}}}{}",
          kScopeNames[s], st.proposing, st.proposed, st.accepted, st.truncated,
          list(st.length_hist), list(st.accepted_hist), list(st.reach_positions),
          list(st.reach_accepted), list(st.reach_long), st.solo_steps, st.solo_steps3,
          list(st.beside_steps_drafter), list(st.beside_steps_history),
          list(st.beside_tokens_history), list(st.beside_failed), list(st.beside_cost_history),
          s + 1 < kScopes ? "," : "");
    }
    std::println("}}{}", g == 0 ? "," : "");
  }
  std::println("}},\"bucket_lower_edges\":[0,1,2,3,4,8,16,32,64],\"reach_names\":[{}]}}", [] {
    std::string out;
    for (std::size_t i = 0; i < kReaches; ++i)
      out += std::string(i ? "," : "") + "\"" + std::string(kReachNames[i]) + "\"";
    return out;
  }());
  return {};
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view mode = argc > 1 ? argv[1] : "";
  Result result;
  if (mode == "tokenize" && argc == 5) {
    result = Tokenize(argv[2], argv[3], argv[4]);
  } else if (mode == "analyze" && argc >= 3 && argc <= 6) {
    const std::size_t depth = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 3;
    const double tokens = argc > 4 ? std::strtod(argv[4], nullptr) : 2.8;
    const double row_cost = argc > 5 ? std::strtod(argv[5], nullptr) : 0.14;
    result = Analyze(argv[2], depth, tokens, row_cost);
  } else {
    std::println(stderr,
                 "usage: {0} tokenize SOURCE CONVERSATIONS.jsonl OUT.bin\n"
                 "       {0} analyze TOKENS.bin [DEPTH [DRAFTER_TOKENS_PER_STEP [ROW_COST]]]",
                 argv[0]);
    return 2;
  }
  if (!result) {
    std::println(stderr, "error: {}", result.error());
    return 1;
  }
  return 0;
}
