// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/api.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;

const std::array<std::uint8_t, 32>& EphemeralPrincipalSecret() {
  static const std::array<std::uint8_t, 32> secret = [] {
    std::array<std::uint8_t, 32> out{};
    std::random_device rd;
    for (std::size_t i = 0; i < out.size(); i += 4) {
      const std::uint32_t word = rd();
      out[i] = static_cast<std::uint8_t>(word & 0xFFU);
      out[i + 1] = static_cast<std::uint8_t>((word >> 8U) & 0xFFU);
      out[i + 2] = static_cast<std::uint8_t>((word >> 16U) & 0xFFU);
      out[i + 3] = static_cast<std::uint8_t>((word >> 24U) & 0xFFU);
    }
    return out;
  }();
  return secret;
}

}  // namespace

std::string PrincipalScopeForApiKey(std::string_view api_key) {
  if (api_key.empty()) return {};
  const auto& key = EphemeralPrincipalSecret();
  std::array<std::byte, 64> ipad{};
  std::array<std::byte, 64> opad{};
  for (std::size_t i = 0; i < 64; ++i) {
    const std::uint8_t kb = i < key.size() ? key[i] : 0U;
    ipad[i] = static_cast<std::byte>(kb ^ 0x36U);
    opad[i] = static_cast<std::byte>(kb ^ 0x5CU);
  }
  base::Sha256 inner;
  inner.Update(ipad);
  inner.Update(api_key);
  const base::Sha256Digest inner_digest = inner.Finish();

  base::Sha256 outer;
  outer.Update(opad);
  outer.Update(std::as_bytes(std::span(inner_digest)));
  return base::ToHex(outer.Finish());
}

namespace detail {

std::unexpected<Error> Bad(std::string message, std::string param, std::string code) {
  return std::unexpected(Error{.status = 400,
                               .type = "invalid_request_error",
                               .message = std::move(message),
                               .param = std::move(param),
                               .code = std::move(code)});
}

std::string Quoted(std::string_view text) {
  std::string out;
  json::AppendQuoted(text, out);
  return out;
}

std::optional<Error> ChargeParser(RequestMemory* memory, MemoryCharge& charge, std::uint64_t bytes,
                                  std::string_view what, std::uint64_t already_held) {
  if (memory == nullptr || bytes == 0) {
    return std::nullopt;
  }
  const std::uint64_t existing =
      already_held > std::numeric_limits<std::uint64_t>::max() - charge.bytes()
          ? std::numeric_limits<std::uint64_t>::max()
          : already_held + charge.bytes();
  const std::uint64_t total = bytes > std::numeric_limits<std::uint64_t>::max() - existing
                                  ? std::numeric_limits<std::uint64_t>::max()
                                  : existing + bytes;
  if (!charge.Add(*memory, bytes)) {
    return MemoryRefusal(*memory, total, what);
  }
  return std::nullopt;
}

std::expected<std::shared_ptr<const StopMatcher>, Error> ParseStop(const json::Value& v,
                                                                   RequestMemory* memory,
                                                                   MemoryCharge& charge) {
  std::vector<std::string_view> stops;
  const auto one = [&](const json::Value& s, const std::string& where) -> std::optional<Error> {
    if (!s.is_string()) {
      return Bad(where + " must be a string", where).error();
    }
    if (s.string().empty()) {
      return Bad(where + " must not be empty", where).error();
    }
    stops.push_back(s.string());  // the document's, which outlives the build
    return std::nullopt;
  };
  if (v.is_string()) {
    if (auto e = one(v, "stop")) {
      return std::unexpected(*e);
    }
  } else if (!v.is_array()) {
    return Bad("stop must be a string or an array of strings", "stop");
  } else {
    if (memory != nullptr && !charge.Add(*memory, v.size() * sizeof(std::string_view))) {
      return std::unexpected(MemoryRefusal(*memory, v.size() * sizeof(std::string_view), "stop"));
    }
    stops.reserve(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (auto e = one(v.at(i), std::format("stop[{}]", i))) {
        return std::unexpected(*e);
      }
    }
  }
  if (stops.empty()) {
    return std::shared_ptr<const StopMatcher>();
  }
  auto built = StopMatcher::Build(stops, memory, &charge);
  if (!built) {
    return std::unexpected(MemoryRefusal(*memory, charge.bytes() + built.error(), "stop"));
  }
  return std::make_shared<const StopMatcher>(std::move(*built));
}

std::expected<std::uint32_t, Error> ParseMaxTokens(const json::Value& v, std::string_view name,
                                                   std::int64_t least) {
  const std::optional<std::int64_t> n = v.int64();
  if (!v.is_integer() || !n || *n < least || std::cmp_greater(*n, kMaxTokensCeiling)) {
    return Bad(std::format("{} must be an integer from {} to {}", name, least, kMaxTokensCeiling),
               std::string(name));
  }
  return static_cast<std::uint32_t>(*n);
}

}  // namespace detail

bool PayParser(RequestMemory* memory, MemoryCharge& charge, std::uint64_t bytes) {
  if (memory == nullptr || bytes == 0) {
    return true;
  }
  return charge.Add(*memory, bytes);
}

Error MemoryLimitError(std::string message) {
  return Error{.status = 413,
               .type = "invalid_request_error",
               .message = std::move(message),
               .param = {},
               .code = "request_too_large"};
}

std::string Base64Encode(std::span<const std::uint8_t> data) { return base::Base64Encode(data); }

Error MemoryRefusal(const RequestMemory& memory, std::uint64_t bytes, std::string_view what) {
  if (bytes > memory.capacity()) {
    return Error{
        .status = 413,
        .type = "invalid_request_error",
        .message = std::format("{} needs {} bytes of request memory, more than the node's {} "
                               "([client] request_memory_bytes)",
                               what, bytes, memory.capacity()),
        .param = {},
        .code = "request_too_large"};
  }
  return Error{
      .status = 503,
      .type = "server_error",
      .message = std::format("{} needs {} bytes of request memory, which other requests hold now "
                             "({} of {}; [client] request_memory_bytes); retry",
                             what, bytes, memory.used(), memory.capacity()),
      .param = {},
      .code = "request_memory_busy"};
}

std::unexpected<Error> PdfRefusal(const chat::PdfFailure& failure, const std::string& at,
                                  std::string param) {
  using Kind = chat::PdfFailure::Kind;
  Error error{.status = 400,
              .type = "invalid_request_error",
              .message = std::format("{}: {}", at, failure.message),
              .param = std::move(param),
              .code = "unsupported_content_type"};
  if (failure.kind == Kind::kLimit) {
    error.status = 413;
    error.code = "request_too_large";
  } else if (failure.kind == Kind::kFailed) {
    error.status = 500;
    error.type = "server_error";
    error.code = "pdf_extractor_failed";
  } else if (failure.kind == Kind::kCancelled) {
    error.code = "request_cancelled";
  }
  return std::unexpected(std::move(error));
}

std::expected<void, Error> AppendDocumentParts(std::vector<chat::DocumentPart> parts,
                                               std::vector<chat::MessagePart>& out,
                                               RequestMemory* memory, MemoryCharge& charge,
                                               std::string_view what) {
  for (chat::DocumentPart& part : parts) {
    if (part.png.empty()) {
      if (memory != nullptr && !charge.Add(*memory, part.text.size())) {
        return std::unexpected(MemoryRefusal(*memory, part.text.size(), what));
      }
      out.emplace_back(chat::TextPart{std::move(part.text)});
      continue;
    }
    const std::uint64_t encoded = (std::uint64_t{part.png.size()} + 2) / 3 * 4;
    if (memory != nullptr && !charge.Add(*memory, encoded)) {
      return std::unexpected(MemoryRefusal(*memory, encoded, "document page image"));
    }
    out.emplace_back(
        chat::ImagePart{.media_type = "image/png", .source = base::Base64Encode(part.png)});
    part.png = {};
  }
  return {};
}

std::uint64_t RequestBytes(const ChatRequest& request) {
  // ToolOptions owns its separate prepaid charge across all request copies.
  std::uint64_t bytes = sizeof(ChatRequest) + request.model.capacity();
  if (request.prediction) bytes += request.prediction->capacity();
  bytes += request.modifiers.bias.capacity() * sizeof(request.modifiers.bias.front());
  bytes += request.messages.capacity() * sizeof(Message);
  for (const Message& m : request.messages) {
    bytes += m.content.StorageBytes() + (m.reasoning ? m.reasoning->capacity() : 0);
  }
  if (request.reasoning_effort) {
    bytes += request.reasoning_effort->capacity();
  }
  if (request.reasoning_summary) {
    bytes += request.reasoning_summary->capacity();
  }
  if (request.structured_output) {
    bytes += request.structured_output->schema_name.capacity() +
             request.structured_output->canonical_schema_json.capacity();
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  if (request.stop) {
    bytes += request.stop->bytes();
  }
  return bytes;
}

std::expected<std::shared_ptr<const PromptTokens>, Error> PromptTokens::Hold(
    std::vector<std::int32_t> tokens, RequestMemory& memory) {
  auto held = std::make_shared<PromptTokens>();
  const std::uint64_t bytes = sizeof(PromptTokens) + (tokens.capacity() * sizeof(std::int32_t));
  if (!held->charge_.Add(memory, bytes)) {
    return std::unexpected(MemoryRefusal(memory, bytes, "the prepared prompt tokens"));
  }
  held->tokens_ = std::move(tokens);
  return held;
}

std::uint64_t RequestBytes(const CompletionRequest& request) {
  std::uint64_t bytes = RequestBytes(request.options) +
                        (sizeof(CompletionRequest) - sizeof(ChatRequest)) +
                        (request.prompt ? request.prompt->capacity() : 0) +
                        (request.suffix ? request.suffix->capacity() : 0) +
                        (request.extra_files.capacity() * sizeof(chat::FimExtraFile)) +
                        (request.token_ids.capacity() * sizeof(std::int32_t));
  for (const auto& f : request.extra_files) {
    bytes += f.filename.capacity() + f.text.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const SystemOneRequest& request) {
  std::uint64_t bytes =
      sizeof(SystemOneRequest) + request.model.capacity() + request.state.capacity() +
      (request.decision_attention_layout ? request.decision_attention_layout->capacity() : 0);
  bytes += request.images.capacity() * sizeof(SystemOneImage);
  for (const SystemOneImage& image : request.images)
    bytes += image.media_type.capacity() + image.bytes.capacity();
  bytes += request.audio.capacity() * sizeof(SystemOneAudio);
  for (const SystemOneAudio& clip : request.audio)
    bytes += clip.media_type.capacity() + clip.bytes.capacity();
  bytes += request.questions.capacity() * sizeof(SystemOneQuestion);
  for (const SystemOneQuestion& q : request.questions) {
    bytes += q.id.capacity() + q.prompt.capacity();
    if (q.instructions) {
      bytes += q.instructions->capacity();
    }
    if (q.criteria) {
      bytes += q.criteria->capacity();
    }
    if (q.false_criteria) {
      bytes += q.false_criteria->capacity();
    }
    bytes += q.options.capacity() * sizeof(std::string);
    for (const std::string& opt : q.options) {
      bytes += opt.capacity();
    }
    bytes += q.option_descriptions.capacity() * sizeof(std::string);
    for (const std::string& desc : q.option_descriptions) {
      bytes += desc.capacity();
    }
    if (const auto& json = q.instructions_json) bytes += json->capacity();
    bytes += q.option_json.capacity() * sizeof(std::string);
    for (const std::string& text : q.option_json) bytes += text.capacity();
    bytes += q.true_json.capacity() + q.false_json.capacity();
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const ImageGenerationRequest& request) {
  std::uint64_t bytes = sizeof(ImageGenerationRequest) + request.model.capacity() +
                        request.prompt.capacity() + request.size.capacity() +
                        request.response_format.capacity() + request.background.capacity();
  if (request.negative_prompt) {
    bytes += request.negative_prompt->capacity();
  }
  bytes += request.reference_images.capacity() * sizeof(std::vector<std::uint8_t>);
  for (const auto& img : request.reference_images) {
    bytes += img.capacity();
  }
  if (request.mask_image) {
    bytes += request.mask_image->capacity();
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const AudioTranscriptionRequest& request) {
  std::uint64_t bytes = sizeof(AudioTranscriptionRequest) + request.model.capacity() +
                        (request.audio ? request.audio->capacity() : 0) +
                        request.response_format.capacity() + request.principal_scope.capacity();
  if (request.language) {
    bytes += request.language->capacity();
  }
  if (request.prompt) {
    bytes += request.prompt->capacity();
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const AudioSpeechRequest& request) {
  std::uint64_t bytes = sizeof(AudioSpeechRequest) + request.model.capacity() +
                        request.input.capacity() + request.voice.capacity() +
                        request.response_format.capacity();
  if (request.instructions) {
    bytes += request.instructions->capacity();
  }
  if (request.language) {
    bytes += request.language->capacity();
  }
  if (request.reference_audio) {
    bytes += request.reference_audio->capacity();
  }
  if (request.reference_text) {
    bytes += request.reference_text->capacity();
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

std::uint64_t RequestBytes(const VideoJobRequest& request) {
  std::uint64_t bytes = sizeof(VideoJobRequest) + request.model.capacity() +
                        request.prompt.capacity() + request.size.capacity();
  if (request.image) {
    bytes += request.image->capacity();
  }
  bytes += request.ignored.capacity() * sizeof(std::string);
  for (const std::string& name : request.ignored) {
    bytes += name.capacity();
  }
  return bytes;
}

// ---------------------------------------------------------------- IgnoredFields

std::vector<std::string> IgnoredFields::Record(const std::vector<std::string>& names,
                                               std::int64_t now) {
  std::vector<std::string> fresh;
  const std::scoped_lock lock(mutex_);
  for (const std::string& name : names) {
    auto it = names_.find(name);
    if (it == names_.end()) {
      if (names_.size() >= kMaxNames) {
        ++unrecorded_;
        continue;
      }
      it = names_.emplace(name, Entry{.count = 0, .first = now, .last = now}).first;
      fresh.push_back(name);
    }
    ++it->second.count;
    it->second.last = now;
  }
  return fresh;
}

std::string IgnoredFields::Json() const {
  const std::scoped_lock lock(mutex_);
  std::string data;
  for (const auto& [name, entry] : names_) {
    data += std::format(R"({}{{"name":{},"count":{},"first_seen":{},"last_seen":{}}})",
                        data.empty() ? "" : ",", detail::Quoted(name), entry.count, entry.first,
                        entry.last);
  }
  return std::format(R"({{"object":"list","data":[{}],"unrecorded":{}}})", data, unrecorded_);
}

// ---------------------------------------------------------------- StopMatcher

std::uint64_t StopMatcher::BuildBytes(std::size_t count, std::size_t bytes) {
  static_cast<void>(count);
  return sizeof(StopMatcher) +
         ((std::uint64_t{bytes} + 1) * ((2 * sizeof(Node)) + sizeof(std::uint32_t)));
}

std::size_t StopMatcher::bytes() const {
  return sizeof(StopMatcher) + (nodes_.capacity() * sizeof(Node));
}

std::uint32_t StopMatcher::Child(std::uint32_t node, unsigned char byte) const {
  if (node == 0) {
    return root_[byte];
  }
  for (std::uint32_t c = nodes_[node].child; c != 0; c = nodes_[c].sibling) {
    if (nodes_[c].byte == byte) {
      return c;
    }
  }
  return 0;
}

std::uint32_t StopMatcher::Next(std::uint32_t state, unsigned char byte) const {
  for (;;) {
    const std::uint32_t c = Child(state, byte);
    if (c != 0 || state == 0) {
      return c;
    }
    state = nodes_[state].fail;
  }
}

StopMatcher StopMatcher::Build(std::span<const std::string_view> stops) {
  auto built = Build(stops, nullptr, nullptr);
  return built ? std::move(*built) : StopMatcher();  // uncharged: always built
}

std::expected<StopMatcher, std::uint64_t> StopMatcher::Build(
    std::span<const std::string_view> stops, RequestMemory* memory, MemoryCharge* charge) {
  const auto grow = [&](std::size_t bytes) {
    return memory == nullptr || charge == nullptr || charge->Add(*memory, bytes);
  };
  StopMatcher m;
  if (!grow(64 * sizeof(Node))) {
    return std::unexpected(std::uint64_t{64 * sizeof(Node)});
  }
  m.nodes_.reserve(64);
  m.nodes_.emplace_back();  // the root
  m.count_ = stops.size();
  for (std::string_view s : stops) {
    m.longest_ = std::max(m.longest_, s.size());
    std::uint32_t node = 0;
    for (const char ch : s) {
      const auto byte = static_cast<unsigned char>(ch);
      std::uint32_t next = m.Child(node, byte);
      if (next == 0) {
        if (m.nodes_.size() == m.nodes_.capacity()) {
          const std::size_t more = 2 * m.nodes_.capacity();
          if (!grow(more * sizeof(Node))) {
            return std::unexpected(std::uint64_t{more * sizeof(Node)});
          }
          m.nodes_.reserve(more);
        }
        next = static_cast<std::uint32_t>(m.nodes_.size());
        Node n;
        n.depth = m.nodes_[node].depth + 1;
        n.byte = byte;
        if (node == 0) {
          m.root_[byte] = next;
        } else {
          n.sibling = m.nodes_[node].child;
          m.nodes_[node].child = next;
        }
        m.nodes_.push_back(n);
      }
      node = next;
    }
    if (node != 0) {
      m.nodes_[node].out = m.nodes_[node].depth;  // a stop string ends here
    }
  }
  std::vector<std::uint32_t> queue;
  if (!grow(m.nodes_.size() * sizeof(std::uint32_t))) {
    return std::unexpected(std::uint64_t{m.nodes_.size() * sizeof(std::uint32_t)});
  }
  queue.reserve(m.nodes_.size());
  for (const std::uint32_t c : m.root_) {
    if (c != 0) {
      queue.push_back(c);  // fail = 0
    }
  }
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const std::uint32_t u = queue[head];
    for (std::uint32_t v = m.nodes_[u].child; v != 0; v = m.nodes_[v].sibling) {
      const unsigned char byte = m.nodes_[v].byte;
      std::uint32_t f = m.nodes_[u].fail;
      std::uint32_t link = m.Child(f, byte);
      while (link == 0 && f != 0) {
        f = m.nodes_[f].fail;
        link = m.Child(f, byte);
      }
      m.nodes_[v].fail = link;
      if (m.nodes_[v].out == 0) {
        m.nodes_[v].out = m.nodes_[link].out;
      }
      queue.push_back(v);
    }
  }
  if (m.nodes_.capacity() > m.nodes_.size()) {
    if (!grow(m.nodes_.size() * sizeof(Node))) {
      return std::unexpected(std::uint64_t{m.nodes_.size() * sizeof(Node)});
    }
    std::vector<Node>(m.nodes_.begin(), m.nodes_.end()).swap(m.nodes_);
  }
  return m;
}

// ---------------------------------------------------------------- OutputText

OutputText::OutputText(const std::vector<std::string>& stops) {
  std::vector<std::string_view> views;
  views.reserve(stops.size());
  for (const std::string& s : stops) {
    if (!s.empty()) {
      views.emplace_back(s);  // an empty one matches nowhere (the route refuses one)
    }
  }
  if (!views.empty()) {
    stops_ = std::make_shared<const StopMatcher>(StopMatcher::Build(views));
  }
}

OutputText::Out OutputText::Reasoning(std::string_view text) {
  if (stopped_) {
    return {};
  }
  had_reasoning_ = true;
  return {.reasoning = std::string(text), .content = {}, .scores = {}};
}

std::vector<TokenLogprob> OutputText::Release(std::size_t boundary) {
  std::vector<TokenLogprob> out;
  std::size_t n = 0;
  while (n < placed_.size() && placed_[n].start < boundary) {
    out.push_back(std::move(placed_[n].score));
    ++n;
  }
  placed_.erase(placed_.begin(), placed_.begin() + static_cast<std::ptrdiff_t>(n));
  return out;
}

OutputText::Out OutputText::Content(std::string_view text, std::vector<TokenLogprob> scores) {
  if (stopped_) {
    return {};
  }
  std::size_t trimmed = 0;
  if (!content_started_ && had_reasoning_) {
    while (!text.empty() && (text.front() == '\n' || text.front() == ' ')) {
      text.remove_prefix(1);
      ++trimmed;
    }
  }
  // Each scored token is placed by the text before it in this call; one
  // whose bytes were all dropped with the answer's leading whitespace goes
  // with them.
  std::size_t offset = 0;
  for (auto& score : scores) {
    const std::size_t start = offset;
    offset += score.text_bytes;
    if (start < trimmed && (score.text_bytes == 0 || start + score.text_bytes <= trimmed)) {
      continue;
    }
    placed_.push_back(
        {.start = fed_ + (start > trimmed ? start - trimmed : 0), .score = std::move(score)});
  }
  if (text.empty()) {
    return {};
  }
  content_started_ = true;
  fed_ += text.size();
  if (!stops_) {
    return {.reasoning = {}, .content = std::string(text), .scores = Release(fed_)};
  }
  const std::size_t fresh = held_.size();
  held_ += text;
  std::size_t first = std::string::npos;
  std::size_t matched_len = 0;
  std::uint32_t state = state_;
  for (std::size_t i = fresh; i < held_.size(); ++i) {
    state = stops_->Next(state, static_cast<unsigned char>(held_[i]));
    if (const std::uint32_t matched = stops_->matched(state); matched != 0) {
      const std::size_t pos = i + 1 - matched;
      if (pos < first || (pos == first && matched > matched_len)) {
        first = pos;
        matched_len = matched;
      }
    }
  }
  state_ = state;
  if (first != std::string::npos) {
    matched_stop_ = held_.substr(first, matched_len);
    Out out{
        .reasoning = {}, .content = held_.substr(held_start_, first - held_start_), .scores = {}};
    // The tokens that start before the stop string do; the one holding its
    // first byte is the last.
    out.scores = Release(fed_ - held_.size() + first);
    placed_.clear();
    held_.clear();
    held_start_ = 0;
    stopped_ = true;
    return out;
  }
  const std::size_t hold = stops_->depth(state);
  const std::size_t end = held_.size() - hold;
  Out out{.reasoning = {}, .content = held_.substr(held_start_, end - held_start_), .scores = {}};
  out.scores = Release(fed_ - hold);
  held_start_ = end;
  if (held_start_ >= hold) {
    held_.erase(0, held_start_);
    held_start_ = 0;
  }
  return out;
}

OutputText::Out OutputText::Boundary() {
  state_ = 0;
  return Finish();
}

OutputText::Out OutputText::Finish() {
  held_.erase(0, held_start_);
  held_start_ = 0;
  Out out{.reasoning = {}, .content = std::move(held_), .scores = {}};
  held_.clear();
  if (!stopped_) out.scores = Release(std::numeric_limits<std::size_t>::max());
  placed_.clear();
  return out;
}

}  // namespace llmp::runtime::api
