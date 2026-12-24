// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/tool_calls.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <unordered_set>
#include <utility>

namespace llmp::chat {
namespace {
namespace j = base::json;
using detail::ToolCursor;
using detail::ToolEnvelopeCursor;
using detail::ToolObjectCursor;
using detail::ToolScan;
using EnvelopeInfo = detail::ToolEnvelopeInfo;

std::unexpected<std::string> Bad(std::string_view message) {
  return std::unexpected(std::string(message));
}
// Internal representations can grow beyond admitted raw bytes through JSON
// quoting and envelope keys. Share these checked bounds with prepayment; the
// caller's depth, value-count and decoded-string bounds still apply to JSON.
std::optional<std::size_t> OutputJsonBytes(std::size_t raw) {
  std::size_t bytes = 0;
  if (__builtin_mul_overflow(raw, std::size_t{6}, &bytes) ||
      __builtin_add_overflow(bytes, std::size_t{32}, &bytes))
    return {};
  return bytes;
}
std::optional<std::size_t> DefinitionJsonBytes(const ToolDefinition& definition) {
  std::size_t bytes = 0;
  if (__builtin_add_overflow(definition.name.size(), definition.description.size(), &bytes) ||
      __builtin_mul_overflow(bytes, std::size_t{6}, &bytes) ||
      __builtin_add_overflow(bytes, definition.parameters_json.size(), &bytes) ||
      __builtin_add_overflow(bytes, definition.function_json.size(), &bytes) ||
      __builtin_add_overflow(bytes, std::size_t{128}, &bytes))
    return {};
  return bytes;
}
bool Space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
std::string_view Strip(std::string_view s) {
  while (!s.empty() && Space(s.front())) s.remove_prefix(1);
  while (!s.empty() && Space(s.back())) s.remove_suffix(1);
  return s;
}
std::string_view Unwrap(std::string_view s, bool trim) {
  if (!trim) return s;
  if (s.starts_with('\n')) s.remove_prefix(1);
  if (s.ends_with('\n')) s.remove_suffix(1);
  return s;
}
// The decoded strings that generated documents may carry; nesting follows
// the caller's JSON depth (api::kMaxJsonDepth for served requests).
j::Limits SmallLimits(std::size_t bytes) {
  return {.max_bytes = bytes, .max_depth = 1, .max_values = 1, .max_string_bytes = bytes};
}

std::string Json(j::Value value) {
  std::string out;
  j::AppendValue(value, out);
  return out;
}

// Schema conversion reads `type` (a name or a list) and, minimally, the
// alternatives of anyOf/oneOf (schemas with a `type`, or bare type names).
enum TypeBit : unsigned {
  kString = 1,
  kInteger = 2,
  kNumber = 4,
  kBoolean = 8,
  kObject = 16,
  kArray = 32,
  kNull = 64,
};
unsigned TypeBits(std::string_view type) {
  if (type == "string") return kString;
  if (type == "integer") return kInteger;
  if (type == "number") return kNumber;
  if (type == "boolean") return kBoolean;
  if (type == "object") return kObject;
  if (type == "array") return kArray;
  if (type == "null") return kNull;
  return 0U;
}
unsigned TypeField(std::optional<j::Value> type) {
  if (!type) return 0;
  if (type->is_string()) return TypeBits(type->string());
  unsigned mask = 0;
  if (type->is_array())
    for (std::size_t i = 0; i < type->size(); ++i)
      if (type->at(i).is_string()) mask |= TypeBits(type->at(i).string());
  return mask;
}
unsigned SchemaTypes(std::optional<j::Value> schema) {
  if (!schema || !schema->is_object()) return 0;
  unsigned mask = TypeField(schema->find("type"));
  for (const std::string_view key : {std::string_view("anyOf"), std::string_view("oneOf")}) {
    const auto alternatives = schema->find(key);
    if (!alternatives || !alternatives->is_array()) continue;
    for (std::size_t i = 0; i < alternatives->size(); ++i) {
      const auto alternative = alternatives->at(i);
      if (alternative.is_string())
        mask |= TypeBits(alternative.string());
      else if (alternative.is_object())
        mask |= TypeField(alternative.find("type"));
    }
  }
  return mask;
}
bool SchemaAccepts(unsigned mask, j::Value value) {
  switch (value.kind()) {
    case j::Kind::kNull:
      return (mask & kNull) != 0;
    case j::Kind::kFalse:
    case j::Kind::kTrue:
      return (mask & kBoolean) != 0;
    case j::Kind::kNumber:
      return (mask & kNumber) != 0 || ((mask & kInteger) != 0 && value.is_integer());
    case j::Kind::kString:
      return (mask & kString) != 0;
    case j::Kind::kArray:
      return (mask & kArray) != 0;
    case j::Kind::kObject:
      return (mask & kObject) != 0;
  }
  return false;
}
// A raw tagged value: a JSON string unless an explicit encoding or a schema
// admitting a non-string type says JSON; only those values are parsed.
ToolStatus AppendScalar(std::string_view value, unsigned schema, std::optional<bool> string,
                        const j::Limits& limits, std::string& out) {
  const bool json = string ? !*string : (schema & ~static_cast<unsigned>(kString)) != 0;
  if (!json) {
    j::AppendQuoted(value, out);
    return {};
  }
  auto parsed = j::Parse(value, limits);
  if (string) {
    if (!parsed) return Bad("tool parameter contains invalid JSON");
    j::AppendValue(parsed->root(), out);
    return {};
  }
  if (parsed && !parsed->root().is_string() && SchemaAccepts(schema, parsed->root()))
    j::AppendValue(parsed->root(), out);
  else
    j::AppendQuoted(value, out);
  return {};
}

// A candidate token extends the committed pending bytes without copying them.
// Subviews and searches can span the join; only short name/header lookup keys
// are materialized. Argument payload is never copied for vocabulary probes.
class JoinedText {
 public:
  JoinedText(std::string_view first, std::string_view second = {})
      : first_(first), second_(second) {}
  std::size_t size() const { return first_.size() + second_.size(); }
  bool empty() const { return size() == 0; }
  char operator[](std::size_t i) const {
    return i < first_.size() ? first_[i] : second_[i - first_.size()];
  }
  char front() const { return (*this)[0]; }
  char back() const { return (*this)[size() - 1]; }
  JoinedText substr(std::size_t at, std::size_t count = std::string_view::npos) const {
    at = std::min(at, size());
    count = std::min(count, size() - at);
    if (at >= first_.size()) return {second_.substr(at - first_.size(), count)};
    const auto a = first_.substr(at, count);
    return {a, second_.substr(0, count - a.size())};
  }
  void remove_prefix(std::size_t n) { *this = substr(n); }
  void remove_suffix(std::size_t n) { *this = substr(0, size() - n); }
  bool starts_with(std::string_view prefix) const {
    if (prefix.size() > size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i)
      if ((*this)[i] != prefix[i]) return false;
    return true;
  }
  std::size_t find(std::string_view needle, std::size_t at = 0) const {
    for (; at <= size() && needle.size() <= size() - at; ++at)
      if (substr(at).starts_with(needle)) return at;
    return std::string_view::npos;
  }
  // A view when the bytes are in one piece (the parser's own buffer).
  std::optional<std::string_view> contiguous() const {
    if (second_.empty()) return first_;
    if (first_.empty()) return second_;
    return std::nullopt;
  }
  explicit operator std::string() const { return std::string(first_) + std::string(second_); }

 private:
  std::string_view first_, second_;
};
JoinedText Strip(JoinedText s) {
  while (!s.empty() && Space(s.front())) s.remove_prefix(1);
  while (!s.empty() && Space(s.back())) s.remove_suffix(1);
  return s;
}
bool PrefixOf(JoinedText prefix, std::string_view text) {
  if (prefix.size() > text.size()) return false;
  for (std::size_t i = 0; i < prefix.size(); ++i)
    if (prefix[i] != text[i]) return false;
  return true;
}
bool PrefixOf(std::string_view prefix, std::string_view text) { return text.starts_with(prefix); }
bool HasText(JoinedText text) { return !Strip(text).empty(); }

// The first needle outside a quoted string. A partial needle (or quote) at
// the end holds the scan there. Nesting is a count: only whether a closing
// bracket is inside a value matters. `watch` tokens are recorded (the first
// one) without ending the scan.
template <class Text>
std::optional<std::size_t> Outside(Text text, std::string_view needle, std::string_view quote,
                                   ToolScan& scan, std::string_view second = {},
                                   std::string_view third = {}, bool structured = true,
                                   std::span<const std::string> watch = {}) {
  while (scan.at < text.size()) {
    const auto rest = text.substr(scan.at);
    const auto boundary = [&](std::string_view token) {
      if (token.empty() || !rest.starts_with(token)) return false;
      // An XML-like boundary outside a quoted string closes a malformed JSON
      // value too: unclosed braces must not turn a fully closed bad call into
      // a length-truncated call that would silently disappear.
      return scan.depth == 0 ||
             (token.front() != '}' && token.front() != ']' && token.front() != ',');
    };
    if (!scan.quoted && (boundary(needle) || boundary(second) || boundary(third))) return scan.at;
    if (scan.quoted) {
      if (quote == "\"" && !scan.escaped && rest.front() == '\\') {
        scan.escaped = true;
        ++scan.at;
        continue;
      }
      if (!scan.escaped && rest.starts_with(quote)) {
        scan.quoted = false;
        scan.at += quote.size();
        continue;
      }
      if (!scan.escaped && rest.size() < quote.size() && PrefixOf(rest, quote)) return {};
      scan.escaped = false;
    } else {
      if (structured && rest.starts_with(quote)) {
        scan.quoted = true;
        scan.at += quote.size();
        continue;
      }
      if ((structured && rest.size() < quote.size() && PrefixOf(rest, quote)) ||
          (rest.size() < needle.size() && PrefixOf(rest, needle)) ||
          (rest.size() < second.size() && PrefixOf(rest, second)) ||
          (rest.size() < third.size() && PrefixOf(rest, third)))
        return {};
      for (const auto& token : watch) {
        if (token.empty()) continue;
        if (rest.size() < token.size() && PrefixOf(rest, token)) return {};
        if (scan.alias_at == std::string::npos && rest.starts_with(token)) {
          scan.alias_at = scan.at;
          scan.alias_bytes = token.size();
        }
      }
      const char c = rest.front();
      if (structured && (c == '{' || c == '[')) ++scan.depth;
      if ((c == '}' || c == ']') && scan.depth != 0) --scan.depth;
    }
    ++scan.at;
  }
  return {};
}

// Advance only through newly appended bytes. Projections of the current field
// remain provisional until a top-level comma; this preserves the lexical
// treatment of malformed values and duplicate names. Only bounded key/name
// slices are materialized, never argument payloads.
template <class Text>
EnvelopeInfo Envelope(Text text, const ToolCallFormat& format, const ToolRequest& request,
                      ToolEnvelopeCursor& scan) {
  using Phase = ToolEnvelopeCursor::Phase;
  const auto project = [&](bool ended) {
    auto info = scan.committed;
    if (scan.arguments_key) info.arguments = true;
    if (scan.name_key) {
      info.name = true;
      const auto encoded = text.substr(scan.value_start, scan.trim_end - scan.value_start);
      // A name string still open (its last quote escaped) is incomplete.
      if (!scan.quoted && encoded.size() >= 2 && encoded.front() == '"' && encoded.back() == '"' &&
          encoded.size() <= (6 * request.NameBytes()) + 2) {
        const auto bytes = static_cast<std::string>(encoded);
        auto parsed = j::Parse(bytes, SmallLimits(bytes.size()));
        if (parsed && parsed->root().is_string()) {
          const auto name = parsed->root().string();
          info.allowed = request.choice().kind == ToolChoiceKind::kNamed
                             ? name == request.choice().name
                             : request.Declared(name);
        }
      } else if (!ended) {
        info.name = false;
      }
    }
    return info;
  };
  const auto previous_trim = scan.trim_end;
  const auto previous_phase = scan.phase;
  const bool inside_braces =
      format.bare_envelope || (format.call_begin == "{" && format.call_end == "}");
  while (scan.at < text.size() && scan.phase != Phase::kStopped) {
    const char ch = text[scan.at];
    switch (scan.phase) {
      case Phase::kBetween:
        if (inside_braces) {
          if (Space(ch) || ch == ',') {
            ++scan.at;
          } else if (ch == '"') {
            scan.key_start = scan.at++;
            scan.escaped = false;
            scan.phase = Phase::kKey;
          } else {
            scan.phase = Phase::kStopped;
          }
        } else if (scan.key_start == std::string::npos) {
          if (Space(ch)) {
            ++scan.at;
          } else {
            scan.phase = Phase::kStopped;
          }
        } else if (scan.key_start == 0) {
          if (Space(ch)) {
            ++scan.at;
          } else if (ch == '{') {
            scan.key_start = ++scan.at;
          } else {
            scan.phase = Phase::kStopped;
          }
        } else if (Space(ch)) {
          ++scan.at;
        } else if (scan.trim_end == 0 && ch == '}') {
          scan.key_start = std::string::npos;
          ++scan.at;
        } else if (ch == '"') {
          scan.key_start = scan.at++;
          scan.escaped = false;
          scan.phase = Phase::kKey;
        } else {
          scan.phase = Phase::kStopped;
        }
        break;
      case Phase::kKey:
        ++scan.at;
        if (!scan.escaped && ch == '"') {
          scan.name_key = scan.arguments_key = false;
          if (scan.at - scan.key_start <=
              (6 * std::max(format.name_key.size(), format.arguments_key.size())) + 2) {
            const auto bytes =
                static_cast<std::string>(text.substr(scan.key_start, scan.at - scan.key_start));
            auto parsed = j::Parse(bytes, SmallLimits(bytes.size()));
            if (parsed && parsed->root().is_string()) {
              scan.name_key = parsed->root().string() == format.name_key;
              scan.arguments_key = parsed->root().string() == format.arguments_key;
            }
          }
          scan.phase = Phase::kColon;
        } else {
          scan.escaped = !scan.escaped && ch == '\\';
        }
        break;
      case Phase::kColon:
        if (Space(ch)) {
          ++scan.at;
        } else if (ch == ':') {
          ++scan.at;
          scan.phase = Phase::kValueStart;
        } else {
          scan.phase = Phase::kStopped;
        }
        break;
      case Phase::kValueStart:
        if (Space(ch)) {
          ++scan.at;
        } else {
          scan.value_start = scan.trim_end = scan.at;
          scan.depth = 0;
          scan.quoted = scan.escaped = false;
          scan.phase = Phase::kValue;
        }
        break;
      case Phase::kValue:
        if (!scan.quoted && scan.depth == 0 &&
            (ch == ',' || (!format.bare_envelope && ch == '}'))) {
          scan.committed = scan.projected = project(true);
          ++scan.at;
          if (!format.bare_envelope && ch == '}') {
            scan.key_start = std::string::npos;
          }
          scan.phase = Phase::kBetween;
          break;
        }
        if (scan.quoted) {
          if (!scan.escaped && ch == '\\') {
            scan.escaped = true;
          } else {
            if (!scan.escaped && ch == '"') scan.quoted = false;
            scan.escaped = false;
          }
        } else if (ch == '"') {
          scan.quoted = true;
        } else if (ch == '{' || ch == '[') {
          ++scan.depth;
        } else if ((ch == '}' || ch == ']') && scan.depth != 0) {
          --scan.depth;
        }
        ++scan.at;
        if (!Space(ch)) scan.trim_end = scan.at;
        break;
      case Phase::kStopped:
        break;
    }
  }
  if (scan.phase == Phase::kValue &&
      (scan.trim_end != previous_trim || previous_phase != Phase::kValue))
    scan.projected = project(false);
  else if (scan.phase != Phase::kValue)
    scan.projected = scan.committed;
  return scan.projected;
}
// The decoded prefix of an open JSON string (raw bytes after its opening
// quote), stopping before an incomplete escape. Empty optional: not a valid
// JSON string prefix.
std::optional<std::string> JsonStringPrefix(std::string_view raw) {
  std::string out;
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const char ch = raw[i];
    if (static_cast<unsigned char>(ch) < 0x20 || ch == '"') return std::nullopt;
    if (ch != '\\') {
      out += ch;
      continue;
    }
    if (i + 1 == raw.size()) return out;
    const char e = raw[++i];
    if (e == 'u') {
      if (raw.size() - i - 1 < 4) return out;
      // A complete \u escape: decode through the JSON parser (surrogates).
      std::string piece = "\"\\u" + std::string(raw.substr(i + 1, 4));
      if (raw.size() - i - 5 >= 6 && raw.substr(i + 5, 2) == "\\u") {
        piece += raw.substr(i + 5, 6);
        piece += '"';
        if (auto pair = j::Parse(piece, SmallLimits(piece.size())); pair) {
          out += pair->root().string();
          i += 10;
          continue;
        }
        piece.resize(6);
      }
      piece += '"';
      auto single = j::Parse(piece, SmallLimits(piece.size()));
      if (!single) {
        // A high surrogate whose low half has not arrived yet.
        const auto hex = raw.substr(i + 1, 4);
        if ((hex[0] == 'd' || hex[0] == 'D') && std::string_view("89abAB").contains(hex[1]))
          return out;
        return std::nullopt;
      }
      out += single->root().string();
      i += 4;
      continue;
    }
    const std::string_view simple = "\"\\/bfnrt";
    const auto at = simple.find(e);
    if (at == std::string_view::npos) return std::nullopt;
    out += std::string_view("\"\\/\b\f\n\r\t")[at];
  }
  return out;
}

// Implicit conversion only recognizes schema-admitted non-string values.
// Keep the lexical decision identical in streaming and final parsing: unknown
// schemas and non-container types cannot make raw braces/quotes hide tags.
int ParameterSyntax(unsigned schema, std::optional<bool> string) {
  if (string) return *string ? 0 : 1;  // raw text, or explicitly encoded JSON
  return ((schema & kObject) != 0 ? 2 : 0) | ((schema & kArray) != 0 ? 4 : 0);
}
template <class Text>
bool StructuredValue(Text body, int syntax) {
  if (syntax == 1) return true;
  body = Strip(body);
  return !body.empty() &&
         (((syntax & 2) != 0 && body.front() == '{') || ((syntax & 4) != 0 && body.front() == '['));
}

struct TaggedBoundary {
  std::size_t at, bytes;
};
struct ParameterHeader {
  std::string_view begin, name_end;
};
template <class Text>
std::string_view CallEnd(Text rest, const ToolCallFormat& format) {
  if (rest.starts_with(format.call_end)) return format.call_end;
  for (const auto& alias : format.call_end_aliases)
    if (rest.starts_with(alias)) return alias;
  return {};
}
template <class Text>
ParameterHeader Header(Text rest, const ToolCallFormat& format) {
  if (rest.starts_with(format.parameter_begin))
    return {format.parameter_begin, format.parameter_name_end};
  for (const auto& alias : format.parameter_aliases)
    if (rest.starts_with(alias.begin)) return {alias.begin, alias.name_end};
  return {};
}
template <class Text>
bool PartialTaggedBoundary(Text rest, const ToolCallFormat& format) {
  if (PrefixOf(rest, format.call_end) || PrefixOf(rest, format.parameter_begin)) return true;
  return std::ranges::any_of(format.call_end_aliases,
                             [&](const auto& alias) { return PrefixOf(rest, alias); }) ||
         std::ranges::any_of(format.parameter_aliases,
                             [&](const auto& alias) { return PrefixOf(rest, alias.begin); });
}
// Phases: 0 the call name, 1 between parameters, 3 a value's start, 2 inside
// a value. Text between parameters that cannot begin a boundary is outside
// the grammar at once, so a probe never scans it again.
using TaggedFound = std::expected<std::optional<TaggedBoundary>, std::string>;
template <class Text>
TaggedFound TaggedEnd(Text body, const ToolCallFormat& format, const ToolRequest& request,
                      ToolScan& scan, unsigned& phase, int& json, std::size_t& call_name_end,
                      std::size_t& header_search) {
  if (phase == 0) {
    if (format.name_end.empty()) {
      std::size_t best = std::string_view::npos;
      std::size_t longest = 0;
      const auto consider = [&](std::string_view boundary) {
        if (boundary.empty()) return;
        longest = std::max(longest, boundary.size());
        const auto pos = body.find(boundary, scan.at);
        if (pos != std::string_view::npos && (best == std::string_view::npos || pos < best)) {
          best = pos;
        }
      };
      consider(format.parameter_begin);
      consider(format.call_end);
      for (const auto& alias : format.parameter_aliases) {
        consider(alias.begin);
      }
      for (const auto& alias : format.call_end_aliases) {
        consider(alias);
      }
      if (best == std::string_view::npos) {
        scan.at = body.size() >= longest ? std::max(scan.at, body.size() - longest + 1) : scan.at;
        return std::nullopt;
      }
      call_name_end = best;
      scan.at = best;
      phase = 1;
    } else {
      call_name_end = body.find(format.name_end, scan.at);
      if (call_name_end == std::string_view::npos) {
        scan.at =
            body.size() >= format.name_end.size() ? body.size() - format.name_end.size() + 1 : 0;
        return std::nullopt;
      }
      scan.at = call_name_end + format.name_end.size();
      phase = 1;
    }
  }
  const auto call_name = Strip(body.substr(0, call_name_end));
  for (;;) {
    if (phase == 1) {
      while (scan.at < body.size() && Space(body[scan.at])) ++scan.at;
      const auto rest = body.substr(scan.at);
      if (const auto end = CallEnd(rest, format); !end.empty())
        return TaggedBoundary{scan.at, end.size()};
      if (PartialTaggedBoundary(rest, format)) return std::nullopt;
      const auto header = Header(rest, format);
      if (header.begin.empty()) return Bad("invalid tool parameter boundary");
      const auto name_at = scan.at + header.begin.size();
      const auto end = body.find(header.name_end, std::max(name_at, header_search));
      if (end == std::string_view::npos) {
        header_search = body.size() >= header.name_end.size()
                            ? std::max(name_at, body.size() - header.name_end.size() + 1)
                            : name_at;
        return std::nullopt;
      }
      header_search = end;
      const auto name = body.substr(name_at, end - name_at);
      auto value_at = end + header.name_end.size();
      std::optional<bool> string;
      if (!format.string_suffix.empty()) {
        const auto suffix = body.substr(value_at);
        if (suffix.starts_with(format.string_suffix)) {
          string = true;
          value_at += format.string_suffix.size();
        } else if (suffix.starts_with(format.json_suffix)) {
          string = false;
          value_at += format.json_suffix.size();
        } else if (PrefixOf(suffix, format.string_suffix) || PrefixOf(suffix, format.json_suffix)) {
          return std::nullopt;
        } else {
          return Bad("tool parameter needs an encoding suffix");
        }
      }
      json = ParameterSyntax(SchemaTypes(request.Parameter(static_cast<std::string>(call_name),
                                                           static_cast<std::string>(name))),
                             string);
      scan.at = value_at;
      header_search = 0;
      phase = 3;
    }
    if (phase == 3) {
      while (scan.at < body.size() && Space(body[scan.at])) ++scan.at;
      if (scan.at == body.size()) return std::nullopt;
      json = StructuredValue(body.substr(scan.at), json) ? 1 : 0;
      scan.alias_at = std::string::npos;
      phase = 2;
    }
    const auto end = Outside(body, format.call_end, "\"", scan, format.parameter_begin,
                             format.parameter_end, json == 1, format.call_end_aliases);
    if (!end) return std::nullopt;
    if (body.substr(*end).starts_with(format.call_end))
      return TaggedBoundary{*end, format.call_end.size()};
    if (body.substr(*end).starts_with(format.parameter_end)) scan.at += format.parameter_end.size();
    scan.alias_at = std::string::npos;
    phase = 1;
  }
}

// ---- Object notation: one byte-stepped grammar --------------------------
//
// object := '{' (member (',' member)*)? '}'; member := key ':' value;
// key := quoted | bare (bytes up to ':', trimmed, nonempty, no ",{}[]");
// value := object | '[' (value (',' value)*)? ']' | quoted | scalar;
// quoted := quote raw-bytes quote (a JSON string when the quote is '"');
// scalar := true | false | null | null_word | a JSON number.
// Whitespace separates tokens. The caller treats call_end outside a string
// as the call's boundary, before stepping.
constexpr std::uint8_t kNumberDead = 9;
std::uint8_t NumberStep(std::uint8_t state, char ch) {
  const bool digit = ch >= '0' && ch <= '9';
  const bool exponent = ch == 'e' || ch == 'E';
  switch (state) {
    case 0:  // start
      if (ch == '-') return 1;
      if (ch == '0') return 2;
      return digit ? 3 : kNumberDead;
    case 1:  // after '-'
      if (ch == '0') return 2;
      return digit ? 3 : kNumberDead;
    case 2:  // a leading zero
      if (ch == '.') return 4;
      return exponent ? 6 : kNumberDead;
    case 3:  // integer digits
      if (digit) return 3;
      if (ch == '.') return 4;
      return exponent ? 6 : kNumberDead;
    case 4:  // after '.'
      return digit ? 5 : kNumberDead;
    case 5:  // fraction digits
      if (digit) return 5;
      return exponent ? 6 : kNumberDead;
    case 6:  // after 'e'
      if (ch == '+' || ch == '-') return 7;
      return digit ? 8 : kNumberDead;
    case 7:  // after the exponent sign
    case 8:  // exponent digits
      return digit ? 8 : kNumberDead;
    default:
      return kNumberDead;
  }
}
bool NumberComplete(std::uint8_t state) {
  return state == 2 || state == 3 || state == 5 || state == 8;
}
std::array<std::string_view, 4> Words(const ToolCallFormat& format) {
  return {"true", "false", "null", format.null_word};
}
int HexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// One grammar for sampling probes (out == nullptr) and conversion to JSON.
class ObjectGrammar {
 public:
  // Conversion also refuses a key repeated within one object, as JSON
  // documents in this runtime do (keys: one set per open container).
  using Keys = std::vector<std::unordered_set<std::string>>;
  ObjectGrammar(const ToolCallFormat& format, std::size_t max_depth, Keys* keys = nullptr)
      : format_(format), max_depth_(std::min<std::size_t>(max_depth, 64)), keys_(keys) {}
  // False: the byte is outside the grammar (the cursor is then rejected).
  bool Step(ToolObjectCursor& c, char ch, std::string* out, std::string& scratch) const {
    using S = ToolObjectCursor::State;
    const std::string_view q = format_.quote;
    const auto reject = [&c] {
      c.state = S::kRejected;
      return false;
    };
    for (;;) {
      switch (c.state) {
        case S::kValue:
        case S::kValueOrClose:
          if (Space(ch)) return true;
          if (c.state == S::kValueOrClose && ch == ']') return Close(c, ch, out);
          if (ch == '{' || ch == '[') {
            if ((c.depth == 0 && ch != '{') || c.depth + 1 > max_depth_) return reject();
            if (ch == '{')
              c.objects |= std::uint64_t{1} << c.depth;
            else
              c.objects &= ~(std::uint64_t{1} << c.depth);
            ++c.depth;
            if (keys_) keys_->emplace_back();
            if (out) *out += ch;
            c.state = ch == '{' ? S::kKeyOrClose : S::kValueOrClose;
            return true;
          }
          if (c.depth == 0) return reject();
          if (!q.empty() && ch == q.front()) {
            c.key = false;
            return OpenQuote(c, out, scratch);
          }
          return StartScalar(c, ch, scratch, out) || reject();
        case S::kKeyOrClose:
        case S::kKey:
          if (Space(ch)) return true;
          if (c.state == S::kKeyOrClose && ch == '}') return Close(c, ch, out);
          if (!q.empty() && ch == q.front()) {
            c.key = true;
            return OpenQuote(c, out, scratch);
          }
          if (ch == ':' || ch == ',' || ch == '{' || ch == '}' || ch == '[' || ch == ']')
            return reject();
          c.key_text = true;
          if (out) scratch.assign(1, ch);
          c.state = S::kBareKey;
          return true;
        case S::kQuoteOpen:
          if (ch == q[c.matched]) {
            if (++c.matched == q.size()) EnterString(c, out, scratch);
            return true;
          }
          // Not a quote: only a bare key may begin with these bytes.
          if (!c.key) return reject();
          c.key_text = HasText(JoinedText(q.substr(0, c.matched)));
          if (out) scratch.assign(q.substr(0, c.matched));
          c.matched = 0;
          c.state = S::kBareKey;
          continue;
        case S::kBareKey:
          if (ch == ':') {
            if (!c.key_text) return reject();
            if (out) {
              const auto key = Strip(std::string_view(scratch));
              if (!NewKey(key)) return reject();
              j::AppendQuoted(key, *out);
              *out += ':';
            }
            c.state = S::kValue;
            return true;
          }
          if (ch == ',' || ch == '{' || ch == '}' || ch == '[' || ch == ']') return reject();
          c.key_text = c.key_text || !Space(ch);
          if (out) scratch += ch;
          return true;
        case S::kColon:
          if (Space(ch)) return true;
          if (ch != ':') return reject();
          if (out) *out += ':';
          c.state = S::kValue;
          return true;
        case S::kQuoted:
          return QuotedByte(c, ch, out, scratch) || reject();
        case S::kJsonString:
          return JsonStringByte(c, ch, out, scratch) || reject();
        case S::kScalar:
          if (Space(ch) || ch == ',' || ch == '}' || ch == ']') {
            if (!FinishScalar(c, scratch, out)) return reject();
            c.state = S::kAfterValue;
            continue;
          }
          return ScalarByte(c, ch, scratch, out) || reject();
        case S::kAfterValue: {
          if (Space(ch)) return true;
          const bool object = ((c.objects >> (c.depth - 1)) & 1U) != 0;
          if (ch == ',') {
            if (out) *out += ',';
            c.state = object ? S::kKey : S::kValue;
            return true;
          }
          if (ch == (object ? '}' : ']')) return Close(c, ch, out);
          return reject();
        }
        case S::kDone:
          return Space(ch) || reject();
        case S::kRejected:
          return false;
      }
      return reject();
    }
  }
  // Inside a string, call_end text is literal; elsewhere it bounds the call.
  static bool InString(const ToolObjectCursor& c) {
    return c.state == ToolObjectCursor::State::kQuoted ||
           c.state == ToolObjectCursor::State::kJsonString;
  }

 private:
  bool Close(ToolObjectCursor& c, char ch, std::string* out) const {
    if (out) *out += ch;
    if (keys_ && !keys_->empty()) keys_->pop_back();
    --c.depth;
    c.state = c.depth == 0 ? ToolObjectCursor::State::kDone : ToolObjectCursor::State::kAfterValue;
    return true;
  }
  bool OpenQuote(ToolObjectCursor& c, std::string* out, std::string& scratch) const {
    c.matched = 1;
    if (format_.quote.size() == 1)
      EnterString(c, out, scratch);
    else
      c.state = ToolObjectCursor::State::kQuoteOpen;
    return true;
  }
  void EnterString(ToolObjectCursor& c, std::string* out, std::string& scratch) const {
    c.matched = 0;
    c.escape = 0;
    c.high_surrogate = false;
    if (out) scratch.clear();
    if (format_.quote == "\"") {
      if (out) scratch = "\"";
      c.state = ToolObjectCursor::State::kJsonString;
    } else {
      c.state = ToolObjectCursor::State::kQuoted;
    }
  }
  bool NewKey(std::string_view key) const {
    return !keys_ || keys_->empty() || keys_->back().emplace(key).second;
  }
  bool CloseString(ToolObjectCursor& c, std::string* out, std::string& scratch) const {
    c.matched = 0;
    c.state = c.key ? ToolObjectCursor::State::kColon : ToolObjectCursor::State::kAfterValue;
    if (!out) return true;
    if (format_.quote == "\"") {
      scratch += '"';
      if (c.key) {
        auto decoded = j::Parse(scratch, SmallLimits(scratch.size()));
        if (!decoded || !NewKey(decoded->root().string())) return false;
      }
      *out += scratch;  // already validated JSON string text
      return true;
    }
    std::string unescaped;
    unescaped.reserve(scratch.size());
    for (std::size_t i = 0; i < scratch.size(); ++i) {
      if (scratch[i] == '\\' && i + 1 < scratch.size() &&
          (scratch[i + 1] == '"' || scratch[i + 1] == '\\')) {
        unescaped.push_back(scratch[++i]);
      } else {
        unescaped.push_back(scratch[i]);
      }
    }
    if (c.key && !NewKey(unescaped)) return false;
    j::AppendQuoted(unescaped, *out);
    return true;
  }
  bool QuotedByte(ToolObjectCursor& c, char ch, std::string* out, std::string& scratch) const {
    const std::string_view q = format_.quote;
    if (ch == q[c.matched]) {
      if (++c.matched == q.size()) return CloseString(c, out, scratch);
      return true;
    }
    // The held delimiter bytes were content; keep the longest suffix of them
    // plus this byte that can still begin the delimiter.
    std::array<char, 256> held{};
    const std::size_t size = std::min<std::size_t>(c.matched, held.size() - 1);
    std::copy_n(q.begin(), size, held.begin());
    held[size] = ch;
    const std::string_view bytes(held.data(), size + 1);
    std::size_t keep = 0;
    for (std::size_t k = std::min(size, q.size() - 1); k > 0; --k)
      if (bytes.ends_with(q.substr(0, k))) {
        keep = k;
        break;
      }
    if (out) scratch += bytes.substr(0, bytes.size() - keep);
    c.matched = static_cast<std::uint8_t>(keep);
    return true;
  }
  bool JsonStringByte(ToolObjectCursor& c, char ch, std::string* out, std::string& scratch) const {
    if (out) scratch += ch;
    if (c.escape == 1) {
      if (ch == 'u') {
        c.escape = 2;
        c.hex = 0;
        return true;
      }
      if (!std::string_view("\"\\/bfnrt").contains(ch) || c.high_surrogate) return false;
      c.escape = 0;
      return true;
    }
    if (c.escape >= 2) {
      const int digit = HexDigit(ch);
      if (digit < 0) return false;
      c.hex = static_cast<std::uint16_t>((static_cast<unsigned>(c.hex) << 4U) |
                                         static_cast<unsigned>(digit));
      if (++c.escape < 6) return true;
      c.escape = 0;
      const bool high = c.hex >= 0xD800 && c.hex <= 0xDBFF;
      const bool low = c.hex >= 0xDC00 && c.hex <= 0xDFFF;
      if (c.high_surrogate) {
        if (!low) return false;
        c.high_surrogate = false;
        return true;
      }
      if (low) return false;
      c.high_surrogate = high;
      return true;
    }
    if (ch == '\\') {
      c.escape = 1;
      return true;
    }
    if (c.high_surrogate || static_cast<unsigned char>(ch) < 0x20) return false;
    if (ch == '"') {
      if (out) scratch.pop_back();  // CloseString appends the closing quote
      return CloseString(c, out, scratch);
    }
    return true;
  }
  bool StartScalar(ToolObjectCursor& c, char ch, std::string& scratch, std::string* out) const {
    c.number = 0;
    c.word_at = 0;
    c.words = 0;
    const auto words = Words(format_);
    for (std::size_t i = 0; i < words.size(); ++i)
      if (!words[i].empty()) c.words = static_cast<std::uint8_t>(c.words | (1U << i));
    if (out) scratch.clear();
    c.state = ToolObjectCursor::State::kScalar;
    return ScalarByte(c, ch, scratch, out);
  }
  bool ScalarByte(ToolObjectCursor& c, char ch, std::string& scratch, std::string* out) const {
    c.number = NumberStep(c.number, ch);
    const auto words = Words(format_);
    for (std::size_t i = 0; i < words.size(); ++i)
      if ((c.words & (1U << i)) != 0 && (c.word_at >= words[i].size() || words[i][c.word_at] != ch))
        c.words = static_cast<std::uint8_t>(c.words & ~(1U << i));
    if (c.word_at < std::numeric_limits<std::uint16_t>::max()) ++c.word_at;
    if (out) scratch += ch;
    return c.number != kNumberDead || c.words != 0;
  }
  bool FinishScalar(ToolObjectCursor& c, const std::string& scratch, std::string* out) const {
    const auto words = Words(format_);
    std::optional<std::size_t> word;
    for (std::size_t i = 0; i < words.size(); ++i)
      if ((c.words & (1U << i)) != 0 && words[i].size() == c.word_at) word = i;
    if (!word && !NumberComplete(c.number)) return false;
    if (out) *out += word == 3 ? std::string_view("null") : std::string_view(scratch);
    return true;
  }

  const ToolCallFormat& format_;
  std::size_t max_depth_;
  Keys* keys_;
};

// Converts a complete call's object (starting at its '{') to JSON.
std::expected<std::string, std::string> ObjectArguments(std::string_view text,
                                                        const ToolCallFormat& format,
                                                        const j::Limits& limits) {
  ObjectGrammar::Keys keys;
  const ObjectGrammar grammar(format, limits.max_depth, &keys);
  ToolObjectCursor cursor;
  std::string out;
  std::string scratch;
  for (const char ch : text)
    if (!grammar.Step(cursor, ch, &out, scratch)) return Bad("invalid tool object notation");
  if (cursor.state != ToolObjectCursor::State::kDone) return Bad("invalid tool object notation");
  return out;
}

struct ParsedCall {
  std::string id, name, arguments;
};

struct NameBoundaryMatch {
  std::size_t at = std::string_view::npos;
  std::size_t size = 0;
};

template <typename Text>
NameBoundaryMatch FindNameBoundary(const Text& body, const ToolCallFormat& format,
                                   std::size_t from = 0) {
  NameBoundaryMatch best{};
  const auto check = [&](std::string_view marker) {
    if (marker.empty()) return;
    const auto pos = body.find(marker, from);
    if (pos != std::string_view::npos &&
        (pos < best.at || (pos == best.at && marker.size() > best.size))) {
      best.at = pos;
      best.size = marker.size();
    }
  };
  check(format.name_end);
  for (const auto& alias : format.name_end_aliases) {
    check(alias);
  }
  return best;
}

// ---- Pythonic function-call list (`[fn(k=v, ...), ...]`, Llama 4) ----

bool IsPythonIdentChar(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
         c == '-' || c == '.';
}

// Scans a Pythonic call list body (after '[') for its matching top-level ']'.
// Respects both double- and single-quoted strings with backslash escapes and
// nested (), [], {}.
template <class Text>
std::expected<std::optional<std::size_t>, std::string> PythonicListEnd(Text text, ToolScan& scan) {
  // Use scan.alias_bytes to record active quote char ('"' or '\'').
  while (scan.at < text.size()) {
    const char ch = text[scan.at];
    if (scan.quoted) {
      if (scan.escaped) {
        scan.escaped = false;
      } else if (ch == '\\') {
        scan.escaped = true;
      } else if (static_cast<std::size_t>(static_cast<unsigned char>(ch)) == scan.alias_bytes) {
        scan.quoted = false;
        scan.alias_bytes = 0;
      }
      ++scan.at;
      continue;
    }
    if (ch == ']' && scan.depth == 0) return scan.at;
    if (ch == '"' || ch == '\'') {
      scan.quoted = true;
      scan.escaped = false;
      scan.alias_bytes = static_cast<unsigned char>(ch);
    } else if (ch == '(' || ch == '[' || ch == '{') {
      ++scan.depth;
    } else if (ch == ')' || ch == ']' || ch == '}') {
      if (scan.depth == 0) return Bad("unbalanced delimiter in pythonic tool call");
      --scan.depth;
    }
    ++scan.at;
  }
  return std::nullopt;
}

// Lightweight recursive-descent parser (depth-bounded by limits.max_depth) for
// Pythonic argument literals -> canonical JSON.
class PythonicParser {
 public:
  PythonicParser(std::string_view input, const j::Limits& limits)
      : input_(input), limits_(limits) {}

  void SkipWs() {
    while (at_ < input_.size() && Space(input_[at_])) ++at_;
  }
  std::size_t pos() const { return at_; }
  bool eof() const { return at_ >= input_.size(); }
  char peek() const { return at_ < input_.size() ? input_[at_] : '\0'; }
  void Advance() {
    if (at_ < input_.size()) ++at_;
  }

  std::expected<ParsedCall, std::string> ParseOneCall() {
    SkipWs();
    const std::size_t name_start = at_;
    while (at_ < input_.size() && IsPythonIdentChar(input_[at_])) ++at_;
    const std::string_view name = input_.substr(name_start, at_ - name_start);
    if (name.empty()) return Bad("pythonic tool call has empty name");
    SkipWs();
    if (peek() != '(') return Bad("pythonic tool call missing '('");
    ++at_;
    std::string args = "{";
    std::unordered_set<std::string_view> keys;
    bool first = true;
    SkipWs();
    if (peek() != ')') {
      for (;;) {
        SkipWs();
        const std::size_t key_start = at_;
        while (at_ < input_.size() && IsPythonIdentChar(input_[at_])) ++at_;
        const std::string_view key = input_.substr(key_start, at_ - key_start);
        if (key.empty()) return Bad("pythonic tool call parameter name is empty");
        if (!keys.insert(key).second) return Bad("duplicate tool parameter");
        SkipWs();
        if (peek() != '=') return Bad("pythonic tool call parameter missing '='");
        ++at_;
        SkipWs();
        if (!first) args.push_back(',');
        first = false;
        j::AppendQuoted(key, args);
        args.push_back(':');
        if (auto st = ParseValue(args, 1); !st) return std::unexpected(st.error());
        SkipWs();
        if (peek() == ',') {
          ++at_;
          SkipWs();
          if (peek() == ')') break;  // allow trailing comma
          continue;
        }
        break;
      }
    }
    if (peek() != ')') return Bad("pythonic tool call missing ')'");
    ++at_;
    args.push_back('}');
    ParsedCall call;
    call.name = std::string(name);
    call.arguments = std::move(args);
    if (j::FirstInvalidUtf8(call.name)) return Bad("tool name is not UTF-8");
    if (j::FirstInvalidUtf8(call.arguments)) return Bad("tool arguments are not UTF-8");
    if (j::MaxValues(call.arguments) > limits_.max_values)
      return Bad("tool arguments exceed their value bound");
    return call;
  }

 private:
  ToolStatus ParseString(std::string& out) {
    const char q = peek();
    if (q != '"' && q != '\'') return Bad("expected string literal");
    ++at_;
    std::string decoded;
    while (at_ < input_.size()) {
      const char ch = input_[at_++];
      if (ch == q) {
        j::AppendQuoted(decoded, out);
        return {};
      }
      if (ch == '\\') {
        if (at_ >= input_.size()) return Bad("unterminated escape in pythonic string");
        const char esc = input_[at_++];
        switch (esc) {
          case '"':
          case '\'':
          case '\\':
          case '/':
            decoded.push_back(esc);
            break;
          case 'b':
            decoded.push_back('\b');
            break;
          case 'f':
            decoded.push_back('\f');
            break;
          case 'n':
            decoded.push_back('\n');
            break;
          case 'r':
            decoded.push_back('\r');
            break;
          case 't':
            decoded.push_back('\t');
            break;
          case 'u': {
            if (at_ + 4 > input_.size()) return Bad("truncated \\u escape in pythonic string");
            std::string json_esc = "\"\\u";
            json_esc.append(input_.substr(at_, 4));
            at_ += 4;
            if (at_ + 6 <= input_.size() && input_[at_] == '\\' && input_[at_ + 1] == 'u') {
              // Handle UTF-16 surrogate pair if present.
              auto hi = j::Parse(json_esc + "\"", SmallLimits(16));
              if (!hi) {
                json_esc.append(input_.substr(at_, 6));
                at_ += 6;
              }
            }
            json_esc.push_back('"');
            auto parsed = j::Parse(json_esc, SmallLimits(32));
            if (!parsed || !parsed->root().is_string())
              return Bad("invalid \\u escape in pythonic string");
            decoded.append(parsed->root().string());
            break;
          }
          default:
            return Bad("unsupported escape in pythonic string");
        }
      } else if (static_cast<unsigned char>(ch) < 0x20U) {
        return Bad("unescaped control character in pythonic string");
      } else {
        decoded.push_back(ch);
      }
      if (decoded.size() > limits_.max_string_bytes) return Bad("tool string exceeds byte bound");
    }
    return Bad("unterminated pythonic string");
  }

  ToolStatus ParseValue(std::string& out, std::size_t depth) {
    if (depth > limits_.max_depth) return Bad("tool arguments exceed depth bound");
    SkipWs();
    if (eof()) return Bad("missing pythonic value");
    const char ch = peek();
    if (ch == '"' || ch == '\'') return ParseString(out);
    if (ch == '[') {
      ++at_;
      out.push_back('[');
      bool first = true;
      SkipWs();
      if (peek() != ']') {
        for (;;) {
          if (!first) out.push_back(',');
          first = false;
          if (auto st = ParseValue(out, depth + 1); !st) return st;
          SkipWs();
          if (peek() == ',') {
            ++at_;
            SkipWs();
            if (peek() == ']') break;
            continue;
          }
          break;
        }
      }
      if (peek() != ']') return Bad("unterminated pythonic list");
      ++at_;
      out.push_back(']');
      return {};
    }
    if (ch == '{') {
      ++at_;
      out.push_back('{');
      bool first = true;
      SkipWs();
      if (peek() != '}') {
        for (;;) {
          SkipWs();
          if (!first) out.push_back(',');
          first = false;
          if (auto st = ParseString(out); !st) return st;
          SkipWs();
          if (peek() != ':') return Bad("pythonic dict missing ':'");
          ++at_;
          out.push_back(':');
          if (auto st = ParseValue(out, depth + 1); !st) return st;
          SkipWs();
          if (peek() == ',') {
            ++at_;
            SkipWs();
            if (peek() == '}') break;
            continue;
          }
          break;
        }
      }
      if (peek() != '}') return Bad("unterminated pythonic dict");
      ++at_;
      out.push_back('}');
      return {};
    }
    const auto rest = input_.substr(at_);
    auto word = [&](std::string_view lit, std::string_view json_lit) -> bool {
      if (!rest.starts_with(lit)) return false;
      if (rest.size() > lit.size() && IsPythonIdentChar(rest[lit.size()])) return false;
      at_ += lit.size();
      out.append(json_lit);
      return true;
    };
    if (word("True", "true") || word("true", "true") || word("False", "false") ||
        word("false", "false") || word("None", "null") || word("null", "null"))
      return {};
    // Number.
    const std::size_t start = at_;
    if (peek() == '-') ++at_;
    if (eof() || peek() < '0' || peek() > '9') return Bad("invalid pythonic value");
    if (peek() == '0') {
      ++at_;
    } else {
      while (at_ < input_.size() && input_[at_] >= '0' && input_[at_] <= '9') ++at_;
    }
    if (peek() == '.') {
      ++at_;
      if (eof() || peek() < '0' || peek() > '9') return Bad("invalid pythonic number");
      while (at_ < input_.size() && input_[at_] >= '0' && input_[at_] <= '9') ++at_;
    }
    if (peek() == 'e' || peek() == 'E') {
      ++at_;
      if (peek() == '+' || peek() == '-') ++at_;
      if (eof() || peek() < '0' || peek() > '9') return Bad("invalid pythonic number");
      while (at_ < input_.size() && input_[at_] >= '0' && input_[at_] <= '9') ++at_;
    }
    out.append(input_.substr(start, at_ - start));
    return {};
  }

  std::string_view input_;
  const j::Limits& limits_;
  std::size_t at_ = 0;
};

// Parses the first call in `body` (up to matching `)`), validates the remainder
// of the list up to end-of-body, and returns the first call + offset of the
// next call (or body.size() if this was the last call).
struct PythonicStepResult {
  ParsedCall call;
  std::size_t next_offset = 0;
  bool has_more = false;
};

std::expected<PythonicStepResult, std::string> ParsePythonicStep(std::string_view body,
                                                                 const j::Limits& limits,
                                                                 bool validate_tail) {
  PythonicParser parser(body, limits);
  auto first = parser.ParseOneCall();
  if (!first) return std::unexpected(first.error());
  parser.SkipWs();
  std::size_t next_offset = body.size();
  bool has_more = false;
  if (parser.peek() == ',') {
    const std::size_t comma = parser.pos();
    PythonicParser tail(body.substr(comma + 1), limits);
    tail.SkipWs();
    if (tail.eof()) return Bad("trailing comma in pythonic tool call list");
    next_offset = comma + 1 + tail.pos();
    has_more = true;
    if (validate_tail) {
      // Validate remaining calls once up-front so malformed tails demote
      // before emitting anything.
      for (;;) {
        auto next_call = tail.ParseOneCall();
        if (!next_call) return std::unexpected(next_call.error());
        tail.SkipWs();
        if (tail.eof()) break;
        if (tail.peek() != ',') return Bad("unexpected token in pythonic tool call list");
        tail.Advance();
        tail.SkipWs();
        if (tail.eof()) return Bad("trailing comma in pythonic tool call list");
      }
    }
  } else if (!parser.eof()) {
    return Bad("unexpected token after pythonic tool call");
  }
  return PythonicStepResult{std::move(*first), next_offset, has_more};
}

std::expected<ParsedCall, std::string> ParseCall(std::string_view body,
                                                 const ToolCallFormat& format,
                                                 const ToolRequest& request,
                                                 const j::Limits& limits) {
  ParsedCall call;
  // The arguments object wraps each value: values nest one level less.
  auto value_limits = limits;
  value_limits.max_depth = limits.max_depth != 0 ? limits.max_depth - 1 : 0;
  if (format.arguments == ToolArguments::kJsonEnvelope) {
    std::string_view prefix_name;
    if (!format.name_end.empty()) {
      const auto sep = body.find(format.name_end);
      if (sep == std::string_view::npos) return Bad("tool call has no name boundary");
      prefix_name = Strip(body.substr(0, sep));
      if (prefix_name.empty()) return Bad("tool name is empty");
      body.remove_prefix(sep + format.name_end.size());
    }
    const bool wrap_braces =
        format.bare_envelope || (format.call_begin == "{" && format.call_end == "}");
    const auto envelope = wrap_braces ? "{" + std::string(body) + "}" : std::string(body);
    auto doc = j::Parse(envelope, limits);
    if (!doc || !doc->root().is_object()) return Bad("tool call must contain a JSON object");
    const auto name = doc->root().find(format.name_key);
    const auto args = doc->root().find(format.arguments_key);
    if (!name || !name->is_string() || !args)
      return Bad("tool call needs a name and argument object");
    call.name = name->string();
    if (!prefix_name.empty() && call.name != prefix_name)
      return Bad("tool call prefix name does not match JSON name");
    if (args->is_object()) {
      call.arguments = Json(*args);
    } else if (args->is_string()) {
      // Arguments encoded as a JSON string, as some templates and vLLM accept.
      auto inner = j::Parse(args->string(), value_limits);
      if (!inner || !inner->root().is_object())
        return Bad("tool call needs a name and argument object");
      call.arguments = Json(inner->root());
    } else {
      return Bad("tool call needs a name and argument object");
    }
  } else {
    std::size_t end = std::string_view::npos;
    std::size_t name_end_size = format.name_end.size();
    if (format.arguments == ToolArguments::kTaggedParameters && format.name_end.empty()) {
      end = body.size();
      const auto consider = [&](std::string_view boundary) {
        if (boundary.empty()) return;
        const auto pos = body.find(boundary);
        if (pos != std::string_view::npos && pos < end) {
          end = pos;
        }
      };
      consider(format.parameter_begin);
      for (const auto& alias : format.parameter_aliases) {
        consider(alias.begin);
      }
      call.name = Strip(body.substr(0, end));
      body.remove_prefix(end);
    } else {
      const auto found_name = FindNameBoundary(body, format, 0);
      end = found_name.at;
      name_end_size = found_name.size;
      if (end == std::string_view::npos) return Bad("tool call has no name boundary");
      call.name = Strip(body.substr(0, end));
      if (format.arguments != ToolArguments::kObjectNotation) {
        body.remove_prefix(end + name_end_size);
      }
    }
    if (!format.call_id_marker.empty()) {
      const auto marker_pos = call.name.find(format.call_id_marker);
      if (marker_pos != std::string::npos) {
        const std::string_view id_text =
            std::string_view(call.name).substr(marker_pos + format.call_id_marker.size());
        const auto is_id_char = [](char ch) {
          return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
                 ch == '_' || ch == '-';
        };
        if (id_text.empty() || !std::ranges::all_of(id_text, is_id_char)) {
          return Bad("tool call has malformed inline call ID");
        }
        call.id = std::string(id_text);
        call.name.erase(marker_pos);
        call.name = Strip(call.name);
      }
    }
    if (format.strip_call_index) {
      const auto colon = call.name.rfind(':');
      if (colon != std::string::npos && colon > 0 && colon + 1 < call.name.size()) {
        bool all_digits = true;
        for (std::size_t i = colon + 1; i < call.name.size(); ++i) {
          if (call.name[i] < '0' || call.name[i] > '9') {
            all_digits = false;
            break;
          }
        }
        if (all_digits) {
          if (format.call_begin.ends_with("functions.")) {
            call.id = "functions." + call.name;
          } else {
            call.id = call.name;
          }
          call.name.erase(colon);
        }
      }
    }
    if (format.arguments == ToolArguments::kObjectNotation) {
      // name_end is the opening brace or ends with it, consumed with the name.
      auto args = ObjectArguments(body.substr(end + name_end_size - 1), format, limits);
      if (!args) return std::unexpected(args.error());
      call.arguments = std::move(*args);
    } else {
      call.arguments = "{";
      bool first = true;
      std::unordered_set<std::string_view> keys;
      while (!(body = Strip(body)).empty()) {
        const auto header = Header(body, format);
        if (header.begin.empty()) return Bad("invalid tool parameter boundary");
        body.remove_prefix(header.begin.size());
        const auto name_end = body.find(header.name_end);
        if (name_end == std::string_view::npos) return Bad("tool parameter has no name boundary");
        const auto name = body.substr(0, name_end);
        if (name.empty()) return Bad("tool parameter name is empty");
        if (!keys.insert(name).second) return Bad("duplicate tool parameter");
        body.remove_prefix(name_end + header.name_end.size());
        std::optional<bool> string;
        if (!format.string_suffix.empty()) {
          if (body.starts_with(format.string_suffix)) {
            string = true;
            body.remove_prefix(format.string_suffix.size());
          } else if (body.starts_with(format.json_suffix)) {
            string = false;
            body.remove_prefix(format.json_suffix.size());
          } else {
            return Bad("tool parameter needs an encoding suffix");
          }
        }
        const auto schema = SchemaTypes(request.Parameter(call.name, name));
        ToolScan boundary;
        const auto found =
            Outside(body, format.parameter_end, "\"", boundary, format.parameter_begin, {},
                    StructuredValue(body, ParameterSyntax(schema, string)));
        const auto cut = found.value_or(body.size());
        const auto value = Unwrap(body.substr(0, cut), format.trim_wrapping_newline);
        if (!first) call.arguments += ',';
        first = false;
        j::AppendQuoted(name, call.arguments);
        call.arguments += ':';
        if (auto appended = AppendScalar(value, schema, string, value_limits, call.arguments);
            !appended)
          return std::unexpected(appended.error());
        body.remove_prefix(cut);
        if (body.starts_with(format.parameter_end)) body.remove_prefix(format.parameter_end.size());
      }
      call.arguments += '}';
    }
  }
  if (call.name.empty()) return Bad("tool name is empty");
  if (j::FirstInvalidUtf8(call.name)) return Bad("tool name is not UTF-8");
  if (j::FirstInvalidUtf8(call.arguments)) return Bad("tool arguments are not UTF-8");
  // Each piece was parsed or validated under the caller's limits; the
  // converted object as a whole keeps the caller's value bound too.
  if (j::MaxValues(call.arguments) > limits.max_values)
    return Bad("tool arguments exceed their value bound");
  return call;
}

// ---- The interpreter's one grammar -----------------------------------

//
// Advance runs the output grammar over buffered bytes from a cursor, for the
// output parser (events emitted, the buffer consumed after) and for probes
// (a copied cursor over the buffer plus candidate bytes, nothing emitted).
// Both run this code, so the sampler never refuses what the parser accepts,
// nor allows what it refuses while a call is open.
//
// One exception: a call that closes but cannot be converted (invalid JSON, a
// repeated parameter or key, a second call when parallel calls are disabled)
// is the parser's to refuse, not the probe's. Its body is fixed by then, so
// no continuation could repair it: masking the closing token would only let a
// constrained reply run on to its token allowance and end by length. The
// probe allows the closing bytes and stops there; the parser (and the
// sampler's own Accept) then refuses the request at once.
struct ProbeOut {
  using Result = std::expected<bool, std::string>;  // true: paused
  static Result Text(JoinedText /*unused*/) { return false; }
  static Result Call(ParsedCall&& /*unused*/) { return false; }
  static Result ReasoningEnd() { return false; }
  static Result ReasoningBegin() { return false; }
  static Result Closed(const std::string& /*unused*/) {
    return true;
  }  // allowed: the parser's verdict
};
struct EmitOut {
  using Result = std::expected<bool, std::string>;
  const ToolInterpreter::Sink& sink;
  bool& paused;
  Result Emit(ToolEvent event) {
    if (const auto* text = std::get_if<TextPart>(&event); text && j::FirstInvalidUtf8(text->text))
      return Bad("generated text is not UTF-8");
    const auto flow = sink(std::move(event));
    if (flow.action == ToolInterpreter::Flow::kCancel) return Bad("tool output was cancelled");
    paused = flow.action == ToolInterpreter::Flow::kPause;
    return paused;
  }
  Result Text(JoinedText text) { return Emit(TextPart{static_cast<std::string>(text)}); }
  Result Call(ParsedCall&& call) {
    return Emit(ToolUsePart{.id = std::move(call.id),
                            .name = std::move(call.name),
                            .input_json = std::move(call.arguments)});
  }
  Result ReasoningEnd() { return Emit(ToolReasoningEnd{}); }
  Result ReasoningBegin() { return Emit(ToolReasoningBegin{}); }
  static Result Closed(const std::string& error) {
    return Bad(std::string(ToolInterpreter::kClosedToolCall) + error);
  }
};

std::expected<std::size_t, std::string> TextBytes(JoinedText text, bool final) {
  // Generated text is sanitized (StreamDecoder) before both the parser and the
  // sampler see it; a direct caller can still hold back a partial sequence.
  const auto bytes = text.contiguous() ? std::string() : static_cast<std::string>(text);
  const std::string_view view = text.contiguous() ? *text.contiguous() : std::string_view(bytes);
  const auto invalid = j::FirstInvalidUtf8(view);
  if (!invalid) return view.size();
  const auto tail = view.substr(*invalid);
  const auto lead = static_cast<unsigned char>(tail.front());
  std::size_t need = 0;
  if (lead >= 0xC2 && lead <= 0xDF) {
    need = 2;
  } else if (lead >= 0xE0 && lead <= 0xEF) {
    need = 3;
  } else if (lead >= 0xF0 && lead <= 0xF4) {
    need = 4;
  }
  if (!final && need != 0 && tail.size() < need) return *invalid;
  return Bad("generated text is not UTF-8");
}

bool Constrained(const ToolRequest& request) {
  return request.choice().kind == ToolChoiceKind::kRequired ||
         request.choice().kind == ToolChoiceKind::kNamed;
}

class Grammar {
 public:
  Grammar(const ToolCallFormat& format, const ToolRequest& request, const j::Limits& limits)
      : format_(format), request_(request), limits_(limits) {}

  // true: an emitted event paused (stop now); false: everything available is
  // consumed or held for more input. `final` resolves holds and open calls
  // the way Finish does.
  template <class Out>
  std::expected<bool, std::string> Advance(ToolCursor& s, JoinedText all, bool final,
                                           Out& out) const {
    for (;;) {
      if (s.in_call) {
        auto step = CallStep(s, all, final, out);
        if (!step) return std::unexpected(step.error());
        if (*step == Next::kPaused) return true;
        if (*step == Next::kMore) return false;
        continue;
      }
      auto step = TextStep(s, all, final, out);
      if (!step) return std::unexpected(step.error());
      if (*step == Next::kPaused) return true;
      if (*step == Next::kMore) return false;
    }
  }

 private:
  enum class Next { kAgain, kMore, kPaused };
  using Stepped = std::expected<Next, std::string>;
  static Stepped Emitted(std::expected<bool, std::string> result) {
    if (!result) return std::unexpected(result.error());
    return *result ? Next::kPaused : Next::kAgain;
  }

  static void ResetCall(ToolCursor& s) {
    s.scan = {};
    s.tag_phase = 0;
    s.tag_json = -1;
    s.tag_name_end = std::string::npos;
    s.tag_header_search = 0;
    s.envelope = {};
    s.object = {};
  }

  // A bare candidate that is not a call: its opener is answer text, and its
  // bytes are scanned again as text (no later opener is a candidate).
  template <class Out>
  Stepped Demote(ToolCursor& s, Out& out) const {
    s.in_call = false;
    s.content = true;
    s.started = true;
    ResetCall(s);
    return Emitted(out.Text(JoinedText(format_.call_begin)));
  }

  template <class Out>
  Stepped CallStep(ToolCursor& s, JoinedText all, bool final, Out& out) const {
    const auto body = all.substr(s.start);
    if (s.in_stray_call) {
      if (const auto at = Outside(body, format_.call_end, format_.quote, s.scan)) {
        s.start += *at + format_.call_end.size();
        s.in_call = false;
        s.in_stray_call = false;
        s.started = true;
        ResetCall(s);
        return Next::kAgain;
      }
      if (final) {
        s.start = all.size();
        s.in_call = false;
        s.in_stray_call = false;
        s.started = true;
        ResetCall(s);
      }
      return Next::kMore;
    }
    const bool bare_auto = format_.bare_envelope && request_.choice().kind == ToolChoiceKind::kAuto;
    // Once the name has ended (and passed), no later byte can change this
    // check's answer: it reads only the name and its end.
    const bool name_open = format_.arguments == ToolArguments::kTaggedParameters
                               ? s.tag_phase == 0
                               : s.tag_name_end == std::string::npos;
    if (Constrained(request_) &&
        (!format_.bare_envelope || format_.arguments == ToolArguments::kPythonicCalls) &&
        (format_.arguments != ToolArguments::kJsonEnvelope || !format_.name_end.empty()) &&
        name_open) {
      if (format_.arguments == ToolArguments::kTaggedParameters && format_.name_end.empty()) {
        const auto allowed = [&](std::string_view name) {
          const auto first = body.substr(0, std::min(body.size(), name.size()));
          if (!PrefixOf(first, name)) return false;
          if (body.size() <= name.size()) return true;
          auto rest = body.substr(name.size());
          while (!rest.empty() && Space(rest.front())) {
            rest.remove_prefix(1);
          }
          if (rest.empty()) return true;
          const auto matches = [&](std::string_view boundary) {
            return !boundary.empty() && (rest.starts_with(boundary) || PrefixOf(rest, boundary));
          };
          if (matches(format_.parameter_begin) || matches(format_.call_end)) return true;
          return std::ranges::any_of(format_.parameter_aliases,
                                     [&](const auto& a) { return matches(a.begin); }) ||
                 std::ranges::any_of(format_.call_end_aliases,
                                     [&](const auto& a) { return matches(a); });
        };
        const bool ok = request_.choice().kind == ToolChoiceKind::kNamed
                            ? allowed(request_.choice().name)
                            : std::ranges::any_of(request_.ExposedNames(), allowed);
        if (!ok) return Bad("generated tool name violates tool choice");
      } else if (!format_.call_id_marker.empty()) {
        const auto is_id_char = [](char ch) {
          return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
                 ch == '_' || ch == '-';
        };
        const auto allowed = [&](std::string_view name) {
          const auto first = body.substr(0, std::min(body.size(), name.size()));
          if (!PrefixOf(first, name)) return false;
          if (body.size() <= name.size()) return true;
          auto rest = body.substr(name.size());
          if (rest.starts_with(format_.call_id_marker)) {
            rest.remove_prefix(format_.call_id_marker.size());
            std::size_t id_len = 0;
            while (id_len < rest.size() && is_id_char(rest[id_len])) {
              ++id_len;
            }
            if (id_len == rest.size()) return true;
            if (id_len == 0) return false;
            rest.remove_prefix(id_len);
          } else if (PrefixOf(rest, format_.call_id_marker)) {
            return true;
          }
          return rest.starts_with(format_.name_end) || PrefixOf(rest, format_.name_end);
        };
        const bool ok = request_.choice().kind == ToolChoiceKind::kNamed
                            ? allowed(request_.choice().name)
                            : std::ranges::any_of(request_.ExposedNames(), allowed);
        if (!ok) return Bad("generated tool name violates tool choice");
      } else if (format_.strip_call_index) {
        const auto allowed = [&](std::string_view name) {
          const auto first = body.substr(0, std::min(body.size(), name.size()));
          if (!PrefixOf(first, name)) return false;
          if (body.size() <= name.size()) return true;
          auto rest = body.substr(name.size());
          if (rest.front() == ':') {
            std::size_t d = 1;
            while (d < rest.size() && rest[d] >= '0' && rest[d] <= '9') {
              ++d;
            }
            if (d == rest.size()) return true;
            rest.remove_prefix(d);
          }
          return rest.starts_with(format_.name_end) || PrefixOf(rest, format_.name_end);
        };
        const bool ok = request_.choice().kind == ToolChoiceKind::kNamed
                            ? allowed(request_.choice().name)
                            : std::ranges::any_of(request_.ExposedNames(), allowed);
        if (!ok) return Bad("generated tool name violates tool choice");
      } else {
        auto name_body = body;
        if (format_.arguments == ToolArguments::kPythonicCalls) {
          while (!name_body.empty() && Space(name_body.front())) name_body.remove_prefix(1);
        }
        std::size_t max_name_end = format_.name_end.size();
        for (const auto& alias : format_.name_end_aliases) {
          max_name_end = std::max(max_name_end, alias.size());
        }
        const auto header = static_cast<std::string>(
            name_body.substr(0, std::min(name_body.size(), request_.NameBytes() + max_name_end)));
        bool ok = request_.NamePrefix(header, format_.name_end);
        for (const auto& alias : format_.name_end_aliases) {
          if (ok) break;
          ok = request_.NamePrefix(header, alias);
        }
        if (!ok) return Bad("generated tool name violates tool choice");
      }
    }
    std::optional<TaggedBoundary> end;
    switch (format_.arguments) {
      case ToolArguments::kTaggedParameters: {
        auto found = TaggedEnd(body, format_, request_, s.scan, s.tag_phase, s.tag_json,
                               s.tag_name_end, s.tag_header_search);
        if (!found) return std::unexpected(found.error());
        end = *found;
        // A value left open at the end is closed by its first call-end alias.
        if (!end && final && s.tag_phase == 2 && s.scan.alias_at != std::string::npos)
          end = TaggedBoundary{s.scan.alias_at, s.scan.alias_bytes};
        break;
      }
      case ToolArguments::kObjectNotation: {
        auto found = ObjectEnd(body, s);
        if (!found) return std::unexpected(found.error());
        end = *found;
        break;
      }
      case ToolArguments::kJsonEnvelope: {
        if (!format_.name_end.empty() && s.tag_name_end == std::string::npos) {
          const auto name_at = body.find(format_.name_end, s.scan.at);
          const auto end_at = body.find(format_.call_end, s.scan.at);
          if (end_at != std::string_view::npos && end_at < name_at) {
            end = TaggedBoundary{end_at, format_.call_end.size()};
            break;
          }
          if (name_at == std::string_view::npos) {
            const auto longest = std::max(format_.name_end.size(), format_.call_end.size());
            if (body.size() >= longest) s.scan.at = std::max(s.scan.at, body.size() - longest + 1);
            return Next::kMore;
          }
          s.tag_name_end = name_at + format_.name_end.size();
          s.scan = {};
          s.envelope = {};
        }
        const std::size_t json_off = s.tag_name_end == std::string::npos ? 0 : s.tag_name_end;
        const auto json_body = body.substr(json_off);
        if (const auto at = Outside(json_body, format_.call_end, format_.quote, s.scan))
          end = TaggedBoundary{json_off + *at, format_.call_end.size()};
        Envelope(json_body.substr(0, end ? end->at - json_off : s.scan.at), format_, request_,
                 s.envelope);
        if (bare_auto && s.envelope.phase == ToolEnvelopeCursor::Phase::kStopped)
          return Demote(s, out);  // not a JSON object with string keys
        if (!format_.bare_envelope && s.envelope.phase == ToolEnvelopeCursor::Phase::kStopped)
          return Bad("invalid tool call JSON envelope");
        if (!end || final) {
          auto whole = s.envelope;
          const auto info = Envelope(json_body, format_, request_, whole);
          if (!format_.bare_envelope && final && whole.phase == ToolEnvelopeCursor::Phase::kStopped)
            return Bad("invalid tool call JSON envelope");
          if (Constrained(request_)) {
            if (info.name && !info.allowed) return Bad("generated tool name violates tool choice");
            if (auto partial = OpenName(json_body, whole, s.envelope); !partial)
              return Bad("generated tool name violates tool choice");
          }
          if (format_.bare_envelope && !end && final && bare_auto &&
              !(info.name && info.arguments) && !info.allowed)
            return Demote(s, out);
        }
        break;
      }
      case ToolArguments::kPythonicCalls: {
        // Early-demote in bare_auto mode if the opening cannot be `ident(`.
        if (!s.in_list_tail && bare_auto && !body.empty()) {
          std::size_t k = 0;
          while (k < body.size() && Space(body[k])) ++k;
          if (k < body.size()) {
            if (!IsPythonIdentChar(body[k])) return Demote(s, out);
            while (k < body.size() && IsPythonIdentChar(body[k])) ++k;
            while (k < body.size() && Space(body[k])) ++k;
            if (k < body.size() && body[k] != '(') return Demote(s, out);
          }
        }
        auto found = PythonicListEnd(body, s.scan);
        if (!found) {
          if (bare_auto && !s.in_list_tail) return Demote(s, out);
          return std::unexpected(found.error());
        }
        if (*found) {
          end = TaggedBoundary{**found, format_.call_end.size()};
        } else if (final && bare_auto && !s.in_list_tail) {
          return Demote(s, out);
        }
        break;
      }
    }
    if (!end) return Next::kMore;
    const auto content = body.substr(0, end->at);
    if (format_.arguments == ToolArguments::kPythonicCalls) {
      std::string copied;
      std::string_view view;
      if (const auto piece = content.contiguous()) {
        view = *piece;
      } else {
        copied = static_cast<std::string>(content);
        view = copied;
      }
      auto parsed = ParsePythonicStep(view, limits_, !s.in_list_tail);
      if (!parsed) {
        if (bare_auto && !s.in_list_tail) return Demote(s, out);
        return Emitted(out.Closed(std::move(parsed.error())));
      }
      const auto kind = request_.choice().kind;
      if ((kind == ToolChoiceKind::kRequired && !request_.Declared(parsed->call.name)) ||
          (kind == ToolChoiceKind::kNamed && parsed->call.name != request_.choice().name))
        return Bad("generated tool name violates tool choice");
      if (!request_.parallel() && s.calls != 0)
        return Emitted(out.Closed("parallel tool calls are disabled"));
      ++s.calls;
      s.started = true;
      if (parsed->has_more) {
        s.start += parsed->next_offset;
        s.in_call = true;
        s.in_list_tail = true;
      } else {
        s.start += end->at + end->bytes;
        s.in_call = false;
        s.in_list_tail = false;
      }
      ResetCall(s);
      return Emitted(out.Call(std::move(parsed->call)));
    }
    if (bare_auto) {
      const auto info = s.envelope.projected;
      if (!info.name || !info.arguments) return Demote(s, out);
    }
    std::string copied;
    std::string_view view;
    if (const auto piece = content.contiguous()) {
      view = *piece;
    } else {
      copied = static_cast<std::string>(content);
      view = copied;
    }
    auto call = ParseCall(view, format_, request_, limits_);
    if (!call) {
      if (bare_auto) return Demote(s, out);
      return Emitted(out.Closed(std::move(call.error())));
    }
    const auto kind = request_.choice().kind;
    // Names are checked as they are written (a probe refuses a wrong prefix);
    // this is the closed call's own check.
    if ((kind == ToolChoiceKind::kRequired && !request_.Declared(call->name)) ||
        (kind == ToolChoiceKind::kNamed && call->name != request_.choice().name))
      return Bad("generated tool name violates tool choice");
    if (!request_.parallel() && s.calls != 0)
      return Emitted(out.Closed("parallel tool calls are disabled"));
    ++s.calls;
    s.start += end->at + end->bytes;
    s.in_call = false;
    s.started = true;
    ResetCall(s);
    return Emitted(out.Call(std::move(*call)));
  }

  // The name field of a constrained bare envelope, while it is open: its
  // string must stay a prefix of an allowed name, and once that string closes
  // it must be an allowed name with nothing but space after it. False: no
  // continuation can make it one. (Checked on every probe, whatever bytes
  // arrive together: a verdict never depends on how the output is chunked.)
  // `scanned` stops before a held prefix of the call's end, which is not junk.
  bool OpenName(JoinedText body, const ToolEnvelopeCursor& whole,
                const ToolEnvelopeCursor& scanned) const {
    if (whole.phase != ToolEnvelopeCursor::Phase::kValue || !whole.name_key ||
        whole.value_start >= body.size() || body[whole.value_start] != '"')
      return true;
    const std::size_t most = (6 * request_.NameBytes()) + 6;
    std::size_t close = std::string::npos;
    bool escaped = false;
    for (std::size_t at = whole.value_start + 1; at < whole.at; ++at) {
      if (at - whole.value_start - 1 > most) return false;
      const char ch = body[at];
      if (escaped) {
        escaped = false;
      } else if (ch == '\\') {
        escaped = true;
      } else if (ch == '"') {
        close = at;
        break;
      }
    }
    const auto end = close == std::string::npos ? whole.at : close;
    const auto raw = body.substr(whole.value_start + 1, end - whole.value_start - 1);
    if (raw.size() > most) return false;
    const auto decoded = JsonStringPrefix(static_cast<std::string>(raw));
    if (!decoded) return false;
    if (close == std::string::npos) return request_.NamePrefix(*decoded, {});
    // The last byte that is not space, in the field's scanned bytes.
    const bool same = scanned.phase == ToolEnvelopeCursor::Phase::kValue && scanned.name_key &&
                      scanned.value_start == whole.value_start;
    if (same && scanned.trim_end > close + 1) return false;  // bytes after the name string
    return request_.choice().kind == ToolChoiceKind::kNamed ? *decoded == request_.choice().name
                                                            : request_.Declared(*decoded);
  }

  // Object notation: the name up to name_end ('{'), then one grammar cursor.
  // call_end outside a string ends the call (a malformed body then fails to
  // parse rather than waiting for a length finish).
  std::expected<std::optional<TaggedBoundary>, std::string> ObjectEnd(JoinedText body,
                                                                      ToolCursor& s) const {
    if (s.tag_name_end == std::string::npos) {
      std::size_t name_at = body.find(format_.name_end, s.scan.at);
      std::size_t name_end_len = format_.name_end.size();
      std::size_t longest = std::max(format_.name_end.size(), format_.call_end.size());
      for (const auto& alias : format_.name_end_aliases) {
        if (alias.empty()) continue;
        longest = std::max(longest, alias.size());
        const auto alias_at = body.find(alias, s.scan.at);
        if (alias_at != std::string_view::npos && alias_at < name_at) {
          name_at = alias_at;
          name_end_len = alias.size();
        }
      }
      if (!format_.call_end.empty()) {
        const auto end_at = body.find(format_.call_end, s.scan.at);
        if (end_at != std::string_view::npos && end_at < name_at)
          return TaggedBoundary{end_at, format_.call_end.size()};
      }
      if (name_at == std::string_view::npos) {
        if (body.size() >= longest) s.scan.at = std::max(s.scan.at, body.size() - longest + 1);
        return std::nullopt;
      }
      s.tag_name_end = name_at + name_end_len - 1;
      s.object = {};
    }
    const ObjectGrammar grammar(format_, limits_.max_depth);
    std::string unused;
    const auto object = body.substr(s.tag_name_end);
    while (s.object.at < object.size()) {
      const auto rest = object.substr(s.object.at);
      if (!format_.call_end.empty() && !ObjectGrammar::InString(s.object)) {
        if (rest.starts_with(format_.call_end))
          return TaggedBoundary{s.tag_name_end + s.object.at, format_.call_end.size()};
        if (rest.size() < format_.call_end.size() && PrefixOf(rest, format_.call_end))
          return std::nullopt;
      }
      if (!grammar.Step(s.object, rest.front(), nullptr, unused))
        return Bad("invalid tool object notation");
      ++s.object.at;
      if (format_.call_end.empty() && s.object.state == ToolObjectCursor::State::kDone) {
        return TaggedBoundary{s.tag_name_end + s.object.at, 0};
      }
    }
    return std::nullopt;
  }

  template <class Out>
  Stepped TextStep(ToolCursor& s, JoinedText all, bool final, Out& out) const {
    const auto rest = all.substr(s.start);
    if (rest.empty()) return Next::kMore;
    const bool allow_openers = !s.reasoning_active || format_.opener_ends_reasoning;
    // tool_choice none: the same answer and reasoning grammar, with calls
    // refused (a bare envelope's opener is then only answer text).
    const bool none = request_.choice().kind == ToolChoiceKind::kNone;
    const bool opens_reasoning = (format_.repeat_reasoning || (!s.started && !s.reasoning_ended)) &&
                                 !s.reasoning_active && !s.in_block &&
                                 !format_.reasoning_begin.empty();
    const bool allow_call_opener = allow_openers && (!format_.require_block || s.in_block) &&
                                   !(format_.bare_envelope && (s.content || none));
    // Markers: 0 call, 1 block, 2 block end, 3 reasoning end, 4 reasoning begin.
    const std::array<std::string_view, 5> markers{
        allow_call_opener ? std::string_view(format_.call_begin) : std::string_view{},
        allow_openers ? std::string_view(format_.block_begin) : std::string_view{},
        allow_openers && s.in_block ? std::string_view(format_.block_end) : std::string_view{},
        s.reasoning_active ? std::string_view(format_.reasoning_end) : std::string_view{},
        opens_reasoning ? std::string_view(format_.reasoning_begin) : std::string_view{}};
    std::size_t found = std::string::npos;
    std::size_t marker = 0;
    std::size_t found_len = 0;
    for (std::size_t i = 0; i < markers.size(); ++i) {
      if (markers[i].empty()) continue;
      std::size_t at = std::string::npos;
      if (i == 4 && !format_.repeat_reasoning) {
        // Only the output's very start opens reasoning; wait while it may.
        if (rest.starts_with(markers[i]))
          at = 0;
        else if (!final && PrefixOf(rest, markers[i]))
          return Next::kMore;
      } else {
        at = rest.find(markers[i]);
        // A bare candidate opens only after whitespace since the last call
        // (or the answer's start).
        if (i == 0 && format_.bare_envelope && at != std::string::npos &&
            HasText(rest.substr(0, at)))
          at = std::string::npos;
      }
      if (at < found || (at != std::string::npos && at == found && markers[i].size() > found_len)) {
        found = at;
        marker = i;
        found_len = markers[i].size();
      }
    }
    if (allow_call_opener) {
      for (const auto& alias : format_.call_begin_aliases) {
        if (alias.empty()) continue;
        std::size_t at = rest.find(alias);
        if (format_.bare_envelope && at != std::string::npos && HasText(rest.substr(0, at)))
          at = std::string::npos;
        if (at < found || (at != std::string::npos && at == found && alias.size() > found_len)) {
          found = at;
          marker = 0;
          found_len = alias.size();
        }
      }
    }
    // Marker 5: a silent header (or dynamic recipient header), consumed as
    // structure outside reasoning.
    std::size_t recipient_hold = 0;
    if (!s.reasoning_active && !s.in_block) {
      for (const auto& header : format_.silent_headers) {
        if (header.empty()) continue;
        const std::size_t at = rest.find(header);
        if (at < found || (at != std::string::npos && at == found && header.size() > found_len)) {
          found = at;
          marker = 5;
          found_len = header.size();
        }
      }
      if (!format_.recipient_prefix.empty() && !format_.recipient_suffix.empty()) {
        constexpr std::size_t kMaxRecipientLen = 256;
        const std::string_view pfx = format_.recipient_prefix;
        const std::string_view sfx = format_.recipient_suffix;
        std::size_t pos = 0;
        while (pos < rest.size()) {
          const std::size_t at = rest.find(pfx, pos);
          if (at == std::string::npos || at > found) break;
          const std::size_t name_begin = at + pfx.size();
          const std::size_t max_end = std::min(rest.size(), name_begin + kMaxRecipientLen);
          bool valid = true;
          std::size_t name_end = name_begin;
          while (name_end < max_end) {
            const auto tail = rest.substr(name_end);
            if (tail.starts_with(sfx) ||
                (!final && tail.size() < sfx.size() && PrefixOf(tail, sfx))) {
              break;
            }
            const unsigned char ch = static_cast<unsigned char>(rest[name_end]);
            if (ch <= 0x20 || ch == '<' || ch == '>') {
              valid = false;
              break;
            }
            ++name_end;
          }
          if (!valid) {
            pos = name_begin;
            continue;
          }
          if (name_end < rest.size() && rest.substr(name_end).starts_with(sfx)) {
            if (name_end == name_begin) {
              pos = name_begin;
              continue;
            }
            const std::size_t total = (name_end + sfx.size()) - at;
            if (at < found || (at == found && total > found_len)) {
              found = at;
              marker = 5;
              found_len = total;
            }
            break;
          }
          if (!final && (name_end - name_begin) < kMaxRecipientLen) {
            if (name_end == rest.size()) {
              recipient_hold = rest.size() - at;
            } else {
              const auto tail = rest.substr(name_end);
              if (tail.size() < sfx.size() && PrefixOf(tail, sfx)) {
                recipient_hold = rest.size() - at;
              }
            }
          }
          break;
        }
      }
    }
    // If a matched marker at `found` is a strict prefix of a longer active
    // marker that could still complete with more input, wait before deciding
    // (streaming disambiguation, e.g. `<|message_model|>` vs
    // `<|message_model|><|content_text|>`).
    if (found != std::string::npos && !final) {
      const auto tail = rest.substr(found);
      auto could_extend = [&](std::string_view token) {
        return token.size() > found_len && tail.size() < token.size() && PrefixOf(tail, token);
      };
      bool ambiguous = false;
      for (std::size_t i = 0; i < markers.size(); ++i) {
        if (i == 4 && found != 0) continue;
        if (could_extend(markers[i])) ambiguous = true;
      }
      if (!ambiguous && allow_call_opener) {
        for (const auto& alias : format_.call_begin_aliases) {
          if (could_extend(alias)) ambiguous = true;
        }
      }
      if (!ambiguous && !s.reasoning_active && !s.in_block) {
        for (const auto& header : format_.silent_headers) {
          if (could_extend(header)) ambiguous = true;
        }
      }
      if (ambiguous) {
        if (found == 0) return Next::kMore;
        if (!final && !s.reasoning_active && !s.in_block && recipient_hold > 0 &&
            (rest.size() - recipient_hold) < found) {
          const std::size_t cut = rest.size() - recipient_hold;
          const auto prefix = rest.substr(0, cut);
          if (!prefix.empty()) {
            if (auto bytes = TextBytes(prefix, true); !bytes) return std::unexpected(bytes.error());
            s.start += cut;
            Answered(s, prefix);
            return Emitted(out.Text(prefix));
          }
          return Next::kMore;
        }
        const auto prefix = rest.substr(0, found);
        if (s.in_block) return Next::kMore;
        if (auto bytes = TextBytes(prefix, true); !bytes) return std::unexpected(bytes.error());
        s.start += found;
        Answered(s, prefix);
        return Emitted(out.Text(prefix));
      }
    }
    const auto block_gap_ok = [&](JoinedText gap, bool allow_sep, bool allow_partial) -> bool {
      const auto trimmed = Strip(gap);
      if (trimmed.empty()) return true;
      if (!allow_sep || format_.call_separator.empty()) return false;
      if (trimmed.size() == format_.call_separator.size() &&
          trimmed.starts_with(format_.call_separator))
        return true;
      return allow_partial && trimmed.size() < format_.call_separator.size() &&
             PrefixOf(trimmed, format_.call_separator);
    };
    if (found == std::string::npos) {
      std::size_t held = 0;
      // The reasoning opener counts only at the output's start, which waited
      // above: holding its prefix later would make text depend on chunking.
      if (!final) {
        const std::size_t prefix_count = format_.repeat_reasoning ? 5 : 4;
        for (std::size_t i = 0; i < prefix_count; ++i) {
          const auto token = markers[i];
          for (std::size_t n = 1; n < token.size() && n <= rest.size(); ++n)
            if (rest.substr(rest.size() - n).starts_with(token.substr(0, n)))
              held = std::max(held, n);
        }
        if (allow_call_opener) {
          for (const auto& alias : format_.call_begin_aliases) {
            const std::string_view token = alias;
            for (std::size_t n = 1; n < token.size() && n <= rest.size(); ++n)
              if (rest.substr(rest.size() - n).starts_with(token.substr(0, n)))
                held = std::max(held, n);
          }
        }
        if (!s.reasoning_active && !s.in_block) {
          for (const auto& header : format_.silent_headers) {
            const std::string_view token = header;
            for (std::size_t n = 1; n < token.size() && n <= rest.size(); ++n)
              if (rest.substr(rest.size() - n).starts_with(token.substr(0, n)))
                held = std::max(held, n);
          }
          if (!format_.recipient_prefix.empty()) {
            const std::string_view token = format_.recipient_prefix;
            for (std::size_t n = 1; n < token.size() && n <= rest.size(); ++n)
              if (rest.substr(rest.size() - n).starts_with(token.substr(0, n)))
                held = std::max(held, n);
          }
          held = std::max(held, recipient_hold);
        }
      }
      auto size = rest.size() - held;
      if (!s.in_block) {
        const auto bytes = TextBytes(rest.substr(0, size), final);
        if (!bytes) return std::unexpected(bytes.error());
        size = *bytes;
      } else {
        const bool sep_ok = s.calls > s.block_calls && !format_.call_separator.empty();
        if (sep_ok) {
          if (!block_gap_ok(rest.substr(0, size), true, !final))
            return Bad("unrecognized text inside a tool calls block");
          // Hold separator until the following call_begin arrives.
          if (HasText(rest.substr(0, size))) return Next::kMore;
        } else if (HasText(rest.substr(0, size))) {
          return Bad("unrecognized text inside a tool calls block");
        }
      }
      const auto text = rest.substr(0, size);
      s.start += size;
      if (s.in_block || size == 0) return Next::kMore;
      Answered(s, text);
      auto emitted = Emitted(out.Text(text));
      if (!emitted || *emitted == Next::kPaused) return emitted;
      return Next::kMore;
    }
    if (!final && !s.reasoning_active && !s.in_block && recipient_hold > 0 &&
        (rest.size() - recipient_hold) < found) {
      const std::size_t cut = rest.size() - recipient_hold;
      const auto prefix = rest.substr(0, cut);
      if (!prefix.empty()) {
        if (auto bytes = TextBytes(prefix, true); !bytes) return std::unexpected(bytes.error());
        s.start += cut;
        Answered(s, prefix);
        return Emitted(out.Text(prefix));
      }
      return Next::kMore;
    }
    const auto prefix = rest.substr(0, found);
    if (s.in_block) {
      const bool allow_sep = marker == 0 && s.calls > s.block_calls;
      if (!block_gap_ok(prefix, allow_sep, false))
        return Bad("unrecognized text inside a tool calls block");
    }
    if (!s.in_block && !prefix.empty()) {
      if (auto bytes = TextBytes(prefix, true); !bytes) return std::unexpected(bytes.error());
      s.start += found;
      Answered(s, prefix);
      return Emitted(out.Text(prefix));
    }
    s.start += found + found_len;
    switch (marker) {
      case 5:
        return Next::kAgain;  // structure: no event, no answer text
      case 3:
        s.reasoning_active = false;
        s.reasoning_ended = true;
        return Emitted(out.ReasoningEnd());
      case 4:
        s.reasoning_active = true;
        s.reasoning_ended = false;
        s.started = true;
        return Emitted(out.ReasoningBegin());
      case 2:
        if (s.calls == s.block_calls) return Bad("empty tool call block");
        s.in_block = false;
        return Next::kAgain;
      case 1:
        if (none) return Bad("tool_choice none refuses tool calls");
        if (s.in_block) return Bad("nested tool call block");
        if (!request_.parallel() && s.calls != 0) return Bad("parallel tool calls are disabled");
        s.in_block = true;
        s.block_calls = s.calls;
        break;
      default:
        if (none) {
          if (format_.rescue_stray_calls && request_.size() == 0) {
            s.in_call = true;
            s.in_stray_call = true;
            ResetCall(s);
            break;
          }
          return Bad("tool_choice none refuses tool calls");
        }
        if (!format_.bare_envelope && !request_.parallel() && s.calls != 0)
          return Bad("parallel tool calls are disabled");
        s.in_call = true;
        ResetCall(s);
        break;
    }
    s.started = true;
    if (format_.opener_ends_reasoning && !s.reasoning_ended) {
      s.reasoning_ended = true;
      s.reasoning_active = false;
      return Emitted(out.ReasoningEnd());
    }
    return Next::kAgain;
  }

  static void Answered(ToolCursor& s, JoinedText text) {
    s.started = true;
    if (!s.reasoning_active && HasText(text)) s.content = true;
  }

  const ToolCallFormat& format_;
  const ToolRequest& request_;
  const j::Limits& limits_;
};
}  // namespace

std::optional<std::size_t> ToolOutputBytes(const ToolCallFormat& format, std::size_t open_bytes) {
  // The open bytes are buffered by the output parser and the sampler's
  // cursor, and by up to two speculative cursor copies (each string at twice
  // its size). When the call closes, one conversion holds its quoted
  // arguments and serialization temporaries (JSON quoting expands a byte to
  // at most six) and one JSON parse of at most the call's bytes.
  const auto escaped = OutputJsonBytes(open_bytes);
  std::size_t buffers = 0;
  std::size_t strings = 0;
  std::size_t total = 0;
  std::size_t input = 0;
  if (!escaped || __builtin_mul_overflow(open_bytes, std::size_t{8}, &buffers) ||
      __builtin_mul_overflow(*escaped, std::size_t{4}, &strings) ||
      __builtin_add_overflow(open_bytes, std::size_t{2}, &input))
    return {};
  const auto parsed = j::ParseWorkingBytesBound(input);
  if (!parsed || __builtin_add_overflow(buffers, strings, &total) ||
      __builtin_add_overflow(total, *parsed, &total) ||
      __builtin_add_overflow(
          total, (4 * sizeof(ToolInterpreter)) + sizeof(ParsedCall) + (2 * sizeof(j::Document)),
          &total))
    return {};
  for (const auto* field :
       {&format.block_begin, &format.block_end, &format.call_begin, &format.call_end,
        &format.name_end, &format.name_key, &format.arguments_key, &format.parameter_begin,
        &format.parameter_name_end, &format.parameter_end, &format.string_suffix,
        &format.json_suffix, &format.quote, &format.null_word, &format.reasoning_end,
        &format.reasoning_begin, &format.call_separator, &format.recipient_prefix,
        &format.recipient_suffix}) {
    std::size_t owned = 0;
    if (__builtin_mul_overflow(field->size(), std::size_t{2}, &owned) ||
        __builtin_add_overflow(total, owned, &total))
      return {};
  }
  const auto add_string = [&](const std::string& field) {
    std::size_t owned = 0;
    return !__builtin_mul_overflow(field.size(), std::size_t{2}, &owned) &&
           !__builtin_add_overflow(total, owned, &total);
  };
  std::size_t entries = 0;
  if (__builtin_add_overflow(format.call_end_aliases.size(), format.continued_route_stops.size(),
                             &entries) ||
      __builtin_add_overflow(entries, format.call_begin_aliases.size(), &entries) ||
      __builtin_add_overflow(entries, format.name_end_aliases.size(), &entries) ||
      __builtin_mul_overflow(entries, 2 * sizeof(std::string), &entries) ||
      __builtin_add_overflow(total, entries, &total) ||
      __builtin_mul_overflow(format.parameter_aliases.size(), 2 * sizeof(ToolParameterHeader),
                             &entries) ||
      __builtin_add_overflow(total, entries, &total))
    return {};
  for (const auto& alias : format.call_begin_aliases)
    if (!add_string(alias)) return {};
  for (const auto& alias : format.name_end_aliases)
    if (!add_string(alias)) return {};
  for (const auto& alias : format.call_end_aliases)
    if (!add_string(alias)) return {};
  for (const auto& alias : format.parameter_aliases)
    if (!add_string(alias.begin) || !add_string(alias.name_end)) return {};
  for (const auto& marker : format.continued_route_stops)
    if (!add_string(marker)) return {};
  for (const auto& header : format.silent_headers)
    if (!add_string(header)) return {};
  if (__builtin_mul_overflow(format.silent_headers.size(), sizeof(std::string), &entries) ||
      __builtin_add_overflow(total, entries, &total))
    return {};
  return total;
}
std::optional<std::size_t> ToolRequestBytes(std::span<const ToolDefinition> definitions) {
  std::size_t total = sizeof(ToolRequest) + sizeof(ToolRequest::Data) + (2 * sizeof(void*));
  std::size_t peak = 0;
  for (const auto& d : definitions) {
    const auto escaped = DefinitionJsonBytes(d);
    if (!escaped) return {};
    std::size_t retained = 0;
    const auto parsed = j::ParseWorkingBytesBound(*escaped);
    const auto transient = ToolOutputBytes(ToolCallFormat{}, *escaped);
    // The name index: a node with its view and index per definition.
    constexpr std::size_t kIndexEntry = (4 * sizeof(void*)) + sizeof(std::string_view);
    if (!parsed || !transient ||
        __builtin_add_overflow(*parsed, (2 * sizeof(ToolDefinition)) + sizeof(j::Document),
                               &retained) ||
        __builtin_add_overflow(retained, (2 * d.name.size()) + kIndexEntry, &retained) ||
        __builtin_add_overflow(total, retained, &total))
      return {};
    peak = std::max(peak, *transient);
  }
  if (__builtin_add_overflow(total, peak, &total)) return {};
  return total;
}

std::expected<ToolRequest, std::string> ToolRequest::Create(
    std::span<const ToolDefinition> definitions, ToolChoice choice, bool parallel,
    const j::Limits& limits) {
  ToolRequest out;
  auto data = std::make_shared<Data>();
  data->choice = std::move(choice);
  data->parallel = parallel;
  data->definitions.reserve(definitions.size());
  std::unordered_set<std::string_view> names;
  names.reserve(definitions.size());
  std::size_t bytes = 0;
  for (const auto& definition : definitions) {
    if (definition.name.empty()) return Bad("tool name is empty");
    if (!names.insert(definition.name).second) return Bad("duplicate tool name");
    const auto add = [&](std::size_t size) {
      if (size > limits.max_bytes - bytes) return false;
      bytes += size;
      return true;
    };
    if (!add(definition.name.size()) || !add(definition.description.size()) ||
        !add(definition.parameters_json.size()) || !add(definition.function_json.size()))
      return Bad("tool definitions exceed their byte budget");
    auto parameters = j::Parse(definition.parameters_json, limits);
    if (!parameters || !parameters->root().is_object())
      return Bad("tool parameters must be a schema object");
    std::string text = R"({"type":"function","function":)";
    if (!definition.function_json.empty()) {
      // The client's own function object: exactly the fields it sent.
      auto function = j::Parse(definition.function_json, limits);
      if (!function || !function->root().is_object()) return Bad("tool function must be an object");
      const auto name = function->root().find("name");
      if (!name || !name->is_string() || name->string() != definition.name)
        return Bad("tool function name differs from its definition");
      j::AppendValue(function->root(), text);
    } else {
      text += "{\"name\":";
      j::AppendQuoted(definition.name, text);
      text += ",\"description\":";
      j::AppendQuoted(definition.description, text);
      text += ",\"parameters\":";
      j::AppendValue(parameters->root(), text);
      text += '}';
    }
    text += '}';
    const auto expanded = DefinitionJsonBytes(definition);
    if (!expanded) return Bad("normalized tool definition exceeds addressable bytes");
    auto normalized_limits = limits;
    normalized_limits.max_bytes = *expanded;
    auto document = j::Parse(text, normalized_limits);
    if (!document) return Bad("normalized tool definition exceeds its JSON budget");
    data->definitions.push_back(
        {definition.name, std::make_shared<const j::Document>(std::move(*document)), text.size()});
  }
  data->index.reserve(data->definitions.size());
  for (std::size_t i = 0; i < data->definitions.size(); ++i) {
    data->index.emplace(data->definitions[i].name, i);
    data->name_bytes = std::max(data->name_bytes, data->definitions[i].name.size());
  }
  out.data_ = data;
  if ((data->choice.kind == ToolChoiceKind::kRequired ||
       data->choice.kind == ToolChoiceKind::kNamed) &&
      data->definitions.empty())
    return Bad("required tool choice needs declared tools");
  if (data->choice.kind == ToolChoiceKind::kNamed && !out.Declared(data->choice.name))
    return Bad("named tool choice must name a declared tool");
  if (data->choice.kind != ToolChoiceKind::kNamed && !data->choice.name.empty())
    return Bad("only named tool choice carries a name");
  return out;
}
const ToolRequest::Definition* ToolRequest::Find(std::string_view name) const {
  const auto found = data_->index.find(name);
  return found == data_->index.end() ? nullptr : &data_->definitions[found->second];
}
bool ToolRequest::Declared(std::string_view name) const { return Find(name) != nullptr; }
std::size_t ToolRequest::TemplateBytes() const {
  std::size_t bytes = 0;
  for (const auto& d : data_->definitions) bytes += d.bytes;
  return bytes;
}
std::size_t ToolRequest::NameBytes() const {
  return std::max(choice().name.size(), data_->name_bytes);
}
std::vector<std::string_view> ToolRequest::ExposedNames() const {
  std::vector<std::string_view> names;
  if (choice().kind == ToolChoiceKind::kNone) return names;
  names.reserve(data_->definitions.size());
  for (const auto& d : data_->definitions)
    if (choice().kind != ToolChoiceKind::kNamed || d.name == choice().name) names.push_back(d.name);
  return names;
}
ToolStatus ToolRequest::ValidateNames(const ToolCallFormat& format) const {
  if (choice().kind == ToolChoiceKind::kNone ||
      (format.arguments == ToolArguments::kJsonEnvelope && format.name_end.empty()))
    return {};
  for (const auto name : ExposedNames()) {
    if (format.arguments == ToolArguments::kTaggedParameters && format.name_end.empty()) {
      if (Strip(name) != name)
        return Bad("tool name cannot round-trip through this template's name boundary");
      for (const char ch : name) {
        if (Space(ch))
          return Bad("tool name cannot round-trip through this template's name boundary");
      }
      const auto check = [&](std::string_view b) -> ToolStatus {
        if (b.empty()) return {};
        const JoinedText joined(name, b);
        if (joined.find(b) != name.size())
          return Bad("tool name cannot round-trip through this template's name boundary");
        return {};
      };
      if (auto st = check(format.parameter_begin); !st) return st;
      if (auto st = check(format.call_end); !st) return st;
      for (const auto& a : format.parameter_aliases) {
        if (auto st = check(a.begin); !st) return st;
      }
      for (const auto& a : format.call_end_aliases) {
        if (auto st = check(a); !st) return st;
      }
    } else {
      const JoinedText header(name, format.name_end);
      if (Strip(name) != name || format.name_end.empty() ||
          header.find(format.name_end) != name.size())
        return Bad("tool name cannot round-trip through this template's name boundary");
      for (const auto& alias : format.name_end_aliases) {
        if (alias.empty() || JoinedText(name, alias).find(alias) != name.size())
          return Bad("tool name cannot round-trip through this template's name boundary");
      }
      if (format.arguments == ToolArguments::kObjectNotation) {
        // Object notation scans its raw name as part of the call: a call end
        // inside the name would close the call early.
        ToolScan scan;
        const auto end = Outside(
            header, format.name_end, format.quote, scan,
            format.call_end.empty() ? std::string_view{} : std::string_view(format.call_end));
        if (!end || *end != name.size())
          return Bad("tool name cannot round-trip through this template's call boundary");
      }
    }
  }
  return {};
}
bool ToolRequest::NamePrefix(std::string_view prefix, std::string_view terminator) const {
  const auto allowed = [&](std::string_view name) {
    const auto first = prefix.substr(0, std::min(prefix.size(), name.size()));
    if (!name.starts_with(first)) return false;
    if (prefix.size() <= name.size()) return true;
    const auto rest = prefix.substr(name.size());
    return !terminator.empty() && (rest.starts_with(terminator) || terminator.starts_with(rest));
  };
  if (choice().kind == ToolChoiceKind::kNamed) return allowed(choice().name);
  if (choice().kind == ToolChoiceKind::kRequired)
    return std::ranges::any_of(data_->definitions, [&](const auto& d) { return allowed(d.name); });
  return true;
}
std::optional<j::Value> ToolRequest::Parameter(std::string_view name, std::string_view key) const {
  const auto* d = Find(name);
  if (d == nullptr) return {};
  const auto function = d->owner->root().find("function");
  const auto parameters = function ? function->find("parameters") : std::nullopt;
  const auto properties = parameters ? parameters->find("properties") : std::nullopt;
  return properties ? properties->find(key) : std::nullopt;
}
std::vector<j::Value> ToolRequest::TemplateTools() const {
  std::vector<j::Value> out;
  out.reserve(data_->definitions.size());
  for (const auto& d : data_->definitions) out.push_back(d.owner->root());
  return out;
}

const ToolCallFormat& QwenToolCalls() {
  static const ToolCallFormat format{.block_begin = "<tool_call>",
                                     .block_end = "</tool_call>",
                                     .call_begin = "<function=",
                                     .call_end = "</function>",
                                     .name_end = ">",
                                     .arguments = ToolArguments::kTaggedParameters,
                                     .parameter_begin = "<parameter=",
                                     .parameter_name_end = ">",
                                     .parameter_end = "</parameter>",
                                     .trim_wrapping_newline = true,
                                     .opener_ends_reasoning = true,
                                     .reasoning_end = "</think>",
                                     .reasoning_begin = "<think>",
                                     .call_end_aliases = {"</invoke>"},
                                     .parameter_aliases = {{"<parameter name=\"", "\">"}}};
  return format;
}
const ToolCallFormat& DsmlToolCalls() {
  static const ToolCallFormat format{.block_begin = "<｜DSML｜tool_calls>",
                                     .block_end = "</｜DSML｜tool_calls>",
                                     .call_begin = "<｜DSML｜invoke name=\"",
                                     .call_end = "</｜DSML｜invoke>",
                                     .name_end = "\">",
                                     .arguments = ToolArguments::kTaggedParameters,
                                     .parameter_begin = "<｜DSML｜parameter name=\"",
                                     .parameter_name_end = "\"",
                                     .parameter_end = "</｜DSML｜parameter>",
                                     .string_suffix = " string=\"true\">",
                                     .json_suffix = " string=\"false\">",
                                     .reasoning_end = "</think>",
                                     .reasoning_begin = "<think>"};
  return format;
}
const ToolCallFormat& GemmaToolCalls() {
  static const ToolCallFormat format{.call_begin = "<|tool_call>call:",
                                     .call_end = "<tool_call|>",
                                     .name_end = "{",
                                     .arguments = ToolArguments::kObjectNotation,
                                     .reasoning_end = "<channel|>",
                                     .reasoning_begin = "<|channel>thought\n",
                                     .quote = "<|\"|>",
                                     .null_word = "None",
                                     .continued_route_stops = {"<|tool_call>"}};
  return format;
}
const ToolCallFormat& QwenJsonToolCalls() {
  static const ToolCallFormat format{.call_begin = "<tool_call>",
                                     .call_end = "</tool_call>",
                                     .arguments = ToolArguments::kJsonEnvelope,
                                     .opener_ends_reasoning = true,
                                     .reasoning_end = "</think>",
                                     .reasoning_begin = "<think>"};
  return format;
}
const ToolCallFormat& JsonToolCalls() {
  static const ToolCallFormat format{.call_begin = "{",
                                     .call_end = "}",
                                     .arguments_key = "parameters",
                                     .arguments = ToolArguments::kJsonEnvelope,
                                     .bare_envelope = true};
  return format;
}
const ToolCallFormat& GlmToolCalls() {
  static const ToolCallFormat format{.call_begin = "<tool_call>",
                                     .call_end = "</tool_call>",
                                     .name_end = {},
                                     .arguments = ToolArguments::kTaggedParameters,
                                     .parameter_begin = "<arg_key>",
                                     .parameter_name_end = "</arg_key><arg_value>",
                                     .parameter_end = "</arg_value>",
                                     .trim_wrapping_newline = true,
                                     .opener_ends_reasoning = true,
                                     .reasoning_end = "</think>",
                                     .reasoning_begin = "<think>"};
  return format;
}
const ToolCallFormat& MistralToolCalls() {
  static const ToolCallFormat format{.call_begin = "[TOOL_CALLS]",
                                     .call_end = {},
                                     .name_end = "[ARGS]{",
                                     .arguments = ToolArguments::kObjectNotation,
                                     .opener_ends_reasoning = true,
                                     .reasoning_end = "[/THINK]",
                                     .reasoning_begin = "[THINK]",
                                     .quote = "\"",
                                     .call_id_marker = "[CALL_ID]"};
  return format;
}
const ToolCallFormat& HarmonyToolCalls() {
  static const ToolCallFormat format{
      .call_begin = "to=functions.",
      .call_end = "<|call|>",
      .name_end = "<|channel|>commentary json<|message|>{",
      .arguments = ToolArguments::kObjectNotation,
      .opener_ends_reasoning = true,
      .reasoning_end = "<|end|>",
      .reasoning_begin = "<|channel|>analysis<|message|>",
      .quote = "\"",
      .call_begin_aliases = {"<|channel|>commentary to=functions."},
      .name_end_aliases = {"<|channel|>commentary<|message|>{",
                           "<|channel|>commentary <|constrain|>json<|message|>{",
                           "<|channel|>commentary<|constrain|>json<|message|>{",
                           "<|constrain|>json<|message|>{", " <|constrain|>json<|message|>{",
                           " json<|message|>{", "<|message|>{"},
      .continued_route_stops = {"<|call|>", "<|end|>"},
      .silent_headers = {"<|start|>assistant", "<|channel|>final<|message|>"},
      .channel_reasoning = true};
  return format;
}
const ToolCallFormat& AtemToolCalls() {
  static const ToolCallFormat format{.block_begin = "<atem:function_calls>",
                                     .block_end = "</atem:function_calls>",
                                     .call_begin = "<atem:invoke name=\"",
                                     .call_end = "</atem:invoke>",
                                     .name_end = "\">",
                                     .arguments = ToolArguments::kTaggedParameters,
                                     .parameter_begin = "<atem:parameter name=\"",
                                     .parameter_name_end = "\">",
                                     .parameter_end = "</atem:parameter>",
                                     .trim_wrapping_newline = true,
                                     .opener_ends_reasoning = true,
                                     .reasoning_end = "<|eom|>",
                                     .reasoning_begin = " to=self<|message|>"};
  return format;
}
const ToolCallFormat& Atem15ToolCalls() {
  static const ToolCallFormat format{
      .block_begin = "<atem:function_calls>",
      .block_end = "</atem:function_calls>",
      .call_begin = "<atem:invoke name=\"",
      .call_end = "</atem:invoke>",
      .name_end = "\">",
      .arguments = ToolArguments::kTaggedParameters,
      .parameter_begin = "<atem:parameter name=\"",
      .parameter_name_end = "\">",
      .parameter_end = "</atem:parameter>",
      .trim_wrapping_newline = false,
      .opener_ends_reasoning = true,
      .reasoning_end = "<|eom|>",
      .reasoning_begin = " to=self<|message|>",
      .continued_route_stops = {"<|eom|>"},
      .silent_headers = {"<|start|>assistant", " to=commentary<|message|>", " to=user<|message|>",
                         "<|eom|>", "<|eot|>"},
      .channel_reasoning = true,
      .repeat_reasoning = true,
      .recipient_prefix = " to=",
      .recipient_suffix = "<|message|>"};
  return format;
}
const ToolCallFormat& KimiToolCalls() {
  static const ToolCallFormat format{.block_begin = "<|tool_calls_section_begin|>",
                                     .block_end = "<|tool_calls_section_end|>",
                                     .call_begin = "<|tool_call_begin|>functions.",
                                     .call_end = "<|tool_call_end|>",
                                     .name_end = "<|tool_call_argument_begin|>{",
                                     .arguments = ToolArguments::kObjectNotation,
                                     .opener_ends_reasoning = true,
                                     .reasoning_end = "</think>",
                                     .reasoning_begin = "<think>",
                                     .quote = "\"",
                                     .strip_call_index = true};
  return format;
}
const ToolCallFormat& InklingToolCalls() {
  static const ToolCallFormat format{
      .call_begin = "<|message_model|>",
      .call_end = "<|end_message|>",
      .name_end = "<|content_invoke_tool_json|>",
      .name_key = "name",
      .arguments_key = "args",
      .arguments = ToolArguments::kJsonEnvelope,
      .opener_ends_reasoning = true,
      .reasoning_end = "<|end_message|>",
      .reasoning_begin = "<|message_model|><|content_thinking|>",
      .silent_headers = {"<|message_model|><|content_text|>", "<|end_message|>",
                         "<|content_model_end_sampling|>"},
      .channel_reasoning = true,
      .rescue_stray_calls = true};
  return format;
}
const ToolCallFormat& CommandRToolCalls() {
  static const ToolCallFormat format{.block_begin = "<|START_ACTION|>[",
                                     .block_end = "]<|END_ACTION|>",
                                     .call_begin = "{",
                                     .call_end = "}",
                                     .name_key = "tool_name",
                                     .arguments_key = "parameters",
                                     .arguments = ToolArguments::kJsonEnvelope,
                                     .opener_ends_reasoning = true,
                                     .reasoning_end = "<|END_THINKING|>",
                                     .reasoning_begin = "<|START_THINKING|>",
                                     .silent_headers = {"<|START_RESPONSE|>", "<|END_RESPONSE|>"},
                                     .call_separator = ",",
                                     .require_block = true};
  return format;
}
const ToolCallFormat& Llama4ToolCalls() {
  static const ToolCallFormat format{.call_begin = "[",
                                     .call_end = "]",
                                     .name_end = "(",
                                     .arguments = ToolArguments::kPythonicCalls,
                                     .bare_envelope = true};
  return format;
}
const ToolCallFormat* NoToolsReasoningFormat(const ToolCallFormat* format) {
  return format != nullptr && format->channel_reasoning && !format->reasoning_begin.empty() &&
                 !format->reasoning_end.empty()
             ? format
             : nullptr;
}

const ToolCallFormat* ToolCallsForTemplate(std::string_view sha256) {
  // Bare JSON envelope (`name` + `parameters`):
  // - e10ca381...: nvidia/Llama-3.3-70B-Instruct-NVFP4@f792b707 (tokenizer_config.json)
  // - 5816fce1...: bartowski/Llama-3.2-1B-Instruct-GGUF@067b946c (GGUF tokenizer.chat_template;
  //   also unsloth/Llama-3.2-3B-Instruct@006f5dcd)
  if (sha256 == "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65" ||
      sha256 == "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4")
    return &JsonToolCalls();

  // Qwen XML tagged parameters (`<tool_call>\n<function=NAME>\n<parameter=KEY>`):
  // - a4aee8af...: Cloudflare/clef-flash@17f0b0ad (chat_template.jinja; also
  //   ggml-org/Clef-Flash-GGUF@4a192915)
  // - 575fb74f...: nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54 (chat_template.jinja)
  // - ab7813c3...: nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4@6efb4a2a (chat_template.jinja and
  //   tokenizer_config.json; also FP8@9bee1944, BF16@bf77c317)
  // - 4b82ee81...: nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672 (chat_template.jinja)
  // - 58933db7...: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee75962
  //   (chat_template.jinja; also
  //   TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit@8bbcb5b6)
  // - 6521afc7...: nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8f (chat_template.jinja)
  // - 853650be...: benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b83 (chat_template.jinja; also
  //   XiaomiMiMo/MiMo-V2.6-Flash-RL@5711b268)
  // - 11ea52e1...: benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b83 (tokenizer_config.json)
  // - 182e77dd...: ornith-ai/Ornith-1.5-35B-A3B@10fbf86f (chat_template.jinja; also
  //   ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9)
  // - e84f32a2...: TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9b (chat_template.jinja; also
  //   ornith-ai/Ornith-1.5-35B-A3B@10fbf86f tokenizer_config.json,
  //   prism-ml/Bonsai-27B-gguf@f10afb35, prism-ml/Ternary-Bonsai-27B-gguf@86e89f34)
  // - f55f5293...: ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612 (GGUF tokenizer.chat_template)
  // - c3cf9e34...: Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6 (chat_template.jinja; also
  //   Qwen/Qwen3.8-27B-FP8@017b9c7a, nvidia/Qwen3.8-27B-NVFP4@482ca0f3,
  //   turboderp/Qwen3.8-27B-exl3@86b95530, turboderp/Qwen3.8-Flash-Next-exl3@69e33439,
  //   Cloudflare/clef@2f3de3dd, ggml-org/Qwen3.8-27B-GGUF@71bc7b62,
  //   prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3)
  // - 12827f24...: unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee (GGUF tokenizer.chat_template; also
  //   unsloth/Qwen3.8-27B-GGUF@4ca72078)
  // - 5a38bfa0...: Qwen/Qwen3-Coder-30B-A3B-Instruct@b2cff646 (chat-template corpus)
  // - 33d8fe1c...: Qwen/Qwen4-35B-A3B@e45bb952 (tokenizer-compat/chat_template.jinja; also
  //   Qwen/Qwen4-35B-A3B-FP8@aeea6b31, RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103,
  //   kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn@629eca16, turboderp/Qwen4-35B-A3B-exl3@e13beea6)
  // - fa5c7fb0...: ggml-org/Qwen4-35B-A3B-GGUF@a13293c9 (GGUF tokenizer.chat_template; also
  //   ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@59927ab1)
  // - 50383841...: unsloth/Qwen4-35B-A3B-MLX-4bit@ee9d2107 (chat_template.jinja; also
  //   unsloth/Qwen4-35B-A3B-GGUF@252c8a4e)
  if (sha256 == "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715" ||
      sha256 == "575fb74f54ed264df9047d0ecce3c98938aae953fb4f50356675706264cbb68a" ||
      sha256 == "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862" ||
      sha256 == "4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba" ||
      sha256 == "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9" ||
      sha256 == "6521afc75afb0661e3558e7e6dee5f2d15de8be1c4dece8171935e778ea283f4" ||
      sha256 == "853650bee57bf95020373e4c928bd5a4b41b9915adf964a77711d2b49a291887" ||
      sha256 == "11ea52e156de38a458e6b7720ad45915d65b97d4ec979a09f55e3c9bd1b4d059" ||
      sha256 == "182e77dd83bd8e9ca818b240b82e28f243762cd5dda32e6eef327df7b1cd107e" ||
      sha256 == "e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259" ||
      sha256 == "f55f52930aa8bf44ab5cb85f99370fcc3c56e9a85640b812086d5330bce5d86b" ||
      sha256 == "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041" ||
      sha256 == "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce" ||
      sha256 == "5a38bfa05833266240066aedc497decc9b00cc0d3e3b8cceea98cf530196ab06" ||
      sha256 == "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0" ||
      sha256 == "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f" ||
      sha256 == "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78")
    return &QwenToolCalls();

  // Qwen JSON envelope (`<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`):
  // - 45777d2e...: Cloudflare/clef-omni@0db1cd26 (chat_template.jinja)
  // - cd8e9439...: blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334d
  //   (tokenizer_config.json; also 4.5bpw@030d3a41, Qwen/Qwen2.5-7B-Instruct@a09a3545)
  // - d5495a1e...: Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db (GGUF tokenizer.chat_template)
  // - a55ee1b1...: black-forest-labs/FLUX.2-klein-9B@92196c8e (tokenizer/chat_template.jinja;
  //   also Qwen/Qwen3-8B@b968826d)
  if (sha256 == "45777d2e798aae1d1ce6844e69edcb23fc0c710009554711c78efab9044da2c8" ||
      sha256 == "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f" ||
      sha256 == "d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4" ||
      sha256 == "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8")
    return &QwenJsonToolCalls();

  // Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf39.
  if (sha256 == "0bafd715f47eba5e428028ee0f274e4774c9b15f4aae5bc31195b32c6eeb6b74" ||
      sha256 == "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910") {
    static const ToolCallFormat spaced = [] {
      auto format = DsmlToolCalls();
      format.block_begin = "<｜DSML｜ calls>";
      format.block_end = "</｜DSML｜ calls>";
      format.call_begin = "<｜DSML｜ invoke name=\"";
      format.call_end = "</｜DSML｜ invoke>";
      format.parameter_begin = "<｜DSML｜ parameter name=\"";
      format.parameter_end = "</｜DSML｜ parameter>";
      return format;
    }();
    return &spaced;
  }

  // DeepSeek DSML (`<｜DSML｜function_calls>\n<｜DSML｜invoke name="...">`):
  // - 7d135667...: Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw@64ba41b6 (chat_template.jinja)
  // - b6f8261e...: unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93
  //   (dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf GGUF tokenizer.chat_template)
  // - e643c31f...: unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93 (0731 target GGUF
  //   tokenizer.chat_template)
  // - 87249207...: antirez/deepseek-v4-gguf@f71f23d5 (chat-v2 GGUF tokenizer.chat_template)
  if (sha256 == "7d1356675e429ec4a55cbcc1a6fbeb40615dbeb257aca25b8c3705a42087f33e" ||
      sha256 == "b6f8261e0d132011f6420590294c9811f715fc9a51fb376d939d1f1d7150e967" ||
      sha256 == "e643c31fcec17f342f72296e02c46d35846bf4c70f6a0271f23bad73fd4eb645" ||
      sha256 == "872492071c22c8d2025238120309ffbddddb666b49f4433f55c19b69bf51af27")
    return &DsmlToolCalls();

  // Gemma 4 (`<|tool_call>call:NAME{...}<tool_call|>`):
  // - 94899c0f...: nvidia/Gemma-4-31B-IT-NVFP4@4135a98a, nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00
  //   (chat_template.jinja)
  // - 2dfbfc7d...: turboderp/gemma-4-26B-A4B-it-exl3@d20a0b40,
  //   turboderp/gemma-4-31b-it-exl3@37c1d76c (chat_template.jinja)
  // - 845f1ee4...: unsloth/gemma-4-31B-it-GGUF@c1ac76e9, unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48,
  //   unsloth/gemma-4-12b-it-GGUF@fc034cff (GGUF tokenizer.chat_template)
  // - 241c50d8...: unsloth/gemma-4-E4B-it-GGUF@bfc15c38, unsloth/gemma-4-E2B-it-GGUF@0314792d
  //   (GGUF tokenizer.chat_template)
  // - ae53464b...: google/gemma-4-31B-it@842da379, google/gemma-4-26B-A4B-it@4d7ae498,
  //   google/gemma-4-12B-it@707f0a3b (chat_template.jinja and QAT GGUFs)
  // - 0a2c8073...: google/gemma-4-E4B-it@ee0ef602, google/gemma-4-E2B-it@3e22461f
  //   (chat_template.jinja and QAT GGUFs)
  // - 6a1015c4...: RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic@ed35d7ab (chat-template corpus)
  // - 603a42db...: lmstudio-community/gemma-4-E4B-it-GGUF@99210a71 (chat-template corpus)
  if (sha256 == "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413" ||
      sha256 == "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c" ||
      sha256 == "845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b" ||
      sha256 == "241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7" ||
      sha256 == "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4" ||
      sha256 == "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5" ||
      sha256 == "6a1015c47ccfcfa67c3b772385bccee357a4d37c3cda37bd202e9047f391ab82" ||
      sha256 == "603a42db292c25278e9b23d94c7abbe77453f13e26a053c43c5c2f900b4136f7")
    return &GemmaToolCalls();

  // GLM (`<tool_call>NAME\n<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`):
  // - 34d5ee66...: nvidia/GLM-5.3-Flash-NVFP4@da920bb0,
  //   TensorFold/GLM-5.3-Flash-MLX-4bit-MTP@76add2a3 (chat_template.jinja)
  // - 41cff9af...: brandonmusic/GLM-5.3-Flash-tr3-4bpw@5ab363a8 (chat_template.jinja)
  // - 0c4099f3...: local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd
  //   (chat_template.jinja)
  // - 2614a3c8...: Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw@f286c77a (chat_template.jinja)
  // - d63ad536...: unsloth/GLM-4.7-Flash-GGUF@0d32489e (GGUF tokenizer.chat_template; also
  //   zai-org/GLM-4.7-Flash@7dd20894)
  if (sha256 == "34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891" ||
      sha256 == "41cff9af7b3a86c96751b107a8444f245fbda0bd5320b636a5bb1f7f4ba1a5c3" ||
      sha256 == "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5" ||
      sha256 == "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4" ||
      sha256 == "d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375")
    return &GlmToolCalls();

  // Mistral (`[TOOL_CALLS]NAME[ARGS]{...}`):
  // - de56319d...: turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd,
  //   mistralai/Mistral-Small-4-119B-2603-eagle@9a8ea22d (chat_template.jinja)
  // - 6480e9ef...: nvidia/Mistral-Medium-3.5-128B-NVFP4@b8c66d20 (chat_template.jinja)
  // - a126eea7...: unsloth/Mistral-Small-3.2-24B-Instruct-2506@3ed8d341 (chat-template corpus)
  if (sha256 == "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb" ||
      sha256 == "6480e9efbdf1ab1018c5c974549d63307faacd2a0420191758cfeee3e6d6c092" ||
      sha256 == "a126eea7996a0ac9540b2fc7fb4af1dad975d3b388c194c713921f2b4205aa19")
    return &MistralToolCalls();

  // Harmony (`assistant to=functions.NAME<|channel|>commentary json<|message|>` and
  // `<|start|>assistant<|channel|>commentary to=functions.NAME<|constrain|>json<|message|>`):
  // - a4c9919c...: openai/gpt-oss-120b@b5c939de, turboderp/gpt-oss-120b-exl3@2afc5709,
  //   ggml-org/gpt-oss-120b-GGUF@238abdd2, ggml-org/gpt-oss-20b-GGUF@ef9b12f2
  if (sha256 == "a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146")
    return &HarmonyToolCalls();

  // ATEM (`<atem:function_calls><atem:invoke name="NAME"><atem:parameter name="KEY">`):
  // - 114f55eb...: nvidia/Muse-Glimmer-30B-NVFP4@47818374,
  //   turboderp/Muse-Glimmer-30B-exl3@cbe266d6 (chat_template.jinja)
  // - cfc67e5f...: meta-models/Muse-Glimmer-30B-GGUF@70bf1b61 (GGUF tokenizer.chat_template)
  if (sha256 == "114f55ebdc1804c1af371197b9fdf2d6bb925966c9dfe46b73782a71bc07965e" ||
      sha256 == "cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678")
    return &AtemToolCalls();

  // ATEM 1.5 (Muse Glimmer 1.5 30B: unstripped string params, channel_reasoning,
  // multi-message recipient headers, `<|eom|>` intra-turn continue):
  // - ea996e9c...: meta-models/Muse-Glimmer-1.5-30B* (chat_template.jinja & GGUF)
  if (sha256 == "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3")
    return &Atem15ToolCalls();

  // Kimi
  // (`<|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:0<|tool_call_argument_begin|>`):
  // - 75e3cd76...: moonshotai/Kimi-Linear-48B-A3B-Instruct@e1df551a (chat-template corpus)
  // - 39e8c195...: moonshotai/Kimi-K2-Instruct@fd1984e2 (chat-template corpus)
  if (sha256 == "75e3cd76bd26b77c02507eb35073b66c8ffd0c88eab185ebc6f8c6e425161809" ||
      sha256 == "39e8c195b474c1a4148046f41fedd177b2ff8f420fa376e52fcdddb829e8f0c5")
    return &KimiToolCalls();

  // Inkling 2 Mini
  // (`<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`):
  // - 53a9035f...: thinkingmachines/Inkling-2-Mini@ed40e7da (chat_template.jinja; also
  //   unsloth/Inkling-2-Mini-GGUF@ea0c79b2,
  //   alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF@2b15984a)
  if (sha256 == "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc")
    return &InklingToolCalls();

  // Command-R 7B (`<|START_ACTION|>[{"tool_name": ..., "parameters": ...}]<|END_ACTION|>`):
  // - 3732db8c...: bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934 (GGUF tokenizer.chat_template)
  if (sha256 == "3732db8c378e5817a7b03183b0d80baaebce13a59b3a947336fd70572ce94ef3")
    return &CommandRToolCalls();

  // Llama 4 Scout (`[func_name(param="value"), ...]`):
  // - 93c6a232...: unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f (GGUF
  //   tokenizer.chat_template; also unsloth/Llama-4-Scout-17B-16E-Instruct@afd8e498)
  if (sha256 == "93c6a232af67e2b3bc9218179ec3fea5176ec88b2a4a4fb66e51feb2ef63c0bd")
    return &Llama4ToolCalls();

  return nullptr;
}
ToolTrigger ToolTriggerFor(const ToolCallFormat& format, const ToolRequest& request) {
  return {
      .begin = format.block_begin.empty() ? format.call_begin : format.block_begin,
      .bound = format.reasoning_end.empty() ? std::nullopt : std::optional(format.reasoning_end),
      .required = Constrained(request),
      .name = request.choice().kind == ToolChoiceKind::kNamed ? std::optional(request.choice().name)
                                                              : std::nullopt,
      .ends_reasoning = format.opener_ends_reasoning};
}

ToolOpenerSpelling ToolSpellingFor(const ChatTemplate& chat_template,
                                   const ToolCallFormat& format) {
  ToolOpenerSpelling out;
  auto arguments = j::Parse("{}");
  if (!arguments) return out;
  const auto owner = std::make_shared<const j::Document>(std::move(*arguments));
  constexpr std::string_view kName = "llmp_probe";
  const std::string_view opener =
      format.block_begin.empty() ? std::string_view(format.call_begin) : format.block_begin;
  const auto space = [](std::string_view text) { return std::ranges::all_of(text, Space); };
  // With and without the template's thinking: one shows the opener after the
  // reasoning's end, the other at the reply's start.
  for (const bool thinking : {false, true}) {
    Conversation prompt;
    prompt.messages.push_back({.role = Role::kUser, .content = Content("llmp probe")});
    prompt.enable_thinking = thinking;
    prompt.max_render_bytes = std::size_t{64} << 10U;
    Conversation reply = prompt;
    reply.add_generation_prompt = false;
    reply.messages.push_back({.role = Role::kAssistant,
                              .content = Content(std::nullopt),
                              .tool_calls = {ToolCall{.name = std::string(kName),
                                                      .arguments = owner->root(),
                                                      .id = "call_0",
                                                      .owner = owner}}});
    const auto asked = chat_template.Render(prompt);
    const auto answered = chat_template.Render(reply);
    if (!asked || !answered || !answered->text.starts_with(asked->text)) continue;
    const auto generated = std::string_view(answered->text).substr(asked->text.size());
    const auto at = generated.find(opener);
    if (opener.empty() || at == std::string_view::npos) continue;
    auto before = generated.substr(0, at);
    bool reasoned = false;
    if (!format.reasoning_end.empty()) {
      if (const auto end = before.rfind(format.reasoning_end); end != std::string_view::npos) {
        before.remove_prefix(end + format.reasoning_end.size());
        reasoned = true;
      }
    }
    if (!format.recipient_prefix.empty() && !format.recipient_suffix.empty()) {
      const std::string header =
          format.recipient_prefix + std::string(kName) + format.recipient_suffix;
      if (before.ends_with(header)) {
        before.remove_suffix(header.size());
      }
    }
    if (!space(before)) continue;
    (reasoned ? out.after_reasoning : out.lead) = before;
    auto rest = generated.substr(at + opener.size());
    if (!format.block_begin.empty()) {
      const auto call = rest.find(format.call_begin);
      if (call == std::string_view::npos || !space(rest.substr(0, call))) continue;
      out.inner = rest.substr(0, call);
      rest.remove_prefix(call + format.call_begin.size());
    }
    if (format.bare_envelope || !rest.starts_with(kName)) continue;
    if (format.name_end.empty()) {
      std::size_t blank = 0;
      while (kName.size() + blank < rest.size() && Space(rest[kName.size() + blank])) ++blank;
      const auto after = rest.substr(kName.size() + blank);
      if (after.starts_with(format.call_end) || after.starts_with(format.parameter_begin)) {
        out.after_name = rest.substr(kName.size(), blank);
      } else {
        continue;
      }
    } else {
      if (!rest.substr(kName.size()).starts_with(format.name_end)) continue;
      rest.remove_prefix(kName.size() + format.name_end.size());
      std::size_t blank = 0;
      while (blank < rest.size() && Space(rest[blank])) ++blank;
      out.after_name = rest.substr(0, blank);
    }
  }
  return out;
}

ToolInterpreter::ToolInterpreter(ToolCallFormat format, ToolRequest request, j::Limits limits)
    : format_(std::move(format)), request_(std::move(request)), limits_(limits) {
  if (!ToolOutputBytes(format_, limits_.max_bytes))
    error_ = "tool output budget exceeds addressable bytes";
  if (format_.call_begin.empty() ||
      (format_.call_end.empty() && format_.arguments != ToolArguments::kObjectNotation) ||
      format_.quote.empty() || format_.quote.size() > 64 || format_.null_word.size() > 64 ||
      format_.string_suffix.empty() != format_.json_suffix.empty() ||
      (format_.arguments == ToolArguments::kObjectNotation && !format_.name_end.ends_with("{")) ||
      (format_.arguments != ToolArguments::kJsonEnvelope &&
       format_.arguments != ToolArguments::kTaggedParameters && format_.name_end.empty()) ||
      (format_.arguments == ToolArguments::kTaggedParameters &&
       (format_.parameter_begin.empty() || format_.parameter_name_end.empty() ||
        format_.parameter_end.empty())))
    error_ = "incomplete tool format declaration";
  const auto overlaps = [](std::string_view a, std::string_view b) {
    return a.starts_with(b) || b.starts_with(a);
  };
  if ((!format_.call_end_aliases.empty() || !format_.parameter_aliases.empty()) &&
      format_.arguments != ToolArguments::kTaggedParameters)
    error_ = "tagged aliases require tagged parameters";
  for (std::size_t i = 0; i < format_.call_end_aliases.size(); ++i) {
    const auto& alias = format_.call_end_aliases[i];
    if (alias.empty() || (!format_.call_end.empty() && overlaps(alias, format_.call_end)) ||
        overlaps(alias, format_.parameter_begin) || overlaps(alias, format_.parameter_end))
      error_ = "ambiguous tagged boundary alias";
    for (std::size_t previous = 0; previous < i; ++previous)
      if (overlaps(alias, format_.call_end_aliases[previous]))
        error_ = "ambiguous tagged boundary alias";
    for (const auto& header : format_.parameter_aliases)
      if (overlaps(alias, header.begin)) error_ = "ambiguous tagged boundary alias";
  }
  for (std::size_t i = 0; i < format_.parameter_aliases.size(); ++i) {
    const auto& alias = format_.parameter_aliases[i];
    if (alias.begin.empty() || alias.name_end.empty() ||
        overlaps(alias.begin, format_.parameter_begin) ||
        (!format_.call_end.empty() && overlaps(alias.begin, format_.call_end)))
      error_ = "ambiguous tagged boundary alias";
    for (std::size_t previous = 0; previous < i; ++previous)
      if (overlaps(alias.begin, format_.parameter_aliases[previous].begin))
        error_ = "ambiguous tagged boundary alias";
  }
  for (const auto& alias : format_.call_begin_aliases) {
    if (alias.empty()) error_ = "incomplete tool format declaration";
  }
  for (const auto& alias : format_.name_end_aliases) {
    if (alias.empty() ||
        (format_.arguments == ToolArguments::kObjectNotation && !alias.ends_with("{"))) {
      error_ = "incomplete tool format declaration";
    }
  }
  if (format_.recipient_prefix.empty() != format_.recipient_suffix.empty())
    error_ = "incomplete tool format declaration";
  for (const auto& marker : format_.continued_route_stops)
    if (marker.empty()) error_ = "empty continued route stop";
  // A marker can only begin at its first byte (one already begun is held,
  // and PlainVerdict then has none), so only first bytes attend.
  const auto attend = [this](std::string_view text) {
    if (!text.empty()) attention_.set(static_cast<unsigned char>(text.front()));
  };
  for (const auto* text :
       {&format_.block_begin, &format_.block_end, &format_.call_begin, &format_.call_end,
        &format_.name_end, &format_.parameter_begin, &format_.parameter_name_end,
        &format_.parameter_end, &format_.string_suffix, &format_.json_suffix,
        &format_.reasoning_end, &format_.reasoning_begin, &format_.quote, &format_.call_separator,
        &format_.recipient_prefix, &format_.recipient_suffix})
    attend(*text);
  for (const auto& alias : format_.call_begin_aliases) attend(alias);
  for (const auto& alias : format_.name_end_aliases) attend(alias);
  for (const auto& alias : format_.call_end_aliases) attend(alias);
  for (const auto& header : format_.silent_headers) attend(header);
  for (const auto& header : format_.parameter_aliases) {
    attend(header.begin);
    attend(header.name_end);
  }
  // Structural JSON; space matters only where PlainVerdict has no verdict
  // (a block, a name, between parameters, a scalar). Tab, CR and LF are
  // control characters, which attend (JSON strings refuse them raw).
  for (const char c : std::string_view("{}[]\",:\\'()="))
    attention_.set(static_cast<unsigned char>(c));
  for (unsigned c = 0; c < 0x20; ++c) attention_.set(c);
  attention_.set(0x7F);
}

bool ToolInterpreter::CanStop() const {
  if (error_ || ended_) return false;
  // Exactly Finish(kStop)'s decision, on a copied cursor.
  auto cursor = cursor_;
  ProbeOut out;
  if (!Grammar(format_, request_, limits_).Advance(cursor, JoinedText(pending_), true, out))
    return false;
  if (cursor.in_call || (cursor.in_block && cursor.block_calls == cursor.calls)) return false;
  return cursor.calls != 0 || !Constrained(request_);
}
std::optional<bool> ToolInterpreter::PlainVerdict() const {
  if (error_ || ended_) return false;
  const auto& s = cursor_;
  // Bytes held back (a marker's prefix, a character's start) are judged
  // with the candidate's: probe each then.
  const auto held = [&](std::size_t stepped) { return s.start + stepped < pending_.size(); };
  // Outside a call no marker can start in plain bytes (every marker's first
  // byte attends): answer text and reasoning take them all. A calls block
  // takes only space, which plain bytes may hold or not.
  if (!s.in_call) {
    if (s.in_block || held(0)) return std::nullopt;
    return true;
  }
  switch (format_.arguments) {
    case ToolArguments::kTaggedParameters:
      // A value's start or its bytes (raw or JSON): Outside only steps them.
      if ((s.tag_phase == 2 || s.tag_phase == 3) && !held(s.scan.at)) return true;
      return std::nullopt;
    case ToolArguments::kObjectNotation: {
      if (s.tag_name_end == std::string::npos) return std::nullopt;
      // Bytes held before the object cursor (a call end's prefix) are
      // stepped with the candidate, in whatever state they lead to.
      if (held(s.tag_name_end + s.object.at)) return std::nullopt;
      using S = ToolObjectCursor::State;
      if ((s.object.state == S::kQuoted && s.object.matched == 0) || s.object.state == S::kBareKey)
        return true;
      if (s.object.state == S::kJsonString && s.object.escape == 0 && !s.object.high_surrogate)
        return true;
      return std::nullopt;
    }
    case ToolArguments::kJsonEnvelope:
    case ToolArguments::kPythonicCalls:
      return std::nullopt;
  }
  return std::nullopt;
}

bool ToolInterpreter::Allows(std::string_view candidate) const {
  if (error_ || ended_ || candidate.size() > limits_.max_bytes - received_) return false;
  auto cursor = cursor_;
  ProbeOut out;
  return Grammar(format_, request_, limits_)
      .Advance(cursor, JoinedText(pending_, candidate), false, out)
      .has_value();
}

ToolStatus ToolInterpreter::Fail(std::string error) {
  error_ = std::move(error);
  return std::unexpected(*error_);
}
ToolStatus ToolInterpreter::Push(std::string_view generated, const Sink& sink) {
  if (busy_) return Fail("tool output callbacks cannot reenter the interpreter");
  struct Active {
    bool& busy;
    explicit Active(bool& b) : busy(b) { busy = true; }
    Active(const Active&) = delete;
    Active& operator=(const Active&) = delete;
    Active(Active&&) = delete;
    Active& operator=(Active&&) = delete;
    ~Active() { busy = false; }
  } active(busy_);
  if (error_) return std::unexpected(*error_);
  if (ended_) return Fail("tool output already ended");
  if (paused_) return Fail("resume paused tool output before appending bytes");
  if (generated.size() > limits_.max_bytes - received_)
    return Fail("generated output exceeds its byte budget");
  received_ += generated.size();
  pending_ += generated;
  return Drain(false, sink);
}

ToolStatus ToolInterpreter::Drain(bool final, const Sink& sink) {
  EmitOut out{.sink = sink, .paused = paused_};
  const auto advanced =
      Grammar(format_, request_, limits_).Advance(cursor_, JoinedText(pending_), final, out);
  pending_.erase(0, cursor_.start);
  cursor_.start = 0;
  if (error_) return std::unexpected(*error_);  // a callback reentered
  if (!advanced) return Fail(advanced.error());
  return {};
}

ToolStatus ToolInterpreter::Resume(const Sink& sink) {
  if (busy_) return Fail("tool output callbacks cannot reenter the interpreter");
  if (error_) return std::unexpected(*error_);
  paused_ = false;
  if (finishing_) return Finish(*finishing_, sink);
  busy_ = true;
  const auto result = Drain(false, sink);
  busy_ = false;
  return result;
}

ToolStatus ToolInterpreter::Finish(ToolFinish reason, const Sink& sink) {
  if (busy_) return Fail("tool output callbacks cannot reenter the interpreter");
  struct Active {
    bool& busy;
    explicit Active(bool& b) : busy(b) { busy = true; }
    Active(const Active&) = delete;
    Active& operator=(const Active&) = delete;
    Active(Active&&) = delete;
    Active& operator=(Active&&) = delete;
    ~Active() { busy = false; }
  } active(busy_);
  if (error_) return std::unexpected(*error_);
  if (ended_) return Fail("tool output already ended");
  finishing_ = reason;
  if (paused_) return {};
  if (auto drained = Drain(true, sink); !drained) return drained;
  if (paused_) return {};
  ended_ = true;
  if (cursor_.in_call || (cursor_.in_block && cursor_.block_calls == cursor_.calls)) {
    if (reason != ToolFinish::kLength) return Fail("incomplete tool call at natural completion");
    pending_.clear();
  }
  // An output-limit end is the request's own token allowance: a required call
  // it cut short ends the reply by length (as a forced span the allowance
  // cuts does), not as an invalid output. A natural end needs the call.
  if (Constrained(request_) && cursor_.calls == 0 && reason == ToolFinish::kStop)
    return Fail("generation did not complete a required tool call");
  return {};
}

std::expected<std::vector<ToolResultPart>, std::string> OrderToolResults(
    std::span<const ToolUsePart> calls, std::span<const ToolResultPart> results) {
  std::vector<ToolResultPart> out(results.begin(), results.end());
  std::unordered_map<std::string_view, std::size_t> call_index;
  call_index.reserve(calls.size());
  bool missing = false;
  for (std::size_t i = 0; i < calls.size(); ++i) {
    if (calls[i].id.empty()) {
      missing = true;
      continue;
    }
    if (!call_index.emplace(calls[i].id, i).second) return Bad("duplicate tool call ID");
  }
  std::unordered_set<std::string_view> seen;
  seen.reserve(results.size());
  std::vector<std::size_t> order;
  order.reserve(results.size());
  for (const auto& result : results) {
    if (result.tool_use_id.empty()) {
      missing = true;
      continue;
    }
    if (!seen.insert(result.tool_use_id).second) return Bad("duplicate tool result ID");
    const auto found = call_index.find(result.tool_use_id);
    if (found == call_index.end()) return Bad("unknown tool result ID");
    order.push_back(found->second);
  }
  if (missing) return out;
  std::vector<std::size_t> indices(results.size());
  for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;
  std::ranges::sort(indices, {}, [&](std::size_t i) { return order[i]; });
  for (std::size_t i = 0; i < indices.size(); ++i) out[i] = results[indices[i]];
  return out;
}
}  // namespace llmp::chat
