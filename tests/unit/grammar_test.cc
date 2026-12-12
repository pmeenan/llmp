// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "grammar/compiler.h"
#include "grammar/error.h"
#include "grammar/matcher.h"
#include "grammar/schema_validator.h"
#include "grammar/tokenizer_adapter.h"
#include "tokenizer/tokenizer.h"

namespace llmp::grammar {
namespace {

// Builds a clean byte-complete ASCII + multi-char raw vocabulary for deterministic
// token-by-token grammar tests. Token 0 is EOS ("<eos>").
VocabularyAdapter MakeTestVocabulary() {
  RawVocabularySpec spec;
  spec.encoding = VocabEncoding::kRaw;
  spec.tokens.push_back("<eos>");  // id 0
  for (int c = 32; c <= 126; ++c) {
    spec.tokens.emplace_back(1, static_cast<char>(c));
  }
  spec.tokens.push_back("\n");
  spec.tokens.push_back("\t");
  // Multi-character tokens useful for trigger & JSON tests.
  spec.tokens.push_back("</think>");
  spec.tokens.push_back("</th");
  spec.tokens.push_back("ink>");
  spec.tokens.push_back("ink>{");
  spec.tokens.push_back("true");
  spec.tokens.push_back("false");
  spec.tokens.push_back("null");
  spec.tokens.push_back("\"name\"");
  spec.tokens.push_back("\"age\"");
  // Contains U+0001 control byte, which is invalid everywhere in RFC 8259 JSON.
  spec.tokens.push_back("\x01INVALID");
  spec.stop_token_ids = {0};

  auto vocab = VocabularyAdapter::FromRaw(spec);
  EXPECT_TRUE(vocab.has_value()) << (vocab ? "" : vocab.error().message);
  return std::move(*vocab);
}

std::int32_t FindToken(const VocabularyAdapter& vocab, std::string_view text) {
  for (std::int32_t id = 0; id < vocab.vocab_size(); ++id) {
    if (vocab.DecodedToken(id) == text) {
      return id;
    }
  }
  return -1;
}

// Greedily samples token-by-token under `matcher`, using adversarial logits where
// invalid tokens are given higher preference than valid ones, verifying that
// ApplyBitmaskToLogits always forces valid constrained output.
std::string SampleConstrained(const VocabularyAdapter& vocab, GrammarMatcher& matcher,
                              std::string_view desired_output, int max_steps = 256) {
  const std::int32_t eos_id = vocab.stop_token_ids().front();
  const std::int32_t garbage_id = FindToken(vocab, "\x01INVALID");
  EXPECT_GE(garbage_id, 0);

  BitmaskBuffer bitmask(vocab.vocab_size());
  std::string produced;
  std::size_t pos = 0;

  for (int step = 0; step < max_steps && !matcher.IsTerminated(); ++step) {
    const bool needs_mask = matcher.FillNextTokenBitmask(bitmask);
    std::vector<float> logits(static_cast<std::size_t>(vocab.vocab_size()), -10.0f);

    // Give adversarial high logit to garbage token (must be masked out!).
    logits[static_cast<std::size_t>(garbage_id)] = 100.0f;

    // Prefer the next single character of desired_output, or EOS when done.
    if (pos < desired_output.size()) {
      const std::int32_t want = FindToken(vocab, desired_output.substr(pos, 1));
      EXPECT_GE(want, 0);
      logits[static_cast<std::size_t>(want)] = 5.0f;
    } else {
      logits[static_cast<std::size_t>(eos_id)] = 5.0f;
    }

    if (needs_mask) {
      ApplyBitmaskToLogits(logits, bitmask.view());
    }

    // Argmax over masked logits.
    auto best_it = std::ranges::max_element(logits);
    EXPECT_TRUE(std::isfinite(*best_it)) << "all tokens masked out at step " << step
                                         << " after '" << produced << "'";
    const auto best_id = static_cast<std::int32_t>(std::distance(logits.begin(), best_it));

    // Garbage must never win once masked.
    if (needs_mask) {
      EXPECT_NE(best_id, garbage_id);
    }

    EXPECT_TRUE(matcher.AcceptToken(best_id)) << "matcher rejected allowed token " << best_id;
    if (best_id == eos_id) {
      break;
    }
    const std::string_view piece = vocab.DecodedToken(best_id);
    produced.append(piece);
    pos += piece.size();
  }
  return produced;
}

TEST(GrammarSchemaValidatorTest, AcceptsDocumentedSubsetAndCanonicalizes) {
  const std::string schema_a = R"({
    "type": "object",
    "description": "A user record",
    "required": ["name", "role"],
    "additionalProperties": false,
    "properties": {
      "name": { "type": "string", "minLength": 1, "maxLength": 64 },
      "handle": { "type": "string", "pattern": "^[A-Za-z ]+$" },
      "role": { "enum": ["admin", "user", "guest"] },
      "age": { "type": "integer", "minimum": 0, "maximum": 150 },
      "score": { "type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 100.0 },
      "active": { "type": "boolean" },
      "email": { "type": "string", "format": "email" },
      "tags": { "type": "array", "items": { "type": "string" }, "minItems": 0, "maxItems": 5 },
      "meta": { "$ref": "#/$defs/Meta" }
    },
    "$defs": {
      "Meta": {
        "type": "object",
        "properties": {
          "version": { "const": 1 },
          "note": { "type": ["string", "null"] }
        },
        "additionalProperties": false
      }
    }
  })";

  // Same schema with different whitespace and key ordering.
  const std::string schema_b = R"({
    "$defs": {
      "Meta": {
        "additionalProperties": false,
        "properties": {
          "note": {"type": ["string", "null"]},
          "version": {"const": 1}
        },
        "type": "object"
      }
    },
    "additionalProperties": false,
    "description": "A user record",
    "properties": {
      "active": {"type": "boolean"},
      "age": {"maximum": 150, "minimum": 0, "type": "integer"},
      "email": {"format": "email", "type": "string"},
      "handle": {"pattern": "^[A-Za-z ]+$", "type": "string"},
      "meta": {"$ref": "#/$defs/Meta"},
      "name": {"maxLength": 64, "minLength": 1, "type": "string"},
      "role": {"enum": ["admin", "user", "guest"]},
      "score": {"exclusiveMaximum": 100.0, "exclusiveMinimum": 0.0, "type": "number"},
      "tags": {"items": {"type": "string"}, "maxItems": 5, "minItems": 0, "type": "array"}
    },
    "required": ["name", "role"],
    "type": "object"
  })";

  auto res_a = ValidateJsonSchema(schema_a);
  auto res_b = ValidateJsonSchema(schema_b);
  ASSERT_TRUE(res_a.has_value()) << res_a.error().message;
  ASSERT_TRUE(res_b.has_value()) << res_b.error().message;
  EXPECT_EQ(res_a->canonical_json, res_b->canonical_json);
}

TEST(GrammarSchemaValidatorTest, RefusesUnsupportedAndAdversarialSchemasWithoutCrashing) {
  // Empty and malformed JSON.
  EXPECT_FALSE(ValidateJsonSchema("").has_value());
  EXPECT_FALSE(ValidateJsonSchema("{not valid json").has_value());
  EXPECT_FALSE(ValidateJsonSchema("true").has_value());
  EXPECT_FALSE(ValidateJsonSchema("[]").has_value());

  // Unsupported keywords explicitly refused.
  const std::vector<std::string> unsupported = {
      R"({"type":"object","not":{"type":"null"}})",
      R"({"type":"object","if":{"type":"object"},"then":{"type":"object"}})",
      R"({"type":"object","dependentRequired":{"a":["b"]}})",
      R"({"type":"object","patternProperties":{"^S_":{"type":"string"}}})",
      R"({"type":"object","propertyNames":{"minLength":2}})",
      R"({"type":"object","unevaluatedProperties":false})",
      R"({"type":"array","items":{"type":"integer"},"uniqueItems":true})",
      R"({"type":"array","contains":{"type":"integer"}})",
      R"({"type":"string","contentEncoding":"base64"})",
      R"({"type":"string","format":"custom-unsupported-format"})",
      R"({"$ref":"https://example.com/external.json"})",
      R"({"type":"object","unknownFutureKeyword":123})",
  };
  for (const auto& s : unsupported) {
    auto res = ValidateJsonSchema(s);
    ASSERT_FALSE(res.has_value()) << "expected refusal for: " << s;
    EXPECT_EQ(res.error().code, ErrorCode::kUnsupportedSchema) << s << ": " << res.error().message;
  }

  // Invalid schema semantics (bad regex, unresolved $ref, direct cycle, inverted bounds).
  const std::vector<std::string> invalid = {
      R"({"type":"string","pattern":"[unclosed("})",
      R"({"$ref":"#/$defs/DoesNotExist"})",
      R"({"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})",
      R"({"type":"integer","minimum":10,"maximum":5})",
      R"({"type":"string","minLength":10,"maxLength":3})",
      R"({"type":"array","minItems":5,"maxItems":2})",
      R"({"type":"object","minProperties":4,"maxProperties":1})",
      R"({"type":"integer","multipleOf":0})",
      R"({"enum":[]})",
      R"({"type":"bogus"})",
      R"({"type":"integer","minimum":-9223372036854776000.0})",
  };
  for (const auto& s : invalid) {
    auto res = ValidateJsonSchema(s);
    ASSERT_FALSE(res.has_value()) << "expected refusal for: " << s;
    EXPECT_EQ(res.error().code, ErrorCode::kInvalidSchema) << s << ": " << res.error().message;
  }

  // Deeply nested schema refused cleanly without stack overflow.
  std::string deep;
  for (int i = 0; i < 64; ++i) {
    deep += R"({"type":"object","properties":{"a":)";
  }
  deep += R"({"type":"string"})";
  for (int i = 0; i < 64; ++i) {
    deep += "}}";
  }
  auto deep_res = ValidateJsonSchema(deep);
  ASSERT_FALSE(deep_res.has_value());
  EXPECT_EQ(deep_res.error().code, ErrorCode::kSchemaTooDeep);

  // Oversized schema refused cleanly.
  SchemaLimits small_limits;
  small_limits.max_bytes = 64;
  auto big_res = ValidateJsonSchema(std::string(128, ' '), small_limits);
  ASSERT_FALSE(big_res.has_value());
  EXPECT_EQ(big_res.error().code, ErrorCode::kSchemaTooLarge);

  // $ref pointing into unvalidated metadata ("default", "const") must still be validated.
  auto ref_default = ValidateJsonSchema(
      R"({"default":{"not":{"type":"null"}},"$ref":"#/default"})");
  ASSERT_FALSE(ref_default.has_value());
  EXPECT_EQ(ref_default.error().code, ErrorCode::kUnsupportedSchema);

  auto ref_default_bad_regex = ValidateJsonSchema(
      R"({"default":{"type":"string","pattern":"[unclosed("},"$ref":"#/default"})");
  ASSERT_FALSE(ref_default_bad_regex.has_value());
  EXPECT_EQ(ref_default_bad_regex.error().code, ErrorCode::kInvalidSchema);

  // Non-printable-ASCII regex pattern must be refused (prevents fallback to RegexToEBNF).
  auto non_ascii_pat = ValidateJsonSchema(R"json({"type":"string","pattern":"caf\u00e9(?i:a)"})json");
  ASSERT_FALSE(non_ascii_pat.has_value());
  EXPECT_EQ(non_ascii_pat.error().code, ErrorCode::kUnsupportedSchema);

  // Empty-language regex pattern must be refused (prevents fallback to RegexToEBNF).
  auto empty_lang_pat = ValidateJsonSchema(R"({"type":"string","pattern":"[^\\s\\S]"})");
  ASSERT_FALSE(empty_lang_pat.has_value());
  EXPECT_EQ(empty_lang_pat.error().code, ErrorCode::kInvalidSchema);
}

TEST(GrammarEngineTest, JsonObjectModeForcesValidJson) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  GrammarSpec spec;
  spec.kind = GrammarKind::kJsonObject;
  auto compiled = compiler.Compile(vocab, spec);
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;
  EXPECT_GT(compiled->memory_bytes(), 0U);

  auto matcher = GrammarMatcher::Create(*compiled);
  ASSERT_TRUE(matcher.has_value()) << matcher.error().message;
  EXPECT_TRUE(matcher->IsTriggered());

  const std::string target = R"({"hello":"world","n":42,"ok":true})";
  const std::string produced = SampleConstrained(vocab, *matcher, target);
  EXPECT_EQ(produced, target);
  EXPECT_TRUE(matcher->IsTerminated());
  EXPECT_TRUE(base::json::Parse(produced).has_value());
}

TEST(GrammarEngineTest, JsonSchemaAndStrictToolArguments) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  const std::string schema = R"({
    "type": "object",
    "properties": {
      "city": { "type": "string" },
      "unit": { "enum": ["c", "f"] },
      "days": { "type": "integer", "minimum": 1, "maximum": 7 },
      "alerts": { "type": "boolean" },
      "coords": {
        "type": "object",
        "properties": {
          "lat": { "type": "number" },
          "lon": { "type": "number" }
        },
        "required": ["lat", "lon"],
        "additionalProperties": false
      },
      "tags": {
        "type": "array",
        "items": { "type": "string" }
      }
    },
    "required": ["city", "unit", "days", "alerts", "coords", "tags"],
    "additionalProperties": false
  })";

  GrammarSpec spec;
  spec.kind = GrammarKind::kStrictToolArguments;
  spec.schema_json = schema;
  auto compiled = compiler.Compile(vocab, spec);
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

  auto matcher = GrammarMatcher::Create(*compiled);
  ASSERT_TRUE(matcher.has_value()) << matcher.error().message;

  const std::string target =
      R"({"alerts":false,"city":"Boston","coords":{"lat":42.3,"lon":-71.0},"days":3,"tags":["rain"],"unit":"c"})";
  const std::string produced = SampleConstrained(vocab, *matcher, target);
  EXPECT_EQ(produced, target);
  EXPECT_TRUE(matcher->IsTerminated());

  // Verify strict mode rejects an unexpected extra property.
  matcher->Reset();
  EXPECT_FALSE(matcher->IsTerminated());
  EXPECT_FALSE(matcher->AcceptString(
      R"({"alerts":false,"city":"Boston","coords":{"lat":42.3,"lon":-71.0},"days":3,"tags":[],"unit":"c","extra":1})"));
}

TEST(GrammarEngineTest, TriggerSequenceKeepsReasoningFreeAndSupportsRollback) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  const std::string schema = R"({
    "type": "object",
    "properties": { "answer": { "type": "integer" } },
    "required": ["answer"],
    "additionalProperties": false
  })";

  GrammarSpec spec;
  spec.kind = GrammarKind::kJsonSchema;
  spec.schema_json = schema;
  auto compiled = compiler.Compile(vocab, spec);
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

  MatcherOptions mopts;
  mopts.trigger_sequence = std::string("</think>");
  auto matcher = GrammarMatcher::Create(*compiled, std::move(mopts));
  ASSERT_TRUE(matcher.has_value()) << matcher.error().message;
  EXPECT_FALSE(matcher->IsTriggered());

  BitmaskBuffer bitmask(vocab.vocab_size());
  // Before trigger: unconstrained (returns false, all tokens allowed).
  EXPECT_FALSE(matcher->FillNextTokenBitmask(bitmask));
  const std::int32_t garbage_id = FindToken(vocab, "\x01INVALID");
  ASSERT_GE(garbage_id, 0);
  EXPECT_TRUE(bitmask.IsTokenAllowed(garbage_id));

  // Accept arbitrary reasoning text including garbage token.
  EXPECT_TRUE(matcher->AcceptToken(garbage_id));
  EXPECT_FALSE(matcher->IsTriggered());

  // Split trigger across two tokens: "</th" + "ink>".
  const std::int32_t part1 = FindToken(vocab, "</th");
  const std::int32_t part2 = FindToken(vocab, "ink>");
  ASSERT_GE(part1, 0);
  ASSERT_GE(part2, 0);
  EXPECT_TRUE(matcher->AcceptToken(part1));
  EXPECT_FALSE(matcher->IsTriggered());
  EXPECT_TRUE(matcher->AcceptToken(part2));
  EXPECT_TRUE(matcher->IsTriggered());

  // After trigger: constrained! Garbage token must now be masked out.
  EXPECT_TRUE(matcher->FillNextTokenBitmask(bitmask));
  EXPECT_FALSE(bitmask.IsTokenAllowed(garbage_id));

  // Roll back across the trigger boundary.
  ASSERT_TRUE(matcher->Rollback(1).has_value());
  EXPECT_FALSE(matcher->IsTriggered());
  EXPECT_FALSE(matcher->FillNextTokenBitmask(bitmask));

  // Now trigger with a token that also carries the opening '{' ("ink>{").
  const std::int32_t part2_with_brace = FindToken(vocab, "ink>{");
  ASSERT_GE(part2_with_brace, 0);
  EXPECT_TRUE(matcher->AcceptToken(part2_with_brace));
  EXPECT_TRUE(matcher->IsTriggered());

  // Complete the remaining JSON after '{'.
  const std::string rest = SampleConstrained(vocab, *matcher, R"("answer":7})");
  EXPECT_EQ(rest, R"("answer":7})");
  EXPECT_TRUE(matcher->IsTerminated());

  // Out-of-range rollback returns an error instead of crashing.
  auto bad_rb = matcher->Rollback(9999);
  EXPECT_FALSE(bad_rb.has_value());
  EXPECT_EQ(bad_rb.error().code, ErrorCode::kInvalidArgument);
  auto neg_rb = matcher->Rollback(-1);
  EXPECT_FALSE(neg_rb.has_value());
}

TEST(GrammarEngineTest, ByteBoundedCompileCacheHitsEvictsAndCancels) {
  auto vocab = MakeTestVocabulary();

  // First measure the compiled size of one small schema.
  const std::string schema1 =
      R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})";
  const std::string schema1_reordered =
      R"({ "additionalProperties": false, "required": ["a"], "properties": { "a": { "type": "integer" } }, "type": "object" })";
  const std::string schema2 =
      R"({"type":"object","properties":{"b":{"type":"string"}},"required":["b"],"additionalProperties":false})";
  const std::string schema3 =
      R"({"type":"object","properties":{"c":{"type":"boolean"}},"required":["c"],"additionalProperties":false})";

  auto make_schema_spec = [](std::string s) {
    GrammarSpec sp;
    sp.kind = GrammarKind::kJsonSchema;
    sp.schema_json = std::move(s);
    return sp;
  };
  auto make_json_obj_spec = []() {
    GrammarSpec sp;
    sp.kind = GrammarKind::kJsonObject;
    return sp;
  };

  std::size_t larger_entry_bytes = 0;
  std::size_t smaller_entry_delta = 0;
  {
    GrammarCompiler probe;
    auto c2 = probe.Compile(vocab, make_schema_spec(schema2));
    ASSERT_TRUE(c2.has_value()) << c2.error().message;
    larger_entry_bytes = probe.Stats().bytes;
    ASSERT_GT(larger_entry_bytes, 0U);
    auto c1 = probe.Compile(vocab, make_schema_spec(schema1));
    ASSERT_TRUE(c1.has_value()) << c1.error().message;
    ASSERT_GT(probe.Stats().bytes, larger_entry_bytes);
    smaller_entry_delta = probe.Stats().bytes - larger_entry_bytes;
  }

  // Configure cache to hold the larger single entry + shared vocab, but not both entries
  // together, so inserting a 2nd/3rd entry forces LRU eviction.
  CompilerConfig cfg;
  cfg.max_cache_bytes = larger_entry_bytes + (smaller_entry_delta / 2U);
  cfg.worker_threads = 1;
  GrammarCompiler compiler(cfg);

  auto c1 = compiler.Compile(vocab, make_schema_spec(schema1));
  ASSERT_TRUE(c1.has_value());
  EXPECT_EQ(compiler.Stats().misses, 1U);
  EXPECT_EQ(compiler.Stats().hits, 0U);

  // Equivalent schema with different key order / whitespace must hit the cache immediately!
  auto h1_hit = compiler.CompileAsync(vocab, make_schema_spec(schema1_reordered));
  EXPECT_TRUE(h1_hit.IsReady());
  auto c1_hit = h1_hit.TryTake();
  ASSERT_TRUE(c1_hit.has_value());
  ASSERT_TRUE(c1_hit->has_value());
  EXPECT_EQ(compiler.Stats().hits, 1U);

  // Compile two distinct schemas to force eviction under the tight byte budget.
  auto c2 = compiler.Compile(vocab, make_schema_spec(schema2));
  ASSERT_TRUE(c2.has_value());
  auto c3 = compiler.Compile(vocab, make_schema_spec(schema3));
  ASSERT_TRUE(c3.has_value());

  const CacheStats st = compiler.Stats();
  EXPECT_LE(st.bytes, cfg.max_cache_bytes);
  EXPECT_GE(st.evictions, 1U);

  // Test async WaitFor and Cancel.
  auto h_async = compiler.CompileAsync(vocab, make_json_obj_spec());
  auto waited = h_async.WaitFor(std::chrono::seconds(10));
  ASSERT_TRUE(waited.has_value());
  ASSERT_TRUE(waited->has_value());

  compiler.ClearCache();
  EXPECT_EQ(compiler.Stats().entries, 0U);
  EXPECT_EQ(compiler.Stats().bytes, 0U);

  // Submit multiple async compiles and cancel one immediately.
  auto h_keep = compiler.CompileAsync(vocab, make_schema_spec(schema1));
  auto h_cancel = compiler.CompileAsync(vocab, make_schema_spec(schema2));
  h_cancel.Cancel();
  auto cancelled_res = h_cancel.Wait();
  ASSERT_FALSE(cancelled_res.has_value());
  EXPECT_EQ(cancelled_res.error().code, ErrorCode::kCancelled);

  auto kept_res = h_keep.Wait();
  ASSERT_TRUE(kept_res.has_value());
}

TEST(GrammarEngineTest, BuildsFromNativeLlmpTokenizer) {
  tokenizer::TokenizerSpec tspec;
  tspec.pre_tokenizer = tokenizer::PreTokenizer::kRawBpe;
  tspec.tokens.push_back("<eos>");
  tspec.kinds.push_back(tokenizer::TokenKind::kControl);
  for (int b = 0; b < 256; ++b) {
    char hex[8];
    std::snprintf(hex, sizeof(hex), "<0x%02X>", b);
    tspec.tokens.emplace_back(hex);
    tspec.kinds.push_back(tokenizer::TokenKind::kByte);
  }
  for (int c = 32; c <= 126; ++c) {
    tspec.tokens.emplace_back(1, static_cast<char>(c));
    tspec.kinds.push_back(tokenizer::TokenKind::kNormal);
  }
  tspec.tokens.emplace_back("\xe2\x96\x81");  // SentencePiece / raw BPE whitespace marker '▁'
  tspec.kinds.push_back(tokenizer::TokenKind::kNormal);
  tspec.eos = 0;

  auto tok = tokenizer::Tokenizer::Create(std::move(tspec));
  ASSERT_TRUE(tok.has_value()) << tok.error().ToString();

  auto vocab = VocabularyAdapter::FromTokenizer(*tok);
  ASSERT_TRUE(vocab.has_value()) << vocab.error().message;
  EXPECT_EQ(vocab->vocab_size(), static_cast<std::int32_t>(tok->size()));
  EXPECT_EQ(vocab->vocab_digest().size(), 64U);
  ASSERT_FALSE(vocab->stop_token_ids().empty());
  EXPECT_EQ(vocab->stop_token_ids().front(), 0);

  GrammarCompiler compiler;
  GrammarSpec spec;
  spec.kind = GrammarKind::kJsonObject;
  auto compiled = compiler.Compile(*vocab, spec);
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

  auto matcher = GrammarMatcher::Create(*compiled);
  ASSERT_TRUE(matcher.has_value()) << matcher.error().message;
  EXPECT_TRUE(matcher->AcceptString(R"({"ok":true})"));
  EXPECT_TRUE(matcher->IsCompleted());
}

TEST(GrammarEngineTest, AdversarialMatcherAndCompilerEdgeCases) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  GrammarSpec spec;
  spec.kind = GrammarKind::kJsonObject;
  auto compiled = compiler.Compile(vocab, spec);
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

  // Empty override_stop_tokens must return an error instead of aborting.
  {
    MatcherOptions opts;
    opts.override_stop_tokens = std::vector<std::int32_t>{};
    auto bad_matcher = GrammarMatcher::Create(*compiled, std::move(opts));
    ASSERT_FALSE(bad_matcher.has_value());
    EXPECT_EQ(bad_matcher.error().code, ErrorCode::kInvalidArgument);
  }

  // Calling FillNextTokenBitmask after accepting stop token must not abort.
  {
    auto matcher = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(matcher.has_value());
    EXPECT_TRUE(matcher->AcceptString(R"({"a":1})"));
    EXPECT_TRUE(matcher->AcceptToken(0));  // EOS
    EXPECT_TRUE(matcher->IsTerminated());
    BitmaskBuffer bm(vocab.vocab_size());
    EXPECT_TRUE(matcher->FillNextTokenBitmask(bm));
    for (std::int32_t id = 0; id < vocab.vocab_size(); ++id) {
      EXPECT_FALSE(bm.IsTokenAllowed(id));
    }
  }

  // Overlapping-prefix trigger ("aab" on "aaab") + 1-byte trigger ("|") with rollback.
  {
    MatcherOptions opts;
    opts.trigger_sequence = std::string("aab");
    auto matcher = GrammarMatcher::Create(*compiled, std::move(opts));
    ASSERT_TRUE(matcher.has_value());
    const std::int32_t tok_a = FindToken(vocab, "a");
    const std::int32_t tok_b = FindToken(vocab, "b");
    ASSERT_GE(tok_a, 0);
    ASSERT_GE(tok_b, 0);
    EXPECT_TRUE(matcher->AcceptToken(tok_a));
    EXPECT_TRUE(matcher->AcceptToken(tok_a));
    EXPECT_TRUE(matcher->AcceptToken(tok_a));
    EXPECT_FALSE(matcher->IsTriggered());
    EXPECT_TRUE(matcher->AcceptToken(tok_b));
    EXPECT_TRUE(matcher->IsTriggered());
    ASSERT_TRUE(matcher->Rollback(1).has_value());
    EXPECT_FALSE(matcher->IsTriggered());
    EXPECT_TRUE(matcher->AcceptToken(tok_b));
    EXPECT_TRUE(matcher->IsTriggered());
  }
  {
    MatcherOptions opts;
    opts.trigger_sequence = std::string("|");
    auto matcher = GrammarMatcher::Create(*compiled, std::move(opts));
    ASSERT_TRUE(matcher.has_value());
    const std::int32_t tok_a = FindToken(vocab, "a");
    const std::int32_t tok_bar = FindToken(vocab, "|");
    for (int i = 0; i < 128; ++i) {
      EXPECT_TRUE(matcher->AcceptToken(tok_a));
    }
    EXPECT_FALSE(matcher->IsTriggered());
    EXPECT_TRUE(matcher->AcceptToken(tok_bar));
    EXPECT_TRUE(matcher->IsTriggered());
    ASSERT_TRUE(matcher->Rollback(1).has_value());
    EXPECT_FALSE(matcher->IsTriggered());
  }

  // ApplyBitmaskToLogits with truncated bitmask words and NaN logits.
  {
    std::vector<float> logits(40, 1.0f);
    logits[35] = std::numeric_limits<float>::quiet_NaN();
    std::int32_t single_word[1] = {0x00000001};  // only token 0 allowed
    BitmaskView view{.words = single_word, .vocab_size = 40};
    ApplyBitmaskToLogits(logits, view);
    EXPECT_EQ(logits[0], 1.0f);
    EXPECT_TRUE(std::isinf(logits[1]) && logits[1] < 0.0f);
    EXPECT_TRUE(std::isinf(logits[35]) && logits[35] < 0.0f);
    EXPECT_TRUE(std::isinf(logits[39]) && logits[39] < 0.0f);
  }

  // Evicting a cached grammar while a handle is held must keep the handle valid.
  {
    CompilerConfig cfg;
    cfg.max_cache_bytes = vocab.memory_bytes() + compiled->memory_bytes() + 512U;
    GrammarCompiler tiny(cfg);
    auto h1 = tiny.Compile(vocab, spec);
    ASSERT_TRUE(h1.has_value());
    tiny.ClearCache();
    auto m = GrammarMatcher::Create(*h1);
    ASSERT_TRUE(m.has_value());
    EXPECT_TRUE(m->AcceptString(R"({"still_valid":true})"));
    EXPECT_TRUE(m->IsCompleted());
  }
}

TEST(GrammarEngineTest, SharedVocabularyReuseAndMemoryBudgetAccounting) {
  auto make_large_vocab = [](std::string_view tag) {
    RawVocabularySpec spec;
    constexpr std::size_t kVocabSize = 60'000;
    spec.tokens.reserve(kVocabSize);
    spec.tokens.emplace_back("<eos>");
    spec.tokens.emplace_back("{");
    spec.tokens.emplace_back("}");
    spec.tokens.emplace_back("\"");
    spec.tokens.emplace_back(":");
    spec.tokens.emplace_back(",");
    spec.tokens.emplace_back(" ");
    spec.tokens.emplace_back("true");
    spec.tokens.emplace_back("false");
    for (int d = 0; d <= 9; ++d) {
      spec.tokens.emplace_back(1, static_cast<char>('0' + d));
    }
    for (char c = 'a'; c <= 'z'; ++c) {
      spec.tokens.emplace_back(1, c);
    }
    while (spec.tokens.size() < kVocabSize) {
      spec.tokens.push_back(std::string(tag) + "_" + std::to_string(spec.tokens.size()));
    }
    spec.stop_token_ids = {0};
    auto v = VocabularyAdapter::FromRaw(spec);
    EXPECT_TRUE(v.has_value());
    return std::move(*v);
  };

  const auto vocab_a0 = make_large_vocab("va");
  const std::size_t vocab_bytes = vocab_a0.memory_bytes();
  // 60K tokens must report multi-megabyte TokenizerInfo footprint.
  ASSERT_GT(vocab_bytes, std::size_t{4} << 20U);

  CompilerConfig cfg;
  // Enough for 1 shared vocabulary + many small schemas, but NOT 2 full vocabularies.
  cfg.max_cache_bytes = vocab_bytes + (vocab_bytes / 2U);
  cfg.worker_threads = 1;
  GrammarCompiler compiler(cfg);

  // Compile 8 distinct schemas, each with a freshly constructed VocabularyAdapter for vocab A.
  for (int i = 0; i < 8; ++i) {
    auto fresh_vocab = make_large_vocab("va");
    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json =
        R"({"type":"object","properties":{"k)" + std::to_string(i) +
        R"(":{"type":"integer"}},"required":["k)" + std::to_string(i) +
        R"("],"additionalProperties":false})";
    auto compiled = compiler.Compile(fresh_vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;
  }

  const CacheStats st_a = compiler.Stats();
  EXPECT_EQ(st_a.entries, 8U);
  EXPECT_EQ(st_a.cached_vocabularies, 1U);
  EXPECT_EQ(compiler.CacheMemoryBytes(), st_a.bytes);
  // Reported cache bytes honestly include the shared vocabulary footprint,
  // and remain strictly bounded under 1.5x vocab_bytes (shared, not 8x copies).
  EXPECT_GT(st_a.bytes, vocab_bytes);
  EXPECT_LE(st_a.bytes, cfg.max_cache_bytes);

  // Compiling a schema for a second large vocabulary under the 1.5x budget must
  // evict all schemas referencing vocab A and drop vocab A from the cache.
  auto vocab_b = make_large_vocab("vb");
  GrammarSpec spec_b;
  spec_b.kind = GrammarKind::kJsonSchema;
  spec_b.schema_json =
      R"({"type":"object","properties":{"b":{"type":"boolean"}},"required":["b"],"additionalProperties":false})";
  auto compiled_b = compiler.Compile(vocab_b, spec_b);
  ASSERT_TRUE(compiled_b.has_value()) << compiled_b.error().message;

  const CacheStats st_b = compiler.Stats();
  EXPECT_EQ(st_b.entries, 1U);
  EXPECT_EQ(st_b.cached_vocabularies, 1U);
  EXPECT_GE(st_b.evictions, 8U);
  EXPECT_LE(st_b.bytes, cfg.max_cache_bytes);

  compiler.ClearCache();
  EXPECT_EQ(compiler.CacheMemoryBytes(), 0U);
  EXPECT_EQ(compiler.Stats().cached_vocabularies, 0U);
}

TEST(GrammarEngineTest, RejectsUnsupportedAllOfAndMultipleOfConstraints) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  const std::vector<std::string> unsupported_schemas = {
      // Multi-branch allOf (xgrammar falls back to AnySpec and drops type + bounds).
      R"({"type":"object","properties":{"n":{"allOf":[{"type":"integer","minimum":1},{"type":"integer","maximum":5}]}},"required":["n"],"additionalProperties":false})",
      // multipleOf on type:number (xgrammar ignores it).
      R"({"type":"object","properties":{"n":{"type":"number","multipleOf":10}},"required":["n"],"additionalProperties":false})",
      // integer multipleOf > 1024 (xgrammar ignores it).
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":2048}},"required":["n"],"additionalProperties":false})",
      // integer multipleOf with one-sided range bound (xgrammar ignores it).
      R"({"type":"object","properties":{"n":{"type":"integer","minimum":0,"multipleOf":5}},"required":["n"],"additionalProperties":false})",
      // multipleOf on type array including number (xgrammar ignores it for the number branch).
      R"({"type":"object","properties":{"n":{"type":["integer","number"],"multipleOf":5}},"required":["n"],"additionalProperties":false})",
  };

  for (const auto& schema : unsupported_schemas) {
    auto validated = ValidateJsonSchema(schema);
    ASSERT_FALSE(validated.has_value()) << "should reject: " << schema;
    EXPECT_EQ(validated.error().code, ErrorCode::kUnsupportedSchema) << schema;

    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json = schema;
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_FALSE(compiled.has_value()) << "compiler should reject: " << schema;
    EXPECT_EQ(compiled.error().code, ErrorCode::kUnsupportedSchema) << schema;
  }

  const std::vector<std::string> invalid_schemas = {
      // Empty allOf array.
      R"({"type":"object","properties":{"n":{"allOf":[]}},"required":["n"],"additionalProperties":false})",
      // Zero / negative / fractional integer multipleOf.
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":0}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":-5}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":0.5}},"required":["n"],"additionalProperties":false})",
      // Unsatisfiable bounded integer multipleOf range (must reject as 400 invalid, not 500).
      R"({"type":"object","properties":{"n":{"type":"integer","minimum":1,"maximum":4,"multipleOf":5}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"type":"integer","minimum":-7,"maximum":-6,"multipleOf":5}},"required":["n"],"additionalProperties":false})",
  };
  for (const auto& schema : invalid_schemas) {
    auto validated = ValidateJsonSchema(schema);
    ASSERT_FALSE(validated.has_value()) << "should reject as invalid: " << schema;
    EXPECT_EQ(validated.error().code, ErrorCode::kInvalidSchema) << schema;
  }

  // Single-branch allOf (used by Pydantic $ref wrappers) remains supported and enforces constraints.
  {
    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json =
        R"({"type":"object","properties":{"n":{"allOf":[{"type":"integer","minimum":1,"maximum":5}]}},"required":["n"],"additionalProperties":false})";
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

    auto m_ok = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m_ok.has_value());
    EXPECT_TRUE(m_ok->AcceptString(R"({"n":3})"));
    EXPECT_TRUE(m_ok->AcceptToken(0));  // EOS
    EXPECT_TRUE(m_ok->IsTerminated());

    auto m_bad = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m_bad.has_value());
    EXPECT_FALSE(m_bad->AcceptString(R"({"n":false})"));
  }

  // Bounded integer multipleOf within xgrammar's supported range remains enforced through EOS.
  {
    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json =
        R"({"type":"object","properties":{"n":{"type":"integer","minimum":0,"maximum":50,"multipleOf":10}},"required":["n"],"additionalProperties":false})";
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

    auto m_ok = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m_ok.has_value());
    EXPECT_TRUE(m_ok->AcceptString(R"({"n":20})"));
    EXPECT_TRUE(m_ok->AcceptToken(0));  // EOS
    EXPECT_TRUE(m_ok->IsTerminated());

    auto m_bad = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m_bad.has_value());
    EXPECT_FALSE(m_bad->AcceptString(R"({"n":3})"));
  }
}

TEST(GrammarEngineTest, RejectsSiblingConstraintsAlongsideEnumConstCombinatorsAndRef) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  const std::vector<std::string> unsupported_sibling_schemas = {
      // enum + multipleOf (xgrammar's ParseEnum silently drops multipleOf).
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":10,"enum":[3,10]}},"required":["n"],"additionalProperties":false})",
      // Single-branch allOf beside multipleOf (xgrammar's ParseAllOf silently drops multipleOf).
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":10,"allOf":[{"enum":[3,10]}]}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"allOf":[{"type":"integer","minimum":1}],"multipleOf":10}},"required":["n"],"additionalProperties":false})",
      // const + multipleOf.
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":10,"const":3}},"required":["n"],"additionalProperties":false})",
      // anyOf / oneOf + sibling constraint.
      R"({"type":"object","properties":{"n":{"anyOf":[{"type":"integer"},{"type":"string"}],"minimum":1}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"oneOf":[{"type":"integer"},{"type":"string"}],"maximum":5}},"required":["n"],"additionalProperties":false})",
      // $ref + sibling constraint.
      R"({"$defs":{"N":{"type":"integer"}},"type":"object","properties":{"n":{"$ref":"#/$defs/N","minimum":1}},"required":["n"],"additionalProperties":false})",
      // enum / const value violating sibling type.
      R"({"type":"object","properties":{"n":{"type":"integer","enum":[3,"ten"]}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"type":"integer","const":"three"}},"required":["n"],"additionalProperties":false})",
      // format + pattern (xgrammar's GenerateString drops pattern).
      R"({"type":"object","properties":{"s":{"type":"string","format":"email","pattern":"^.*@example\\.com$"}},"required":["s"],"additionalProperties":false})",
      // pattern/format + minLength/maxLength (xgrammar's GenerateString drops length bounds).
      R"({"type":"object","properties":{"s":{"type":"string","pattern":"^[a-z]+$","minLength":3}},"required":["s"],"additionalProperties":false})",
      R"({"type":"object","properties":{"s":{"type":"string","pattern":"^[a-z]+$","maxLength":5}},"required":["s"],"additionalProperties":false})",
      R"({"type":"object","properties":{"s":{"type":"string","format":"email","minLength":10}},"required":["s"],"additionalProperties":false})",
      R"({"type":"object","properties":{"s":{"type":"string","format":"uuid","maxLength":16}},"required":["s"],"additionalProperties":false})",
      // Overlapping / non-provably-disjoint oneOf (xgrammar silently falls back to anyOf).
      R"({"type":"object","properties":{"n":{"oneOf":[{"type":"integer","minimum":1},{"type":"integer","maximum":5}]}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"oneOf":[{"type":"integer"},{"type":"number"}]}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"oneOf":[{"const":1},{"const":1.0}]}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"o":{"oneOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"b":{"type":"integer"}}}]}},"required":["o"],"additionalProperties":false})",
      // Typeless value-constraining keywords (xgrammar falls back to AnySpec or drops mismatched keywords).
      R"({"type":"object","properties":{"s":{"minLength":2}},"required":["s"],"additionalProperties":false})",
      R"({"type":"object","properties":{"n":{"minimum":1}},"required":["n"],"additionalProperties":false})",
      R"({"type":"object","properties":{"x":{"properties":{"a":{"type":"string"}},"items":{"type":"integer"}}},"required":["x"],"additionalProperties":false})",
  };

  for (const auto& schema : unsupported_sibling_schemas) {
    auto validated = ValidateJsonSchema(schema);
    ASSERT_FALSE(validated.has_value()) << "should reject: " << schema;
    EXPECT_EQ(validated.error().code, ErrorCode::kUnsupportedSchema) << schema;

    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json = schema;
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_FALSE(compiled.has_value()) << "compiler should reject: " << schema;
    EXPECT_EQ(compiled.error().code, ErrorCode::kUnsupportedSchema) << schema;

    GrammarSpec tool_spec;
    tool_spec.kind = GrammarKind::kStrictToolArguments;
    tool_spec.schema_json = schema;
    auto tool_compiled = compiler.Compile(vocab, tool_spec);
    ASSERT_FALSE(tool_compiled.has_value()) << "strict tool compiler should reject: " << schema;
    EXPECT_EQ(tool_compiled.error().code, ErrorCode::kUnsupportedSchema) << schema;
  }

  // Compatible type + enum / type + const remain accepted.
  EXPECT_TRUE(ValidateJsonSchema(
                  R"({"type":"object","properties":{"role":{"type":"string","enum":["a","b"]},"v":{"type":"integer","const":1}}})")
                  .has_value());

  // Semantic value validator enforces the true intersection even if called directly.
  const std::string enum_mult =
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":10,"enum":[3,10]}},"required":["n"],"additionalProperties":false})";
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(R"({"n":3})", enum_mult).has_value());
  EXPECT_TRUE(ValidateJsonValueAgainstSchema(R"({"n":10})", enum_mult).has_value());

  const std::string allof_mult =
      R"({"type":"object","properties":{"n":{"type":"integer","multipleOf":10,"allOf":[{"enum":[3,10]}]}},"required":["n"],"additionalProperties":false})";
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(R"({"n":3})", allof_mult).has_value());
  EXPECT_TRUE(ValidateJsonValueAgainstSchema(R"({"n":10})", allof_mult).has_value());
}

TEST(GrammarSchemaValidatorTest, SemanticValueValidatorIsOrderIndependentAndEnforcesSubset) {
  const std::string schema = R"({
    "$defs": {
      "Range": {
        "type": "object",
        "properties": {
          "min": { "type": "integer", "minimum": 0 },
          "max": { "type": "integer", "maximum": 100 }
        },
        "required": ["min", "max"],
        "additionalProperties": false
      }
    },
    "type": "object",
    "properties": {
      "query": { "type": "string", "minLength": 2, "maxLength": 16, "pattern": "^[A-Za-z ]+$" },
      "limit": { "type": "integer", "minimum": 1, "maximum": 50, "multipleOf": 1 },
      "filter": { "$ref": "#/$defs/Range" },
      "tags": {
        "type": "array",
        "prefixItems": [{ "type": "string" }],
        "items": { "type": "integer" },
        "minItems": 1,
        "maxItems": 3
      },
      "choice": {
        "oneOf": [
          { "type": "integer", "minimum": 10 },
          { "type": "string", "const": "auto" }
        ]
      }
    },
    "required": ["query", "limit", "filter"],
    "additionalProperties": false
  })";

  // Both canonical and reversed key orders at top-level and nested object must pass.
  EXPECT_TRUE(ValidateJsonValueAgainstSchema(
                  R"({"filter":{"max":10,"min":0},"limit":1,"query":"Paris"})", schema)
                  .has_value());
  EXPECT_TRUE(ValidateJsonValueAgainstSchema(
                  R"({"query":"Paris","limit":1,"filter":{"min":0,"max":10},"tags":["a",2],"choice":"auto"})",
                  schema)
                  .has_value());

  // Missing required property, wrong type, unexpected property, pattern mismatch, bounds.
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(R"({"query":"Paris"})", schema).has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(
                   R"({"query":"Paris","limit":"one","filter":{"min":0,"max":10}})", schema)
                   .has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(
                   R"({"query":"Paris","limit":1,"filter":{"min":0,"max":10},"extra":true})",
                   schema)
                   .has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(
                   R"({"query":"Paris123","limit":1,"filter":{"min":0,"max":10}})", schema)
                   .has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(
                   R"({"query":"Paris","limit":1,"filter":{"min":-1,"max":10}})", schema)
                   .has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(
                   R"({"query":"Paris","limit":1,"filter":{"min":0,"max":10},"tags":["a","bad"]})",
                   schema)
                   .has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(
                   R"({"query":"Paris","limit":1,"filter":{"min":0,"max":10},"choice":5})", schema)
                   .has_value());

  // strict_mode must not reject object properties on type:"object" + const/enum schemas.
  const std::string obj_const_schema = R"({"type":"object","const":{"a":1,"b":2}})";
  EXPECT_TRUE(ValidateJsonSchema(obj_const_schema).has_value());
  EXPECT_TRUE(ValidateJsonValueAgainstSchema(R"({"b":2,"a":1})", obj_const_schema,
                                             /*strict_mode=*/true)
                  .has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(R"({"a":1,"b":3})", obj_const_schema,
                                              /*strict_mode=*/true)
                   .has_value());

  const std::string obj_enum_schema = R"({"type":"object","enum":[{"a":1},{"b":2}]})";
  EXPECT_TRUE(ValidateJsonSchema(obj_enum_schema).has_value());
  EXPECT_TRUE(ValidateJsonValueAgainstSchema(R"({"a":1})", obj_enum_schema, /*strict_mode=*/true)
                  .has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema(R"({"c":3})", obj_enum_schema, /*strict_mode=*/true)
                   .has_value());

  // Exact JSON Schema numeric equality and int64-vs-double comparison above 2^53.
  EXPECT_TRUE(ValidateJsonValueAgainstSchema("1.0", R"({"const":1})").has_value());
  EXPECT_FALSE(ValidateJsonValueAgainstSchema("true", R"({"const":1})").has_value());
  EXPECT_FALSE(
      ValidateJsonValueAgainstSchema("9007199254740993", R"({"const":9007199254740992.0})")
          .has_value());
  EXPECT_TRUE(
      ValidateJsonValueAgainstSchema("9007199254740993", R"({"exclusiveMinimum":9007199254740992.0})")
          .has_value());

  // Recursive $ref deeper than max_ref_depth (16) remains valid while within max_depth.
  const std::string rec_schema = R"({
    "$defs": {
      "Node": {
        "type": "object",
        "properties": { "next": { "$ref": "#/$defs/Node" } },
        "additionalProperties": false
      }
    },
    "$ref": "#/$defs/Node"
  })";
  std::string deep_val = "{}";
  for (int i = 0; i < 20; ++i) {
    deep_val = R"({"next":)" + deep_val + "}";
  }
  EXPECT_TRUE(ValidateJsonValueAgainstSchema(deep_val, rec_schema, /*strict_mode=*/true).has_value());
}

TEST(GrammarEngineTest, DisjointOneOfCompilesMasksAndAcceptsEos) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  // Disjoint type-based oneOf.
  {
    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json =
        R"({"type":"object","properties":{"v":{"oneOf":[{"type":"string"},{"type":"integer"}]}},"required":["v"],"additionalProperties":false})";
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

    auto m_str = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m_str.has_value());
    BitmaskBuffer bitmask(vocab.vocab_size());
    EXPECT_TRUE(m_str->AcceptString(R"({"v":)"));
    EXPECT_TRUE(m_str->FillNextTokenBitmask(bitmask));
    // EOS is masked out before the value is complete.
    EXPECT_FALSE(bitmask.IsTokenAllowed(0));
    EXPECT_TRUE(m_str->AcceptString(R"("ok"})"));
    EXPECT_TRUE(m_str->FillNextTokenBitmask(bitmask));
    // EOS is allowed once the JSON object is complete.
    EXPECT_TRUE(bitmask.IsTokenAllowed(0));
    EXPECT_TRUE(m_str->IsCompleted());
    EXPECT_TRUE(m_str->AcceptToken(0));  // EOS
    EXPECT_TRUE(m_str->IsTerminated());

    auto m_int = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m_int.has_value());
    EXPECT_TRUE(m_int->AcceptString(R"({"v":42})"));
    EXPECT_TRUE(m_int->AcceptToken(0));
    EXPECT_TRUE(m_int->IsTerminated());

    auto m_bad = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m_bad.has_value());
    EXPECT_FALSE(m_bad->AcceptString(R"({"v":true})"));
  }

  // Disjoint const-based oneOf.
  {
    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json =
        R"({"type":"object","properties":{"v":{"oneOf":[{"const":"a"},{"const":"b"}]}},"required":["v"],"additionalProperties":false})";
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

    auto m = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m.has_value());
    EXPECT_TRUE(m->AcceptString(R"({"v":"a"})"));
    EXPECT_TRUE(m->AcceptToken(0));
    EXPECT_TRUE(m->IsTerminated());
  }

  // Discriminated object union oneOf.
  {
    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json = R"({
      "oneOf": [
        {"type":"object","properties":{"kind":{"const":"a"},"x":{"type":"integer"}},"required":["kind","x"],"additionalProperties":false},
        {"type":"object","properties":{"kind":{"const":"b"},"y":{"type":"string"}},"required":["kind","y"],"additionalProperties":false}
      ]
    })";
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

    auto m = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m.has_value());
    EXPECT_TRUE(m->AcceptString(R"({"kind":"b","y":"hi"})"));
    EXPECT_TRUE(m->AcceptToken(0));
    EXPECT_TRUE(m->IsTerminated());
  }
}

TEST(GrammarEngineTest, CacheSharesSingleCanonicalSchemaCopyUnderTightBudget) {
  auto vocab = MakeTestVocabulary();
  const std::string pad_a(100'000U, 'a');
  const std::string pad_b(100'000U, 'b');
  const std::string schema_a =
      R"({"type":"object","description":")" + pad_a +
      R"(","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false})";
  const std::string schema_b =
      R"({"type":"object","description":")" + pad_b +
      R"(","properties":{"y":{"type":"integer"}},"required":["y"],"additionalProperties":false})";

  // Probe the exact single-entry size first.
  GrammarSpec spec_a;
  spec_a.kind = GrammarKind::kJsonSchema;
  spec_a.schema_json = schema_a;
  GrammarSpec spec_b;
  spec_b.kind = GrammarKind::kJsonSchema;
  spec_b.schema_json = schema_b;

  std::size_t one_entry_bytes = 0;
  std::size_t two_entries_bytes = 0;
  {
    GrammarCompiler probe;
    auto ha = probe.Compile(vocab, spec_a);
    ASSERT_TRUE(ha.has_value()) << ha.error().message;
    one_entry_bytes = probe.Stats().bytes;
    // A second compile of the same schema hits cache and shares the exact same buffer.
    auto ha2 = probe.Compile(vocab, spec_a);
    ASSERT_TRUE(ha2.has_value());
    EXPECT_EQ(ha->canonical_schema().data(), ha2->canonical_schema().data());
    EXPECT_EQ(probe.Stats().hits, 1U);

    auto hb = probe.Compile(vocab, spec_b);
    ASSERT_TRUE(hb.has_value()) << hb.error().message;
    two_entries_bytes = probe.Stats().bytes;
  }

  // Delta for adding the second 100 KB schema must charge for ONE copy (~100 KB),
  // not three copies (~300 KB).
  ASSERT_GT(two_entries_bytes, one_entry_bytes);
  const std::size_t second_entry_delta = two_entries_bytes - one_entry_bytes;
  EXPECT_GE(second_entry_delta, 100'000U);
  EXPECT_LT(second_entry_delta, 200'000U);

  // With a budget that fits 1 large entry but not 2, the cache holds 1 entry and
  // evicts the first when the second arrives without exceeding the budget.
  CompilerConfig cfg;
  cfg.max_cache_bytes = one_entry_bytes + (second_entry_delta / 2U);
  GrammarCompiler bounded(cfg);

  auto h1 = bounded.Compile(vocab, spec_a);
  ASSERT_TRUE(h1.has_value());
  EXPECT_EQ(bounded.Stats().entries, 1U);
  EXPECT_LE(bounded.Stats().bytes, cfg.max_cache_bytes);

  auto h2 = bounded.Compile(vocab, spec_b);
  ASSERT_TRUE(h2.has_value());
  EXPECT_EQ(bounded.Stats().entries, 1U);
  EXPECT_GE(bounded.Stats().evictions, 1U);
  EXPECT_LE(bounded.Stats().bytes, cfg.max_cache_bytes);
}

TEST(GrammarSchemaValidatorTest, PatternEnforcesJsonSchemaAnchorAndSubstringSemantics) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  struct Case {
    std::string pattern;
    std::vector<std::string> accept;
    std::vector<std::string> reject;
  };
  const std::vector<Case> cases = {
      {
          .pattern = "^https://",
          .accept = {"https://example.com", "https://"},
          .reject = {"http://https://", "xhttps://"},
      },
      {
          .pattern = "[.]txt$",
          .accept = {"report.txt", ".txt"},
          .reject = {"report.txt.bak", "reporttxt"},
      },
      {
          .pattern = "foo",
          .accept = {"xxfooyy", "foo", "fooyy", "xxfoo"},
          .reject = {"bar", "fo"},
      },
      {
          .pattern = "^foo$",
          .accept = {"foo"},
          .reject = {"xfoo", "foox", "xfoox"},
      },
      {
          .pattern = "^a|b$",
          .accept = {"ax", "xb", "a", "b", "ab"},
          .reject = {"xax", "xbx", "c"},
      },
  };

  for (const auto& tc : cases) {
    const std::string schema = R"({"type":"object","properties":{"s":{"type":"string","pattern":")" +
                               tc.pattern + R"("}},"required":["s"],"additionalProperties":false})";
    ASSERT_TRUE(ValidateJsonSchema(schema).has_value()) << tc.pattern;

    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json = schema;
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << tc.pattern << ": " << compiled.error().message;

    for (const auto& ok_val : tc.accept) {
      const std::string doc = R"({"s":")" + ok_val + R"("})";
      EXPECT_TRUE(ValidateJsonValueAgainstSchema(doc, schema, /*strict_mode=*/true).has_value())
          << "validator rejected pattern=" << tc.pattern << " value=" << ok_val;
      auto m = GrammarMatcher::Create(*compiled);
      ASSERT_TRUE(m.has_value());
      EXPECT_TRUE(m->AcceptString(doc))
          << "matcher rejected pattern=" << tc.pattern << " value=" << ok_val;
      EXPECT_TRUE(m->AcceptToken(0))
          << "matcher EOS rejected pattern=" << tc.pattern << " value=" << ok_val;
      EXPECT_TRUE(m->IsTerminated());
    }
    for (const auto& bad_val : tc.reject) {
      const std::string doc = R"({"s":")" + bad_val + R"("})";
      EXPECT_FALSE(ValidateJsonValueAgainstSchema(doc, schema, /*strict_mode=*/true).has_value())
          << "validator accepted pattern=" << tc.pattern << " value=" << bad_val;
      auto m = GrammarMatcher::Create(*compiled);
      ASSERT_TRUE(m.has_value());
      EXPECT_FALSE(m->AcceptString(doc) && m->IsCompleted())
          << "matcher accepted pattern=" << tc.pattern << " value=" << bad_val;
    }
  }

  // Unsupported internal anchor placements must be rejected at admission.
  for (const std::string& bad_pat : {"a^b", "a$b", "(^a|b$)", R"(\\\\^foo)"}) {
    const std::string schema = R"({"type":"string","pattern":")" + bad_pat + R"("})";
    auto res = ValidateJsonSchema(schema);
    ASSERT_FALSE(res.has_value()) << "should reject internal anchor pattern: " << bad_pat;
    EXPECT_EQ(res.error().code, ErrorCode::kUnsupportedSchema) << bad_pat;
  }

  // Character classes containing ^, $, | must not be misread as anchors/alternation,
  // and a property literally named "pattern" must not be rewritten as a regex.
  {
    const std::string schema = R"({
      "type": "object",
      "properties": {
        "pattern": {"type": "string", "pattern": "^ok"},
        "cls": {"type": "string", "pattern": "[^a-z][a$b][a|b]"}
      },
      "required": ["pattern", "cls"],
      "additionalProperties": false
    })";
    ASSERT_TRUE(ValidateJsonSchema(schema).has_value());
    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json = schema;
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << compiled.error().message;
    const std::string ok_doc = R"({"cls":"x1$ay","pattern":"okay"})";
    EXPECT_TRUE(ValidateJsonValueAgainstSchema(ok_doc, schema, /*strict_mode=*/true).has_value());
    auto m = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(m.has_value());
    EXPECT_TRUE(m->AcceptString(ok_doc));
    EXPECT_TRUE(m->AcceptToken(0));
    EXPECT_TRUE(m->IsTerminated());
    EXPECT_FALSE(
        ValidateJsonValueAgainstSchema(R"({"pattern":"nope","cls":"x1$ay"})", schema, true)
            .has_value());
  }
}

TEST(GrammarSchemaValidatorTest, OneOfInvalidBranchReportsInvalidSchemaBeforeDisjointness) {
  for (const std::string_view invalid_one_of : {
           std::string_view(R"({"oneOf":[{"$ref":"#/$defs/missing"},{"type":"string"}]})"),
           std::string_view(R"({"oneOf":[{"enum":[]},{"type":"string"}]})"),
       }) {
    auto res = ValidateJsonSchema(invalid_one_of);
    ASSERT_FALSE(res.has_value()) << invalid_one_of;
    EXPECT_EQ(res.error().code, ErrorCode::kInvalidSchema) << invalid_one_of;
  }

  // Subtle overlapping oneOf cases must be rejected as unsupported.
  for (const std::string_view overlapping : {
           std::string_view(R"({"oneOf":[{"enum":[1]},{"const":1.0}]})"),
           std::string_view(R"({"oneOf":[{"type":["string","integer"]},{"type":"number"}]})"),
           std::string_view(
               R"({"oneOf":[{"type":"object","required":["k"],"properties":{"k":{"const":"a"}}},{"properties":{"k":{"const":"b"}},"required":["k"]}]})"),
       }) {
    auto res = ValidateJsonSchema(overlapping);
    ASSERT_FALSE(res.has_value()) << overlapping;
    EXPECT_EQ(res.error().code, ErrorCode::kUnsupportedSchema) << overlapping;
  }
}

TEST(GrammarSchemaValidatorTest, MultipleOfFloatSpelledIntegerUsesExactIntegerArithmetic) {
  const std::string schema_float_div = R"({"type":"integer","multipleOf":2.0})";
  const std::string schema_int_div = R"({"type":"integer","multipleOf":2})";
  const std::string schema_div3 = R"({"type":"integer","multipleOf":3})";

  ASSERT_TRUE(ValidateJsonSchema(schema_float_div).has_value());
  ASSERT_TRUE(ValidateJsonSchema(schema_int_div).has_value());
  ASSERT_TRUE(ValidateJsonSchema(schema_div3).has_value());

  for (const std::string& schema : {schema_float_div, schema_int_div}) {
    EXPECT_FALSE(ValidateJsonValueAgainstSchema("1797093491", schema).has_value()) << schema;
    EXPECT_TRUE(ValidateJsonValueAgainstSchema("1797093492", schema).has_value()) << schema;
    EXPECT_FALSE(ValidateJsonValueAgainstSchema("-1797093491", schema).has_value()) << schema;
    EXPECT_TRUE(ValidateJsonValueAgainstSchema("-1797093492", schema).has_value()) << schema;
    EXPECT_FALSE(ValidateJsonValueAgainstSchema("9007199254740993", schema).has_value()) << schema;
    EXPECT_TRUE(ValidateJsonValueAgainstSchema("9007199254740992", schema).has_value()) << schema;
    EXPECT_TRUE(ValidateJsonValueAgainstSchema("-9223372036854775808", schema).has_value())
        << schema;
  }
  EXPECT_FALSE(ValidateJsonValueAgainstSchema("-9223372036854775808", schema_div3).has_value());
}

namespace {

bool AcceptJsonTokenByTokenWithEos(const VocabularyAdapter& vocab,
                                   const CompiledGrammarHandle& compiled,
                                   std::string_view json_text) {
  auto matcher = GrammarMatcher::Create(compiled);
  if (!matcher) return false;
  BitmaskBuffer bitmask(vocab.vocab_size());
  for (std::size_t i = 0; i < json_text.size(); ++i) {
    const std::int32_t tok = FindToken(vocab, json_text.substr(i, 1));
    if (tok < 0) return false;
    const bool needs_mask = matcher->FillNextTokenBitmask(bitmask);
    if (needs_mask && !bitmask.IsTokenAllowed(tok)) {
      return false;
    }
    if (!matcher->AcceptToken(tok)) return false;
  }
  const std::int32_t eos_id = vocab.stop_token_ids().front();
  const bool needs_mask = matcher->FillNextTokenBitmask(bitmask);
  if (needs_mask && !bitmask.IsTokenAllowed(eos_id)) {
    return false;
  }
  return matcher->AcceptToken(eos_id) && matcher->IsTerminated();
}

}  // namespace

TEST(GrammarEngineTest, BoundedStringForbidsRawControlBytesAndAllowsValidJsonEscapes) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  const std::string schema = R"({"type":"string","minLength":1,"maxLength":32})";
  ASSERT_TRUE(ValidateJsonSchema(schema).has_value());

  GrammarSpec spec;
  spec.kind = GrammarKind::kJsonSchema;
  spec.schema_json = schema;
  auto compiled = compiler.Compile(vocab, spec);
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

  // Inside the opening quote, raw control-byte tokens (0x09 tab, 0x0a newline,
  // and 0x01 control prefix) must be masked out.
  {
    auto matcher = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(matcher.has_value());
    const std::int32_t quote_tok = FindToken(vocab, "\"");
    const std::int32_t tab_tok = FindToken(vocab, "\t");
    const std::int32_t nl_tok = FindToken(vocab, "\n");
    const std::int32_t ctrl_tok = FindToken(vocab, "\x01INVALID");
    const std::int32_t backslash_tok = FindToken(vocab, "\\");
    ASSERT_GE(quote_tok, 0);
    ASSERT_GE(tab_tok, 0);
    ASSERT_GE(nl_tok, 0);
    ASSERT_GE(ctrl_tok, 0);
    ASSERT_GE(backslash_tok, 0);

    ASSERT_TRUE(matcher->AcceptToken(quote_tok));
    BitmaskBuffer bitmask(vocab.vocab_size());
    ASSERT_TRUE(matcher->FillNextTokenBitmask(bitmask));
    EXPECT_FALSE(bitmask.IsTokenAllowed(tab_tok));
    EXPECT_FALSE(bitmask.IsTokenAllowed(nl_tok));
    EXPECT_FALSE(bitmask.IsTokenAllowed(ctrl_tok));
    EXPECT_TRUE(bitmask.IsTokenAllowed(backslash_tok));
  }

  // Raw control bytes must also be rejected by AcceptString.
  for (const std::string& invalid_json : {
           std::string("\"foo\tbar\""),
           std::string("\"foo\nbar\""),
           std::string("\"foo\x01" "bar\""),
           std::string("\"\""),
           std::string("\"") + std::string(33, 'a') + "\"",
           std::string("\"") + std::string(32, 'a') + R"(\t")",
       }) {
    auto matcher = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(matcher.has_value());
    EXPECT_FALSE(matcher->AcceptString(invalid_json) && matcher->IsCompleted())
        << "should reject invalid/out-of-bounds string: " << invalid_json;
  }

  // Valid escaped forms (and boundary lengths with escapes) must pass token
  // masking + EOS acceptance.
  for (const std::string& valid_json : {
           std::string(R"("foo\tbar")"),
           std::string(R"("foo\nbar")"),
           std::string(R"("foo\"bar")"),
           std::string(R"("foo\\bar")"),
           std::string(R"("foo\u0001bar")"),
           std::string("\"") + std::string(31, 'a') + R"(\t")",
       }) {
    EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, valid_json))
        << "should accept valid escaped bounded string: " << valid_json;
    EXPECT_TRUE(ValidateJsonValueAgainstSchema(valid_json, schema, /*strict_mode=*/true).has_value())
        << "semantic validator rejected: " << valid_json;
  }
}

TEST(GrammarEngineTest, RequiredPropertiesMissingFromPropertiesAreEnforcedOrRejected) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  // Unsatisfiable: required name absent from properties with additionalProperties: false.
  for (const std::string_view unsat_schema : {
           std::string_view(R"({"type":"object","required":["status"],"additionalProperties":false})"),
           std::string_view(
               R"({"type":"object","properties":{"s":{"type":"string"}},"required":["s","status"],"additionalProperties":false})"),
       }) {
    auto res = ValidateJsonSchema(unsat_schema);
    ASSERT_FALSE(res.has_value()) << unsat_schema;
    EXPECT_EQ(res.error().code, ErrorCode::kInvalidSchema) << unsat_schema;
  }

  struct Case {
    std::string schema;
    bool strict_mode;
    std::vector<std::string> accept;
    std::vector<std::string> reject;
  };
  const std::vector<Case> cases = {
      // Absent properties + additionalProperties: true
      {
          .schema = R"({"type":"object","required":["status"],"additionalProperties":true})",
          .strict_mode = true,
          .accept = {R"({"status":"ok"})", R"({"status":1,"extra":true})"},
          .reject = {R"({})", R"({"extra":1})"},
      },
      // Absent properties + omitted additionalProperties (strict_mode=true)
      {
          .schema = R"({"type":"object","required":["status"]})",
          .strict_mode = true,
          .accept = {R"({"status":"ok"})", R"({"status":42})"},
          .reject = {R"({})", R"({"status":"ok","extra":1})"},
      },
      // Absent properties + omitted additionalProperties (strict_mode=false)
      {
          .schema = R"({"type":"object","required":["status"]})",
          .strict_mode = false,
          .accept = {R"({"status":"ok"})", R"({"status":"ok","extra":1})"},
          .reject = {R"({})"},
      },
      // Absent properties + additionalProperties schema object
      {
          .schema =
              R"({"type":"object","required":["status"],"additionalProperties":{"type":"integer"}})",
          .strict_mode = true,
          .accept = {R"({"status":200})", R"({"status":200,"extra":1})"},
          .reject = {R"({})", R"({"status":"ok"})", R"({"status":200,"extra":"bad"})"},
      },
      // Nonempty properties + additionalProperties: true
      {
          .schema =
              R"({"type":"object","properties":{"s":{"type":"string"}},"required":["s","status"],"additionalProperties":true})",
          .strict_mode = true,
          .accept = {R"({"s":"hi","status":"ok"})", R"({"s":"hi","status":1,"x":true})"},
          .reject = {R"({})", R"({"s":"hi"})", R"({"status":"ok"})"},
      },
      // Nonempty properties + omitted additionalProperties (strict_mode=true)
      {
          .schema =
              R"({"type":"object","properties":{"s":{"type":"string"}},"required":["s","status"]})",
          .strict_mode = true,
          .accept = {R"({"s":"hi","status":"ok"})"},
          .reject = {R"({"s":"hi"})", R"({"s":"hi","status":"ok","x":1})"},
      },
      // Nonempty properties + additionalProperties schema object
      {
          .schema =
              R"({"type":"object","properties":{"s":{"type":"string"}},"required":["s","status"],"additionalProperties":{"type":"integer"}})",
          .strict_mode = true,
          .accept = {R"({"s":"hi","status":200})", R"({"s":"hi","status":200,"x":3})"},
          .reject = {R"({"s":"hi"})", R"({"s":"hi","status":"ok"})",
                     R"({"s":"hi","status":200,"x":"bad"})"},
      },
  };

  for (const auto& tc : cases) {
    ASSERT_TRUE(ValidateJsonSchema(tc.schema).has_value()) << tc.schema;
    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.schema_json = tc.schema;
    spec.strict_mode = tc.strict_mode;
    auto compiled = compiler.Compile(vocab, spec);
    ASSERT_TRUE(compiled.has_value()) << tc.schema << ": " << compiled.error().message;

    for (const auto& ok_doc : tc.accept) {
      EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, ok_doc))
          << "grammar rejected valid doc=" << ok_doc << " for schema=" << tc.schema;
      EXPECT_TRUE(ValidateJsonValueAgainstSchema(ok_doc, tc.schema, tc.strict_mode).has_value())
          << "validator rejected valid doc=" << ok_doc << " for schema=" << tc.schema;
    }
    for (const auto& bad_doc : tc.reject) {
      EXPECT_FALSE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, bad_doc))
          << "grammar accepted invalid doc=" << bad_doc << " for schema=" << tc.schema;
      EXPECT_FALSE(ValidateJsonValueAgainstSchema(bad_doc, tc.schema, tc.strict_mode).has_value())
          << "validator accepted invalid doc=" << bad_doc << " for schema=" << tc.schema;
    }
  }
}

TEST(GrammarEngineTest, PatternAllowsValidJsonEscapedStringsInBothMaskAndValidator) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  const std::string schema = R"({"type":"string","pattern":"^SELECT "})";
  ASSERT_TRUE(ValidateJsonSchema(schema).has_value());

  GrammarSpec spec;
  spec.kind = GrammarKind::kJsonSchema;
  spec.schema_json = schema;
  auto compiled = compiler.Compile(vocab, spec);
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;

  for (const std::string& ok_json : {
           std::string(R"("SELECT * FROM users")"),
           std::string(R"("SELECT *\nFROM users")"),
           std::string(R"("SELECT \"city\" FROM areas")"),
           std::string(R"("SELECT *\tFROM users")"),
           std::string(R"("SELECT \\x FROM users")"),
       }) {
    EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, ok_json))
        << "grammar rejected valid escaped pattern string: " << ok_json;
    EXPECT_TRUE(ValidateJsonValueAgainstSchema(ok_json, schema, /*strict_mode=*/true).has_value())
        << "validator rejected valid escaped pattern string: " << ok_json;
  }

  for (const std::string& bad_json : {
           std::string(R"("DROP TABLE users")"),
           std::string(R"(" SELECT * FROM users")"),
       }) {
    EXPECT_FALSE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, bad_json))
        << "grammar accepted non-matching string: " << bad_json;
    EXPECT_FALSE(ValidateJsonValueAgainstSchema(bad_json, schema, /*strict_mode=*/true).has_value())
        << "validator accepted non-matching string: " << bad_json;
  }

  // Raw unescaped control bytes after "SELECT " must still be rejected by the mask.
  {
    auto matcher = GrammarMatcher::Create(*compiled);
    ASSERT_TRUE(matcher.has_value());
    ASSERT_TRUE(matcher->AcceptString("\"SELECT *"));
    BitmaskBuffer bitmask(vocab.vocab_size());
    ASSERT_TRUE(matcher->FillNextTokenBitmask(bitmask));
    EXPECT_FALSE(bitmask.IsTokenAllowed(FindToken(vocab, "\t")));
    EXPECT_FALSE(bitmask.IsTokenAllowed(FindToken(vocab, "\n")));
    EXPECT_FALSE(bitmask.IsTokenAllowed(FindToken(vocab, "\x01INVALID")));
    EXPECT_TRUE(bitmask.IsTokenAllowed(FindToken(vocab, "\\")));
  }
}

TEST(GrammarEngineTest, LargeRegexRepetitionsPropagateJsonStringEscaping) {
  auto vocab = MakeTestVocabulary();
  GrammarCompiler compiler;

  // Test across the 128/129 large-repeat subrule boundary ({1,128}, {1,129}, {1,255})
  // for both kJsonSchema and kStrictToolArguments.
  for (const int upper : {128, 129, 255}) {
    const std::string no_newline_schema =
        R"({"type":"object","properties":{"code":{"type":"string","pattern":"^[^\\n\\r]{1,)" +
        std::to_string(upper) +
        R"(}$"}},"required":["code"],"additionalProperties":false})";
    ASSERT_TRUE(ValidateJsonSchema(no_newline_schema).has_value()) << no_newline_schema;

    for (const GrammarKind kind : {GrammarKind::kJsonSchema, GrammarKind::kStrictToolArguments}) {
      GrammarSpec spec;
      spec.kind = kind;
      spec.schema_json = no_newline_schema;
      auto compiled = compiler.Compile(vocab, spec);
      ASSERT_TRUE(compiled.has_value()) << no_newline_schema << ": " << compiled.error().message;

      // Valid escaped quotes inside the repeated character class must be accepted.
      const std::string ok_doc = R"({"code":"foo \"bar\" baz"})";
      EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, ok_doc))
          << "upper=" << upper << " rejected valid doc: " << ok_doc;
      EXPECT_TRUE(
          ValidateJsonValueAgainstSchema(ok_doc, no_newline_schema, /*strict_mode=*/true)
              .has_value())
          << "upper=" << upper << " validator rejected valid doc: " << ok_doc;

      // Escaped newline, raw newline, and raw quote breaking out to extra property must be
      // rejected in both grammar mask and strict validator.
      const std::vector<std::string> bad_docs = {
          R"({"code":"foo\nbar"})",
          std::string("{\"code\":\"foo\nbar\"}"),
          R"({"code":"hi","extra":"yes"})",
      };
      for (const auto& bad_doc : bad_docs) {
        EXPECT_FALSE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, bad_doc))
            << "upper=" << upper << " grammar accepted invalid doc: " << bad_doc;
        EXPECT_FALSE(
            ValidateJsonValueAgainstSchema(bad_doc, no_newline_schema, /*strict_mode=*/true)
                .has_value())
            << "upper=" << upper << " validator accepted invalid doc: " << bad_doc;
      }
    }

    const std::string dot_schema =
        R"({"type":"object","properties":{"code":{"type":"string","pattern":"^.{1,)" +
        std::to_string(upper) +
        R"(}$"}},"required":["code"],"additionalProperties":false})";
    ASSERT_TRUE(ValidateJsonSchema(dot_schema).has_value()) << dot_schema;

    for (const GrammarKind kind : {GrammarKind::kJsonSchema, GrammarKind::kStrictToolArguments}) {
      GrammarSpec spec;
      spec.kind = kind;
      spec.schema_json = dot_schema;
      auto compiled = compiler.Compile(vocab, spec);
      ASSERT_TRUE(compiled.has_value()) << dot_schema << ": " << compiled.error().message;

      for (const std::string& ok_doc : {
               std::string(R"({"code":"foo\"bar"})"),
               std::string(R"({"code":"foo\tbar"})"),
           }) {
        EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, ok_doc))
            << "upper=" << upper << " grammar rejected valid doc: " << ok_doc;
        EXPECT_TRUE(
            ValidateJsonValueAgainstSchema(ok_doc, dot_schema, /*strict_mode=*/true).has_value())
            << "upper=" << upper << " validator rejected valid doc: " << ok_doc;
      }

      // Malformed unescaped quote and raw tab (0x09) must be rejected in both grammar and
      // strict validator.
      for (const std::string& bad_doc : {
               std::string(R"({"code":"foo"bar"})"),
               std::string("{\"code\":\"foo\tbar\"}"),
           }) {
        EXPECT_FALSE(AcceptJsonTokenByTokenWithEos(vocab, *compiled, bad_doc))
            << "upper=" << upper << " grammar accepted invalid doc: " << bad_doc;
        EXPECT_FALSE(
            ValidateJsonValueAgainstSchema(bad_doc, dot_schema, /*strict_mode=*/true).has_value())
            << "upper=" << upper << " validator accepted invalid doc: " << bad_doc;
      }
    }
  }
}

TEST(GrammarEngineTest, BoundedStringCountsSurrogatePairsAsOneCharAndRejectsLoneSurrogates) {
  RawVocabularySpec raw;
  raw.encoding = VocabEncoding::kRaw;
  raw.tokens.push_back("<eos>");  // id 0
  for (int c = 32; c <= 126; ++c) {
    raw.tokens.emplace_back(1, static_cast<char>(c));
  }
  raw.tokens.push_back("\xF0\x9F\x98\x80");  // U+1F600 😀
  raw.stop_token_ids = {0};
  auto vocab_res = VocabularyAdapter::FromRaw(raw);
  ASSERT_TRUE(vocab_res.has_value()) << vocab_res.error().message;
  const auto& vocab = *vocab_res;

  auto accept_tokens_with_eos = [&](const CompiledGrammarHandle& compiled,
                                    const std::vector<std::string_view>& pieces) {
    auto matcher = GrammarMatcher::Create(compiled);
    if (!matcher) return false;
    BitmaskBuffer bitmask(vocab.vocab_size());
    for (const std::string_view piece : pieces) {
      const std::int32_t tok = FindToken(vocab, piece);
      if (tok < 0) return false;
      const bool needs_mask = matcher->FillNextTokenBitmask(bitmask);
      if (needs_mask && !bitmask.IsTokenAllowed(tok)) return false;
      if (!matcher->AcceptToken(tok)) return false;
    }
    const std::int32_t eos_id = vocab.stop_token_ids().front();
    const bool needs_mask = matcher->FillNextTokenBitmask(bitmask);
    if (needs_mask && !bitmask.IsTokenAllowed(eos_id)) return false;
    return matcher->AcceptToken(eos_id) && matcher->IsTerminated();
  };

  auto make_schema = [](int min_len, int max_len) {
    return R"({"type":"object","properties":{"s":{"type":"string","minLength":)" +
           std::to_string(min_len) + R"(,"maxLength":)" + std::to_string(max_len) +
           R"(}},"required":["s"],"additionalProperties":false})";
  };

  GrammarCompiler compiler;
  const std::string schema_1_1 = make_schema(1, 1);
  const std::string schema_2_2 = make_schema(2, 2);
  const std::string schema_1_2 = make_schema(1, 2);

  auto compile_strict = [&](const std::string& schema) {
    GrammarSpec spec;
    spec.kind = GrammarKind::kStrictToolArguments;
    spec.schema_json = schema;
    auto compiled = compiler.Compile(vocab, spec);
    EXPECT_TRUE(compiled.has_value()) << (compiled ? "" : compiled.error().message);
    return std::move(*compiled);
  };

  const auto compiled_1_1 = compile_strict(schema_1_1);
  const auto compiled_2_2 = compile_strict(schema_2_2);
  const auto compiled_1_2 = compile_strict(schema_1_2);

  // Surrogate pair "\uD83D\uDE00" (😀) counts as 1 decoded character: accepted for [1,1],
  // rejected for [2,2].
  for (const std::string& pair_doc : {
           std::string(R"({"s":"\uD83D\uDE00"})"),
           std::string(R"({"s":"\ud83d\ude00"})"),
       }) {
    EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, compiled_1_1, pair_doc)) << pair_doc;
    EXPECT_TRUE(
        ValidateJsonValueAgainstSchema(pair_doc, schema_1_1, /*strict_mode=*/true).has_value())
        << pair_doc;
    EXPECT_FALSE(AcceptJsonTokenByTokenWithEos(vocab, compiled_2_2, pair_doc)) << pair_doc;
    EXPECT_FALSE(
        ValidateJsonValueAgainstSchema(pair_doc, schema_2_2, /*strict_mode=*/true).has_value())
        << pair_doc;
  }

  // Raw UTF-8 "😀" counts as 1 decoded character: accepted for [1,1], rejected for [2,2].
  const std::vector<std::string_view> emoji_tokens = {
      "{", "\"", "s", "\"", ":", "\"", "\xF0\x9F\x98\x80", "\"", "}"};
  const std::string emoji_doc = "{\"s\":\"\xF0\x9F\x98\x80\"}";
  EXPECT_TRUE(accept_tokens_with_eos(compiled_1_1, emoji_tokens));
  EXPECT_TRUE(
      ValidateJsonValueAgainstSchema(emoji_doc, schema_1_1, /*strict_mode=*/true).has_value());
  EXPECT_FALSE(accept_tokens_with_eos(compiled_2_2, emoji_tokens));
  EXPECT_FALSE(
      ValidateJsonValueAgainstSchema(emoji_doc, schema_2_2, /*strict_mode=*/true).has_value());

  // Isolated high surrogate "\uD83D" and isolated low surrogate "\uDE00" must be rejected for
  // both [1,1] and [1,2].
  for (const std::string& lone_doc : {
           std::string(R"({"s":"\uD83D"})"),
           std::string(R"({"s":"\uDE00"})"),
           std::string(R"({"s":"\ud83d"})"),
           std::string(R"({"s":"\ude00"})"),
       }) {
    EXPECT_FALSE(AcceptJsonTokenByTokenWithEos(vocab, compiled_1_1, lone_doc)) << lone_doc;
    EXPECT_FALSE(
        ValidateJsonValueAgainstSchema(lone_doc, schema_1_1, /*strict_mode=*/true).has_value())
        << lone_doc;
    EXPECT_FALSE(AcceptJsonTokenByTokenWithEos(vocab, compiled_1_2, lone_doc)) << lone_doc;
    EXPECT_FALSE(
        ValidateJsonValueAgainstSchema(lone_doc, schema_1_2, /*strict_mode=*/true).has_value())
        << lone_doc;
  }

  // Normal BMP escapes "\u0041" ('A'), boundary BMP "\uD7FF", "\uE000" count as 1 character,
  // and surrogate pair + BMP escape counts as 2 characters.
  for (const std::string& bmp_doc : {
           std::string(R"({"s":"\u0041"})"),
           std::string(R"({"s":"\uD7FF"})"),
           std::string(R"({"s":"\uE000"})"),
       }) {
    EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, compiled_1_1, bmp_doc)) << bmp_doc;
    EXPECT_TRUE(
        ValidateJsonValueAgainstSchema(bmp_doc, schema_1_1, /*strict_mode=*/true).has_value())
        << bmp_doc;
  }
  const std::string two_char_doc = R"({"s":"\uD83D\uDE00\u0041"})";
  EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, compiled_2_2, two_char_doc));
  EXPECT_TRUE(
      ValidateJsonValueAgainstSchema(two_char_doc, schema_2_2, /*strict_mode=*/true).has_value());

  // Unbounded strings (plain {"type":"string"} and {"type":"string","minLength":0}) use
  // kBasicEscape and must likewise reject isolated surrogates and accept valid surrogate pairs
  // and non-surrogate BMP escapes.
  for (const std::string& unbounded_schema : {
           std::string(
               R"({"type":"object","properties":{"s":{"type":"string"}},"required":["s"],"additionalProperties":false})"),
           std::string(
               R"({"type":"object","properties":{"s":{"type":"string","minLength":0}},"required":["s"],"additionalProperties":false})"),
       }) {
    const auto compiled_unbounded = compile_strict(unbounded_schema);
    for (const std::string& lone_doc : {
             std::string(R"({"s":"\uD83D"})"),
             std::string(R"({"s":"\uDE00"})"),
             std::string(R"({"s":"\ud83d"})"),
             std::string(R"({"s":"\ude00"})"),
         }) {
      EXPECT_FALSE(AcceptJsonTokenByTokenWithEos(vocab, compiled_unbounded, lone_doc))
          << unbounded_schema << " " << lone_doc;
      EXPECT_FALSE(ValidateJsonValueAgainstSchema(lone_doc, unbounded_schema, /*strict_mode=*/true)
                       .has_value())
          << unbounded_schema << " " << lone_doc;
    }
    for (const std::string& valid_doc : {
             std::string(R"({"s":"\uD83D\uDE00"})"),
             std::string(R"({"s":"\ud83d\ude00"})"),
             std::string(R"({"s":"\u0041"})"),
             std::string(R"({"s":"\uD7FF"})"),
             std::string(R"({"s":"\uE000"})"),
         }) {
      EXPECT_TRUE(AcceptJsonTokenByTokenWithEos(vocab, compiled_unbounded, valid_doc))
          << unbounded_schema << " " << valid_doc;
      EXPECT_TRUE(ValidateJsonValueAgainstSchema(valid_doc, unbounded_schema, /*strict_mode=*/true)
                      .has_value())
          << unbounded_schema << " " << valid_doc;
    }
  }
}

}  // namespace
}  // namespace llmp::grammar
