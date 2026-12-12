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
      "name": { "type": "string", "minLength": 1, "maxLength": 64, "pattern": "^[A-Za-z ]+$" },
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
      "meta": {"$ref": "#/$defs/Meta"},
      "name": {"maxLength": 64, "minLength": 1, "pattern": "^[A-Za-z ]+$", "type": "string"},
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

  std::size_t one_entry_bytes = 0;
  {
    GrammarCompiler probe;
    auto c1 = probe.Compile(vocab, make_schema_spec(schema1));
    ASSERT_TRUE(c1.has_value()) << c1.error().message;
    one_entry_bytes = probe.Stats().bytes;
    ASSERT_GT(one_entry_bytes, 0U);
  }

  // Configure cache to hold ~1.5 entries so inserting a 2nd/3rd entry forces LRU eviction.
  CompilerConfig cfg;
  cfg.max_cache_bytes = one_entry_bytes + (one_entry_bytes / 2U) + 128U;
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
    cfg.max_cache_bytes = compiled->memory_bytes() + 512U;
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

}  // namespace
}  // namespace llmp::grammar
