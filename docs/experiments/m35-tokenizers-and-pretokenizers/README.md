<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 38: M3.5 GGUF Pre-Tokenizers, Kimi-K2 Han Property & Tiny-Aya Digit-Grouping Assertion (`m35-tokenizers-and-pretokenizers`)

## Protocol & Provenance
- **Prospective Protocol Hash (SHA-256):** `122ea82efe7cd371c25299055a5f5e1b10ffc76607d13d6f54ad09b4cba2913c`
- **Governing Plan & Sources:**
  - `docs/plan.md` lines 2228–2235 & `docs/m35-families.md` lines 244–253: M3.5 tokenizer and pre-tokenizer additions transcribed from `llama.cpp` v0.6.0 (`d81235049384534c167caea52b85a694f6103d14`, `src/llama-vocab.cpp` and `src/unicode.cpp`).

## Design & Implementation

1. **Regex VM Extensions (`src/tokenizer/regex.h`, `src/tokenizer/regex.cc`):**
   - **Unicode Han Script Property (`\p{Han}` / `\P{Han}`):**
     - Implemented `IsHan(cp)` matching the 9 CJK Unified and Compatibility Ideograph ranges from `llama.cpp` `unicode_cpt_is_han`:
       `[0x3400, 0x4DBF]`, `[0x4E00, 0x9FFF]`, `[0xF900, 0xFAFF]`, `[0x20000, 0x2A6DF]`, `[0x2A700, 0x2B73F]`, `[0x2B740, 0x2B81F]`, `[0x2B820, 0x2CEAF]`, `[0x2CEB0, 0x2EBEF]`, `[0x2F800, 0x2FA1F]`.
     - Supports `\p{Han}` and `\P{Han}` in both GGUF dialect (such as `kKIMI_K2` lookahead intersections) and HuggingFace dialect (such as `[\p{L}&&[^\p{Han}]]`).
   - **ASCII Digit Escapes (`\d` / `\D`):**
     - Emits `Term{U'0', U'9', 0, false, false, c == U'D'}`.
     - Updated bracketed range validation to refuse multi-codepoint, inverted, or property terms as range endpoints (`term->first != term->last || term->inverse || term->han`).
     - Updated non-bracketed atom classification to treat `\d` and `\D` as 1-term character classes (`ClassOp::kTerms`) rather than literal character atoms.
   - **Non-Recursive Digit-Grouping Assertion (`(?=(?:\d{3})*\b)`):**
     - Recognized at parse time as position predicate `Kind::kDigitGroupBoundary` and emitted as bytecode instruction `Op::kDigitGroupBoundary`.
     - Evaluated in `Match`: scans contiguous ASCII digits forward from `pos` to index `p`, charging `budget.Pay()` per code point and invoking `end_read()`. Evaluates `((p - pos) % 3 == 0) && (before_word != after_word)` with `IsWordChar(cp)` (covering ASCII `[A-Za-z0-9_]` and Unicode categories `Lu..No, Pc`).

2. **GGUF Pre-Tokenizer Presets (`src/tokenizer/presets.cc`):**
   - Added expression arrays from `llama.cpp` v0.6.0:
     - `kBAILINGMOE`: for Ling-3.0-flash / Llada-MoE.
     - `kSEED_CODER`: for Seed-Coder.
     - `kLAGUNA`: multi-stage newline splitting and contractions for Laguna-S-2.1.
     - `kUFAKZEKA`: multi-stage numbers, CJK ranges, and punctuation for Ufakzeka.
     - `kKIMI_K2`: Han script separation and GGUF class-lookahead intersection for Kimi-Linear-48B.
     - `kTINY_AYA`: right-aligned 3-digit grouping followed by `kGPT4O` for North-Mini-Code-1.0.
   - Registered 14 new preset names in `kPresets`:
     `"glm4"`, `"glm5"`, `"chatglm-bpe"`, `"bailingmoe"`, `"bailingmoe2"`, `"llada-moe"`, `"seed-coder"`, `"laguna"`, `"ufakzeka"`, `"kimi-k2"`, `"tiny_aya"`, `"cohere2moe"`, `"afmoe"`, `"grok-2"`.

## Verification & Test Results

1. **Unit Test Suite (`tests/unit/tokenizer_test.cc`):**
   - `Regex.HanScriptPropertyMatchesCjkIdeographsAndInverts`: verifies `\p{Han}` and `\P{Han}` in GGUF dialect, character class intersection `[\p{L}&&[^\p{Han}]]` in HF dialect, and ideograph ranges (`\u3400`, `\u4E00`, `\uF900`, `\U00020000`).
   - `Regex.DigitGroupingAssertionSplitsRightAlignedThreeDigitGroups`: verifies right-aligned 3-digit grouping on `"1234567"` (`{"1", "234", "567"}`), `"123456"` (`{"123", "456"}`), `"12345"` (`{"12", "345"}`), `"42"` (`{"42"}`), `"1"` (`{"1"}`), non-word-boundary digits in `"abc1234def"`, and standalone `\d+`/`\D+`.
   - `PreTokenizer.M35GgufPresetsResolveAndCompile`: verifies all 14 presets resolve via `ReadPreTokenizerPreset`, compile in `RegexDialect::kGguf`, and load via `ReadGgufTokenizer(SmallGguf(name))`.
   - `PreTokenize.M35PresetsSplitHanDigitGroupsAndStages`: verifies `Pieces(...)` across `"kimi-k2"`, `"tiny_aya"`, `"laguna"`, `"ufakzeka"`, `"bailingmoe"`, and `"seed-coder"`.

2. **Test Command Output:**
```
[==========] Running 147 tests from 17 test suites ran. (243 ms total)
[  PASSED  ] 147 tests.
boundary check: 767 files, 0 problem(s)
headers check: 0 problems
git diff --check: clean
```
