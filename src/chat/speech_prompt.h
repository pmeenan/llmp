// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3-TTS's talker prompt from text (slice P6a-2e; written from qwen-tts
// 0.1.1's Qwen3TTSForConditionalGeneration.generate, streaming mode, a
// CustomVoice speaker or none, no reference audio): the side IDs of every
// prompt row the talker's embedding.sum sums (docs/engine-components.md,
// "Speech talkers"), the row's codebook-0 history token, and the text IDs
// the generation loop adds one a frame.
//
// A row's IDs are [code 0, codes 1..groups-1, text] (a negative ID adds
// nothing). Upstream's rows, in order:
//   - an instruction's tokens (`<|im_start|>user\n{instruct}<|im_end|>\n`),
//     text alone;
//   - the role, `<|im_start|>assistant\n`, text alone;
//   - the codec's control codes, each with tts_pad (the last with
//     tts_bos): think, think_bos, the language, think_eos (no language:
//     nothink, think_bos, think_eos), the speaker (when given), pad;
//   - codec_bos with the text's first token;
// and the text's other tokens, then tts_eos, are the trailing text: frame
// f's next talker row adds trailing[f], or tts_pad once it is spent.

#ifndef LLMP_CHAT_SPEECH_PROMPT_H_
#define LLMP_CHAT_SPEECH_PROMPT_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::chat {

// The control IDs a Qwen3-TTS checkpoint's config.json states (its
// talker_config and the text table's tts_* and role tokens), each checked
// against the table it indexes.
struct Qwen3TtsControls {
  std::uint32_t groups = 0;      // codebooks a frame (num_code_groups)
  std::uint32_t codec_rows = 0;  // the codec table's rows (talker vocab_size)
  std::uint32_t text_rows = 0;   // the text table's rows (text_vocab_size)
  std::int32_t codec_pad = 0, codec_bos = 0, codec_eos = 0, codec_think = 0, codec_nothink = 0,
               codec_think_bos = 0, codec_think_eos = 0;
  std::int32_t tts_pad = 0, tts_bos = 0, tts_eos = 0;
  std::int32_t im_start = 0, im_end = 0, assistant = 0;
  struct Named {
    std::string name;  // lowercase, as the config keys it
    std::int32_t code = 0;
    // A speaker's dialect: its language's code, or -1 (spk_is_dialect false).
    std::int32_t dialect = -1;
  };
  // An instruction is taken (upstream's generate drops it for the 0.6B
  // checkpoints, tts_model_size "0b6": refused here, never ignored).
  bool instruct = true;
  // tts_model_type: "custom_voice", "base", or "voice_design".
  std::string model_type = "custom_voice";
  // Request languages: "auto" and the config's, but its dialects (which a
  // dialect speaker selects, as upstream's _validate_languages allows).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<Named> languages = {};  // sorted by name
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<Named> speakers = {};  // sorted by name
};
// From a checkpoint's config.json (which the talker artifact keeps); refused when a
// key is absent, of another type, or its ID outside its table.
std::expected<Qwen3TtsControls, std::string> ReadQwen3TtsControls(std::string_view config_json);

struct SpeechPromptRequest {
  // The tokens of `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>
  // assistant\n` (upstream's _build_assistant_text), at least one text
  // token: its first three are the role, its last five the closing turn.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::int32_t> assistant = {};
  // Of `<|im_start|>user\n{instruct}<|im_end|>\n`, or none.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::int32_t> instruct = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view speaker = {};       // a CustomVoice speaker, or empty
  std::string_view language = "auto";  // a config language, or "auto"
  // Reserve a speaker-embedding slot row (code -1, text tts_pad) where the
  // cloned speaker embedding is added via PromptMedia (P6a-Base).
  bool cloned_speaker = false;
};
struct SpeechPrompt {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::int32_t> side = {};  // [rows, groups + 1], each row's together
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::int32_t> tokens = {};  // [rows]: each row's codebook-0 history token
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::int32_t> trailing = {};  // the frames' text IDs, tts_eos last
  // Row index of the cloned speaker slot (when request.cloned_speaker is true).
  std::optional<std::uint32_t> speaker_row = std::nullopt;
};
std::expected<SpeechPrompt, std::string> BuildQwen3TtsPrompt(const Qwen3TtsControls& controls,
                                                             const SpeechPromptRequest& request);

// Frame f's talker row after its codes (groups of them): the codes, then
// trailing[f], or tts_pad past the trailing text.
std::vector<std::int32_t> Qwen3TtsFrameRow(const Qwen3TtsControls& controls,
                                           std::span<const std::int32_t> codes,
                                           std::span<const std::int32_t> trailing,
                                           std::size_t frame);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_SPEECH_PROMPT_H_
