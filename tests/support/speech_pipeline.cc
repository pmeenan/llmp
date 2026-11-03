// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/speech_pipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/verify.h"
#include "kernels/reference/exec.h"

namespace llmp::model {

// ------------------------------------------------------------- breeze-tts-2

std::expected<BreezeTtsConfigInfo, std::string> InspectBreezeTtsConfig(std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) {
    return std::unexpected("Breeze config JSON parse error: " + doc.error().ToString());
  }
  auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("Breeze config root must be a JSON object");
  }

  BreezeTtsConfigInfo info;
  auto mt = root.find("model_type");
  if (!mt || !mt->is_string() || mt->string() != "breeze") {
    return std::unexpected("invalid or missing model_type for breeze config");
  }
  info.model_type = std::string(mt->string());

  if (auto v_codebooks = root.find("audio_num_codebooks"); v_codebooks && v_codebooks->int64()) {
    info.audio_num_codebooks = static_cast<std::uint32_t>(*v_codebooks->int64());
  } else {
    info.audio_num_codebooks = 16;
  }
  if (auto v_vocab = root.find("audio_vocab_size"); v_vocab && v_vocab->int64()) {
    info.audio_vocab_size = static_cast<std::uint32_t>(*v_vocab->int64());
  } else {
    info.audio_vocab_size = 2051;
  }
  if (auto v_tok = root.find("audio_token_id"); v_tok && v_tok->int64()) {
    info.audio_token_id = static_cast<std::uint32_t>(*v_tok->int64());
  } else {
    info.audio_token_id = 262144;
  }
  if (auto v_eos = root.find("audio_eos_token_id"); v_eos && v_eos->int64()) {
    info.audio_eos_token_id = static_cast<std::uint32_t>(*v_eos->int64());
  } else {
    info.audio_eos_token_id = 262145;
  }
  if (auto v_cb_eos = root.find("codebook_eos_token_id"); v_cb_eos && v_cb_eos->int64()) {
    info.codebook_eos_token_id = static_cast<std::uint32_t>(*v_cb_eos->int64());
  } else {
    info.codebook_eos_token_id = 0;
  }
  if (auto v_cb_pad = root.find("codebook_pad_token_id"); v_cb_pad && v_cb_pad->int64()) {
    info.codebook_pad_token_id = static_cast<std::uint32_t>(*v_cb_pad->int64());
  } else {
    info.codebook_pad_token_id = 2050;
  }

  // decoder layers and hidden size
  if (auto v_layers = root.find("num_hidden_layers"); v_layers && v_layers->int64()) {
    info.decoder_layers = static_cast<std::uint32_t>(*v_layers->int64());
  } else if (auto bb = root.find("backbone_config"); bb && bb->is_object()) {
    if (auto bb_layers = bb->find("num_hidden_layers"); bb_layers && bb_layers->int64()) {
      info.decoder_layers = static_cast<std::uint32_t>(*bb_layers->int64());
    }
  }
  if (auto v_hidden = root.find("hidden_size"); v_hidden && v_hidden->int64()) {
    info.decoder_hidden_size = static_cast<std::uint32_t>(*v_hidden->int64());
  } else if (auto bb = root.find("backbone_config"); bb && bb->is_object()) {
    if (auto bb_hidden = bb->find("hidden_size"); bb_hidden && bb_hidden->int64()) {
      info.decoder_hidden_size = static_cast<std::uint32_t>(*bb_hidden->int64());
    }
  }

  // text encoder config
  if (auto te = root.find("text_encoder_config"); te && te->is_object()) {
    if (auto te_layers = te->find("num_hidden_layers"); te_layers && te_layers->int64()) {
      info.text_encoder_layers = static_cast<std::uint32_t>(*te_layers->int64());
    }
  }

  // codec config
  if (auto cc = root.find("codec_config"); cc && cc->is_object()) {
    if (auto v_rate1 = cc->find("_frame_rate"); v_rate1 && v_rate1->float64()) {
      info.codec_frame_rate = *v_rate1->float64();
    } else if (auto v_rate2 = cc->find("frame_rate"); v_rate2 && v_rate2->float64()) {
      info.codec_frame_rate = *v_rate2->float64();
    } else {
      info.codec_frame_rate = 12.5;
    }
    if (auto v_samp1 = cc->find("sampling_rate"); v_samp1 && v_samp1->int64()) {
      info.codec_sample_rate = static_cast<std::uint32_t>(*v_samp1->int64());
    } else if (auto v_samp2 = cc->find("sample_rate"); v_samp2 && v_samp2->int64()) {
      info.codec_sample_rate = static_cast<std::uint32_t>(*v_samp2->int64());
    } else {
      info.codec_sample_rate = 24000;
    }
    if (auto v_cbs = cc->find("codebook_size"); v_cbs && v_cbs->int64()) {
      info.codec_codebook_size = static_cast<std::uint32_t>(*v_cbs->int64());
    }
    if (auto v_cbd = cc->find("codebook_dim"); v_cbd && v_cbd->int64()) {
      info.codec_codebook_dim = static_cast<std::uint32_t>(*v_cbd->int64());
    }
  } else {
    info.codec_frame_rate = 12.5;
    info.codec_sample_rate = 24000;
  }

  return info;
}

// ----------------------------------------------------------------- qwen3-tts

std::expected<Qwen3TtsConfigInfo, std::string> InspectQwen3TtsConfig(std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) {
    return std::unexpected("Qwen3-TTS config JSON parse error: " + doc.error().ToString());
  }
  auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("Qwen3-TTS config root must be a JSON object");
  }

  Qwen3TtsConfigInfo info;
  auto mt = root.find("model_type");
  if (!mt || !mt->is_string() || mt->string() != "qwen3_tts") {
    return std::unexpected("invalid or missing model_type for qwen3_tts config");
  }
  info.model_type = std::string(mt->string());

  if (auto v = root.find("tts_model_size"); v && v->is_string()) {
    info.tts_model_size = std::string(v->string());
  }
  if (auto v = root.find("tts_model_type"); v && v->is_string()) {
    info.tts_model_type = std::string(v->string());
  }
  if (auto v = root.find("tts_bos_token_id"); v && v->int64()) {
    info.tts_bos_token_id = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = root.find("tts_eos_token_id"); v && v->int64()) {
    info.tts_eos_token_id = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = root.find("tts_pad_token_id"); v && v->int64()) {
    info.tts_pad_token_id = static_cast<std::uint32_t>(*v->int64());
  }

  // speaker_encoder_config
  if (auto sec = root.find("speaker_encoder_config"); sec && sec->is_object()) {
    if (auto v = sec->find("enc_dim"); v && v->int64()) {
      info.speaker_enc_dim = static_cast<std::uint32_t>(*v->int64());
    }
    if (auto v = sec->find("sample_rate"); v && v->int64()) {
      info.speaker_sample_rate = static_cast<std::uint32_t>(*v->int64());
    } else {
      info.speaker_sample_rate = 24000;
    }
  } else {
    info.speaker_enc_dim = 0;
    info.speaker_sample_rate = 24000;
  }

  // talker_config
  if (auto tc = root.find("talker_config"); tc && tc->is_object()) {
    if (auto v = tc->find("num_hidden_layers"); v && v->int64()) {
      info.talker_layers = static_cast<std::uint32_t>(*v->int64());
    }
    if (auto v = tc->find("hidden_size"); v && v->int64()) {
      info.talker_hidden_size = static_cast<std::uint32_t>(*v->int64());
    }
    if (auto cpc = tc->find("code_predictor_config"); cpc && cpc->is_object()) {
      if (auto v = cpc->find("num_hidden_layers"); v && v->int64()) {
        info.code_predictor_layers = static_cast<std::uint32_t>(*v->int64());
      }
    }
  }

  return info;
}

// ------------------------------------------------------- qwen3-tts-tokenizer

std::expected<Qwen3TtsTokenizerConfigInfo, std::string> InspectQwen3TtsTokenizerConfig(
    std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) {
    return std::unexpected("Qwen3-TTS tokenizer config JSON parse error: " +
                           doc.error().ToString());
  }
  auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("Qwen3-TTS tokenizer config root must be a JSON object");
  }

  Qwen3TtsTokenizerConfigInfo info;
  auto mt = root.find("model_type");
  if (!mt || !mt->is_string() || mt->string() != "qwen3_tts_tokenizer_12hz") {
    return std::unexpected("invalid or missing model_type for qwen3_tts_tokenizer_12hz config");
  }
  info.model_type = std::string(mt->string());

  if (auto v = root.find("input_sample_rate"); v && v->int64()) {
    info.input_sample_rate = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.input_sample_rate = 24000;
  }
  if (auto v = root.find("output_sample_rate"); v && v->int64()) {
    info.output_sample_rate = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.output_sample_rate = 24000;
  }
  if (auto v = root.find("decode_upsample_rate"); v && v->int64()) {
    info.decode_upsample_rate = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.decode_upsample_rate = 1920;
  }
  if (auto v = root.find("encode_downsample_rate"); v && v->int64()) {
    info.encode_downsample_rate = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.encode_downsample_rate = 1920;
  }

  // decoder_config
  auto dec = root.find("decoder_config");
  const auto* dec_node = (dec && dec->is_object()) ? &(*dec) : &root;

  if (auto v_quant = dec_node->find("num_quantizers"); v_quant && v_quant->int64()) {
    info.num_quantizers = static_cast<std::uint32_t>(*v_quant->int64());
  } else if (auto v_valid = root.find("encoder_valid_num_quantizers");
             v_valid && v_valid->int64()) {
    info.num_quantizers = static_cast<std::uint32_t>(*v_valid->int64());
  } else {
    info.num_quantizers = 16;
  }

  if (auto v = dec_node->find("num_semantic_quantizers"); v && v->int64()) {
    info.num_semantic_quantizers = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.num_semantic_quantizers = 1;
  }

  if (auto v = dec_node->find("semantic_codebook_size"); v && v->int64()) {
    info.semantic_codebook_size = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.semantic_codebook_size = 4096;
  }

  if (auto v = dec_node->find("codebook_size"); v && v->int64()) {
    info.codebook_size = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.codebook_size = 2048;
  }

  if (auto arr = dec_node->find("upsample_rates"); arr && arr->is_array()) {
    for (std::size_t i = 0; i < arr->size(); ++i) {
      if (auto item = arr->at(i).int64()) {
        info.upsample_rates.push_back(static_cast<std::uint32_t>(*item));
      }
    }
  } else {
    info.upsample_rates = {8, 5, 4, 3};
  }

  if (auto arr = dec_node->find("upsampling_ratios"); arr && arr->is_array()) {
    for (std::size_t i = 0; i < arr->size(); ++i) {
      if (auto item = arr->at(i).int64()) {
        info.upsampling_ratios.push_back(static_cast<std::uint32_t>(*item));
      }
    }
  } else {
    info.upsampling_ratios = {2, 2};
  }

  // Verify product(upsample_rates) * product(upsampling_ratios) == decode_upsample_rate
  std::uint64_t product = 1;
  for (std::uint32_t r : info.upsample_rates) {
    product *= r;
  }
  for (std::uint32_t r : info.upsampling_ratios) {
    product *= r;
  }

  if (product != info.decode_upsample_rate) {
    return std::unexpected("upsample product (" + std::to_string(product) +
                           ") does not match decode_upsample_rate (" +
                           std::to_string(info.decode_upsample_rate) + ")");
  }

  return info;
}

// ---------------------------------------------------------------- kokoro-82m

std::expected<KokoroConfigInfo, std::string> InspectKokoroConfig(std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) {
    return std::unexpected("Kokoro config JSON parse error: " + doc.error().ToString());
  }
  auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("Kokoro config root must be a JSON object");
  }

  KokoroConfigInfo info;
  if (auto v = root.find("hidden_dim"); v && v->int64()) {
    info.hidden_dim = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.hidden_dim = 512;
  }
  if (auto v = root.find("style_dim"); v && v->int64()) {
    info.style_dim = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.style_dim = 128;
  }
  if (auto v = root.find("n_mels"); v && v->int64()) {
    info.n_mels = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.n_mels = 80;
  }
  if (auto v = root.find("n_token"); v && v->int64()) {
    info.n_token = static_cast<std::uint32_t>(*v->int64());
  } else {
    info.n_token = 178;
  }

  if (auto pb = root.find("plbert"); pb && pb->is_object()) {
    if (auto v = pb->find("num_hidden_layers"); v && v->int64()) {
      info.plbert_layers = static_cast<std::uint32_t>(*v->int64());
    }
    if (auto v = pb->find("hidden_size"); v && v->int64()) {
      info.plbert_hidden_size = static_cast<std::uint32_t>(*v->int64());
    }
  }

  if (auto istft = root.find("istftnet"); istft && istft->is_object()) {
    if (auto arr = istft->find("upsample_rates"); arr && arr->is_array()) {
      for (std::size_t i = 0; i < arr->size(); ++i) {
        if (auto item = arr->at(i).int64()) {
          info.istft_upsample_rates.push_back(static_cast<std::uint32_t>(*item));
        }
      }
    }
    if (auto v = istft->find("gen_istft_hop_size"); v && v->int64()) {
      info.istft_hop_size = static_cast<std::uint32_t>(*v->int64());
    }
    if (auto v = istft->find("gen_istft_n_fft"); v && v->int64()) {
      info.istft_n_fft = static_cast<std::uint32_t>(*v->int64());
    }
  }

  if (info.istft_hop_size == 0) {
    if (auto v = root.find("gen_istft_hop_size"); v && v->int64()) {
      info.istft_hop_size = static_cast<std::uint32_t>(*v->int64());
    }
  }
  if (info.istft_n_fft == 0) {
    if (auto v = root.find("gen_istft_n_fft"); v && v->int64()) {
      info.istft_n_fft = static_cast<std::uint32_t>(*v->int64());
    }
  }

  if (auto vc = root.find("vocab"); vc && vc->is_object()) {
    for (std::size_t i = 0; i < vc->size(); ++i) {
      std::string_view k = vc->key(i);
      auto val = vc->member(i);
      if (auto id = val.int64()) {
        info.vocab.emplace(std::string(k), static_cast<std::int32_t>(*id));
      }
    }
  }

  if (info.vocab.empty()) {
    return std::unexpected("missing or empty vocab map in kokoro config");
  }

  return info;
}

// ------------------------------------------------- kokoro tokenize & g2p

std::expected<std::vector<std::int32_t>, std::string> KokoroTokenizeIpa(
    std::string_view ipa_utf8, const std::unordered_map<std::string, std::int32_t>& vocab) {
  std::vector<std::int32_t> tokens;
  tokens.push_back(0);  // leading pad token 0

  std::size_t pos = 0;
  while (pos < ipa_utf8.size()) {
    const std::size_t max_len = std::min<std::size_t>(ipa_utf8.size() - pos, 16);
    bool matched = false;
    for (std::size_t len = max_len; len > 0; --len) {
      std::string_view candidate = ipa_utf8.substr(pos, len);
      auto it = vocab.find(std::string(candidate));
      if (it != vocab.end()) {
        tokens.push_back(it->second);
        pos += len;
        matched = true;
        break;
      }
    }
    if (!matched) {
      return std::unexpected("KokoroTokenizeIpa: unmapped symbol at index " + std::to_string(pos));
    }
  }

  tokens.push_back(0);  // trailing pad token 0
  return tokens;
}

namespace {

// Fallback English phoneme rule table for tests (not a full G2P engine).
// Note: Kokoro uses script g "ɡ" (U+0261) rather than ASCII 'g' (0x67).
const std::unordered_map<std::string_view, std::string_view> kEnglishToIpaWords = {
    {"a", "ə"},          {"about", "əbaʊt"},    {"after", "ˈæftɚ"},
    {"all", "ɔːl"},      {"an", "æn"},          {"and", "ænd"},
    {"are", "ɑɹ"},       {"as", "æz"},          {"at", "æt"},
    {"audio", "ɔːdioʊ"}, {"be", "biː"},         {"been", "biːn"},
    {"breeze", "briːz"}, {"but", "bʌt"},        {"by", "baɪ"},
    {"call", "kɔːl"},    {"can", "kæn"},        {"come", "kʌm"},
    {"could", "kʊd"},    {"day", "deɪ"},        {"did", "dɪd"},
    {"do", "duː"},       {"down", "daʊn"},      {"each", "iːʧ"},
    {"eight", "eɪt"},    {"fast", "fɑst"},      {"find", "faɪnd"},
    {"first", "fɜːst"},  {"five", "faɪv"},      {"for", "fɔɹ"},
    {"four", "fɔɹ"},     {"from", "frɒm"},      {"get", "ɡɛt"},
    {"go", "ɡoʊ"},       {"good", "ɡʊd"},       {"had", "hæd"},
    {"has", "hæz"},      {"have", "hæv"},       {"he", "hiː"},
    {"hello", "hɛloʊ"},  {"her", "hɜː"},        {"him", "hɪm"},
    {"his", "hɪz"},      {"how", "haʊ"},        {"if", "ɪf"},
    {"in", "ɪn"},        {"into", "ɪntuː"},     {"is", "ɪz"},
    {"it", "ɪt"},        {"its", "ɪts"},        {"kokoro", "koʊkoʊroʊ"},
    {"like", "laɪk"},    {"llmp", "ɛlɛlɛmpiː"}, {"llmpalooza", "ɛlɛlɛmpəluːzə"},
    {"long", "lɒŋ"},     {"look", "lʊk"},       {"made", "meɪd"},
    {"make", "meɪk"},    {"many", "mɛni"},      {"may", "meɪ"},
    {"model", "mɒdəl"},  {"more", "mɔː"},       {"my", "maɪ"},
    {"nine", "naɪn"},    {"no", "noʊ"},         {"not", "nɒt"},
    {"now", "naʊ"},      {"number", "nʌmbə"},   {"of", "ʌv"},
    {"oil", "ɔɪl"},      {"on", "ɒn"},          {"one", "wʌn"},
    {"or", "ɔː"},        {"other", "ʌðə"},      {"out", "aʊt"},
    {"part", "pɑɹt"},    {"people", "piːpəl"},  {"pipeline", "paɪplaɪn"},
    {"qwen", "kwɛn"},    {"said", "sɛd"},       {"see", "siː"},
    {"seven", "sɛvən"},  {"she", "ʃiː"},        {"six", "sɪks"},
    {"so", "soʊ"},       {"some", "sʌm"},       {"speech", "spiːʧ"},
    {"test", "tɛst"},    {"than", "ðæn"},       {"that", "ðæt"},
    {"the", "ðə"},       {"their", "ðɛə"},      {"them", "ðɛm"},
    {"then", "ðɛn"},     {"there", "ðɛə"},      {"these", "ðiːz"},
    {"they", "ðeɪ"},     {"this", "ðɪs"},       {"three", "θriː"},
    {"time", "taɪm"},    {"to", "tuː"},         {"two", "tuː"},
    {"up", "ʌp"},        {"use", "juːz"},       {"voice", "vɔɪs"},
    {"was", "wɒz"},      {"water", "wɔtɚ"},     {"way", "weɪ"},
    {"we", "wiː"},       {"were", "wɜː"},       {"what", "wɒt"},
    {"when", "wɛn"},     {"which", "wɪʧ"},      {"who", "huː"},
    {"will", "wɪl"},     {"with", "wɪð"},       {"word", "wɜːd"},
    {"world", "wɜɹld"},  {"would", "wʊd"},      {"write", "raɪt"},
    {"you", "juː"},      {"your", "jɔː"},       {"zero", "zɪəroʊ"},
};

// Converts an arbitrary lowercase ASCII word to Kokoro-compatible IPA phonemes.
std::string WordToIpa(std::string_view word) {
  auto it = kEnglishToIpaWords.find(word);
  if (it != kEnglishToIpaWords.end()) {
    return std::string(it->second);
  }

  std::string ipa;
  ipa.reserve(word.size() * 2);

  std::size_t i = 0;
  while (i < word.size()) {
    // 4-letter clusters
    if (i + 4 <= word.size()) {
      std::string_view sub4 = word.substr(i, 4);
      if (sub4 == "tion") {
        ipa += "ʃən";
        i += 4;
        continue;
      }
      if (sub4 == "sion") {
        ipa += "ʒən";
        i += 4;
        continue;
      }
      if (sub4 == "ight") {
        ipa += "aɪt";
        i += 4;
        continue;
      }
    }

    // 3-letter clusters
    if (i + 3 <= word.size()) {
      std::string_view sub3 = word.substr(i, 3);
      if (sub3 == "tch") {
        ipa += "ʧ";
        i += 3;
        continue;
      }
      if (sub3 == "igh") {
        ipa += "aɪ";
        i += 3;
        continue;
      }
      if (sub3 == "all") {
        ipa += "ɔːl";
        i += 3;
        continue;
      }
      if (sub3 == "ore") {
        ipa += "ɔː";
        i += 3;
        continue;
      }
      if (sub3 == "air") {
        ipa += "ɛə";
        i += 3;
        continue;
      }
    }

    // 2-letter clusters
    if (i + 2 <= word.size()) {
      std::string_view sub2 = word.substr(i, 2);
      if (sub2 == "ch") {
        ipa += "ʧ";
        i += 2;
        continue;
      }
      if (sub2 == "sh") {
        ipa += "ʃ";
        i += 2;
        continue;
      }
      if (sub2 == "th") {
        ipa += "θ";
        i += 2;
        continue;
      }
      if (sub2 == "ph") {
        ipa += 'f';
        i += 2;
        continue;
      }
      if (sub2 == "wh") {
        ipa += 'w';
        i += 2;
        continue;
      }
      if (sub2 == "ck") {
        ipa += 'k';
        i += 2;
        continue;
      }
      if (sub2 == "ng") {
        ipa += "ŋ";
        i += 2;
        continue;
      }
      if (sub2 == "qu") {
        ipa += "kw";
        i += 2;
        continue;
      }
      if (sub2 == "ee" || sub2 == "ea") {
        ipa += "iː";
        i += 2;
        continue;
      }
      if (sub2 == "oo") {
        ipa += "uː";
        i += 2;
        continue;
      }
      if (sub2 == "ou") {
        ipa += "aʊ";
        i += 2;
        continue;
      }
      if (sub2 == "ow") {
        ipa += "oʊ";
        i += 2;
        continue;
      }
      if (sub2 == "oi" || sub2 == "oy") {
        ipa += "ɔɪ";
        i += 2;
        continue;
      }
      if (sub2 == "ai" || sub2 == "ay") {
        ipa += "eɪ";
        i += 2;
        continue;
      }
      if (sub2 == "ar") {
        ipa += "ɑː";
        i += 2;
        continue;
      }
      if (sub2 == "er" || sub2 == "ir" || sub2 == "ur") {
        ipa += "ɜː";
        i += 2;
        continue;
      }
      if (sub2 == "or") {
        ipa += "ɔː";
        i += 2;
        continue;
      }
      if (sub2 == "kn" || sub2 == "gn") {
        ipa += 'n';
        i += 2;
        continue;
      }
      if (sub2 == "wr") {
        ipa += 'r';
        i += 2;
        continue;
      }
      // Deduplicate double consonants
      if (sub2[0] == sub2[1] && std::isalpha(static_cast<unsigned char>(sub2[0]))) {
        char c = sub2[0];
        if (c == 'c' || c == 'k') {
          ipa += 'k';
        } else if (c == 'g') {
          ipa += "ɡ";
        } else if (c == 's') {
          ipa += 's';
        } else {
          ipa += c;
        }
        i += 2;
        continue;
      }
    }

    // Silent final 'e' check
    if (i + 1 == word.size() && word[i] == 'e' && word.size() > 2) {
      ++i;
      continue;
    }

    // Single characters
    const char c = word[i];
    switch (c) {
      case 'a':
        ipa += "æ";
        break;
      case 'e':
        ipa += "ɛ";
        break;
      case 'i':
        ipa += "ɪ";
        break;
      case 'o':
        ipa += "ɒ";
        break;
      case 'u':
        ipa += "ʌ";
        break;
      case 'y':
        ipa += 'i';
        break;
      case 'c':
        if (i + 1 < word.size() &&
            (word[i + 1] == 'e' || word[i + 1] == 'i' || word[i + 1] == 'y')) {
          ipa += 's';
        } else {
          ipa += 'k';
        }
        break;
      case 'g':
        if (i + 1 < word.size() &&
            (word[i + 1] == 'e' || word[i + 1] == 'i' || word[i + 1] == 'y')) {
          ipa += "ʤ";
        } else {
          ipa += "ɡ";  // ɡ (script g U+0261)
        }
        break;
      case 'j':
        ipa += "ʤ";
        break;
      case 'q':
        ipa += 'k';
        break;
      case 'x':
        ipa += "ks";
        break;
      default:
        if (std::isalpha(static_cast<unsigned char>(c))) {
          ipa += c;
        }
        break;
    }
    ++i;
  }

  return ipa;
}

float Bf16ToF32(std::uint16_t u) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(u) << 16U;
  float f = 0.0F;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

float F16ToF32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
  const std::uint32_t exponent = (bits >> 10U) & 0x1FU;
  const std::uint32_t fraction = bits & 0x03FFU;
  std::uint32_t encoded = sign;
  if (exponent == 31) {
    encoded |= 0x7F800000U;
    if (fraction != 0) {
      encoded |= (fraction << 13U) | (1U << 22U);
    }
  } else if (exponent != 0) {
    encoded |= ((exponent + 112U) << 23U) | (fraction << 13U);
  } else if (fraction != 0) {
    const auto high = static_cast<unsigned>(31 - std::countl_zero(fraction));
    encoded |= (static_cast<std::uint32_t>(high + 103U) << 23U) |
               ((fraction ^ (1U << high)) << (23U - high));
  }
  float f = 0.0F;
  std::memcpy(&f, &encoded, sizeof(float));
  return f;
}

std::expected<void, std::string> ReadSafetensorsTensorF32(
    std::ifstream& ifs, std::uint64_t data_base, const base::json::Value& root,
    std::string_view name, std::span<const std::uint64_t> expected_shape, std::vector<float>& out) {
  const auto t_val = root.find(name);
  if (!t_val || !t_val->is_object()) {
    return std::unexpected(std::format("missing tensor '{}' in safetensors header", name));
  }
  const auto dtype_val = t_val->find("dtype");
  if (!dtype_val || !dtype_val->is_string()) {
    return std::unexpected(std::format("missing dtype for tensor '{}'", name));
  }
  const std::string_view dtype = dtype_val->string();

  const auto shape_val = t_val->find("shape");
  if (!shape_val || !shape_val->is_array() || shape_val->size() != expected_shape.size()) {
    return std::unexpected(std::format("unexpected rank for tensor '{}'", name));
  }
  std::size_t elem_count = 1;
  for (std::size_t d = 0; d < expected_shape.size(); ++d) {
    const auto dim_i = shape_val->at(d).int64();
    if (!dim_i || static_cast<std::uint64_t>(*dim_i) != expected_shape[d]) {
      return std::unexpected(std::format("shape mismatch on dim {} for tensor '{}'", d, name));
    }
    elem_count *= static_cast<std::size_t>(*dim_i);
  }

  const auto offsets_val = t_val->find("data_offsets");
  if (!offsets_val || !offsets_val->is_array() || offsets_val->size() != 2) {
    return std::unexpected(std::format("missing data_offsets for tensor '{}'", name));
  }
  const auto start_opt = offsets_val->at(0).int64();
  const auto end_opt = offsets_val->at(1).int64();
  if (!start_opt || !end_opt || *start_opt < 0 || *end_opt < *start_opt) {
    return std::unexpected(std::format("invalid data_offsets for tensor '{}'", name));
  }
  const auto byte_len = static_cast<std::size_t>(*end_opt - *start_opt);
  const std::size_t elem_bytes = (dtype == "F32") ? 4 : (dtype == "BF16" || dtype == "F16") ? 2 : 0;
  if (elem_bytes == 0 || byte_len != elem_count * elem_bytes) {
    return std::unexpected(
        std::format("unsupported dtype '{}' or byte length mismatch for '{}'", dtype, name));
  }

  ifs.seekg(static_cast<std::streamoff>(data_base + static_cast<std::uint64_t>(*start_opt)),
            std::ios::beg);
  out.resize(elem_count);
  if (dtype == "F32") {
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(byte_len));
    if (!ifs) {
      return std::unexpected(std::format("failed reading data for tensor '{}'", name));
    }
  } else {
    std::vector<std::uint16_t> raw(elem_count);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(byte_len));
    if (!ifs) {
      return std::unexpected(std::format("failed reading data for tensor '{}'", name));
    }
    if (dtype == "BF16") {
      for (std::size_t i = 0; i < elem_count; ++i) {
        out[i] = Bf16ToF32(raw[i]);
      }
    } else {
      for (std::size_t i = 0; i < elem_count; ++i) {
        out[i] = F16ToF32(raw[i]);
      }
    }
  }
  return {};
}

}  // namespace

std::string KokoroEnglishToIpa(std::string_view english_text) {
  std::string result;
  result.reserve(english_text.size() * 2);

  std::string current_word;
  auto flush_word = [&]() {
    if (!current_word.empty()) {
      result += WordToIpa(current_word);
      current_word.clear();
    }
  };

  for (std::size_t i = 0; i < english_text.size(); ++i) {
    const char c = english_text[i];
    if (std::isalpha(static_cast<unsigned char>(c))) {
      current_word += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    } else if (std::isdigit(static_cast<unsigned char>(c))) {
      flush_word();
      if (!result.empty() && result.back() != ' ') {
        result += ' ';
      }
      static constexpr std::string_view kDigits[] = {"zero", "one", "two",   "three", "four",
                                                     "five", "six", "seven", "eight", "nine"};
      const int d = c - '0';
      if (d >= 0 && d <= 9) {
        result += WordToIpa(kDigits[d]);
      }
    } else {
      flush_word();
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        if (!result.empty() && result.back() != ' ') {
          result += ' ';
        }
      } else if (c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':' || c == '(' ||
                 c == ')' || c == '"') {
        result += c;
      } else if (c == '-') {
        if (i + 1 < english_text.size() && english_text[i + 1] == '-') {
          result += "—";
          ++i;
        } else {
          result += ' ';
        }
      }
    }
  }
  flush_word();

  while (!result.empty() && result.back() == ' ') {
    result.pop_back();
  }

  return result;
}

// --------------------------------------------------------------- voice cache

SpeechVoiceCache::SpeechVoiceCache(std::size_t max_entries, std::size_t max_bytes)
    : max_entries_(max_entries > 0 ? max_entries : 1), max_bytes_(max_bytes > 0 ? max_bytes : 1) {}

void SpeechVoiceCache::TouchLruLocked(const SpeechVoiceCacheKey& key) const {
  auto ord_it = std::find(lru_order_.begin(), lru_order_.end(), key);
  if (ord_it != lru_order_.end()) {
    lru_order_.erase(ord_it);
  }
  lru_order_.push_back(key);
}

void SpeechVoiceCache::EvictOverflowLocked() {
  while (!lru_order_.empty() &&
         (entries_.size() > max_entries_ || (used_bytes_ > max_bytes_ && entries_.size() > 1))) {
    const SpeechVoiceCacheKey oldest = std::move(lru_order_.front());
    lru_order_.erase(lru_order_.begin());
    auto it = entries_.find(oldest);
    if (it != entries_.end()) {
      const std::size_t entry_bytes = it->second.ByteSize();
      used_bytes_ = (used_bytes_ >= entry_bytes) ? (used_bytes_ - entry_bytes) : 0;
      entries_.erase(it);
    }
  }
}

void SpeechVoiceCache::set_max_entries(std::size_t max_entries) {
  std::lock_guard lock(mutex_);
  max_entries_ = max_entries > 0 ? max_entries : 1;
  EvictOverflowLocked();
}

std::size_t SpeechVoiceCache::max_entries() const {
  std::lock_guard lock(mutex_);
  return max_entries_;
}

void SpeechVoiceCache::set_max_bytes(std::size_t max_bytes) {
  std::lock_guard lock(mutex_);
  max_bytes_ = max_bytes > 0 ? max_bytes : 1;
  EvictOverflowLocked();
}

std::size_t SpeechVoiceCache::max_bytes() const {
  std::lock_guard lock(mutex_);
  return max_bytes_;
}

std::size_t SpeechVoiceCache::used_bytes() const {
  std::lock_guard lock(mutex_);
  return used_bytes_;
}

std::size_t SpeechVoiceCache::size() const {
  std::lock_guard lock(mutex_);
  return entries_.size();
}

void SpeechVoiceCache::SetEncoders(SpeakerEncoderFn speaker_encoder, CodecEncoderFn codec_encoder) {
  std::lock_guard lock(mutex_);
  ++encoder_generation_;
  speaker_encoder_ = std::move(speaker_encoder);
  codec_encoder_ = std::move(codec_encoder);
  lru_order_.clear();
  entries_.clear();
  used_bytes_ = 0;
}

void SpeechVoiceCache::PutVoice(CachedVoiceEntry entry) { UpsertVoice(std::move(entry)); }

void SpeechVoiceCache::InsertOrAssignLocked(CachedVoiceEntry entry) {
  if (entry.hidden_size == 0) {
    entry.hidden_size = static_cast<std::uint32_t>(entry.speaker_embedding.size());
  }
  const SpeechVoiceCacheKey key = entry.Key();
  const std::size_t new_bytes = entry.ByteSize();
  auto existing = entries_.find(key);
  if (existing != entries_.end()) {
    const std::size_t old_bytes = existing->second.ByteSize();
    used_bytes_ = (used_bytes_ >= old_bytes) ? (used_bytes_ - old_bytes) : 0;
    used_bytes_ += new_bytes;
    TouchLruLocked(key);
    existing->second = std::move(entry);
    EvictOverflowLocked();
    return;
  }
  used_bytes_ += new_bytes;
  lru_order_.push_back(key);
  entries_.emplace(key, std::move(entry));
  EvictOverflowLocked();
}

void SpeechVoiceCache::UpsertVoice(CachedVoiceEntry entry) {
  std::lock_guard lock(mutex_);
  InsertOrAssignLocked(std::move(entry));
}

std::optional<CachedVoiceEntry> SpeechVoiceCache::FindVoiceByKey(
    const SpeechVoiceCacheKey& key) const {
  std::lock_guard lock(mutex_);
  auto it = entries_.find(key);
  if (it != entries_.end()) {
    TouchLruLocked(key);
    return it->second;
  }
  return std::nullopt;
}

std::optional<CachedVoiceEntry> SpeechVoiceCache::FindVoice(std::string_view voice_id) const {
  std::lock_guard lock(mutex_);
  for (auto& [key, entry] : entries_) {
    if (entry.voice_id == voice_id) {
      TouchLruLocked(key);
      return entry;
    }
  }
  return std::nullopt;
}

std::vector<std::string> SpeechVoiceCache::ListVoiceNames() const {
  std::lock_guard lock(mutex_);
  std::vector<std::string> names;
  names.reserve(entries_.size());
  for (const auto& [_, entry] : entries_) {
    names.push_back(entry.voice_id);
  }
  std::sort(names.begin(), names.end());
  return names;
}

std::expected<CachedVoiceEntry, std::string> SpeechVoiceCache::GetOrComputeClonedVoice(
    std::span<const float> reference_pcm, std::uint32_t sample_rate,
    std::string_view reference_text, std::uint32_t embedding_dim, std::uint32_t num_codebooks) {
  if (num_codebooks == 0) {
    return std::unexpected("voice cloning requires num_codebooks >= 1");
  }
  base::Sha256 sha;
  if (!reference_pcm.empty()) {
    sha.Update(std::as_bytes(std::span(reference_pcm.data(), reference_pcm.size())));
  }
  sha.Update(std::as_bytes(std::span(&sample_rate, 1)));
  sha.Update(std::as_bytes(std::span(&embedding_dim, 1)));
  sha.Update(std::as_bytes(std::span(&num_codebooks, 1)));
  if (!reference_text.empty()) {
    sha.Update(reference_text);
  }
  const std::string sha256_hex = base::ToHex(sha.Finish());
  const std::string voice_id =
      std::format("cloned_{}_{}cb_{}d_{}", sample_rate, num_codebooks, embedding_dim, sha256_hex);
  const SpeechVoiceCacheKey cache_key{
      .voice_id = voice_id,
      .codebook_hz = num_codebooks,
      .hidden_size = embedding_dim,
      .sha256_hex = sha256_hex,
  };

  SpeakerEncoderFn speaker_encoder;
  CodecEncoderFn codec_encoder;
  std::uint64_t captured_gen = 0;
  {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(cache_key);
    if (it != entries_.end()) {
      TouchLruLocked(cache_key);
      return it->second;
    }
    captured_gen = encoder_generation_;
    speaker_encoder = speaker_encoder_;
    codec_encoder = codec_encoder_;
  }

  if (!speaker_encoder) {
    return std::unexpected(
        "voice cloning requires a configured speaker encoder model; raw PCM cannot be hashed or "
        "summed into speaker embeddings");
  }

  auto emb_res = speaker_encoder(reference_pcm, sample_rate, embedding_dim);
  if (!emb_res) {
    return std::unexpected(emb_res.error());
  }
  if (emb_res->size() != embedding_dim) {
    return std::unexpected(
        std::format("speaker encoder produced {} floats, expected embedding_dim {}",
                    emb_res->size(), embedding_dim));
  }
  for (float v : *emb_res) {
    if (!std::isfinite(v)) {
      return std::unexpected("speaker encoder produced non-finite embedding value");
    }
  }

  std::vector<std::int32_t> codec_frames;
  if (codec_encoder) {
    auto codec_res = codec_encoder(reference_pcm, sample_rate, num_codebooks);
    if (!codec_res) {
      return std::unexpected(codec_res.error());
    }
    codec_frames = std::move(*codec_res);
  }

  CachedVoiceEntry entry;
  entry.voice_id = voice_id;
  entry.codebook_hz = num_codebooks;
  entry.hidden_size = embedding_dim;
  entry.sha256_hex = sha256_hex;
  entry.speaker_embedding = std::move(*emb_res);
  entry.reference_codec_frames = std::move(codec_frames);
  entry.reference_text = std::string(reference_text);
  entry.sample_rate = (sample_rate > 0) ? sample_rate : 24000;

  {
    std::lock_guard lock(mutex_);
    if (encoder_generation_ == captured_gen) {
      InsertOrAssignLocked(entry);
    }
  }
  return entry;
}

// ------------------------------------------------ priority streaming chunking

std::expected<std::vector<SpeechChunkSpec>, std::string> PlanQwen3TtsChunkSchedule(
    std::uint32_t total_codec_frames, std::uint32_t max_chunk_frames, std::uint32_t upsample_rate,
    std::uint32_t max_left_context_frames) {
  if (max_chunk_frames == 0) {
    return std::unexpected("max_chunk_frames must be > 0");
  }
  if (upsample_rate == 0) {
    return std::unexpected("upsample_rate must be > 0");
  }
  if (total_codec_frames == 0) {
    return std::vector<SpeechChunkSpec>{};
  }

  std::vector<SpeechChunkSpec> chunks;
  // Frame 0 as a 1-frame high-priority chunk
  SpeechChunkSpec first_chunk;
  first_chunk.chunk_index = 0;
  first_chunk.start_frame = 0;
  first_chunk.num_frames = 1;
  first_chunk.left_context_frames = 0;
  first_chunk.pcm_samples = upsample_rate;
  first_chunk.trim_pcm_samples = 0;
  first_chunk.high_priority_first_chunk = true;
  chunks.push_back(first_chunk);

  std::uint32_t current_frame = 1;
  std::uint32_t next_chunk_frames = 2;
  while (current_frame < total_codec_frames) {
    std::uint32_t chunk_frames = std::min(next_chunk_frames, total_codec_frames - current_frame);
    SpeechChunkSpec chunk;
    chunk.chunk_index = static_cast<std::uint32_t>(chunks.size());
    chunk.start_frame = current_frame;
    chunk.num_frames = chunk_frames;
    chunk.left_context_frames = std::min(current_frame, max_left_context_frames);
    chunk.pcm_samples = chunk_frames * upsample_rate;
    chunk.trim_pcm_samples = chunk.left_context_frames * upsample_rate;
    chunk.high_priority_first_chunk = false;
    chunks.push_back(chunk);

    current_frame += chunk_frames;
    next_chunk_frames = std::min(next_chunk_frames * 2, max_chunk_frames);
  }

  return chunks;
}

// ------------------------------------------------ classifier-free guidance

std::expected<std::vector<float>, std::string> ApplyClassifierFreeGuidanceLogits(
    std::span<const float> cond_logits, std::span<const float> uncond_logits,
    float guidance_scale) {
  if (cond_logits.size() != uncond_logits.size()) {
    return std::unexpected(
        "cond_logits and uncond_logits size mismatch: " + std::to_string(cond_logits.size()) +
        " vs " + std::to_string(uncond_logits.size()));
  }
  std::vector<float> guided(cond_logits.size());
  for (std::size_t i = 0; i < cond_logits.size(); ++i) {
    guided[i] = uncond_logits[i] + guidance_scale * (cond_logits[i] - uncond_logits[i]);
  }
  return guided;
}

// ----------------------------------------------------------------- telemetry

std::expected<SpeechLatencyMetrics, std::string> ComputeSpeechLatencyMetrics(
    double first_chunk_ms, double total_synthesis_ms, std::uint64_t total_samples,
    std::uint32_t sample_rate) {
  if (sample_rate == 0) {
    return std::unexpected("sample_rate must be > 0");
  }
  if (first_chunk_ms < 0.0 || total_synthesis_ms < 0.0) {
    return std::unexpected("latency durations cannot be negative");
  }
  if (first_chunk_ms > total_synthesis_ms) {
    return std::unexpected("first_chunk_ms (" + std::to_string(first_chunk_ms) +
                           ") cannot exceed total_synthesis_ms (" +
                           std::to_string(total_synthesis_ms) + ")");
  }

  SpeechLatencyMetrics metrics;
  metrics.time_to_first_audio_ms = first_chunk_ms;
  metrics.total_synthesis_ms = total_synthesis_ms;
  metrics.audio_duration_ms =
      (static_cast<double>(total_samples) / static_cast<double>(sample_rate)) * 1000.0;
  if (metrics.audio_duration_ms > 0.0) {
    metrics.real_time_factor = total_synthesis_ms / metrics.audio_duration_ms;
  } else {
    metrics.real_time_factor = 0.0;
  }
  return metrics;
}

// ----------------------------------- audio tokenizer SnakeBeta resblock IR

std::expected<SpeechTokenizerResBlockWeights, std::string> LoadSpeechTokenizerResBlockSafetensors(
    std::string_view path) {
  std::ifstream ifs{std::string(path), std::ios::binary};
  if (!ifs.is_open()) {
    return std::unexpected(std::format("failed to open safetensors file: {}", path));
  }

  std::uint64_t header_len = 0;
  ifs.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
  if (!ifs || header_len == 0 || header_len > 64ULL * 1024ULL * 1024ULL) {
    return std::unexpected("invalid safetensors header length");
  }

  std::string header_json(header_len, '\0');
  ifs.read(header_json.data(), static_cast<std::streamsize>(header_len));
  if (!ifs) {
    return std::unexpected("failed to read safetensors header JSON");
  }

  auto doc = base::json::Parse(header_json);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected("failed to parse safetensors header JSON");
  }

  const std::uint64_t data_base = sizeof(header_len) + header_len;
  const auto root = doc->root();

  SpeechTokenizerResBlockWeights w;
  const std::uint64_t dec0_w_shape[3] = {w.pre_out_channels, w.in_channels, w.kernel_size};
  const std::uint64_t dec0_b_shape[1] = {w.pre_out_channels};
  const std::uint64_t ch_shape[1] = {w.res_channels};
  const std::uint64_t conv1_w_shape[3] = {w.res_channels, w.res_channels, w.kernel_size};
  const std::uint64_t conv2_w_shape[3] = {w.res_channels, w.res_channels, 1};

  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.decoder.0.conv.weight",
                                        dec0_w_shape, w.decoder_0_conv_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.decoder.0.conv.bias",
                                        dec0_b_shape, w.decoder_0_conv_bias);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(
          ifs, data_base, root, "decoder.decoder.1.block.2.act1.alpha", ch_shape, w.act1_alpha);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.decoder.1.block.2.act1.beta",
                                        ch_shape, w.act1_beta);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "decoder.decoder.1.block.2.conv1.conv.weight",
                                        conv1_w_shape, w.conv1_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "decoder.decoder.1.block.2.conv1.conv.bias", ch_shape,
                                        w.conv1_bias);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(
          ifs, data_base, root, "decoder.decoder.1.block.2.act2.alpha", ch_shape, w.act2_alpha);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.decoder.1.block.2.act2.beta",
                                        ch_shape, w.act2_beta);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "decoder.decoder.1.block.2.conv2.conv.weight",
                                        conv2_w_shape, w.conv2_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "decoder.decoder.1.block.2.conv2.conv.bias", ch_shape,
                                        w.conv2_bias);
      !r) {
    return std::unexpected(r.error());
  }

  return w;
}

}  // namespace llmp::model
