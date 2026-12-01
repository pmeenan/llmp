// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/kokoro_g2p.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <map>
#include <mutex>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/json.h"

namespace llmp::chat {
namespace {

std::string LowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

// Decodes one UTF-8 codepoint from `s` starting at `pos` and advances `pos`.
std::string_view NextUtf8(std::string_view s, std::size_t& pos) {
  const std::size_t start = pos;
  const auto b = static_cast<unsigned char>(s[pos]);
  std::size_t len = 1;
  if ((b & 0xE0U) == 0xC0U) {
    len = 2;
  } else if ((b & 0xF0U) == 0xE0U) {
    len = 3;
  } else if ((b & 0xF8U) == 0xF0U) {
    len = 4;
  }
  pos = std::min(start + len, s.size());
  return s.substr(start, pos - start);
}

// Curated high-frequency & irregular English lexicon in Kokoro/misaki IPA.
// Sorted lexicographically by lowercase key for binary search.
struct LexEntry {
  std::string_view word;
  std::string_view ipa;
};

constexpr auto kUsLexicon = std::to_array<LexEntry>({
    {"a", "ə"},
    {"about", "əbˈWt"},
    {"above", "əbˈʌv"},
    {"across", "əkɹˈɔs"},
    {"after", "ˈæftɚ"},
    {"again", "əɡˈɛn"},
    {"against", "əɡˈɛnst"},
    {"age", "ˈAʤ"},
    {"ago", "əɡˈO"},
    {"air", "ˈɛɹ"},
    {"all", "ˈɔl"},
    {"almost", "ˈɔlmOst"},
    {"alone", "əlˈOn"},
    {"along", "əlˈɔŋ"},
    {"already", "ɔlɹˈɛdi"},
    {"also", "ˈɔlsO"},
    {"always", "ˈɔlwAz"},
    {"am", "æm"},
    {"american", "əmˈɛɹəkən"},
    {"among", "əmˈʌŋ"},
    {"an", "æn"},
    {"and", "ænd"},
    {"animal", "ˈænəməl"},
    {"another", "ənˈʌðɚ"},
    {"answer", "ˈænsɚ"},
    {"any", "ˈɛni"},
    {"anything", "ˈɛniθˌɪŋ"},
    {"are", "ɑɹ"},
    {"area", "ˈɛɹiə"},
    {"aren't", "ˈɑɹnt"},
    {"around", "əɹˈWnd"},
    {"as", "æz"},
    {"ask", "ˈæsk"},
    {"at", "æt"},
    {"audio", "ˈɔdiO"},
    {"away", "əwˈA"},
    {"back", "bˈæk"},
    {"bad", "bˈæd"},
    {"be", "bi"},
    {"beautiful", "bjˈuɾəfəl"},
    {"because", "bɪkˈʌz"},
    {"become", "bɪkˈʌm"},
    {"been", "bˈɪn"},
    {"before", "bɪfˈɔɹ"},
    {"begin", "bɪɡˈɪn"},
    {"behind", "bɪhˈInd"},
    {"being", "bˈiɪŋ"},
    {"believe", "bəlˈiv"},
    {"below", "bəlˈO"},
    {"best", "bˈɛst"},
    {"better", "bˈɛɾɚ"},
    {"between", "bɪtwˈin"},
    {"big", "bˈɪɡ"},
    {"black", "blˈæk"},
    {"blue", "blˈu"},
    {"body", "bˈɑdi"},
    {"book", "bˈʊk"},
    {"both", "bˈOθ"},
    {"boy", "bˈY"},
    {"bring", "bɹˈɪŋ"},
    {"british", "bɹˈɪɾɪʃ"},
    {"brown", "bɹˈWn"},
    {"build", "bˈɪld"},
    {"built", "bˈɪlt"},
    {"business", "bˈɪznəs"},
    {"but", "bʌt"},
    {"buy", "bˈI"},
    {"by", "bˈI"},
    {"call", "kˈɔl"},
    {"came", "kˈAm"},
    {"can", "kæn"},
    {"can't", "kˈænt"},
    {"cannot", "kˈænɑt"},
    {"car", "kˈɑɹ"},
    {"care", "kˈɛɹ"},
    {"carry", "kˈɛɹi"},
    {"case", "kˈAs"},
    {"cat", "kˈæt"},
    {"change", "ʧˈAnʤ"},
    {"channel", "ʧˈænəl"},
    {"check", "ʧˈɛk"},
    {"child", "ʧˈIld"},
    {"children", "ʧˈɪldɹən"},
    {"city", "sˈɪɾi"},
    {"clear", "klˈɪɹ"},
    {"close", "klˈOz"},
    {"code", "kˈOd"},
    {"cold", "kˈOld"},
    {"color", "kˈʌlɚ"},
    {"come", "kˈʌm"},
    {"computer", "kəmpjˈuɾɚ"},
    {"could", "kˈʊd"},
    {"couldn't", "kˈʊdənt"},
    {"country", "kˈʌntɹi"},
    {"course", "kˈɔɹs"},
    {"create", "kɹiˈAt"},
    {"cut", "kˈʌt"},
    {"dark", "dˈɑɹk"},
    {"data", "dˈAɾə"},
    {"day", "dˈA"},
    {"dead", "dˈɛd"},
    {"did", "dˈɪd"},
    {"didn't", "dˈɪdənt"},
    {"different", "dˈɪfɚənt"},
    {"do", "du"},
    {"does", "dˈʌz"},
    {"doesn't", "dˈʌzənt"},
    {"dog", "dˈɔɡ"},
    {"doing", "dˈuɪŋ"},
    {"don't", "dˈOnt"},
    {"done", "dˈʌn"},
    {"door", "dˈɔɹ"},
    {"down", "dˈWn"},
    {"each", "ˈiʧ"},
    {"early", "ˈɜɹli"},
    {"earth", "ˈɜɹθ"},
    {"easy", "ˈizi"},
    {"eat", "ˈit"},
    {"eight", "ˈAt"},
    {"eighteen", "Atˈin"},
    {"eighty", "ˈAɾi"},
    {"either", "ˈiðɚ"},
    {"eleven", "ɪlˈɛvən"},
    {"else", "ˈɛls"},
    {"end", "ˈɛnd"},
    {"engine", "ˈɛnʤən"},
    {"english", "ˈɪŋɡlɪʃ"},
    {"enough", "ɪnˈʌf"},
    {"even", "ˈivən"},
    {"evening", "ˈivnɪŋ"},
    {"ever", "ˈɛvɚ"},
    {"every", "ˈɛvɹi"},
    {"everyone", "ˈɛvɹiwˌʌn"},
    {"everything", "ˈɛvɹiθˌɪŋ"},
    {"example", "ɪɡzˈæmpəl"},
    {"eye", "ˈI"},
    {"face", "fˈAs"},
    {"fact", "fˈækt"},
    {"family", "fˈæməli"},
    {"far", "fˈɑɹ"},
    {"fast", "fˈæst"},
    {"father", "fˈɑðɚ"},
    {"feel", "fˈil"},
    {"few", "fjˈu"},
    {"fifteen", "fɪftˈin"},
    {"fifty", "fˈɪfti"},
    {"file", "fˈIl"},
    {"find", "fˈInd"},
    {"fine", "fˈIn"},
    {"fire", "fˈIɚ"},
    {"first", "fˈɜɹst"},
    {"five", "fˈIv"},
    {"follow", "fˈɑlO"},
    {"food", "fˈud"},
    {"for", "fɔɹ"},
    {"force", "fˈɔɹs"},
    {"form", "fˈɔɹm"},
    {"forty", "fˈɔɹɾi"},
    {"found", "fˈWnd"},
    {"four", "fˈɔɹ"},
    {"fourteen", "fɔɹtˈin"},
    {"fox", "fˈɑks"},
    {"free", "fɹˈi"},
    {"friend", "fɹˈɛnd"},
    {"from", "fɹʌm"},
    {"full", "fˈʊl"},
    {"future", "fjˈuʧɚ"},
    {"game", "ɡˈAm"},
    {"gave", "ɡˈAv"},
    {"general", "ʤˈɛnɚəl"},
    {"get", "ɡˈɛt"},
    {"girl", "ɡˈɜɹl"},
    {"give", "ɡˈɪv"},
    {"given", "ɡˈɪvən"},
    {"go", "ɡˈO"},
    {"going", "ɡˈOɪŋ"},
    {"good", "ɡˈʊd"},
    {"got", "ɡˈɑt"},
    {"great", "ɡɹˈAt"},
    {"green", "ɡɹˈin"},
    {"group", "ɡɹˈup"},
    {"grow", "ɡɹˈO"},
    {"had", "hæd"},
    {"half", "hˈæf"},
    {"hand", "hˈænd"},
    {"happen", "hˈæpən"},
    {"happy", "hˈæpi"},
    {"hard", "hˈɑɹd"},
    {"has", "hæz"},
    {"hasn't", "hˈæzənt"},
    {"have", "hæv"},
    {"haven't", "hˈævənt"},
    {"he", "hi"},
    {"he's", "hˈiz"},
    {"head", "hˈɛd"},
    {"hear", "hˈɪɹ"},
    {"heard", "hˈɜɹd"},
    {"heart", "hˈɑɹt"},
    {"hello", "həlˈO"},
    {"help", "hˈɛlp"},
    {"her", "hɚ"},
    {"here", "hˈɪɹ"},
    {"high", "hˈI"},
    {"him", "hɪm"},
    {"his", "hɪz"},
    {"history", "hˈɪstɚi"},
    {"hold", "hˈOld"},
    {"home", "hˈOm"},
    {"hour", "ˈWɚ"},
    {"house", "hˈWs"},
    {"how", "hˈW"},
    {"however", "hWˈɛvɚ"},
    {"human", "hjˈumən"},
    {"hundred", "hˈʌndɹəd"},
    {"i", "ˈI"},
    {"i'd", "ˈId"},
    {"i'll", "ˈIl"},
    {"i'm", "ˈIm"},
    {"i've", "ˈIv"},
    {"idea", "Idˈiə"},
    {"if", "ɪf"},
    {"important", "ɪmpˈɔɹtənt"},
    {"in", "ɪn"},
    {"include", "ɪnklˈud"},
    {"information", "ˌɪnfɚmˈAʃən"},
    {"into", "ˈɪntu"},
    {"is", "ɪz"},
    {"isn't", "ˈɪzənt"},
    {"it", "ɪt"},
    {"it's", "ˈɪts"},
    {"its", "ɪts"},
    {"jump", "ʤˈʌmp"},
    {"jumps", "ʤˈʌmps"},
    {"just", "ʤˈʌst"},
    {"keep", "kˈip"},
    {"kind", "kˈInd"},
    {"knew", "njˈu"},
    {"know", "nˈO"},
    {"known", "nˈOn"},
    {"kokoro", "kOkˈɔɹO"},
    {"language", "lˈæŋɡwɪʤ"},
    {"large", "lˈɑɹʤ"},
    {"last", "lˈæst"},
    {"late", "lˈAt"},
    {"later", "lˈAɾɚ"},
    {"lazy", "lˈAzi"},
    {"learn", "lˈɜɹn"},
    {"leave", "lˈiv"},
    {"left", "lˈɛft"},
    {"less", "lˈɛs"},
    {"let", "lˈɛt"},
    {"let's", "lˈɛts"},
    {"letter", "lˈɛɾɚ"},
    {"life", "lˈIf"},
    {"light", "lˈIt"},
    {"like", "lˈIk"},
    {"line", "lˈIn"},
    {"listen", "lˈɪsən"},
    {"little", "lˈɪɾəl"},
    {"live", "lˈɪv"},
    {"local", "lˈOkəl"},
    {"long", "lˈɔŋ"},
    {"look", "lˈʊk"},
    {"love", "lˈʌv"},
    {"machine", "məʃˈin"},
    {"made", "mˈAd"},
    {"make", "mˈAk"},
    {"man", "mˈæn"},
    {"many", "mˈɛni"},
    {"may", "mˈA"},
    {"maybe", "mˈAbi"},
    {"me", "mi"},
    {"mean", "mˈin"},
    {"memory", "mˈɛmɚi"},
    {"men", "mˈɛn"},
    {"message", "mˈɛsɪʤ"},
    {"might", "mˈIt"},
    {"million", "mˈɪljən"},
    {"mind", "mˈInd"},
    {"minute", "mˈɪnət"},
    {"model", "mˈɑdəl"},
    {"moment", "mˈOmənt"},
    {"money", "mˈʌni"},
    {"month", "mˈʌnθ"},
    {"more", "mˈɔɹ"},
    {"morning", "mˈɔɹnɪŋ"},
    {"most", "mˈOst"},
    {"mother", "mˈʌðɚ"},
    {"move", "mˈuv"},
    {"much", "mˈʌʧ"},
    {"music", "mjˈuzɪk"},
    {"must", "mˈʌst"},
    {"my", "mˈI"},
    {"name", "nˈAm"},
    {"natural", "nˈæʧɚəl"},
    {"near", "nˈɪɹ"},
    {"need", "nˈid"},
    {"never", "nˈɛvɚ"},
    {"new", "njˈu"},
    {"next", "nˈɛkst"},
    {"nice", "nˈIs"},
    {"night", "nˈIt"},
    {"nine", "nˈIn"},
    {"nineteen", "nIntˈin"},
    {"ninety", "nˈInɾi"},
    {"no", "nˈO"},
    {"not", "nˈɑt"},
    {"nothing", "nˈʌθɪŋ"},
    {"now", "nˈW"},
    {"number", "nˈʌmbɚ"},
    {"of", "ʌv"},
    {"off", "ˈɔf"},
    {"often", "ˈɔfən"},
    {"old", "ˈOld"},
    {"on", "ɑn"},
    {"once", "wˈʌns"},
    {"one", "wˈʌn"},
    {"only", "ˈOnli"},
    {"open", "ˈOpən"},
    {"or", "ɔɹ"},
    {"order", "ˈɔɹdɚ"},
    {"other", "ˈʌðɚ"},
    {"our", "ˈWɚ"},
    {"out", "ˈWt"},
    {"over", "ˈOvɚ"},
    {"own", "ˈOn"},
    {"part", "pˈɑɹt"},
    {"people", "pˈipəl"},
    {"person", "pˈɜɹsən"},
    {"place", "pˈlAs"},
    {"plan", "plˈæn"},
    {"play", "plˈA"},
    {"please", "plˈiz"},
    {"point", "pˈYnt"},
    {"port", "pˈɔɹt"},
    {"possible", "pˈɑsəbəl"},
    {"power", "pˈWɚ"},
    {"present", "pɹˈɛzənt"},
    {"problem", "pɹˈɑbləm"},
    {"program", "pɹˈOɡɹæm"},
    {"public", "pˈʌblɪk"},
    {"put", "pˈʊt"},
    {"question", "kwˈɛsʧən"},
    {"quick", "kwˈɪk"},
    {"quite", "kwˈIt"},
    {"read", "ɹˈid"},
    {"ready", "ɹˈɛdi"},
    {"real", "ɹˈil"},
    {"really", "ɹˈɪli"},
    {"reason", "ɹˈizən"},
    {"red", "ɹˈɛd"},
    {"remember", "ɹɪmˈɛmbɚ"},
    {"right", "ɹˈIt"},
    {"room", "ɹˈum"},
    {"run", "ɹˈʌn"},
    {"runtime", "ɹˈʌntIm"},
    {"said", "sˈɛd"},
    {"same", "sˈAm"},
    {"saw", "sˈɔ"},
    {"say", "sˈA"},
    {"says", "sˈɛz"},
    {"school", "skˈul"},
    {"science", "sˈIəns"},
    {"second", "sˈɛkənd"},
    {"see", "sˈi"},
    {"seem", "sˈim"},
    {"seen", "sˈin"},
    {"sentence", "sˈɛntəns"},
    {"service", "sˈɜɹvəs"},
    {"set", "sˈɛt"},
    {"seven", "sˈɛvən"},
    {"seventeen", "sɛvəntˈin"},
    {"seventy", "sˈɛvənti"},
    {"several", "sˈɛvɚəl"},
    {"she", "ʃi"},
    {"she's", "ʃˈiz"},
    {"short", "ʃˈɔɹt"},
    {"should", "ʃˈʊd"},
    {"shouldn't", "ʃˈʊdənt"},
    {"show", "ʃˈO"},
    {"side", "sˈId"},
    {"simple", "sˈɪmpəl"},
    {"since", "sˈɪns"},
    {"six", "sˈɪks"},
    {"sixteen", "sɪkstˈin"},
    {"sixty", "sˈɪksti"},
    {"sky", "skˈI"},
    {"small", "smˈɔl"},
    {"so", "sˈO"},
    {"some", "sˈʌm"},
    {"someone", "sˈʌmwʌn"},
    {"something", "sˈʌmθɪŋ"},
    {"sometimes", "sˈʌmtImz"},
    {"sound", "sˈWnd"},
    {"speak", "spˈik"},
    {"speech", "spˈiʧ"},
    {"speed", "spˈid"},
    {"start", "stˈɑɹt"},
    {"state", "stˈAt"},
    {"still", "stˈɪl"},
    {"stop", "stˈɑp"},
    {"story", "stˈɔɹi"},
    {"study", "stˈʌdi"},
    {"such", "sˈʌʧ"},
    {"sure", "ʃˈʊɹ"},
    {"synthesis", "sˈɪnθəsəs"},
    {"system", "sˈɪstəm"},
    {"take", "tˈAk"},
    {"talk", "tˈɔk"},
    {"television", "tˈɛləvˌɪʒən"},
    {"tell", "tˈɛl"},
    {"ten", "tˈɛn"},
    {"test", "tˈɛst"},
    {"testing", "tˈɛstɪŋ"},
    {"text", "tˈɛkst"},
    {"than", "ðæn"},
    {"thank", "θˈæŋk"},
    {"thanks", "θˈæŋks"},
    {"that", "ðæt"},
    {"that's", "ðˈæts"},
    {"the", "ðə"},
    {"their", "ðˈɛɹ"},
    {"them", "ðɛm"},
    {"then", "ðˈɛn"},
    {"there", "ðˈɛɹ"},
    {"there's", "ðˈɛɹz"},
    {"these", "ðˈiz"},
    {"they", "ðˈA"},
    {"they're", "ðˈɛɹ"},
    {"thing", "θˈɪŋ"},
    {"think", "θˈɪŋk"},
    {"thirteen", "θɜɹtˈin"},
    {"thirty", "θˈɜɹɾi"},
    {"this", "ðˈɪs"},
    {"those", "ðˈOz"},
    {"though", "ðˈO"},
    {"thought", "θˈɔt"},
    {"thousand", "θˈWzənd"},
    {"three", "θɹˈi"},
    {"through", "θɹˈu"},
    {"time", "tˈIm"},
    {"to", "tu"},
    {"today", "tədˈA"},
    {"together", "təɡˈɛðɚ"},
    {"told", "tˈOld"},
    {"too", "tˈu"},
    {"took", "tˈʊk"},
    {"top", "tˈɑp"},
    {"toward", "tˈɔɹd"},
    {"true", "tɹˈu"},
    {"try", "tɹˈI"},
    {"tuned", "tˈund"},
    {"turn", "tˈɜɹn"},
    {"twelve", "twˈɛlv"},
    {"twenty", "twˈɛnti"},
    {"two", "tˈu"},
    {"under", "ˈʌndɚ"},
    {"understand", "ˌʌndɚstˈænd"},
    {"until", "əntˈɪl"},
    {"up", "ˈʌp"},
    {"us", "ʌs"},
    {"use", "jˈuz"},
    {"used", "jˈuzd"},
    {"user", "jˈuzɚ"},
    {"using", "jˈuzɪŋ"},
    {"very", "vˈɛɹi"},
    {"voice", "vˈYs"},
    {"wait", "wˈAt"},
    {"walk", "wˈɔk"},
    {"want", "wˈɑnt"},
    {"war", "wˈɔɹ"},
    {"was", "wʌz"},
    {"wasn't", "wˈʌzənt"},
    {"watch", "wˈɑʧ"},
    {"water", "wˈɔɾɚ"},
    {"way", "wˈA"},
    {"we", "wi"},
    {"we're", "wˈɪɹ"},
    {"we've", "wˈiv"},
    {"weather", "wˈɛðɚ"},
    {"week", "wˈik"},
    {"welcome", "wˈɛlkəm"},
    {"well", "wˈɛl"},
    {"went", "wˈɛnt"},
    {"were", "wɚ"},
    {"what", "wˈʌt"},
    {"what's", "wˈʌts"},
    {"when", "wˈɛn"},
    {"where", "wˈɛɹ"},
    {"which", "wˈɪʧ"},
    {"while", "wˈIl"},
    {"white", "wˈIt"},
    {"who", "hˈu"},
    {"whole", "hˈOl"},
    {"why", "wˈI"},
    {"will", "wɪl"},
    {"with", "wɪð"},
    {"without", "wɪðˈWt"},
    {"woman", "wˈʊmən"},
    {"women", "wˈɪmən"},
    {"won't", "wˈOnt"},
    {"word", "wˈɜɹd"},
    {"work", "wˈɜɹk"},
    {"world", "wˈɜɹld"},
    {"would", "wˈʊd"},
    {"wouldn't", "wˈʊdənt"},
    {"write", "ɹˈIt"},
    {"year", "jˈɪɹ"},
    {"yes", "jˈɛs"},
    {"yet", "jˈɛt"},
    {"you", "ju"},
    {"you'll", "jˈul"},
    {"you're", "jˈʊɹ"},
    {"you've", "jˈuv"},
    {"young", "jˈʌŋ"},
    {"your", "jˈɔɹ"},
    {"zero", "zˈɪɹO"},
});

static_assert(std::ranges::is_sorted(kUsLexicon, {}, &LexEntry::word),
              "kUsLexicon must remain sorted for std::lower_bound");

const LexEntry* LookupLexicon(std::string_view word) {
  auto it = std::lower_bound(kUsLexicon.begin(), kUsLexicon.end(), word,
                             [](const LexEntry& e, std::string_view key) { return e.word < key; });
  if (it != kUsLexicon.end() && it->word == word) return &*it;
  return nullptr;
}

bool IsVowelChar(char c) {
  return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

// Rule-based English letter-to-sound fallback for OOV words.
std::string RuleBasedEnglishWord(std::string_view w) {
  if (w.empty()) return {};
  std::string out;
  const std::size_t n = w.size();
  // Detect silent trailing 'e' (CVCe pattern, e.g. "bake", "note", "line").
  const bool has_magic_e = n >= 3 && w.back() == 'e' && !IsVowelChar(w[n - 2]) &&
                           IsVowelChar(w[n - 3]) && w[n - 2] != 'l';
  std::size_t i = 0;
  bool stressed = false;
  auto emit_vowel = [&](std::string_view v) {
    if (!stressed) {
      out.append("ˈ");
      stressed = true;
    }
    out.append(v);
  };
  while (i < n) {
    const std::string_view rem = w.substr(i);
    // Common suffixes.
    if (rem == "tion" || rem == "sion") {
      out.append(rem[0] == 't' ? "ʃən" : "ʒən");
      break;
    }
    if (rem == "ious" || rem == "eous") {
      out.append("iəs");
      break;
    }
    if (rem == "ous") {
      out.append("əs");
      break;
    }
    if (rem == "ment") {
      out.append("mənt");
      break;
    }
    if (rem == "ness") {
      out.append("nəs");
      break;
    }
    if (rem == "able" || rem == "ible") {
      out.append("əbəl");
      break;
    }
    if (rem == "ing" && i > 0) {
      out.append("ɪŋ");
      break;
    }
    if (rem == "le" && i >= 2 && !IsVowelChar(w[i - 1])) {
      out.append("əl");
      break;
    }
    // Trigraphs.
    if (rem.starts_with("igh")) {
      emit_vowel("I");
      i += 3;
      continue;
    }
    if (rem.starts_with("tch")) {
      out.append("ʧ");
      i += 3;
      continue;
    }
    if (rem.starts_with("dge")) {
      out.append("ʤ");
      i += 3;
      continue;
    }
    // Consonant digraphs.
    if (rem.starts_with("sh")) {
      out.append("ʃ");
      i += 2;
      continue;
    }
    if (rem.starts_with("ch")) {
      out.append("ʧ");
      i += 2;
      continue;
    }
    if (rem.starts_with("th")) {
      out.append("θ");
      i += 2;
      continue;
    }
    if (rem.starts_with("ph")) {
      out.append("f");
      i += 2;
      continue;
    }
    if (rem.starts_with("wh")) {
      out.append("w");
      i += 2;
      continue;
    }
    if (rem.starts_with("ng")) {
      out.append("ŋ");
      i += 2;
      continue;
    }
    if (rem.starts_with("ck")) {
      out.append("k");
      i += 2;
      continue;
    }
    if (rem.starts_with("qu")) {
      out.append("kw");
      i += 2;
      continue;
    }
    if (i == 0 && (rem.starts_with("kn") || rem.starts_with("gn"))) {
      out.append("n");
      i += 2;
      continue;
    }
    if (i == 0 && rem.starts_with("wr")) {
      out.append("ɹ");
      i += 2;
      continue;
    }
    if (rem.starts_with("gh")) {
      if (i == 0) out.append("ɡ");
      i += 2;
      continue;
    }
    // Vowel digraphs & r-controlled vowels.
    if (rem.starts_with("ee") || rem.starts_with("ea")) {
      emit_vowel("i");
      i += 2;
      continue;
    }
    if (rem.starts_with("oo")) {
      emit_vowel("u");
      i += 2;
      continue;
    }
    if (rem.starts_with("ou") || rem.starts_with("ow")) {
      emit_vowel("W");
      i += 2;
      continue;
    }
    if (rem.starts_with("oi") || rem.starts_with("oy")) {
      emit_vowel("Y");
      i += 2;
      continue;
    }
    if (rem.starts_with("ai") || rem.starts_with("ay")) {
      emit_vowel("A");
      i += 2;
      continue;
    }
    if (rem.starts_with("au") || rem.starts_with("aw")) {
      emit_vowel("ɔ");
      i += 2;
      continue;
    }
    if (rem.starts_with("oa") || rem.starts_with("oe")) {
      emit_vowel("O");
      i += 2;
      continue;
    }
    if (rem.starts_with("ue") || rem.starts_with("ew")) {
      emit_vowel("u");
      i += 2;
      continue;
    }
    if (rem.starts_with("ie")) {
      emit_vowel("i");
      i += 2;
      continue;
    }
    if (rem.starts_with("ar")) {
      emit_vowel("ɑɹ");
      i += 2;
      continue;
    }
    if (rem.starts_with("or")) {
      emit_vowel("ɔɹ");
      i += 2;
      continue;
    }
    if (rem.starts_with("er") || rem.starts_with("ir") || rem.starts_with("ur")) {
      emit_vowel(stressed ? "ɚ" : "ɜɹ");
      i += 2;
      continue;
    }
    // Silent final 'e'.
    if (i == n - 1 && w[i] == 'e' && n >= 3 && stressed) {
      ++i;
      continue;
    }
    const char c = w[i];
    const char next = (i + 1 < n) ? w[i + 1] : '\0';
    // Skip doubled consonants.
    if (!IsVowelChar(c) && c == next) {
      ++i;
      continue;
    }
    const bool long_v = has_magic_e && i == n - 3;
    switch (c) {
      case 'a':
        emit_vowel(long_v ? "A" : "æ");
        break;
      case 'e':
        emit_vowel(long_v ? "i" : "ɛ");
        break;
      case 'i':
        emit_vowel(long_v ? "I" : "ɪ");
        break;
      case 'o':
        emit_vowel(long_v ? "O" : "ɑ");
        break;
      case 'u':
        emit_vowel(long_v ? "ju" : "ʌ");
        break;
      case 'y':
        if (i == 0) {
          out.append("j");
        } else if (i == n - 1) {
          emit_vowel(n <= 3 ? "I" : "i");
        } else {
          emit_vowel("ɪ");
        }
        break;
      case 'c':
        out.append((next == 'e' || next == 'i' || next == 'y') ? "s" : "k");
        break;
      case 'g':
        out.append((next == 'e' || next == 'i' || next == 'y') ? "ʤ" : "ɡ");
        break;
      case 'j':
        out.append("ʤ");
        break;
      case 'q':
        out.append("k");
        break;
      case 'r':
        out.append("ɹ");
        break;
      case 'x':
        out.append("ks");
        break;
      case 'b':
      case 'd':
      case 'f':
      case 'h':
      case 'k':
      case 'l':
      case 'm':
      case 'n':
      case 'p':
      case 's':
      case 't':
      case 'v':
      case 'w':
      case 'z':
        out.push_back(c);
        break;
      default:
        break;
    }
    ++i;
  }
  return out;
}

std::string PluralSuffix(std::string_view stem_ipa) {
  if (stem_ipa.ends_with("s") || stem_ipa.ends_with("z") || stem_ipa.ends_with("ʃ") ||
      stem_ipa.ends_with("ʒ") || stem_ipa.ends_with("ʧ") || stem_ipa.ends_with("ʤ"))
    return "ᵻz";
  if (stem_ipa.ends_with("p") || stem_ipa.ends_with("t") || stem_ipa.ends_with("k") ||
      stem_ipa.ends_with("f") || stem_ipa.ends_with("θ"))
    return "s";
  return "z";
}

std::string PastSuffix(std::string_view stem_ipa) {
  if (stem_ipa.ends_with("t") || stem_ipa.ends_with("d") || stem_ipa.ends_with("ɾ")) return "ᵻd";
  if (stem_ipa.ends_with("p") || stem_ipa.ends_with("k") || stem_ipa.ends_with("f") ||
      stem_ipa.ends_with("s") || stem_ipa.ends_with("ʃ") || stem_ipa.ends_with("ʧ") ||
      stem_ipa.ends_with("θ"))
    return "t";
  return "d";
}

std::string G2pWord(std::string_view raw, bool british) {
  const std::string w = LowerAscii(raw);
  if (w.empty()) return {};
  auto adapt = [&](std::string ipa) {
    if (british) {
      // Basic US -> GB vowel adaptation (O -> Q, ɾ -> t).
      std::string gb;
      gb.reserve(ipa.size());
      for (std::size_t i = 0; i < ipa.size();) {
        const auto ch = NextUtf8(ipa, i);
        if (ch == "O") {
          gb.append("Q");
        } else if (ch == "ɾ") {
          gb.append("t");
        } else {
          gb.append(ch);
        }
      }
      return gb;
    }
    return ipa;
  };

  if (const auto* e = LookupLexicon(w)) return adapt(std::string(e->ipa));

  // Possessive 's.
  if (w.size() > 2 && w.ends_with("'s")) {
    const std::string base = G2pWord(w.substr(0, w.size() - 2), british);
    return base + PluralSuffix(base);
  }
  // Regular morphological inflections over lexicon stems.
  if (w.size() > 3 && w.ends_with("ies")) {
    if (const auto* e = LookupLexicon(w.substr(0, w.size() - 3) + "y")) {
      std::string s = adapt(std::string(e->ipa));
      return s + "z";
    }
  }
  if (w.size() > 2 && w.ends_with("es")) {
    if (const auto* e = LookupLexicon(w.substr(0, w.size() - 2))) {
      std::string s = adapt(std::string(e->ipa));
      return s + PluralSuffix(s);
    }
  }
  if (w.size() > 2 && w.ends_with("s") && !w.ends_with("ss")) {
    if (const auto* e = LookupLexicon(w.substr(0, w.size() - 1))) {
      std::string s = adapt(std::string(e->ipa));
      return s + PluralSuffix(s);
    }
  }
  if (w.size() > 3 && w.ends_with("ed")) {
    if (const auto* e = LookupLexicon(w.substr(0, w.size() - 2))) {
      std::string s = adapt(std::string(e->ipa));
      return s + PastSuffix(s);
    }
    if (const auto* e = LookupLexicon(w.substr(0, w.size() - 1))) {
      std::string s = adapt(std::string(e->ipa));
      return s + PastSuffix(s);
    }
  }
  if (w.size() > 4 && w.ends_with("ing")) {
    if (const auto* e = LookupLexicon(w.substr(0, w.size() - 3))) {
      return adapt(std::string(e->ipa)) + "ɪŋ";
    }
    if (const auto* e = LookupLexicon(w.substr(0, w.size() - 3) + "e")) {
      return adapt(std::string(e->ipa)) + "ɪŋ";
    }
  }
  if (w.size() > 3 && w.ends_with("ly")) {
    if (const auto* e = LookupLexicon(w.substr(0, w.size() - 2))) {
      return adapt(std::string(e->ipa)) + "li";
    }
  }
  return adapt(RuleBasedEnglishWord(w));
}

std::string NumberToWords(std::uint64_t n) {
  static constexpr std::array<std::string_view, 20> kOnes{
      "zero",     "one",      "two",      "three",   "four",    "five",    "six",
      "seven",    "eight",    "nine",     "ten",     "eleven",  "twelve",  "thirteen",
      "fourteen", "fifteen",  "sixteen",  "seventeen", "eighteen", "nineteen"};
  static constexpr std::array<std::string_view, 10> kTens{
      "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
  if (n < 20) return std::string(kOnes[n]);
  if (n < 100) {
    std::string s(kTens[n / 10]);
    if (n % 10 != 0) s += " " + std::string(kOnes[n % 10]);
    return s;
  }
  if (n < 1000) {
    std::string s = std::string(kOnes[n / 100]) + " hundred";
    if (n % 100 != 0) s += " " + NumberToWords(n % 100);
    return s;
  }
  static constexpr std::array<std::pair<std::uint64_t, std::string_view>, 6> kScales{{
      {1000000000000000000ULL, "quintillion"},
      {1000000000000000ULL, "quadrillion"},
      {1000000000000ULL, "trillion"},
      {1000000000ULL, "billion"},
      {1000000ULL, "million"},
      {1000ULL, "thousand"},
  }};
  for (const auto& [scale, name] : kScales) {
    if (n >= scale) {
      std::string s = NumberToWords(n / scale) + " " + std::string(name);
      if (n % scale != 0) s += " " + NumberToWords(n % scale);
      return s;
    }
  }
  return std::string(kOnes[n]);
}

std::uint16_t ReadLe16(const unsigned char* p) {
  return static_cast<std::uint16_t>(static_cast<unsigned>(p[0]) |
                                    (static_cast<unsigned>(p[1]) << 8U));
}
std::uint32_t ReadLe32(const unsigned char* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
         (static_cast<std::uint32_t>(p[2]) << 16U) | (static_cast<std::uint32_t>(p[3]) << 24U);
}

// PyTorch F.interpolate(..., mode='linear', align_corners=False) on 1D signal.
}  // namespace

std::expected<KokoroVocab, std::string> ReadKokoroVocab(std::string_view config_json) {
  auto doc = base::json::Parse(config_json);
  if (!doc || !doc->root().is_object())
    return std::unexpected("kokoro config.json is not a JSON object");
  const auto root = doc->root();
  KokoroVocab out;
  if (const auto nt = root.find("n_token"); nt && nt->int64() && *nt->int64() > 0) {
    out.n_token = static_cast<std::uint32_t>(*nt->int64());
  }
  if (const auto pb = root.find("plbert"); pb && pb->is_object()) {
    if (const auto mp = pb->find("max_position_embeddings"); mp && mp->int64() && *mp->int64() >= 4) {
      out.max_position_embeddings = static_cast<std::uint32_t>(*mp->int64());
    }
  }
  const auto vocab = root.find("vocab");
  if (!vocab || !vocab->is_object())
    return std::unexpected("kokoro config.json has no vocab object");
  for (std::size_t i = 0; i < vocab->size(); ++i) {
    const auto k = vocab->key(i);
    const auto v = vocab->member(i);
    if (!v.int64() || *v.int64() <= 0 || std::cmp_greater_equal(*v.int64(), out.n_token))
      return std::unexpected("kokoro vocab entry has out-of-range token id");
    out.char_to_id.emplace(std::string(k), static_cast<std::int32_t>(*v.int64()));
  }
  if (out.char_to_id.empty()) return std::unexpected("kokoro vocab is empty");
  return out;
}

std::expected<bool, std::string> KokoroSelectEnglishDialect(std::string_view language,
                                                            std::string_view voice) {
  const std::string lang = LowerAscii(language);
  if (lang == "a" || lang == "en" || lang == "en-us" || lang == "en_us" || lang == "american" ||
      lang == "english") {
    return false;
  }
  if (lang == "b" || lang == "en-gb" || lang == "en_gb" || lang == "british") {
    return true;
  }
  if (lang.empty() || lang == "auto") {
    const std::string v = LowerAscii(voice);
    if (!v.empty() && v[0] == 'a') return false;
    if (!v.empty() && v[0] == 'b') return true;
    return std::unexpected(std::format(
        "voice '{}' requires non-English G2P; Kokoro native G2P currently supports English only "
        "(a*/b* voices or language 'en'/'en-us'/'en-gb')",
        voice));
  }
  return std::unexpected(std::format(
      "unsupported language '{}': Kokoro native G2P currently supports English only "
      "('en', 'en-us', 'en-gb', 'a', 'b')",
      language));
}

std::string KokoroEnglishG2p(std::string_view text, bool british) {
  std::string out;
  const std::size_t n = text.size();
  std::size_t i = 0;
  auto push_space = [&]() {
    if (!out.empty() && out.back() != ' ') out.push_back(' ');
  };
  while (i < n) {
    const unsigned char ch = static_cast<unsigned char>(text[i]);
    if (std::isspace(ch)) {
      push_space();
      ++i;
      continue;
    }
    if (std::isalpha(ch)) {
      const std::size_t start = i;
      while (i < n && (std::isalpha(static_cast<unsigned char>(text[i])) ||
                       (text[i] == '\'' && i + 1 < n &&
                        std::isalpha(static_cast<unsigned char>(text[i + 1]))))) {
        ++i;
      }
      const std::string ipa = G2pWord(text.substr(start, i - start), british);
      if (!ipa.empty()) {
        if (!out.empty() && out.back() != ' ' && out.back() != '(' && out.back() != '"')
          out.push_back(' ');
        out.append(ipa);
      }
      continue;
    }
    if (std::isdigit(ch)) {
      const std::size_t start = i;
      while (i < n && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
      std::uint64_t val = 0;
      for (std::size_t k = start; k < i; ++k) {
        if (val < 1000000000ULL) val = (val * 10) + static_cast<std::uint64_t>(text[k] - '0');
      }
      const std::string words = NumberToWords(val);
      const std::string num_ipa = KokoroEnglishG2p(words, british);
      if (!num_ipa.empty()) {
        if (!out.empty() && out.back() != ' ') out.push_back(' ');
        out.append(num_ipa);
      }
      continue;
    }
    if (ch == '.' || ch == ',' || ch == '!' || ch == '?' || ch == ';' || ch == ':' || ch == '(' ||
        ch == ')' || ch == '"') {
      out.push_back(static_cast<char>(ch));
      ++i;
      continue;
    }
    // Preserve UTF-8 punctuation present in Kokoro's vocab (—, …, “, ”).
    const auto utf8 = NextUtf8(text, i);
    if (utf8 == "—" || utf8 == "…" || utf8 == "“" || utf8 == "”") {
      out.append(utf8);
    } else if (utf8 == "-") {
      push_space();
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

std::expected<std::vector<KokoroPhonemeChunk>, std::string> KokoroChunkPhonemes(
    std::string_view phonemes, const KokoroVocab& vocab, std::uint32_t max_phonemes) {
  if (max_phonemes == 0 || max_phonemes + 2 > vocab.max_position_embeddings) {
    return std::unexpected("invalid Kokoro max_phonemes bound");
  }
  // Extract valid UTF-8 phoneme symbols and their IDs.
  struct Sym {
    std::string text;
    std::int32_t id = 0;
  };
  std::vector<Sym> syms;
  for (std::size_t i = 0; i < phonemes.size();) {
    const auto ch = NextUtf8(phonemes, i);
    const auto it = vocab.char_to_id.find(std::string(ch));
    if (it != vocab.char_to_id.end()) {
      syms.push_back({.text = std::string(ch), .id = it->second});
    }
  }
  if (syms.empty()) {
    return std::unexpected("input produced no Kokoro phoneme tokens");
  }

  std::vector<KokoroPhonemeChunk> chunks;
  std::size_t start = 0;
  while (start < syms.size()) {
    // Trim leading spaces.
    while (start < syms.size() && syms[start].text == " ") ++start;
    if (start >= syms.size()) break;
    std::size_t end = std::min(syms.size(), start + max_phonemes);
    if (end < syms.size()) {
      // Waterfall split: sentence punctuation, then clause punctuation, then space.
      std::size_t split = 0;
      for (const std::string_view group : {"!.?…", ":;", ",—", " "}) {
        for (std::size_t j = end; j > start; --j) {
          if (group.find(syms[j - 1].text) != std::string_view::npos) {
            split = j;
            break;
          }
        }
        if (split > start) break;
      }
      if (split > start) end = split;
    }
    while (end > start && syms[end - 1].text == " ") --end;
    if (end == start) {
      ++start;
      continue;
    }
    KokoroPhonemeChunk chunk;
    chunk.phoneme_count = static_cast<std::uint32_t>(end - start);
    chunk.input_ids.reserve(chunk.phoneme_count + 2);
    chunk.input_ids.push_back(0);
    for (std::size_t j = start; j < end; ++j) {
      chunk.phonemes.append(syms[j].text);
      chunk.input_ids.push_back(syms[j].id);
    }
    chunk.input_ids.push_back(0);
    chunks.push_back(std::move(chunk));
    start = end;
  }
  if (chunks.empty()) return std::unexpected("input produced no non-empty Kokoro phoneme chunks");
  return chunks;
}

// Minimal fail-closed validator for a PyTorch voice .pt `data.pkl` pickle:
// confirms `_rebuild_tensor_v2`, `FloatStorage`, storage key "0", element count
// 130560, storage_offset == 0, shape (510, 1, 256), and contiguous strides
// (256, 256, 1) without executing or trusting arbitrary pickle graphs.
std::expected<void, std::string> ValidateKokoroVoicePickle(std::string_view pkl,
                                                           std::uint32_t expected_floats) {
  constexpr std::size_t kMaxPickleBytes = 4096;
  if (pkl.empty() || pkl.size() > kMaxPickleBytes)
    return std::unexpected("voice .pt data.pkl size out of bounds");
  if (pkl.find("torch._utils\n_rebuild_tensor_v2\n") == std::string_view::npos)
    return std::unexpected("voice .pt data.pkl does not use torch._utils._rebuild_tensor_v2");
  if (pkl.find("torch\nFloatStorage\n") == std::string_view::npos)
    return std::unexpected("voice .pt data.pkl is not a FloatStorage (F32) tensor");

  // Parse the sequence of integer opcodes after BINPERSID ('Q') in protocol 2+:
  // storage_offset, size (510, 1, 256), stride (256, 256, 1).
  const auto* u = reinterpret_cast<const unsigned char*>(pkl.data());
  const std::size_t n = pkl.size();
  // Also verify the storage element count before BINPERSID.
  const std::size_t q_pos = pkl.find('Q');
  if (q_pos == std::string_view::npos)
    return std::unexpected("voice .pt data.pkl lacks BINPERSID storage record");
  // Check storage element count appears as BININT immediately before 't' / 'q' / 'Q'.
  bool found_numel = false;
  for (std::size_t i = 0; i + 5 <= q_pos; ++i) {
    if (u[i] == 'J') {
      const auto v = ReadLe32(u + i + 1);
      if (v == expected_floats) found_numel = true;
    }
  }
  if (!found_numel)
    return std::unexpected("voice .pt data.pkl storage length does not match 510x1x256");

  std::vector<std::int64_t> ints;
  std::size_t pos = q_pos + 1;
  while (pos < n && ints.size() < 7) {
    const unsigned char op = u[pos++];
    if (op == 'K') {  // BININT1
      if (pos + 1 > n) return std::unexpected("voice .pt data.pkl truncated BININT1");
      ints.push_back(static_cast<std::int64_t>(u[pos]));
      pos += 1;
    } else if (op == 'M') {  // BININT2
      if (pos + 2 > n) return std::unexpected("voice .pt data.pkl truncated BININT2");
      ints.push_back(static_cast<std::int64_t>(ReadLe16(u + pos)));
      pos += 2;
    } else if (op == 'J') {  // BININT (signed 32-bit LE)
      if (pos + 4 > n) return std::unexpected("voice .pt data.pkl truncated BININT");
      ints.push_back(static_cast<std::int64_t>(static_cast<std::int32_t>(ReadLe32(u + pos))));
      pos += 4;
    } else if (op == 'q') {  // BINPUT (1-byte memo)
      if (pos + 1 > n) return std::unexpected("voice .pt data.pkl truncated BINPUT");
      pos += 1;
    } else if (op == 'r') {  // LONG_BINPUT (4-byte memo)
      if (pos + 4 > n) return std::unexpected("voice .pt data.pkl truncated LONG_BINPUT");
      pos += 4;
    } else if (op == 0x87 || op == '(' || op == 't' || op == 0x94) {
      // TUPLE3, MARK, TUPLE, MEMOIZE — structural tuple framing, no payload.
    } else {
      break;
    }
  }
  if (ints.size() < 7)
    return std::unexpected("voice .pt data.pkl missing offset/shape/stride metadata");
  if (ints[0] != 0)
    return std::unexpected(std::format("voice .pt data.pkl non-zero storage_offset {}", ints[0]));
  if (ints[1] != static_cast<std::int64_t>(kKokoroVoiceRows) || ints[2] != 1 ||
      ints[3] != static_cast<std::int64_t>(kKokoroStyleDim)) {
    return std::unexpected(std::format("voice .pt data.pkl shape ({}, {}, {}) != (510, 1, 256)",
                                       ints[1], ints[2], ints[3]));
  }
  if (ints[4] != static_cast<std::int64_t>(kKokoroStyleDim) ||
      ints[5] != static_cast<std::int64_t>(kKokoroStyleDim) || ints[6] != 1) {
    return std::unexpected("voice .pt data.pkl tensor is not row-major contiguous");
  }
  return {};
}

std::expected<std::vector<float>, std::string> KokoroParseVoicePt(std::string_view bytes) {
  constexpr std::size_t kExpectedFloats = std::size_t{kKokoroVoiceRows} * kKokoroStyleDim;
  constexpr std::size_t kExpectedBytes = kExpectedFloats * sizeof(float);
  const auto* p = reinterpret_cast<const unsigned char*>(bytes.data());
  const std::size_t n = bytes.size();
  // Locate End-of-Central-Directory (PK\x05\x06).
  if (n < 22) return std::unexpected("voice .pt file is too short to be a ZIP archive");
  std::size_t eocd = n;
  const std::size_t min_pos = n > 65557 ? n - 65557 : 0;
  for (std::size_t pos = n - 22;; --pos) {
    if (p[pos] == 0x50 && p[pos + 1] == 0x4B && p[pos + 2] == 0x05 && p[pos + 3] == 0x06) {
      eocd = pos;
      break;
    }
    if (pos == min_pos) break;
  }
  if (eocd == n) return std::unexpected("voice .pt archive has no ZIP EOCD record");
  const std::uint16_t entries = ReadLe16(p + eocd + 10);
  const std::uint32_t cd_size = ReadLe32(p + eocd + 12);
  const std::uint32_t cd_off = ReadLe32(p + eocd + 16);
  const std::uint64_t cd_end = std::uint64_t{cd_off} + cd_size;
  if (cd_end > n) return std::unexpected("voice .pt ZIP central directory out of bounds");

  const auto read_entry = [&](std::uint16_t method, std::uint32_t comp_size,
                              std::uint32_t uncomp_size, std::uint32_t local_off,
                              std::string_view label) -> std::expected<std::string_view, std::string> {
    if (method != 0)
      return std::unexpected(std::format("voice .pt {} entry must be stored uncompressed", label));
    if (comp_size != uncomp_size)
      return std::unexpected(std::format("voice .pt {} compressed/uncompressed sizes differ", label));
    if (std::uint64_t{local_off} + 30 > n)
      return std::unexpected(std::format("voice .pt {} local file header out of bounds", label));
    if (p[local_off] != 0x50 || p[local_off + 1] != 0x4B || p[local_off + 2] != 0x03 ||
        p[local_off + 3] != 0x04)
      return std::unexpected(std::format("voice .pt {} local header signature mismatch", label));
    const std::uint16_t lh_name = ReadLe16(p + local_off + 26);
    const std::uint16_t lh_extra = ReadLe16(p + local_off + 28);
    const std::uint64_t data_off = std::uint64_t{local_off} + 30 + lh_name + lh_extra;
    if (data_off + uncomp_size > n)
      return std::unexpected(std::format("voice .pt {} payload out of bounds", label));
    return bytes.substr(static_cast<std::size_t>(data_off), uncomp_size);
  };

  std::optional<std::string_view> data0;
  std::optional<std::string_view> data_pkl;
  std::optional<std::string_view> byteorder;

  std::uint64_t cursor = cd_off;
  for (std::uint16_t idx = 0; idx < entries; ++idx) {
    if (cursor + 46 > cd_end)
      return std::unexpected("voice .pt ZIP central directory truncated");
    if (p[cursor] != 0x50 || p[cursor + 1] != 0x4B || p[cursor + 2] != 0x01 || p[cursor + 3] != 0x02)
      return std::unexpected("voice .pt ZIP central directory signature mismatch");
    const std::uint16_t method = ReadLe16(p + cursor + 10);
    const std::uint32_t comp_size = ReadLe32(p + cursor + 20);
    const std::uint32_t uncomp_size = ReadLe32(p + cursor + 24);
    const std::uint16_t name_len = ReadLe16(p + cursor + 28);
    const std::uint16_t extra_len = ReadLe16(p + cursor + 30);
    const std::uint16_t comment_len = ReadLe16(p + cursor + 32);
    const std::uint32_t local_off = ReadLe32(p + cursor + 42);
    const std::uint64_t next = cursor + 46 + name_len + extra_len + comment_len;
    if (next > cd_end)
      return std::unexpected("voice .pt ZIP central directory entry out of bounds");
    const std::string_view name(bytes.data() + static_cast<std::size_t>(cursor) + 46, name_len);
    cursor = next;
    if (name.ends_with("/data/0") || name == "data/0") {
      auto payload = read_entry(method, comp_size, uncomp_size, local_off, "data/0");
      if (!payload) return std::unexpected(payload.error());
      if (payload->size() != kExpectedBytes)
        return std::unexpected(
            std::format("voice .pt data/0 size {} != expected {}", payload->size(), kExpectedBytes));
      data0 = *payload;
    } else if (name.ends_with("/data.pkl") || name == "data.pkl") {
      auto payload = read_entry(method, comp_size, uncomp_size, local_off, "data.pkl");
      if (!payload) return std::unexpected(payload.error());
      data_pkl = *payload;
    } else if (name.ends_with("/byteorder") || name == "byteorder") {
      auto payload = read_entry(method, comp_size, uncomp_size, local_off, "byteorder");
      if (!payload) return std::unexpected(payload.error());
      byteorder = *payload;
    }
  }
  if (!data0) return std::unexpected("voice .pt archive contains no data/0 tensor payload");
  if (!data_pkl) return std::unexpected("voice .pt archive contains no data.pkl metadata");
  if (byteorder && *byteorder != "little")
    return std::unexpected("voice .pt archive is not little-endian");
  if (auto ok = ValidateKokoroVoicePickle(*data_pkl, static_cast<std::uint32_t>(kExpectedFloats));
      !ok) {
    return std::unexpected(ok.error());
  }
  std::vector<float> out(kExpectedFloats);
  std::memcpy(out.data(), data0->data(), kExpectedBytes);
  for (float v : out) {
    if (!std::isfinite(v)) return std::unexpected("voice .pt contains non-finite float values");
  }
  return out;
}

namespace {

// Lightweight persistent worker pool for Kokoro CPU DSP (SineGen / ForwardStft)
// so steady-state requests pay zero pthread_create/join overhead. If a second
// concurrent request calls ParallelFor while the pool is busy, it falls back to
// running inline without blocking.
class DspPool {
 public:
  DspPool() {
    const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t n = std::min<std::size_t>(hw > 1 ? hw - 1 : 0, 10);
    workers_.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      workers_.emplace_back([this, i] { WorkerLoop(i); });
    }
  }
  ~DspPool() {
    {
      std::lock_guard lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  DspPool(const DspPool&) = delete;
  DspPool& operator=(const DspPool&) = delete;

  template <typename Fn>
  void ParallelFor(std::size_t count, Fn&& fn) {
    if (count <= 1 || workers_.empty()) {
      for (std::size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    std::unique_lock call_lock(call_mu_, std::try_to_lock);
    if (!call_lock.owns_lock()) {
      for (std::size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    const std::size_t active = std::min(count - 1, workers_.size());
    const std::size_t stride = active + 1;
    std::function<void(std::size_t)> task = [&](std::size_t worker_idx) {
      for (std::size_t i = worker_idx + 1; i < count; i += stride) fn(i);
    };
    {
      std::lock_guard lock(mu_);
      task_ = &task;
      active_workers_ = active;
      remaining_ = active;
      ++epoch_;
    }
    cv_.notify_all();
    for (std::size_t i = 0; i < count; i += stride) fn(i);
    std::unique_lock lock(mu_);
    done_cv_.wait(lock, [&] { return remaining_ == 0; });
    task_ = nullptr;
  }

 private:
  void WorkerLoop(std::size_t idx) {
    std::uint64_t seen = 0;
    for (;;) {
      const std::function<void(std::size_t)>* task = nullptr;
      {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_;
        if (idx < active_workers_) task = task_;
      }
      if (task != nullptr) {
        (*task)(idx);
        std::lock_guard lock(mu_);
        if (--remaining_ == 0) done_cv_.notify_one();
      }
    }
  }

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::vector<std::thread> workers_;
  const std::function<void(std::size_t)>* task_ = nullptr;
  std::size_t active_workers_ = 0;
  std::size_t remaining_ = 0;
  std::uint64_t epoch_ = 0;
  bool stop_ = false;
};

DspPool& SharedDspPool() {
  static DspPool pool;
  return pool;
}

}  // namespace

std::vector<float> KokoroSineGen(std::span<const float> f0, std::uint64_t seed, bool zero_noise) {
  constexpr float kSineAmp = 0.1F;
  constexpr float kNoiseStd = 0.003F;
  constexpr float kVoicedThreshold = 10.0F;
  constexpr std::size_t kScale = kKokoroUpsampleScale;
  constexpr std::size_t kHalfScale = kScale / 2;
  constexpr std::size_t kDim = kKokoroHarmonics;
  const std::size_t f0_len = f0.size();
  const std::size_t wav_len = f0_len * kScale;
  std::vector<float> out(wav_len * kDim, 0.0F);
  if (f0_len == 0) return out;

  const double two_pi_scale = 2.0 * std::numbers::pi * static_cast<double>(kScale);
  const double inv_scale = 1.0 / static_cast<double>(kScale);

  const auto run_harmonic = [&](std::size_t h) {
    std::uint64_t rng_state = seed ^ ((h + 1) * 0x9E3779B97F4A7C15ULL);
    const auto next_u64 = [&]() -> std::uint64_t {
      rng_state += 0x9E3779B97F4A7C15ULL;
      std::uint64_t z = rng_state;
      z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31U);
    };
    const auto next_uni = [&]() -> float {
      return static_cast<float>(next_u64() >> 40U) * (1.0F / 16777216.0F);
    };
    // Fast Marsaglia-polar Gaussian in float (no sin/cos, 1 log+sqrt per 2 samples).
    bool have_spare = false;
    float spare_norm = 0.0F;
    const auto next_norm = [&]() -> float {
      if (have_spare) {
        have_spare = false;
        return spare_norm;
      }
      float u = 0.0F, v = 0.0F, s = 0.0F;
      do {
        const std::uint64_t r = next_u64();
        u = (static_cast<float>(r & 0xFFFFFFU) * (2.0F / 16777216.0F)) - 1.0F;
        v = (static_cast<float>((r >> 24U) & 0xFFFFFFU) * (2.0F / 16777216.0F)) - 1.0F;
        s = (u * u) + (v * v);
      } while (s >= 1.0F || s == 0.0F);
      const float mul = std::sqrt((-2.0F * std::log(s)) / s);
      spare_norm = v * mul;
      have_spare = true;
      return u * mul;
    };

    std::vector<double> phase_down(f0_len, 0.0);
    const float mult = static_cast<float>(h + 1) / static_cast<float>(kKokoroSampleRate);
    double acc = 0.0;
    const float rand0 = (h > 0 && !zero_noise) ? next_uni() : 0.0F;
    for (std::size_t i = 0; i < f0_len; ++i) {
      const float r = std::fmod(f0[i] * mult, 1.0F);
      float r_pos = r < 0.0F ? r + 1.0F : r;
      if (f0_len == 1 && i == 0) r_pos += rand0;
      acc += static_cast<double>(r_pos);
      phase_down[i] = acc * two_pi_scale;
    }

    float* dst = out.data() + (h * wav_len);
    for (std::size_t i = 0; i < f0_len; ++i) {
      const bool voiced = f0[i] > kVoicedThreshold;
      const float noise_amp = voiced ? kNoiseStd : (kSineAmp / 3.0F);
      float* frame_dst = dst + (i * kScale);
      if (!voiced) {
        if (zero_noise) {
          std::fill_n(frame_dst, kScale, 0.0F);
        } else {
          for (std::size_t j = 0; j < kScale; ++j) frame_dst[j] = noise_amp * next_norm();
        }
        continue;
      }
      const auto emit_linear = [&](std::size_t j_begin, std::size_t j_end, double p0, double dp) {
        float s = static_cast<float>(std::sin(p0));
        float c = static_cast<float>(std::cos(p0));
        const float sdp = static_cast<float>(std::sin(dp));
        const float cdp = static_cast<float>(std::cos(dp));
        if (zero_noise) {
          for (std::size_t j = j_begin; j < j_end; ++j) {
            frame_dst[j] = s * kSineAmp;
            const float ns = (s * cdp) + (c * sdp);
            c = (c * cdp) - (s * sdp);
            s = ns;
          }
        } else {
          for (std::size_t j = j_begin; j < j_end; ++j) {
            frame_dst[j] = (s * kSineAmp) + (noise_amp * next_norm());
            const float ns = (s * cdp) + (c * sdp);
            c = (c * cdp) - (s * sdp);
            s = ns;
          }
        }
      };
      if (i == 0) {
        const float s0 = static_cast<float>(std::sin(phase_down[0])) * kSineAmp;
        if (zero_noise) {
          std::fill_n(frame_dst, kHalfScale, s0);
        } else {
          for (std::size_t j = 0; j < kHalfScale; ++j) frame_dst[j] = s0 + (noise_amp * next_norm());
        }
      } else {
        const double dp = (phase_down[i] - phase_down[i - 1]) * inv_scale;
        const double p0 = phase_down[i - 1] + ((static_cast<double>(kHalfScale) + 0.5) * dp);
        emit_linear(0, kHalfScale, p0, dp);
      }
      if (i + 1 >= f0_len) {
        const float s1 = static_cast<float>(std::sin(phase_down[f0_len - 1])) * kSineAmp;
        if (zero_noise) {
          std::fill_n(frame_dst + kHalfScale, kScale - kHalfScale, s1);
        } else {
          for (std::size_t j = kHalfScale; j < kScale; ++j)
            frame_dst[j] = s1 + (noise_amp * next_norm());
        }
      } else {
        const double dp = (phase_down[i + 1] - phase_down[i]) * inv_scale;
        const double p0 = phase_down[i] + (0.5 * dp);
        emit_linear(kHalfScale, kScale, p0, dp);
      }
    }
  };

  if (f0_len >= 16) {
    SharedDspPool().ParallelFor(kDim, run_harmonic);
  } else {
    for (std::size_t h = 0; h < kDim; ++h) run_harmonic(h);
  }
  return out;
}

std::vector<float> KokoroSineSource(std::span<const float> f0, std::uint64_t seed, bool zero_noise,
                                    std::span<const float, kKokoroHarmonics> weights, float bias) {
  constexpr float kSineAmp = 0.1F;
  constexpr float kNoiseStd = 0.003F;
  constexpr float kVoicedThreshold = 10.0F;
  constexpr std::size_t kScale = kKokoroUpsampleScale;
  constexpr std::size_t kHalfScale = kScale / 2;
  constexpr std::size_t kDim = kKokoroHarmonics;
  const std::size_t f0_len = f0.size();
  const std::size_t wav_len = f0_len * kScale;
  std::vector<float> out(wav_len, 0.0F);
  if (f0_len == 0) return out;

  const double two_pi_scale = 2.0 * std::numbers::pi * static_cast<double>(kScale);
  const double inv_scale = 1.0 / static_cast<double>(kScale);

  std::array<float, kDim> w_amp{};
  double w_sq = 0.0;
  for (std::size_t h = 0; h < kDim; ++h) {
    w_amp[h] = weights[h] * kSineAmp;
    w_sq += static_cast<double>(weights[h]) * static_cast<double>(weights[h]);
  }
  const float w_norm = static_cast<float>(std::sqrt(w_sq));

  // Precompute downsampled phase curves [kDim][f0_len] (~18 KB for a 3s clip).
  std::vector<double> phases(kDim * f0_len, 0.0);
  for (std::size_t h = 0; h < kDim; ++h) {
    double* ph = phases.data() + (h * f0_len);
    const float mult = static_cast<float>(h + 1) / static_cast<float>(kKokoroSampleRate);
    double acc = 0.0;
    float rand0 = 0.0F;
    if (h > 0 && !zero_noise) {
      std::uint64_t z = (seed ^ ((h + 1) * 0x9E3779B97F4A7C15ULL)) + 0x9E3779B97F4A7C15ULL;
      z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
      rand0 = static_cast<float>((z ^ (z >> 31U)) >> 40U) * (1.0F / 16777216.0F);
    }
    for (std::size_t i = 0; i < f0_len; ++i) {
      const float r = std::fmod(f0[i] * mult, 1.0F);
      float r_pos = r < 0.0F ? r + 1.0F : r;
      if (f0_len == 1 && i == 0) r_pos += rand0;
      acc += static_cast<double>(r_pos);
      ph[i] = acc * two_pi_scale;
    }
  }

  const float unvoiced_zero = std::tanh(bias);
  const std::size_t num_chunks = f0_len >= 16 ? std::min<std::size_t>(16, f0_len / 8) : 1;
  const auto run_chunk = [&](std::size_t chunk_idx) {
    const std::size_t i_begin = (f0_len * chunk_idx) / num_chunks;
    const std::size_t i_end = (f0_len * (chunk_idx + 1)) / num_chunks;
    std::uint64_t rng_state = seed ^ ((chunk_idx + 1) * 0x9E3779B97F4A7C15ULL);
    const auto next_u64 = [&]() -> std::uint64_t {
      rng_state += 0x9E3779B97F4A7C15ULL;
      std::uint64_t z = rng_state;
      z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31U);
    };
    bool have_spare = false;
    float spare_norm = 0.0F;
    const auto next_norm = [&]() -> float {
      if (have_spare) {
        have_spare = false;
        return spare_norm;
      }
      float u = 0.0F, v = 0.0F, s = 0.0F;
      do {
        const std::uint64_t r = next_u64();
        u = (static_cast<float>(r & 0xFFFFFFU) * (2.0F / 16777216.0F)) - 1.0F;
        v = (static_cast<float>((r >> 24U) & 0xFFFFFFU) * (2.0F / 16777216.0F)) - 1.0F;
        s = (u * u) + (v * v);
      } while (s >= 1.0F || s == 0.0F);
      const float mul = std::sqrt((-2.0F * std::log(s)) / s);
      spare_norm = v * mul;
      have_spare = true;
      return u * mul;
    };

    for (std::size_t i = i_begin; i < i_end; ++i) {
      const bool voiced = f0[i] > kVoicedThreshold;
      const float noise_scale = (voiced ? kNoiseStd : (kSineAmp / 3.0F)) * w_norm;
      float* frame_dst = out.data() + (i * kScale);
      if (!voiced) {
        if (zero_noise) {
          std::fill_n(frame_dst, kScale, unvoiced_zero);
        } else {
          for (std::size_t j = 0; j < kScale; ++j)
            frame_dst[j] = std::tanh(bias + (noise_scale * next_norm()));
        }
        continue;
      }
      const auto emit_half = [&](std::size_t j_begin, std::size_t j_end,
                                 const std::array<double, kDim>& p0,
                                 const std::array<double, kDim>& dp) {
        std::array<float, kDim> s{}, c{}, sdp{}, cdp{};
        for (std::size_t h = 0; h < kDim; ++h) {
          s[h] = static_cast<float>(std::sin(p0[h]));
          c[h] = static_cast<float>(std::cos(p0[h]));
          sdp[h] = static_cast<float>(std::sin(dp[h]));
          cdp[h] = static_cast<float>(std::cos(dp[h]));
        }
        for (std::size_t j = j_begin; j < j_end; ++j) {
          float acc = bias;
          for (std::size_t h = 0; h < kDim; ++h) {
            acc += w_amp[h] * s[h];
            const float ns = (s[h] * cdp[h]) + (c[h] * sdp[h]);
            c[h] = (c[h] * cdp[h]) - (s[h] * sdp[h]);
            s[h] = ns;
          }
          if (!zero_noise) acc += noise_scale * next_norm();
          frame_dst[j] = std::tanh(acc);
        }
      };

      if (i == 0) {
        float base0 = bias;
        for (std::size_t h = 0; h < kDim; ++h)
          base0 += w_amp[h] * static_cast<float>(std::sin(phases[h * f0_len]));
        if (zero_noise) {
          std::fill_n(frame_dst, kHalfScale, std::tanh(base0));
        } else {
          for (std::size_t j = 0; j < kHalfScale; ++j)
            frame_dst[j] = std::tanh(base0 + (noise_scale * next_norm()));
        }
      } else {
        std::array<double, kDim> p0{}, dp{};
        for (std::size_t h = 0; h < kDim; ++h) {
          const double* ph = phases.data() + (h * f0_len);
          dp[h] = (ph[i] - ph[i - 1]) * inv_scale;
          p0[h] = ph[i - 1] + ((static_cast<double>(kHalfScale) + 0.5) * dp[h]);
        }
        emit_half(0, kHalfScale, p0, dp);
      }
      if (i + 1 >= f0_len) {
        float base1 = bias;
        for (std::size_t h = 0; h < kDim; ++h)
          base1 += w_amp[h] * static_cast<float>(std::sin(phases[(h * f0_len) + (f0_len - 1)]));
        if (zero_noise) {
          std::fill_n(frame_dst + kHalfScale, kScale - kHalfScale, std::tanh(base1));
        } else {
          for (std::size_t j = kHalfScale; j < kScale; ++j)
            frame_dst[j] = std::tanh(base1 + (noise_scale * next_norm()));
        }
      } else {
        std::array<double, kDim> p0{}, dp{};
        for (std::size_t h = 0; h < kDim; ++h) {
          const double* ph = phases.data() + (h * f0_len);
          dp[h] = (ph[i + 1] - ph[i]) * inv_scale;
          p0[h] = ph[i] + (0.5 * dp[h]);
        }
        emit_half(kHalfScale, kScale, p0, dp);
      }
    }
  };

  if (num_chunks > 1) {
    SharedDspPool().ParallelFor(num_chunks, run_chunk);
  } else {
    run_chunk(0);
  }
  return out;
}

std::vector<float> KokoroHannWindow(std::uint32_t n) {
  std::vector<float> win(n, 0.0F);
  for (std::uint32_t i = 0; i < n; ++i) {
    win[i] = static_cast<float>(
        0.5 * (1.0 - std::cos(2.0 * std::numbers::pi * static_cast<double>(i) /
                              static_cast<double>(n))));
  }
  return win;
}

std::vector<float> KokoroForwardStft(std::span<const float> har_source, std::uint32_t n_fft,
                                     std::uint32_t hop) {
  if (har_source.empty() || n_fft == 0 || hop == 0) return {};
  const std::size_t len = har_source.size();
  const std::size_t pad = n_fft / 2;
  const std::size_t padded_len = len + (2 * pad);
  const std::size_t frames = ((padded_len - n_fft) / hop) + 1;
  const std::size_t bins = (n_fft / 2) + 1;

  // Reflect-pad by `pad` on both sides (torch.stft center=True).
  std::vector<float> padded(padded_len, 0.0F);
  if (len > pad) {
    for (std::size_t i = 0; i < pad; ++i) padded[i] = har_source[pad - i];
    std::memcpy(padded.data() + pad, har_source.data(), len * sizeof(float));
    for (std::size_t i = 0; i < pad; ++i) padded[pad + len + i] = har_source[len - 2 - i];
  } else {
    for (std::size_t i = 0; i < padded_len; ++i) {
      std::int64_t idx = static_cast<std::int64_t>(i) - static_cast<std::int64_t>(pad);
      if (idx < 0) idx = -idx;
      if (std::cmp_greater_equal(idx, len)) idx = (2 * static_cast<std::int64_t>(len - 1)) - idx;
      idx = std::clamp<std::int64_t>(idx, 0, static_cast<std::int64_t>(len - 1));
      padded[i] = har_source[static_cast<std::size_t>(idx)];
    }
  }

  struct StftBasis {
    std::vector<float> cos_b;
    std::vector<float> sin_b;
  };
  const auto& basis = [&]() -> const StftBasis& {
    static std::mutex basis_mu;
    static std::map<std::uint32_t, StftBasis> basis_cache;
    const std::scoped_lock lock(basis_mu);
    if (const auto it = basis_cache.find(n_fft); it != basis_cache.end()) return it->second;
    const auto win = KokoroHannWindow(n_fft);
    StftBasis b;
    b.cos_b.resize(bins * n_fft);
    b.sin_b.resize(bins * n_fft);
    for (std::size_t k = 0; k < bins; ++k) {
      for (std::size_t n = 0; n < n_fft; ++n) {
        const double angle =
            2.0 * std::numbers::pi * static_cast<double>(k * n) / static_cast<double>(n_fft);
        b.cos_b[(k * n_fft) + n] =
            static_cast<float>(static_cast<double>(win[n]) * std::cos(angle));
        b.sin_b[(k * n_fft) + n] =
            static_cast<float>(-static_cast<double>(win[n]) * std::sin(angle));
      }
    }
    return basis_cache.emplace(n_fft, std::move(b)).first->second;
  }();
  const auto& cos_b = basis.cos_b;
  const auto& sin_b = basis.sin_b;

  // Output layout: channel-major [frames, 1, 2*bins, 1] (mag 0..bins-1, phase bins..2*bins-1).
  std::vector<float> out(frames * 2 * bins, 0.0F);
  if (n_fft == 20 && bins == 11 && frames >= 1024) {
    constexpr float kPi = static_cast<float>(std::numbers::pi);
    const std::size_t num_chunks = std::min<std::size_t>(16, frames / 256);
    const auto run_chunk = [&](std::size_t chunk_idx) {
      const std::size_t f_begin = (frames * chunk_idx) / num_chunks;
      const std::size_t f_end = (frames * (chunk_idx + 1)) / num_chunks;
      for (std::size_t f = f_begin; f < f_end; ++f) {
        const float* __restrict__ seg = padded.data() + (f * hop);
        // Exploit periodic Hann symmetry: win[0]=0, win[10]=1, win[20-n]=win[n].
        // cos_b[k, 20-n] == cos_b[k, n], sin_b[k, 20-n] == -sin_b[k, n].
        float sym_s[9];
        float sym_d[9];
        for (std::size_t n = 1; n <= 9; ++n) {
          const float a = seg[n];
          const float b = seg[20 - n];
          sym_s[n - 1] = a + b;
          sym_d[n - 1] = a - b;
        }
        const float x10 = seg[10];
        for (std::size_t k = 0; k < 11; ++k) {
          const float* __restrict__ cb = cos_b.data() + (k * 20);
          float* __restrict__ mag_out = out.data() + (k * frames);
          float* __restrict__ ph_out = out.data() + ((11 + k) * frames);
          if (k == 0 || k == 10) {
            float re = x10 * cb[10];
            for (std::size_t n = 0; n < 9; ++n) re += sym_s[n] * cb[n + 1];
            mag_out[f] = std::fabs(re);
            ph_out[f] = re < 0.0F ? kPi : 0.0F;
            continue;
          }
          const float* __restrict__ sb = sin_b.data() + (k * 20);
          float re = x10 * cb[10];
          float im = 0.0F;
          for (std::size_t n = 0; n < 9; ++n) {
            re += sym_s[n] * cb[n + 1];
            im += sym_d[n] * sb[n + 1];
          }
          mag_out[f] = std::sqrt((re * re) + (im * im));
          ph_out[f] = std::atan2(im, re);
        }
      }
    };
    SharedDspPool().ParallelFor(num_chunks, run_chunk);
    return out;
  }
  const auto run_bin = [&](std::size_t k) {
    const float* __restrict__ cb = cos_b.data() + (k * n_fft);
    const float* __restrict__ sb = sin_b.data() + (k * n_fft);
    float* __restrict__ mag_out = out.data() + (k * frames);
    float* __restrict__ ph_out = out.data() + ((bins + k) * frames);
    const bool real_only = (k == 0) || ((n_fft % 2 == 0) && (k == bins - 1));
    if (real_only) {
      constexpr float kPi = static_cast<float>(std::numbers::pi);
      for (std::size_t f = 0; f < frames; ++f) {
        const float* __restrict__ seg = padded.data() + (f * hop);
        float re = 0.0F;
        for (std::size_t n = 0; n < n_fft; ++n) re += seg[n] * cb[n];
        mag_out[f] = std::fabs(re);
        ph_out[f] = re < 0.0F ? kPi : 0.0F;
      }
      return;
    }
    if (n_fft == 20) {
      for (std::size_t f = 0; f < frames; ++f) {
        const float* __restrict__ seg = padded.data() + (f * hop);
        float r0 = 0.0F, r1 = 0.0F, r2 = 0.0F, r3 = 0.0F;
        float i0 = 0.0F, i1 = 0.0F, i2 = 0.0F, i3 = 0.0F;
        for (std::size_t n = 0; n < 20; n += 4) {
          const float x0 = seg[n], x1 = seg[n + 1], x2 = seg[n + 2], x3 = seg[n + 3];
          r0 += x0 * cb[n];
          r1 += x1 * cb[n + 1];
          r2 += x2 * cb[n + 2];
          r3 += x3 * cb[n + 3];
          i0 += x0 * sb[n];
          i1 += x1 * sb[n + 1];
          i2 += x2 * sb[n + 2];
          i3 += x3 * sb[n + 3];
        }
        const float re = (r0 + r1) + (r2 + r3);
        const float im = (i0 + i1) + (i2 + i3);
        mag_out[f] = std::sqrt((re * re) + (im * im));
        ph_out[f] = std::atan2(im, re);
      }
      return;
    }
    for (std::size_t f = 0; f < frames; ++f) {
      const float* __restrict__ seg = padded.data() + (f * hop);
      float re = 0.0F, im = 0.0F;
      for (std::size_t n = 0; n < n_fft; ++n) {
        const float x = seg[n];
        re += x * cb[n];
        im += x * sb[n];
      }
      mag_out[f] = std::sqrt((re * re) + (im * im));
      ph_out[f] = std::atan2(im, re);
    }
  };
  if (frames >= 1024 && bins >= 4) {
    SharedDspPool().ParallelFor(bins, run_bin);
  } else {
    for (std::size_t k = 0; k < bins; ++k) run_bin(k);
  }
  return out;
}

}  // namespace llmp::chat
