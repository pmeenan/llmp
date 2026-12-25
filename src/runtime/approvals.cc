// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The approved checkpoints (runtime/approvals.h), a lock file in C++.
//
// Source receipts are the approved captured ones, as the importer verified
// and declared them at import (admission compares, never re-hashes them);
// inventories digest every tensor's complete native description
// (component_admission.cc Inventory), each re-pinned (D-118) from the
// published artifact that the earlier name/encoding/shape digests admitted
// (source pins: docs/experiments/m36-native-v1-admission/README.md); the
// spec digests are those of the v1 artifacts `llmp import` published from
// the staged, archive-verified sources and that executed bit for bit as
// their v0 artifacts did (docs/experiments/m36-numerical-audit/
// v1-equivalence.md and qwen-modelopt-v1.md; owner, 2026-10-15: serving is
// v1-only). The applied folds' and relayouts' records digest their tensors'
// sorted names (component_admission.cc Transforms). The envelopes,
// policies and pairings are the ones each family qualified in M3 and M3.6.
// Change an entry only with the evidence that approves it.

#include "runtime/approvals.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

#include "base/sha256.h"
#include "spec/mapping.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/frontier.h"
#include "spec/mappings/glm5.h"
#include "spec/mappings/inkling.h"
#include "spec/mappings/nemotron_h.h"
#include "spec/mappings/qwen35.h"
#include "spec/mappings/qwen38.h"
#include "spec/stored.h"

namespace llmp::runtime {
namespace {

constexpr std::array kGemma2Sources{
    SourceReceipt{"gemma-2-2b-it-Q8_0.gguf",
                  "2d448a9aab894b8e8e18168cf3f490cb9f65632222f29f93514ac9ecc754debe",
                  2784495456ULL},
};

// M4.1 H3b prepared retrieval checkpoints.
constexpr std::array kSiglipBaseSources{
    SourceReceipt{"config.json", "cd85b3d28829722820bcb89a2cfbb4160e55fd359249a3044da724166a8d9688",
                  432ULL},
    SourceReceipt{"model.safetensors",
                  "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8", 812672320ULL},
    SourceReceipt{"preprocessor_config.json",
                  "d11ccb80f15d358a11bdb070e92e2d889005874b7db15823d5f10d9b2533b14a", 368ULL},
    SourceReceipt{"special_tokens_map.json",
                  "2b6a1ff67a27e0df9ac0c7d93250fc0d87431c7b366b3d5669217104f9088a26", 409ULL},
    SourceReceipt{"tokenizer.json",
                  "c6e405cb7c670d56636a9402c81023a55bc6c3c53d89cf02b92f5c5005bfe920", 2399357ULL},
    SourceReceipt{"tokenizer_config.json",
                  "d6423dae508cc3a129d22ea443841c111832a1a73125b8f25ea8736951698bcb", 711ULL},
};
constexpr std::array kColQwenMergedSources{
    SourceReceipt{"added_tokens.json",
                  "58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b", 605ULL},
    SourceReceipt{"config.json", "8b807b23505e978c63a9604500fc32dc65ffbd000ee8fc13fe1714466a820094",
                  780ULL},
    SourceReceipt{"model.safetensors",
                  "6e9e352334d7de76775ffef18448d88e4f3be9fffb81ad769173531ea5b0ab42",
                  6172451968ULL},
    SourceReceipt{"special_tokens_map.json",
                  "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd", 613ULL},
    SourceReceipt{"tokenizer.json",
                  "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa", 11421896ULL},
    SourceReceipt{"tokenizer_config.json",
                  "a2f74e5023393afbabffce1db06a30fac09962e35636e77a18a6c31b840ee707", 7326ULL},
};
constexpr std::array kColQwenVisionSources{
    SourceReceipt{"added_tokens.json",
                  "58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b", 605ULL},
    SourceReceipt{"chat_template.json",
                  "94174d7176c52a7192f96fc34eb2cf23c7c2059d63cdbfadca1586ba89731fb7", 1049ULL},
    SourceReceipt{"config.json", "926d8dfab0b8cb7cc5382f073609365851faec995eb21013414aea893938d8fc",
                  1221ULL},
    SourceReceipt{"generation_config.json",
                  "c685cb6ca7485922d0c1778c30da8102e0fbeeda9d1fbe58fc19c327ac79ea8c", 249ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "6b45c7afe391b4d9cc49f1ed3f6976f4a25ed40aa2165ed2ae118ff549355985",
                  4997750760ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "32c18f3342ed82c900e02a01b0a6fe7c6aef16eb8ae9a4a83547fbe6e057d512",
                  2512111904ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "1005cf1c7dd7e0fb6ab269c6e4f1dd33122d4fce1aae697aac44bce960626cbe", 65580ULL},
    SourceReceipt{"preprocessor_config.json",
                  "b29d9dc1c26965d1fb17434337fac9cd20b5504dcc90577b00aead08e99941ac", 622ULL},
    SourceReceipt{"special_tokens_map.json",
                  "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd", 613ULL},
    SourceReceipt{"tokenizer.json",
                  "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa", 11421896ULL},
    SourceReceipt{"tokenizer_config.json",
                  "9e7e46f59413165450410ebae71e148f8d43955cffc2d690f9312c2810e6c1c5", 7301ULL},
};

// EmbeddingGemma-2 (EMB + EMB-SPEED, docs/experiments/m35-emb/README.md):
// google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b (text-only encoder backbone).
constexpr std::array kEmbeddingGemma2Sources{
    SourceReceipt{"chat_template.jinja",
                  "4b852efc0b9960283e735363331e6f325b33bc74bdbaa076f595bc4e9b94d85e", 1016ULL},
    SourceReceipt{"config.json", "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3",
                  4455ULL},
    SourceReceipt{"model.safetensors",
                  "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79",
                  1488915288ULL},
    SourceReceipt{"preprocessor_config.json",
                  "ea2ae257e901064abdd98dceb19f2b0da06af600bed15e0f99f5c85c37ee9d78", 511ULL},
    SourceReceipt{"processor_config.json",
                  "168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c", 1788ULL},
    SourceReceipt{"tokenizer.json",
                  "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4", 32170510ULL},
    SourceReceipt{"tokenizer.model",
                  "e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03", 4689013ULL},
    SourceReceipt{"tokenizer_config.json",
                  "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874", 1599ULL},
};

constexpr std::array kGemma3Sources{
    SourceReceipt{"gemma-3-4b-it-qat-Q4_0.gguf",
                  "ee91c3e7a4ab95d8c95672f9fcb58bf236b257e9f217966bcf53a5a6df4ab49a",
                  2526080992ULL},
};

// Gemma 2 27B-it and Gemma 3 27B-it BF16 safetensors (F9d + F9d-BF16-PREFILL,
// docs/experiments/m35-f9d/README.md): google/gemma-2-27b-it@aaf20e6b and
// google/gemma-3-27b-it@005ad340 (text-only mapping).
constexpr std::array<std::string_view, 1> kGemmaNormPlusOneFolds{"norm.plus_one"};

constexpr std::array kGemma227bBf16Sources{
    SourceReceipt{"config.json", "8e560335c5f3156a7340edd8087e9a23339b71072338016f46f3f5ef89b8eb05",
                  893ULL},
    SourceReceipt{"generation_config.json",
                  "99b4f0bfe91aa4a78fc10018c17de56706db39d6ca87bc76f9be17aed7fe18c9", 173ULL},
    SourceReceipt{"model-00001-of-00012.safetensors",
                  "74ca36bee640853cbdcae85119eabeb73cc0c63ab852136de8a330f2f9c33697",
                  4737543272ULL},
    SourceReceipt{"model-00002-of-00012.safetensors",
                  "13354bc14e0eddeb1e50bc7cce9f5219e2d1492bf8addfb8efabfa5d45de768d",
                  4869739672ULL},
    SourceReceipt{"model-00003-of-00012.safetensors",
                  "3a8c6ed92ec81bce871a1eb5538143c5d336a12ca592887ca37865ba2614d32c",
                  4869739680ULL},
    SourceReceipt{"model-00004-of-00012.safetensors",
                  "f06d4211eda8e2546c7fdb38c655a96bd146b28b382ee007be29416faa8c5e46",
                  4983023736ULL},
    SourceReceipt{"model-00005-of-00012.safetensors",
                  "065680559b7b99fcbf3359fbe3676eadb8cfd1999fc6670789c8d01de716ec27",
                  4869739720ULL},
    SourceReceipt{"model-00006-of-00012.safetensors",
                  "a7f3b81dd009049c07206c2d4479a2ab55d12ec54743f686bad36d09707affc7",
                  4869739712ULL},
    SourceReceipt{"model-00007-of-00012.safetensors",
                  "679fcd6c8ad0ecbac864141244edfeed7fb594887ab7216a19e53c2f0500f350",
                  4983023736ULL},
    SourceReceipt{"model-00008-of-00012.safetensors",
                  "2ae127df61c37cbcf1e2bed5fd3fc6eea3ec37c15f6dededa279d7bba7d83184",
                  4869739720ULL},
    SourceReceipt{"model-00009-of-00012.safetensors",
                  "4950140e96b75421ac5064966659e9f23a7741632ead93e4df0319b9fd6140fa",
                  4869739712ULL},
    SourceReceipt{"model-00010-of-00012.safetensors",
                  "5e1d04f78fc6e518c1dab8fb00691af3226868fdde6046a548f9bc93eb308322",
                  4983023736ULL},
    SourceReceipt{"model-00011-of-00012.safetensors",
                  "c1448b676de8e8c21a7585ed60073ecf54f448082adedc125ca33a35246b198e",
                  4869739720ULL},
    SourceReceipt{"model-00012-of-00012.safetensors",
                  "37632f98b340e76c1c345d1681ea05bc3c8c9267e44ab5074dd5ebccb274081f", 679524136ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "0912fde150e64f7ea677c29e73dd59f7aaadbfac8cbb338745ce93321572ce43", 42784ULL},
    SourceReceipt{"special_tokens_map.json",
                  "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351", 636ULL},
    SourceReceipt{"tokenizer.json",
                  "3f289bc05132635a8bc7aca7aa21255efd5e18f3710f43e3cdb96bcd41be4922", 17525357ULL},
    SourceReceipt{"tokenizer.model",
                  "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2", 4241003ULL},
    SourceReceipt{"tokenizer_config.json",
                  "cb32b7929c62608d46572e813112b3ad8a841fb98fdd6a4da8559e368a951c89", 46996ULL},
};

constexpr std::array kGemma227bBf16FoldTensors{
    ApprovedTransform{"norm.plus_one", 185,
                      "f6971f970777c437817c5f096480fe7a16aa02efe0eb5e7ca8921fa00f6c1883"},
};

constexpr std::array kGemma327bBf16Sources{
    SourceReceipt{"added_tokens.json",
                  "50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946", 35ULL},
    SourceReceipt{"chat_template.json",
                  "fe16baf728db49457cde32802cd7efc0ac8a7a9877dbe22fe3322b2d9dc6ccd9", 1615ULL},
    SourceReceipt{"config.json", "cabd884f5e0d4f01a5bd7fe14bd4bacd0bd83f3725a02acbdc4e72dc001835fa",
                  972ULL},
    SourceReceipt{"generation_config.json",
                  "fd9324becc53c4be610db39e13a613006f09fd6ef71a95fb6320dc33157490a3", 215ULL},
    SourceReceipt{"model-00001-of-00012.safetensors",
                  "4da0290139f018bdea488b556c136d0f0ca4506fe5f5555cd97c0f6f2e886add",
                  4854573696ULL},
    SourceReceipt{"model-00002-of-00012.safetensors",
                  "bf17dbadf9c7cd696e4768639601c3300ea659e49f018000956078cefd475cdf",
                  4954792944ULL},
    SourceReceipt{"model-00003-of-00012.safetensors",
                  "c12b9d629d07b4583e19a467713f92b5c1ae8c9d7ef11faf1bdb91c4c7b59efc",
                  4954792976ULL},
    SourceReceipt{"model-00004-of-00012.safetensors",
                  "7171ed512e46c90cb579a58f66851bad09b028220422ceb1ae85080ab4ffb958",
                  4954793016ULL},
    SourceReceipt{"model-00005-of-00012.safetensors",
                  "9fb9667695749e55d808f407d78f18f80bd8ff999175c2c480cad7075ff5b2cf",
                  4954793016ULL},
    SourceReceipt{"model-00006-of-00012.safetensors",
                  "91ae339063266e0c12da89af8aa0cfdb3f9dc9bb1b4b2678863793a28026dbe7",
                  4954793016ULL},
    SourceReceipt{"model-00007-of-00012.safetensors",
                  "0497dda2b32df5d583caaffae35a96f3524a1e4305b850f4b1ce2e60fc354fe4",
                  4954793016ULL},
    SourceReceipt{"model-00008-of-00012.safetensors",
                  "9061b71b9cc82e187bd72c8f4594c5c1d900b0bc98c416d72902209514cf8ac4",
                  4954793016ULL},
    SourceReceipt{"model-00009-of-00012.safetensors",
                  "ebf2e19c3385d4b342e1517639293fe093ad793f41895862713e38603635c769",
                  4954793016ULL},
    SourceReceipt{"model-00010-of-00012.safetensors",
                  "d651ceb24678d80796a36f9a026f7178631b44e9d86f6f87e52093d915f702ad",
                  4954793016ULL},
    SourceReceipt{"model-00011-of-00012.safetensors",
                  "4a2de7fa772158381c7569a5699cadb9da3b06d92b802f54ac1c09f4a2c2e594",
                  4954793016ULL},
    SourceReceipt{"model-00012-of-00012.safetensors",
                  "61f4d0c537a889d474396c6fb21ebb90946a64d70345403d47627ecb559e8e91", 462476696ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "71567cc4dcf16476da69af42108fb6b30b24f6cf49a4f71f9917da57715f74c5", 126651ULL},
    SourceReceipt{"preprocessor_config.json",
                  "f688d6bb20c5017601c4011de7ca656da8485b540b05013efdaf986c0fcc918d", 570ULL},
    SourceReceipt{"processor_config.json",
                  "3ffd5f11778dc73e2b69b3c00535e4121e1badf7018136263cd17b5b34fbaa53", 70ULL},
    SourceReceipt{"special_tokens_map.json",
                  "2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397", 662ULL},
    SourceReceipt{"tokenizer.json",
                  "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795", 33384568ULL},
    SourceReceipt{"tokenizer.model",
                  "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c", 4689074ULL},
    SourceReceipt{"tokenizer_config.json",
                  "bfe25c2735e395407beb78456ea9a6984a1f00d8c16fa04a8b75f2a614cf53e1", 1156999ULL},
};

constexpr std::array kGemma327bBf16FoldTensors{
    ApprovedTransform{"norm.plus_one", 373,
                      "43e121aa19958cce7b241deb3761e3105c3593c590d0aa911d6388f86ca19e05"},
};

constexpr std::array kGemma26Sources{
    SourceReceipt{"gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
                  "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f",
                  16947541728ULL},
};

constexpr std::array kGemma31Sources{
    SourceReceipt{"gemma-4-31B-it-UD-Q4_K_XL.gguf",
                  "9e92cb6236044c6a9870af406029c74a76e0571c157a6f95df724dcc8c7a1575",
                  18822970304ULL},
};

// Gemma 4 E4B's GGUFs (F16e, docs/experiments/m35-f16-gemma4-e4b; re-gated
// after X3's GGML patch 0017).
constexpr std::array kGemma4E4bQ8Sources{
    SourceReceipt{"gemma-4-E4B-it-Q8_0.gguf",
                  "f8854aa4480df62585a279e7ca0a881554fc18a41c59c4f62642d16a2ae47012",
                  8192953472ULL},
};
constexpr std::array kGemma4E4bQ4kmSources{
    SourceReceipt{"gemma-4-E4B-it-Q4_K_M.gguf",
                  "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87",
                  4977171584ULL},
};
constexpr std::array kGemma4E4bBf16Sources{
    SourceReceipt{"gemma-4-E4B-it-BF16.gguf",
                  "38e0dba6818d18e2b41062c7b3b9083dcfddc44767078c415ff7e13661911ba5",
                  15053097856ULL},
};
constexpr std::array kGemma4E4bQatQ4kxlSources{
    SourceReceipt{"gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
                  "df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3",
                  4215695776ULL},
};
constexpr std::array kGemma4E4bQatQ2kxlSources{
    SourceReceipt{"gemma-4-E4B-it-qat-UD-Q2_K_XL.gguf",
                  "79dde517866cfbb5c00230b530de17910fc7fc78f8827554d0e14281ce5faf03",
                  3219532192ULL},
};
constexpr std::array kGemma4E4bQatQ40Sources{
    SourceReceipt{"gemma-4-E4B_q4_0-it.gguf",
                  "676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee",
                  5154941280ULL},
};

// Gemma 4 E2B Q8_0 (F16f-a, docs/experiments/m35-f16-gemma4-e4b, section 10).
constexpr std::array kGemma4E2bQ8Sources{
    SourceReceipt{"gemma-4-E2B-it-Q8_0.gguf",
                  "605d3c2647d7c58c1e4b5375ccb5702acf94c2611b4c8d4877812f8fdd32d053",
                  5048352864ULL},
};

// Gemma 4 12B-it GGUF Q8_0 and Q4_K_M (G4-12, docs/experiments/m35-g4-12;
// unsloth/gemma-4-12b-it-GGUF@fc034cff).
constexpr std::array kGemma412bQ8Sources{
    SourceReceipt{"gemma-4-12b-it-Q8_0.gguf",
                  "f20e7ff1be28c283eeeb18fc895733791c56a5851d5cd3fe9691b7f7d12afa72",
                  12669647680ULL},
};
constexpr std::array kGemma412bQ4kmSources{
    SourceReceipt{"gemma-4-12b-it-Q4_K_M.gguf",
                  "0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42",
                  7121861440ULL},
};

constexpr std::array kGemma26AssistantSources{
    SourceReceipt{"mtp-gemma-4-26B-A4B-it.gguf",
                  "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b", 461766816ULL},
};

constexpr std::array kGemma31AssistantSources{
    SourceReceipt{"mtp-gemma-4-31B-it.gguf",
                  "5ae8b0117bed601e8924c6305bd5b0585de361d51f0e77091bcb4252cf1f27de", 514687104ULL},
};

// Gemma 4 26B-A4B EXL3 (D2f-2a..e, docs/experiments/m35-d2f2-moe-experts, m35-d2f2e;
// turboderp/gemma-4-26B-A4B-it-exl3 at 2.54 bpw @5b468457 and 4.10 bpw @71026023).
constexpr std::array kGemma26TrellisBpw254Sources{
    SourceReceipt{"chat_template.jinja",
                  "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c", 12045ULL},
    SourceReceipt{"config.json", "5ae5125ffcc2d8249911995b59c5f9d513f96ad84de0436e5cd4bfedb37c3b5f",
                  4731ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "f036391442e92fb1949d8d1d5970c104b80371cb751884723a97d8890129f114",
                  8370469655ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "dd912839c01f2d8ead4f3901c3eb4a4db8f770f4c7c4abd659c9130c596fb3d5",
                  3363534117ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "833e5bfb531ec6b52d96014fd463cc5d34b5fa08a33f335f0e8ae57543ff17d9", 4914245ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "97af7f9a43d9c26b4ae9558b39c2d6ffed60b9869f2cf2b9a5282b05c6dac67c", 2068ULL},
};
constexpr std::array kGemma26TrellisBpw410Sources{
    SourceReceipt{"chat_template.jinja",
                  "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c", 12045ULL},
    SourceReceipt{"config.json", "121719f33aa120f29fe31380aa469127be68fb8f62c6cfd5ba18819ecaba5cd1",
                  4730ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "23262eaeceda87246126f8bc668302336daad5c425f8366eae1e3f2262ace2bf",
                  8345193978ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "c3e220adaf3581e618a899f0a23f6b0cf119d5778b4cd0290fd099ea65a368ab",
                  8579448430ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "2feebb926ffb1be0441ce0b569631223f9f2172ceeb50f034d739cb63847b238", 4914245ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "97af7f9a43d9c26b4ae9558b39c2d6ffed60b9869f2cf2b9a5282b05c6dac67c", 2068ULL},
};

// Gemma 4 26B-A4B NVFP4 (G4-NV-26B + G4-NV-26B-PF2, docs/experiments/m35-g4nv26/README.md;
// nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6, text-only mapping).
constexpr std::array kGemma26Nvfp4Sources{
    SourceReceipt{"chat_template.jinja",
                  "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413", 16934ULL},
    SourceReceipt{"config.json", "4e379cc809c617a49179a49140f553a2d6a5ec538ed480832b0c54f6ace43d98",
                  10289ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"hf_quant_config.json",
                  "fca2ea21cded31e6cff2c56ee83a162dcd5d3ff292cbf2f6083702e9fc324454", 5188ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "b5df31122600666617b05f9be2015552cd2edff401e86b1d99b9127efdc6d819",
                  10001865236ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "ff11061ebf57327af4f1993ff758b0859d7746b0c03ca1b17ded7dec30410962",
                  8786620352ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "ac5e677ed9f8d9b689170bbae0c88ce163e284d02b09100e14afddaa9ec4a15c", 4977046ULL},
    SourceReceipt{"processor_config.json",
                  "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c", 1689ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "90c3a3ba5bf53818383a58e1a776cbcacd2a038d4812eaa373e1522f2d06f3df", 2095ULL},
};

// Gemma 4 31B EXL3 (G4-31, docs/experiments/m35-g4-31; turboderp/gemma-4-31b-it-exl3 at
// 4.00 bpw @13e18523, 3.00 bpw @5b465217 and 2.00 bpw @37c1d76c, all mul1).
constexpr std::array kGemma31TrellisBpw400Sources{
    SourceReceipt{"chat_template.jinja",
                  "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c", 12045ULL},
    SourceReceipt{"config.json", "1f5b9e27ff45eacbdf2bf418259ba19dc565a54c1b42156f077ecfe9dcc8b03f",
                  5717ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"model-00001-of-00003.safetensors",
                  "3f2c598fe1a126a1db74c4671ff2f8e3a609527d63ce326c592ee304d18f835c",
                  8415898175ULL},
    SourceReceipt{"model-00002-of-00003.safetensors",
                  "b97d707d714637814f50883f9998c385b219e55f29201c8c557125e19d717488",
                  8557177089ULL},
    SourceReceipt{"model-00003-of-00003.safetensors",
                  "31bee84c6b10051334ba53ae49ca28a3fbb70c15635166de6908d2fc0ccad981",
                  2716124034ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "79f6f5bb90e8df2b65388a2f2a50aecc650ee6863c1b3854a3c6c24195e651d4", 245616ULL},
    SourceReceipt{"processor_config.json",
                  "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c", 1689ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "97af7f9a43d9c26b4ae9558b39c2d6ffed60b9869f2cf2b9a5282b05c6dac67c", 2068ULL},
};
constexpr std::array kGemma31TrellisBpw300Sources{
    SourceReceipt{"chat_template.jinja",
                  "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c", 12045ULL},
    SourceReceipt{"config.json", "e5b8e6bb023fac3ff9f3a5205bd18f3262c734c23679ba2be4b8bc0badfbec50",
                  5717ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "0ece4a584b41044a46f38c66c639169c7121d50b43c23f21ffd3d999745d39a8",
                  8498844777ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "aa9c167856a0bf55623127bf58720a1c75d8e5c29dab782e80951fb5d53f858e",
                  7529513649ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "1d5ae2a2ebb7188dacdf91224625f435f83440bb1717e6e3fe5326c2a0cd0453", 245616ULL},
    SourceReceipt{"processor_config.json",
                  "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c", 1689ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "97af7f9a43d9c26b4ae9558b39c2d6ffed60b9869f2cf2b9a5282b05c6dac67c", 2068ULL},
};
constexpr std::array kGemma31TrellisBpw200Sources{
    SourceReceipt{"chat_template.jinja",
                  "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c", 12045ULL},
    SourceReceipt{"config.json", "c3c86b86c1cc238a2317523b2681312b055194b04beaa6c515ab48ac074cb2a8",
                  5717ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "1e8f5bcf6fd829615e6a26ec09c3d1ee0c33681bfd3c7583fcc5b5080c377eaa",
                  8556681387ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "ffa4a09d10b140ba371b74138858a56439ba7d79d8d67efcd495fa16177e363d",
                  3810835911ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "f42bf5d4500148c924dca065cb165834422a4c0a97e689a666bba7310b2fc321", 245616ULL},
    SourceReceipt{"processor_config.json",
                  "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c", 1689ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "97af7f9a43d9c26b4ae9558b39c2d6ffed60b9869f2cf2b9a5282b05c6dac67c", 2068ULL},
};

// 2.50 bpw mul1 (@d72250d4) and 3.00 bpw mcg (@d27c062b), approved on the large-corpus re-gate
// (docs/experiments/m35-g4-31/prereg-large.json).
constexpr std::array kGemma31TrellisBpw250Sources{
    SourceReceipt{"chat_template.jinja",
                  "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c", 12045ULL},
    SourceReceipt{"config.json", "2028788a89f40a3e08c06dd9730c3266b93a808f0b5c3d518c946e381ee1151c",
                  5717ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "85447208d0a9214ad9385ba4f5f2c1b8dd77fb29a52b3b328317e46cc7d52809",
                  8467022197ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "c99025afb9b6246125490a0c0fa4cc5acfab290031a7e558d594a8c2e4077691",
                  5726098765ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "a2c06ee9c9dbc59f2efc9fdaf49c6006f1cc0784c14bff2d4d7c351cd9f4c60e", 245616ULL},
    SourceReceipt{"processor_config.json",
                  "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c", 1689ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "97af7f9a43d9c26b4ae9558b39c2d6ffed60b9869f2cf2b9a5282b05c6dac67c", 2068ULL},
};
constexpr std::array kGemma31TrellisMcgBpw300Sources{
    SourceReceipt{"chat_template.jinja",
                  "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c", 12045ULL},
    SourceReceipt{"config.json", "fd4974bbd57194b9ad4e33b3a6ee62f99d00968f117d55dc91f7b98d81cf9f94",
                  5716ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "975d91868ea80ad425380c9638b0849a5df2e16e251794c7ad6a009f74803630",
                  8498844565ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "8c31377e228c7e7630e014d17382ddefefc03075297e66689c1feacc2ce46cb4",
                  7529513450ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "b3de2e8cdaa502a7678bdfebd705252723f0fec68e76daaacb2f9eda04736da4", 245205ULL},
    SourceReceipt{"processor_config.json",
                  "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c", 1689ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "97af7f9a43d9c26b4ae9558b39c2d6ffed60b9869f2cf2b9a5282b05c6dac67c", 2068ULL},
};

// Gemma 4 31B NVFP4 (G4-31B-NVFP4, docs/experiments/m35-g4-31b-nvfp4/README.md;
// nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac, text-only mapping).
constexpr std::array kGemma31Nvfp4Sources{
    SourceReceipt{"chat_template.jinja",
                  "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413", 16934ULL},
    SourceReceipt{"config.json", "aa03a6a490fb743b8186f09c60ec39a30fdbaf7c3a18dfef8e52a62c2beb9ae4",
                  9464ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"hf_quant_config.json",
                  "7295b239347a50abc3888c4a8208b8644eb0bd3d92810117bdea1768e5f21129", 3748ULL},
    SourceReceipt{"model-00001-of-00004.safetensors",
                  "4d955de1f740f16dcf3e9206a42082102cbf2d1b0c42adf1fc39190e186e3ae8",
                  9954637578ULL},
    SourceReceipt{"model-00002-of-00004.safetensors",
                  "f8418783fa27ab2a3a92baaebe6c65c762bfe236fe0f7ec1e3c05b5617a1e6e4",
                  9977124474ULL},
    SourceReceipt{"model-00003-of-00004.safetensors",
                  "5cfe8ee0f73c48536a21680d87257e5d7d93fc6706a236dc6a909f86e0ec578a",
                  9999145338ULL},
    SourceReceipt{"model-00004-of-00004.safetensors",
                  "4dbb1ed31e5954cd9722a4789087f797417de40fc66a90ed5b46bfecfb7d3091",
                  2702570418ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "aff5569bed013db014afe23db3986434729bb33d9f817017cc0617cd479212b9", 174516ULL},
    SourceReceipt{"processor_config.json",
                  "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c", 1689ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "e467669cfe172dfb0c4e7de7bfbe7553c42bfa5de95acd71f423f58a434d80de", 2094ULL},
};

// Llama 4 Scout 17B-16E UD-Q4_K_XL (F7a, docs/experiments/m35-f7-llama4-scout;
// unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f, two shards).
constexpr std::array kLlama4ScoutUdQ4kxlSources{
    SourceReceipt{"Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00001-of-00002.gguf",
                  "bc2e19afa97799f31a9e99818f235bb3a16fa12b695cf49d3ab7c93eca1d4d45",
                  49647697664ULL},
    SourceReceipt{"Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00002-of-00002.gguf",
                  "8cecd4c41f02bc2437c22e733f38e5db2ebe4a43b161513fb90d1b37fbff77e9",
                  12350410688ULL},
};

// Qwen3.8-27B EXL3 (REGATE-2): turboderp/Qwen3.8-27B-exl3 4.0 bpw (@113cf7ab) and 3.0 bpw
// (@86b95530), approved on the 20-document large-corpus gate
// (docs/experiments/m35-regate2/prereg.json).
constexpr std::array<std::string_view, 2> kQwen38DenseTrellisFolds{"norm.plus_one",
                                                                   "ssm.a_neg_exp"};
constexpr std::array kQwen38DenseTrellisBpw400Sources{
    SourceReceipt{"chat_template.jinja",
                  "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", 8952ULL},
    SourceReceipt{"config.json", "dab9abc478e1b1b928ef354f27a26fc90e8191a4a3ce5f3d19aa21558216b267",
                  4621ULL},
    SourceReceipt{"generation_config.json",
                  "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e", 202ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "b1e7fcc53a2bb211460ebb65e329cdb7a5af8bd819dcbcd89e06f0ccc041e590",
                  8471336006ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "c6d72f51b0cd99510239b264fef37bc26c950e6843f35421ce4830d4f87f8c05",
                  8389473789ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "c3111b8308db5396b1eed054967cf7dfbfc2508764f8813aebbaaf4a05860bc2", 238664ULL},
    SourceReceipt{"preprocessor_config.json",
                  "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390ULL},
    SourceReceipt{"tokenizer.json",
                  "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", 12809320ULL},
    SourceReceipt{"tokenizer_config.json",
                  "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27", 17928ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", 385ULL},
};
constexpr std::array kQwen38DenseTrellisBpw300Sources{
    SourceReceipt{"chat_template.jinja",
                  "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", 8952ULL},
    SourceReceipt{"config.json", "e68254eece79aa86e2b00fb9c241e849337b7a8e60b15eb460e3bc417b8cb2f3",
                  4621ULL},
    SourceReceipt{"generation_config.json",
                  "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e", 202ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "904c0498d25d8ed5833ac7b706a8d6a8f3de5fa9521a126008e073cdd05aab3c",
                  8583387025ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "afc0542979688c6cbc01787d13458203799f15ad298e1529d20a8bae328fc306",
                  4864963106ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "eda5c9e2d21d830bf5d0f0566a066eaffe899aaeb105d70897bd0283d4ce3820", 238664ULL},
    SourceReceipt{"preprocessor_config.json",
                  "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390ULL},
    SourceReceipt{"tokenizer.json",
                  "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", 12809320ULL},
    SourceReceipt{"tokenizer_config.json",
                  "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27", 17928ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", 385ULL},
};

// Qwen3.8-27B FP8 (NV4-REGATE, FP8-PREFILL): Qwen/Qwen3.8-27B-FP8@017b9c7a.
constexpr std::array kQwen38DenseFp8Sources{
    SourceReceipt{"chat_template.jinja",
                  "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", 8952ULL},
    SourceReceipt{"config.json", "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc",
                  51350ULL},
    SourceReceipt{"generation_config.json",
                  "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e", 202ULL},
    SourceReceipt{"layers-0.safetensors",
                  "07f700e293baeaf3cd4240c3df1a948c4403f16961ea7979e86c8d6a9f8fd466", 383865448ULL},
    SourceReceipt{"layers-1.safetensors",
                  "35840b5d452c6e438d000e5c1d8d1bc793d257394404689b8f9424749eee8edc", 383865448ULL},
    SourceReceipt{"layers-10.safetensors",
                  "ab5fbc076ccd6514aba3ab67a0ac1d6701ad395d40cccc0086cf0284ef5d68c9", 383865472ULL},
    SourceReceipt{"layers-11.safetensors",
                  "076b4ba44e9311c8fb8fdc0045f8ce9fd0c75584ade4e95510056b7db4b7ec61", 372313760ULL},
    SourceReceipt{"layers-12.safetensors",
                  "86d8ec0b8fc8e3ffbdfd667b97050533ddf5a4d273b4fe1190a4335542c52829", 383865472ULL},
    SourceReceipt{"layers-13.safetensors",
                  "71dd986134f4338a7b8290ed24993ad34a0f77b76a4cc060fe6403e36dcdda5b", 383865472ULL},
    SourceReceipt{"layers-14.safetensors",
                  "95b285915cba994917b527030874227382ea3421dc7f47d804c0ca5851f039fb", 383865472ULL},
    SourceReceipt{"layers-15.safetensors",
                  "1e87d61e77d2b802f796ab8a049b1119648c9b70d2ba1067f456e5a04449cfc3", 372313760ULL},
    SourceReceipt{"layers-16.safetensors",
                  "8bcdbf4e2c7a8dda3043c4453a476b30a582d58aabfaa49b2829a8b66a664acb", 383865472ULL},
    SourceReceipt{"layers-17.safetensors",
                  "571cea44717878cc8cbbfbd544acfe2d155f5b963fbf5dc67b3fa96afe840a1b", 383865472ULL},
    SourceReceipt{"layers-18.safetensors",
                  "d8700627ca2267fb7beb5d398d6a659a9bfeeb2af76f10e6827b1e4359d59286", 383865472ULL},
    SourceReceipt{"layers-19.safetensors",
                  "2b24cfb752bbed959c614d7fd85412ee27ab2ac1f47deef5d09d0592781400e4", 372313760ULL},
    SourceReceipt{"layers-2.safetensors",
                  "32e63c6455ebfa10b4c36af2878eefcb6f8ccf8e947a62575444dc412c38ac1a", 383865448ULL},
    SourceReceipt{"layers-20.safetensors",
                  "52fd00c68d4f1df96ba701290c04237257ebb832879bb0b6a629525809d84a64", 383865472ULL},
    SourceReceipt{"layers-21.safetensors",
                  "e3c29dd949808c13116d853ce4b0f96cb1238fc0cb6999ab76735deef6bda77a", 383865472ULL},
    SourceReceipt{"layers-22.safetensors",
                  "63446546e3e09c2394fc51855f4e390cb47f896bb8b744f3a210c3159a3ccaf2", 383865472ULL},
    SourceReceipt{"layers-23.safetensors",
                  "4166ed11d0329985f9813ba6a70474ea9f5aeff3d97db3d7b2e81185bd41a996", 372313760ULL},
    SourceReceipt{"layers-24.safetensors",
                  "720bdcfe12b6627bed29feda9c96256e15c20602704669d05097668a9f03dd45", 383865472ULL},
    SourceReceipt{"layers-25.safetensors",
                  "1b188e7e4e8ae6f5d753c597f61d86c1593495de4307c273d8dda9946ec48bb4", 383865472ULL},
    SourceReceipt{"layers-26.safetensors",
                  "ad8c3e3d4b79dfedad674318ee4b150b2cd78b56747c7c8d88a65818109a545d", 383865472ULL},
    SourceReceipt{"layers-27.safetensors",
                  "8d63f461430045960f27a22abf685bfc7445fffbb24764e4a7fa993ba7edac08", 372313760ULL},
    SourceReceipt{"layers-28.safetensors",
                  "f78557cda66107ce25f8c5ecde2f83da874b3bf7c50381e062e14e7294a5b64d", 383865472ULL},
    SourceReceipt{"layers-29.safetensors",
                  "09f264d6fdddab0fb5ecce18034a9a01944d15118147c97058fba101a60f8af1", 383865472ULL},
    SourceReceipt{"layers-3.safetensors",
                  "302f9af90bb683a8be9e96d124b470a2eddee6612c95c39a8e93f26eb654563d", 372313744ULL},
    SourceReceipt{"layers-30.safetensors",
                  "54afe4fc7262ee597d4d9b80d2d6fe8ae501846ff124334b575bed4c6850ed97", 383865472ULL},
    SourceReceipt{"layers-31.safetensors",
                  "2779338203d0715ca323ac0b7fdbb0d450ce2bd1694be395a211a02ade3f34d9", 372313760ULL},
    SourceReceipt{"layers-32.safetensors",
                  "f4af8893594458b6cdb074ef20f9accb708361fe904012465990d09e74994509", 383865472ULL},
    SourceReceipt{"layers-33.safetensors",
                  "8f038505b9fc7d0b31ca976c728b56028ec28390a15ca0410f00df18d3abc1a4", 383865472ULL},
    SourceReceipt{"layers-34.safetensors",
                  "0b28f43cc4d3ae50e37eb3c2ce12a6e181b1c7586a27d5a05c6a3367f08286c9", 383865472ULL},
    SourceReceipt{"layers-35.safetensors",
                  "535b61b9eabbcda5de20e21d2d46fb52528cc9c1f8fac38920382ea2f1030837", 372313760ULL},
    SourceReceipt{"layers-36.safetensors",
                  "2babd209cafbe12a6e375ff6e7a1029f36ee8226f2a9babf6646630f31dd3fb8", 383865472ULL},
    SourceReceipt{"layers-37.safetensors",
                  "651cae579808983fefec954db6e2ac8c3f98bfb038ff1d50aef0505ba7394e65", 383865472ULL},
    SourceReceipt{"layers-38.safetensors",
                  "1c60932dec650cc7679121eaa4d90b8d10a600bf58e23b0784588a339469dd0a", 383865472ULL},
    SourceReceipt{"layers-39.safetensors",
                  "b0c7df4d51b99637ff4ea35eebf7eb134db592eb943e3ccde921729f33949058", 372313760ULL},
    SourceReceipt{"layers-4.safetensors",
                  "b7f367125cdb4b3c3920d1d3ed1ba0d73e464c3e3a92dbd1c195658cb9200afd", 383865448ULL},
    SourceReceipt{"layers-40.safetensors",
                  "6908f1ab1a3d7828a566099ecf393582bec988d0f82f6141848942d1494b0321", 383865472ULL},
    SourceReceipt{"layers-41.safetensors",
                  "21ee5d9842074888bd9fdffa875d1f29f8c77f1f5ccbb8f53becb188e1749caa", 383865472ULL},
    SourceReceipt{"layers-42.safetensors",
                  "565379d4291c06cdf9a4f66d5d21385848a1e5ab17b55fea6c1c8e544f8498f0", 383865472ULL},
    SourceReceipt{"layers-43.safetensors",
                  "4bb8c0a4fadda1f1d66ef6f0dde5a5a94001d04af1842e42009833aff70bf416", 372313760ULL},
    SourceReceipt{"layers-44.safetensors",
                  "14339304cd520a8673f179cb8352c36fbebe184f15309aee2a79afd2d4476fef", 383865472ULL},
    SourceReceipt{"layers-45.safetensors",
                  "7a076aca542f937cc87dec92ab49fd782eae234642b40bc706a6108b3dff2c2a", 383865472ULL},
    SourceReceipt{"layers-46.safetensors",
                  "d82d472cfc4792012934467b90c5e0242df4867a430dd651d13cdee72b7c6645", 383865472ULL},
    SourceReceipt{"layers-47.safetensors",
                  "a83fc757fb11bc50ed3a0c9998b2b2f55c3b6a07598ed458bdbece4285ffaf1f", 372313760ULL},
    SourceReceipt{"layers-48.safetensors",
                  "f6aa126d006c7d976c20b1330c118b42cf3bbe8a7d216bb14f2240d5c49bc72f", 383865472ULL},
    SourceReceipt{"layers-49.safetensors",
                  "7ed54c375407c2baec8cfabe8336f8d3782246848298bb232ac2582113676c69", 383865472ULL},
    SourceReceipt{"layers-5.safetensors",
                  "ebbc2c4bd2b98877caafa7073b6ed732a0284eb82269cf6d21710e245af5837a", 383865448ULL},
    SourceReceipt{"layers-50.safetensors",
                  "73825e1f056c3de53276d3c65743e62b67bf3ca082cf7077ecba1ffef18e9bf1", 383865472ULL},
    SourceReceipt{"layers-51.safetensors",
                  "b6abd8b62b5c4b7beca8cdccd306065be2192ef42491c587ca019d971ed86a1f", 372313760ULL},
    SourceReceipt{"layers-52.safetensors",
                  "6251d51e6fbec6f463ca875fcbe852e07c5025145affe9af053a04fbdc37288f", 383865472ULL},
    SourceReceipt{"layers-53.safetensors",
                  "a9f2f43b4978bba2f755c6d2eb39f8561965bc3c1b2fd1073bb363aff11a9b8c", 383865472ULL},
    SourceReceipt{"layers-54.safetensors",
                  "f0246c9974a4b1207f8f5d05a09c54c50ea61fbfd2dc6480d2b76d3647ece292", 383865472ULL},
    SourceReceipt{"layers-55.safetensors",
                  "649c400495616cf888b7c52e538113610a36265c531d84bff484f8149c157405", 372313760ULL},
    SourceReceipt{"layers-56.safetensors",
                  "eb0a8139a36138639a37219c158b9415412b68d316235061a72e57da5509c188", 383865472ULL},
    SourceReceipt{"layers-57.safetensors",
                  "d7616ad33f9256342573ff85b3f2a0e368dd120257c0c7158564587036119d95", 383865472ULL},
    SourceReceipt{"layers-58.safetensors",
                  "a8dff0e37d0e3903cc29711b935c2865ccd38bd930e7487ae2f4bedbd18ff185", 383865472ULL},
    SourceReceipt{"layers-59.safetensors",
                  "573ed65fd455ec9bd811e95946ea422e08ac36860fdff6968a6d108263a54175", 372313760ULL},
    SourceReceipt{"layers-6.safetensors",
                  "2fea2aaa61d566ba8af27ee89d29d9ee9f1c7f6fbe692772d9ba61fc45109ef6", 383865448ULL},
    SourceReceipt{"layers-60.safetensors",
                  "9a19c30b190bf552eb424af16103f610bcd944fb276b3275eb7c73849799b7de", 383865472ULL},
    SourceReceipt{"layers-61.safetensors",
                  "ff744debd4dd0eef450ed24473df57680db404914302e7147a3b72154131f4a0", 383865472ULL},
    SourceReceipt{"layers-62.safetensors",
                  "d9b3b9e472f78bcadf62c446084833bb549faff9e730b21219f1f80d583eff23", 383865472ULL},
    SourceReceipt{"layers-63.safetensors",
                  "59ba4a3af5e6bc2008c2d6b5d9be8eeaf255cddc0aaf8a0d9583b496bb2e3ae0", 372313760ULL},
    SourceReceipt{"layers-7.safetensors",
                  "f2e0137e878016a7afdb2314972e0cbbe2461a67b00eb1d691b4de8ea2665da8", 372313744ULL},
    SourceReceipt{"layers-8.safetensors",
                  "1721b7bcd730891c224b70a7b6147e44a574a2d6c4d924760acf97728249c92c", 383865448ULL},
    SourceReceipt{"layers-9.safetensors",
                  "0a21e07065b5bb04adc339300dea1872cc48ab8eab3b02df092f7cbc67c8d6f6", 383865448ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "f0838c766951bdfe76d6afbdb2771a8f67aaa2231dedb3d33cebd817729843a2", 137335ULL},
    SourceReceipt{"mtp.safetensors",
                  "e5e4464a3793cc261de536592830bca40e7f3af159ed038c358f5660917cf43b", 477202224ULL},
    SourceReceipt{"outside.safetensors",
                  "ddff1d6665a2b39f2612fce0ef955e2436724c565bfbcbc127c7ffd078b698ff",
                  6007102112ULL},
    SourceReceipt{"preprocessor_config.json",
                  "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390ULL},
    SourceReceipt{"tokenizer.json",
                  "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", 12809320ULL},
    SourceReceipt{"tokenizer_config.json",
                  "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27", 17928ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", 385ULL},
};

// Qwen3.8-27B NVFP4 (NV4-REGATE, Q27-NV4-BF16): nvidia/Qwen3.8-27B-NVFP4@482ca0f3.
constexpr std::array kQwen38DenseNvfp4Sources{
    SourceReceipt{"chat_template.jinja",
                  "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", 8952ULL},
    SourceReceipt{"config.json", "71fa01bb64de20971045cd82a82c0ebb25a54e1b0a3f09ef23cf5479e9c54df8",
                  87506ULL},
    SourceReceipt{"generation_config.json",
                  "8a3a817a9d330f6f9e62f048fe62a48594946c4a5c4cb314a8011316d5094986", 214ULL},
    SourceReceipt{"hf_quant_config.json",
                  "5f4aaa9e462ddb26a9790ab459eee69d100b9ade7541f0c86038e925c013f80b", 53760ULL},
    SourceReceipt{"model-00001-of-00003.safetensors",
                  "7d0fd155118901373eb0fd13ed3aae68f95be747bc205be72ebc41739c25ee80",
                  9965652544ULL},
    SourceReceipt{"model-00002-of-00003.safetensors",
                  "98a7e9486baa860c792c9463a770cb9d017696bdd17606300a5b9334149f4c27",
                  9985757064ULL},
    SourceReceipt{"model-00003-of-00003.safetensors",
                  "0506ad35dc21469708e7813bd76c592cef08bd0317b4a1fe899745ebe2435271",
                  1970287672ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "7aa103a2582b7d26631988de33dea19e8a308ee9c239e8e14feb374af30905e2", 214866ULL},
    SourceReceipt{"preprocessor_config.json",
                  "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390ULL},
    SourceReceipt{"processor_config.json",
                  "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1", 1191ULL},
    SourceReceipt{"tokenizer.json",
                  "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", 12809320ULL},
    SourceReceipt{"tokenizer_config.json",
                  "e5d078b00e6c1223b32444db8c1001dc71d86ceef8ee706b5bf084c3a43a1f9c", 1121ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", 385ULL},
};

constexpr std::array kQwen2Fp16Sources{
    SourceReceipt{"qwen2.5-0.5b-instruct-fp16.gguf",
                  "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc",
                  1266425696ULL},
};

constexpr std::array kQwen2Trellis40Sources{
    SourceReceipt{"config.json", "966657b7e8c331ea16127a868eb6d6ff16ad0b16a5ee39d26279e12de0a3205c",
                  996ULL},
    SourceReceipt{"generation_config.json",
                  "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6", 242ULL},
    SourceReceipt{"model.safetensors",
                  "66b61bd1ca3ebb0fc1cea29148eda8bdaca45d232c6a7e319c6d2835b65c066b", 588951098ULL},
    SourceReceipt{"tokenizer.json",
                  "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539", 7031645ULL},
    SourceReceipt{"tokenizer_config.json",
                  "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583", 7305ULL},
};

constexpr std::array kQwen2Trellis45Sources{
    SourceReceipt{"config.json", "dcd945f38ba6e7835c8c281a45c03d9a20759d03afe5761d09def8c62aa11f3c",
                  923ULL},
    SourceReceipt{"generation_config.json",
                  "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6", 242ULL},
    SourceReceipt{"model.safetensors",
                  "94c45f9838a56fbf23f43d0a04c47e187d840dd97f17b4a027a69a20339762bc", 611257914ULL},
    SourceReceipt{"tokenizer.json",
                  "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539", 7031645ULL},
    SourceReceipt{"tokenizer_config.json",
                  "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583", 7305ULL},
};

constexpr std::array kLlama32Q8Sources{
    SourceReceipt{"Llama-3.2-1B-Instruct-Q8_0.gguf",
                  "432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3",
                  1321083008ULL},
};

constexpr std::array kLlama32Q4kmSources{
    SourceReceipt{"Llama-3.2-1B-Instruct-Q4_K_M.gguf",
                  "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83", 807694464ULL},
};

// bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17e749a471ccb62ade694486011a75cda3
// and bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934c45cb839d84c8ca01d87f1cfa51aaa3f
// (F9a, docs/experiments/m35-f9a-phi35-commandr; sizes and digests from the
// archive's llmp-archive.json, the file receipts the importer stores).
constexpr std::array kPhi35Q8Sources{
    SourceReceipt{"Phi-3.5-mini-instruct-Q8_0.gguf",
                  "76fbf02f6fe92af57dbd818409bc8a0240026f1f3609bb405c3be94c973fb823",
                  4061222688ULL},
};

constexpr std::array kCommandR7bQ8Sources{
    SourceReceipt{"c4ai-command-r7b-12-2024-Q8_0.gguf",
                  "cd7281ec7974bb5810d8f6c922801d6fff3e8bd761073942757dcef990ca9b4d",
                  8541100160ULL},
};

// prism-ml/Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292 and
// prism-ml/Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d
// (F9b + F9b-SPEED + F9b-C1-SPEED, docs/experiments/m35-f9b/README.md and
// docs/experiments/m35-f9b-speed/README.md).
constexpr std::array kBonsaiQ1Sources{
    SourceReceipt{"Bonsai-27B-Q1_0.gguf",
                  "17ef842e47450caeb8eaa3ebfbbab5d2f2278b62b79be107985fb69a2f819aa0",
                  3803452480ULL},
};

constexpr std::array kTernaryBonsaiPq2Sources{
    SourceReceipt{"Ternary-Bonsai-27B-PQ2_0.gguf",
                  "e4781999f1997ef97ce0c58d05750835acc999d18d83ee6489ba7ac7b14cb5f6",
                  7165121600ULL},
};

// Llama 3.3 70B Instruct in its three 4-bit affine formats (F11, F11-3;
// docs/experiments/m35-f11-llama33-70b, m35-f11-3): AWQ
// casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14,
// act-order GPTQ shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d46e362291821aaefb0a38b632f1190a8
// and act-order compressed-tensors
// RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b92f5ea8023d6c70f790feb8e05269812
// (sizes and digests the importer stored, each the archive's llmp-archive.json).
constexpr std::array kLlama33AwqSources{
    SourceReceipt{"config.json", "1da1d369c9996294fe4312600eaa1f632aa33cdc8068c079a5b6930aba29d6f4",
                  1198ULL},
    SourceReceipt{"generation_config.json",
                  "89c8864a358b71da10de929109451fc9ad6a6facfda6bf09918ea54c8dd64bf4", 184ULL},
    SourceReceipt{"model-00001-of-00009.safetensors",
                  "a41869ade591c1ee5eb60ab4ab5b67b1a8914c0d63be3c8cd4893a6e11d6b0ea",
                  4969219128ULL},
    SourceReceipt{"model-00002-of-00009.safetensors",
                  "372c6e5d53bd9726764eee52767b6b6e7aab86064ad68b6d0dc9159cb8d62cd8",
                  4890226896ULL},
    SourceReceipt{"model-00003-of-00009.safetensors",
                  "031eb2b792004adf6951277961416a1c79a85eb7d00aece7b36cf7406d4e1d79",
                  4890226992ULL},
    SourceReceipt{"model-00004-of-00009.safetensors",
                  "0373710c96a080acb09edf28f5253000d7397bc2312a3151161d34f01b47d07c",
                  4890226992ULL},
    SourceReceipt{"model-00005-of-00009.safetensors",
                  "59e6ac9a5c957fa91d5144d3661415cba18ad0e59942de539d2e833fb817a0d3",
                  4890226992ULL},
    SourceReceipt{"model-00006-of-00009.safetensors",
                  "bbdb8bcfcd6cedb7814ecdcf934082bdb13361c2c4535aa75667526e4c90eee5",
                  4890226992ULL},
    SourceReceipt{"model-00007-of-00009.safetensors",
                  "e5c06d7d26de6ee70e34e7792511df797b0378050e29b66817f15a69f460c635",
                  4890226992ULL},
    SourceReceipt{"model-00008-of-00009.safetensors",
                  "f3278e3fcf78897099582adc05e951ff6e3a0b99895422900a1a2c5359777cfe",
                  3356068840ULL},
    SourceReceipt{"model-00009-of-00009.safetensors",
                  "0349dd5ce2807e440204d54df109b7540c0b90fc9a450097d47ccde5de358c7a",
                  2101346432ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "6eb9371b27406ae051ec627192c5c714db8c738713133e6e37ed371e378cab1a", 151233ULL},
    SourceReceipt{"special_tokens_map.json",
                  "94e708c3f5e64acf85bbe5ad01467a1248faadb73e83b41793087ecced586e8f", 454ULL},
    SourceReceipt{"tokenizer.json",
                  "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b", 17209920ULL},
    SourceReceipt{"tokenizer_config.json",
                  "5c756ad6048c884974a331963ae3c3e1624b548a11174dadda02a69041c87352", 55425ULL},
};

constexpr std::array kLlama33GptqSources{
    SourceReceipt{"config.json", "38e0d92b9730c9dd4a82bb938961c26ef23f9f2e12449f0eb50646bde0153a15",
                  1446ULL},
    SourceReceipt{"generation_config.json",
                  "2fff3b8b523fc0b5aeb23d62d093f31c4576a7282b74179d864da0653eef4ffa", 189ULL},
    SourceReceipt{"model-00001-of-00008.safetensors",
                  "0f2a8d9e38a031173d533d2f5bb8e8bfd53ab8b0ece6e2257aa3068452d0d6ad",
                  5336702760ULL},
    SourceReceipt{"model-00002-of-00008.safetensors",
                  "01987b2369d3dbe8e65c6b4570c701b385f60dcda89a88242343b67d1edca025",
                  5338537784ULL},
    SourceReceipt{"model-00003-of-00008.safetensors",
                  "8e2673434243b39314bb80a6209b73f4a190f1eaf1859aa64c6dee6998b38e29",
                  5338537784ULL},
    SourceReceipt{"model-00004-of-00008.safetensors",
                  "a51710044b730678374bd47ffc723738fbf902553f0f62914d542e1bf1319cd5",
                  5338537784ULL},
    SourceReceipt{"model-00005-of-00008.safetensors",
                  "7b5745a4fa156a9170149962cc724a2db700f54cd29da60467661a80604b7fa0",
                  5338537784ULL},
    SourceReceipt{"model-00006-of-00008.safetensors",
                  "7db7a3a756fa89490cf831b581b6b57c951c96e5c9f934e483c668b554a862e3",
                  5338537784ULL},
    SourceReceipt{"model-00007-of-00008.safetensors",
                  "b8bc14315a708fce1072d9525d54d4807f299f36ab4b140675bf1e2c1763d69b",
                  5338537784ULL},
    SourceReceipt{"model-00008-of-00008.safetensors",
                  "749ffb2e83aaffd994403174372eb7ea2baf4cc2daa7993a48e7c2b8698ee56f",
                  2425031488ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "72f9c32919d03c859f432fa40c73c6bc7e768315ab6b6de4dde46ef147cf64f3", 205827ULL},
    SourceReceipt{"special_tokens_map.json",
                  "b7455f0e8f00539108837bfa586c4fbf424e31f8717819a6798be74bef813d05", 68ULL},
    SourceReceipt{"tokenizer.json",
                  "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b", 17209920ULL},
    SourceReceipt{"tokenizer_config.json",
                  "5c756ad6048c884974a331963ae3c3e1624b548a11174dadda02a69041c87352", 55425ULL},
};

constexpr std::array kLlama33CtSources{
    SourceReceipt{"config.json", "fb544209f04cab11cf2c195c588a42ce807e01a0fb50ff62234f378f01740033",
                  1727ULL},
    SourceReceipt{"generation_config.json",
                  "89c8864a358b71da10de929109451fc9ad6a6facfda6bf09918ea54c8dd64bf4", 184ULL},
    SourceReceipt{"model-00001-of-00008.safetensors",
                  "7fa1c23d1a104e603fe0465b4e5f3cb070a380bceadd70993f98f67cf0b8a92c",
                  4949695672ULL},
    SourceReceipt{"model-00002-of-00008.safetensors",
                  "f45f696216c90902d230babf4f87ffbd9403c829ab423634bf40788ffa2354cb",
                  4978039408ULL},
    SourceReceipt{"model-00003-of-00008.safetensors",
                  "5a35096b7a1c2e5c639b06e2c87ff82ce64ce8b272f929e5954f86c0d940a572",
                  4978154432ULL},
    SourceReceipt{"model-00004-of-00008.safetensors",
                  "6857f4bafa6cafbdfe001c800f1bbf0a40f024a1a6aa6ad85319c88aed05d0df",
                  4934885512ULL},
    SourceReceipt{"model-00005-of-00008.safetensors",
                  "1efc9ad4cc7a3946b4b7a83125a388fa15f156c8a8e3413477d39d63f3a08832",
                  4978039528ULL},
    SourceReceipt{"model-00006-of-00008.safetensors",
                  "86d67f5728e3c780ee6937b5110f204002ecee4a72459ecd7b6c280569f0a93e",
                  4978039520ULL},
    SourceReceipt{"model-00007-of-00008.safetensors",
                  "b297d63571f4f9bc26b3f2cdd04e39ed5a74f547da1f8e296a0b43a4ffd80488",
                  4978154432ULL},
    SourceReceipt{"model-00008-of-00008.safetensors",
                  "fadd5f2ef279951ed4debfc9a1f67dc42851e54155c82f4603a91cbfebf9109f",
                  4750578576ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "ef8fd8d38932c859c04d223457afa49a382b192ad483fe9d3127b84600a9783a", 210204ULL},
    SourceReceipt{"special_tokens_map.json",
                  "94e708c3f5e64acf85bbe5ad01467a1248faadb73e83b41793087ecced586e8f", 454ULL},
    SourceReceipt{"tokenizer.json",
                  "6d6ac704828f6cfd71c712c87981b13c4a03d87fb49b2c0dd0db0fa817d2a6e2", 17210019ULL},
    SourceReceipt{"tokenizer_config.json",
                  "5c756ad6048c884974a331963ae3c3e1624b548a11174dadda02a69041c87352", 55425ULL},
};

// ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747 (F1,
// docs/experiments/m35-qwen38-27b). Its three converter folds are the
// source's own; the importer applies none.
constexpr std::array kQwen38DenseGgufSources{
    SourceReceipt{"Qwen3.8-27B-Q4_K_M.gguf",
                  "c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747",
                  18973870528ULL},
};

// FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9ec432e38872ec9d9707183642cf885ad6
// (F17 + Q35-C9 + Q35-DQ + Q35-SPEED): GGML NVFP4 dense hybrid (qwen35).
constexpr std::array kQwen354bNvfp4GgufSources{
    SourceReceipt{"qwen3.5-4b-nvfp4.gguf",
                  "317ef79785a9380ac72d23ab33af9376afd926b4c0781fae246f033daf91a05f",
                  2543899424ULL},
};
constexpr std::array<std::string_view, 3> kQwen354bNvfp4GgufFolds{
    "gdn.value_heads_tiled",
    "norm.plus_one",
    "ssm.a_neg_exp",
};
constexpr std::array kQwen354bNvfp4GgufFoldTensors{
    ApprovedTransform{"gdn.value_heads_tiled", 192,
                      "8c56f39ce6fc92cd93c358665f5dd2a69a80269f3125af285eca7ab5ff37446e"},
    ApprovedTransform{"norm.plus_one", 81,
                      "1c976cd7a1e23806b0c38a14e6271af4f768b607320e316806f6b18023c7fe78"},
    ApprovedTransform{"ssm.a_neg_exp", 24,
                      "3bd34ddca814c6c204391997e5f625f76d9a8e3d75564b64a4f16e22504aad2b"},
};

// Its MTP drafter, the same revision's (llama.cpp's `--mtp` conversion,
// Q4_0: the quantization llama.cpp's own sibling pick pairs with a 4-bit
// target; docs/experiments/m35-qwen38-27b-mtp).
constexpr std::array kQwen38DenseMtpSources{
    SourceReceipt{"mtp-Qwen3.8-27B-Q4_0.gguf",
                  "c5be331f82fb61f5304adfa00ccd60c6743c8ce52255d66fa863446231d49ba4",
                  1680271776ULL},
};

// Its DFlash2 drafter (P2b, docs/experiments/m35-qwen38-27b-dflash2): the same
// revision's dflash-Qwen3.8-27B-Q4_0.gguf.
constexpr std::array kQwen38DenseDflash2Sources{
    SourceReceipt{"dflash-Qwen3.8-27B-Q4_0.gguf",
                  "0a994382adf17c720c9e5d4292f57344f3b445f058d3e9d5b0f601ae7d6ca3c4",
                  1094346080ULL},
};

// ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb
// (F2, docs/experiments/m35-ornith-35b): llama.cpp's `qwen35moe` conversion;
// the converter's folds are the source's own, and its trailing MTP block
// (blk.40) is not the trunk's.
constexpr std::array kOrnithGgufSources{
    SourceReceipt{"Ornith-1.5-35B-Q4_K_M.gguf",
                  "42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f",
                  21713463040ULL},
};

// meta-models/Muse-Glimmer-30B-GGUF@70bf1b61ac09f91b24d39038091b41c582bc5d7a
// (F3, docs/experiments/m35-muse-glimmer-30b): Meta's `muse-glimmer` conversion;
// the converter folds the norms' +1 and the query scale into the weights.
constexpr std::array kMuseGlimmerGgufSources{
    SourceReceipt{"Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
                  "4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e",
                  16756683904ULL},
};

// meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6 (Pre-M4 Stream B3/B4/B5,
// docs/experiments/prem4-muse15-b5/README.md): Q4_K target and Q4_K DFlash-2
// 5-layer block speculative drafter.
constexpr std::array kMuse15GgufQ4kSources{
    SourceReceipt{"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                  "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
                  15686273440ULL},
};

constexpr std::array kMuse15GgufDflash2Sources{
    SourceReceipt{"dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                  "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
                  1883980192ULL},
};

// ggml-org/gpt-oss-120b-GGUF@238abdd290bb874b90a5da1b4549881b7d05c091 (F4,
// docs/experiments/m35-gpt-oss-120b): MXFP4 experts, Q8_0 attention and
// head, F32 norms, biases, router and sinks; no folds.
constexpr std::array kGptOss120bGgufSources{
    SourceReceipt{"gpt-oss-120b-MXFP4.gguf",
                  "582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d",
                  63387346208ULL},
};

// turboderp/gpt-oss-120b-exl3@2afc5709f5cd74889dbf1ce0932b03f33edec515 (GO-EXL3,
// GO-EXL3-SPEED, docs/experiments/m35-go-exl3, m35-go-exl3-speed): 4.02 bpw EXL3
// (mul1), 128-padded trellises (2,880 -> 2,944), companion F16 biases trimmed to
// logical width at import; no folds.
constexpr std::array kGptOss120bTrellisSources{
    SourceReceipt{"chat_template.jinja",
                  "a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146", 16738ULL},
    SourceReceipt{"config.json", "2d671d1a783b09b3f0dc30527ccd1ebcfba01c742dc324b44542c030e2f94eed",
                  2701ULL},
    SourceReceipt{"generation_config.json",
                  "f9970ada892d2d1f72e3ed0a6535ccebadd11897318794ca671d8c7014c957da", 177ULL},
    SourceReceipt{"model-00001-of-00008.safetensors",
                  "0af6a243f801cffab0a61537a0f0607cc6d33af76e1e067dbb35fdaa7cc23f53",
                  7927300486ULL},
    SourceReceipt{"model-00002-of-00008.safetensors",
                  "78dd35da552f83e97d237d1e00d0dd9e0b6bdaa2be16d16b0f5e70f1e73f4c51",
                  8461289303ULL},
    SourceReceipt{"model-00003-of-00008.safetensors",
                  "9708a381c999545d04e964c52ae346fd671fde7fcdc239d76fccb543bc9153d8",
                  8461297083ULL},
    SourceReceipt{"model-00004-of-00008.safetensors",
                  "54175dccfd14a2bc837a6cb04808a499cddea620758517e73ff5682ee6224707",
                  8461299028ULL},
    SourceReceipt{"model-00005-of-00008.safetensors",
                  "b22c1a1e637a4c0463a2709ce86cc5aed6b615bdf29ab80377df4eee61e3f2a4",
                  8461299028ULL},
    SourceReceipt{"model-00006-of-00008.safetensors",
                  "5d2f928a45654535eb1fe21d6f60727933e1a692c0f03d4a13159fcd7457d4e8",
                  8461299028ULL},
    SourceReceipt{"model-00007-of-00008.safetensors",
                  "ad2ae9d43553e7ab8def3fb5d323396352f4739399c63e2cd5a88ec1fb1147f8",
                  8461299028ULL},
    SourceReceipt{"model-00008-of-00008.safetensors",
                  "f14b05a1650cf26ba290e1465663788518098e108ca2037ef441ba95751f6e7c",
                  3828934638ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "9baf08a3376c79d80e19e727b7e6e6efa011b48f9903ff2b2ba9119354625849", 6463104ULL},
    SourceReceipt{"special_tokens_map.json",
                  "dd5e191d20c12d2fee1da5bae14ca1db0f5f4215300af691f23cdee97120a293", 98ULL},
    SourceReceipt{"tokenizer.json",
                  "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3", 27868174ULL},
    SourceReceipt{"tokenizer_config.json",
                  "9279e942392b742d633c7adbb89ebe002c98399db8926a7af5125c726f404070", 4200ULL},
};

// ggml-org/gpt-oss-20b-GGUF@ef9b12f2ff56c69cf32153a02784e7a3c88bf524 (GO-20B,
// docs/experiments/m35-go20b): MXFP4 experts, Q8_0 attention and head, F32
// norms, biases, router and sinks; no folds, experts sliced at import.
constexpr std::array kGptOss20bGgufSources{
    SourceReceipt{"gpt-oss-20b-MXFP4.gguf",
                  "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
                  12109566624ULL},
};

// benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b830eb950c705967aea6130601a8e1f74a5
// (MIMO-EXL3, MIMO-EXL3-SPEED, docs/experiments/m35-mimo-exl3, m35-mimo-exl3-speed):
// 2.27 bpw EXL3 (mul1 codebook, mixed 2.0/2.5/3.0/4.0/6.0 bpw), 48 layers (9 GA +
// 39 SWA-128 with sinks), layer 0 dense + 47 MoE layers of 256 experts top-8; no folds,
// experts sliced at import.
constexpr std::array kMimoV26FlashRlTrellisSources{
    SourceReceipt{"chat_template.jinja",
                  "853650bee57bf95020373e4c928bd5a4b41b9915adf964a77711d2b49a291887", 3868ULL},
    SourceReceipt{"config.json", "d43916d3b3c291dae7c32042680d24dda5e889ecd0332d554e3bcb912a0e5b98",
                  10183ULL},
    SourceReceipt{"generation_config.json",
                  "eecf00d9701921271c904a916c425ba6db61bcd190902e200d0a322bfd5572dd", 195ULL},
    SourceReceipt{"model-00001-of-00012.safetensors",
                  "f452ed5b4a9b51eba34d260f4d098ee1ba28cc8dc4619d80586a25dffa985402",
                  7591205314ULL},
    SourceReceipt{"model-00002-of-00012.safetensors",
                  "88b290a0be882bb82fe0182b25a16a5a99ae34c38c0c98ee0223cf686e386c00",
                  8290843599ULL},
    SourceReceipt{"model-00003-of-00012.safetensors",
                  "55399c9202deb66018887364a192cc5307c42e9c281b87c5d8cb7487ecce4e7c",
                  8290849784ULL},
    SourceReceipt{"model-00004-of-00012.safetensors",
                  "8381a4b8c6c88b96aca64fc72724bf872368e2826f351dc93742dedbbd41e6e3",
                  8354240348ULL},
    SourceReceipt{"model-00005-of-00012.safetensors",
                  "1e366cdfa50babf9d0cd2f338d6a46d7215d37dddc2bdd9f372a17037a63c629",
                  8351091302ULL},
    SourceReceipt{"model-00006-of-00012.safetensors",
                  "a18a901784a31b29624753f921e62a6d81c4d93af39d94323128a94d227bf5f0",
                  8351091302ULL},
    SourceReceipt{"model-00007-of-00012.safetensors",
                  "91d22b62679b661757e7d2644249f3f0c4b5b4c7c16a158d2c93973690982e81",
                  8351091302ULL},
    SourceReceipt{"model-00008-of-00012.safetensors",
                  "eb0641ab4dc62688ac2f696db9429ff564210fdb9804335cdee5efe424213269",
                  6680242386ULL},
    SourceReceipt{"model-00009-of-00012.safetensors",
                  "0cda769af32e1dc5661b142e4a1ba264205d140c52237723ec596ef0a79e09be",
                  8294005016ULL},
    SourceReceipt{"model-00010-of-00012.safetensors",
                  "c0f7c680e7beec75329acafc97478b8e208d95e0f55402a8f684be1ae2e81eef",
                  8290855970ULL},
    SourceReceipt{"model-00011-of-00012.safetensors",
                  "87e5e49c1d404ec711dc96b1f582d1b12da9220d829a6f6f84c9cac92392607e",
                  8290864253ULL},
    SourceReceipt{"model-00012-of-00012.safetensors",
                  "8dc386989f8db1fcafbb2c50fcd13c903e03b45ce127cba645e2173b58482087",
                  2436681092ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "b76c950bc78ed285185de45d45970e85916262df33f66326de41247a034b2212", 13548475ULL},
    SourceReceipt{"preprocessor_config.json",
                  "b269e51bdc1c53ef7c82522984378513f462869cf83c4c75ec3f98bd92aa7972", 350ULL},
    SourceReceipt{"tokenizer.json",
                  "ff15eb925890d6b71b5160de4b846fbd13178438ab463b38ecc953e8cd1dcb3e", 11423823ULL},
    SourceReceipt{"tokenizer_config.json",
                  "413a7845f52943ccf4de0e5c838414507d16c44dbf573da9e20bc8902b384d06", 12150ULL},
};

// unsloth/GLM-4.7-Flash-GGUF@0d32489e Q8_0 (F5, docs/experiments/
// m35-glm-4-7-flash): Q8_0 projections, embedding and head, F32 norms, router
// and expert bias; no folds, no NextN block in the file.
constexpr std::array kGlm47FlashQ8Sources{
    SourceReceipt{"GLM-4.7-Flash-Q8_0.gguf",
                  "8c0922b03326932a40315ce92bbee01cc836ad18664268019143c898bdd7dd0b",
                  31842799968ULL},
};
// unsloth/GLM-4.7-Flash-GGUF@0d32489e MXFP4_MOE and Q4_K_M (GLM-F5, GLM32K, GLM-MX-QGATE).
constexpr std::array kGlm47FlashMxfp4Sources{
    SourceReceipt{"GLM-4.7-Flash-MXFP4_MOE.gguf",
                  "ecf4f3fd9448e45d01e1cacb54d9feaf308253d77e97893fac22b78bd9d04c4e",
                  16968499296ULL},
};
constexpr std::array kGlm47FlashQ4kmSources{
    SourceReceipt{"GLM-4.7-Flash-Q4_K_M.gguf",
                  "29837ed2c0fc5f51981adf8ac8083fcf80743c598381f13e9f06cbad0498b174",
                  18312339808ULL},
};

// bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe47 Q8_0
// (F6-KIMI, docs/experiments/m35-f6-kimi): 20 KDA + 7 MLA NoPE layers, 256
// routed experts + 1 shared expert, ssm.a_neg_exp folded at import, experts
// sliced at import.
constexpr std::array<std::string_view, 1> kKimiLinearFolds{"ssm.a_neg_exp"};
constexpr std::array kKimiLinearSources{
    SourceReceipt{"moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0-00001-of-00002.gguf",
                  "8b9902c6072803a56f89ab515c363d433117b2ba601989565a3aa9c0836771bc",
                  39761166432ULL},
    SourceReceipt{"moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0-00002-of-00002.gguf",
                  "999d77a85f36d296c557e26a4a0ced2c628c6f1faed79ca3550442d7c02a45c5",
                  12487220000ULL},
};

// Mistral Small 4 119B (F8, docs/experiments/m35-f8-mistral-small-4): unsloth's GGUFs
// (unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721, MXFP4_MOE and UD-Q4_K_XL, three shards
// each; no folds) and turboderp's EXL3 exports (turboderp/Mistral-Small-4-119B-2603-exl3, 2.03 bpw
// @2a11afcd, 3.03 @0c2fc726, 4.03 @1aabb209; mla.kv_b_split folded at import per slice KVB);
// experts sliced at import.
constexpr std::array<std::string_view, 1> kMistral4TrellisFolds{"mla.kv_b_split"};
constexpr std::array kMistral4Mxfp4Sources{
    SourceReceipt{"Mistral-Small-4-119B-2603-MXFP4_MOE-00001-of-00003.gguf",
                  "a46511af19832459a6a967c5a259d5b824c808017d33683d281fa0144c690009", 7875616ULL},
    SourceReceipt{"Mistral-Small-4-119B-2603-MXFP4_MOE-00002-of-00003.gguf",
                  "89ab81ea411fff16829a2b79632225f844ca4b4386d5c5d25f1bc7d8d418a484",
                  48912374208ULL},
    SourceReceipt{"Mistral-Small-4-119B-2603-MXFP4_MOE-00003-of-00003.gguf",
                  "492313b6d897651cf917968d2e3b5ee66793a20cb35144752ffe7ca560679743",
                  22892579360ULL},
};

constexpr std::array kMistral4UdQ4kxlSources{
    SourceReceipt{"Mistral-Small-4-119B-2603-UD-Q4_K_XL-00001-of-00003.gguf",
                  "fd3cc46082e4e64eb623eea4611b02583d1de4c20a59411bf1820925d5117dfe", 7875616ULL},
    SourceReceipt{"Mistral-Small-4-119B-2603-UD-Q4_K_XL-00002-of-00003.gguf",
                  "f51e11020a2f36c542f3bdfda4c7e127d8d2a865e85a982e0a9185fa60d7b8f7",
                  49697757344ULL},
    SourceReceipt{"Mistral-Small-4-119B-2603-UD-Q4_K_XL-00003-of-00003.gguf",
                  "9dc960d67fb1ef23029d24878b4cf6c63b743ab26cf9137402549591bd770c50",
                  24456006464ULL},
};

constexpr std::array kMistral4Trellis2Sources{
    SourceReceipt{"chat_template.jinja",
                  "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb", 15168ULL},
    SourceReceipt{"config.json", "44ba1fc01de731b66a2a301ccd504537fdf824a60fa8ac8cbf87febe8d86a59e",
                  3143ULL},
    SourceReceipt{"generation_config.json",
                  "28133232e34985995465918c59046b361186c9a707cfc4de90571fac028cb2f5", 132ULL},
    SourceReceipt{"model-00001-of-00004.safetensors",
                  "21dc85f463a9676e98127184da89cc5ebb12c5ff108ca5726edd0295e3d96409",
                  7797603161ULL},
    SourceReceipt{"model-00002-of-00004.safetensors",
                  "04805bee7d8e6413b02fcc6b354f2c8ad52c04a5e4659a1bc3fe07db72dfe5ed",
                  8404834906ULL},
    SourceReceipt{"model-00003-of-00004.safetensors",
                  "b07fb083acc18d1a9b07ff7a680b3f15d788a9de27c2975a8a65a40795bf3761",
                  8404838048ULL},
    SourceReceipt{"model-00004-of-00004.safetensors",
                  "0a65082ea4a0c4a03ceb772d77c3d2f0618b17e1515204d2b025c600014af59c",
                  7983776561ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "849925a60214e949e329527659dc9f99e1d363119cecc4b5108df5af8f456d02", 6099034ULL},
    SourceReceipt{"processor_config.json",
                  "75fd59fef06dfa512cda2a8db466816f65dce0577d767088e1cac60335051da6", 701ULL},
    SourceReceipt{"tokenizer.json",
                  "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd", 17077420ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3652d4cf7e8bd9f8d4cd9fd8df4ae7f47647a9846dadc6e45b1c09d8a88fc7ec", 21140ULL},
};

constexpr std::array kMistral4Trellis3Sources{
    SourceReceipt{"chat_template.jinja",
                  "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb", 15168ULL},
    SourceReceipt{"config.json", "5f7f15a7fda85385f9c889c7196f355d35f69fdb7ea3181239b3f7c40c935197",
                  3143ULL},
    SourceReceipt{"generation_config.json",
                  "28133232e34985995465918c59046b361186c9a707cfc4de90571fac028cb2f5", 132ULL},
    SourceReceipt{"model-00001-of-00007.safetensors",
                  "ea2b4b39ee99b98bbac28e270e30b050a42e182511aa2c6189ba302e90562cc4",
                  8571485345ULL},
    SourceReceipt{"model-00002-of-00007.safetensors",
                  "3ed9a6e292cfde931d2afc005f91596536aa7be2742a1d572f0b86d3560f1c08",
                  7497743710ULL},
    SourceReceipt{"model-00003-of-00007.safetensors",
                  "0d70a118eaee215f0e603677fd0c938575cc24d79d8b8238321a011c2e2f0c4d",
                  7497749994ULL},
    SourceReceipt{"model-00004-of-00007.safetensors",
                  "bfc1dc063cf5f729e4c27235265784bae9dbe7977e74519c309739c9f2e15f46",
                  7497749994ULL},
    SourceReceipt{"model-00005-of-00007.safetensors",
                  "8a263ab824fb540d9a1587c90c749abde0fa509e61240f5643e10e47c761098a",
                  7497749994ULL},
    SourceReceipt{"model-00006-of-00007.safetensors",
                  "5ab90c66d25318680326a82df86a835f94965d1a59f089408c57d621dbeae11c",
                  8588657387ULL},
    SourceReceipt{"model-00007-of-00007.safetensors",
                  "c37b6912795b68584e40486413f06b290061782c4bc3c2c11e3c30a336abfbc2", 168999441ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "7e0bc47168e9d0f4ae6640ee79f662852076eb569bcdb85a1ee770271d3bba6f", 6099034ULL},
    SourceReceipt{"processor_config.json",
                  "75fd59fef06dfa512cda2a8db466816f65dce0577d767088e1cac60335051da6", 701ULL},
    SourceReceipt{"tokenizer.json",
                  "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd", 17077420ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3652d4cf7e8bd9f8d4cd9fd8df4ae7f47647a9846dadc6e45b1c09d8a88fc7ec", 21140ULL},
};

constexpr std::array kMistral4Trellis4Sources{
    SourceReceipt{"chat_template.jinja",
                  "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb", 15168ULL},
    SourceReceipt{"config.json", "3f10b2003c9a84e6c74c5329f2919a1b68cb9a824fbe94fa28df47619bfde7cc",
                  3143ULL},
    SourceReceipt{"generation_config.json",
                  "28133232e34985995465918c59046b361186c9a707cfc4de90571fac028cb2f5", 132ULL},
    SourceReceipt{"model-00001-of-00008.safetensors",
                  "70ff70f75d17795d6dadab5e0e741c0622b54d4ec3c9b5644acc3481052a1ec7",
                  7708802537ULL},
    SourceReceipt{"model-00002-of-00008.safetensors",
                  "a285f29cb2f585eea204d50929d279df7a30ccdf9e32b392cf81efe82570a8e3",
                  8293823612ULL},
    SourceReceipt{"model-00003-of-00008.safetensors",
                  "d0c7963fcafd08b8bd29be5f16c76256f3b4500791867bf7a2e37fca5217835a",
                  8293829896ULL},
    SourceReceipt{"model-00004-of-00008.safetensors",
                  "ae0b38dbc9d8b20b768f223dd0c84a99bcb907b6513b957bd10f3457504e7305",
                  8293831467ULL},
    SourceReceipt{"model-00005-of-00008.safetensors",
                  "e54e5bb92ca7c4c0c72e7ec754635187cae91fc2af904638826abec28eccb4b2",
                  8293831467ULL},
    SourceReceipt{"model-00006-of-00008.safetensors",
                  "8be83f61823df57c13d85fd237e35c116274084fcc856e48f730c3092bc65eac",
                  8293831467ULL},
    SourceReceipt{"model-00007-of-00008.safetensors",
                  "d0b5adafa5120b81847e6b28c945350087b78dea15d0ae12fefc83bd4db64577",
                  8293831467ULL},
    SourceReceipt{"model-00008-of-00008.safetensors",
                  "5b89913e31676bdcb0a5073755bb7a929304a5da62d9876a19b73dcde3d838af",
                  4577438269ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "b996cf494b7b15079470fccad2edfc4b06e45993407b0361fe45fab790db66e9", 6099034ULL},
    SourceReceipt{"processor_config.json",
                  "75fd59fef06dfa512cda2a8db466816f65dce0577d767088e1cac60335051da6", 701ULL},
    SourceReceipt{"tokenizer.json",
                  "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd", 17077420ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3652d4cf7e8bd9f8d4cd9fd8df4ae7f47647a9846dadc6e45b1c09d8a88fc7ec", 21140ULL},
};

constexpr std::array kQwen38GgufSources{
    SourceReceipt{"Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf",
                  "268f81fdedf3149a538f252308927a4d5d1f6e062c178568a51e3b519744f8a8", 10946624ULL},
    SourceReceipt{"Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00003.gguf",
                  "cfe600b236b88c7fad1613a5ca5e83b9f2beb63cbd44c32b2be50a44747c695f",
                  49567921344ULL},
    SourceReceipt{"Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00003.gguf",
                  "f1912ba34c79427d2295a58dcb2b732b5931af5bef7a373c60557a57d9ee7250",
                  32382955968ULL},
};

constexpr std::array kQwen38ModelOptSources{
    SourceReceipt{"chat_template.jinja",
                  "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", 8952ULL},
    SourceReceipt{"config.json", "2d655dfa625c3c018f9685031367bc83f8532d3faf3333d7c838b2bdc13b8a7e",
                  109897ULL},
    SourceReceipt{"generation_config.json",
                  "735ec63e625c2086fbec18327233a03a7b060fddabfd7915af4e6fdcec3187a2", 2097ULL},
    SourceReceipt{"hf_quant_config.json",
                  "d60c54caa65317fd8f1338bdeb81b9014512ac8f21ec18da22541cb88c6784b7", 99088ULL},
    SourceReceipt{"model-00001-of-00034.safetensors",
                  "3f870511a20ad170c997517765f03d475bcd364ae1a6011491085cab620d3c39",
                  2841505880ULL},
    SourceReceipt{"model-00002-of-00034.safetensors",
                  "fe8f4bdbce28f4911f10460b75581b6c88a8ade9b836d2f1ec22c6bee6f976a8",
                  1575009800ULL},
    SourceReceipt{"model-00003-of-00034.safetensors",
                  "2b7d1312a660cf17bb05c34e1ac79570820f86fb1e1115108ee40562e48acb5e",
                  1575009808ULL},
    SourceReceipt{"model-00004-of-00034.safetensors",
                  "25ba4508c209a5cc54c04edb1edb8d0a0b5efa80e5f99637e2263fa78d6a25e8",
                  1575009808ULL},
    SourceReceipt{"model-00005-of-00034.safetensors",
                  "a9848067bb49f44b8339bcdca9d60ca74d801a6df874c979c6f901c8da6ff545",
                  1575009808ULL},
    SourceReceipt{"model-00006-of-00034.safetensors",
                  "66fc496b58675a90b94d9f36765fe67692dd8a4c966ec0692e076d751f835c8d",
                  1575009808ULL},
    SourceReceipt{"model-00007-of-00034.safetensors",
                  "68f89e84be13069bd9f2928b44a9f9638d628fd62be5abb6a4fc956c1af25ea9",
                  1575009808ULL},
    SourceReceipt{"model-00008-of-00034.safetensors",
                  "b8bdaa0a7b027dc0fa38c2e43bb31e8ddf9ba9288d3d0f28c422e6947241d96e",
                  1575009808ULL},
    SourceReceipt{"model-00009-of-00034.safetensors",
                  "6c5a85990b16a93f0e7e28fb76f56713d5cbc05bef494bb15360188f575746e9",
                  1575009808ULL},
    SourceReceipt{"model-00010-of-00034.safetensors",
                  "8734a1fc3b5857391fbf2252d4305391a9f77894b70577949f472fc75386582f",
                  1575009808ULL},
    SourceReceipt{"model-00011-of-00034.safetensors",
                  "29792378d43c9f70d9f3fbdd07d0ee24b38f81fe27aff25a02ba0d3cde8df13c",
                  1575009808ULL},
    SourceReceipt{"model-00012-of-00034.safetensors",
                  "b23e615ebefff4753d982d9ec6a8be6ad57353a8900146a3ec4e217f81c10e61",
                  1575009808ULL},
    SourceReceipt{"model-00013-of-00034.safetensors",
                  "9da7b4570fc3f13cb781e5aca5e79d0edfc10be5555a18bc7bda8f47459d5acf",
                  1575009808ULL},
    SourceReceipt{"model-00014-of-00034.safetensors",
                  "53e770d0bdf6261e30abaae2477aa0b50f6686511e0240514ded0fd65edbfeba",
                  1575009808ULL},
    SourceReceipt{"model-00015-of-00034.safetensors",
                  "03440de56d127ff58e72963aafd0de0574b825667330c50b4441bb300dae9f06",
                  1575009816ULL},
    SourceReceipt{"model-00016-of-00034.safetensors",
                  "ce2e0474ccb34c56003a61608b46d3a8f668c218a9993c1f861239df83afe77b",
                  1575009824ULL},
    SourceReceipt{"model-00017-of-00034.safetensors",
                  "57f84845e0b8bcab738e70f0f880e941f1baa8da14663293d7d40481288c73a0",
                  1575009824ULL},
    SourceReceipt{"model-00018-of-00034.safetensors",
                  "3477df0be60910576fc5a1f8159d8dbbf7847a03872b9cb53664808e1d5dfac8",
                  1575009824ULL},
    SourceReceipt{"model-00019-of-00034.safetensors",
                  "43c22213b2fe0990c7fc2aa54c0ea65062eb93253b4ea419914d1a655e64b23a",
                  2438722732ULL},
    SourceReceipt{"model-00020-of-00034.safetensors",
                  "b7143694bf8698c5b704ae9b3d492a0e9b8ef57bdda8ae6f3f29f264c183ad17",
                  5133924592ULL},
    SourceReceipt{"model-00021-of-00034.safetensors",
                  "522bbbc894183865726e06ca44021d275d03cc0e8dcd60a2c7074d870e811d37",
                  5194891408ULL},
    SourceReceipt{"model-00022-of-00034.safetensors",
                  "5a4789f6da6b386b09cb9093b0315fe12a816142958e4d8a4ae83e4fbaa066e7",
                  5133933936ULL},
    SourceReceipt{"model-00023-of-00034.safetensors",
                  "cd0aaef1c8688cb4e35b488048ede2a6b653e1d558b20d4657567df24dc8be13",
                  5194908864ULL},
    SourceReceipt{"model-00024-of-00034.safetensors",
                  "d07198edd38ae8740d556487729ae87be1e21e31a88cf6624c1b3f9d0fc6de76",
                  5188755712ULL},
    SourceReceipt{"model-00025-of-00034.safetensors",
                  "c7d5e642968679ca14d07bdb1e8c2187c59898611d05a6909c209738642c9519",
                  5133940040ULL},
    SourceReceipt{"model-00026-of-00034.safetensors",
                  "47a7c7a70188cb3dc318071a5278260c4b05d7ce1b69c3b99e7bf1c0e42c353b",
                  5194907416ULL},
    SourceReceipt{"model-00027-of-00034.safetensors",
                  "a81fedf160434806e81f36731c853fe4e3f973dea2f0817043987f32b4915a54",
                  5133940216ULL},
    SourceReceipt{"model-00028-of-00034.safetensors",
                  "91c5d479fe4de1035c430ad7fd3de9d15214a46fd786ca7909d1f2fa40ef603a",
                  5194907672ULL},
    SourceReceipt{"model-00029-of-00034.safetensors",
                  "f31c6f61968f6f9e85d469f31c55c82ab6c5f2bc54c1d7a0cd6b23ac45f0ce15",
                  5133939992ULL},
    SourceReceipt{"model-00030-of-00034.safetensors",
                  "df8627f5b8b0711b2ebf415c1f2549ef0b50f964e0babb560469b191b33c6a14",
                  5194908960ULL},
    SourceReceipt{"model-00031-of-00034.safetensors",
                  "654c8f9ae1ab5de393cbcdd46a13bd0d3d1c1005e575879e0e660d40ad9ef425",
                  5188755536ULL},
    SourceReceipt{"model-00032-of-00034.safetensors",
                  "7de2e680802ad92a0e019f875ebc07f2d5d82c8bca1c64b0f817d547bc3c9de7",
                  5133940208ULL},
    SourceReceipt{"model-00033-of-00034.safetensors",
                  "0fbcdf16c13cd830447efdcd3be19b82ec0e76b7f57f0e96952c1f2b62002b11",
                  5021547836ULL},
    SourceReceipt{"model-00034-of-00034.safetensors",
                  "fe0a0a227e39c4d02dc66c726d3e1ad87ef082e90a6b023ac90b2bb301672203",
                  1597270800ULL},
    SourceReceipt{"model-inputscales.safetensors",
                  "49c7d04606ff7c8f103b4d1fc9742b44649a2937b25ecc896a5450ab1020f308", 9669936ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "435eef76fc10fc6e932a208a1f85a86bc9c7ffc389b27b34ba83bb6a5d0371e9", 33074286ULL},
    SourceReceipt{"preprocessor_config.json",
                  "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390ULL},
    SourceReceipt{"tokenizer.json",
                  "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", 12809320ULL},
    SourceReceipt{"tokenizer_config.json",
                  "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27", 17928ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", 385ULL},
};

// The native importer's MTP drafter of the same checkpoint with Mia's
// 47,172-token draft head: its configuration documents, the shards holding
// mtp.* and lm_head.weight, and the head's list.
constexpr std::array kQwen38MtpSources{
    SourceReceipt{"config.json", "2d655dfa625c3c018f9685031367bc83f8532d3faf3333d7c838b2bdc13b8a7e",
                  109897ULL},
    SourceReceipt{"hf_quant_config.json",
                  "d60c54caa65317fd8f1338bdeb81b9014512ac8f21ec18da22541cb88c6784b7", 99088ULL},
    SourceReceipt{"mia-47172.txt",
                  "ee819d2560b52ba1351acdd1c4a0244b77bb60694a7660c6363097a482b0afb5", 274622ULL},
    SourceReceipt{"model-00033-of-00034.safetensors",
                  "0fbcdf16c13cd830447efdcd3be19b82ec0e76b7f57f0e96952c1f2b62002b11",
                  5021547836ULL},
    SourceReceipt{"model-00034-of-00034.safetensors",
                  "fe0a0a227e39c4d02dc66c726d3e1ad87ef082e90a6b023ac90b2bb301672203",
                  1597270800ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "435eef76fc10fc6e932a208a1f85a86bc9c7ffc389b27b34ba83bb6a5d0371e9", 33074286ULL},
    SourceReceipt{"chat_template.jinja",
                  "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", 8952ULL},
    SourceReceipt{"generation_config.json",
                  "735ec63e625c2086fbec18327233a03a7b060fddabfd7915af4e6fdcec3187a2", 2097ULL},
    SourceReceipt{"tokenizer.json",
                  "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", 12809320ULL},
    SourceReceipt{"tokenizer_config.json",
                  "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27", 17928ULL},
    SourceReceipt{"preprocessor_config.json",
                  "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", 385ULL},
};

constexpr std::array kQwen38MlxSources{
    SourceReceipt{"chat_template.jinja",
                  "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", 8952ULL},
    SourceReceipt{"config.json", "4efd5f41c47e8de9f55c678df4a237cbbc78e4d517dad42a906889f7d94f79a2",
                  5361ULL},
    SourceReceipt{"generation_config.json",
                  "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e", 202ULL},
    SourceReceipt{"model-00001-of-00022.safetensors",
                  "308f20b7e35a3e525f36eca0df286f6d1043cfeb621e7bbcf372a834c99cd66d",
                  5283195887ULL},
    SourceReceipt{"model-00002-of-00022.safetensors",
                  "8af1a616f2f39dbfe6ee92e959afb2414623fcb299aff1ced55984bfe810d608",
                  5250035137ULL},
    SourceReceipt{"model-00003-of-00022.safetensors",
                  "519a0472252ac9a51af020686f462aa6be82ce655f948fd5f054d70949de17a6",
                  5250035154ULL},
    SourceReceipt{"model-00004-of-00022.safetensors",
                  "b1ad7e951969eb8dc4e92762dc2e50bd47353c95990ae207db5da393d441400f",
                  5250035160ULL},
    SourceReceipt{"model-00005-of-00022.safetensors",
                  "9ca797304c563bb65f2356b67d444511b11744bc5b5c8ec8345ae7d97d3e251c",
                  5250035164ULL},
    SourceReceipt{"model-00006-of-00022.safetensors",
                  "8aab4c1dce7d8a0af645426b66d1caf30245d422d4c6b7029583959d675a1827",
                  5250035184ULL},
    SourceReceipt{"model-00007-of-00022.safetensors",
                  "7908da37b2e3fa7f0de8b9734dad0759be7dc445716f3acd59c20c4842638db9",
                  5067850140ULL},
    SourceReceipt{"model-00008-of-00022.safetensors",
                  "85beff20f250bfe63e95f12c0460512aab92bcde8f7408fe9c20e3de0321bc1d",
                  5337131618ULL},
    SourceReceipt{"model-00009-of-00022.safetensors",
                  "f7c03ae640e9bf0f7813ef2b2980afa83a883c02b3988e814e9921055fc08a28",
                  5337131558ULL},
    SourceReceipt{"model-00010-of-00022.safetensors",
                  "6897f52227533e720b243d6aef24c1293ad1eb02a1bb2ec6a6e4dc48d56d0c8f",
                  4970130103ULL},
    SourceReceipt{"model-00011-of-00022.safetensors",
                  "905d27f9db887284289a043f9638020258c5f90d52122cdce2e7aef941a431f2",
                  5341257482ULL},
    SourceReceipt{"model-00012-of-00022.safetensors",
                  "c4d2bb76fa4613f7386ddaa7045608c320f9736623211a814aa28fb370530dec",
                  4967968541ULL},
    SourceReceipt{"model-00013-of-00022.safetensors",
                  "1f20a5e1f2256b2fb6a78fef52f9e66daa970f4318ab1be3abb32a1effedbbf3",
                  5337131651ULL},
    SourceReceipt{"model-00014-of-00022.safetensors",
                  "860d12691792df5f08c9dfe245dc356773741f1edcc1fd430672ef06ac387635",
                  5337131799ULL},
    SourceReceipt{"model-00015-of-00022.safetensors",
                  "259fb7577b8248f6dcbe6a932fe5d2f1c8869eda761ef3394fe6ad06065f216c",
                  4970130195ULL},
    SourceReceipt{"model-00016-of-00022.safetensors",
                  "e931785f9ff4e0a567bf8c06df37639be46b4dae156e0f8b39b9d32a03d75792",
                  5341257440ULL},
    SourceReceipt{"model-00017-of-00022.safetensors",
                  "4f4610dc4a862bf9d93d70cfd0ec037e8e7943a734794d34eb5c0d748b74747a",
                  4967968481ULL},
    SourceReceipt{"model-00018-of-00022.safetensors",
                  "afdb4828920186600f9d61537d1465979fb36692f4eddb8c5a961a6b72964b77",
                  5337131695ULL},
    SourceReceipt{"model-00019-of-00022.safetensors",
                  "869d34c6e8f7db79bd4e54b9833d5b0db45eefac860c9bd64fbd312bf862a667",
                  5337131801ULL},
    SourceReceipt{"model-00020-of-00022.safetensors",
                  "5ca2f994fec1aa06fefef6646b9f072cf70f7f73aa8dab4c7c1a9a424afb4a52",
                  4970130135ULL},
    SourceReceipt{"model-00021-of-00022.safetensors",
                  "58def6762f29cc798437e5649a56ee75d053faca69138a2454dbdb34bb8a37c3",
                  5341257436ULL},
    SourceReceipt{"model-00022-of-00022.safetensors",
                  "30a3c82b573d813a1d2349f1c05c308c0d415f3ca1bb67caa0bfaad8a6afa7a3",
                  3715570974ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "8848503860c7da8619fdc8d5e65201868f8f1d21d69d2e21166c95522379ff77", 420813ULL},
    SourceReceipt{"preprocessor_config.json",
                  "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390ULL},
    SourceReceipt{"tokenizer.json",
                  "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", 12809320ULL},
    SourceReceipt{"tokenizer_config.json",
                  "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27", 17928ULL},
};

constexpr std::array kDsv4Sources{
    SourceReceipt{"DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf",
                  "de65c5bb660817b95cc281bf54935f9d1bcc3b22535f2eae63b35a14c7c5724b", 5257664ULL},
    SourceReceipt{"DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00002-of-00003.gguf",
                  "c8728a298862cd8736782e2e4056e5e3e03c415ba552a38173264494e41ef327",
                  49437013568ULL},
    SourceReceipt{"DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00003-of-00003.gguf",
                  "a4bae0788c025c1b2388754592c98fefa1372981748ac9875039bf6a30e6eeb4",
                  47390237120ULL},
};

constexpr std::array kDsv4Iq2xxsSources{
    SourceReceipt{"DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf",
                  "ca22ae2f838e14077c22bc1c1417b71b45b5e5a3687bd96c2ac6e17fdb6261c0",
                  86720111488ULL},
};

constexpr std::array kDsparkSources{
    SourceReceipt{"dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf",
                  "2c7ac54b0b64a99df1f139a9f1371a00198265e1d6a614b77597d20a655a4249",
                  10896057440ULL},
};

// Qwen3.8's ModelOpt and MLX imports repack GDN's value heads tiled and
// apply the parameter folds (by role, D-108 as amended: the zero-centered
// norms' 1 + w and A's -exp(A_log) in F32). The ModelOpt import's
// relayouts from split parts besides: each layer's routed experts' gate-up
// and down tables (both parts) into scale atoms, the n-gram table's rows
// interleaved with its scale.
constexpr std::array<std::string_view, 3> kQwenNativeFolds{"gdn.value_heads_tiled", "norm.plus_one",
                                                           "ssm.a_neg_exp"};
constexpr std::array kModelOptFoldTensors{
    ApprovedTransform{"gdn.value_heads_tiled", 468,
                      "29a95338f00eb7e661ff6ce8f8439d57a9843607995f821477c628fe13855286"},
    ApprovedTransform{"norm.plus_one", 148,
                      "5da54d6f36f3f22b2270222f1c9a648e93d7a6ec1dd0e9dd25df4d7f97106627"},
    ApprovedTransform{"ssm.a_neg_exp", 36,
                      "81543b80122b4297547cbdbc21c1415d59b3a3dcd3bddebc9a4632ba77f02c79"},
};
// MLX's: the same parameter folds (its affine experts stay split).
constexpr std::array kMlxFoldTensors{
    ApprovedTransform{"gdn.value_heads_tiled", 648,
                      "4353c8ba6bb8035f12ad81de77796f49f96863e40be66829f8c24c0462e8669d"},
    ApprovedTransform{"norm.plus_one", 148,
                      "5da54d6f36f3f22b2270222f1c9a648e93d7a6ec1dd0e9dd25df4d7f97106627"},
    ApprovedTransform{"ssm.a_neg_exp", 36,
                      "81543b80122b4297547cbdbc21c1415d59b3a3dcd3bddebc9a4632ba77f02c79"},
};
constexpr std::array kModelOptRelayouts{
    ApprovedTransform{"split", 818,
                      "250aa4d1f4c6a0de08e4139dc36f7f5de636a0a9afa7f992b0bd42b33675003d"},
};
constexpr std::array kQwen38DenseNvfp4FoldTensors{
    ApprovedTransform{"gdn.value_heads_tiled", 528,
                      "10955ef4908d18a30326a6c8bf30a1a795353ab16f62329df7de97d67b9e9ab9"},
    ApprovedTransform{"norm.plus_one", 161,
                      "2b871653c2084054b0b937515e848805ce6f78600a8d16e84e1001ae280e6c26"},
    ApprovedTransform{"ssm.a_neg_exp", 48,
                      "ec4645c0aa1beff7c478f4c167f2e92e8b0cdaf6d8725a5180ff5f04078ed1ac"},
};
constexpr std::array kQwen38DenseNvfp4Relayouts{
    ApprovedTransform{"split", 579,
                      "632554ee8be5669a848dec1c58c4d73a748e71bb5ff99cb4dc278a2e7b97f0f0"},
};
// TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f
// (F12-MLX-SPEED): 4-bit bias-mode BF16 MLX affine dense hybrid (qwen3_5).
constexpr std::array kQwen38DenseMlxSources{
    SourceReceipt{"chat_template.jinja",
                  "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", 8952ULL},
    SourceReceipt{"config.json", "14b65a0ee06517060a6bbd979bb1a8ff54e7b304b1a1f01d54344b88b8285e85",
                  4932ULL},
    SourceReceipt{"generation_config.json",
                  "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e", 202ULL},
    SourceReceipt{"model-00001-of-00003.safetensors",
                  "6cc1508e96fb5d0865dfd5753a79f4ec60651bf3e2a82844a7e8ae9c60528c0d",
                  5343268662ULL},
    SourceReceipt{"model-00002-of-00003.safetensors",
                  "83f2a20ca8058f486a3634a27faf99587f4cd3c156a83dee34fb99e6ac178670",
                  5354185130ULL},
    SourceReceipt{"model-00003-of-00003.safetensors",
                  "31b8c91ef899f79efaaa69e3d2c096f6e2ebeb2ff20e29222abbd9ebc79e560a",
                  5357087557ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "13b840162b4cb35c66fef7df072f7dbb4717908204364f5e5d9f9655a2758fa8", 218281ULL},
    SourceReceipt{"preprocessor_config.json",
                  "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390ULL},
    SourceReceipt{"processor_config.json",
                  "45fc17c8dd2474af6b493b52483c26c0584b0082d368c480f9fa611e73070040", 991ULL},
    SourceReceipt{"tokenizer.json",
                  "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523", 19989325ULL},
    SourceReceipt{"tokenizer_config.json",
                  "792fa3f0cb88b111e54ef3134c873531008c4df471d108da17903426e308aa7b", 1165ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", 385ULL},
};
constexpr std::array<std::string_view, 2> kQwen38DenseMlxFolds{
    "gdn.value_heads_tiled",
    "ssm.a_neg_exp",
};
constexpr std::array kQwen38DenseMlxFoldTensors{
    ApprovedTransform{"gdn.value_heads_tiled", 864,
                      "24ef9076bfffedaeb905a6e3c5dc9fd93c56d70f4a6b3edaca9147c623a7d631"},
    ApprovedTransform{"ssm.a_neg_exp", 48,
                      "ec4645c0aa1beff7c478f4c167f2e92e8b0cdaf6d8725a5180ff5f04078ed1ac"},
};
constexpr std::array kGemma26Nvfp4Relayouts{
    ApprovedTransform{"split", 120,
                      "996cc07a100d35c70ca444c48724066817b9fe4beba547558d9262e1ac885a95"},
};
constexpr std::array kGemma31Nvfp4Relayouts{
    ApprovedTransform{"split", 540,
                      "eb6609739c5dcfc2ea1ede2ff40a7311ca9d153477f62b787c6cc368cb240a7a"},
};
// Its routed experts' input scales: the W4A4 grouped GEMM's policy rule.
constexpr std::array<std::string_view, 1> kModelOptGates{"llmp.qwen4exp.expert_activation_scales"};
// The drafter's: its nine norms folded, its one MoE's two tables relaid.
constexpr std::array<std::string_view, 1> kMtpFolds{"norm.plus_one"};
constexpr std::array kMtpFoldTensors{
    ApprovedTransform{"norm.plus_one", 9,
                      "ee1c7aec4e0625327a9fee3dfd69eaf1d2c81ab2420af6aec10d902fb070e393"},
};
constexpr std::array kMtpRelayouts{
    ApprovedTransform{"split", 4,
                      "d92d1cade97145947781ef03383f2528fe7dc55ec91fb12e4bfae40a4fb468dd"},
};
// Gemma 4 26B-A4B's routed experts gate its policy rules.
constexpr std::array<std::string_view, 1> kGemma4Experts{"gemma4.expert_count"};
// E4B's per-layer inputs (the mapping's gate for its policy).
constexpr std::array<std::string_view, 1> kGemma4PerLayer{
    "gemma4.embedding_length_per_layer_input"};
// Gemma 4's envelope is its mapping's rule domains: the bounded joined
// recipes within a context of 8,192 and four owners, and beyond them the
// unbounded rule at M3's bounded admission: twelve owners, joined since slice
// J3 (docs/experiments/m35-j3-gemma4-wide); context to the trained 262,144,
// long-context quality not verified past J3's 20K reads
// (docs/experiments/gemma31-serving; docs/model-support.md, "Envelope").
// Memory bounds it below. A default context stays within the bounded
// recipes' domains (ApprovedDefaultContext).
constexpr std::uint32_t kGemma4Context = 262144;
constexpr std::uint32_t kGemma4Owners = 12;
// F16e's measured envelope for E4B: 8K contexts at four owners (C1 to C4).
constexpr std::uint32_t kGemma4E4bContext = 8192;
constexpr std::uint32_t kGemma4E4bOwners = 4;
// Gemma 4 26B-A4B EXL3's measured envelope (C4 at 8,192 context; D2f-2e).
constexpr std::uint32_t kGemma426bTrellisContext = 8192;
constexpr std::uint32_t kGemma426bTrellisOwners = 4;
// Gemma 4 26B-A4B NVFP4's measured envelope (C4 decode, 8,192-token prefill; G4-NV-26B-PF2).
constexpr std::uint32_t kGemma426bNvfp4Context = 8192;
constexpr std::uint32_t kGemma426bNvfp4Owners = 4;
// Gemma 4 31B EXL3's measured envelope (C4 decode, 8,192-token prefill; G4-31).
constexpr std::uint32_t kGemma431TrellisContext = 8192;
constexpr std::uint32_t kGemma431TrellisOwners = 4;
// Gemma 4 31B NVFP4's measured envelope (C4 decode, 8,192-token prefill; G4-31B-NVFP4).
constexpr std::uint32_t kGemma431bNvfp4Context = 8192;
constexpr std::uint32_t kGemma431bNvfp4Owners = 4;
// Qwen3.8-27B EXL3's measured envelope (C4 decode, 8,192-token prefill; F10a, REGATE-2).
constexpr std::uint32_t kQwen38DenseTrellisContext = 8192;
constexpr std::uint32_t kQwen38DenseTrellisOwners = 4;
// Qwen3.8-27B FP8's measured envelope (C4 decode, 8,192-token prefill; NV4-REGATE, FP8-PREFILL).
constexpr std::uint32_t kQwen38DenseFp8Context = 8192;
constexpr std::uint32_t kQwen38DenseFp8Owners = 4;
// Qwen3.8-27B NVFP4's measured envelope (C4 decode, 8,192-token prefill; NV4-REGATE, Q27-NV4-BF16).
constexpr std::uint32_t kQwen38DenseNvfp4Context = 8192;
constexpr std::uint32_t kQwen38DenseNvfp4Owners = 4;
// gpt-oss-20b MXFP4's measured envelope (C4 decode, 8,192-token prefill; GO-20B).
constexpr std::uint32_t kGptOss20bMxfp4Context = 8192;
constexpr std::uint32_t kGptOss20bMxfp4Owners = 4;
// Kimi-Linear-48B-A3B-Instruct Q8_0's measured envelope (C4 decode, 8,192-token prefill;
// F6-KIMI, F6-KIMI-SPEED).
constexpr std::uint32_t kKimiLinearQ8Context = 8192;
constexpr std::uint32_t kKimiLinearQ8Owners = 4;
// Gemma 4 12B-it GGUF's measured envelope (C4 decode, 8,192-token prefill; G4-12).
constexpr std::uint32_t kGemma412bContext = 8192;
constexpr std::uint32_t kGemma412bOwners = 4;
// gpt-oss-120b EXL3's measured envelope (C4 decode, 8,192-token prefill; GO-EXL3-SPEED).
constexpr std::uint32_t kGptOss120bTrellisContext = 8192;
constexpr std::uint32_t kGptOss120bTrellisOwners = 4;
// GLM-4.7-Flash MXFP4_MOE and Q4_K_M's measured envelope (C4 decode/contamination, 32K prefill &
// decode; GLM32K, GLM-MX-QGATE).
constexpr std::uint32_t kGlm47FlashQuantContext = 32768;
constexpr std::uint32_t kGlm47FlashQuantOwners = 4;
// MiMo-V2.6-Flash-RL EXL3's measured envelope (C4 decode/contamination, 8,192-token prefill &
// decode; MIMO-EXL3, MIMO-EXL3-SPEED).
constexpr std::uint32_t kMimoV26FlashRlTrellisContext = 8192;
constexpr std::uint32_t kMimoV26FlashRlTrellisOwners = 4;

// Nemotron 3 Super 120B-A12B NVFP4 (F11-Nemotron + F11-NEMOTRON-SPEED + APPR-F11-NEMOTRON,
// docs/experiments/m35-f11-nemotron/README.md):
// nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f5493e25d631c9f12b5d55c674229923d02.
constexpr std::array kNemotron3SuperNvfp4Sources{
    SourceReceipt{"chat_template.jinja",
                  "575fb74f54ed264df9047d0ecce3c98938aae953fb4f50356675706264cbb68a", 10771ULL},
    SourceReceipt{"config.json", "14a1ad3ab6ec49e09e9c30f8686c8e3ca5b5338ee0eb0c79dff4f285fc29778d",
                  7411248ULL},
    SourceReceipt{"generation_config.json",
                  "27d520b2df55efe6b978d06fbfe8213ae93288d063d462f40b4ed94637c019bf", 210ULL},
    SourceReceipt{"hf_quant_config.json",
                  "dbabb3970ad65a6cca51488db15d66d976c2486ff5448c4aee906389a02df316", 6146797ULL},
    SourceReceipt{"model-00001-of-00017.safetensors",
                  "3d31c241fb777f44342ac3c298147bb82ddcaa64214c555494d8fab397218d0e",
                  5000122600ULL},
    SourceReceipt{"model-00002-of-00017.safetensors",
                  "78d4a5ad26841e04ea92ae3d6b6b29ab9069b4ea27155b93213a5bfbeef85081",
                  4977660672ULL},
    SourceReceipt{"model-00003-of-00017.safetensors",
                  "ecb72debb5d274b4beb74fb993a44e4f8ac27d640ecadaf656ed7de178942429",
                  5001219144ULL},
    SourceReceipt{"model-00004-of-00017.safetensors",
                  "a7d1c68e827296ee4bfc0ca4fe2c6a545c48b7a7f5148d9ebf4872c6fb123106",
                  5000841128ULL},
    SourceReceipt{"model-00005-of-00017.safetensors",
                  "1d432c9c783453c6efa69d01228023b407be77e7bfea2909b2023c03df07df6a",
                  5000389560ULL},
    SourceReceipt{"model-00006-of-00017.safetensors",
                  "037ea60b87cb2b8ce12beb7164c5382f4d97723c24cdbacc9fc188ae5a28f47b",
                  4995800552ULL},
    SourceReceipt{"model-00007-of-00017.safetensors",
                  "3c0527dac96fd91874427f04e92c1df43585503608a487a4c8ffcf9d5f925bd4",
                  5000688960ULL},
    SourceReceipt{"model-00008-of-00017.safetensors",
                  "ef6e73f64c3d7242a50230a288811eaa56aa2d9c6da9040b90361e6b9245bc26",
                  5000478392ULL},
    SourceReceipt{"model-00009-of-00017.safetensors",
                  "b4f598068350b93d42c486e537239dabc4661545ea2d39c8f0bb7ca23223c4f5",
                  5000199288ULL},
    SourceReceipt{"model-00010-of-00017.safetensors",
                  "bf8bf1f4e2e01591c3d91f4b51f4f00252e14715132278177cab6ecc76511884",
                  4997005048ULL},
    SourceReceipt{"model-00011-of-00017.safetensors",
                  "ac436f2e1af8185dc3b093e1527f3297b93fd639ab84ad208376bd82d5e94e94",
                  5000780360ULL},
    SourceReceipt{"model-00012-of-00017.safetensors",
                  "7814c9ae0dc394beb4709ebf0c7e976214e2770b322fa2422bc467446dd97023",
                  5000527232ULL},
    SourceReceipt{"model-00013-of-00017.safetensors",
                  "b13aa79c0879539c4a514489497bccd21e23ec597d8112ba91808767fcbd4d92",
                  5001126000ULL},
    SourceReceipt{"model-00014-of-00017.safetensors",
                  "1d8781b2643ca6566e7bdae77c275b62785de3502c5337b8cb53558df2477eed",
                  5000330504ULL},
    SourceReceipt{"model-00015-of-00017.safetensors",
                  "5f6c3c0f842055418b0420dbeeba6b737d892d9d849725d956603a714f44745e",
                  4996320352ULL},
    SourceReceipt{"model-00016-of-00017.safetensors",
                  "a5f795056a1ac69546ce8f5bccdcab3b6cb7142426024a81f23c15d3d45aa51e",
                  4998674800ULL},
    SourceReceipt{"model-00017-of-00017.safetensors",
                  "218355cf69f1f9d3efa1b5c8b5f531e28e1aa50a3d869ee768ba9835d936e182", 345784264ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "e0ca77ceed3a9511db61dc0ae6dbed2f71e6f6ee9f345fe3352f5cfe50cd094f", 16634043ULL},
    SourceReceipt{"special_tokens_map.json",
                  "e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b", 563ULL},
    SourceReceipt{"tokenizer.json",
                  "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7", 17077484ULL},
    SourceReceipt{"tokenizer_config.json",
                  "10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc", 177209ULL},
};
constexpr std::array<std::string_view, 1> kNemotronHFolds{"ssm.a_neg_exp"};
constexpr std::array kNemotronHFoldTensors{
    ApprovedTransform{"ssm.a_neg_exp", 40,
                      "ee258301b82d7481c801ee4321b64b6cd51093e1b09daff8cbda2665848be418"},
};
constexpr std::array kNemotronHRelayouts{
    ApprovedTransform{"split", 163,
                      "c9988e775f4c75ad63320e35995369c7a530390500db7c00f346a846d5ca2121"},
};
constexpr std::uint32_t kNemotron3SuperNvfp4Context = 8192;
constexpr std::uint32_t kNemotron3SuperNvfp4Owners = 4;

// Nemotron 3.5 Bolt 74B-A9B-24GB (NB-Bolt-74B + NB-Bolt-74B-SPEED + APPR-NB-BOLT,
// docs/experiments/m35-nb-bolt/README.md):
// nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a.
constexpr std::array kNemotron35Bolt74bSources{
    SourceReceipt{"chat_template.jinja",
                  "6521afc75afb0661e3558e7e6dee5f2d15de8be1c4dece8171935e778ea283f4", 12514ULL},
    SourceReceipt{"config.json", "cf4e46f4d6d241e67a91ed949681531d3f378ca0a7e04e3f8af66324098d9587",
                  8637780ULL},
    SourceReceipt{"generation_config.json",
                  "c67c90fcadf0e7ef78b663eb159664b36a35ffb9dd2523096e226e5c3d1b0e5f", 209ULL},
    SourceReceipt{"hf_quant_config.json",
                  "0c533a01ce840e63f4ed732d781b5fda6150daf5faa84feae7b906b7fd05a2d0", 6568799ULL},
    SourceReceipt{"model-00001-of-00090.safetensors",
                  "dbc36ec29905093301dd55335c52bc63e367f37b5f31c214f734ad9d5a08c568",
                  1644175760ULL},
    SourceReceipt{"model-00002-of-00090.safetensors",
                  "39057c9ed8083885c452e38ded333f97cfb00cc8d58acc1bea83a1ff5792f79e", 61765944ULL},
    SourceReceipt{"model-00003-of-00090.safetensors",
                  "75e0abc6a95bbf8de1536f49e8cbea933d03c22786d271f2ee32dbb5f7e11251", 281832856ULL},
    SourceReceipt{"model-00004-of-00090.safetensors",
                  "7047e2df7cd37aff7f94a04dd3b4e1666219f7044208c90c69e11b1929c49a14", 61765944ULL},
    SourceReceipt{"model-00005-of-00090.safetensors",
                  "5df578abee81e7bbec27227e9cff32b8a033d2bb57018afd6f7dd9dc2810be1d", 216952088ULL},
    SourceReceipt{"model-00006-of-00090.safetensors",
                  "a872e38a12938a3d44ce0af7dfba834305868ae007e75598bf7fa536242c2e94", 61765944ULL},
    SourceReceipt{"model-00007-of-00090.safetensors",
                  "ea5f48c0d8173c6b6c9175678114064f9b8be66023d201c5e88e30eb1e149f48", 281832856ULL},
    SourceReceipt{"model-00008-of-00090.safetensors",
                  "5ac4c9dbf40721f00fa5c402dcdee3ce9f8a19144f8e0e5f4840eaeb83f95f91", 61765944ULL},
    SourceReceipt{"model-00009-of-00090.safetensors",
                  "8137ebf1b5fdb6f2fd0e809c57147e99c1d0d179469627896f096d64ec7ae5c7", 37888672ULL},
    SourceReceipt{"model-00010-of-00090.safetensors",
                  "2bd8dcd8bf50c3e4b33a0f6f5f839a0d7038739be814aac0c52d4303a002835f", 392672584ULL},
    SourceReceipt{"model-00011-of-00090.safetensors",
                  "86bd79c50e365ba70aba34916c144dcd540761a6fac953e01b1c04c2a9027b4d", 61765944ULL},
    SourceReceipt{"model-00012-of-00090.safetensors",
                  "e94b7e9d9f7637f0c3bbb68484616f8de43197bc0d00340ce224043a42a97305", 314273704ULL},
    SourceReceipt{"model-00013-of-00090.safetensors",
                  "cb1153fe885604ab35d6fdfb318525383b3b24647317760b778b4f6df37deb5d", 61765960ULL},
    SourceReceipt{"model-00014-of-00090.safetensors",
                  "df1e376df256a3af2e8cfdd2161ac6a07cb83c900717f41412f4da0c62e1f8a6", 281833344ULL},
    SourceReceipt{"model-00015-of-00090.safetensors",
                  "83cfac4f0c33e772d3cc14a1fa5ec55df693d09a5e009c5ee8425826d2e85bca", 61765960ULL},
    SourceReceipt{"model-00016-of-00090.safetensors",
                  "07fc64bafd76ac775865bacf64178f09c606b11f1890084e536f532daaae097a", 281833344ULL},
    SourceReceipt{"model-00017-of-00090.safetensors",
                  "715669b3d8f8c37a1e7e5c6bfe13c03b413406f665c8ed9389ad114c694f3692", 61765960ULL},
    SourceReceipt{"model-00018-of-00090.safetensors",
                  "b97c4fe1b42ad83bc4a08e88d324a3cf420dea755f9052390c8a6a6d324119f0", 37888680ULL},
    SourceReceipt{"model-00019-of-00090.safetensors",
                  "4965525c279b3a8d90ed3a17eb80dce05b1b956f6c4370657e71f855e4060588", 392673200ULL},
    SourceReceipt{"model-00020-of-00090.safetensors",
                  "0553730544ec723af4aae3851aea4270f11583bbe9f67bccbb0389c1d21b8f2d", 61765960ULL},
    SourceReceipt{"model-00021-of-00090.safetensors",
                  "5e55d6bcf532b9e06341945f5c36d22c335aa0d94bfb8065748e1fff3e688513", 351582080ULL},
    SourceReceipt{"model-00022-of-00090.safetensors",
                  "06f4d0820e6fa48d59e9fdb5f770de65ccf51b9a5d5b222855d0424d3e734d40", 61765960ULL},
    SourceReceipt{"model-00023-of-00090.safetensors",
                  "c3b2d371a46d64c6cc1d81dd7e21984caaa6840f2a3ad7f28758ac8fafb3cc6b", 607865224ULL},
    SourceReceipt{"model-00024-of-00090.safetensors",
                  "a671c5a7e516b9e96b9705d84524b56c1f1382d9127c383e2382dbc28a7ede7b", 61765960ULL},
    SourceReceipt{"model-00025-of-00090.safetensors",
                  "aa3a22b861affd7375fae241d8c89031d37c9a43ae109c4c7418035243dfab7f", 549472184ULL},
    SourceReceipt{"model-00026-of-00090.safetensors",
                  "e920e22dd372a114ef703a7e0705efdbe8f4d392309b4ddba5f273959547c5e0", 61765960ULL},
    SourceReceipt{"model-00027-of-00090.safetensors",
                  "c1e2a955db5927b1d5ecfb9c41b27f84440f0f23e909e0499a10614179db4e09", 37888680ULL},
    SourceReceipt{"model-00028-of-00090.safetensors",
                  "d889748b07f7f47bea4afd940cc0e7f0a7b498742fe9d2edcd6e0a9cfd2ef88a", 281833344ULL},
    SourceReceipt{"model-00029-of-00090.safetensors",
                  "60369f6ca059450dc0e09a8730ff7c1da692142b7d87fdc7768764a2c30745c3", 61765960ULL},
    SourceReceipt{"model-00030-of-00090.safetensors",
                  "13d099a42e03e446b511bd504c60b8e6596ea1c2ba0f0835e2b947bb0f1a5f44", 549472184ULL},
    SourceReceipt{"model-00031-of-00090.safetensors",
                  "a482a122726be6e7efc13fd87b67f0342f48cb1257965414cc494079a61a1c6c", 61765960ULL},
    SourceReceipt{"model-00032-of-00090.safetensors",
                  "7a8204e6497a22ee03c817fe7ef405f3a1334fff7f762b1972d2124015b41aed", 433764608ULL},
    SourceReceipt{"model-00033-of-00090.safetensors",
                  "3acb7c27203df29410aecb4a3cd2fd1cbe52c73f1ebfa23f8505d2c59839f992", 61765960ULL},
    SourceReceipt{"model-00034-of-00090.safetensors",
                  "7e0aa20cf20baada351a5623322b7e89e40dbb7163da17b98afcc4bd7d60dcb4", 392673200ULL},
    SourceReceipt{"model-00035-of-00090.safetensors",
                  "47887449a557ed0abbe55327f1f35dec5b93c42f0f838b52ffe7b75ce1d5ad4e", 61765960ULL},
    SourceReceipt{"model-00036-of-00090.safetensors",
                  "f8ed90edd19a496ede387630cff20ce453e419ec6d1b29d370e348e63c83a716", 549472184ULL},
    SourceReceipt{"model-00037-of-00090.safetensors",
                  "e422ad8ccefecc2bae2e70c585bf7ae93737ee9b4dec99ffd0898973922a720e", 61765960ULL},
    SourceReceipt{"model-00038-of-00090.safetensors",
                  "d0f5a01d78c06d1d7746dadd4a0d08bcc67b893dadf93fa887d2a9fddd1df0a8", 37888680ULL},
    SourceReceipt{"model-00039-of-00090.safetensors",
                  "12cea2c4d57adb0c57f79d0508a4751684de7334148be093f678a39f80dcbed3", 471072688ULL},
    SourceReceipt{"model-00040-of-00090.safetensors",
                  "3e8f05f5c3a1ed991eaa0de559b2230ff55e24d44e16590ea81e2366ddcd9400", 61765960ULL},
    SourceReceipt{"model-00041-of-00090.safetensors",
                  "b0c1f4a8b12608dba56edb1b256f7f7acd00f3844af638705804fe07b91e91f7", 421330824ULL},
    SourceReceipt{"model-00042-of-00090.safetensors",
                  "b2eda91a147d30356a3c33558a2b86b9777001738a37cf6b4f50ebe059c291e0", 61765960ULL},
    SourceReceipt{"model-00043-of-00090.safetensors",
                  "1a498c72550852fc035f9137615f95a9ba16e62e10442584136b2241abadf8ad", 471072688ULL},
    SourceReceipt{"model-00044-of-00090.safetensors",
                  "a21263a229cbd1fdaa5b1207e517a6e34a96726848a02f0184af80188bdcc595", 61765960ULL},
    SourceReceipt{"model-00045-of-00090.safetensors",
                  "a24337d2f97f3ebd2c64dbeff6fd1245f03e486b5bad0d15f47e2254fde19819", 607865224ULL},
    SourceReceipt{"model-00046-of-00090.safetensors",
                  "a95a1e86e87d9677ebe1cfc0e46db800c36be6d8adf109a55b90efeb5db017f6", 61765960ULL},
    SourceReceipt{"model-00047-of-00090.safetensors",
                  "0fc7f0d6df004c70b5ed4abf3a6cbfc9de0ab5195ffe4bf9cc4d2b0c6f2edebf", 520814912ULL},
    SourceReceipt{"model-00048-of-00090.safetensors",
                  "f1f636f4c74eb92edc189feac5ca7097c882a39374ae05926011701e494c4fa0", 61765960ULL},
    SourceReceipt{"model-00049-of-00090.safetensors",
                  "4f5c0485a543443c001224f82c6a090ef31462a5d9b9fe010447616717e85465", 37888680ULL},
    SourceReceipt{"model-00050-of-00090.safetensors",
                  "f2b41201883ab4f9b62f5710e30f7829c8b42c8561fe67e9ea8bfe580feecff0", 694915528ULL},
    SourceReceipt{"model-00051-of-00090.safetensors",
                  "cb084dc52ff6b68ea7e614d1968e31f85a1a1ef056b38d9f7695c211f8cde6a9", 61765960ULL},
    SourceReceipt{"model-00052-of-00090.safetensors",
                  "c87ab5e18e621816964c27d893424167444c81d21b0c076b25e036f7803a8e42", 607865224ULL},
    SourceReceipt{"model-00053-of-00090.safetensors",
                  "6482331c6d1f6aff0d7af22764e27ebba90a60ca4d4623e78731bf72f8bedd40", 61765960ULL},
    SourceReceipt{"model-00054-of-00090.safetensors",
                  "d5c565eaa503701cbbf2250059b40523821c167a25cd3f1acf3d13e9921cdb9c", 314273704ULL},
    SourceReceipt{"model-00055-of-00090.safetensors",
                  "11f43ad54d6679df5ae83b3e3566983c86380ce3b9b01bf604fcdc2898b0e093", 61765960ULL},
    SourceReceipt{"model-00056-of-00090.safetensors",
                  "b679dbf002a9cd5c861847f48d249b1b9ec18b0cde87e6152dcad6672c8db62b", 471072688ULL},
    SourceReceipt{"model-00057-of-00090.safetensors",
                  "b9d047a3ddd5ff88cf2c115724ccf7fd57ef99354fb2d5b7292e780f160772b3", 61765960ULL},
    SourceReceipt{"model-00058-of-00090.safetensors",
                  "9654af7201dcdc9d8ad64eab9dd039fa7835c0d7346ac72e678eb5797efbf967", 520814912ULL},
    SourceReceipt{"model-00059-of-00090.safetensors",
                  "91b56911d936e4931ef1634bf77f9970c00a88dedf291563259526270e314cac", 61765960ULL},
    SourceReceipt{"model-00060-of-00090.safetensors",
                  "a3d749bcf0b6cf82e191553ad702979627dca78bbb5f25de19564711469507e5", 37888680ULL},
    SourceReceipt{"model-00061-of-00090.safetensors",
                  "980ea028e530e85a088a9a6b83b4be9ad46de1b553e64e4fd4c7d6b2130cca30", 351582080ULL},
    SourceReceipt{"model-00062-of-00090.safetensors",
                  "7671fa3968be394cf536c6b80f48c956cbaed8561a73bac6ab2d356a12ece097", 61765960ULL},
    SourceReceipt{"model-00063-of-00090.safetensors",
                  "5a692cab50e48058cf831857a27faf784adde6b87962fe0c8a3a8311f420d318", 314273704ULL},
    SourceReceipt{"model-00064-of-00090.safetensors",
                  "369608859277f218ea96f6a4dc9f052d4a8cdfca82d0e39027b46adb9c27ae38", 61765960ULL},
    SourceReceipt{"model-00065-of-00090.safetensors",
                  "1ec66cb9c34c67ca67dfcc637058a44421ca41a0f25310f331173962f65bb309", 314273704ULL},
    SourceReceipt{"model-00066-of-00090.safetensors",
                  "9f38af041874de4d5d9eba2648963c17e0d6f2fac0813b1129687e83231e19b4", 61765960ULL},
    SourceReceipt{"model-00067-of-00090.safetensors",
                  "3c879b09c3a7aa8bd260b5f732b8588b5d48cff00b730c001e6bab0ad003b775", 281833344ULL},
    SourceReceipt{"model-00068-of-00090.safetensors",
                  "55c5aa17b945031f8acbe1bc44eb8658839e291a8a08059cdd5b01219f9a5761", 61765960ULL},
    SourceReceipt{"model-00069-of-00090.safetensors",
                  "9a0f516aecbbf980d168a7b9e44afed48fdfe8179f636512af953f71b3362bc6", 281833344ULL},
    SourceReceipt{"model-00070-of-00090.safetensors",
                  "984644d0f23f4b745293c6d5455f52d81b2c39d5026eb305ed23f363d0851a93", 61765960ULL},
    SourceReceipt{"model-00071-of-00090.safetensors",
                  "7116cd52440e68080be2f7e40cf461b0004e14bf34af4ebb6c0c4806a3015f69", 37888680ULL},
    SourceReceipt{"model-00072-of-00090.safetensors",
                  "709ec421d7afe545cceccac614870a63a7c3bea23336b30e7e790634906034e1", 421330824ULL},
    SourceReceipt{"model-00073-of-00090.safetensors",
                  "4ac49149f45ba5bf6286a48a7f844b7560c3e2bcfdf83149baadd1209c286624", 61765960ULL},
    SourceReceipt{"model-00074-of-00090.safetensors",
                  "bb4d3eba793c9e983ec3980db7207379e2009d747718ed2452e7383ea1d4a51e", 471072688ULL},
    SourceReceipt{"model-00075-of-00090.safetensors",
                  "e7151cb5a891ad5c3b0545a6995bafc1b249ac88f459909ce1e54425cf3246d1", 61765960ULL},
    SourceReceipt{"model-00076-of-00090.safetensors",
                  "3a3edde112b640139b2ac39978fb5de8b923435bd25148cb046de757f012e015", 549472184ULL},
    SourceReceipt{"model-00077-of-00090.safetensors",
                  "af5ec9fb2c89112e27ea5db6f86c78aba125ea42b4398de4f42de21d2c4f4e22", 61765960ULL},
    SourceReceipt{"model-00078-of-00090.safetensors",
                  "14c1f6df9ec4ad6c3de6da78af153a36223ba1e30fc7bf649b7d1024927a1a66", 607865224ULL},
    SourceReceipt{"model-00079-of-00090.safetensors",
                  "997b36d08921ea08bbd77b201cd86543712497d590ac9733bd9c3a854e6e893a", 61765960ULL},
    SourceReceipt{"model-00080-of-00090.safetensors",
                  "78bab9671156c02691b0ec2e67f61032291937e6c96bbd12ce36046e83cc1f6c", 37888680ULL},
    SourceReceipt{"model-00081-of-00090.safetensors",
                  "44a5f9936c5bdfc97312f72a379764caceb05866b8159796451c7a589e2432af", 694915528ULL},
    SourceReceipt{"model-00082-of-00090.safetensors",
                  "ec79dbb267deab9b40214d43bec197d2242e6fec4be67cd45d5d1328d5b048e2", 61765960ULL},
    SourceReceipt{"model-00083-of-00090.safetensors",
                  "5821a656125d3b4e947ffd27caa2ac9876f5c1c20d9b06562aa8fe6d84d41852", 607865224ULL},
    SourceReceipt{"model-00084-of-00090.safetensors",
                  "bca31e562e23a13b8c3a02bbc1308e42b515f3c7abe418a640d3fb9903d32bf2", 61765960ULL},
    SourceReceipt{"model-00085-of-00090.safetensors",
                  "fbb938f4882453ccac948c2cf4910e159db37c0c958547de8b134d7a2c8ec06c", 607865224ULL},
    SourceReceipt{"model-00086-of-00090.safetensors",
                  "b2c552c12243550bf82a236dab192827cf5ede3fc26c6480fb671528e080d098", 61765960ULL},
    SourceReceipt{"model-00087-of-00090.safetensors",
                  "0c5a161808f73d3755f8117caf16c5373b0f1240983b9e9da33f230637a39d00", 694915528ULL},
    SourceReceipt{"model-00088-of-00090.safetensors",
                  "b94c19ad505af5f97afd76f3dafea831f01acde299ff276ea141f0bb222ade9f", 61765960ULL},
    SourceReceipt{"model-00089-of-00090.safetensors",
                  "b5db6e19d7e0ade5a630bb27c269085dfdf1a6620664a43fdedc061eb535056e", 520814912ULL},
    SourceReceipt{"model-00090-of-00090.safetensors",
                  "141868c9e4d46d5d0b800454ff2d3ddb98c24a25918a7238cf56ac985bd90e10",
                  1684771096ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "8e26109aa40707bb4aa92ef3263320810a63c1223af936e9949bc0ff4d6030b6", 3180256ULL},
    SourceReceipt{"preprocessor_config.json",
                  "0b80e5c895052ff2d8e528eca719a6b6e39b7b1b60afb0b94553ffae948e22bc", 693ULL},
    SourceReceipt{"processor_config.json",
                  "ce813d598192df1b09813631b5f9c78f31c1e2e8d291c7c660c8dfa92a9597a7", 1062ULL},
    SourceReceipt{"tokenizer.json",
                  "d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299", 17077366ULL},
    SourceReceipt{"tokenizer_config.json",
                  "c6067a79d81c7bf7b1485588b2a407ac9fe124056f4f759f09fc211d7114d123", 617ULL},
};
constexpr std::uint32_t kNemotron35Bolt74bContext = 8192;
constexpr std::uint32_t kNemotron35Bolt74bOwners = 4;

// Nemotron 3.5 Lightning 30B-A3B NVFP4 (NB-Lightning + NB-Lightning-SPEED + NB-Lightning-Truth,
// docs/experiments/m35-nb-lightning/README.md):
// nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee7596271d1495f6992ae224aefde4410e816b8.
constexpr std::array kNemotron35Lightning30bSources{
    SourceReceipt{"chat_template.jinja",
                  "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9", 9867ULL},
    SourceReceipt{"config.json", "f1d98b530846087dc08b574a219713a94f945bf6583dc7230a19ebf1e8c50933",
                  1337760ULL},
    SourceReceipt{"generation_config.json",
                  "c67c90fcadf0e7ef78b663eb159664b36a35ffb9dd2523096e226e5c3d1b0e5f", 209ULL},
    SourceReceipt{"hf_quant_config.json",
                  "529a5a524399ff5b68aabf8564db60b2fc62ad0a84b9c5038efc220c375e0938", 928085ULL},
    SourceReceipt{"model-00001-of-00052.safetensors",
                  "672c8bda10fdec0256e0819e112d2aa3a936cc3e5d311a05fd3ff773ca9a44b9", 743427168ULL},
    SourceReceipt{"model-00002-of-00052.safetensors",
                  "b365ac815ea78b159c4c6b27be77f2ab24be3ce67f7f4017eb3ada2e81a27f4f", 731109880ULL},
    SourceReceipt{"model-00003-of-00052.safetensors",
                  "8fbad8247cd4d256a6d376259b83b06972e8d0d00eae1718c7852856343f204b", 38783920ULL},
    SourceReceipt{"model-00004-of-00052.safetensors",
                  "243a94b1f2b3a3790ff53c151effe116a141539045804df20c005a8c5d0de96f", 731109880ULL},
    SourceReceipt{"model-00005-of-00052.safetensors",
                  "e675767a474777e76e7a3b61d30fa70812db34415f76385c17aaf25aab82d398", 38783920ULL},
    SourceReceipt{"model-00006-of-00052.safetensors",
                  "8f8e9623934bc82a4a2af18af83888ce79bbdee4f506cda08375d4ab3435cbd1", 46798848ULL},
    SourceReceipt{"model-00007-of-00052.safetensors",
                  "306aee6514a7daf559a771ce0c29fafc6de70036c30cf6208c3844283694eff3", 731109880ULL},
    SourceReceipt{"model-00008-of-00052.safetensors",
                  "31235989ff64cae4d75b73a713d1acbc5205bd050bb1aeb5e573b553d07a0b45", 38783920ULL},
    SourceReceipt{"model-00009-of-00052.safetensors",
                  "bcd6b2645a6b23588e721432745a1a159870087037a1f937db20f2a85e14dc7f", 731109880ULL},
    SourceReceipt{"model-00010-of-00052.safetensors",
                  "5fae7d86c34396c2da17f6ebd3b912c29c81370f61266d42bc88c91875a4d783", 38783920ULL},
    SourceReceipt{"model-00011-of-00052.safetensors",
                  "10237b58cd289cc6dd7609e48a7606bd5a120050dc3f189621d99d23c52566ab", 731110656ULL},
    SourceReceipt{"model-00012-of-00052.safetensors",
                  "dfa4a2312fc9943eee6ba8558b8f4d748ed20e5032d3a04a821f29844cb4f2e4", 38783936ULL},
    SourceReceipt{"model-00013-of-00052.safetensors",
                  "41feb27e33765c985a28f8aca69440a9aaa39db0bdf632c065cc49ee0f5a8fa7", 46798856ULL},
    SourceReceipt{"model-00014-of-00052.safetensors",
                  "16653126b2716c7b8d402024e5fb3ce6eb052422d45d83a5f3e486f066fd30cc", 731110656ULL},
    SourceReceipt{"model-00015-of-00052.safetensors",
                  "1016d76b1b0dad48f5b38e97c2def67aac446a582aed849f14533d988047fe34", 38783936ULL},
    SourceReceipt{"model-00016-of-00052.safetensors",
                  "70aaec01374fea7dddc0e006f4ae91e1a4cd09b9f77a36b8ba48e5189288419f", 731110656ULL},
    SourceReceipt{"model-00017-of-00052.safetensors",
                  "67763384429d40a0142b4b1d02c6a171a493a4d0c57086d38e2436ac05d33a86", 38783936ULL},
    SourceReceipt{"model-00018-of-00052.safetensors",
                  "252e3fb2e6c37d1b41f49463607d928e39c96fe0eb499768cc2fe42d9bfffe8e", 731110656ULL},
    SourceReceipt{"model-00019-of-00052.safetensors",
                  "3fd080a21df9cda2793957c3b7a3699b7356753cb6a6e519e3299303c4e004ab", 38783936ULL},
    SourceReceipt{"model-00020-of-00052.safetensors",
                  "31dada97bfd50ecd0fee51aea0272fb75d6a6dc6303022cb6defb7e55dfbaf8d", 46798856ULL},
    SourceReceipt{"model-00021-of-00052.safetensors",
                  "601a05eb0b228da1cbc5883f955cbb5a38f1379401501926a7576aebdfd757da", 731110656ULL},
    SourceReceipt{"model-00022-of-00052.safetensors",
                  "4b3eb401a3152e9a392840e56ceaf29d5fba4b952cc7a38ef5ec72849ffd45ab", 38783936ULL},
    SourceReceipt{"model-00023-of-00052.safetensors",
                  "1f92f9b4bc06f33f18db2cee651ffa868374b54dc3d3ad8ea88d8f222507d8d7", 731110656ULL},
    SourceReceipt{"model-00024-of-00052.safetensors",
                  "64d36b45162fd22d57934962e00fa6b6c19a8ef9f36dc1fce1940d876ce28283", 38783936ULL},
    SourceReceipt{"model-00025-of-00052.safetensors",
                  "1d8f5436a1e7c34e8644e4db0331d58ba75c8c9997f1dfed0b1797ce5d87e9fd", 731110656ULL},
    SourceReceipt{"model-00026-of-00052.safetensors",
                  "97e410e491888aa263a4a1ec42b8dd5c25b4869a209ff1da6ec2c20592db5a97", 38783936ULL},
    SourceReceipt{"model-00027-of-00052.safetensors",
                  "e67fb58638bf00b010323ad702be58addf95ac2c89ba4006b7d00cbf8bab2b7f", 46798856ULL},
    SourceReceipt{"model-00028-of-00052.safetensors",
                  "1800ab07214a1746f26a01e575e0c979d129a9bce1f3ce030e11b38d40bda72b", 731110656ULL},
    SourceReceipt{"model-00029-of-00052.safetensors",
                  "045dc61dc334cad87fdd227515739ba22ea04f9e6e0f9624b40a6ff1e146553a", 38783936ULL},
    SourceReceipt{"model-00030-of-00052.safetensors",
                  "794679784bde068d4d812b824595efcd87ea4fa64168af18e1295d60ad6cfa89", 731110656ULL},
    SourceReceipt{"model-00031-of-00052.safetensors",
                  "727bb1bf4829360596a2845ee2730536408c4f52b322fffd8afc6bd972de5e3f", 38783936ULL},
    SourceReceipt{"model-00032-of-00052.safetensors",
                  "cc68cfd7f1e805422e6ab224638b115754adc3a84bdedebc71a4ee7b52159e0a", 731110656ULL},
    SourceReceipt{"model-00033-of-00052.safetensors",
                  "ee8d3fc76401172bdcb6fe4ad3b08ed8a9f0bc6e28a86bc6757a0998b27569a0", 38783936ULL},
    SourceReceipt{"model-00034-of-00052.safetensors",
                  "90c579b134e5b929903e7c8e897970109bb11574bcf50fceb72c65884388bae1", 46798856ULL},
    SourceReceipt{"model-00035-of-00052.safetensors",
                  "d6b9441c3fb72f5d13dfb8dfc410c0c176d94217d2a7626d3fd96c4db31ac134", 731110656ULL},
    SourceReceipt{"model-00036-of-00052.safetensors",
                  "130ee06f0ba0c8e760b7c57ae671458446ad8fd71548198d0005e8e553ba10a9", 38783936ULL},
    SourceReceipt{"model-00037-of-00052.safetensors",
                  "7464b7b51237bd66e5469fc4cb67f10d7b490af34d16670d57b102a3cfec6754", 731110656ULL},
    SourceReceipt{"model-00038-of-00052.safetensors",
                  "1a0ab61ef65a02dbf8455da1feb5eb059ff064bf04ce9d9db5216d0c849383f5", 38783936ULL},
    SourceReceipt{"model-00039-of-00052.safetensors",
                  "9f31f2fa95027f718a91c731b4537172576c05db6f8ac05ff3d17de7b4c27219", 731110656ULL},
    SourceReceipt{"model-00040-of-00052.safetensors",
                  "407f0e74455eb7050e6125f346c8434d4341ff07730cc670bc482b47f59521dc", 38783936ULL},
    SourceReceipt{"model-00041-of-00052.safetensors",
                  "4e8442377f265c009f6f82cf07447cc735385db6a673507ec61e1228c6e1b324", 731110656ULL},
    SourceReceipt{"model-00042-of-00052.safetensors",
                  "85ca012bff38fbbcb1171ea1d134d60db2bdeaf12e53f1b4e8cf6e36eaf319a3", 38783936ULL},
    SourceReceipt{"model-00043-of-00052.safetensors",
                  "01c56b23b7ea692675bc6f5f77b2a4959a51091435befd41428527f7128ea18f", 46798856ULL},
    SourceReceipt{"model-00044-of-00052.safetensors",
                  "a3ebcaf00a08bc25f838d255e1ca78f7a518dd5dd529d7d6199e3be27663b8dd", 731110656ULL},
    SourceReceipt{"model-00045-of-00052.safetensors",
                  "e9d559259cb0ff6043d25e94c11607f8a8057c7646763b0cb69c38b457840028", 38783936ULL},
    SourceReceipt{"model-00046-of-00052.safetensors",
                  "5e5cfe7a6e504ec49e1672a0c28dc14c1fd270b01740d6152e85932e9f2a2439", 731110656ULL},
    SourceReceipt{"model-00047-of-00052.safetensors",
                  "96ffe8358c3e8303b16dbe43f5016ff4e2dd84d633d53e20a4f93a1e8356f7e7", 38783936ULL},
    SourceReceipt{"model-00048-of-00052.safetensors",
                  "1dcdf08d0f47ac4378dc288e7f5426d8d1ab4d214a299613a967d50e7ab5d587", 731110656ULL},
    SourceReceipt{"model-00049-of-00052.safetensors",
                  "25da4593995db643b74d5ab71bd0618a0d7158ddad12bec8956866afb1b8fea5", 38783936ULL},
    SourceReceipt{"model-00050-of-00052.safetensors",
                  "ef5b1baa53abc6b6dfa24618ecbb3eac8a783dbfde456d8943d82f912f3c4d44", 731110656ULL},
    SourceReceipt{"model-00051-of-00052.safetensors",
                  "2da1f6cbbcfb36bf96bda840fc1442fb661262ed77c33be9e6d001301a684a1e", 38783936ULL},
    SourceReceipt{"model-00052-of-00052.safetensors",
                  "85db447be6acf54d029665874440e19e4a3fad3f75c1db7e703c3442e3c13d2c",
                  3599984132ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "3c3bc7efa8d658c2e909a0b9020eb0f72064e6647de348856af4dee9895bead9", 1905918ULL},
    SourceReceipt{"special_tokens_map.json",
                  "e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b", 563ULL},
    SourceReceipt{"tokenizer.json",
                  "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7", 17077484ULL},
    SourceReceipt{"tokenizer_config.json",
                  "10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc", 177209ULL},
};
constexpr std::array kNemotron35Lightning30bFoldTensors{
    ApprovedTransform{"ssm.a_neg_exp", 23,
                      "8cc7f9a9e5ba19d47674314afaff5b51ca7110ddea0ce69e80d8c7ebbf95ba60"},
};
constexpr std::array kNemotron35Lightning30bRelayouts{
    ApprovedTransform{"split", 46,
                      "c92e80551de783574413bf590e1aa0cce99d25c179a13d30e5f02192fc4338ff"},
};
constexpr std::uint32_t kNemotron35Lightning30bContext = 8192;
constexpr std::uint32_t kNemotron35Lightning30bOwners = 4;

// Nemotron-Labs Cascade-3 30B-A3B BF16 (Pre-M4 Stream A3,
// docs/experiments/prem4-nemotron-a3/README.md):
// nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672.
constexpr std::array kCascade330bBf16Sources{
    SourceReceipt{"chat_template.jinja",
                  "4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba", 10667ULL},
    SourceReceipt{"config.json", "10c3e105be3d121978b3b2b573d92c81ccc2f4a0486a354418e3ae9cbde94d31",
                  1803ULL},
    SourceReceipt{"generation_config.json",
                  "f34aa5ef920a9d84280283fc14bfa0c60d1dd74cdbcc3c148813dd20576326a4", 138ULL},
    SourceReceipt{"model-00001-of-00013.safetensors",
                  "a1026e9063948342d14401fbcd6d0216844f30e3b1377b5dfb76e440b4dee80f",
                  4991204576ULL},
    SourceReceipt{"model-00002-of-00013.safetensors",
                  "cf4fffd466cdd90a244562a3a6f0fbb434f700b15c2c9cefd7d436a5f2344549",
                  4992601048ULL},
    SourceReceipt{"model-00003-of-00013.safetensors",
                  "2580508e51fa30801e2cc5b115fe48d672de7058ee7a3cd26df5464d8404050d",
                  4992601392ULL},
    SourceReceipt{"model-00004-of-00013.safetensors",
                  "f6a989cf89d9b80a83683c56ee1c1c572475e5ee471af6c9b7af471cca9ac039",
                  4995692832ULL},
    SourceReceipt{"model-00005-of-00013.safetensors",
                  "f4fdbb09edd59467c0119fea3b0d2089d507a12e49f228e3097d6118a6ea40fd",
                  4980545560ULL},
    SourceReceipt{"model-00006-of-00013.safetensors",
                  "8bf1a7f830e6a227bdde1cf4bb8bb36df0ff380db49f0de8d7f4564d5e06a9c3",
                  4999409840ULL},
    SourceReceipt{"model-00007-of-00013.safetensors",
                  "4ed04e69cba9e504e06656c6151c94fa9532018bcc939991543025ad2c69c85a",
                  4992601520ULL},
    SourceReceipt{"model-00008-of-00013.safetensors",
                  "e38481c3ab06813a7fbab36997b081c6ea7fe692d4ee07eaadf8fb7f8fbb9a20",
                  4992601552ULL},
    SourceReceipt{"model-00009-of-00013.safetensors",
                  "af93707ea57f1931700ab89a308e7014c68e467fa88af1318b907c2b3ea1fb6b",
                  4995692832ULL},
    SourceReceipt{"model-00010-of-00013.safetensors",
                  "ad578539fa5b4ab43fe67f9b6f680254dfe5e41bb203c327fb271eae12d46333",
                  4992601552ULL},
    SourceReceipt{"model-00011-of-00013.safetensors",
                  "444bd5ce2a78c5b5483880730d90fd7f73ea61cb462bf3ef5c96258517163b40",
                  4995692832ULL},
    SourceReceipt{"model-00012-of-00013.safetensors",
                  "e6ed85ccfa62aaf3cece8cedfc3b789ccdd92e4034f59cfbd7804d6f069a05f8",
                  4995692848ULL},
    SourceReceipt{"model-00013-of-00013.safetensors",
                  "85eae2d8749f669720a437af80c209c6ba5fead9e86e7f83d01731933fbaf52a",
                  3239751032ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "5cc71522349fb51c17e1655e8d6c038c03db81d12b457d63c5daa37bccd15a49", 613296ULL},
    SourceReceipt{"special_tokens_map.json",
                  "8f34207bdc1124efcde783c475f1488dede0a3e2dec3af14a9d9065b5e068453", 449ULL},
    SourceReceipt{"tokenizer.json",
                  "3e2ca77237bf38244493a2cc8259ee308923fe008459f886178a523b981f66f8", 17078326ULL},
    SourceReceipt{"tokenizer_config.json",
                  "bb6da1cb8c18f3dded495d0eb62a5f2f5c773de2a6b660e1f4c9a7d3f5b95864", 177210ULL},
};
constexpr std::array kCascade330bFoldTensors{
    ApprovedTransform{"ssm.a_neg_exp", 23,
                      "8cc7f9a9e5ba19d47674314afaff5b51ca7110ddea0ce69e80d8c7ebbf95ba60"},
};
constexpr std::uint32_t kCascade330bContext = 16384;
constexpr std::uint32_t kCascade330bOwners = 4;

// NVIDIA-Nemotron-3-Nano-30B-A3B BF16 (Pre-M4 Stream A4,
// docs/experiments/prem4-nemotron-a4/README.md):
// nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c317.
constexpr std::array kNano330bBf16Sources{
    SourceReceipt{"chat_template.jinja",
                  "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862", 10504ULL},
    SourceReceipt{"config.json", "dd9fa380ac107b0477db5a26108db9febe6378e7bb3966a107944853ec4f76f8",
                  1817ULL},
    SourceReceipt{"generation_config.json",
                  "7a8f2d91a749d7a09b755daceacab14da9d66ebfdaea7e8583e48c0be01ee73d", 197ULL},
    SourceReceipt{"model-00001-of-00013.safetensors",
                  "4c77b0f1717f1fb11791fb62fc57ca56f59fd1427ac466849ef9705ac90729ea",
                  4991205008ULL},
    SourceReceipt{"model-00002-of-00013.safetensors",
                  "2e3de804d8c8bc6607a86d486f47301822a17f274e3c54425e71ff3516cde9b6",
                  4992601472ULL},
    SourceReceipt{"model-00003-of-00013.safetensors",
                  "e113d2a3f81515599744eab31a7ea4f6cb4e6fc2089fedeb22137e14ee792c9f",
                  4992601824ULL},
    SourceReceipt{"model-00004-of-00013.safetensors",
                  "c64af357042231114495897474859e515c7d9ac00a7819ecf57d634ad8753ec5",
                  4995693256ULL},
    SourceReceipt{"model-00005-of-00013.safetensors",
                  "1aa5867c6483ac2d52891e5cdce00ee49840c2c33709f3242b05e4682b39ead0",
                  4980545984ULL},
    SourceReceipt{"model-00006-of-00013.safetensors",
                  "fd411a714fad4954ee87fa76554ef79d3c85d309aff83c88b758061bf46009f1",
                  4999410040ULL},
    SourceReceipt{"model-00007-of-00013.safetensors",
                  "d16bc0bd0521e93b799e66ec913b2548417578a5f290f7023c4045dcd002f647",
                  4992601952ULL},
    SourceReceipt{"model-00008-of-00013.safetensors",
                  "fc0aea38d897f28b9cc506d0fa2c2ae040562c185691d11351478841f1f474cb",
                  4992601976ULL},
    SourceReceipt{"model-00009-of-00013.safetensors",
                  "34b4715b5765fdc8fb496573a4c6c8536ad426c40d266a47d0ce1f22de441c3f",
                  4995693256ULL},
    SourceReceipt{"model-00010-of-00013.safetensors",
                  "4124abfaa922336fa8a6ba1b8f55010caac4d62a24e5990e1a819266cedcd494",
                  4992601976ULL},
    SourceReceipt{"model-00011-of-00013.safetensors",
                  "d3bf1c127982233bef8ac299d5359f30aa0eaf013f8fca0645873b8e29393719",
                  4995693256ULL},
    SourceReceipt{"model-00012-of-00013.safetensors",
                  "4abbf8125860c87189dc4f37625fdba5b0c51af52eb2644f70836d9a4776f169",
                  4995693272ULL},
    SourceReceipt{"model-00013-of-00013.safetensors",
                  "9458d10c7e999db805c5fa6ffa778cc0dc63478ea4210a942759358736bebf1d",
                  3239751000ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "e4f8729dca1df07816a914b620c6c32976c89b74061740507e43d5a0279ff0ad", 613296ULL},
    SourceReceipt{"special_tokens_map.json",
                  "e3a4f63da745f02317a45e00e6476c17fc66ac41faf14bb1b0be1f3211b0ca53", 420ULL},
    SourceReceipt{"tokenizer.json",
                  "c6021eb6847e682f89aa52d5eb6e8c7d902a23acfc8137e25211cf84828f1592", 17077485ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3d568e506d0905285ae90a3fdd1482be7b6d0bf0b8ca9514d75dad4257b0827a", 188049ULL},
};

// NVIDIA-Nemotron-3-Nano-30B-A3B FP8 (Pre-M4 Stream A4,
// docs/experiments/prem4-nemotron-a4/README.md):
// nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8@9bee1944.
constexpr std::array kNano330bFp8Sources{
    SourceReceipt{"chat_template.jinja",
                  "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862", 10504ULL},
    SourceReceipt{"config.json", "f4fcbaaaed3ee215f86205a7600636cd930bde069f2b603d7ff908c046a0cd96",
                  1817ULL},
    SourceReceipt{"generation_config.json",
                  "7a8f2d91a749d7a09b755daceacab14da9d66ebfdaea7e8583e48c0be01ee73d", 197ULL},
    SourceReceipt{"hf_quant_config.json",
                  "e96eee54358742dd80535b2042d4b9b3aa99ba94fb82ea04209ba560b47acef4", 3047ULL},
    SourceReceipt{"model-00001-of-00010.safetensors",
                  "1faa3d94580c9b83d70dd6b7d2668b6ba0461e648ba5159f83e80139bf1369a7",
                  3999240760ULL},
    SourceReceipt{"model-00002-of-00010.safetensors",
                  "f7beb249f4dde47eb6199eacecb93724bd28b77126267ff4ba8bf292736a7ecb",
                  3997872560ULL},
    SourceReceipt{"model-00003-of-00010.safetensors",
                  "4a45b93f5da8f9e3029241a68a5eb88610178d703f6182853232995c82eddbf7",
                  3997873320ULL},
    SourceReceipt{"model-00004-of-00010.safetensors",
                  "68a9d0c07d047f78758ccf2aed198c27061c6664cb0df2e8462e7a8753cccfcd",
                  3997873136ULL},
    SourceReceipt{"model-00005-of-00010.safetensors",
                  "3850e4b8cd55248f1fd29d3d424fe9d5b77f8ce107ed7bd4f08dd6c980408bd8",
                  3997872896ULL},
    SourceReceipt{"model-00006-of-00010.safetensors",
                  "2f093ddc92fa57a634549cefe90c55f6c622432d3280cbcd3a12708aa814ab84",
                  3997872656ULL},
    SourceReceipt{"model-00007-of-00010.safetensors",
                  "c39259e5dd9ada25e1fa94e237968c7c0f874ddb0aa456a0cdc42cdf1f5c7b19",
                  3997872376ULL},
    SourceReceipt{"model-00008-of-00010.safetensors",
                  "fad59ac6cba1db25be784ce25c6cd356aa80a15f8a422c4470b7fc36bfc26aa0",
                  3997184888ULL},
    SourceReceipt{"model-00009-of-00010.safetensors",
                  "220a0bb702f36c060c6fa6478a8c720fdba7a549b92b85929139e99fb3eb888b", 698500912ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "43031ef8f24593d50d41948e79d1b579ade631b839f60eae6d127a6b114de87b", 1859729ULL},
    SourceReceipt{"special_tokens_map.json",
                  "e3a4f63da745f02317a45e00e6476c17fc66ac41faf14bb1b0be1f3211b0ca53", 420ULL},
    SourceReceipt{"tokenizer.json",
                  "c6021eb6847e682f89aa52d5eb6e8c7d902a23acfc8137e25211cf84828f1592", 17077485ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3d568e506d0905285ae90a3fdd1482be7b6d0bf0b8ca9514d75dad4257b0827a", 188049ULL},
};

// NVIDIA-Nemotron-3-Nano-30B-A3B NVFP4 (Pre-M4 Stream A4,
// docs/experiments/prem4-nemotron-a4/README.md):
// nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4@6efb4a2a.
constexpr std::array kNano330bNvfp4Sources{
    SourceReceipt{"chat_template.jinja",
                  "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862", 10504ULL},
    SourceReceipt{"config.json", "f4fcbaaaed3ee215f86205a7600636cd930bde069f2b603d7ff908c046a0cd96",
                  1817ULL},
    SourceReceipt{"generation_config.json",
                  "7a8f2d91a749d7a09b755daceacab14da9d66ebfdaea7e8583e48c0be01ee73d", 197ULL},
    SourceReceipt{"hf_quant_config.json",
                  "37ff9e85d04311916a38ff7bc28cae1972dfdc54d39da8439d3f85204b9e8fbf", 3050ULL},
    SourceReceipt{"model-00001-of-00005.safetensors",
                  "2fdac76b3e4906ce0fb0dd33ab51f011372a5473e0d6c5bb479b6f10d3f29fdb",
                  3998838864ULL},
    SourceReceipt{"model-00002-of-00005.safetensors",
                  "559806ee0cb6edcfc01805e24bac9182cb2611bad3993e0da05487d7a79b4f38",
                  4000414120ULL},
    SourceReceipt{"model-00003-of-00005.safetensors",
                  "d820849788701123d041501fb8ac88e4ade24a28a63cd663118797cfae910be2",
                  3999641680ULL},
    SourceReceipt{"model-00004-of-00005.safetensors",
                  "f5ccb7cfa7870ab2d099134c3f771ad4a158e0421b3bf7b2a0da53311a09cb14",
                  4000413336ULL},
    SourceReceipt{"model-00005-of-00005.safetensors",
                  "c9dd9142839367ad274019a7683bc84993217c8a63e70dd8e18656de0c4050eb",
                  3343488520ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "e076394997f518b64a2b81b9648a58063faa611c95a1d5fb5495e77194e5dfb7", 2497886ULL},
    SourceReceipt{"special_tokens_map.json",
                  "e3a4f63da745f02317a45e00e6476c17fc66ac41faf14bb1b0be1f3211b0ca53", 420ULL},
    SourceReceipt{"tokenizer.json",
                  "c6021eb6847e682f89aa52d5eb6e8c7d902a23acfc8137e25211cf84828f1592", 17077485ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3d568e506d0905285ae90a3fdd1482be7b6d0bf0b8ca9514d75dad4257b0827a", 188049ULL},
};
constexpr std::array kNano330bFoldTensors{
    ApprovedTransform{"ssm.a_neg_exp", 23,
                      "8cc7f9a9e5ba19d47674314afaff5b51ca7110ddea0ce69e80d8c7ebbf95ba60"},
};
constexpr std::array kNano330bNvfp4Relayouts{
    ApprovedTransform{"split", 332,
                      "03cd4ab80a4523e35ca6ca40b307f68ae3877bfc1ea1ae4a78c94644fa5650f8"},
};
constexpr std::uint32_t kNano330bContext = 16384;
constexpr std::uint32_t kNano330bOwners = 4;

// Inkling 2 Mini official NVFP4 + MXFP8 ModelOpt (INK-4b + INK-10 + APPR-INK,
// docs/experiments/m35-ink4/README.md, docs/experiments/m35-ink10/README.md):
// thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7 (text only).
constexpr std::array kInkling2MiniNvfp4Sources{
    SourceReceipt{"chat_template.jinja",
                  "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc", 6868ULL},
    SourceReceipt{"config.json", "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
                  2722ULL},
    SourceReceipt{"generation_config.json",
                  "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7", 98ULL},
    SourceReceipt{"hf_quant_config.json",
                  "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143", 67924ULL},
    SourceReceipt{"model-00001-of-00001.safetensors",
                  "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
                  19526019168ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838", 109300ULL},
    SourceReceipt{"processor_config.json",
                  "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d", 461ULL},
    SourceReceipt{"special_tokens_map.json",
                  "c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0", 529ULL},
    SourceReceipt{"tokenizer.json",
                  "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6", 26178678ULL},
    SourceReceipt{"tokenizer_config.json",
                  "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636", 13235ULL},
};
constexpr std::array kInkling2MiniRelayouts{
    ApprovedTransform{"split", 96,
                      "88345ffa483e0ce0c5938c4ce8794f49b72795eac7e17d40096f96f3b9c494b8"},
};
constexpr std::uint32_t kInkling2MiniContext = 10240;
constexpr std::uint32_t kInkling2MiniOwners = 4;

// M3.10 qualified text LLM & drafter fleet (2026-12-11).
constexpr std::array kLfm258bA1bQ8Sources{
    SourceReceipt{"LFM2.5-8B-A1B-Q8_0.gguf",
                  "33ab3b8ce6a964fb8ebac89360c9b3cf72c4fa418d5e4c0a94d46883124d5c02",
                  9010195680ULL},
};
constexpr std::array kLfm258bA1bDsparkF16Sources{
    SourceReceipt{"LFM2.5-8B-A1B-DSpark-F16.gguf",
                  "a73be221783d3e832016c73945640fd81376f5de7a250025fd67a536435ce4b6", 663691104ULL},
};
constexpr std::array kMiniCpm52bQ8Sources{
    SourceReceipt{"MiniCPM5-2B-Q8_0.gguf",
                  "c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078",
                  2679710688ULL},
};
constexpr std::array kMiniCpm52bDsparkSources{
    SourceReceipt{"MiniCPM5-2.6B-DSpark.gguf",
                  "5bc6303d2171984a8e00823cb5c74e91629e7c39a419b10125a6c2f1d4fa9f84", 652730272ULL},
};
constexpr std::array kMiniCpm515bQ8Sources{
    SourceReceipt{"MiniCPM5-15B-A2.5B-Q8_0.gguf",
                  "ae49af3be3980a40dd8761b9674e73b1324ff1e51afe25044ae3480eb2180f03",
                  15971711008ULL},
};
constexpr std::array kMiniCpm515bDsparkSources{
    SourceReceipt{"MiniCPM5-15B-A2.5B-DSpark.gguf",
                  "13841d58795d722acfe260b30f8ef2bcd7dfa83709309287d399bb7ecd46df9e", 862445472ULL},
};
constexpr std::array kGranite428bQ8Sources{
    SourceReceipt{"granite-4.2-8b-Q8_0.gguf",
                  "fb66ad5750680c77c76b9dc095961375f14fc88ba15fd5fc084ef6e6701bad77",
                  9345613952ULL},
};
constexpr std::array kGemma426bQ8Sources{
    SourceReceipt{"gemma-4-26B-A4B-it-Q8_0.gguf",
                  "5f7cbd0f4564e84342fc34321a09acb54b1a3da9215124e5bf444baa6dda152c",
                  26859861728ULL},
};
constexpr std::array kGemma431bQ8Sources{
    SourceReceipt{"gemma-4-31B-it-Q8_0.gguf",
                  "d5808e5874e660a85ab45b2da00c9e3b4a003621249a333772232d1a703e4d67",
                  32635677632ULL},
};
constexpr std::array kGemma431bMtpQ8Sources{
    SourceReceipt{"mtp-gemma-4-31B-it-Q8_0.gguf",
                  "5ae8b0117bed601e8924c6305bd5b0585de361d51f0e77091bcb4252cf1f27de", 514687104ULL},
};
constexpr std::array kGemma412bQatQ40Sources{
    SourceReceipt{"gemma-4-12b-it-qat-q4_0.gguf",
                  "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b",
                  6975879296ULL},
};
constexpr std::array kGemma412bMtpQ8Sources{
    SourceReceipt{"mtp-gemma-4-12b-it-Q8_0.gguf",
                  "145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b", 465109248ULL},
};
constexpr std::array kGemma4E4bMtpQ8Sources{
    SourceReceipt{"mtp-gemma-4-E4B-it-Q8_0.gguf",
                  "b6a723115efa510d3b3215db1e26790dae84cd08c2134a764f3d194f1f0c3376", 98653248ULL},
};
constexpr std::array kGemma4E2bMtpQ8Sources{
    SourceReceipt{"mtp-gemma-4-E2B-it-Q8_0.gguf",
                  "9eba819938efccfd6044f8af84e3bbfddc639a2bcf32ebc36420e6a649191919", 97817664ULL},
};
constexpr std::array kClefFlashQ8Sources{
    SourceReceipt{"Clef-Flash-Q8_0.gguf",
                  "d7c352faf1bdd9ea24d0b9347e8eb1eb4bbadeff6c02383bf750215a74f2f1f1",
                  9657260192ULL},
};
constexpr std::array kClefQ8Sources{
    SourceReceipt{"Clef-Q8_0.gguf",
                  "07c6410af7011e0e56873a3b0b3f4ad9e31fb176f0ca80d6fd1525fe6f036548",
                  28732215360ULL},
};
constexpr std::array kTernaryBonsaiQ2Sources{
    SourceReceipt{"Ternary-Bonsai-27B-Q2_0.gguf",
                  "868c11714cf8fe47f5ec9eeb2be0ab1a337112886f92ee0ede6b855c4fa31757",
                  7165121600ULL},
};
constexpr std::array kTernaryBonsaiDsparkQ41Sources{
    SourceReceipt{"Ternary-Bonsai-27B-dspark-Q4_1.gguf",
                  "c4810091d244eddc61a0cc4966e584b0959f141e3c66c0d371a6652d9f647da9",
                  1946393568ULL},
};
constexpr std::array kQwen435bQ8Sources{
    SourceReceipt{"Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
                  "b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97", 10948032ULL},
    SourceReceipt{"Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf",
                  "3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7",
                  42619392576ULL},
    SourceReceipt{"Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf",
                  "1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d",
                  6373625248ULL},
};
constexpr std::array kQwen435bMtpQ8Sources{
    SourceReceipt{"mtp-Qwen4-35B-A3B-Q8_0.gguf",
                  "26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2",
                  2006806176ULL},
};
constexpr std::array kQwen435bNvfp4Sources{
    SourceReceipt{"chat_template.jinja",
                  "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", 11897ULL},
    SourceReceipt{"config.json", "a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7",
                  26083ULL},
    SourceReceipt{"generation_config.json",
                  "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc", 201ULL},
    SourceReceipt{"hf_quant_config.json",
                  "dacf3dea8f63a9bc102a4b87368266b19af6a5d1a15284921ce8e1f2902fe228", 19278ULL},
    SourceReceipt{"model-00001-of-00011.safetensors",
                  "566336d97ebfd9aeb83093cf024d40a73240790201dc6c4010e3aa442f189f63",
                  4320101152ULL},
    SourceReceipt{"model-00002-of-00011.safetensors",
                  "8cb0444328c504137fca8ade50c3b4a9f6220cdd94c4a41e25a0bd77d30d5ab5",
                  4320101160ULL},
    SourceReceipt{"model-00003-of-00011.safetensors",
                  "af172e98b6e71431dcaf0ce3c54c418af3b5771703d15d6bb11c19e52de9d35a",
                  4320101160ULL},
    SourceReceipt{"model-00004-of-00011.safetensors",
                  "082608a9178ef1ef898637e4efcdf538db94a22257f704cc9d359254e13950f3",
                  4320101168ULL},
    SourceReceipt{"model-00005-of-00011.safetensors",
                  "8fbb9547980711d6650a4711561d72df9495c657912726d5c567cf24070a970b",
                  3200074952ULL},
    SourceReceipt{"model-00006-of-00011.safetensors",
                  "ffb28872f4e6b7ded5d607543b3efe7a2e4227997cd6688b8d3a22da18c4899f",
                  5001858732ULL},
    SourceReceipt{"model-00007-of-00011.safetensors",
                  "a9c6ee89bdf9226257a667c6dde66d8a9ae981f1ae8282a8c8937439642b5bd3",
                  5003655704ULL},
    SourceReceipt{"model-00008-of-00011.safetensors",
                  "44312db528b88f06f84f33a2b18a5c8635ecbfa9d56fbfb10ab4474d2564239d",
                  4985053736ULL},
    SourceReceipt{"model-00009-of-00011.safetensors",
                  "268bd47f06b70c160ecd70a151e2ed5cc18c30af3c3b3f939b7841445fc8a307",
                  5003360472ULL},
    SourceReceipt{"model-00010-of-00011.safetensors",
                  "090252248c2837f16c172572f091256ec74f6af20f6911c111b66f9273f3168e",
                  4783456968ULL},
    SourceReceipt{"model-00011-of-00011.safetensors",
                  "367f88bb517355a26207ba4414cec3eca215340f5c0816bf7f2e21a9f29dade5",
                  1620050576ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c", 13708825ULL},
    SourceReceipt{"preprocessor_config.json",
                  "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b", 476ULL},
    SourceReceipt{"processor_config.json",
                  "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af", 132ULL},
    SourceReceipt{"tokenizer.json",
                  "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", 13305274ULL},
    SourceReceipt{"tokenizer_config.json",
                  "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15", 7334ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a", 471ULL},
};
constexpr std::array<std::string_view, 3> kQwen435bNvfp4Folds{"gdn.value_heads_tiled",
                                                              "norm.plus_one", "ssm.a_neg_exp"};
constexpr std::array kQwen435bNvfp4FoldTensors{
    ApprovedTransform{"gdn.value_heads_tiled", 240,
                      "ac9edc080ec4042c3c44671794030ca7b039ce7b54f13bc10b0e68ba7ff52c71"},
    ApprovedTransform{"norm.plus_one", 124,
                      "ec0940b6c00967febb2fb3ae75162da67b38dad2537fa4aba2041ae6a21b4434"},
    ApprovedTransform{"ssm.a_neg_exp", 30,
                      "3b4c64643cae4497e11ba1a0791630caba7e88be082547f7e1b378741990fd86"},
};
constexpr std::array kQwen435bNvfp4Relayouts{
    ApprovedTransform{"split", 160,
                      "ff5fe3ff169e1e0eb13269fc7fb768582826b4e07f1c06a832f3a8ad8d8a029d"},
};
constexpr std::array kQwen435bDflash2Sources{
    SourceReceipt{"README.md", "326c15966794cc99291f2d9236fdd29912b8cea5ef6c1b1098c8bac00447ce13",
                  3950ULL},
    SourceReceipt{"config.json", "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
                  2072ULL},
    SourceReceipt{"model.safetensors",
                  "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d", 790326352ULL},
};

// M3.10 closeout checkpoints & drafters (2026-12-12).
constexpr std::array kQwen435bGsqRcoIq3XxsSources{
    SourceReceipt{"Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                  "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
                  15537914144ULL},
    SourceReceipt{"Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
                  "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                  21760487616ULL},
};
constexpr std::array kMistral4Nvfp4Sources{
    SourceReceipt{"README.md", "4ac7da1b14ee8461ab1d9f25610744bcf15d89fb1fc637d42694ccd10bc70182",
                  12454ULL},
    SourceReceipt{"chat_template.jinja",
                  "e1ac482f1ae320e20974c60a8b09f7cd6477366f189ba81459789154961eb6cb", 18124ULL},
    SourceReceipt{"consolidated-00001-of-00013.safetensors",
                  "75ea0955c40d5502c80776f670143c92aec8ad8001c659a9432e24ff9a3c8eea",
                  5781786100ULL},
    SourceReceipt{"consolidated-00002-of-00013.safetensors",
                  "e6202ca0e47111c140bd1a64bc5b7442996685c701fab13728976511dd4ca60e",
                  5744553748ULL},
    SourceReceipt{"consolidated-00003-of-00013.safetensors",
                  "ac52a967905d42ddf73e030d0aabaec92c307e7604feac86a356ee1ba41ab578",
                  5749272664ULL},
    SourceReceipt{"consolidated-00004-of-00013.safetensors",
                  "ce7a571f059e911de8816b9a566aa9061660bbbe74474f0c4d807be85191fe06",
                  5739834568ULL},
    SourceReceipt{"consolidated-00005-of-00013.safetensors",
                  "33e891ff5afab973ea62beda27b270583c870bb24e87cbe54e8b14589e4d5eec",
                  5744552812ULL},
    SourceReceipt{"consolidated-00006-of-00013.safetensors",
                  "05b3b78aff7b5ead0308d22f250eba45eda970713651862d08241bbfd89419b8",
                  5749272624ULL},
    SourceReceipt{"consolidated-00007-of-00013.safetensors",
                  "d127ea291869069d304a71624f683aa0cb738e25ab75ff9a63e4366d296433a8",
                  5739834752ULL},
    SourceReceipt{"consolidated-00008-of-00013.safetensors",
                  "d4b7d69cc76325f5391d724485ba698e988e7764787e8a656f579fed62bf2aae",
                  5744552508ULL},
    SourceReceipt{"consolidated-00009-of-00013.safetensors",
                  "ad51ab8eac12a725b160c709dc2342fc3c52231667eeb4c63159a71fa56e76a7",
                  5749272616ULL},
    SourceReceipt{"consolidated-00010-of-00013.safetensors",
                  "3b471b37e77f8b4f397a81c23f626aa19212e3c305f881fea0032045dea51733",
                  5739834152ULL},
    SourceReceipt{"consolidated-00011-of-00013.safetensors",
                  "3100bb5bb5f6c5ddeab837632b1035d200a7d9cd841e45ac2fe3b5789f72e25a",
                  5744550116ULL},
    SourceReceipt{"consolidated-00012-of-00013.safetensors",
                  "7f8478328445f5dad3f758f157c754254b86383e614da8dd2f78baa4d9fd3804",
                  7579242060ULL},
    SourceReceipt{"consolidated-00013-of-00013.safetensors",
                  "1501202f4457691aaec4a60875b019d01a9db3a9400211f6a35846cfdad4283a", 1469648ULL},
    SourceReceipt{"consolidated.safetensors.index.json",
                  "237ec5663a58cd81e2e5fc65792f17f900cd69d37a11745aa0a136dca64f106a", 5090861ULL},
    SourceReceipt{"params.json", "45eabcec1cfb3c2dc1e90f93a2395008ec82f7dd458d12b0b8c9e0aadb6c503d",
                  2969ULL},
    SourceReceipt{"processor_config.json",
                  "75fd59fef06dfa512cda2a8db466816f65dce0577d767088e1cac60335051da6", 701ULL},
    SourceReceipt{"tokenizer.json",
                  "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd", 17077420ULL},
    SourceReceipt{"tokenizer_config.json",
                  "98e7ddc8beb9776d8735be0e1d15ab8a903d279a0d0ccf917b494a81cde51ffb", 22000ULL},
};
constexpr std::array kMistral4Nvfp4FoldTensors{
    ApprovedTransform{"mla.kv_b_split", 72,
                      "70ac2a79e261d1dd2ec20cb792d1e0971d13a22396e803451b6e1486d97fa027"},
};
constexpr std::array kMistral4Nvfp4Relayouts{
    ApprovedTransform{"split", 468,
                      "0af51e571fe8b5c9c470ff244fa4e8d22c8e1572602bb6e23f3b3aa357de1336"},
};
constexpr std::array kMistral4EagleSources{
    SourceReceipt{"README.md", "320248f2d312481711c37c87ee8b90d0a7546e8a753b93e78d6b20624a15b5ba",
                  11767ULL},
    SourceReceipt{"chat_template.jinja",
                  "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb", 15168ULL},
    SourceReceipt{"consolidated.safetensors",
                  "fe26a882ffbafe23c72d7f043db436934696ed3a1a6ee4b1768cdd13261b3f7e", 391695220ULL},
    SourceReceipt{"params.json", "0d209156458dcede321bf14eda60107059d21cacbb9e66fc95453eaef7036d74",
                  725ULL},
};
constexpr std::array kBolt24gbLiLiCorrSources{
    SourceReceipt{"README.md", "4b36173d5c94e63a38128a2470483b11f4bf51a63469dee645f220eaebdacc2e",
                  14482ULL},
    SourceReceipt{"config.json", "006c3f02f39cbaa10b6b6cabff88d64a9e40ff56b57d5aec9b452abe9dbc10e0",
                  2389ULL},
    SourceReceipt{"hf_quant_config.json",
                  "848259a76e0dce8e4dd48102c049a2b854b6fcea203068c329ffeee76f12633d", 5594ULL},
    SourceReceipt{"model.safetensors",
                  "850c121c5fa444dfdebbc15d8f23a1ab2beda55863460ab44203e3cb63808562", 962485872ULL},
};
constexpr std::array kLightning30bDsparkSources{
    SourceReceipt{"README.md", "a615131355756d411f712678c0c7f58f713b6fa7dd235adeeff52c40da1bb388",
                  13979ULL},
    SourceReceipt{"config.json", "e390ae49aaf2137b4bf3009c229cba852c44032163bb151b20bbc2376d3a6125",
                  1995ULL},
    SourceReceipt{"hf_quant_config.json",
                  "5b4eea93e73f8b14ac5a8ec98369c8100fb9911e25fe030afe87a82d44e68887", 280ULL},
    SourceReceipt{"model.safetensors",
                  "27e3225376a7d65e2b602a3909c8526217bdc7ad29a2310f5f8b66f7d5343d13",
                  1349057504ULL},
};
constexpr std::array kInkling2MiniGgufEa0c79b2Sources{
    SourceReceipt{"Inkling-2-Mini-UD-Q8_K_XL.gguf",
                  "dfb04bf37bee457f98800989dedf93ec442ede8636dbea9433992f1e527e9a41",
                  22867451616ULL},
};
constexpr std::array kInkling2MiniDsparkEa0c79b2Sources{
    SourceReceipt{"dspark-Inkling-2-Mini-Q8_0.gguf",
                  "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773", 402278560ULL},
};
constexpr std::array kInkling2MiniGguf8078d149Sources{
    SourceReceipt{"Inkling-2-Mini-UD-Q8_K_XL.gguf_file",
                  "2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68",
                  22867452896ULL},
};
constexpr std::array kInkling2MiniDspark8078d149Sources{
    SourceReceipt{"dspark-Inkling-2-Mini-Q8_0.gguf_file",
                  "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0", 503889952ULL},
};
constexpr std::array kBolt24gbGgufSources{
    SourceReceipt{"NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf",
                  "91d63363e782c8a3d5f4be42816eba8e0d42dd2530bd07a7d0d2dc440599af75",
                  22018326528ULL},
};
constexpr std::array kBolt24gbLiLiCorrGgufSources{
    SourceReceipt{"NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf",
                  "080e1ea41c9562a7804dbf30c6fbd4d17e216c6b8ff666f88e6edb1816010194", 998242560ULL},
};
constexpr std::array kClef2Sources{
    SourceReceipt{"config.json", "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
                  3831ULL},
    SourceReceipt{"generation_config.json",
                  "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc", 201ULL},
    SourceReceipt{"model-00001-of-00033.safetensors",
                  "8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980",
                  3840087952ULL},
    SourceReceipt{"model-00002-of-00033.safetensors",
                  "d2a8ff40a2b7c3b35748dea244a2ccd6e39a8cb7a9fffa27d5bf7e1afd40fefb",
                  3840087968ULL},
    SourceReceipt{"model-00003-of-00033.safetensors",
                  "cfd22a6460b68b546f030d45ec2b3aadb8533ec7bf892ec7465f5fb17eaebe71",
                  3840087968ULL},
    SourceReceipt{"model-00004-of-00033.safetensors",
                  "04315039a4bf4e8db8015ea58252997982064e70ff1c05de0f8b012d99e3b1be",
                  3840087968ULL},
    SourceReceipt{"model-00005-of-00033.safetensors",
                  "41d12065433d708ff932f6afab0023fdf7a11cb739ed48cafd683614f583a044",
                  3840087968ULL},
    SourceReceipt{"model-00006-of-00033.safetensors",
                  "d1ed925b6c04a25805199b398ddc6b36c13a65fe533a1d5760b98c3e6918fdce",
                  3840087968ULL},
    SourceReceipt{"model-00007-of-00033.safetensors",
                  "0bd48269eebf069e28e7ae44f1b63313e10a69c2bcfa1319d2240d3a2d892751",
                  3840087968ULL},
    SourceReceipt{"model-00008-of-00033.safetensors",
                  "c1db7c60efe11de5d13915f2fb76cbaff5377fc10ec1888aaf800c36cb893779",
                  3840087968ULL},
    SourceReceipt{"model-00009-of-00033.safetensors",
                  "e46d2f21ee3bacce976e531a09bc08b37609e9ed4c4929cf9b973592b9efe640",
                  3840087976ULL},
    SourceReceipt{"model-00010-of-00033.safetensors",
                  "5351b09ce9de1f430a3c50b90a1b6b6c17eef3b3299d8468ffc378b0908a5017",
                  3840087976ULL},
    SourceReceipt{"model-00011-of-00033.safetensors",
                  "fa0c3f0f4ffd4cb61d86518e4b2eb5138a08927a28c52faeadd26f5e880afbad",
                  3657863056ULL},
    SourceReceipt{"model-00012-of-00033.safetensors",
                  "6536563909b67c81b6605ecf0a32585a59333e8165510c2162411424d7612bdd",
                  3758097088ULL},
    SourceReceipt{"model-00013-of-00033.safetensors",
                  "b100394fbb5c9151c01f696d31be13d7c69cadd408233ac8edd28cfd2a9ad2c1",
                  3221226048ULL},
    SourceReceipt{"model-00014-of-00033.safetensors",
                  "bb5e24b1956a0b8874dae3532381888c5014c44511e214e3f9a339c9735455d3",
                  3221226048ULL},
    SourceReceipt{"model-00015-of-00033.safetensors",
                  "a24697f8b31751e8a6272221467c5a08539bfe867e1b37f30862183b3b29434d",
                  3221226048ULL},
    SourceReceipt{"model-00016-of-00033.safetensors",
                  "7d70c9285f39fca53734bbe81a4c6f40958ff3e400383fed1a1ea6fc6688a523",
                  3221226048ULL},
    SourceReceipt{"model-00017-of-00033.safetensors",
                  "74f7d615c419e819d34af5d482864a200ec3dfe6198fcb6cd5f5ad0943a202c1",
                  3221291720ULL},
    SourceReceipt{"model-00018-of-00033.safetensors",
                  "5aa62117c56f3649a74cc752bc18f21258b14f8fb551969f03400ffec224351b",
                  3221226048ULL},
    SourceReceipt{"model-00019-of-00033.safetensors",
                  "1d7cb1eab8023181c3863a982a4603bff8da31a07ef02a8d948be4e5ac3149fe",
                  3238003400ULL},
    SourceReceipt{"model-00020-of-00033.safetensors",
                  "0dbeb83ec10a295a577d0d9b6462531e2c9d9c5c52584aea22119d016903f921",
                  3223389032ULL},
    SourceReceipt{"model-00021-of-00033.safetensors",
                  "4931a23f62156467ce60ff8e28a6cd747336c29ff7ef75f6a61d006cfa2d582a",
                  3225420512ULL},
    SourceReceipt{"model-00022-of-00033.safetensors",
                  "2b9b27ee8627534b84872a50fa296f5b9f405625421cfdc2ab8672c6864a4617",
                  3221226048ULL},
    SourceReceipt{"model-00023-of-00033.safetensors",
                  "ea9b88e66c69f91c62c82bb74f834f04e560dea0d85e597065f6f7a3ea7871b5",
                  3221242576ULL},
    SourceReceipt{"model-00024-of-00033.safetensors",
                  "073489def242bcf7bd852e757eaa15abbcd7c9a4f0872a3ffb9956f273a6a7aa",
                  3221226048ULL},
    SourceReceipt{"model-00025-of-00033.safetensors",
                  "ced7a3bad9207d1db11b8003525d401477b8fa63b36516ac4832f79581ad3fb4",
                  3222274752ULL},
    SourceReceipt{"model-00026-of-00033.safetensors",
                  "4e596140b404314bd65f1fe2b1881e8a2a52df2567054a3babea4d93a8140d05",
                  3221226048ULL},
    SourceReceipt{"model-00027-of-00033.safetensors",
                  "a733829cab64f2645b0a8afca7c98f72c1ed7664b4a03b0e3a36f3959088d0f4",
                  3292529656ULL},
    SourceReceipt{"model-00028-of-00033.safetensors",
                  "343eee254c78265efb5bac7cacfede9679323d7f295d99d2546c91939f8ae504",
                  3223323344ULL},
    SourceReceipt{"model-00029-of-00033.safetensors",
                  "37b458a7ee1931d7a82d00d9f547d19d3ba623e0759ffc7b8306170c57d6e62a",
                  3221291736ULL},
    SourceReceipt{"model-00030-of-00033.safetensors",
                  "6618adc7aa5ac08cf01f6673367d71ae31c7321f661032c9542e86f42bb00876",
                  3221242576ULL},
    SourceReceipt{"model-00031-of-00033.safetensors",
                  "3afa2e1904ac8df657c1a45dd4807d28bcd522c411c80ab8b94f70da62409e65",
                  3990681344ULL},
    SourceReceipt{"model-00032-of-00033.safetensors",
                  "033727700273969d7b4f5f28c700bdbfa1b13ec4b4ab9fe35518580ac90b6003",
                  3983571640ULL},
    SourceReceipt{"model-00033-of-00033.safetensors",
                  "db0738d0a1a1571e3ef02f155b4f6b4f9eb3fa2abf60e78e77c63f889971ab55",
                  1775812056ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947", 150088ULL},
    SourceReceipt{"preprocessor_config.json",
                  "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b", 476ULL},
    SourceReceipt{"processor_config.json",
                  "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af", 132ULL},
    SourceReceipt{"tiktoken.model",
                  "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315", 4827458ULL},
    SourceReceipt{"tokenizer_config.json",
                  "530726b89874b5718007a8d85e36a05616c370ce236a90dc5c6fcf7d3d7fb589", 7645ULL},
    SourceReceipt{"video_preprocessor_config.json",
                  "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a", 471ULL},
};

// NVIDIA-Nemotron-3.5-Decision-8B BF16 & NVFP4 (M3.11 step 0,
// docs/experiments/m311-0-nemotron-decision/README.md).
constexpr std::array kNemotronDecision8bBf16Sources{
    SourceReceipt{"chat_template.jinja",
                  "24901e3846b530e3ed20436b26ea1cd7b3768ab2b2645e31c47df1413ab289dc", 10498ULL},
    SourceReceipt{"config.json", "5a1132b6eaa1476b613a368d2a5e2f90c0026c287b5234d119434ecc36c8404c",
                  1210ULL},
    SourceReceipt{"decision.json",
                  "8d28caeb579e0f123a3ee482ed15ef0988d78de777a3c285e4cbdaf5166c7f2b", 6455ULL},
    SourceReceipt{"decision_template.jinja",
                  "46c2631b0e2ea5b3e96263222099f018c63c66c44acae75c646b3c3adc415bf8", 474ULL},
    SourceReceipt{"model-00001-of-00004.safetensors",
                  "ac1ec6b8189f867d27614747c03dbcc537b47fe6b0c0d7377e0e37b0e96d1cb7",
                  4999723728ULL},
    SourceReceipt{"model-00002-of-00004.safetensors",
                  "165a2e1be3da6ce8e32feb0e30506bbb605f59eabb3d003e1910d5d94ac9137b",
                  4999819336ULL},
    SourceReceipt{"model-00003-of-00004.safetensors",
                  "d79962cd5fb59efe2e18ff2b024877c270950877785af9edf55463a6506b9248",
                  4915916168ULL},
    SourceReceipt{"model-00004-of-00004.safetensors",
                  "48624310c2c413eff054fda2bd1cdb0dc27ce65b820d31c1c554879332499c55",
                  2063684560ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "e56b1de8393a8e0da1109c92730d58c25642ec54350dd1af124a8fd24e987d21", 25436ULL},
    SourceReceipt{"special_tokens_map.json",
                  "e3a4f63da745f02317a45e00e6476c17fc66ac41faf14bb1b0be1f3211b0ca53", 420ULL},
    SourceReceipt{"tokenizer.json",
                  "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7", 17077484ULL},
    SourceReceipt{"tokenizer_config.json",
                  "6acf5cc3be4935b5128dea755b2770a548614cafd00e0ef6f372cf30f7fa65eb", 177328ULL},
};
constexpr std::array kNemotronDecision8bNvfp4Sources{
    SourceReceipt{"chat_template.jinja",
                  "24901e3846b530e3ed20436b26ea1cd7b3768ab2b2645e31c47df1413ab289dc", 10498ULL},
    SourceReceipt{"config.json", "3ee129cde6d52b14ac8c2f6b24604cefa72b5d2d3932ffdf1bc59797e214d194",
                  35249ULL},
    SourceReceipt{"decision.json",
                  "8bc641b0cb55b7417fe3837bb5ac9d66b017bd8b58241c5bbcd7e8b0165a9bdc", 6455ULL},
    SourceReceipt{"decision_template.jinja",
                  "46c2631b0e2ea5b3e96263222099f018c63c66c44acae75c646b3c3adc415bf8", 474ULL},
    SourceReceipt{"model.safetensors",
                  "a2da22b9a29275b583ada99ddbf7022c9d8c142c37a917c53ad1d7fb4db2c443",
                  7090089840ULL},
    SourceReceipt{"special_tokens_map.json",
                  "e3a4f63da745f02317a45e00e6476c17fc66ac41faf14bb1b0be1f3211b0ca53", 420ULL},
    SourceReceipt{"tokenizer.json",
                  "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7", 17077484ULL},
    SourceReceipt{"tokenizer_config.json",
                  "6acf5cc3be4935b5128dea755b2770a548614cafd00e0ef6f372cf30f7fa65eb", 177328ULL},
};
constexpr std::array kNemotronDecision8bNvfp4Relayouts{
    ApprovedTransform{"split", 417,
                      "e79ef05fecaf240b154faf60f239cb06d5bc3209a82c702afff420d617560423"},
};

// GLM-5.3-Flash EXL3 2.5 bpw (Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw@f286c77a) and its DFlash2
// drafter (incoai/GLM-5.3-Flash-DFlash2@bf582e4e).
constexpr std::array<std::string_view, 1> kGlm53TrellisFolds{"ssm.a_neg_exp"};
constexpr std::array kGlm53TrellisFoldTensors{
    ApprovedTransform{"ssm.a_neg_exp", 34,
                      "ed177c365efb2714f68b4be3015593a18303f681b48cbdba11f3aeea640716a9"},
};
constexpr std::array kGlm53TrellisSources{
    SourceReceipt{"chat_template.jinja",
                  "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4", 10830ULL},
    SourceReceipt{"config.json", "7ea0e8c6f012437183a8fa717ff46328c9e1cac2a37a41a4da2f09acd051bbc5",
                  6180ULL},
    SourceReceipt{"generation_config.json",
                  "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f", 194ULL},
    SourceReceipt{"model-00001-of-00015.safetensors",
                  "9d03d0f842c91d2b685728e7c6fdcc95054a229ad6c83038927a558a70c0a510",
                  6623999228ULL},
    SourceReceipt{"model-00002-of-00015.safetensors",
                  "fd2827b1122e9536b1c084bdb109e0753ce57a6caaef1515469769b74a21843b",
                  7177576702ULL},
    SourceReceipt{"model-00003-of-00015.safetensors",
                  "f46b2a5c3838aa728f42002f6043dda7ed67ea404a8ea1d8d5b508dde75ec5e4",
                  7164930075ULL},
    SourceReceipt{"model-00004-of-00015.safetensors",
                  "cfef4b61e3347ab7872ed074e5259a39c096a0785d556a442bfbc7c3a53edde7",
                  7177587199ULL},
    SourceReceipt{"model-00005-of-00015.safetensors",
                  "e9fdd06497c17e69444f3940aa1303df231e693de424c6390938ff0930538f4d",
                  7177587199ULL},
    SourceReceipt{"model-00006-of-00015.safetensors",
                  "fafb4793f4a6f3a34f57ea102e37220a5316928435d43a034f8b4a2ebefff220",
                  7177587199ULL},
    SourceReceipt{"model-00007-of-00015.safetensors",
                  "a42b600da0c0dec0f23fdccc62921282e8cc55fb2073118af8a8c72e8573c61e",
                  7164937065ULL},
    SourceReceipt{"model-00008-of-00015.safetensors",
                  "247a6ba87979273fe25ebd2759c9ffbf2c0f3837dba8591e8fedb8f8be3752a3",
                  7177587199ULL},
    SourceReceipt{"model-00009-of-00015.safetensors",
                  "fec08521f45a65f3ada3f1d9d0190b74e7f05edc841e6220a62be1b79a36fa55",
                  7177587199ULL},
    SourceReceipt{"model-00010-of-00015.safetensors",
                  "8d34a052d2835bdf45db93e0c87283a568888cd3c2f95fb58fce64f8d2d10375",
                  7177587199ULL},
    SourceReceipt{"model-00011-of-00015.safetensors",
                  "a86595edefe8ef2d311fa57feb1c20f1bbc6c13975eeecc4410db5fd5fdffdf9",
                  7164937065ULL},
    SourceReceipt{"model-00012-of-00015.safetensors",
                  "cc6c9a33692761eda655696e700c61e9a142379eaa1e7144500b703242a571e6",
                  7177587199ULL},
    SourceReceipt{"model-00013-of-00015.safetensors",
                  "b3906f36d6051a607de856067151e478d1aca89491520ccea4aa1e22ede070f8",
                  7177587199ULL},
    SourceReceipt{"model-00014-of-00015.safetensors",
                  "065635c844aa82af93e248b48ba06d05064933201471a1104203df1934862ae7",
                  7177587199ULL},
    SourceReceipt{"model-00015-of-00015.safetensors",
                  "a0c1ca59fbc23229daf718f9175270c4692a5f8df7ee3a3e1089789029f7e487",
                  3991721750ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "92285add16af371f09bb9cc7c7ee6c1f719062ba00ec8d281ee08444226e43bb", 15906465ULL},
    SourceReceipt{"processor_config.json",
                  "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed", 909ULL},
    SourceReceipt{"tokenizer.json",
                  "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d", 20217442ULL},
    SourceReceipt{"tokenizer_config.json",
                  "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc", 761ULL},
};
constexpr std::array kGlm53Dflash2Sources{
    SourceReceipt{"config.json", "c4aeac0101196a6e26705b34c45230bcd0c7c68ee2d2d1efdb242087f3712573",
                  1273ULL},
    SourceReceipt{"model.safetensors",
                  "b038e1d9d1e7833fa3880c2c0135ba9b673013f03da1b29fb831931584759dac",
                  2342169800ULL},
};

constexpr std::uint32_t kAnyOwners = std::numeric_limits<std::uint32_t>::max();

constexpr std::array kQwen3RankSources{
    SourceReceipt{"chat_template.jinja",
                  "6f682162495ec5b39fd9005c01b6aa2a74669379fe967039f1e2cbbe8752369d", 741},
    SourceReceipt{"config.json", "d479c427a9ca5295218063d4f9aca4f297ab4ac27487cca7af42c84643d51ef0",
                  727},
    SourceReceipt{"generation_config.json",
                  "81051cd3f6e77013827148d0b8a6ead93f8ac390d5ab805f849199f0af6a08db", 214},
    SourceReceipt{"model.safetensors",
                  "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b", 1191588280},
    SourceReceipt{"tokenizer.json",
                  "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", 11422654},
    SourceReceipt{"tokenizer_config.json",
                  "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0", 9706},
};
constexpr std::array kQwen3GuardSources{
    SourceReceipt{"config.json", "4674816bdf440c113a9ca87aedfa069b67f7cabbd89e71da7d4e4a68adce4af4",
                  727},
    SourceReceipt{"generation_config.json",
                  "5f0bc42aae9f779d06bf620ce685a02cb0cde802d0f27f05c7331aaf0e1fd2d7", 161},
    SourceReceipt{"model.safetensors",
                  "4f3ce47ebd968cddb67de08d8764f8ede7c410a7d1fb9e08145a4c7a2f2e5c0f", 1503300328},
    SourceReceipt{"tokenizer.json",
                  "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", 11422654},
    SourceReceipt{"tokenizer_config.json",
                  "934e187433b06c5d28519e0347dd293084cf28621f00a86ae7e24e42f8b53e81", 9601},
};

constexpr std::array kApprovals{
    // M4.1 H3b live retrieval quality on spark-b. See docs/model-support.md.
    Approval{.name = "colqwen2.5-v0.2",
             .label = "ColQwenMerged",
             .architecture = "colqwen2_5_text",
             .container = "safetensors",
             .sources = kColQwenMergedSources,
             .tensors = 436,
             .inventory = "bb3bc12902784dcac349fb32921cc844ec6dad81a12c90770792a87863f1bb9c",
             .spec = "359d43732b525dde2ed10cc629b62dcb5e5e43f8e3e6c9d0b0ba602cb41901f0",
             .max_context = 2048,
             .max_slots = 2,
             .performance = PerformanceStatus::kSlower},
    // M4.1 H3b live retrieval quality on spark-b. See docs/model-support.md.
    Approval{.name = "siglip-base-patch16-224",
             .label = "SiglipBase",
             .architecture = "siglip",
             .container = "safetensors",
             .sources = kSiglipBaseSources,
             .tensors = 406,
             .inventory = "d692c54090f01549001c63ae773d2164f616bad1b7d8392e27d94474a55d4edf",
             .spec = "a1f089465f3ffb70ca4bb40e394ecd79edcc2c353a5dc469ba0be0a462958991",
             .max_context = 64,
             .max_slots = 1,
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kSlower},
    // M4.1-H2 short pairs improved 5.72× (90.42 → 15.80 ms), 1.024–1.313× vs Transformers BF16.
    // H2b: all three upper bounds against vLLM were below parity (short, long C1 and C4).
    Approval{.name = "qwen3-reranker-0.6b",
             .label = "Qwen3Rank",
             .architecture = "qwen3",
             .container = "safetensors",
             .sources = kQwen3RankSources,
             .tensors = 310,
             .inventory = "9282acdfd9beecd7269d2c940e77d21672b66a2f909fee3996d53f3dd4ac93b3",
             .spec = "a5c37ae115b1abbbf9bfd5edc6bc8f7e67a64df8a8e7da2b5775870fc9cae084",
             .tied_output = true,
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kSlower},
    Approval{.name = "qwen3guard-gen-0.6b",
             .label = "Qwen3Guard",
             .architecture = "qwen3",
             .container = "safetensors",
             .sources = kQwen3GuardSources,
             .tensors = 311,
             .inventory = "3b956cfa3218191762fea3467217ace5edd012c02ef4cc2ae8372048f642b392",
             .spec = "970db2062fac02bbe605129fb17145c336b881bafa99dd48caa4431502bbe17c",
             .tied_output = false,
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kUnresolved},
    // Gemma 2 2B Q8_0 (Track1-Q8-Post81b12a79, track1-q8-qual3 on spark-b,
    // docs/experiments/m35-perf-audit/track1-q8-post81b12a79.md): D-142 qualified
    // (8/8 faster, 0 slower, 0 unresolved, greedy_ok=true, cache_n_violations=0)
    // vs llama.cpp v1.0.0 in 7 paired ABBA blocks (prefill_7936 1.3050x,
    // decode_7936 1.0474x, C1/C2/C4 dec 1.0965x/1.2476x/1.2914x, wall
    // 1.1109x/1.2328x/1.3002x).
    Approval{.name = "gemma-2-2b-it-q8_0",
             .label = "Gemma2",
             .architecture = "gemma2",
             .container = "gguf",
             .sources = kGemma2Sources,
             .tensors = 288,
             .inventory = "caaa925eb5f24c566ffec8972f598d6af75ffd787b3b5629e09c783727c0fdff",
             .spec = "5d9a04370e581d5bddc1eeda9b1c4eb6222372ec5bd0d3db723bafacc999c28f",
             .tied_output = true,
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Gemma 3 4B QAT Q4_0 (Track1-Post02aa821e t1-02aa821e-sparkb on spark-b @ 02aa821e,
    // docs/experiments/m35-perf-audit/track1-post02aa821e-rerun.md: 5/5 dual blocks vs llama.cpp
    // v1.0.0, greedy_ok=true, cache_n_violations=0, --equiv-bound 0.01: QUALIFIED, 8/8 faster —
    // prefill_8k 1.0423x [1.0325, 1.0521], decode_8k 7.1048x (un-cached ~1.42x), c1/c2/c4_decode
    // 1.8882x/1.3691x/1.0562x, c1/c2/c4_wall 1.8091x/1.3366x/1.1009x).
    Approval{.name = "gemma-3-4b-it-qat-q4_0",
             .label = "Gemma3",
             .architecture = "gemma3",
             .container = "gguf",
             .sources = kGemma3Sources,
             .tensors = 444,
             .inventory = "9da3bfa834bc1c447c06b4588f7b6f12c16c06b3f71437b0893abc8fa176880e",
             .spec = "0f0346b9626697e65fb5ec0ba2506b34af86eb8e0e52000a53ff1b03722741fb",
             .tied_output = true,
             .max_context = 131072,
             .max_slots = 4,
             .wide_context = 4096,
             .performance = PerformanceStatus::kQualified},
    // Gemma 2 27B-it BF16 safetensors (F9d + F9d-BF16-PREFILL + Track1-Rerun-Batch9,
    // docs/experiments/m35-perf-audit/track1-batch9-rerun.md): 4-slot contamination 0.0, D-142
    // qualified (8/8 faster, 0 slower, 0 unresolved, greedy_ok=true) vs vLLM v0.33.0 in 3 paired
    // ABBA blocks (prefill_7680 1.0429x, decode_7680 1.2430x, C1/C2/C4 dec
    // 1.2370x/1.0345x/1.0070x, wall 1.2322x/1.0206x/1.0073x); envelope C4 at 8,192 context.
    Approval{.name = "gemma-2-27b-it-bf16",
             .label = "Gemma2 27B BF16",
             .architecture = "gemma2",
             .container = "safetensors",
             .folds = kGemmaNormPlusOneFolds,
             .sources = kGemma227bBf16Sources,
             .fold_tensors = kGemma227bBf16FoldTensors,
             .tensors = 508,
             .inventory = "a3145e2a03f4390d1b31c775a6cf0a158860a1ea5cc156be8b9314977e0223c7",
             .spec = "f697b5ae0cba36c4ff932baf72e3ebc2bdb5f3ea41b6d063b2d509e10764aa8c",
             .tied_output = true,
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Gemma 3 27B-it BF16 safetensors (F9d + Track2-BF16 + Track2-Decode-Attn-LMHead,
    // docs/experiments/m35-perf-audit/track2-decode-attn-lmhead.md): short Q-gate PASS
    // (mean |dNLL| 0.02801 <= 0.035), 4-slot contamination 0.0, D-142 qualified (9/9 faster,
    // 0 slower, 0 unresolved, greedy_ok=true) vs vLLM v0.33.0 in 3 paired ABBA blocks (8K pf
    // 1.0261x, 8K dec 1.0413x, 1K C1 pf 1.0280x, C1/C2/C4 dec 1.0429x/1.0452x/1.0301x, wall
    // 1.0425x/1.0330x/1.0277x); envelope C4 at 16,384 context as measured.
    Approval{.name = "gemma-3-27b-it-bf16",
             .label = "Gemma3 27B BF16",
             .architecture = "gemma3",
             .container = "safetensors",
             .folds = kGemmaNormPlusOneFolds,
             .sources = kGemma327bBf16Sources,
             .fold_tensors = kGemma327bBf16FoldTensors,
             .tensors = 808,
             .inventory = "c668e8ab8d5f76e648ae49e54423151cffef620a446ac3199d68c4e6d2c915e3",
             .spec = "0c306d8b7f156b4cdc65cc1ba25478dfc652d31c8ad78c3ed5fb9b6f053f871b",
             .tied_output = true,
             .max_context = 16384,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 26B-A4B-it UD-Q4_K_M (D-142 ABBA n=3 vs llama.cpp v1.0.0, track1-greedy-unblocked
    // on spark, docs/experiments/m35-perf-audit/track1-greedy-unblocked-qualify.md):
    // D-142 qualified — 7/8 cells faster (prefill_8k 1.4874x, decode_8k 2.3064x,
    // C1/C2 1.6753x/1.5143x, wall 1.6546x/1.5274x/1.3013x), C4 decode parity (1.1906x
    // [0.9234, 1.5350]), 0 slower, cache_n_violations=0 (diagnostic greedy_ok=false per
    // D-085/D-142 owner 2026-11-26).
    Approval{.name = "gemma-4-26b-a4b-it-ud-q4_k_m",
             .label = "Gemma26",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma26Sources,
             .tensors = 658,
             .arrays = 60,
             .inventory = "cefd4cfe5a3b8e6d3c0facb34933a8124c49890761a56b905efd5208f627e5e6",
             .spec = "192b6aabb06a3aed27642931b9a34a446ec1ad131b4b5c4734584d36aadbcb05",
             .tied_output = true,
             .max_context = kGemma4Context,
             .max_slots = kGemma4Owners,
             .gates = kGemma4Experts,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 31B-it UD-Q4_K_XL (D-142 ABBA n=4 vs llama.cpp v1.0.0, track1-gguf-sweep-1
    // on spark, docs/experiments/m35-perf-audit/track1-remaining-gguf-sweep.md):
    // D-142 qualified — 8/8 cells faster (prefill_8k 1.2026x, decode_8k 5.5812x,
    // C1/C2/C4 2.2939x/2.2019x/1.8772x, wall 2.1432x/1.9347x/1.7231x), 0 slower,
    // cache_n_violations=0 (diagnostic greedy_ok=false on both llmp and llama.cpp
    // does not block per D-085/D-142 owner 2026-11-26).
    Approval{.name = "gemma-4-31b-it-ud-q4_k_xl",
             .label = "Gemma31",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma31Sources,
             .tensors = 833,
             .inventory = "9109e8abbf01494c81640a14167774200debe1533c39fed86708708289bf2c3b",
             .spec = "c0f37f67eb41ae311aa5ccbc700c4bd2a33921a7725ba6737a0e0873afd4705d",
             .tied_output = true,
             .max_context = kGemma4Context,
             .max_slots = kGemma4Owners,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 26B-A4B EXL3 (D2f-2e): quality against transformers BF16 in Gemma 4's own
    // turn inside the truth-spread bounds at both rates, speed against ExLlamaV3 v1.6.6
    // inside D-085 (decode 0.96-1.04x, prefill 1.18x at 2,048 tokens); envelope C4 at
    // 8,192 context as measured (beyond it the 128-row fallback chunk is an open speed
    // item, D2f-2d). D-142 interleaved ABBA vs ExLlamaV3 v1.6.6 (spark-b, track1-exl3-postcaac-7,
    // n=3, caac385e, docs/experiments/m35-perf-audit/track1-exl3-postcaac385e.md):
    // 2.54bpw 7/9 faster (8K pf 2.0829x, 8K dec 1.0378x, C1 1.1604x, walls 1.645-2.088x),
    // C2 0.9924x [0.9677, 1.0178] unresolved, C4 0.9696x [0.9604, 0.9789] slower, greedy_ok=false
    // (C2/C4);
    // 4.10bpw n=5 on 94e7f12d/6dc2dc93 (spark, track1-g4-exl3-sweep3,
    // docs/experiments/m35-perf-audit/track1-gemma4-exl3-muse-sweep.md): 8/9 faster
    // Track 2M/2O D-142 ABBA x 4 vs ExLlamaV3 v1.6.6 (spark-b, t1-g426-254-b5e452b3 @ b5e452b3,
    // --equiv-bound 0.01, docs/experiments/m35-perf-audit/track2mo-gemma4-26b-254-qualify.md):
    // 2.54 bpw QUALIFIED (9/9 faster, 0 slower: 8K pf 2.0271x, 8K dec 1.1334x, C1/C2/C4
    // 1.2450x/1.0301x/1.0268x, walls 1.6821-2.1248x, diagnostic greedy_ok=false at C4).
    Approval{.name = "gemma-4-26b-a4b-it-exl3-2.54bpw",
             .label = "Gemma26 EXL3 2.54",
             .architecture = "gemma4",
             .container = "exl3",
             .sources = kGemma26TrellisBpw254Sources,
             .tensors = 1576,
             .arrays = 360,
             .inventory = "be8e04386cd46c094244cf91bfb43c7f0e9aa573d6568d4909079b364e2dd6d4",
             .spec = "8f9893d6aab63b42bf728941a957439d35ae33e104c98362058a0e1b80dd4757",
             .tied_output = true,
             .max_context = kGemma426bTrellisContext,
             .max_slots = kGemma426bTrellisOwners,
             .gates = kGemma4Experts,
             .performance = PerformanceStatus::kQualified},
    // D-142 n=4 ABBA vs ExLlamaV3 v1.6.6 (spark, t1-g426-b5e452b3 @ b5e452b3,
    // docs/experiments/m35-perf-audit/track2lmo-muse-g426-410-qualify.md): QUALIFIED
    // (9/9 faster: 8k_c1_prefill 2.1013x, 8k_c1_decode 1.1070x, 1k_c1/c2/c4_decode
    // 1.1971x/1.0361x/1.0227x, walls 1.6827x..2.1837x).
    Approval{.name = "gemma-4-26b-a4b-it-exl3-4.10bpw",
             .label = "Gemma26 EXL3 4.10",
             .architecture = "gemma4",
             .container = "exl3",
             .sources = kGemma26TrellisBpw410Sources,
             .tensors = 1576,
             .arrays = 360,
             .inventory = "978dfac426cac0649194208fe0e0e630fb2605c9b220a441f018aad7a0e82e69",
             .spec = "8f9893d6aab63b42bf728941a957439d35ae33e104c98362058a0e1b80dd4757",
             .tied_output = true,
             .max_context = kGemma426bTrellisContext,
             .max_slots = kGemma426bTrellisOwners,
             .gates = kGemma4Experts,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 26B-A4B NVFP4 (G4-NV-26B / G4-NV-26B-PF2, docs/experiments/m35-g4nv26/README.md;
    // D-142 qualify: docs/experiments/m35-perf-audit/track2-d256-f32q-unify.md):
    // quality against transformers BF16 sdpa and vLLM v0.33.0 on 5,115 turn rows inside the
    // pre-registered truth-spread bounds at n512/n8/n1; 4-slot contamination 0.0 max_abs_nll_diff;
    // D-142 ABBA vs vLLM v0.33.0 (spark-b, track2-d256-f32q-qual2, dual 5/5 blocks, greedy_ok=true,
    // cache_n_violations=0) QUALIFIED: prefill_8k 1.1246x [1.1210, 1.1283], decode_8k 1.2523x
    // [1.2515, 1.2532], c1_decode 1.2695x [1.2662, 1.2728], c2_decode 1.0570x [1.0349, 1.0796],
    // c4_decode 1.0048x [1.0015, 1.0082], 0 slower wall cells; envelope C4 at 8,192 context.
    Approval{.name = "gemma-4-26b-a4b-nvfp4",
             .label = "Gemma26 NVFP4",
             .architecture = "gemma4",
             .container = "safetensors",
             .sources = kGemma26Nvfp4Sources,
             .relayouts = kGemma26Nvfp4Relayouts,
             .tensors = 807,
             .arrays = 120,
             .inventory = "a302bb8a737c6665d65f19956ffd9fa020fbb1e99ead39017ac4c6fb23f8e908",
             .spec = "0c2fb57a62df6a91abbf870922061fa0e17dc4228c92d775f2bfdd97e7a31d05",
             .tied_output = true,
             .max_context = kGemma426bNvfp4Context,
             .max_slots = kGemma426bNvfp4Owners,
             .gates = kGemma4Experts,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 31B EXL3 (G4-31): quality against transformers BF16 in Gemma 4's own turn inside
    // the truth-spread bounds at 4.00, 3.00 and 2.00 bpw (mul1; the 4.00 control's one
    // fresh-row n512 PPL miss is diagnosed as one document's FA2 prefill one-off, not a native
    // defect); D-142 interleaved ABBA vs ExLlamaV3 v1.6.6 (spark, exl3-opt2-abba3, n=3,
    // greedy_ok=true, docs/experiments/m35-perf-audit/track2-exl3-decode-speed.md):
    // D-142 near-qualify sweep on main 6dc2dc93 (spark-b, track1-near-qualify-3,
    // docs/experiments/m35-perf-audit/track1-near-qualify-sweep.md, greedy_ok=true):
    // 4.00bpw (n=7): QUALIFIED (9/9 faster, 0 slower; 8K pf 2.4720x [2.3767, 2.5711],
    //   8K dec 1.0073x [1.0014, 1.0133], C1/C2/C4 1.0290x/1.0361x/1.0133x, walls 1.0854-1.6934x);
    // 3.00bpw (n=6 completed blocks before 7200s wall timeout): QUALIFIED (9/9 faster, 0 slower;
    //   8K pf 2.5045x [2.3556, 2.6629], 8K dec 1.1624x [1.1591, 1.1657],
    //   C1/C2/C4 1.1990x/1.1502x/1.0096x [1.0009, 1.0183], walls 1.0929-1.8635x);
    // 2.00bpw n=5 on 94e7f12d/6dc2dc93 (spark, track1-g4-exl3-sweep3,
    // docs/experiments/m35-perf-audit/track1-gemma4-exl3-muse-sweep.md, greedy_ok=true):
    // 8/9 faster (8K pf 2.7194x, C1/C2/C4 1.0352x/1.0803x/1.0938x, walls 1.1782-1.9565x),
    // 8k_c1_decode 0.9871x [0.9817, 0.9925] slower; envelope C4 at 8,192 context as measured.
    Approval{.name = "gemma-4-31b-it-exl3-4.00bpw",
             .label = "Gemma31 EXL3 4.00",
             .architecture = "gemma4",
             .container = "exl3",
             .sources = kGemma31TrellisBpw400Sources,
             .tensors = 2066,
             .inventory = "3edf3e61b651dec04b0a91691d1b5631f00f61a2b14745e1f7eae9d4af1e60ab",
             .spec = "6891a366e218659224c95b5604746610f86ffaa0a14eb3558d6d26ae0330df83",
             .tied_output = true,
             .max_context = kGemma431TrellisContext,
             .max_slots = kGemma431TrellisOwners,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "gemma-4-31b-it-exl3-3.00bpw",
             .label = "Gemma31 EXL3 3.00",
             .architecture = "gemma4",
             .container = "exl3",
             .sources = kGemma31TrellisBpw300Sources,
             .tensors = 2066,
             .inventory = "7c456e4a7d993da9d5e6cf8113aef0acad4bc168db1901e64e7346e9b2b48cb6",
             .spec = "6891a366e218659224c95b5604746610f86ffaa0a14eb3558d6d26ae0330df83",
             .tied_output = true,
             .max_context = kGemma431TrellisContext,
             .max_slots = kGemma431TrellisOwners,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 31B EXL3 2.00bpw (Track 2M D-142 interleaved ABBA vs ExLlamaV3 v1.6.6,
    // spark-b, t1-g4-exl3-a4004083-r2 @ a4004083, n=4, greedy_ok=true, --equiv-bound 0.01,
    // docs/experiments/m35-perf-audit/track2m-gemma4-exl3-qualify.md): QUALIFIED (9/9 faster,
    // 0 slower: 8k_c1_prefill 2.6130x, 8k_c1_decode 1.0304x, 1k_c1/c2/c4 decode
    // 1.0392x/1.0969x/1.1237x, walls 1.1705-1.9319x).
    Approval{.name = "gemma-4-31b-it-exl3-2.00bpw",
             .label = "Gemma31 EXL3 2.00",
             .architecture = "gemma4",
             .container = "exl3",
             .sources = kGemma31TrellisBpw200Sources,
             .tensors = 2066,
             .inventory = "057f59109d14ae99b4e47ef0ff205c065eb78cf7ee60613ea968de13f684f11e",
             .spec = "6891a366e218659224c95b5604746610f86ffaa0a14eb3558d6d26ae0330df83",
             .tied_output = true,
             .max_context = kGemma431TrellisContext,
             .max_slots = kGemma431TrellisOwners,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 31B NVFP4 (G4-31B-NVFP4, docs/experiments/m35-g4-31b-nvfp4/README.md;
    // D-142 qualify: docs/experiments/m35-perf-audit/track2-d256-f32q-unify.md):
    // quality against transformers BF16 sdpa and vLLM v0.33.0 on 5,115 turn rows inside the
    // pre-registered truth-spread bounds at n512/n8/n1; 4-slot contamination 0.0 max_abs_nll_diff;
    // D-142 ABBA vs vLLM v0.33.0 (spark-b, track2-d256-f32q-31b-qual, swap 3/3 blocks,
    // greedy_ok=true, cache_n_violations=0): 3/5 faster (prefill_8k 1.2700x, c1_decode 1.0342x,
    // c2_decode 1.1319x), 0 slower, 2/5 unresolved (decode_8k 1.0199x [0.9983, 1.0419], c4_decode
    // 1.0004x [0.9903, 1.0106]; c4_wall_tok_s 0.9928x [0.9815, 1.0042] unresolved); post-706879cb
    // D-142 dual ABBA vs vLLM v0.33.0 (spark, t1-gemma4-nvfp4-4e22ce8a @ 4e22ce8a,
    // Track 2H Float16Vec256PdlKernel, n=4, --equiv-bound 0.01, greedy_ok=true,
    // cache_n_violations=0, docs/experiments/m35-perf-audit/track2h-gemma4-nvfp4-qualify.md):
    // QUALIFIED (8/8 faster, 0 slower: prefill_8k 1.3189x, decode_8k 1.0406x, c1_decode
    // 1.0462x, c2_decode 1.0461x, c4_decode 1.0204x, c1/c2/c4 wall 1.0445x/1.0338x/1.0142x);
    // envelope C4 at 8,192 context as measured.
    Approval{.name = "gemma-4-31b-it-nvfp4",
             .label = "Gemma31 NVFP4",
             .architecture = "gemma4",
             .container = "safetensors",
             .sources = kGemma31Nvfp4Sources,
             .relayouts = kGemma31Nvfp4Relayouts,
             .tensors = 1192,
             .inventory = "59d47ccd1243f05472bf6d98c763878e9ac45b93f5baa066c86d21742d2d7e75",
             .spec = "c9e97caa32cd0b28fe254b5a092cd361c787ec9e4baa5a75316b5bcd2d02c373",
             .tied_output = true,
             .max_context = kGemma431bNvfp4Context,
             .max_slots = kGemma431bNvfp4Owners,
             .performance = PerformanceStatus::kQualified},
    // Qwen3.8-27B EXL3 (REGATE-2): quality against transformers BF16 sdpa
    // (Qwen/Qwen3.8-27B@37561816) on a pre-registered 20-document corpus (20,460 rows) inside the
    // truth-spread bounds with the truth's eager-vs-sdpa spread added, at 512-, 64- and 1-row
    // chunks (docs/experiments/m35-regate2); D-142 interleaved ABBA vs ExLlamaV3 v1.6.6:
    // 4.0 bpw QUALIFIED (spark-b, t2a-qwen38-exl3-abba @ 70084ce6, n=4, greedy_ok=true,
    // --equiv-bound 0.01, docs/experiments/m35-perf-audit/track2a-qwen38-exl3-q16-qualify.md:
    // 7/9 faster 1.0160-1.1908x, 8k_c1_decode 0.9989x parity, 1k_c4_decode 0.9971x parity,
    // 0 slower); 3.0 bpw QUALIFIED (spark-b, t1-exl30-937a0e15 @ 937a0e15, Track 2I coalesced
    // GDN q16_0 SMEM staging, n=4, greedy_ok=true, --equiv-bound 0.01,
    // docs/experiments/m35-perf-audit/track2ij-qwen38-fp8-exl30-qualify.md: 8/9 faster
    // 1.1228-1.1962x, 1k_c4_decode 0.9958x [0.9901, 1.0015] parity, 0 slower); envelope
    // C4 at 8,192 context.
    Approval{.name = "qwen3.8-27b-exl3-4.0bpw",
             .label = "Qwen3.8 27B EXL3 4.0",
             .architecture = "qwen3_5",
             .container = "exl3",
             .folds = kQwen38DenseTrellisFolds,
             .sources = kQwen38DenseTrellisBpw400Sources,
             .tensors = 2054,
             .inventory = "25925d4566f029c689e2a5041fa00f7d7be99bcf6fbdbbeaee6962fe971f9f1f",
             .spec = "24c44bd6ac7ec19b998096d2e3048cb95a25bb86047fa4432a22b4d930da13be",
             .max_context = kQwen38DenseTrellisContext,
             .max_slots = kQwen38DenseTrellisOwners,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "qwen3.8-27b-exl3-3.0bpw",
             .label = "Qwen3.8 27B EXL3 3.0",
             .architecture = "qwen3_5",
             .container = "exl3",
             .folds = kQwen38DenseTrellisFolds,
             .sources = kQwen38DenseTrellisBpw300Sources,
             .tensors = 2054,
             .inventory = "f47f105c004abcfefb3dafb91b90781550d39d17fc6829e4147fb3bb6c4c5a6a",
             .spec = "24c44bd6ac7ec19b998096d2e3048cb95a25bb86047fa4432a22b4d930da13be",
             .max_context = kQwen38DenseTrellisContext,
             .max_slots = kQwen38DenseTrellisOwners,
             .performance = PerformanceStatus::kQualified},
    // Qwen3.8-27B FP8 (NV4-REGATE + FP8-PREFILL): quality against transformers BF16 sdpa
    // (Qwen/Qwen3.8-27B@37561816) and vLLM v0.33.0 on a pre-registered 20-document corpus
    // (20,460 rows) inside the multi-geometry truth-spread bounds at 64- to 1,024-row chunks
    // (docs/experiments/m35-nv4regate); D-142 dual ABBA vs vLLM v0.33.0 (spark-b,
    // t1-fp8-exl30-937a0e15 @ 937a0e15, Track 2I coalesced GDN q16_0 + Track 2J FP8 prefill,
    // n=4, --equiv-bound 0.01, greedy_ok=true, cache_n_violations=0,
    // docs/experiments/m35-perf-audit/track2ij-qwen38-fp8-exl30-qualify.md): QUALIFIED (8/8
    // faster, 0 slower: prefill_8k 1.0060x, decode_8k 1.0696x, c1/c2/c4 decode
    // 1.0706x/1.0277x/1.0196x, c1/c2/c4 wall 1.0695x/1.0230x/1.0114x); envelope C4 at 8,192
    // context as measured.
    Approval{.name = "qwen3.8-27b-fp8",
             .label = "Qwen3.8 27B FP8",
             .architecture = "qwen3_5",
             .container = "safetensors",
             .folds = kQwen38DenseTrellisFolds,
             .sources = kQwen38DenseFp8Sources,
             .tensors = 1251,
             .inventory = "31654b0ddfba0e00f4f421184031e41842d6d8bfbf1bfb77fd1a42733542119a",
             .spec = "6421e643ab480a5914e9fa8d89948235c0a02ce382744ad9df39655abb1ad310",
             .max_context = kQwen38DenseFp8Context,
             .max_slots = kQwen38DenseFp8Owners,
             .performance = PerformanceStatus::kQualified},
    // Qwen3.8-27B NVFP4 (NV4-REGATE + Q27-NV4-BF16): quality against transformers BF16 sdpa
    // (Qwen/Qwen3.8-27B@37561816) and vLLM v0.33.0 on the pre-registered 20-document corpus
    // (20,460 rows, docs/experiments/m35-nv4regate) and against vLLM v0.33.0 on short (1,023
    // targets) and depth (9,215 targets, docs/experiments/m35-q27-nv4-bf16); speed against vLLM
    // v0.33.0 passes every D-085 cell (8K prefill 3,078.40 tok/s / 0.965x, C1/C2/C4
    // 0.976x/0.969x/0.920x, greedy_ok: true); post-706879cb D-142 swap ABBA vs vLLM v0.33.0
    // (spark-b, track1-nvfp4-fp8-sweep, n=4, prebuilt 6dc2dc93, --equiv-bound 0.01,
    // greedy_ok=true, cache_n_violations=0): NOT_QUALIFIED (prefill_8k 1.0951x faster;
    // decode_8k 0.9929x, c1_decode 0.9926x, c2_decode 0.9870x unresolved; c4_decode 0.9526x
    // Post-67c38871 (Tracks 2BZ + 2CL + 2CT) D-142 swap ABBA vs vLLM v0.33.0
    // (spark-b, 67c38871-q38nv-abba4, n=4, --equiv-bound 0.01, greedy_ok=true,
    // cache_n_violations=0, docs/experiments/m35-perf-audit/qwen38-27b-nvfp4-abba-qualify.md):
    // QUALIFIED (6 faster, 2 parity, 0 slower, 0 unresolved:
    // prefill_8k 1.1527x [1.0914, 1.2176], decode_8k 1.0095x [1.0067, 1.0122],
    // c1 1.0098x [1.0048, 1.0148], c2 1.0285x [1.0259, 1.0311], c4 1.0103x [0.9995, 1.0211],
    // walls 1.0055x/1.0190x/1.0019x); envelope C4 at 8,192 context as measured.
    Approval{.name = "qwen3.8-27b-nvfp4",
             .label = "Qwen3.8 27B NVFP4",
             .architecture = "qwen3_5",
             .container = "safetensors",
             .folds = kQwenNativeFolds,
             .sources = kQwen38DenseNvfp4Sources,
             .fold_tensors = kQwen38DenseNvfp4FoldTensors,
             .relayouts = kQwen38DenseNvfp4Relayouts,
             .tensors = 1445,
             .inventory = "05d68fefb374ce9041fd9fbad6b707fea355923f252584038e7b0a51f00105de",
             .spec = "79798be96ce47552b73f2b1e685de9d9d2e63f63e01a8648444be0a540b98105",
             .max_context = kQwen38DenseNvfp4Context,
             .max_slots = kQwen38DenseNvfp4Owners,
             .performance = PerformanceStatus::kQualified},
    // Qwen3.8-27B MLX 4-bit (F12-MLX-SPEED, docs/experiments/m35-f12-mlx/README.md):
    // 8/8 Q-gate PASS against TensorFold cb2ebf05 and BF16 truth (0 hard mismatches
    // vs TensorFold on short & depth, closer to truth on mean |dNLL| than TensorFold);
    // 4-slot contamination 0.0; 4/4 D-085 speed PASS (0.910x-0.946x TensorFold,
    // greedy_ok=true at C1/C2/C4 across 3 rounds; slower under D-142); envelope 40,960
    // context, 4 slots. D-142 interleaved ABBA vs TensorFold
    // (llmp-tensorfold:cb2ebf0-m35-reference, spark, 22187d14-q27b-mlx-abba4-r4
    // @ 22187d14, n=4 dual, --equiv-bound 0.01, greedy_ok=true,
    // cache_n_violations=0, docs/experiments/m35-perf-audit/qwen38-27b-mlx-abba-qualify.md):
    // QUALIFIED (8/8 faster: prefill_8k 1.0095x
    // [1.0046, 1.0144] 1447.04 vs 1433.44, decode_8k 1.0200x 14.42 vs 14.14,
    // c1 1.0207x 14.81 vs 14.51, c2 1.0183x 28.28 vs 27.78, c4 1.0540x 54.48
    // vs 51.69, walls 1.0206x/1.0217x/1.0535x).
    Approval{.name = "qwen3.8-27b-mlx",
             .label = "Qwen3.8 27B MLX",
             .architecture = "qwen3_5",
             .container = "mlx",
             .folds = kQwen38DenseMlxFolds,
             .sources = kQwen38DenseMlxSources,
             .fold_tensors = kQwen38DenseMlxFoldTensors,
             .tensors = 1847,
             .inventory = "8b19517f36959cf4fca34777436fd4cd6a3ee1e45b642a4627173d08427e9f73",
             .spec = "213c3bb89f0f21e349de3504315db1f6090d06eb0053b5746f5df31e16aa0fa1",
             .max_context = 40960,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 31B EXL3 2.50 bpw mul1 and 3.00 bpw mcg: the first two gates' misses (1-3 of
    // 5,115 hard rows against the truth-spread bounds) stand on their corpora; on the
    // 20-document large-corpus re-gate (20,460 rows, the truth's eager-against-sdpa spread added
    // to the PPL and hard-row bounds, written before any dump) every statistic of every chunk is
    // inside; D-142 interleaved ABBA vs ExLlamaV3 v1.6.6 (spark, exl3-opt2-abba3, n=3,
    // greedy_ok=true, docs/experiments/m35-perf-audit/track2-exl3-decode-speed.md):
    // 2.50bpw QUALIFIED (9/9 faster, 0 slower: 8K pf 2.7784x, 8K dec 1.0826x, C1/C2/C4
    // 1.1214x/1.1192x/1.0315x, walls 1.1753x-1.9808x); 3.00bpw-mcg QUALIFIED (Track 2M
    // spark-b, t1-g4-exl3-a4004083-r2 @ a4004083, n=4, greedy_ok=true, --equiv-bound 0.01,
    // docs/experiments/m35-perf-audit/track2m-gemma4-exl3-qualify.md: 9/9 faster, 0 slower:
    // 8K pf 2.6454x, 8K dec 1.0182x, C1/C2/C4 1.0282x/1.0111x/1.0183x, walls 1.0868-1.8470x);
    // envelope as the other rates.
    Approval{.name = "gemma-4-31b-it-exl3-2.50bpw",
             .label = "Gemma31 EXL3 2.50",
             .architecture = "gemma4",
             .container = "exl3",
             .sources = kGemma31TrellisBpw250Sources,
             .tensors = 2066,
             .inventory = "8b429b52f32367db8a32be0b493a17ed7783fdda51f1203e4d7408ec6624fb7e",
             .spec = "6891a366e218659224c95b5604746610f86ffaa0a14eb3558d6d26ae0330df83",
             .tied_output = true,
             .max_context = kGemma431TrellisContext,
             .max_slots = kGemma431TrellisOwners,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "gemma-4-31b-it-exl3-3.00bpw-mcg",
             .label = "Gemma31 EXL3 3.00 mcg",
             .architecture = "gemma4",
             .container = "exl3",
             .sources = kGemma31TrellisMcgBpw300Sources,
             .tensors = 2066,
             .inventory = "e3729516259e303af01362d19791ef6f53d1c9b01e7db9d315e56db7a0c719b9",
             .spec = "6891a366e218659224c95b5604746610f86ffaa0a14eb3558d6d26ae0330df83",
             .tied_output = true,
             .max_context = kGemma431TrellisContext,
             .max_slots = kGemma431TrellisOwners,
             .performance = PerformanceStatus::kQualified},
    // Llama 4 Scout UD-Q4_K_XL (F7a): quality against llama.cpp v0.6.0 on the same file
    // inside bounds from its own spread (ten comparisons on the earlier artifact; the short
    // five re-run on this artifact 9f2cbb61, APPR 2026-11-20, README section 6), speed better
    // than llama.cpp (8K prefill +66-70%, decode +15-17% on this artifact; 32K +27%/+11%,
    // C1-C12 +4% to -3% on the earlier one). The C4 greedy parting is a tie-break, not a
    // quality failure (rows identical, contamination dNLL 0; orchestrator, 2026-11-20).
    // Envelope: 32K context is measured on speed only, quality to about 10K tokens (the
    // depth set); twelve owners (C1-C12).
    Approval{.name = "llama-4-scout-17b-16e-instruct-ud-q4_k_xl",
             .label = "Llama 4 Scout GGUF",
             .architecture = "llama4",
             .container = "gguf",
             .sources = kLlama4ScoutUdQ4kxlSources,
             .tensors = 628,
             .arrays = 144,
             .inventory = "0a7d891670796937bbeeb6567d5ba14b3e6a90ac39bf299e176d594818575349",
             .spec = "41086b2532accf19474d5e90db04397d41491a90703d453d0a694155f4d89a93",
             .max_context = 32768,
             .max_slots = 12,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 E4B (F16e): each format re-passed its gate on X3's GGML patch 0017
    // (runtime afc46088…, job x3f-regate3, docs/experiments/m35-x3-pdl-verify).
    // Envelope: C4 at 8K. Inventories and spec: gemma4_small_models_test.cc.
    // The spec gained side.per_layer's media_token (0, the component's prior
    // fallback, slice P4b): the same execution, re-pinned (e739c170…).
    // Gemma 4 E4B Q8_0 (Track2-Small-GGUF-C1, track2-q8c1-qual,
    // docs/experiments/m35-perf-audit/track2-small-gguf-c1-qualify.md): D-142 qualified
    // (8/8 faster, 0 slower, 0 unresolved, greedy_ok=true, cache_n_violations=0) vs
    // llama.cpp v1.0.0 in 5 paired ABBA blocks (prefill_8k 1.0313x, decode_8k 1.0345x,
    // C1/C2/C4 dec 1.0392x/1.0961x/1.1564x, wall 1.0580x/1.1224x/1.2071x).
    Approval{.name = "gemma-4-e4b-it-q8_0",
             .label = "Gemma4 E4B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma4E4bQ8Sources,
             .tensors = 666,
             .inventory = "20e6fa4ddf0c34b4487dc66746f93d437102b39f0877835dc7bd2278dcfe709c",
             .spec = "e739c170c33afb31773ec3ea1012d26a834bb523c1c029fdf7ec1314712ac60f",
             .tied_output = true,
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .gates = kGemma4PerLayer,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "gemma-4-e4b-it-q4_k_m",
             .label = "Gemma4 E4B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma4E4bQ4kmSources,
             .tensors = 666,
             .inventory = "1d971cc86253e16f6eb1fe6a70c087a0e818508e6d47dc3305d5fe67ae48f6e9",
             .spec = "e739c170c33afb31773ec3ea1012d26a834bb523c1c029fdf7ec1314712ac60f",
             .tied_output = true,
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .gates = kGemma4PerLayer,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "gemma-4-e4b-it-bf16",
             .label = "Gemma4 E4B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma4E4bBf16Sources,
             .tensors = 666,
             .inventory = "6cee29d8e4c751584244598ecfe99509006da0ad34ddbc166dc0c79fa703a35d",
             .spec = "e739c170c33afb31773ec3ea1012d26a834bb523c1c029fdf7ec1314712ac60f",
             .tied_output = true,
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .gates = kGemma4PerLayer,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "gemma-4-e4b-it-qat-ud-q4_k_xl",
             .label = "Gemma4 E4B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma4E4bQatQ4kxlSources,
             .tensors = 666,
             .inventory = "dd589c105cbb7cb5f6459209b8829d0a8421cc75e6bedff1cfee67f05b479ae4",
             .spec = "e739c170c33afb31773ec3ea1012d26a834bb523c1c029fdf7ec1314712ac60f",
             .tied_output = true,
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .gates = kGemma4PerLayer,
             .performance = PerformanceStatus::kQualified},
    // qat UD-Q2_K_XL (F16e-rest): its TQ2_0 per-layer table pages through the
    // decode library's native rows (docs/experiments/m35-f16-gemma4-e4b, section 8).
    Approval{.name = "gemma-4-e4b-it-qat-ud-q2_k_xl",
             .label = "Gemma4 E4B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma4E4bQatQ2kxlSources,
             .tensors = 666,
             .inventory = "17db63fea6961f88143497dde531688eb6048ecfdbc9ee1977b9c099e7cd0272",
             .spec = "e739c170c33afb31773ec3ea1012d26a834bb523c1c029fdf7ec1314712ac60f",
             .tied_output = true,
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .gates = kGemma4PerLayer,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "gemma-4-e4b-it-qat-q4_0",
             .label = "Gemma4 E4B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma4E4bQatQ40Sources,
             .tensors = 666,
             .inventory = "682fcb2c77d22d940ea9fa0df4bb220d924107d2ab3b2a9923e09a48c5dd31c5",
             .spec = "e739c170c33afb31773ec3ea1012d26a834bb523c1c029fdf7ec1314712ac60f",
             .tied_output = true,
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .gates = kGemma4PerLayer,
             .performance = PerformanceStatus::kQualified},
    // E2B Q8_0 (F16f-a): quality against transformers BF16 in its turn (F16f-q),
    // envelope C4 at 8K as E4B's. Spec and inventory: gemma4_small_models_test.cc.
    Approval{.name = "gemma-4-e2b-it-q8_0",
             .label = "Gemma4 E2B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma4E2bQ8Sources,
             .tensors = 541,
             .inventory = "f105ffcdec1c32f1f5c80751677e0899947e7fbeb374ee0cd6fd1eebb383e834",
             .spec = "1082872883a9c704fe972ba3067041ebdb911dce56c3b190b662ad5e591d128b",
             .tied_output = true,
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .gates = kGemma4PerLayer,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 12B-it GGUF Q8_0 and Q4_K_M (G4-12, docs/experiments/m35-g4-12/README.md):
    // quality against llama.cpp v0.9.0 (cd959bae) on short (1,023 targets) and depth
    // (9,215 targets) inside the pre-registered 5-geometry self-variance bounds; 4-slot
    // contamination 0.0 solo-vs-batched NLL drift; Q4_K_M speed against llama-server v0.9.0
    // passes every cell (8K prefill 0.989x warm, 8K decode 1.81x-2.74x, C1/C2/C4
    // 1.850x/1.581x/0.993x, wall 1.077x at C4); envelope C4 at 8,192 context as measured.
    // Q8_0 D-142 ABBA n=3 vs llama.cpp v1.0.0 (spark, track1-greedy-unblocked,
    // docs/experiments/m35-perf-audit/track1-greedy-unblocked-qualify.md):
    // D-142 qualified — 7/8 cells faster (prefill_8k 1.3075x, decode_8k 1.8058x,
    // C1/C2 1.2959x/1.8050x, wall 1.2937x/1.6986x/1.2065x), C4 decode parity (1.1278x
    // [0.9963, 1.2767]), 0 slower, cache_n_violations=0 (diagnostic greedy_ok=false per
    // D-085/D-142 owner 2026-11-26).
    Approval{.name = "gemma-4-12b-it-q8_0",
             .label = "Gemma4 12B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma412bQ8Sources,
             .tensors = 667,
             .inventory = "b56c928c3a1708998e0feca2c0e5bad021375ba757be3b96c3dc4cd2ed1abd95",
             .spec = "2905d2e538605499ca7e1bb7740fa1eb2c10f10df5294d34cd109e7b6eb6d402",
             .tied_output = true,
             .max_context = kGemma412bContext,
             .max_slots = kGemma412bOwners,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 12B Q4_K_M (Track2G t2g-g4-12b-q4km-abba on spark @ 12e77532,
    // docs/experiments/m35-perf-audit/track2g-gemma4-12b-q4km-qualify.md: n=4 dual ABBA vs
    // llama.cpp v1.0.0, cache_n_violations=0, diagnostic greedy_ok=false, --equiv-bound 0.01:
    // QUALIFIED — 8/8 faster: prefill_8k 1.1130x, decode_8k 2.9121x, c1/c2/c4_decode
    // 1.7029x/1.9884x/1.4259x, c1/c2/c4_wall 1.6627x/1.7978x/1.4061x).
    Approval{.name = "gemma-4-12b-it-q4_k_m",
             .label = "Gemma4 12B",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma412bQ4kmSources,
             .tensors = 667,
             .inventory = "e29c5c3e083211d745ce6ce630f69e0d6c2a7f314a32a9d6b57592434d2b1356",
             .spec = "2905d2e538605499ca7e1bb7740fa1eb2c10f10df5294d34cd109e7b6eb6d402",
             .tied_output = true,
             .max_context = kGemma412bContext,
             .max_slots = kGemma412bOwners,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 n=5 full 8-cell interleaved ABBA vs llama.cpp b13043 (--spec-type draft-mtp)
    // @ 98cc8ae2 (m310-98cc8ae2-spark): QUALIFIED (5/5 blocks, 8/8 faster, 0 failing:
    // prefill_8k 1.778x, decode_8k 1.067x, c1/c2/c4_decode 1.680x/1.564x/1.138x,
    // c1/c2/c4_wall_tok_s 1.712x/1.601x/1.270x; resolves M3.7 kUnresolved).
    Approval{.name = "mtp-gemma-4-26b-a4b-it",
             .label = "Gemma26 assistant",
             .architecture = "gemma4-assistant",
             .drafter = true,
             .container = "gguf",
             .sources = kGemma26AssistantSources,
             .tensors = 49,
             .inventory = "5a7a022877abf6adef7fa034e9aad391966b02449586764f0155c0674d5e433d",
             .spec = "68ff238bdd53a407398c6ce4a4a924545348afed0da25f835c9deee27c0ef045",
             .max_context = 262144,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "gemma-4-26b-a4b-it-ud-q4_k_m",
             .performance = PerformanceStatus::kQualified},
    // M3.7 D-142 n=3 full 8-cell interleaved ABBA vs llama.cpp v1.0.0 (--spec-type draft-mtp
    // --spec-draft-n-max 3) @ b55b3c84 (w40d-mtp-gemma4-abba3b on spark-b,
    // docs/experiments/m37-roofline/mtp-gemma4-abba-qualify.md): QUALIFIED (7/8 faster,
    // 1/8 parity, 0 failing, greedy_ok=true, cache_n_violations=0: prefill_8k 1.3887x
    // [1.3720, 1.4056] faster, decode_8k 1.0950x [1.0881, 1.1019] faster, c1/c2/c4_decode
    // 1.0236x [1sLB 1.0021x parity]/1.2975x/1.1251x, c1/c2/c4_wall_tok_s
    // 1.1773x/1.4005x/1.3496x).
    Approval{.name = "mtp-gemma-4-31b-it",
             .label = "Gemma31 assistant",
             .architecture = "gemma4-assistant",
             .drafter = true,
             .container = "gguf",
             .sources = kGemma31AssistantSources,
             .tensors = 49,
             .inventory = "a87c724f9a0afb06f38abb486981111b7693d6c598ad876067fe9f12b3abef64",
             .spec = "95baca720b7d34edfab6fba8ee275aa2e64f94652748ed15819fdbee4bcdd591",
             .max_context = 262144,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "gemma-4-31b-it-ud-q4_k_xl",
             .performance = PerformanceStatus::kQualified},
    // Qwen2.5 0.5B Instruct (Track1-Qwen25-Small-Sweep, track1-qwen-small-qual-6
    // on spark-b, docs/experiments/m35-perf-audit/track1-qwen25-small-sweep.md):
    // D-142 n=5 ABBA, greedy_ok=true, cache_n_violations=0.
    // - fp16 vs llama.cpp v1.0.0: prior sweep 0.7336x prefill_7936; post Track2-Small-Prefill
    //   (track1-qkg-abba on spark-b, n=9 ABBA,
    //   docs/experiments/m35-perf-audit/track1-kimi-glm-q8-qualify.md): D-142 qualified
    //   (8/8 faster, 0 slower, 0 unresolved, greedy_ok=true, cache_n_violations=0;
    //   prefill_7936 1.0595x [1.0345, 1.0851], decode_7936 2.8294x, C1/C2/C4 dec
    //   1.9334x/1.5232x/1.2040x, wall 1.8548x/1.4711x/1.1795x).
    // - exl3-4.0bpw vs ExLlamaV3 v1.6.6: NOT_QUALIFIED (3/9 faster: 8k_c1_decode
    //   1.0836x, 1k_c1_decode 1.1178x, 1k_c1_wall 1.0650x; 8k_c1_prefill 0.6053x,
    //   1k_c2/c4 decode 0.5206x/0.4238x slower).
    // - exl3-4.5bpw vs ExLlamaV3 v1.6.6: NOT_QUALIFIED (3/9 faster: 8k_c1_decode
    //   1.1209x, 1k_c1_decode 1.1301x, 1k_c1_wall 1.0798x; 8k_c1_prefill 0.6106x,
    //   1k_c2/c4 decode 0.5727x/0.4222x slower).
    Approval{.name = "qwen2.5-0.5b-instruct-fp16",
             .label = "Qwen2.5 FP16",
             .architecture = "qwen2",
             .container = "gguf",
             .sources = kQwen2Fp16Sources,
             .tensors = 291,
             .inventory = "f80c4d5b2a974a164fe890b3695da3d94cf6f3526266df12ac67799bc0d90ac2",
             .spec = "d673370e16b0b37fe06a16305abcf032842a8d792afa6b9e30f77e10027f5403",
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // M3.7 W6 D-142 n=3 interleaved ABBA vs ExLlamaV3 v1.6.6 @ 5d7df2d1 (--equiv-bound 0.01,
    // greedy_ok=true, docs/experiments/m37-roofline/qwen25-05b-exl3-abba-qualify.md):
    // QUALIFIED (7 faster, 1 parity, 1 non-blocking unresolved wall cross-check 1k_c4_wall
    // 0.9743x [0.9257, 1.0254], 0 failing: 8k_c1_prefill 1.0848x, 8k_c1_decode 1.1223x,
    // 1k_c1/c2/c4_decode 1.3037x/1.1162x/1.0262x [1sLB 0.9933x parity]).
    Approval{.name = "qwen2.5-0.5b-instruct-exl3-4.0bpw",
             .label = "Qwen2.5 EXL3 4.0",
             .architecture = "qwen2",
             .container = "exl3",
             .sources = kQwen2Trellis40Sources,
             .tensors = 798,
             .inventory = "fac1aa40c2bd7e690872017f3cc02712f886fd411f726f601312d9201fffad3c",
             .spec = "7d52f0cb668ef4a6e29ddad3d11c8cb482ee98e8646e095d9906a3397a941477",
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Qwen2.5-0.5B-Instruct EXL3 4.5 bpw (Track2AG-Qwen25-05B-EXL3-45-Qualify,
    // t1-q25-exl3-c36d65ef @ c36d65ef on spark,
    // docs/experiments/m35-perf-audit/track2ag-qwen25-05b-exl3-45-qualify.md):
    // D-142 n=4 interleaved ABBA vs ExLlamaV3 v1.6.6 (--equiv-bound 0.01,
    // greedy_ok=true): QUALIFIED (8 faster, 1 parity, 0 slower: 8k_c1_prefill
    // 1.0422x, 8k_c1_decode 1.1615x, 8k_c1_wall 1.1220x, 1k_c1_decode 1.2967x,
    // 1k_c1_wall 1.2242x, 1k_c2_decode 1.1047x, 1k_c2_wall 1.1139x,
    // 1k_c4_decode 1.0057x [0.9925, 1.0192] 1-sided LB 0.9959x parity,
    // 1k_c4_wall 1.0354x).
    Approval{.name = "qwen2.5-0.5b-instruct-exl3-4.5bpw",
             .label = "Qwen2.5 EXL3 4.5",
             .architecture = "qwen2",
             .container = "exl3",
             .sources = kQwen2Trellis45Sources,
             .tensors = 798,
             .inventory = "5d60dbe367c9e8dd7b5803bc69bf2d64cec762e4b65db795306e44cf0e46e426",
             .spec = "7d52f0cb668ef4a6e29ddad3d11c8cb482ee98e8646e095d9906a3397a941477",
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Llama 3.2 1B Q8_0 (Track1-Q8-Post81b12a79, track1-q8-qual3 on spark-b,
    // docs/experiments/m35-perf-audit/track1-q8-post81b12a79.md): D-142 qualified
    // (8/8 faster, 0 slower, 0 unresolved, greedy_ok=true, cache_n_violations=0)
    // vs llama.cpp v1.0.0 in 5 paired ABBA blocks (prefill_8k 1.0896x,
    // decode_8k 2.1105x, C1/C2/C4 dec 2.3847x/1.4094x/1.2091x, wall
    // 2.2230x/1.3590x/1.1731x).
    Approval{.name = "llama-3.2-1b-instruct-q8_0",
             .label = "Llama 3.2 1B Q8_0",
             .architecture = "llama",
             .container = "gguf",
             .sources = kLlama32Q8Sources,
             .tensors = 147,
             .inventory = "772f985544f2ab057c5fa4aa2dfa471469d9fc5cd3596ca20521843b34f99344",
             .spec = "cbf7950a9a03027877b4ff8fe5d60d0abb2ada79a3dd397b710a5b405ebc6357",
             .tied_output = true,
             .max_context = 131072,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Llama 3.2 1B Q4_K_M (Track2-Small-Prefill, track2-sprefill-abba1 on spark-b,
    // docs/experiments/m35-perf-audit/track2-small-prefill-qualify.md): D-142 qualified
    // (5/5 required cells faster, 0 slower, greedy_ok=true, cache_n_violations=0) vs
    // llama.cpp v1.0.0 in 5 paired ABBA blocks (prefill_8k 1.0609x [1.0288, 1.0941],
    // decode_8k 2.4492x, C1/C2/C4 dec 2.1428x/1.5087x/1.1312x, wall 1.9885x/1.4231x/1.0999x).
    Approval{.name = "llama-3.2-1b-instruct-q4_k_m",
             .label = "Llama 3.2 1B Q4_K_M",
             .architecture = "llama",
             .container = "gguf",
             .sources = kLlama32Q4kmSources,
             .tensors = 147,
             .inventory = "cc4c942c3533a7560bc05826a844376e434c72c8cfa355821cf2d376d746806b",
             .spec = "cbf7950a9a03027877b4ff8fe5d60d0abb2ada79a3dd397b710a5b405ebc6357",
             .tied_output = true,
             .max_context = 131072,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Phi-3.5-mini (F9a + Track2-Small-GGUF-C1, track2-q8c1-qual,
    // docs/experiments/m35-perf-audit/track2-small-gguf-c1-qualify.md): LongRoPE,
    // fused QKV and gate-up. D-142 qualified (8/8 faster, 0 slower, 0 unresolved,
    // greedy_ok=true, cache_n_violations=0) vs llama.cpp v1.0.0 in 5 paired ABBA
    // blocks (prefill_8k 1.3697x, decode_8k 1.0662x, C1/C2/C4 dec
    // 1.0741x/1.0971x/1.0900x, wall 1.0575x/1.0617x/1.0405x). Its envelope the
    // Q-gate's (10,240-id depth; the runtime's 131,072 is not exercised).
    Approval{.name = "phi35-mini-instruct-q8_0",
             .label = "Phi 3.5 mini Q8_0",
             .architecture = "phi3",
             .container = "gguf",
             .sources = kPhi35Q8Sources,
             .tensors = 197,
             .inventory = "98badb237725bfa360716ca4d6d0247cce1868a23dc6bed5b57351df2b8a96e3",
             .spec = "b20a0e3abfe1651c1af9d205d92454e956d97fcece4af045152ef44a09de3a7c",
             .tied_output = false,
             .max_context = 10240,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Command-R 7B (F9a + Track1-Small-Near-Qualify, track1-small-near-qual1 on spark @ d947a6cf,
    // docs/experiments/m35-perf-audit/track1-small-near-qualify.md): the GGUF's 8,192 context is
    // the ceiling. D-142 qualified (8/8 faster, 0 slower, 0 unresolved) vs llama.cpp v1.0.0 in 9
    // paired ABBA blocks (prefill_7936 1.3509x, decode_7936 1.0372x [1.0308, 1.0437], C1/C2/C4
    // dec 1.0428x/1.0399x/1.0534x, wall 1.0536x/1.0532x/1.0733x, greedy_ok=true,
    // cache_n_violations=0).
    Approval{.name = "command-r7b-12-2024-q8_0",
             .label = "Command-R 7B Q8_0",
             .architecture = "cohere2",
             .container = "gguf",
             .sources = kCommandR7bQ8Sources,
             .tensors = 258,
             .inventory = "5a50cf4a895ea134f53a067b55efd43f26aaa4a61828a131ccba465fe52a0d8b",
             .spec = "7faaff35fd61118ab8c3d6fd88be8d63cef3515b84374e34f876b6b72e6db240",
             .tied_output = true,
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Llama 3.3 70B AWQ, GPTQ and compressed-tensors (F11): quality against
    // vLLM and an FP32 truth of the same weights passed (F11, F11-2a: short and
    // 10,240-id depth). AWQ is D-142 performance-qualified vs vLLM v0.33.0
    // (8/8 faster, 1.0052x-1.0428x, n=4 interleaved ABBA affine-wave-abba1,
    // docs/experiments/m35-perf-audit/track2-affine-wave-qualify.md). GPTQ and
    // compressed-tensors (act-order Layout::kPermutedSplit) are D-142
    // performance-qualified vs vLLM 0.1.dev20073 (per RE-072) in n=4 interleaved
    // swap ABBA post-Track 2AY (cb8f45b3-abba-gptq and cb8f45b3-abba-llama70b,
    // 8/8 faster: GPTQ 1.0083x-1.1997x, W4A16 1.0062x-1.2024x, greedy_ok=true;
    // docs/experiments/m35-perf-audit/track2ay-llama70b-gptq-qualify.md and
    // track2ay-llama70b-w4a16-qualify.md). Their envelope the gates': the depth
    // prompt's context, four owners.
    Approval{.name = "llama-3.3-70b-instruct-awq",
             .label = "Llama 3.3 70B AWQ",
             .architecture = "llama",
             .container = "safetensors",
             .sources = kLlama33AwqSources,
             .tensors = 1843,
             .inventory = "07dedc984c9540c0d9b61af4ae5054eed4353f7ff964f532bbff759f1514d777",
             .spec = "97f4793d7a528829093c251255d2ed65b1ef1ff6b56fba074720530cc1b1e262",
             .max_context = 10240,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "llama-3.3-70b-instruct-gptq",
             .label = "Llama 3.3 70B GPTQ",
             .architecture = "llama",
             .container = "safetensors",
             .sources = kLlama33GptqSources,
             .tensors = 2403,
             .inventory = "364477a29a0a2116ec7bd1b1d096b5c13e17535052d117a73c429a7016a55788",
             .spec = "37a8cdf7b94ae6c50050c4a1479d0b3a7fb515dc6aa375ad1bd6754a79b41b6d",
             .max_context = 10240,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "llama-3.3-70b-instruct-w4a16",
             .label = "Llama 3.3 70B W4A16",
             .architecture = "llama",
             .container = "safetensors",
             .sources = kLlama33CtSources,
             .tensors = 2403,
             .inventory = "006743cf60ae1d9cb6a01cb44ed5164402b92d47600a3e8d74d287a02fadf4c3",
             .spec = "37a8cdf7b94ae6c50050c4a1479d0b3a7fb515dc6aa375ad1bd6754a79b41b6d",
             .max_context = 10240,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Qwen3.8-27B Q4_K_M, the dense hybrid (F1): its envelope the Q-gate's
    // (docs/experiments/m35-qwen38-27b/README.md): twelve owners, the
    // trained context.
    Approval{.name = "qwen3.8-27b-q4_k_m",
             .label = "Qwen3.8 27B GGUF",
             .architecture = "qwen35",
             .container = "gguf",
             .sources = kQwen38DenseGgufSources,
             .tensors = 851,
             .inventory = "62941a122dcbb457747931e82deb9b19108148d3d8592d827ad9f077ed37e7e8",
             .spec = "d4e40a07b426a5cfda5c812adcb8a3f960cd4500110186c72699f0e83bafaf19",
             .max_context = 262144,
             .max_slots = 12,
             .performance = PerformanceStatus::kQualified},
    // Qwen3.5-4B NVFP4 GGUF (F17 + Q35-C9 + Q35-DQ + Q35-SPEED,
    // docs/experiments/m35-f17-qwen35/README.md, m35-q35dq/README.md):
    // closer to BF16 truth than llama.cpp on every metric (short & depth);
    // 4-slot contamination 0.0 diff; all 5 D-085 speed cells PASS vs
    // llama-server (8K prefill 1.160x, 8K decode 0.973x, C1 1.065x,
    // C2 1.105x, C4 1.133x; greedy_ok=true at C1/C2/C4 across 3 rounds).
    // Qwen3.5 4B NVFP4 GGUF (Track2-NVFP4-8K-Qualify, track2-nvfp4-abba6 on spark-b,
    // docs/experiments/m35-perf-audit/track2-qwen35-4b-nvfp4-qualify.md; prior
    // track2-small-prefill-qualify.md 0.9712x prefill_8k / 0.9946x decode_8k):
    // D-142 n=9 ABBA vs llama.cpp v1.0.0 (greedy_ok=true, cache_n_violations=0):
    // QUALIFIED (8/8 faster, D-130 W4A16 BF16 activations vs llama.cpp W4A4):
    // prefill_8k 1.0241x [1.0202, 1.0279], decode_8k 1.0216x [1.0046, 1.0390],
    // C1/C2/C4 dec 1.0527x/1.0593x/1.0929x, wall 1.0492x/1.0525x/1.0816x.
    Approval{.name = "qwen3.5-4b-nvfp4-gguf",
             .label = "Qwen3.5 4B NVFP4 GGUF",
             .architecture = "qwen35",
             .container = "gguf",
             .folds = kQwen354bNvfp4GgufFolds,
             .sources = kQwen354bNvfp4GgufSources,
             .fold_tensors = kQwen354bNvfp4GgufFoldTensors,
             .tensors = 426,
             .inventory = "63ce59456678dc15a778d844b81670cc12a6845f29da7e973a5e42e29a04f439",
             .spec = "5e42f65156693af4ed21da417295cb5ff842c485ed8a2eec75dd631fff5042bc",
             .max_context = 10240,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Its MTP drafter (P2a, `llmp import --component mtp --target`): one NextN
    // block, composed with the approved target above.
    Approval{.name = "mtp-qwen3.8-27b-q4_0",
             .label = "Qwen3.8 27B MTP",
             .architecture = "qwen35-mtp",
             .drafter = true,
             .container = "gguf",
             .sources = kQwen38DenseMtpSources,
             .tensors = 17,
             .inventory = "1cb5852a3bb9ccc3c62bcd86506b91b37b9e4c85929c0797951ec3949c22e541",
             .spec = "58339e74c11f6c7e7a1adb9dd100e42dd7746c017a8323155fa49451f8ce093e",
             .max_context = 262144,
             .max_slots = 12,
             .policy = ApprovedPolicy::kNone,
             .target = "qwen3.8-27b-q4_k_m",
             .mapping = &spec::mappings::Qwen35MtpMapping,
             .performance = PerformanceStatus::kQualified},
    // Its DFlash2 drafter (P2b, `llmp import --component dflash2 --target`):
    // five conv-wrapped blocks over the target's injected features and a
    // candidate selector, composed with the approved target above; the
    // envelope its gates measured (docs/experiments/m35-qwen38-27b-dflash2,
    // prereg-long*.json): draft quality against llama.cpp passes at 32K-192K,
    // and at 262,144 against its F32-K/V, non-flash-attention truth (v4);
    // greedy equality at twelve owners. D-142 ABBA n=4 vs llama.cpp v1.0.0
    // (spark 56f9b8ef-dflash2-abba4-r2, greedy_ok=true, cache_n_violations=0,
    // --equiv-bound 0.01, docs/experiments/m35-perf-audit/dflash2-qwen38-27b-abba-qualify.md):
    // 6/6 faster (c1 1.0118x [1.0055, 1.0181] / wall
    // 1.0816x, c2 1.2220x / wall 1.2601x, c4 1.4881x / wall 1.4196x).
    Approval{.name = "dflash2-qwen3.8-27b-q4_0",
             .label = "Qwen3.8 27B DFlash2",
             .architecture = "dflash2",
             .drafter = true,
             .container = "gguf",
             .sources = kQwen38DenseDflash2Sources,
             .tensors = 81,
             .inventory = "1deec45fdacdfb1957d815130e277be9ef740d538cedca8f091bb3943cf87a63",
             .spec = "050f09b768c27b6bd8d5ff5fb75a89ee4fbd2f1b9c447c16ee56d97cf8253d89",
             .max_context = 262144,
             .max_slots = 12,
             .policy = ApprovedPolicy::kNone,
             .target = "qwen3.8-27b-q4_k_m",
             .mapping = &spec::mappings::Dflash2GgufMapping,
             .performance = PerformanceStatus::kQualified},
    // Bonsai-27B Q1_0 and Ternary-Bonsai-27B PQ2_0 (F9b + F9b-SPEED +
    // F9b-C1-SPEED + Track1 post-4cfcd6aa, docs/experiments/m35-f9b/README.md,
    // docs/experiments/m35-f9b-speed/README.md,
    // docs/experiments/m35-perf-audit/track1-bonsai-post4cfcd6aa.md, and
    // docs/experiments/m35-perf-audit/track2-bonsai-q1-decode-qualify.md): 10/10
    // Q-gate each against PrismML llama.cpp (prism-b12128-d7b2896, short and
    // 10,240-id depth), 4-slot contamination 0.0 diff, envelope C4 at 10,240
    // context. Q1_0 D-142 ABBA n=4 (track2-q1-abba4, greedy_ok=true,
    // cache_n_violations=0): 8/8 faster (8K_pf 1.0685x, 8K_dec 1.0339x,
    // C1 1.0519x/1.0516x, C2 1.0345x/1.0578x, C4 1.1668x/1.1532x). PQ2_0 D-142
    // ABBA n=3 (3774e76d): 8K_pf 1.0173x, C2 1.0382x faster, 8K_decode/C1
    // slower (0.9495x/0.9431x).
    Approval{.name = "bonsai-27b-q1_0",
             .label = "Bonsai 27B Q1_0",
             .architecture = "qwen35",
             .container = "gguf",
             .sources = kBonsaiQ1Sources,
             .tensors = 851,
             .inventory = "c136fb8f9a1a433834eca5055c64d1b629dcd5b22682c6bf49b72e7fd79bc80f",
             .spec = "d4e40a07b426a5cfda5c812adcb8a3f960cd4500110186c72699f0e83bafaf19",
             .max_context = 10240,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Ternary Bonsai 27B PQ2_0 (Track2C+2A t2-pq2-70084ce6-n5 on spark-b @ 70084ce6,
    // docs/experiments/m35-perf-audit/track2c-pq2-q16-qualify.md: n=5 dual ABBA vs PrismML
    // llama.cpp, greedy_ok=true, cache_n_violations=0, --equiv-bound 0.01: QUALIFIED —
    // prefill_8k 1.1108x, decode_8k 1.0424x, c1/c4_decode 1.0249x/1.0997x, c4_wall 1.0674x
    // faster; c2_decode 1.0287x, c1/c2_wall 1.0070x/1.0059x parity; 0 slower).
    Approval{.name = "ternary-bonsai-27b-pq2_0",
             .label = "Ternary Bonsai 27B PQ2_0",
             .architecture = "qwen35",
             .container = "gguf",
             .sources = kTernaryBonsaiPq2Sources,
             .tensors = 851,
             .inventory = "9a4d2cbb6ff668b5ff93f88e6df169210da98399bdf85c410f4b3fbc89cc7302",
             .spec = "d4e40a07b426a5cfda5c812adcb8a3f960cd4500110186c72699f0e83bafaf19",
             .max_context = 10240,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Ornith 1.5 35B-A3B Q4_K_M, the routed-expert hybrid (F2): the trained
    // context and twelve owners. The Q-gate's pre-registered greedy rule held at
    // C1-C8 but failed at C12 (request 6, step 33, solo margin 0.871 against
    // 0.783, deterministic; same-prompt and slot-order contamination checks
    // clean); the orchestrator accepted it as batch-shape numerics (2026-11-04),
    // docs/experiments/m35-ornith-35b/README.md.
    Approval{.name = "ornith-1.5-35b-a3b-q4_k_m",
             .label = "Ornith 1.5 35B-A3B GGUF",
             .architecture = "qwen35moe",
             .container = "gguf",
             .sources = kOrnithGgufSources,
             .tensors = 733,
             .inventory = "9b59b3dec6d40ca223fc82b76bfd50ef9136fd296b293be00131fc7732c7f0f2",
             .spec = "7e5854ba54a9dacce88113df6c156151b05cfa4863bc8f3315b110932e4c49c6",
             .max_context = 262144,
             .max_slots = 12,
             .performance = PerformanceStatus::kQualified},
    // gpt-oss-120b MXFP4 (F4, docs/experiments/m35-gpt-oss-120b/README.md):
    // the trained context and twelve owners (D-102: no count cap from a
    // speed cell). Failed cells accepted by the orchestrator, 2026-11-04: C12
    // decode -11.5% (median of five; run-to-run spread ~8%, earlier rounds
    // -4.2% and -5.7%) and the C12 greedy rule (README section 6).
    // D-142 n=4 swap ABBA vs llama.cpp v1.0.0 (track1-gptoss-abba-2 on spark,
    // --ignore-eos, --ref-context 36864,
    // docs/experiments/m35-perf-audit/track1-remaining-gguf-sweep.md):
    // QUALIFIED (8/8 faster, greedy_ok=true, cache_n_violations=0; prefill_8k 1.9316x,
    // decode_8k 1.0562x, C1/C2/C4 1.0543x/1.1168x/1.1088x, wall 1.0969x/1.1508x/1.1537x).
    Approval{.name = "gpt-oss-120b-mxfp4",
             .label = "gpt-oss 120B GGUF",
             .architecture = "gpt-oss",
             .container = "gguf",
             .sources = kGptOss120bGgufSources,
             .tensors = 687,
             .inventory = "4955ff3fcceef564c7f1c0418240c2d3f59175277bfffbbed50bccb0e6ee4012",
             .spec = "67fa053cb264bbdabf2a73c4bab2b5a97855106f757ca716d19bd631667f4a78",
             .max_context = 131072,
             .max_slots = 12,
             .performance = PerformanceStatus::kQualified},
    // gpt-oss-120b EXL3 4.02 bpw (GO-EXL3 + GO-EXL3-SPEED,
    // docs/experiments/m35-go-exl3/README.md and m35-go-exl3-speed/README.md):
    // quality against ExLlamaV3 v1.6.6 (llmp-exl3-reference:20261103@31246ea7c9a8)
    // passes all 9 comparisons (native-c512/c8/c1 vs exl3-c512 governing and
    // exl3-c0/c8, 4,092 targets) under pre-registered bounds.json; Track 2O D-142 ABBA x 4
    // Track 2S D-142 ABBA x 4 (spark, t1-gptoss-exl3-89225654-2 @ 89225654, greedy_ok: true,
    // --equiv-bound 0.01, docs/experiments/m35-perf-audit/track2s-gptoss-exl3-qualify.md):
    // QUALIFIED (9/9 faster, 0 slower: 8k_c1_prefill 1.5427x, 8k_c1_decode 1.0651x,
    // 1k_c1/c2/c4_decode 1.0830x/1.0686x/1.0536x [1.0406, 1.0669], walls 1.2948-1.3569x);
    // envelope C4 at 8,192 context as measured.
    Approval{.name = "gpt-oss-120b-exl3",
             .label = "gpt-oss 120B EXL3",
             .architecture = "gpt-oss",
             .container = "exl3",
             .sources = kGptOss120bTrellisSources,
             .tensors = 1014,
             .arrays = 432,
             .inventory = "c6863ef331da2162e9efcb85da8ffb573dd8255826dfbf19a0e19c2533728a13",
             .spec = "25226cab410b645910bc6b7632dc9f4dadc213bdbe2d528ab8064e62fc749f21",
             .max_context = kGptOss120bTrellisContext,
             .max_slots = kGptOss120bTrellisOwners,
             .mapping = &spec::mappings::GptOssMapping,
             .performance = PerformanceStatus::kQualified},
    // MiMo-V2.6-Flash-RL EXL3 2.27 bpw (MIMO-EXL3 + MIMO-EXL3-SPEED,
    // docs/experiments/m35-mimo-exl3/README.md and m35-mimo-exl3-speed/README.md):
    // quality against ExLlamaV3 v1.6.6 (llmp-exl3-reference:20261103@31246ea7c9a8)
    // passes all 15 comparisons (short 9/9 and depth 6/6: native-c512/c8/c1 vs
    // exl3-c512 governing and exl3-c0/c8) under pre-registered bounds-short.json
    // and bounds-depth.json, and 4-slot contamination is clean (greedy_ok: true);
    // Track 2O D-142 ABBA x 4 (spark-b, t1-moe-exl3-c6502f19-2 @ c6502f19, greedy_ok: true,
    // --equiv-bound 0.01, docs/experiments/m35-perf-audit/track2o-mimo-exl3-qualify.md):
    // QUALIFIED (9/9 faster, 0 slower: 8k_c1_prefill 1.2004x, 8k_c1_decode 1.0456x,
    // 1k_c1/c2/c4 decode 1.0504x/1.0595x/1.0226x, walls 1.1083-1.1473x);
    // envelope C4 at 8,192 context as measured.
    Approval{.name = "mimo-v2.6-flash-rl-exl3",
             .label = "MiMo-V2.6-Flash-RL EXL3",
             .architecture = "mimo2",
             .container = "exl3",
             .sources = kMimoV26FlashRlTrellisSources,
             .tensors = 1579,
             .arrays = 564,
             .inventory = "9248c2c3a06b27855f6ed5acc06abebfcd7e27f9f3f62d4fa65e1f53bd3edf81",
             .spec = "e83a84fbb87c5dcee85caec4126198c8b8b44a2c72fff8be0e7389d5aa24d78f",
             .max_context = kMimoV26FlashRlTrellisContext,
             .max_slots = kMimoV26FlashRlTrellisOwners,
             .mapping = &spec::mappings::Mimo2Mapping,
             .performance = PerformanceStatus::kQualified},
    // Nemotron 3 Super 120B-A12B NVFP4 (F11-Nemotron + F11-NEMOTRON-SPEED + APPR-F11-NEMOTRON,
    // docs/experiments/m35-f11-nemotron/README.md): quality against vLLM v0.33.0
    // (b512/b1024/b2048) passes short 3/3 and depth 2/3 (b512 PPL -1.4027% lower/better than
    // vLLM; mean |dNLL| and hard mismatches strictly below vLLM self-spread on all 6/6 pairs),
    // 4-slot contamination clean (greedy_ok: true C1/C2/C4), and every D-085 speed cell passes
    // (8K prefill 1.011x, 8K decode 1.038x, 1K C1/C2/C4 decode 1.052x/0.969x/0.934x, wall
    // 1.038x/0.952x/0.949x, peak 75.26 GiB vs 108.60 GiB); envelope C4 at 8,192 context.
    // Post-d26015f3 (27d32518 FP8 N=16 + d26015f3 Mamba-2 q16_0 ssm_state) D-142 swap ABBA vs
    // vLLM v0.33.0 (m37-nem-super-qual2 / m37-nem-super-qual2-r @ d26015f3, n=3,
    // --equiv-bound 0.01, greedy_ok=true, cache_n_violations=0,
    // docs/experiments/m37-roofline/nemotron-nvfp4-requal.md): QUALIFIED (6 faster, 2 parity,
    // 0 failing: prefill_8k 1.0689x, decode_8k 1.0977x, c1 1.1025x, c2 1.0704x,
    // c4_decode 1.0399x [1.0167, 1.0636] 1sLB 1.0241x, walls 1.0867x/1.0460x/1.0319x).
    Approval{.name = "nemotron-3-super-120b-a12b-nvfp4",
             .label = "Nemotron 3 Super 120B NVFP4",
             .architecture = "nemotron_h",
             .container = "safetensors",
             .folds = kNemotronHFolds,
             .sources = kNemotron3SuperNvfp4Sources,
             .fold_tensors = kNemotronHFoldTensors,
             .relayouts = kNemotronHRelayouts,
             .tensors = 904,
             .inventory = "c9a64dcbd4cef5ac755b3e0c1e2521053778e9fbaedc8e331583f900cee60e37",
             .spec = "cb2096a5923b4116df7f87ed2a19492dd1b3e4296f04ef2e7bd7b1465813117a",
             .max_context = kNemotron3SuperNvfp4Context,
             .max_slots = kNemotron3SuperNvfp4Owners,
             .mapping = &spec::mappings::NemotronHMapping,
             .performance = PerformanceStatus::kQualified},
    // Nemotron 3.5 Bolt 74B-A9B-24GB (NB-Bolt-74B + NB-Bolt-74B-SPEED + APPR-NB-BOLT,
    // docs/experiments/m35-nb-bolt/README.md): quality against vLLM v0.33.0
    // (b512/b1024/b2048) passes 6/6 short & depth, 4-slot contamination clean
    // (greedy_ok: true C1/C2/C4), and 8/8 D-085 speed cells pass (8K prefill 0.929x,
    // 8K decode 1.132x, 1K C1/C2/C4 decode 1.137x/1.082x/0.945x, wall 1.073x/1.006x/0.911x,
    // peak 24.73 GiB vs 107.05 GiB); envelope C4 at 8,192 context.
    // Post-992159a7 (Tracks 2BX + 2BY + 2BZ + 2CM + 2CV) D-142 swap ABBA vs vLLM v0.33.0
    // (spark-b, 992159a7-bolt74b-abba5, n=5, --equiv-bound 0.01, greedy_ok=true,
    // cache_n_violations=0, docs/experiments/m35-perf-audit/nemotron-bolt-74b-abba-qualify.md):
    // QUALIFIED (prefill_8k 1.0900x [1.0799, 1.1002],
    // decode_8k 1.2023x [1.1702, 1.2353], c1 1.1948x [1.1840, 1.2057],
    // c2 1.1314x [1.1084, 1.1548], c4 1.0057x [0.9854, 1.0263] LB 0.9901x parity,
    // walls 1.1206x/1.0596x/1.0031x); envelope C4 at 8,192 context.
    Approval{.name = "nemotron-3.5-bolt-74b-a9b-24gb",
             .label = "Nemotron 3.5 Bolt 74B-A9B",
             .architecture = "nemotron_h",
             .container = "safetensors",
             .folds = kNemotronHFolds,
             .sources = kNemotron35Bolt74bSources,
             .fold_tensors = kNemotronHFoldTensors,
             .tensors = 923,
             .arrays = 80,
             .inventory = "b718c68190be032ebed5247a7ec869f5b423215ca1fb6b77fee2233ca91904ec",
             .spec = "0a59654faed33707adfce2a369e329d049439bd8f09fa4dcdf4d9784edf392c5",
             .max_context = kNemotron35Bolt74bContext,
             .max_slots = kNemotron35Bolt74bOwners,
             .mapping = &spec::mappings::NemotronHMapping,
             .performance = PerformanceStatus::kQualified},
    // Nemotron 3.5 Lightning 30B-A3B NVFP4 (NB-Lightning + NB-Lightning-SPEED +
    // NB-Lightning-Truth, docs/experiments/m35-nb-lightning/README.md): independent PyTorch/HF
    // BF16-dequant truth (NemotronHForCausalLM, truth_ppl 13.9365) resolves the matched-KV
    // vLLM discrepancy: native beats vLLM v0.33.0 (--kv-cache-dtype bfloat16, b512/b1024/b2048)
    // on every metric (PPL 13.7724, -1.1777% vs +1.4953%..+2.4200%; mean |dNLL| 0.28829 vs
    // 0.32960..0.34602; hard 75 vs 99..112; max |dNLL| 3.2399 vs 7.0191..7.1497 at pos=21;
    // top1 0.8729 vs 0.8397..0.8475; 5/5 bounds-short-truth.json PASS), 4-slot contamination
    // clean (greedy_ok: true C1/C2/C4), and 5/5 D-085 speed cells pass (8K prefill 0.913x,
    // 8K decode 1.013x, 1K C1/C2/C4 decode 1.051x/0.961x/0.928x, peak 20.51 GiB vs 107.09 GiB);
    // envelope C4 at 8,192 context.
    // Post-5d7df2d1 M3.7 W6 D-142 n=3 dual ABBA vs vLLM v0.33.0 (--equiv-bound 0.01,
    // greedy_ok=true, cache_n_violations=0,
    // docs/experiments/m37-roofline/nemotron-nvfp4-requal.md):
    // QUALIFIED (7 faster, 1 parity, 0 failing: prefill_8k 1.0670x, decode_8k 1.1148x,
    // c1/c2/c4_decode 1.1277x/1.0424x/1.0282x, c1/c2/c4_wall_tok_s 1.0733x/1.0124x [1sLB 0.9933x
    // parity]/1.0186x).
    Approval{.name = "nemotron-3.5-lightning-30b-a3b-nvfp4",
             .label = "Nemotron 3.5 Lightning 30B-A3B NVFP4",
             .architecture = "nemotron_h",
             .container = "safetensors",
             .folds = kNemotronHFolds,
             .sources = kNemotron35Lightning30bSources,
             .fold_tensors = kNemotron35Lightning30bFoldTensors,
             .relayouts = kNemotron35Lightning30bRelayouts,
             .tensors = 633,
             .arrays = 92,
             .inventory = "1cf75e6972f1816f27a2602aa36497458a5e36fcd1ecc59fe37431ac018cd5de",
             .spec = "25034825ef253f06ecc9852eedba7d3396a986888e5eb902d97c63d4fdf98fa5",
             .max_context = kNemotron35Lightning30bContext,
             .max_slots = kNemotron35Lightning30bOwners,
             .mapping = &spec::mappings::NemotronHMapping,
             .performance = PerformanceStatus::kQualified},
    // Nemotron-Labs Cascade-3 30B-A3B BF16 (Pre-M4 Stream A3,
    // docs/experiments/prem4-nemotron-a3/README.md):
    // nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672, artifact
    // 882f1e1e1faf6d53dbeeefc953e2d515b8986f9427567e168dd1262142b86a8b.
    // D-151 quality gate vs independent HF BF16 truth (NemotronHForCausalLM,
    // A3 binary, near_tie=0.5): short (1,023) ppl 12.3501 (+1.136% vs truth
    // 12.2114), mean|dNLL| 0.11310, top1 0.9306, hard 13, near 58; depth (9,215)
    // ppl 16.0028 (-0.113% vs truth 16.0209), mean|dNLL| 0.11665 (vLLM b1024
    // 0.12383), top1 0.9330 (vLLM 0.9290), hard 78 (vLLM 92), near 539 (vLLM 562).
    // D-142 interleaved ABBA vs vLLM 0.35.0rc1 (spark, prem4-a3-abba-final,
    // n=3 swap, --equiv-bound 0.01, greedy_ok=true, cache_n_violations=0):
    // QUALIFIED (8/8 faster: prefill_8k 1.2150x [1.1789, 1.2522], decode_8k
    // 1.8662x, c1/c2/c4_decode 1.8293x/1.1856x/1.0689x, c1/c2/c4_wall_tok_s
    // 1.6180x/1.1109x/1.0516x).
    Approval{.name = "nemotron-labs-cascade-3-30b-a3b",
             .label = "Nemotron-Labs Cascade-3 30B-A3B BF16",
             .architecture = "nemotron_h",
             .container = "safetensors",
             .folds = kNemotronHFolds,
             .sources = kCascade330bBf16Sources,
             .fold_tensors = kCascade330bFoldTensors,
             .tensors = 401,
             .arrays = 46,
             .inventory = "ce4a7adf74f2ec4f7ac6a151accd27a9898bfd1bbad8489fb74705ecf7de204a",
             .spec = "9cc7ae0e60f4fd6c718b71359f79cede8c039e36fa4db6c49ddc2cbfad68ab76",
             .max_context = kCascade330bContext,
             .max_slots = kCascade330bOwners,
             .mapping = &spec::mappings::NemotronHMapping,
             .performance = PerformanceStatus::kQualified},
    // NVIDIA-Nemotron-3-Nano-30B-A3B BF16 (Pre-M4 Stream A4,
    // docs/experiments/prem4-nemotron-a4/README.md):
    // nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c317, artifact
    // e7c1a3f10bf948dee589139a042c6ecb4059175c499a0448b7e2f54f076e01c5.
    // D-151 quality gate vs independent HF BF16 truth (NemotronHForCausalLM,
    // near_tie=0.5): short (1,023) ppl 16.0259 (+0.150% vs truth 16.0018),
    // mean|dNLL| 0.08423 (vLLM b1024 0.08997), top1 0.9482, hard 3 (vLLM 6),
    // near 50; depth (9,215) ppl 20.0723 (-0.177% vs truth 20.1079), mean|dNLL|
    // 0.07188 (vLLM 0.08034), top1 0.9564, hard 8 (vLLM 16), near 394.
    // D-142 interleaved ABBA vs vLLM 0.35.0rc1 (spark, a4-abba-b8,
    // unique_prompts=true, n=5 swap, --equiv-bound 0.01, greedy_ok=true,
    // cache_n_violations=0): QUALIFIED (prefill_8k 1.2194x [1.2092, 1.2296]
    // faster, decode_8k 1.1573x [1.1228, 1.1929] faster, c1_decode 1.3160x
    // [1.1203, 1.5457] faster, c2_decode 1.0363x [0.9810, 1.0946] 1sLB 0.9936x
    // parity, c4_decode 1.0317x [1.0070, 1.0570] faster, c1_wall_tok_s 1.2369x
    // faster, c2_wall_tok_s 0.9920x unresolved, c4_wall_tok_s 1.0203x faster).
    // Re-verified on final v3 binary (a4-v3-bf16, n=5, --cells 2,4): QUALIFIED
    // (prefill_8k 1.2193x faster, decode_8k 1.1637x faster, c2_decode 1.0337x
    // 1sLB 0.9954x parity, c4_decode 1.0217x faster, c4_wall 1.0126x parity).
    Approval{.name = "nvidia-nemotron-3-nano-30b-a3b-bf16",
             .label = "NVIDIA Nemotron 3 Nano 30B-A3B BF16",
             .architecture = "nemotron_h",
             .container = "safetensors",
             .folds = kNemotronHFolds,
             .sources = kNano330bBf16Sources,
             .fold_tensors = kNano330bFoldTensors,
             .tensors = 401,
             .arrays = 46,
             .inventory = "ce4a7adf74f2ec4f7ac6a151accd27a9898bfd1bbad8489fb74705ecf7de204a",
             .spec = "f4ad829498464a4f49328ee5e97648f4f68d67be5bf0a48a1468dba74b5f42a7",
             .max_context = kNano330bContext,
             .max_slots = kNano330bOwners,
             .mapping = &spec::mappings::NemotronHMapping,
             .performance = PerformanceStatus::kQualified},
    // NVIDIA-Nemotron-3-Nano-30B-A3B FP8 (Pre-M4 Stream A4,
    // docs/experiments/prem4-nemotron-a4/README.md):
    // nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8@9bee1944, artifact
    // 1df1fe70075e5f8a8a6542eb1db1a63f2249f79e52b5176ecbef7a82d9a68c83.
    // D-151 quality gate vs independent HF BF16 truth (NemotronHForCausalLM,
    // near_tie=0.5): short (1,023) ppl 16.3566 (+1.932% vs truth 16.0465),
    // mean|dNLL| 0.12443 (vLLM b1024 0.14572), top1 0.9316 (vLLM 0.9198),
    // hard 16, near 54; depth (9,215) ppl 20.2557 (+0.441% vs truth 20.1667),
    // mean|dNLL| 0.10658 (vLLM 0.13755), top1 0.9360 (vLLM 0.9216), hard 51
    // (vLLM 84), near 539 (vLLM 638).
    // A5 D-142 vs vLLM 0.35.0rc1 (spark, a5-joined, n=5 swap,
    // --unique-prompts --equiv-bound 0.01, greedy_ok=true, cache_n_violations=0).
    // Prefill/decode 8K and C1/C2/C4 decode (prem4-nemotron-a5/README.md)
    // 1.1729x, 1.1414x, 1.2399x, 1.0392x and 1.0190x (all faster).
    // C4 wall 1.0089x parity.
    Approval{.name = "nvidia-nemotron-3-nano-30b-a3b-fp8",
             .label = "NVIDIA Nemotron 3 Nano 30B-A3B FP8",
             .architecture = "nemotron_h",
             .container = "safetensors",
             .folds = kNemotronHFolds,
             .sources = kNano330bFp8Sources,
             .fold_tensors = kNano330bFoldTensors,
             .tensors = 527,
             .arrays = 92,
             .inventory = "0cd8bb81651af6c4d2e151e5921fc6ae325157f1cd14d489631268262bc12778",
             .spec = "44af40893ed853a956ca4ac7e2b2a257f7cbe1fd1b04dedffc9c91961b738ffc",
             .max_context = kNano330bContext,
             .max_slots = kNano330bOwners,
             .mapping = &spec::mappings::NemotronHMapping,
             .performance = PerformanceStatus::kQualified},
    // NVIDIA-Nemotron-3-Nano-30B-A3B NVFP4 (Pre-M4 Stream A4,
    // docs/experiments/prem4-nemotron-a4/README.md):
    // nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4@6efb4a2a, artifact
    // 45c5d5ba677f0f5fde0f9cb825bf62ba015015fccddc61aabd12d3a155ad3f18.
    // D-151 quality gate vs independent HF BF16 truth (NemotronHForCausalLM,
    // A4 build6 binary, near_tie=0.5): short (1,023) ppl 16.1983 (+2.004% vs
    // truth 15.8800, vLLM b1024 16.2841), mean|dNLL| 0.21670 (vLLM 0.22368),
    // top1 0.8710 (vLLM 0.8612), hard 54, near 78; depth (9,215) ppl 20.3745
    // (+1.218% vs truth 20.1294), mean|dNLL| 0.19585 (vLLM 0.20439), top1
    // 0.8899 (vLLM 0.8835), hard 291 (vLLM 331), near 724 (vLLM 743).
    // A5 D-142 vs vLLM 0.35.0rc1 (spark, a5-joined, n=5 swap,
    // --unique-prompts --equiv-bound 0.01, greedy_ok=false, cache_n_violations=0).
    // Prefill/decode 8K and C1/C2/C4 decode (prem4-nemotron-a5/README.md)
    // 1.1711x, 1.1662x, 1.2982x, 1.0448x and 1.0142x (all faster).
    // C4 wall 0.9964x parity. Two solo comparisons outside the near-tie band.
    Approval{.name = "nvidia-nemotron-3-nano-30b-a3b-nvfp4",
             .label = "NVIDIA Nemotron 3 Nano 30B-A3B NVFP4",
             .architecture = "nemotron_h",
             .container = "safetensors",
             .folds = kNemotronHFolds,
             .sources = kNano330bNvfp4Sources,
             .fold_tensors = kNano330bFoldTensors,
             .relayouts = kNano330bNvfp4Relayouts,
             .tensors = 653,
             .arrays = 92,
             .inventory = "44e6ca76cacf14d72cbd9b3f11985b193f2e84e25736e7df146510fd7192b733",
             .spec = "e9575ad47523700e2d7f87d148a8e97bcc71f625f991723d4876fb9b12044b0c",
             .max_context = kNano330bContext,
             .max_slots = kNano330bOwners,
             .mapping = &spec::mappings::NemotronHMapping,
             .performance = PerformanceStatus::kQualified},
    // Inkling 2 Mini NVFP4 + MXFP8 (INK-4b + INK-10 + APPR-INK,
    // docs/experiments/m35-ink4/README.md, docs/experiments/m35-ink10/README.md):
    // INK-4b depth 6/6 PASS vs vLLM 8192 & short closer to F32 truth than vLLM;
    // INK-10 short 7/7 PASS vs PyTorch PR BF16 truth; envelope C4 at 10,240
    // context. D-142 interleaved ABBA vs vllm-ink
    // (llmp-vllm-ink-reference:20261120, spark-b, 33d7ea1a-ink-abba4 @ 33d7ea1a,
    // n=4 dual, --equiv-bound 0.01, greedy_ok=true, cache_n_violations=0,
    // docs/experiments/m35-perf-audit/inkling-2-mini-abba-qualify.md):
    // QUALIFIED (prefill_8k 1.0981x faster 3104.96 vs 2827.74, decode_8k
    // 1.0091x parity 1sLB 0.9906x 35.70 vs 35.38, c1 1.0068x faster 36.67 vs
    // 36.43, c2 1.0434x faster 57.36 vs 54.98, c4 1.0167x faster 83.21 vs
    // 81.84, walls 1.0012x parity / 1.0217x faster / 0.9926x unresolved).
    Approval{.name = "inkling-2-mini",
             .label = "Inkling 2 Mini",
             .architecture = "inkling2_loop",
             .container = "safetensors",
             .sources = kInkling2MiniNvfp4Sources,
             .relayouts = kInkling2MiniRelayouts,
             .tensors = 782,
             .arrays = 96,
             .inventory = "fbd1cd3cf210bc521bb3720010d727792d4df933a96a0140671d490f49f37124",
             .spec = "0e3890e02ba48a5443bf2eaae54a7c978369748ebe121f3da457a75538456292",
             .max_context = kInkling2MiniContext,
             .max_slots = kInkling2MiniOwners,
             .mapping = &spec::mappings::InklingMapping,
             .performance = PerformanceStatus::kQualified},
    // gpt-oss-20b MXFP4 (GO-20B, docs/experiments/m35-go20b/README.md): quality
    // against llama.cpp v0.6.0 (d8123504) on short (1,023 targets) and depth
    // (9,215 targets) inside the pre-registered 5-geometry self-variance bounds;
    // speed against llama-server b11429 passes every cell (8K prefill 1.158x,
    // 8K decode 1.100x, C1/C2/C4 1.153x/1.216x/1.263x); envelope C4 at 8,192
    // context as measured.
    Approval{.name = "gpt-oss-20b-mxfp4",
             .label = "gpt-oss 20B GGUF",
             .architecture = "gpt-oss",
             .container = "gguf",
             .sources = kGptOss20bGgufSources,
             .tensors = 387,
             .inventory = "c427aa0dea69b60fe419fd482acac3c582f371fef4971509b09e665d6a28fbed",
             .spec = "2005bfc02f4649663d415185fe1dfdda41d790e024aaa169959ee69e977aad68",
             .max_context = kGptOss20bMxfp4Context,
             .max_slots = kGptOss20bMxfp4Owners,
             .performance = PerformanceStatus::kQualified},
    // Muse Glimmer 30B Q4_K_M (F3, docs/experiments/m35-muse-glimmer-30b/README.md):
    // the trained context and twelve owners.
    // D-142 n=5 ABBA vs llama.cpp v1.0.0 on 94e7f12d/6dc2dc93 (spark, track1-g4-muse-sweep,
    // D-142 n=4 dual ABBA vs llama.cpp v1.0.0 (spark, t1-muse-g426-b5e452b3 @ b5e452b3,
    // docs/experiments/m35-perf-audit/track2lmo-muse-g426-410-qualify.md): QUALIFIED
    // (7 faster, 1 parity, 0 slower, greedy_ok=true, cache_n_violations=0: prefill_8k 1.1009x,
    // decode_8k 1.0172x, c1_decode 1.0296x, c2_decode 1.0038x [0.9897, 1.0180] LB 0.9934x
    // parity, c4_decode 1.0457x, walls 1.0267x..1.0706x).
    Approval{.name = "muse-glimmer-30b-q4_k_m",
             .label = "Muse Glimmer 30B GGUF",
             .architecture = "muse-glimmer",
             .container = "gguf",
             .sources = kMuseGlimmerGgufSources,
             .tensors = 731,
             .inventory = "afb25698f15cf33d54ec0f49fdbb184882fa7fba1749e9f9098beb7b58cb3711",
             .spec = "93ebbd1d7f0b329800dab020d6439cc799b09b7f7750924a6689602fce441b60",
             .max_context = 131072,
             .max_slots = 12,
             .performance = PerformanceStatus::kQualified},
    // Muse Glimmer 1.5 30B Q4_K GGUF + DFlash-2 Q4_K drafter (Pre-M4 Stream B3/B4/B5,
    // meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6; v1 artifacts f8df3b37... target
    // and 247b4e49... drafter; docs/experiments/prem4-muse15-b4/README.md and
    // docs/experiments/prem4-muse15-b5/README.md): ATEM 1.5 chat/reasoning/tool-call
    // gates 4/4 pass; D-142 dual-resident interleaved ABBA vs
    // llmp-llamacpp-reference:20261207 + DFlash-2 on spark-b (--equiv-bound 0.01,
    // greedy_ok=true, cache_n_violations=0, 129/129 generated tokens verified under
    // ignore_eos=true): initial N=3 run (b5_d142_gguf.json, prem4-b5-timing3) was
    // NOT_QUALIFIED (15 faster, 1 parity on c2_8k_decode, 2 unresolved on c2_1k_decode
    // 1.6553x 1sLB 0.8646x and c2_1k_wall 1.6225x); extended with +2 disjoint C2/C4
    // blocks at salt_base=2000 (b5_d142_gguf_c24_ext2.json -> b5_d142_gguf_n5.json,
    // N=3 C1 / N=5 C2&C4; completed inside prem4-b5-timing-tail before that job was
    // manually stopped during a later BF16 block; measured on pre-revert binary
    // 861917036fc4..., whose GGUF Q4_K kernels and 1K/8K 128-token wave shapes are
    // identical to final B5): QUALIFIED (18/18 faster:
    // c1_1k pf/dec/wall 1.4531x/1.4160x/1.4209x, c1_8k 1.3629x/3.0500x/1.7302x,
    // c2_1k 1.4854x/1.7433x/1.6887x, c2_8k 1.3726x/1.8504x/1.5228x,
    // c4_1k 1.3590x/1.6201x/1.5311x, c4_8k 1.3800x/1.7980x/1.4723x).
    Approval{.name = "muse-glimmer-1.5-30b-q4_k",
             .label = "Muse Glimmer 1.5 30B GGUF",
             .architecture = "muse-glimmer",
             .container = "gguf",
             .sources = kMuse15GgufQ4kSources,
             .tensors = 731,
             .inventory = "3e64240444d440fdd0829e524102696f2473e98bcd99ec22ea2517984fe7c304",
             .spec = "bfcf756ba256589335fc3d5f40f1ac61e1babab1744e20dbf9c5e22b81d68fde",
             .max_context = 16384,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "dflash2-muse-glimmer-1.5-30b-q4_k",
             .label = "Muse Glimmer 1.5 30B DFlash2 GGUF",
             .architecture = "dflash2",
             .drafter = true,
             .container = "gguf",
             .sources = kMuse15GgufDflash2Sources,
             .tensors = 81,
             .inventory = "c2f39ef80562201dd92dfef7cebf396cb3ef6f52c2a43ac0721229631b6aeea8",
             .spec = "ee0719197e3865bc844cd7f4307859e49e098bd466cab368b88d75357642ca47",
             .max_context = 16384,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "muse-glimmer-1.5-30b-q4_k",
             .mapping = &spec::mappings::Dflash2GgufMapping,
             .performance = PerformanceStatus::kQualified},
    // unsloth's GLM-4.7-Flash Q8_0 GGUF (slice F5, docs/experiments/m35-glm-4-7-flash):
    // the Q-gate's envelope (context 202,752 as the file states, 12 slots; D-102: no
    // count cap from a speed cell). Failed cell recorded, 2026-11-05: the C12
    // greedy rule (request 5 parts at step 24, solo margin 9.232 nats; llama.cpp's own
    // C12 breaks it in four of five runs); README section 6.
    // D-142 n=3 ABBA vs llama.cpp v1.0.0 (track1-qkg-abba on spark-b,
    // docs/experiments/m35-perf-audit/track1-kimi-glm-q8-qualify.md): QUALIFIED
    // (8/8 faster, 0 slower, 0 unresolved, greedy_ok=true, cache_n_violations=0;
    // prefill_8k 1.8305x, decode_8k 1.0169x [1.0023, 1.0317], C1/C2/C4 dec
    // 1.0639x/1.0756x/1.0693x, wall 1.0824x/1.0955x/1.0950x).
    Approval{.name = "glm-4.7-flash-q8_0",
             .label = "GLM-4.7-Flash GGUF",
             .architecture = "deepseek2",
             .container = "gguf",
             .sources = kGlm47FlashQ8Sources,
             .tensors = 844,
             .inventory = "ea2a9e2d1d882396c844af505f36618cdb2472daca8031113afc4371f50fbea8",
             .spec = "a9702eeb8fea5f02d7fae03b90d0663bad70bb9aff4fb531f0570a38335ebca7",
             .max_context = 202752,
             .max_slots = 12,
             .performance = PerformanceStatus::kQualified},
    // unsloth's GLM-4.7-Flash MXFP4_MOE and Q4_K_M GGUFs (GLM-F5, GLM32K, GLM-MX-QGATE):
    // quality against transformers BF16 sdpa (zai-org/GLM-4.7-Flash@7dd20894) on short (1,023
    // targets at n512/n8/n1) inside the pre-registered truth-spread bounds, 4-slot contamination
    // 0.0 solo-vs-batched NLL drift (docs/experiments/m35-glm-mx-qgate/README.md), and speed
    // against llama.cpp v0.6.0 passes every cell (8K/32K prefill 1.476x/1.491x MXFP4_MOE and
    // 1.662x/1.587x Q4_K_M, 8K/32K decode 1.02x/0.98x and 1.04x/1.01x, MXFP4_MOE C1/C2/C4
    // 1.09x/1.03x/0.98x; docs/experiments/m35-glm32k/README.md); envelope C4 at 32,768 context.
    // D-142 n=4 ABBA vs llama.cpp v1.0.0 (track1-gguf-sweep-1 on spark,
    // docs/experiments/m35-perf-audit/track1-remaining-gguf-sweep.md):
    // QUALIFIED (8/8 faster, greedy_ok=true, cache_n_violations=0; prefill_8k 1.5224x,
    // decode_8k 1.0397x, C1/C2/C4 1.0690x/1.0504x/1.0072x, wall 1.0791x/1.0626x/1.0345x).
    Approval{.name = "glm-4.7-flash-mxfp4_moe",
             .label = "GLM-4.7-Flash GGUF",
             .architecture = "deepseek2",
             .container = "gguf",
             .sources = kGlm47FlashMxfp4Sources,
             .tensors = 844,
             .arrays = 138,
             .inventory = "115c2ec06f735a270c5624004867e445939d8c4b7edd48525b5b5031903c3ebf",
             .spec = "a9702eeb8fea5f02d7fae03b90d0663bad70bb9aff4fb531f0570a38335ebca7",
             .max_context = kGlm47FlashQuantContext,
             .max_slots = kGlm47FlashQuantOwners,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "glm-4.7-flash-q4_k_m",
             .label = "GLM-4.7-Flash GGUF",
             .architecture = "deepseek2",
             .container = "gguf",
             .sources = kGlm47FlashQ4kmSources,
             .tensors = 844,
             .arrays = 138,
             .inventory = "04ebeb6114b734706ec4ff7db12ef208cea3d18dc0ce65768358cfd22e93370b",
             .spec = "a9702eeb8fea5f02d7fae03b90d0663bad70bb9aff4fb531f0570a38335ebca7",
             .max_context = kGlm47FlashQuantContext,
             .max_slots = kGlm47FlashQuantOwners,
             .performance = PerformanceStatus::kQualified},
    // Kimi-Linear-48B-A3B-Instruct Q8_0 (F6-KIMI + F6-KIMI-SPEED,
    // docs/experiments/m35-f6-kimi/README.md and speed-opt.md): quality against
    // llama.cpp v0.9.0 (cd959bae b12110) on short (1,023 targets) and depth
    // (9,215 targets) inside the pre-registered 5-geometry self-variance bounds,
    // and 4-slot contamination clean; speed against llama-server v0.9.0 passes
    // every cell (8K prefill 1.809x, 8K decode 1.070x, C1/C2/C4
    // 1.033x/1.045x/1.072x); envelope C4 at 8,192 context as measured.
    // D-142 n=5 ABBA vs llama.cpp v1.0.0 on main 6dc2dc93 (spark-b, track1-near-qualify-2,
    // docs/experiments/m35-perf-audit/track1-near-qualify-sweep.md): QUALIFIED
    // (8/8 faster, 0 slower, 0 unresolved, greedy_ok=true, cache_n_violations=0;
    // prefill_8k 2.0885x [2.0750, 2.1021], decode_8k 1.0741x [1.0636, 1.0847],
    // C1/C2/C4 dec 1.0642x/1.1039x/1.0713x, wall 1.1445x/1.2048x/1.1948x).
    Approval{.name = "kimi-linear-48b-a3b-instruct-q8_0",
             .label = "Kimi-Linear 48B-A3B GGUF",
             .architecture = "kimi-linear",
             .container = "gguf",
             .folds = kKimiLinearFolds,
             .sources = kKimiLinearSources,
             .tensors = 532,
             .arrays = 78,
             .inventory = "357665d2912665b6bf8c376d43ff44f16815df8ea818be35af6f7e12ca496e81",
             .spec = "402355efc0249fd3aa27f254004a25ace3c0bd59465bdcbea11cbf3d26a85d34",
             .max_context = kKimiLinearQ8Context,
             .max_slots = kKimiLinearQ8Owners,
             .performance = PerformanceStatus::kQualified},
    // Mistral Small 4 119B (slice F8, docs/experiments/m35-f8-mistral-small-4): every
    // quant's Q-gate passed against llama.cpp (GGUF) or ExLlamaV3 v1.6.6 (EXL3) at short,
    // depth and long, and C4 contamination is clean (README section 3); 4 owners as
    // gated. A GGUF states no Llama 4 query scale, so its stage context is the
    // original 8,192 (longer prompts refuse with the cause); the EXL3 exports state it
    // and keep the checkpoint's 1,048,576 (served at 64K and 1M with the fused K 320 /
    // V 256 attention, job f8-ctx16). Both GGUFs state the same metadata, so they
    // share one spec: re-pinned (F27b) to the mapping's explicit-false MoE scale
    // flags (expert_scales; gate/up/down_scale since d7f32d82c), absent and so
    // false in F8's pins: the same arithmetic (MistralGgufSpecModelsTest).
    Approval{.name = "mistral-small-4-119b-mxfp4_moe",
             .label = "Mistral Small 4 GGUF",
             .architecture = "mistral4",
             .container = "gguf",
             .sources = kMistral4Mxfp4Sources,
             .tensors = 579,
             .arrays = 72,
             .inventory = "3c0353e576a0a43fdb00a7f124d76f7b339a5e945383f0ae7f051af4ad1a8d51",
             .spec = "1df415cc7538c3d67649b9724374c4d1b974905f9daac2a25fcdd78612b8bac2",
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "mistral-small-4-119b-ud-q4_k_xl",
             .label = "Mistral Small 4 GGUF",
             .architecture = "mistral4",
             .container = "gguf",
             .sources = kMistral4UdQ4kxlSources,
             .tensors = 579,
             .arrays = 72,
             .inventory = "6abf93eb17c012c12542724bff7fe5e6261493f0971f8c865a6d27804e844a64",
             .spec = "1df415cc7538c3d67649b9724374c4d1b974905f9daac2a25fcdd78612b8bac2",
             .max_context = 8192,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Mistral Small 4 119B EXL3 2.03 / 3.03 / 4.03 bpw (APPR-MISTRAL4-EXL3; F8 Q-gates in
    // docs/experiments/m35-f8-mistral-small-4/README.md, Track2D D-142 n=5 ABBA in
    // docs/experiments/m35-perf-audit/track2d-mistral4-exl3-qualify.md): all 3 EXL3 quants
    // QUALIFIED vs ExLlamaV3 v1.6.6 (greedy_ok=true, --equiv-bound 0.01). 2.03bpw
    // (t2d-m4-203-abba-n5-r2 on spark @ 92640f53, n=5): 7 faster 1.0159-1.1177x, 8k_c1_prefill
    // 1.0034x & 1k_c2_wall 1.0035x parity, 1k_c4_wall 1.0368x faster, 0 slower.
    Approval{.name = "mistral-small-4-119b-exl3-2.03bpw",
             .label = "Mistral Small 4 EXL3 2.03",
             .architecture = "mistral3",
             .container = "exl3",
             .folds = kMistral4TrellisFolds,
             .sources = kMistral4Trellis2Sources,
             .tensors = 1734,
             .arrays = 432,
             .inventory = "02eb806f9371ee6dc1bae79e540391403fa8b73962e121a25bcf1929714f25c0",
             .spec = "c7cf42bea27d4c1367bd5c1b480b0d073b119f5c60b4de6868f59eafeca3fd04",
             .max_context = 1048576,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Mistral Small 4 119B EXL3 3.03bpw (Track2D t2d-mistral4-abba-n5 on spark-b @ c4662f74,
    // docs/experiments/m35-perf-audit/track2d-mistral4-exl3-qualify.md: n=5 ABBA vs ExLlamaV3
    // v1.6.6, greedy_ok=true, --equiv-bound 0.01: QUALIFIED — 8 faster 1.0045-1.1326x,
    // 1k_c4_decode 1.0064x [0.9909, 1.0221] parity, 1k_c4_wall 1.0319x faster).
    Approval{.name = "mistral-small-4-119b-exl3-3.03bpw",
             .label = "Mistral Small 4 EXL3 3.03",
             .architecture = "mistral3",
             .container = "exl3",
             .folds = kMistral4TrellisFolds,
             .sources = kMistral4Trellis3Sources,
             .tensors = 1734,
             .arrays = 432,
             .inventory = "6582af33dc2f64494659764be62a1f26628225e540b8071365a6231b0d18bc69",
             .spec = "c7cf42bea27d4c1367bd5c1b480b0d073b119f5c60b4de6868f59eafeca3fd04",
             .max_context = 1048576,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Mistral Small 4 119B EXL3 4.03bpw (Track2D t2d-mistral4-abba-n5 on spark-b @ c4662f74,
    // docs/experiments/m35-perf-audit/track2d-mistral4-exl3-qualify.md: n=5 ABBA vs ExLlamaV3
    // v1.6.6, greedy_ok=true, --equiv-bound 0.01: QUALIFIED — 8 faster 1.0243-1.1058x,
    // 8k_c1_prefill 1.0053x [0.9913, 1.0195] parity, 1k_c4_wall 1.0505x faster).
    Approval{.name = "mistral-small-4-119b-exl3-4.03bpw",
             .label = "Mistral Small 4 EXL3 4.03",
             .architecture = "mistral3",
             .container = "exl3",
             .folds = kMistral4TrellisFolds,
             .sources = kMistral4Trellis4Sources,
             .tensors = 1734,
             .arrays = 432,
             .inventory = "4ca001b83b53f1ecd5c17af70564c2eb38b7655625034e615146f50c4b36c675",
             .spec = "c7cf42bea27d4c1367bd5c1b480b0d073b119f5c60b4de6868f59eafeca3fd04",
             .max_context = 1048576,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // Three shards, UD-IQ3_XXS. The writer verified their whole streams while
    // publishing; admission checks their receipts and the complete stored
    // inventory and spec without rehashing payloads.
    // D-142 ABBA n=3 vs llama.cpp v1.0.0 (spark, track1-greedy-unblocked-qwen,
    // docs/experiments/m35-perf-audit/track1-greedy-unblocked-qualify.md):
    // D-142 qualified — 8/8 cells faster (prefill_8k 1.5294x, decode_8k 1.1281x,
    // C1/C2/C4 1.1676x/1.0793x/1.0419x, wall 1.1848x/1.1595x/1.1940x), 0 slower,
    // cache_n_violations=0 (diagnostic greedy_ok=false at C2 per D-085/D-142 owner
    // 2026-11-26).
    Approval{.name = "qwen3.8-flash-next-ud-iq3_xxs",
             .label = "Qwen3.8 GGUF",
             .architecture = "qwen4exp",
             .container = "gguf",
             .sources = kQwen38GgufSources,
             .tensors = 1224,
             .arrays = 144,
             .inventory = "a580f533d1b0ffe53e0650a17e5e479328cc8f3d1dd5aaeedb2987f7d0f1d01a",
             .spec = "74116647d445819311c58dc16336099c95d675d827a5cd4125cfd88fadbd47cb",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .performance = PerformanceStatus::kQualified},
    // The native import (`llmp import`), its experts and n-gram table relaid
    // out and its norms and A folded; served beside its drafter below bit for
    // bit as the v0 pair (docs/experiments/m36-numerical-audit/
    // qwen-modelopt-v1.md). The W4A4 grouped GEMM where its experts' input
    // scales say the checkpoint quantized their activations.
    // Re-imported self-contained (SelfArt, 2026-11-16): it keeps its
    // tokenizer, template, generation and processor configs, records the
    // checkpoint's own model type (`qwen3_8_flash_next`, a dialect of this
    // mapping), and its dense MXFP8 linears take U7d's import-time scale atoms.
    // Re-imported (F7c, 2026-11-16, eee2c08a): its declared experts record
    // the checkpoint's W4A4 as their formats' fp4_inputs (the inventory
    // changes; payload and spec are identical).
    // M3.7 W6 D-142 n=4 swap ABBA vs Mia vLLM (MTP off) @ 5d7df2d1 (--equiv-bound 0.01,
    // cache_n_violations=0, docs/experiments/m37-roofline/qwen38-modelopt-abba-qualify.md):
    // QUALIFIED (8/8 faster, 0 failing: prefill_8k 1.3124x, decode_8k 1.1360x,
    // c1/c2/c4_decode 1.1631x/1.1072x/1.0437x, c1/c2/c4_wall_tok_s 1.1494x/1.0932x/1.0826x;
    // c1 greedy_ok=true, diagnostic C2/C4 greedy_ok=false non-blocking under D-085/D-142).
    Approval{.name = "qwen3.8-flash-next-modelopt",
             .label = "Qwen3.8 ModelOpt",
             .architecture = "qwen4exp",
             .container = "safetensors",
             .folds = kQwenNativeFolds,
             .sources = kQwen38ModelOptSources,
             .fold_tensors = kModelOptFoldTensors,
             .relayouts = kModelOptRelayouts,
             .tensors = 1789,
             .arrays = 192,
             .inventory = "5060b4608bf4bab1aaa77801c6e601103fb2af9507c9f56281eacf70efd1da23",
             .spec = "02d130bce7462794251cc29e5554565a0ad83a398ce2776fd8078ef4b683618a",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .gates = kModelOptGates,
             .mapping = &spec::mappings::Qwen38Mapping,
             .performance = PerformanceStatus::kQualified},
    // Its MTP drafter (`llmp import --component mtp --draft-head`), with
    // Mia's selected head; composed with the approved native target.
    // D-142 n=7 swap ABBA vs Mia vLLM (MTP 3) on spark @ 2254cef1 (2026-12-03,
    // greedy_ok=true, cache_n_violations=0): QUALIFIED (4 faster, 1 parity,
    // 0 failing: prefill_8k 1.5155x [3188.3 vs 2104.8], decode_8k 1.2306x
    // [44.12 vs 35.98], c1_decode 1.1299x [41.31 vs 36.64], c2_decode 1.0144x
    // parity [1sLB 0.9913x], c4_decode 1.0549x faster [88.41 vs 83.88, 1sLB
    // 1.0344x, 7/7 blocks won], c1_wall 1.1282x, c4_wall 1.0237x faster).
    Approval{.name = "qwen3.8-flash-next-modelopt-mtp-mia47172",
             .label = "Qwen3.8 ModelOpt MTP",
             .architecture = "qwen4exp-mtp",
             .drafter = true,
             .container = "safetensors",
             .folds = kMtpFolds,
             .sources = kQwen38MtpSources,
             .fold_tensors = kMtpFoldTensors,
             .relayouts = kMtpRelayouts,
             .tensors = 38,
             .arrays = 4,
             .inventory = "41743b0b88b63e1c6b48fdee328f06cb20f8442d86840369526287f6a98f1bfc",
             .spec = "0c9c8d335b089672189092d6ce3e336b058c23cb96a7c1be01e0852d965add04",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .policy = ApprovedPolicy::kMappingOrNone,
             .target = "qwen3.8-flash-next-modelopt",
             .mapping = &spec::mappings::Qwen38MtpMapping,
             .performance = PerformanceStatus::kQualified},
    // Re-imported self-contained (SelfArt, 2026-11-16), its model type the
    // checkpoint's own (`qwen4_exp`, a dialect of this mapping); its payload
    // byte for byte the earlier import's.
    // Official M3.7 D-142 n=3 swap ABBA vs TensorFold 0.6.6 (cb2ebf0) on spark-b
    // (w40d-q38mlx-abba3c @ b55b3c84, shared paired --unique-prompts
    // prompt_schedule=shared_paired_v1, --equiv-bound 0.01, greedy_ok=true,
    // cache_n_violations=0 on both engines, 56-71 W clean):
    // QUALIFIED (7 faster, 1 parity, 0 slower, 0 unresolved; all 8 cells > 1.07x):
    // prefill_8k 1.0772x (3059.06 vs 2837.91, [1.0075, 1.1517], faster),
    // decode_8k 1.1589x (42.88 vs 36.98), c1_decode 1.1492x (43.79 vs 38.10),
    // c2_decode 1.2023x (66.75 vs 55.53), c4_decode 1.0852x (88.97 vs 82.08,
    // [0.9953, 1.1832], parity), c1/c2/c4_wall 1.1386x/1.1615x/1.0918x.
    // Quality re-verified at b55b3c84 (w40d-q38mlx-qprobe vs TensorFold 0.6.6):
    // prefill PPL=4.1761 (NLL=1.429369) and verbatim chat match.
    Approval{.name = "qwen3.8-flash-next-mlx",
             .label = "Qwen3.8 MLX",
             .architecture = "qwen4exp",
             .container = "mlx",
             .folds = kQwenNativeFolds,
             .sources = kQwen38MlxSources,
             .fold_tensors = kMlxFoldTensors,
             .tensors = 2954,
             .arrays = 432,
             .inventory = "0fb8c6588dbf30d8d30e63e538281bb3b8287830bb63c95828826e6b3c47470b",
             .spec = "f184c790c9dd92cdee3b849805a5221b53e00ac12c746444768c34a3950ced87",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .policy = ApprovedPolicy::kMappingOrNone,
             .mapping = &spec::mappings::Qwen38Mapping,
             .performance = PerformanceStatus::kQualified},
    // Its mapping deliberately has no policy rules: the engine's default
    // outside the shared route's own recipe.
    // Track 2U D-142 n=4 swap ABBA vs llama.cpp v1.0.0 (spark, t1-dsv4-q2k-662bc6a5-r2 @ 662bc6a5,
    // docs/experiments/m35-perf-audit/track2u-dsv4-q2k-qualify.md): QUALIFIED (7 faster, 1 parity,
    // 0 slower, greedy_ok=true, cache_n_violations=0: prefill_8k 1.9965x, decode_8k 1.1264x,
    // c1_decode 1.0851x, c2_decode 1.0100x, c4_decode 1.0119x [0.9856, 1.0390] LB 0.9924x parity,
    // walls 1.1231x..1.1528x).
    Approval{.name = "deepseek-v4-flash-0731-ud-q2_k_xl",
             .label = "DeepSeek V4 Flash",
             .architecture = "deepseek4",
             .container = "gguf",
             .sources = kDsv4Sources,
             .tensors = 1328,
             .arrays = 129,
             .inventory = "e4bead1c37f8938de7d1fd186c3021140348533b9160c7726465d7b4344b71fd",
             .spec = "44c7eb37336be510acca6fe22ad676036bd8a40504593d1145e560879f7493de",
             .max_context = 1048576,
             .max_slots = kAnyOwners,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // antirez/deepseek-v4-gguf@f71f23d5's community GGUF (IQ2_XXS gate/up
    // experts, Q2_K down, F16 compressor APE, mixing and router tables),
    // imported natively as v1 e7c0d0e4. It lists no shared-expert clamps, so
    // its shared expert clamps as its routed ones (10), as M3's profile
    // served it; its stored spec is byte-identical to the UD-Q2_K_XL
    // target's (the same digest: both GGUFs state temperature 1 and top_p 1,
    // kept as the stage's sampling defaults since 1d99893cb; re-pinned F27b
    // after the M6 re-import, the spec otherwise unchanged). Its M3 evidence (v0 cd39d504, docs/
    // model-support.md#deepseek-v4-community-iq2_xxs, experiments/ds4-study
    // and deepseek-batching): plain greedy through 128,817 prompt tokens in
    // the native harness (one owner); through the runtime at context 16,384,
    // and at context 262,144 in four-slot plain waves of 7K prompts. The v1
    // artifact's initial evidence was its frozen-digest smoke test alone.
    // The scalar incumbent domain below adds its exact same-checkpoint
    // passage/reference evidence; it does not qualify a multirow recipe.
    // No drafter approval names this target. D-142 ABBA n=4 vs llama.cpp v1.0.0
    // (spark 46d1fdac-ds4-iq2xxs-abba4-r2, mode=swap, --equiv-bound 0.01,
    // greedy_ok=true, cache_n_violations=0,
    // docs/experiments/m35-perf-audit/dsv4-iq2xxs-abba-qualify.md): QUALIFIED (7 faster, 1 parity:
    // pf8k 2.1409x, dec8k 1.1211x, c1 1.0949x, c2 1.0375x, c4 1.0172x [1-sided
    // 95% LB 0.9910x], walls 1.1491x-1.1721x).
    Approval{.name = "deepseek-v4-flash-iq2xxs-w2q2k-chat-v2-imatrix-0731",
             .label = "DeepSeek V4 Flash IQ2_XXS",
             .architecture = "deepseek4",
             .container = "gguf",
             .sources = kDsv4Iq2xxsSources,
             .tensors = 1328,
             .arrays = 129,
             .inventory = "b3dad08e426a83ab38991ba3b479b363b26ca8a6df581301ff8afd9675ce41ad",
             .spec = "44c7eb37336be510acca6fe22ad676036bd8a40504593d1145e560879f7493de",
             .max_context = 262144,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // D-142 qualified (aba96c61-dspark-q8-abba4-r2 on spark, n=4 swap ABBA vs
    // llama.cpp v1.0.0 --spec-type draft-dspark --spec-draft-n-max 3,
    // --equiv-bound 0.01, greedy_ok=true, cache_n_violations=0,
    // docs/experiments/m35-perf-audit/dspark-dsv4-q8-abba-qualify.md): 6/6 faster
    // (c1 1.1321x, c2 1.1810x, c4 1.1139x; walls 1.2050x/1.2452x/1.2190x).
    Approval{.name = "dspark-deepseek-v4-flash-0731-q8_0",
             .label = "DSpark",
             .architecture = "dflash",
             .drafter = true,
             .container = "gguf",
             .sources = kDsparkSources,
             .tensors = 81,
             .arrays = 9,
             .inventory = "a9905c3984a3d7598444825d5f9f281270c276d554c3e2f8c909adfb7e705b97",
             .spec = "ac3d1a4d67f8d77b288ba70c227c92a00b38c639dcaac3cad9e6a600b5857ccd",
             .max_context = 1048576,
             .max_slots = kAnyOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "deepseek-v4-flash-0731-ud-q2_k_xl",
             .performance = PerformanceStatus::kQualified},
    // EmbeddingGemma-2 (EMB + EMB-SPEED, docs/experiments/m35-emb/README.md): Q-gate PASS
    // (0.999990-0.999998 cosine vs HF FP32, 0 primitive fallbacks); exclusive --gpu speed gate
    // PASS (B=1 3.25x, B=8 2.65x, B=16 2.37x, B=32 1.82x vs HF transformers 5.22.1); envelope
    // context 2,048, 16 slots as measured.
    Approval{.name = "embeddinggemma-2",
             .label = "EmbeddingGemma2",
             .architecture = "embedding_gemma2",
             .container = "safetensors",
             .sources = kEmbeddingGemma2Sources,
             .tensors = 413,
             .inventory = "5a9478d8b986512aa4567051018af8e3aedd17636e120e641bbc5f8092ab8a1c",
             .spec = "16de729af5f6b735c5ac7eacf37cf9af1430e4a605938414b9ef5fd553b66e17",
             .max_context = 2048,
             .max_slots = 16,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w4a-spark): QUALIFIED (pf8k 1.871x,
    // dec8k 1.334x, C1/C2/C4 1.786x/1.451x/1.229x).
    Approval{.name = "lfm2.5-8b-a1b-q8_0",
             .label = "LFM2.5 8B-A1B Q8_0",
             .architecture = "lfm2moe",
             .container = "gguf",
             .sources = kLfm258bA1bQ8Sources,
             .tensors = 256,
             .arrays = 66,
             .inventory = "91010b672f9fe069dac47c471a058799e52d9184860246b2fa64a5e5e86f2e96",
             .spec = "50a1f095b67c4b23c087cc590b0faee02f000ed48343ac850b6d8c13af780f8e",
             .tied_output = true,
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w1-spark): QUALIFIED (pf8k 1.990x,
    // dec8k 1.834x, C1/C2/C4 1.516x/1.520x/1.445x).
    Approval{.name = "dspark-lfm2.5-8b-a1b-f16",
             .label = "LFM2.5 8B-A1B DSpark",
             .architecture = "dspark_dense",
             .drafter = true,
             .container = "gguf",
             .sources = kLfm258bA1bDsparkF16Sources,
             .tensors = 62,
             .inventory = "a8324afa7cd49739a1f3f3ebe19fe1e9e5e532995e6004a7db27e66a780cba65",
             .spec = "30c1491ef055b52800b7831911a890b12f75c810852b0a98039f373817139ffe",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "lfm2.5-8b-a1b-q8_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w1-spark): QUALIFIED (pf8k 1.252x,
    // dec8k 4.927x, C1/C2/C4 4.144x/4.066x/1.646x).
    Approval{.name = "minicpm5-2b-q8_0",
             .label = "MiniCPM5 2B Q8_0",
             .architecture = "llama",
             .container = "gguf",
             .sources = kMiniCpm52bQ8Sources,
             .tensors = 381,
             .inventory = "8d6a7b8c226740f449e1af18ce226f21b672636f1c1558928a4dcacffd108c18",
             .spec = "d5a1fffccf8dfad8857df0b866a0baee776a88865c1e83a3519f9e86b4048d24",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w0r-spark): QUALIFIED (pf8k 1.409x,
    // dec8k 2.873x, C1/C2/C4 2.800x/2.479x/2.293x).
    Approval{.name = "dspark-minicpm5-2b",
             .label = "MiniCPM5 2B DSpark",
             .architecture = "dspark_dense",
             .drafter = true,
             .container = "gguf",
             .sources = kMiniCpm52bDsparkSources,
             .tensors = 62,
             .inventory = "044e4594e4ad93b3271df961a13bfb097b64a693759b9f62db1143557e15fd03",
             .spec = "aad0c1b8d385503ec2be919b0ec29220ba8ce718e032370167659ff6eefabc70",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "minicpm5-2b-q8_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w4b-spark): QUALIFIED (pf8k 2.215x,
    // dec8k 1.353x, C1/C2/C4 1.847x/1.816x/1.243x).
    Approval{.name = "minicpm5-15b-a2.5b-q8_0",
             .label = "MiniCPM5 15B-A2.5B Q8_0",
             .architecture = "minicpm5_moe",
             .container = "gguf",
             .sources = kMiniCpm515bQ8Sources,
             .tensors = 418,
             .arrays = 81,
             .inventory = "60bee47a976a455a4b7fa085baca83fc1c91ad8e292098f234f60eb7c13d37fb",
             .spec = "97535e297713bb433127de79080f105224908120de67fd49c8eaca10ee5b2955",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w4a-spark): QUALIFIED (pf8k 2.302x,
    // dec8k 1.953x, C1/C2/C4 1.696x/2.190x/1.338x).
    Approval{.name = "dspark-minicpm5-15b-a2.5b",
             .label = "MiniCPM5 15B-A2.5B DSpark",
             .architecture = "dspark_dense",
             .drafter = true,
             .container = "gguf",
             .sources = kMiniCpm515bDsparkSources,
             .tensors = 62,
             .inventory = "eed9ed9fecd94efebbf8550efe0c48306df635895a1f736744a65a2b2c713026",
             .spec = "c5501c3baa351acc0c312aa8d0f090a6814132431265e9edcef846cb742871cb",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "minicpm5-15b-a2.5b-q8_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w0r-spark): QUALIFIED (pf8k 1.452x,
    // dec8k 1.238x, C1/C2/C4 2.224x/1.867x/1.438x).
    Approval{.name = "granite-4.2-8b-q8_0",
             .label = "Granite 4.2 8B Q8_0",
             .architecture = "granite",
             .container = "gguf",
             .sources = kGranite428bQ8Sources,
             .tensors = 363,
             .inventory = "65234550ef931dc6aa90ec53b587abcf6c86ef72b6f8f1008462f38179d18e38",
             .spec = "fb30bcc756600fd4b25cd33a4df73513e9707743e7ee2f1f861e992341fe13de",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w4a-spark): QUALIFIED (pf8k 2.099x,
    // dec8k 1.997x, C1/C2/C4 1.763x/1.778x/1.217x).
    Approval{.name = "gemma-4-26b-a4b-it-q8_0",
             .label = "Gemma26 Q8_0",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma426bQ8Sources,
             .tensors = 658,
             .arrays = 60,
             .inventory = "e727e1634a3502c44d18642665541eab14d25cff366907549bcbe8d749e86988",
             .spec = "192b6aabb06a3aed27642931b9a34a446ec1ad131b4b5c4734584d36aadbcb05",
             .tied_output = true,
             .max_context = 262144,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w0-spark): QUALIFIED (pf8k 1.620x,
    // dec8k 2.300x, C1/C2/C4 5.235x/5.274x/2.503x).
    Approval{.name = "gemma-4-31b-it-q8_0",
             .label = "Gemma31 Q8_0",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma431bQ8Sources,
             .tensors = 833,
             .inventory = "0ec1322271d8ba0c2c440f1daaecf25397ab3e70972e3cc2caa850c5282d7bac",
             .spec = "c0f37f67eb41ae311aa5ccbc700c4bd2a33921a7725ba6737a0e0873afd4705d",
             .tied_output = true,
             .max_context = 262144,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w4g-spark): QUALIFIED (pf8k 1.611x,
    // dec8k 1.174x, C1/C2/C4 1.797x/1.790x/1.144x).
    Approval{.name = "mtp-gemma-4-31b-it-q8_0",
             .label = "Gemma31 Q8_0 assistant",
             .architecture = "gemma4-assistant",
             .drafter = true,
             .container = "gguf",
             .sources = kGemma431bMtpQ8Sources,
             .tensors = 49,
             .inventory = "a87c724f9a0afb06f38abb486981111b7693d6c598ad876067fe9f12b3abef64",
             .spec = "95baca720b7d34edfab6fba8ee275aa2e64f94652748ed15819fdbee4bcdd591",
             .max_context = 262144,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "gemma-4-31b-it-q8_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w0-spark): QUALIFIED (pf8k 1.107x,
    // dec8k 3.548x, C1/C2/C4 3.040x/4.097x/2.174x).
    Approval{.name = "gemma-4-12b-it-qat-q4_0",
             .label = "Gemma4 12B QAT Q4_0",
             .architecture = "gemma4",
             .container = "gguf",
             .sources = kGemma412bQatQ40Sources,
             .tensors = 667,
             .inventory = "56c98a3b774ca470ad5e650e79bbf73ddbcc60c13efbfed2f42ab825a9bcd947",
             .spec = "2905d2e538605499ca7e1bb7740fa1eb2c10f10df5294d34cd109e7b6eb6d402",
             .tied_output = true,
             .max_context = kGemma412bContext,
             .max_slots = kGemma412bOwners,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w4f-spark): QUALIFIED (pf8k 1.398x,
    // dec8k 1.500x, C1/C2/C4 1.193x/1.293x/1.250x).
    Approval{.name = "mtp-gemma-4-12b-it-q8_0",
             .label = "Gemma4 12B assistant",
             .architecture = "gemma4-assistant",
             .drafter = true,
             .container = "gguf",
             .sources = kGemma412bMtpQ8Sources,
             .tensors = 49,
             .inventory = "a00e6e30540c3448c0f310d2f4850ac23e8086219fbfcb7ac20c3f92cc2e120e",
             .spec = "17be9ab9b6c934b2da8bd6ed6852d4398b5ec128fbde0ac856a224170babe675",
             .max_context = kGemma412bContext,
             .max_slots = kGemma412bOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "gemma-4-12b-it-q8_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w4g-spark): QUALIFIED (pf8k 1.384x,
    // dec8k 1.808x, C1/C2/C4 2.254x/2.312x/1.192x).
    Approval{.name = "mtp-gemma-4-e4b-it-q8_0",
             .label = "Gemma4 E4B assistant",
             .architecture = "gemma4-assistant",
             .drafter = true,
             .container = "gguf",
             .sources = kGemma4E4bMtpQ8Sources,
             .tensors = 49,
             .inventory = "5828042902f7ab48f5f84f56b9aae37a94b483b1f81c22f5b2bdf66570448cfd",
             .spec = "f340bb81dcdf6ea37c395fc5f51e02402ef438fcb68a705a28db085cf52ac7df",
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "gemma-4-e4b-it-q8_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark m310-w4f-spark): QUALIFIED (pf8k 1.318x,
    // dec8k 1.202x, C1/C2/C4 2.888x/2.437x/1.216x).
    Approval{.name = "mtp-gemma-4-e2b-it-q8_0",
             .label = "Gemma4 E2B assistant",
             .architecture = "gemma4-assistant",
             .drafter = true,
             .container = "gguf",
             .sources = kGemma4E2bMtpQ8Sources,
             .tensors = 49,
             .inventory = "be2b028e56415850a20af78aaa90ea29a22f6d9ec305a797c6fb46aaf10d66cb",
             .spec = "b7bf266f61ec4929b341e1ae087da307d4856b3886eee9c56c8c2045f4e7fa89",
             .max_context = kGemma4E4bContext,
             .max_slots = kGemma4E4bOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "gemma-4-e2b-it-q8_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 /v1/systemone (spark-b m310-w4b-sparkb): QUALIFIED
    // (C1/C2/C4 1.179x/1.115x/1.083x).
    Approval{.name = "clef-flash-q8_0",
             .label = "Clef-Flash Q8_0",
             .architecture = "clef",
             .container = "gguf",
             .sources = kClefFlashQ8Sources,
             .tensors = 427,
             .inventory = "e025c753482471c517a3bc46f330c6ab0a0ff79eaf27583ae14fb7ea7392e3c1",
             .spec = "b8dd455b5c7c6a211bfbb36e36fd6a121e83bae7e327bcdcd08bbcf8135a6d31",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA n=5 vs llama.cpp b13043 /v1/systemone (spark-b m310-w4g-sparkb): QUALIFIED
    // (C1/C2/C4 1.025x/1.093x/1.086x).
    Approval{.name = "clef-q8_0",
             .label = "Clef Q8_0",
             .architecture = "clef",
             .container = "gguf",
             .sources = kClefQ8Sources,
             .tensors = 851,
             .inventory = "5fa103e68a983798ce51b977957289e20f9a8ca06529b949549571e7acb06d7b",
             .spec = "d4e40a07b426a5cfda5c812adcb8a3f960cd4500110186c72699f0e83bafaf19",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp (spark-b m310-w0-sparkb): QUALIFIED (pf8k 1.191x, dec8k 3.497x,
    // C1/C2/C4 7.019x/3.585x/1.887x).
    Approval{.name = "ternary-bonsai-27b-q2_0",
             .label = "Ternary Bonsai 27B Q2_0",
             .architecture = "qwen35",
             .container = "gguf",
             .sources = kTernaryBonsaiQ2Sources,
             .tensors = 851,
             .inventory = "9a4d2cbb6ff668b5ff93f88e6df169210da98399bdf85c410f4b3fbc89cc7302",
             .spec = "d4e40a07b426a5cfda5c812adcb8a3f960cd4500110186c72699f0e83bafaf19",
             .max_context = 10240,
             .max_slots = 4,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp (spark-b m310-w4a-sparkb): QUALIFIED (pf8k 1.185x,
    // dec8k 4.197x, C1/C2/C4 7.336x/4.875x/2.284x).
    Approval{.name = "dspark-ternary-bonsai-27b-q4_1",
             .label = "Ternary Bonsai 27B DSpark Q4_1",
             .architecture = "dspark",
             .drafter = true,
             .container = "gguf",
             .sources = kTernaryBonsaiDsparkQ41Sources,
             .tensors = 79,
             .inventory = "e8323b86a341d9fe4004e683a52d17c86212d498fde45a59f47ffb596f35c0df",
             .spec = "1fe774c204520d6bae7e4ec0069b5cc4ea154c3b62adee8fdf930fdb01320531",
             .max_context = 10240,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "ternary-bonsai-27b-pq2_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA (h=15) vs llama.cpp b13043 (spark-b m310-w4h-sparkb): QUALIFIED
    // (pf8k 3.454x, dec8k 1.093x, C1/C2/C4 1.215x/1.377x/1.169x).
    Approval{.name = "qwen4-35b-a3b-q8_0",
             .label = "Qwen4 35B-A3B Q8_0",
             .architecture = "qwen4exp",
             .container = "gguf",
             .sources = kQwen435bQ8Sources,
             .tensors = 1022,
             .arrays = 120,
             .inventory = "3a2a4b803298b9ac8764c3b2e6e475d5a85fcda07ef6d9532426dae75226f37e",
             .spec = "a5739faceadc1e2e7af71f7df526fcee321caef9cd01d3b8c66b20bc866262eb",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp b13043 (spark-b m310-w4h-sparkb): QUALIFIED (pf8k 3.556x,
    // dec8k 1.320x, C1/C2/C4 1.132x/1.535x/1.830x).
    Approval{.name = "mtp-qwen4-35b-a3b-q8_0",
             .label = "Qwen4 35B-A3B MTP Q8_0",
             .architecture = "qwen4exp-mtp",
             .drafter = true,
             .container = "gguf",
             .sources = kQwen435bMtpQ8Sources,
             .tensors = 32,
             .arrays = 3,
             .inventory = "835155319dc0fe920f90ce0179e1b6593a59e00e8e1e05759a574f4bfba0dba8",
             .spec = "e8da038bb0abf2f5e3f182d528c601ee4a27ffabd697de9d6d35cdcef7525e39",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "qwen4-35b-a3b-q8_0",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA (h=0) vs vLLM (spark-b m310-w0-sparkb): QUALIFIED (pf8k 1.185x,
    // dec8k 1.246x, C1/C2/C4 1.217x/1.071x/1.052x).
    Approval{.name = "qwen4-35b-a3b-nvfp4",
             .label = "Qwen4 35B-A3B NVFP4",
             .architecture = "qwen4exp",
             .container = "safetensors",
             .folds = kQwen435bNvfp4Folds,
             .sources = kQwen435bNvfp4Sources,
             .fold_tensors = kQwen435bNvfp4FoldTensors,
             .relayouts = kQwen435bNvfp4Relayouts,
             .tensors = 1173,
             .arrays = 160,
             .inventory = "c5b64f95e85778c143761322bcb5490c7f81ae3a45ffb570858fb5f92b47bfd9",
             .spec = "c58dd958a8f4070c6b2f9312f1652f08879ee08ea34cb04bb8478fc04bdd19b6",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .policy = ApprovedPolicy::kMappingOrNone,
             .mapping = &spec::mappings::Qwen38Mapping,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs vLLM (spark-b m310-w4h-sparkb): QUALIFIED (pf8k 1.133x, dec8k 1.572x,
    // C1/C2/C4 1.622x/1.280x/1.088x).
    Approval{.name = "dflash2-qwen4-35b-a3b",
             .label = "Qwen4 35B-A3B DFlash2",
             .architecture = "dflash2",
             .drafter = true,
             .container = "safetensors",
             .sources = kQwen435bDflash2Sources,
             .tensors = 81,
             .inventory = "3419cff90b17656caf8981157320f37cdc3e697a8588598dad6a2e425beb7838",
             .spec = "7cfd9926729270157adaf6ee359acdc6cd2199345b5c3af95d5510590c3ee603",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "qwen4-35b-a3b-nvfp4",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA vs llama.cpp v1.0.0 (spark-b m310-abba-iq3xxs2): QUALIFIED 8/8 faster
    // (prefill_8k 2.444x, decode_8k 1.518x, C1/C2/C4 1.730x/1.937x/1.210x).
    Approval{.name = "qwen4-35b-a3b-gsq-rco-iq3_xxs",
             .label = "Qwen4 35B-A3B GSQ-RCO IQ3_XXS",
             .architecture = "qwen4exp",
             .container = "gguf",
             .sources = kQwen435bGsqRcoIq3XxsSources,
             .tensors = 1022,
             .arrays = 120,
             .inventory = "0343c66bf954d4d48f0289610ffa969e7a985200bf51a5a91814a6d8d06d1ff7",
             .spec = "a5739faceadc1e2e7af71f7df526fcee321caef9cd01d3b8c66b20bc866262eb",
             .max_context = 262144,
             .max_slots = kAnyOwners,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA (h=0, spark-b m310-abba-mistral4-h0-b5, 5/5 blocks, greedy_ok=true):
    // QUALIFIED (prefill_8k 1.190x, decode_8k 1.105x, C1/C2/C4 1.109x/1.029x/1.002x at 222.7 GB/s,
    // c4_wall 1.003x).
    Approval{.name = "mistral-small-4-119b-nvfp4",
             .label = "Mistral Small 4 NVFP4",
             .architecture = "mistral4",
             .container = "safetensors",
             .folds = kMistral4TrellisFolds,
             .sources = kMistral4Nvfp4Sources,
             .fold_tensors = kMistral4Nvfp4FoldTensors,
             .relayouts = kMistral4Nvfp4Relayouts,
             .tensors = 975,
             .arrays = 144,
             .inventory = "48c262a43840cbdebeaee6c6424e430e2cad6ccecc16f1c2e615fec53df316a5",
             .spec = "856a3760780d62c3ea96d5ac41f2e478b128fe353bb4c481a2a6d68777e1c3bc",
             .max_context = 8192,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA (spark-b W4C 98cc8ae2, 8/8 faster): QUALIFIED (prefill_8k 1.145x,
    // decode_8k 1.285x, C1/C2/C4 1.400x/1.384x/1.176x, c4_wall 1.041x).
    Approval{.name = "eagle-mistral-small-4-119b",
             .label = "Mistral Small 4 EAGLE",
             .architecture = "mistral4_eagle",
             .drafter = true,
             .container = "safetensors",
             .sources = kMistral4EagleSources,
             .tensors = 43,
             .inventory = "4149f1b710990d71d8a8367eaa44668a1aa1f0d40bc1456c9f420e4b4951d87e",
             .spec = "99f7f997145bddc4e1b29e85a0d67b9abc98d2af5d7316afd8df5a732f5029a9",
             .max_context = 8192,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "mistral-small-4-119b-nvfp4",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA (spark-b m310-abba-bolt-q8-b5, 5/5 blocks, greedy_ok=true): QUALIFIED
    // (prefill_8k 1.074x, decode_8k 2.797x, C1/C2/C4 3.601x/1.576x/1.084x, c4_wall 1.024x).
    Approval{.name = "lilicorr-nemotron-3.5-bolt-74b-a9b-24gb",
             .label = "Nemotron 3.5 Bolt 74B LiLiCorr",
             .architecture = "lilicorr",
             .drafter = true,
             .container = "safetensors",
             .sources = kBolt24gbLiLiCorrSources,
             .tensors = 179,
             .inventory = "999584f71d7195faa4027445e4bbb1b3bc10521bad619c111bd1288c7a402a25",
             .spec = "6b5f4fc07f324d710643a298e78babce8754f938e523397a8d0e800dd647f7b2",
             .max_context = kNemotron35Bolt74bContext,
             .max_slots = kNemotron35Bolt74bOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "nemotron-3.5-bolt-74b-a9b-24gb",
             .performance = PerformanceStatus::kQualified},
    // M3.10 D-142 ABBA (spark-b m310-abba-lightning-q6-b5, 5/5 blocks, greedy_ok=true): kSlower on
    // c4_decode (prefill_8k 1.066x faster, decode_8k 1.083x faster, c1 1.549x faster, c2 1.049x
    // faster, c4 0.940x slower due to 0.84 ms/step DSpark target-feature tap injection on plain C4
    // waves; plain nemotron-3.5-lightning-30b-a3b-nvfp4 remains kQualified).
    Approval{.name = "dspark-nemotron-3.5-lightning-30b-a3b-nvfp4",
             .label = "Nemotron 3.5 Lightning 30B DSpark",
             .architecture = "dspark",
             .drafter = true,
             .container = "safetensors",
             .sources = kLightning30bDsparkSources,
             .tensors = 118,
             .inventory = "e3e83fd2602a0a7f5a814392210e19fc7da43b1da6bccf5b454cbfb6798aa3c4",
             .spec = "f65511786b8253fac95a0766e2051ada61e62f1408e6a84e4cb360380af81ed5",
             .max_context = kNemotron35Lightning30bContext,
             .max_slots = kNemotron35Lightning30bOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "nemotron-3.5-lightning-30b-a3b-nvfp4",
             .performance = PerformanceStatus::kSlower},
    // M3.10 RE-097 GGUF (unsloth/Inkling-2-Mini-GGUF@ea0c79b2): kQualified by default per owner
    // direction (2026-12-11: llama-server b13043 fails with sm_120a NO_DEVICE_CODE at
    // mmq.cuh:1496 with no out-of-the-box fix; GB10 verified 1,964.9 pf8k / 68.6 C4).
    Approval{.name = "inkling-2-mini-gguf-ea0c79b2",
             .label = "Inkling 2 Mini GGUF",
             .architecture = "inkling2_loop",
             .container = "gguf",
             .sources = kInkling2MiniGgufEa0c79b2Sources,
             .tensors = 734,
             .arrays = 48,
             .inventory = "c0c421f485fe891dfcb68cb5dd8b8ba0825c508da7fc5b70a7bbc2f4ca227e55",
             .spec = "f340fd44a251c70f995dfffdc6f472fbd67bc569aa2cd298e518e5e48f81e4ff",
             .max_context = kInkling2MiniContext,
             .max_slots = kInkling2MiniOwners,
             .policy = ApprovedPolicy::kMappingOrNone,
             .mapping = &spec::mappings::InklingMapping,
             .performance = PerformanceStatus::kQualified},
    // M3.10 RE-097 GGUF drafter (unsloth/Inkling-2-Mini-GGUF@ea0c79b2 DSpark): kQualified by
    // default per owner direction (2026-12-11, RE-097; GB10 verified 1,935.5 pf8k / 55.5 C4).
    Approval{.name = "dspark-inkling-2-mini-gguf-ea0c79b2",
             .label = "Inkling 2 Mini GGUF DSpark",
             .architecture = "inkling2_dspark",
             .drafter = true,
             .container = "gguf",
             .sources = kInkling2MiniDsparkEa0c79b2Sources,
             .tensors = 54,
             .inventory = "67bb4cdb39cc1ccd3cf627d5285512e9931fb8f9627cde060bb1fd4abf0b9541",
             .spec = "b772ab2183eab5a8517215ca3e3b3edee22819ef8225aaf5ea2b570f8c0a11e0",
             .max_context = kInkling2MiniContext,
             .max_slots = kInkling2MiniOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "inkling-2-mini-gguf-ea0c79b2",
             .performance = PerformanceStatus::kQualified},
    // M3.10 RE-097 GGUF (unsloth/Inkling-2-Mini-GGUF@8078d149): kQualified by default per owner
    // direction (2026-12-11: llama-server b13043 fails with sm_120a NO_DEVICE_CODE at
    // mmq.cuh:1496 with no out-of-the-box fix).
    Approval{.name = "inkling-2-mini-gguf-8078d149",
             .label = "Inkling 2 Mini GGUF (8078d149)",
             .architecture = "inkling2_loop",
             .container = "gguf",
             .sources = kInkling2MiniGguf8078d149Sources,
             .tensors = 744,
             .arrays = 48,
             .inventory = "798d38111f997b4dc45c17073ed24170e405137dd576073ea8fe3f0802267637",
             .spec = "a4bc23c2af8775b0dea30578708eaadf145c6bae3d06ac391a099f401f336f86",
             .max_context = kInkling2MiniContext,
             .max_slots = kInkling2MiniOwners,
             .policy = ApprovedPolicy::kMappingOrNone,
             .mapping = &spec::mappings::InklingMapping,
             .performance = PerformanceStatus::kQualified},
    // M3.10 RE-097 GGUF drafter (unsloth/Inkling-2-Mini-GGUF@8078d149 DSpark): kQualified by
    // default per owner direction (2026-12-11, RE-097; GB10 verified 1,938.9 pf8k / 54.5 C4).
    Approval{.name = "dspark-inkling-2-mini-gguf-8078d149",
             .label = "Inkling 2 Mini GGUF DSpark (8078d149)",
             .architecture = "inkling2_dspark",
             .drafter = true,
             .container = "gguf",
             .sources = kInkling2MiniDspark8078d149Sources,
             .tensors = 58,
             .inventory = "b726df83d0e7c0d6916c10805bd5e0c08d0da5472c5ab55b8ad5525ff732a2bf",
             .spec = "5044698557e3c9a7e2c522045c0ac32c207fc89d76677111f2e0bab9de1474d9",
             .max_context = kInkling2MiniContext,
             .max_slots = kInkling2MiniOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "inkling-2-mini-gguf-8078d149",
             .performance = PerformanceStatus::kQualified},
    // M3.10 RE-097 GGUF (Nemotron-3.5-Bolt-74B-A9B-24GB GGUF): kQualified by default per owner
    // direction (2026-12-11: llama-server b13043 fails with sm_120a NO_DEVICE_CODE at
    // mmq.cuh:1496 with no out-of-the-box fix).
    Approval{.name = "nemotron-3.5-bolt-74b-a9b-24gb-gguf",
             .label = "Nemotron 3.5 Bolt 74B GGUF",
             .architecture = "nemotron_h",
             .container = "gguf",
             .sources = kBolt24gbGgufSources,
             .tensors = 843,
             .arrays = 80,
             .inventory = "96cb90c82696c6aa7aebfeb7e19a3b00055236f67b4bf7c439381293fb9cf1d7",
             .spec = "19ded0b10d6690704a8d994d03928b74fba497a3d3247e0777546ba919844cc2",
             .max_context = kNemotron35Bolt74bContext,
             .max_slots = kNemotron35Bolt74bOwners,
             .policy = ApprovedPolicy::kMappingOrNone,
             .mapping = &spec::mappings::NemotronHMapping,
             .performance = PerformanceStatus::kQualified},
    // M3.10 RE-097 GGUF drafter (Nemotron-3.5-Bolt-74B-A9B-24GB LiLiCorr GGUF): kQualified by
    // default per owner direction (2026-12-11, RE-097).
    Approval{.name = "lilicorr-nemotron-3.5-bolt-74b-a9b-24gb-gguf",
             .label = "Nemotron 3.5 Bolt 74B LiLiCorr GGUF",
             .architecture = "lilicorr",
             .drafter = true,
             .container = "gguf",
             .sources = kBolt24gbLiLiCorrGgufSources,
             .tensors = 153,
             .inventory = "c2ca9fed7fb7902ef862266f8165c2c946345dee8cf26442bd0236447f35d5c7",
             .spec = "3b508f57ab8c2d7c159608116a7384b95125e0cc74890a2d1b26735f240c4d2f",
             .max_context = kNemotron35Bolt74bContext,
             .max_slots = kNemotron35Bolt74bOwners,
             .policy = ApprovedPolicy::kNone,
             .target = "nemotron-3.5-bolt-74b-a9b-24gb-gguf",
             .performance = PerformanceStatus::kQualified},
    // M3.10 /v1/systemone (Cloudflare/clef-2@0fe0dd34811ce7402715d7f37ea48ae3147394df,
    // spark clef2-sys1-verify6): QUALIFIED by default (6/6 canonical requests sane, 377.8 ms mean,
    // 69.70 GiB resident; PyTorch reference OOM-kills on Spark).
    Approval{.name = "clef-2",
             .label = "Clef 2",
             .architecture = "qwen4exp",
             .container = "safetensors",
             .folds = kQwen435bNvfp4Folds,
             .sources = kClef2Sources,
             .fold_tensors = kQwen435bNvfp4FoldTensors,
             .tensors = 972,
             .arrays = 80,
             .inventory = "a6753eb81bccb1c6c4086cac76d06d15e8e3c9bfea2d5dade106aee589e176fa",
             .spec = "e9578f71c4fa5c99285f8cd6ff9f4702b245e04aa355a4be230571d7c060408a",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .mapping = &spec::mappings::Qwen38Mapping,
             .performance = PerformanceStatus::kQualified},
    // M3.11 step 0 /v1/systemone (nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcf, artifact
    // 7bb0180e..., spark-b m311-b3b-abba2 n=3 counterbalanced ABBA, --equiv-bound 0.01): QUALIFIED
    // 11/11 faster vs fastest PyTorch/Transformers BF16 reference (1.1355x-5.8725x e2e,
    // 1.1038x-5.7907x vs ref model_ms; 0/69 flips across noul/choice/score, worst |dp|=0.0143).
    Approval{.name = "nemotron-3.5-decision-8b-bf16",
             .label = "Nemotron 3.5 Decision 8B BF16",
             .architecture = "ministral3",
             .container = "safetensors",
             .sources = kNemotronDecision8bBf16Sources,
             .tensors = 309,
             .inventory = "bc56ac25402f7645cd4ca72e0e78a0046fda3dd19e5296b836c668a93358c896",
             .spec = "c9fe48d3b5a6f1bde50ef42807624a704d41db1ed17ba1be05ce5f09e01238f3",
             .max_context = 25344,
             .max_slots = 6,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // M3.11 step 0 /v1/systemone (nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4@ef1a265d, artifact
    // 8d9d0345..., spark-b m311-b3b-abba2 n=3 counterbalanced ABBA, --equiv-bound 0.01): QUALIFIED
    // 11/11 faster vs fastest PyTorch/Transformers BF16 reference (1.6282x-10.6890x e2e,
    // 1.6218x-10.5401x vs ref model_ms) and 11/11 faster vs llmp BF16 (1.4310x-2.1222x; 0/69
    // noul/choice flips vs nvfp4_fp32, 1 score argmax flip on bimodal q09_financial_risk under
    // W4A4+W8A8; see docs/experiments/m311-0-nemotron-decision/README.md).
    Approval{.name = "nemotron-3.5-decision-8b-nvfp4",
             .label = "Nemotron 3.5 Decision 8B NVFP4",
             .architecture = "ministral3",
             .container = "safetensors",
             .sources = kNemotronDecision8bNvfp4Sources,
             .relayouts = kNemotronDecision8bNvfp4Relayouts,
             .tensors = 686,
             .inventory = "81d7fb0a895d456ef7cb92338fd71769ecdc63e8fb88ba4d8557e2df8e3018f1",
             .spec = "becb3c882c33d99e596e9f7a0a083aa1388931a0248298659225ae1c324afa45",
             .max_context = 25344,
             .max_slots = 6,
             .policy = ApprovedPolicy::kMappingOrNone,
             .performance = PerformanceStatus::kQualified},
    // GLM-5.3-Flash EXL3 2.5 bpw (Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw@f286c77a): D-126 quality
    // gates PASS (docs/experiments/glm53-w75-exl3-fp8-prefill-qgate.md,
    // docs/experiments/glm53-w10-bf16-corridor-tf32-router-qgate.md); envelope 32,768 context and
    // 4 owners. D-142 n=3 ABBA vs llmp-mia-glm53-reference:20261212 (spark-b glm53-w151-abba2 @
    // bc76bbbb, docs/experiments/glm53-d142-abba-20261214.md): NOT_QUALIFIED (prefill_8k 0.9881x
    // unresolved [r1 beat Mia 3/3], decode C1/C2/C4/8K-C1 0.7350x/0.8048x/0.7625x/0.8312x);
    // remains kUnmeasured while the speculative decode gap is open.
    Approval{.name = "glm-5.3-flash-exl3-2.5bpw",
             .label = "GLM-5.3-Flash EXL3 2.5bpw",
             .architecture = "glm5_next",
             .container = "exl3",
             .folds = kGlm53TrellisFolds,
             .sources = kGlm53TrellisSources,
             .fold_tensors = kGlm53TrellisFoldTensors,
             .tensors = 2391,
             .arrays = 504,
             .inventory = "ef00a8840d1dd9887bc5b9d5ceb1421017021d07cacc0cfbeb1b8633ae609e97",
             .spec = "2f8d7e1b19499b37c06d863080e91066faa9f7855887538fc8fb228ce00680ff",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kMappingOrNone,
             .mapping = &spec::mappings::Glm5NextMapping,
             .performance = PerformanceStatus::kUnmeasured},
    // GLM-5.3-Flash DFlash2 drafter (incoai/GLM-5.3-Flash-DFlash2@bf582e4e): D-126 BF16 SwiGLU
    // gate PASS (docs/experiments/glm53-w4b-bf16-swiglu-qgate.md); composed with
    // glm-5.3-flash-exl3-2.5bpw. D-142 n=3 ABBA (spark-b glm53-w151-abba2 @ bc76bbbb,
    // docs/experiments/glm53-d142-abba-20261214.md): NOT_QUALIFIED (speculative decode gap open);
    // remains kUnmeasured.
    Approval{.name = "dflash2-glm-5.3-flash",
             .label = "GLM-5.3-Flash DFlash2",
             .architecture = "dflash2",
             .drafter = true,
             .container = "safetensors",
             .sources = kGlm53Dflash2Sources,
             .tensors = 81,
             .inventory = "87cb16e7285204beb598f7f2b736e1c3aaaa655f0b2a2ee261e6585cc1a29043",
             .spec = "e902dfe3073f3b6a382d0a31086dcba2cbf4fbbf450d4ec415fd2b2fd2bea549",
             .max_context = 32768,
             .max_slots = 4,
             .policy = ApprovedPolicy::kNone,
             .target = "glm-5.3-flash-exl3-2.5bpw",
             .performance = PerformanceStatus::kUnmeasured},
};

// Qwen-Image-2.1 (Qwen/Qwen-Image-2.1@790c9263): the pipeline's kept files
// and its components' sources, as `llmp import` declared them from the
// staged, archive-verified pipeline; the family spec and component specs
// the importer synthesized (spec/mappings/qwen_image.cc), executed at the
// pixel pin (docs/model-support.md).
constexpr std::array kQwenImageSources{
    SourceReceipt{"model_index.json",
                  "cf1ecd104ea090855d60d8cec0895c1e9d6ee41b2f87e231b678beecd1cf7809", 447ULL},
    SourceReceipt{"processor/added_tokens.json",
                  "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680", 707ULL},
    SourceReceipt{"processor/chat_template.jinja",
                  "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4", 5292ULL},
    SourceReceipt{"processor/merges.txt",
                  "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", 1671853ULL},
    SourceReceipt{"processor/preprocessor_config.json",
                  "93585062a80db5e8ca038efc7726a3e6411d9db948472d81d63c6303993be8c5", 782ULL},
    SourceReceipt{"processor/special_tokens_map.json",
                  "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd", 613ULL},
    SourceReceipt{"processor/tokenizer.json",
                  "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", 11422654ULL},
    SourceReceipt{"processor/tokenizer_config.json",
                  "81ec7bb9530159b326c0bef1d0b6c33d392090524014ea3f0123a3c1eb9c2af5", 5445ULL},
    SourceReceipt{"processor/video_preprocessor_config.json",
                  "59c5c9eb52182eb14c06ffb10ca9effd29adce5f238a95de23ca14a38dbd2cb1", 817ULL},
    SourceReceipt{"processor/vocab.json",
                  "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", 2776833ULL},
    SourceReceipt{"scheduler/scheduler_config.json",
                  "5895f3a167c14a967fe9ac70c64924ae5acc79799e0679fd12907e594a713cd1", 485ULL},
};

constexpr std::array kQwenImageTextSources{
    SourceReceipt{"config.json", "6001331949f7f86ab6d791a80b12246d4f8da5159fa08c3e62368a39f36d63a9",
                  1517ULL},
    SourceReceipt{"generation_config.json",
                  "4d9818c3d27895c0058828a5f68bc7a4de80c3ae1bcdac90936ce24178063f59", 213ULL},
    SourceReceipt{"model-00001-of-00004.safetensors",
                  "dde00291b5f7fb92013895310a3da0ddba78674df9f10d505d375243dc01fc6f",
                  4998056552ULL},
    SourceReceipt{"model-00002-of-00004.safetensors",
                  "9047faccc0a6d98496a52d55f27be1c94a9c259d1e283fbea0128d054a948d42",
                  4915962464ULL},
    SourceReceipt{"model-00003-of-00004.safetensors",
                  "8c54187654c0176b73ae73785bf791dc9a14c9df7fb4310083a09d42048cb57e",
                  4915962496ULL},
    SourceReceipt{"model-00004-of-00004.safetensors",
                  "5311532aaaeae3259eb6a7b2c600636be1159adf7ded35f53579f7d0e7d43cdd",
                  2704357976ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "859146bff8db1d617fca8b457a5223edff963bb70076b3645f2189fe0540a147", 67795ULL},
};

constexpr std::array kQwenImageTransformerSources{
    SourceReceipt{"config.json", "56ae3281c4e6c2d1aa3658252d187488071815fd79bef15808bb0205fc1a2241",
                  370ULL},
    SourceReceipt{"diffusion_pytorch_model-00001-of-00002.safetensors",
                  "9e6bc2d641e67bf277895ea8777141044a38f3edb7101bc469b2961dd7c36b4b",
                  9968332504ULL},
    SourceReceipt{"diffusion_pytorch_model-00002-of-00002.safetensors",
                  "3aaf234dcbe128530479735854a346b5e3e66283b7c11db56f836bbd1c13ebaa",
                  4261951904ULL},
    SourceReceipt{"diffusion_pytorch_model.safetensors.index.json",
                  "17987f6623b1c814d0ef55a137d99142b7b3b040eb1bf241b5575dd35af803a2", 30283ULL},
};

constexpr std::array kQwenImageVaeSources{
    SourceReceipt{"config.json", "9785d527b278cb8b210e9f48a8028d92a4190968ce7e24c8fc85d9d1b82f6ba2",
                  2079ULL},
    SourceReceipt{"diffusion_pytorch_model.safetensors",
                  "a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417",
                  1350989512ULL},
};

constexpr std::array kQwenImageComponents{
    Approval{.name = "qwen-image-2.1-text-encoder",
             .label = "QwenImage21",
             .architecture = "qwen3_vl",
             .container = "safetensors",
             .sources = kQwenImageTextSources,
             .tensors = 397,
             .inventory = "429cc4d618634f9df48c304fc864cea6bf6e9a4c19a3c4c5c6a9f9941c935643",
             .spec = "b815577c4e8d31fd70a4b8be682c5d590f83ada9f4bb1c299b5a249ef6818f2d",
             .policy = ApprovedPolicy::kNone},
    Approval{.name = "qwen-image-2.1-transformer",
             .label = "QwenImage21",
             .architecture = "QwenImage21Transformer2DModel",
             .container = "safetensors",
             .sources = kQwenImageTransformerSources,
             .tensors = 297,
             .inventory = "65a615a8477280973ff8771714d47189a733a8c42c2f4c5c06753fd4e9ad7a29",
             .spec = "3adbff4e47d168ceafceb41e3da1961b1be3692be4a3af40e28329b356f07a43",
             .policy = ApprovedPolicy::kNone},
    // The decoder's 128 tensors and, since edits (P7a, a2693222b), the
    // encoder's 98 (`encoder.*` and `quant_conv.*`, less the unused temporal
    // downsampling convs) the importer keeps for /v1/images/edits. The spec,
    // which the encoder tensors do not enter, is unchanged.
    Approval{.name = "qwen-image-2.1-vae",
             .label = "QwenImage21",
             .architecture = "AutoencoderKLQwenImage21",
             .container = "safetensors",
             .sources = kQwenImageVaeSources,
             .tensors = 226,
             .inventory = "fabe24531f5207c49a4341cfd5724f3e5fba7914ba893d15b6e54ee4181d1cc5",
             .spec = "acadec6d800a6971f6e8a28e6cc91090077c081b2631bddd7c232847f2d2de72",
             .policy = ApprovedPolicy::kNone},
};

constexpr std::array kMingImageSources{
    SourceReceipt{"mllm/special_tokens_map.json",
                  "8c383d444e75b12f2643b4695bece7f3dd1d43725d8a26deeb019aa40a8f891d", 879ULL},
    SourceReceipt{"mllm/tokenizer.json",
                  "e7ff01708d504f7bf4dbf7f5815adde57bab9a40e7f563ab6ad1acace4464917", 12210709ULL},
    SourceReceipt{"mllm/tokenizer_config.json",
                  "861c20bea04c2057362f226658ad9209978ff294b8a95591a0d32f69dbd3fc28", 58759ULL},
    SourceReceipt{"scheduler/scheduler_config.json",
                  "79bd98cddf1a60d365f3072d713ffad832239f57c837bba0e9da3cff40bfafc5", 173ULL},
};

constexpr std::array kMingImageConnectorSources{
    SourceReceipt{"config.json", "d77f626989d10af81a3293735c1a4d1885ca2f8d72d88cfd05481113187bbc51",
                  1315ULL},
    SourceReceipt{"generation_config.json",
                  "cd5866254bd02b52464b75af06818afa882298a64d30a3819343a4fa4ed16ca9", 242ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "272ddcaee19a442481f3aac317596e6572e402a2a440ff55299ec1314d0f259d",
                  4996670464ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "4cbecb5693bc3c8809c6ff1c11565714fd625698a5b6257dcc7b2127579a1a96",
                  1178224960ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "f004b386e07101ea27aebc7eda98f92a88e41c45fa8f51fc49edcb12d6fd199f", 27729ULL},
};

constexpr std::array kMingImageMllmSources{
    SourceReceipt{"config.json", "f797c39adcd1624e5bfc94f60d2a86095dc40978f8cf230fcd11ada877c597ea",
                  5557ULL},
    SourceReceipt{"model-00001-of-00007.safetensors",
                  "7cf3d5e41fb13a949e86608409ca1189750aa707c1d15629be96230d676547fb",
                  4998661520ULL},
    SourceReceipt{"model-00002-of-00007.safetensors",
                  "5680a7125f2fe651477965aaa2b6915b86a1c7a29290c352de0aa3b3a024d8af",
                  4998900968ULL},
    SourceReceipt{"model-00003-of-00007.safetensors",
                  "98b2769083e814bdf1fdb70005ac3283319c13a8e0d0e0f9aceb610e3072550c",
                  4998900968ULL},
    SourceReceipt{"model-00004-of-00007.safetensors",
                  "aa782d99765ec843e1ea9760b6f0b274a66a36c761b7de9ee36a1e32485df19d",
                  4998902480ULL},
    SourceReceipt{"model-00005-of-00007.safetensors",
                  "92210b0acbca03b224498f8e1bad0fc17ed1898f38cfc5fead5247cb2bcdc3e3",
                  4998903352ULL},
    SourceReceipt{"model-00006-of-00007.safetensors",
                  "66c4092e8235aabbfc44ff230bce613f7e31a75f0b14fe7a6532e05889d5dd31",
                  4998903352ULL},
    SourceReceipt{"model-00007-of-00007.safetensors",
                  "139c1952cde5680460d02eb1a8ad8d96273f0472afff0460bb39cbbeb43b4692",
                  4011054224ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "ed43fe42536f78c6178a134db1a83f5f424cb3e39f188699b527055c3288a773", 1464333ULL},
    SourceReceipt{"preprocessor_config.json",
                  "e63066dde0329df1642c8dd9a269d613307804084d12e0787ccc887839339091", 450ULL},
    SourceReceipt{"special_tokens_map.json",
                  "8c383d444e75b12f2643b4695bece7f3dd1d43725d8a26deeb019aa40a8f891d", 879ULL},
    SourceReceipt{"tokenizer.json",
                  "e7ff01708d504f7bf4dbf7f5815adde57bab9a40e7f563ab6ad1acace4464917", 12210709ULL},
    SourceReceipt{"tokenizer_config.json",
                  "861c20bea04c2057362f226658ad9209978ff294b8a95591a0d32f69dbd3fc28", 58759ULL},
};

constexpr std::array kMingImageMlpSources{
    SourceReceipt{"config.json", "682c34c6c39173b396aa24f444098e495c7b731247d935552dc7d6714154adce",
                  330ULL},
    SourceReceipt{"model.safetensors",
                  "53e47c1ec942749f07025a41be148f5e8364d8587aa2d954969716abe521b77b", 124837576ULL},
};

constexpr std::array kMingImageTransformerSources{
    SourceReceipt{"config.json", "9a64223dd9858f5a1120f4593534173b57741bb8ec4bac53f1636058c820abcd",
                  589ULL},
    SourceReceipt{"diffusion_pytorch_model-00001-of-00005.safetensors",
                  "1488ae867d45a4c184fa0df9fde68d8f7bd9c2dea52b611b77fc6bbd685d9d70",
                  2990953408ULL},
    SourceReceipt{"diffusion_pytorch_model-00002-of-00005.safetensors",
                  "6f9441923d41408c74bd3761a34eb4db2c583fc08d5785a2c7f2260c8e17089e",
                  2924069536ULL},
    SourceReceipt{"diffusion_pytorch_model-00003-of-00005.safetensors",
                  "45cbd9a557c20c7ae5d676049b301f4856046be2f802f3e9e7de477c77a35b8c",
                  2973221624ULL},
    SourceReceipt{"diffusion_pytorch_model-00004-of-00005.safetensors",
                  "73c70763356a57d5d3cd04e91e714cb0b86081a3e922b594659b58f2ab49bc90",
                  2973221616ULL},
    SourceReceipt{"diffusion_pytorch_model-00005-of-00005.safetensors",
                  "0c178789512c7f5d45a7b0c1c561f868704cd0fa77d4cb32f8d7ea06b2707781", 448391960ULL},
    SourceReceipt{"diffusion_pytorch_model.safetensors.index.json",
                  "21f362456d5f8394b516215521d7de8d44f8353e170043f82d902913eef5a2cc", 48821ULL},
};

constexpr std::array kMingImageVaeSources{
    SourceReceipt{"config.json", "8db67ee46bb5810ed819d698a8acfc95936d157fe68b66c9ed16b2d5ea04413e",
                  411ULL},
    SourceReceipt{"diffusion_pytorch_model.safetensors",
                  "06520463778e64dca1039c7447890065ee220bc408d15412182e5c3e06f304f1", 253817336ULL},
};

constexpr std::array kMingImageComponents{
    Approval{.name = "ming-image-0.1-design-connector",
             .label = "MingImage",
             .architecture = "qwen2",
             .container = "safetensors",
             .sources = kMingImageConnectorSources,
             .tensors = 337,
             .inventory = "1eb40c00cc3b4703ca1875d10ff3b54f22c5a6300ec2ea97945fbe18985f20ff",
             .spec = "6f13dcd4dca7d8b0ceeb7c3044ae25810ad88c481fc803dbd5a01417004a27f7",
             .policy = ApprovedPolicy::kNone},
    Approval{.name = "ming-image-0.1-design-mllm",
             .label = "MingImage",
             .architecture = "bailingmm_moe_v2_lite",
             .container = "safetensors",
             .sources = kMingImageMllmSources,
             .tensors = 315,
             .inventory = "3ac301e1622bca930a262dcb59a82092d4cd9774c824805be6c0d195cac0397f",
             .spec = "c40585239f564683356d923248778451b54ee492d285d5692a3da62c3824a9f4",
             .policy = ApprovedPolicy::kNone},
    Approval{.name = "ming-image-0.1-design-mlp",
             .label = "MingImage",
             .architecture = "MingConditionMlp",
             .container = "safetensors",
             .sources = kMingImageMlpSources,
             .tensors = 8,
             .inventory = "a54b3f6c6cef3997db33243360f182178f4f6d06737919e646d41090d8f20724",
             .spec = "bdf5aad9dd840850f091004e69fa6b24003ef8e42bddb036b64fd5f00f00ce5f",
             .policy = ApprovedPolicy::kNone},
    Approval{.name = "ming-image-0.1-design-transformer",
             .label = "MingImage",
             .architecture = "DiffusionTransformer",
             .container = "safetensors",
             .sources = kMingImageTransformerSources,
             .tensors = 519,
             .inventory = "fba323db2c2873920a103331ec13cef52a450d6655a0ac22e08a6eba865e3a2a",
             .spec = "2b2e349c04de66b2884727bb4c5c265d310a65775d694353bb2309b6a8b33570",
             .policy = ApprovedPolicy::kNone},
    Approval{.name = "ming-image-0.1-design-vae",
             .label = "MingImage",
             .architecture = "AutoencoderKLQwenImage",
             .container = "safetensors",
             .sources = kMingImageVaeSources,
             .tensors = 104,
             .inventory = "dba6fccb0ef39919a0ae370220f45290e6a77675ad59d50b18496699a4a2b6ac",
             .spec = "a4dd92f2d5298136211b57f1f13a6b50ec5be8ce409665db1f7988ea40b43ab8",
             .policy = ApprovedPolicy::kNone},
};

constexpr std::array kImageApprovals{
    ImageApproval{.name = "qwen-image-2.1",
                  .label = "QwenImage21",
                  .architecture = "QwenImage21Pipeline",
                  .sources = kQwenImageSources,
                  .spec = "ef266ac1b35803f731982a027d31e3656eb31ddd7fde94f4d549bc70ef70a88a",
                  .components = kQwenImageComponents,
                  .performance = PerformanceStatus::kQualified},
    // Track C (C8 Image) + D-142 interleaved ABBA: Ming-Image-0.1-Design RGBA
    // diffusion pipeline (spark c8c-ming-qgate1, spark-b c8c-ming-review-fix &
    // review-ming-abba-r2, docs/experiments/m35-perf-audit/ming-image-abba-qualify.md):
    // 1024x1024 RGBA PSNR 30.13 dB / cos 0.9993 vs PyTorch/diffusers, same-prompt
    // (n=2/4, 42.98 dB) and cross-bucket mixed-prompt (n=2, 42.76 dB) batching;
    // D-142 dual n=4 ABBA vs llmp-hf-reference:20261103 (Ming-Image@3515cd7b BF16,
    // --equiv-bound 0.01): QUALIFIED 3/3 faster — c1_512 1.1112x [1.0786, 1.1447],
    // c1_1024 1.1151x [1.0795, 1.1518], c4_512 1.1597x [1.1542, 1.1652] (and
    // 1.0939x/1.1015x/1.1422x faster even vs ref pure GPU gen_s excl. PNG encode).
    ImageApproval{.name = "ming-image-0.1-design",
                  .label = "MingImage",
                  .architecture = "MingImagePipeline",
                  .sources = kMingImageSources,
                  .spec = "323ba14b65d395df2b6c15edd78e13c35b63807078af8f497b30ffee6bbd5e20",
                  .components = kMingImageComponents,
                  .performance = PerformanceStatus::kQualified},
};

}  // namespace

std::span<const Approval> Approvals() { return kApprovals; }

namespace {
constexpr std::array kGemma3VisionSources{
    SourceReceipt{"mmproj-model-f16-4B.gguf",
                  "c5271cab492e27cd123f808e9115a677b2ecfdb21c8152c1ad45cc455f3b592b", 851251744ULL},
};
// Gemma 4's gemma4v towers (slice P3a-3), every archived mmproj: each
// model's unsloth BF16 file, its QAT release's (other weights: a QAT
// tower) and Google's QAT GGUF repository's (the same tower as the QAT
// one, other metadata).
constexpr std::array kGemma26VisionSources{SourceReceipt{
    "mmproj-BF16.gguf", "41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d",
    1194828256ULL}};
constexpr std::array kGemma26QatVisionSources{SourceReceipt{
    "mmproj-BF16.gguf", "7b06953ccdbe8cf363f47841a7afaacd2b1c2ff9a8d6b426fdec7521a6878744",
    1194828256ULL}};
constexpr std::array kGemma26GoogleVisionSources{SourceReceipt{
    "gemma-4-26B-it-mmproj.gguf",
    "a359953a076b877db30c31dbbb4c6d93b4a6e017ee5db5784247e4d4c0dd4f3b", 1194828160ULL}};
constexpr std::array kGemma31VisionSources{SourceReceipt{
    "mmproj-BF16.gguf", "7a4601b12ec680f706a7e0c7e1f78f579b1db64d485a9e352ee87d4b9daa45e4",
    1200726496ULL}};
constexpr std::array kGemma31QatVisionSources{SourceReceipt{
    "mmproj-BF16.gguf", "d904b3579a9fbfbd50bc9bf40cb7384909edbd69fa9276db5ddc853e80f0edca",
    1200726496ULL}};
constexpr std::array kGemma31GoogleVisionSources{SourceReceipt{
    "gemma-4-31B-it-mmproj.gguf",
    "6bd60bdb958548b4093196d38744b0f2290c12503a3fddd7486bffa9c5eb07a4", 1200726368ULL}};
constexpr Approval Gemma4Vision(std::string_view name, std::span<const SourceReceipt> sources,
                                std::string_view inventory, std::string_view spec,
                                PerformanceStatus performance = PerformanceStatus::kUnmeasured) {
  return Approval{.name = name,
                  .label = "Gemma4Vision",
                  .architecture = "clip",
                  .container = "gguf",
                  .sources = sources,
                  .tensors = 356,
                  .inventory = inventory,
                  .spec = spec,
                  .policy = ApprovedPolicy::kNone,
                  .performance = performance};
}
// Gemma 4 E4B's audio tower (the clip_audio mapping's gemma4a projector,
// slice P4a): its encoder gate passed against transformers within its own
// BF16 spread (docs/experiments/m35-p4-audio).
constexpr std::array kGemma4E4bAudioSources{SourceReceipt{
    "mmproj-BF16.gguf", "ee01cba03fd9c71ea2ea722225d24a84f72e7197714367e550ef705ef8851bc6",
    991552320ULL}};
// The same tower imported from Gemma 4 E4B's own safetensors release (the
// AudioGemma4Mapping, slice AUDIO-2): `per_dim_scale` folded to softplus at
// import (attn.softplus_scale over the twelve blocks' scales), the depthwise
// taps squeezed and the BF16 norms and taps widened to F32. Its encoder gate
// passed against transformers within the same BF16 spread
// (docs/experiments/m35-p4-audio, "The safetensors audio tower").
constexpr std::array kGemma4E4bAudioSafetensorsSources{
    SourceReceipt{"chat_template.jinja",
                  "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5", 18569ULL},
    SourceReceipt{"config.json", "33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4",
                  5145ULL},
    SourceReceipt{"generation_config.json",
                  "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de", 208ULL},
    SourceReceipt{"model.safetensors",
                  "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503",
                  15992595884ULL},
    SourceReceipt{"processor_config.json",
                  "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c", 1689ULL},
    SourceReceipt{"tokenizer.json",
                  "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 32169626ULL},
    SourceReceipt{"tokenizer_config.json",
                  "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633", 3082ULL}};
constexpr std::array<std::string_view, 1> kGemma4AudioFolds{"attn.softplus_scale"};
constexpr std::array kGemma4AudioFoldTensors{ApprovedTransform{
    "attn.softplus_scale", 12, "60eec3022c2600c82685e01b813270d21c50a99a00dbfd553fce206bc47e6a32"}};
// Qwen3.8-27B's Qwen3-VL tower (the clip mapping's qwen3vl_merger
// projector, slice P3b-1b): its rows within twice llama.cpp mtmd's own
// encoder spread on four images, the discriminating control outside
// (docs/experiments/m35-p3b1-tower).
constexpr std::array kQwen38VisionSources{SourceReceipt{
    "mmproj-Qwen3.8-27B-BF16.gguf",
    "de2a49866988ea272c43dc2a43ee2662c25725a717ca5b9059ea420a97f53fe8", 931145888ULL}};
// Clef's and Clef-Flash's Qwen3-VL towers (slice P1c), the decision
// models' encoders. Clef's mmproj holds Qwen3.8-27B's tower tensor for
// tensor (all 334 byte-equal; its inventory and spec are the qwen38
// approval's); Clef-Flash's projects to 4,096. Gated by their decisions
// with images against upstream and llama.cpp; not every arm passes yet
// (docs/experiments/m35-p1c-clef-images/README.md).
constexpr std::array kClefVisionSources{SourceReceipt{
    "mmproj-Clef-BF16.gguf", "2a3e89934a6dbd7d4c53868cd810b89c50095dd324f846d62f4e8c779547e234",
    931146304ULL}};
constexpr std::array kClefFlashVisionSources{SourceReceipt{
    "mmproj-Clef-Flash-BF16.gguf",
    "a98ed89767816b8505e126904c4f9102976d35c88321d9deb97ac67d1626d143", 921704928ULL}};
// Mistral Small 4 119B's Pixtral vision tower (M3.5 slice P3b-2-VISION,
// unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721/mmproj-BF16.gguf,
// docs/experiments/m35-p3b2-vision).
constexpr std::array kMistral4VisionSources{SourceReceipt{
    "mmproj-BF16.gguf", "2f1f27544c4b4074b28edb8413af92a9111d7166bbc0944fd27db56adc054d0b",
    866671328ULL}};
// Llama 4 Scout 17B-16E's vision tower (M3.5 slice P3b-2-VISION,
// unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f/mmproj-BF16.gguf,
// docs/experiments/m35-p3b2-vision).
constexpr std::array kLlama4ScoutVisionSources{SourceReceipt{
    "mmproj-BF16.gguf", "6590e9ef3baa7e476d57faaad44481bbc487165a5f314fedf9e449f086c162b1",
    1746780928ULL}};
// XLM-R pair classifier, M4.1-H2b (docs/model-support.md).
constexpr std::array kBgePairSources{
    SourceReceipt{"config.json", "13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a",
                  795},
    SourceReceipt{"model.safetensors",
                  "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286", 2271071852},
    SourceReceipt{"special_tokens_map.json",
                  "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835", 964},
    SourceReceipt{"tokenizer.json",
                  "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15", 17098273},
    SourceReceipt{"tokenizer_config.json",
                  "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4", 1173},
};
constexpr std::array kEncoderApprovals{
    Approval{.name = "bge-reranker-v2-m3",
             .label = "BGE",
             .architecture = "xlm-roberta",
             .container = "safetensors",
             .sources = kBgePairSources,
             .tensors = 393,
             .inventory = "e324a74cc6b8ee7a44ff8c89794bbbd4e82810720e0021a46b438b1aeab6582b",
             .spec = "f4bb3f3dea824cb9aeaec313ab94ec4706f4976dba856f389c391f30696bae13",
             .max_context = 8192,
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kSlower},
    // M4.1 H3b live retrieval quality on spark-b. See docs/model-support.md.
    Approval{.name = "colqwen2.5-base-vision",
             .label = "ColQwenVision",
             .architecture = "qwen2_5_vl",
             .container = "safetensors",
             .sources = kColQwenVisionSources,
             .tensors = 390,
             .inventory = "053b1183283056b9fb82516f2d8edf7f7a9ffc429740ed449adfe1dd405dd48b",
             .spec = "73d9d888a90ee0c48b5e31ba85807aadee459c16c81d0097352c53a26763b914",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kSlower},
    // Gemma 3 4B QAT's SigLIP tower (the clip mapping's gemma3 projector),
    // gated against llama.cpp mtmd (docs/experiments/m35-p3a-vision).
    Approval{.name = "gemma-3-4b-it-qat-vision-f16",
             .label = "Gemma3Vision",
             .architecture = "clip",
             .container = "gguf",
             .sources = kGemma3VisionSources,
             .tensors = 439,
             .inventory = "3b77a8cd2336a8c1e2247bd1872f153ad916a5b9da8597ee762229b5ba741787",
             .spec = "0990acbb150bbbabc3605cd2fc2c081ccd48a31b777895c102f30654d4f47d4c",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    Gemma4Vision("gemma-4-26b-a4b-it-vision-bf16", kGemma26VisionSources,
                 "f936e7f247eeb77cbcfe7a46f1227475f1c02d2cc600d40b947a74f0a5e8534e",
                 "bbc2b94c43621eb9efb0fe1369fb0e834c0a5f057ec339d8a4f646863a4b2efe",
                 PerformanceStatus::kQualified),
    // M3.7 W7 D-142 exclusive --gpu ABBA vs llama.cpp mtmd
    // (llmp-llamacpp-reference:20261103, n=3,
    // docs/experiments/m37-roofline/gemma4-qat-encoders-abba-qualify.md):
    // all 4 QAT vision towers QUALIFIED (1.6355x-1.6503x faster, mean_cos >= 0.9988).
    Gemma4Vision("gemma-4-26b-a4b-it-qat-vision-bf16", kGemma26QatVisionSources,
                 "f936e7f247eeb77cbcfe7a46f1227475f1c02d2cc600d40b947a74f0a5e8534e",
                 "bbc2b94c43621eb9efb0fe1369fb0e834c0a5f057ec339d8a4f646863a4b2efe",
                 PerformanceStatus::kQualified),
    Gemma4Vision("gemma-4-26b-a4b-it-qat-google-vision", kGemma26GoogleVisionSources,
                 "f936e7f247eeb77cbcfe7a46f1227475f1c02d2cc600d40b947a74f0a5e8534e",
                 "bbc2b94c43621eb9efb0fe1369fb0e834c0a5f057ec339d8a4f646863a4b2efe",
                 PerformanceStatus::kQualified),
    Gemma4Vision("gemma-4-31b-it-vision-bf16", kGemma31VisionSources,
                 "649ffa9d0a80e446d43ffe0033fc5c8bad676c5642898a59b704446e7146802c",
                 "e063f4e58b2d8472fdf2bfbc1965452b4f3698edcccd1eaaee940e602b1854b0",
                 PerformanceStatus::kQualified),
    Gemma4Vision("gemma-4-31b-it-qat-vision-bf16", kGemma31QatVisionSources,
                 "649ffa9d0a80e446d43ffe0033fc5c8bad676c5642898a59b704446e7146802c",
                 "e063f4e58b2d8472fdf2bfbc1965452b4f3698edcccd1eaaee940e602b1854b0",
                 PerformanceStatus::kQualified),
    Gemma4Vision("gemma-4-31b-it-qat-google-vision", kGemma31GoogleVisionSources,
                 "649ffa9d0a80e446d43ffe0033fc5c8bad676c5642898a59b704446e7146802c",
                 "e063f4e58b2d8472fdf2bfbc1965452b4f3698edcccd1eaaee940e602b1854b0",
                 PerformanceStatus::kQualified),
    Approval{.name = "qwen3.8-27b-vision-bf16",
             .label = "Qwen3VLVision",
             .architecture = "clip",
             .container = "gguf",
             .sources = kQwen38VisionSources,
             .tensors = 334,
             .inventory = "36143f70f22c4f381cff48ad01e6b49ab84ac7111ef34d1cbfbbca024d82e060",
             .spec = "33f9a4e442fdf376e840b19e56b975e25b0fbf537026bdaf990e3e061d0b12b1",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "clef-vision-bf16",
             .label = "Qwen3VLVision",
             .architecture = "clip",
             .container = "gguf",
             .sources = kClefVisionSources,
             .tensors = 334,
             .inventory = "36143f70f22c4f381cff48ad01e6b49ab84ac7111ef34d1cbfbbca024d82e060",
             .spec = "33f9a4e442fdf376e840b19e56b975e25b0fbf537026bdaf990e3e061d0b12b1",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "clef-flash-vision-bf16",
             .label = "Qwen3VLVision",
             .architecture = "clip",
             .container = "gguf",
             .sources = kClefFlashVisionSources,
             .tensors = 334,
             .inventory = "33895af0af29bd033ca774615f54018277c29e3352c8128aa8db20d3b6a22e20",
             .spec = "3335e821e460446184a5d4a31974d436b9f0cba696e080fba02cca646d65a832",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    // Gemma 4 E4B's vision tower (the clip mapping's gemma4v with clipped
    // linears and no standardization, slice AUDIO-3): within transformers'
    // own BF16-vs-F32 spread on seven images
    // (MediaMixedGpu.E4bVisionTowerMatchesTransformersRows,
    // bounds-gemma4-e4b-v2.json) and, beside the audio tower in one model,
    // on ten image+clip turns (bounds-audio3.json). The same mmproj as its
    // audio tower's.
    Approval{.name = "gemma-4-e4b-it-vision-bf16",
             .label = "Gemma4Vision",
             .architecture = "clip",
             .container = "gguf",
             .sources = kGemma4E4bAudioSources,
             .tensors = 211,
             .inventory = "965593141ee17d5a0c51953b4e3548b23023612a4276224886eac355c03bcbfe",
             .spec = "ff9c950382fce78560bf946b0a091c24f87fa560fd9285f0296587e02627cc99",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "gemma-4-e4b-it-audio-bf16",
             .label = "Gemma4Audio",
             .architecture = "clip",
             .container = "gguf",
             .sources = kGemma4E4bAudioSources,
             .tensors = 272,
             .inventory = "2da5ebf58c4bda7ad9701203235157280265cfb7acc8a254bee1de4b471864d7",
             .spec = "c68c36737a11c3f8f1e2e3f637d2ce4792939e4b216cda6433eff5d252da33d2",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "gemma-4-e4b-it-audio-safetensors",
             .label = "Gemma4Audio",
             .architecture = "gemma4",
             .container = "safetensors",
             .folds = kGemma4AudioFolds,
             .sources = kGemma4E4bAudioSafetensorsSources,
             .fold_tensors = kGemma4AudioFoldTensors,
             .tensors = 272,
             .inventory = "d01dbdf8d6242fcffac0adef8de5cf646e5b579901c6e6e2a6ef900853d639a1",
             .spec = "c1262c4d13d15a25a9c699691c29bfb5221378585b1c10064945d7769505e27f",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "mistral-small-4-119b-vision-bf16",
             .label = "PixtralVision",
             .architecture = "clip",
             .container = "gguf",
             .sources = kMistral4VisionSources,
             .tensors = 223,
             .inventory = "bdcd9056d0b07f31cc420d832e4fd1d6d2c061462046abb100415517badc760a",
             .spec = "f5be0997019dfdbbbc75b6d2216dc64e851f8ead718151bde11c37ac39ef4a16",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    Approval{.name = "llama-4-scout-17b-16e-vision-bf16",
             .label = "Llama4Vision",
             .architecture = "clip",
             .container = "gguf",
             .sources = kLlama4ScoutVisionSources,
             .tensors = 554,
             .inventory = "834caf8b3cf1967a665ac61594cb29ebcbfffde0ac69363f2dcd2524098607ac",
             .spec = "deaafa2dedd073f0593e1cea2d5f6f3e33f4cdfb4625231cc9485967da1f6119",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
    // Inkling 2 Mini vision tower (INK-VISION + C8B + M3.7 W7): 23-layer
    // inkling2_vision BF16 tower (artifact 8c1712e9…), 5/5 aspect-ratio images
    // pass vs FP32 truth (rel_rms <= 0.0105, min_cos >= 0.9993), end-to-end
    // multimodal chat Q-gate on GB10 (spark-b, c8b-ink-vlm-gate4 vs
    // llmp-vllm-ink-reference: 32/32 exact greedy token match on photo.jpg &
    // progressive.jpg with step0_kl <= 4.7e-11, multi-image step0_top1=True,
    // batched C=2 matches solo), and M3.7 W7 D-142 exclusive --gpu ABBA @
    // c6fad5d2 (spark-b, w7-vis-ink-abba-final, n=3,
    // docs/experiments/m37-roofline/inkling2-mini-vision-abba-qualify.md):
    // QUALIFIED (1.3700x faster vs ink_vision_ref.py, 1.076x vs unspiked
    // 15.37 ms baseline, mean_cos=0.999305).
    Approval{.name = "inkling2-mini-vision-bf16",
             .label = "Inkling2Vision",
             .architecture = "inkling2_loop",
             .container = "safetensors",
             .sources = kInkling2MiniNvfp4Sources,
             .tensors = 422,
             .inventory = "241ab226124c2b9e941300d4f399059072d714f198f50256de4719dd0c4a915c",
             .spec = "37f746b79d4fb2cc0c08b8e69603ff764843b5f10ac09e95e230cdbdfbeff36a",
             .policy = ApprovedPolicy::kNone,
             .performance = PerformanceStatus::kQualified},
};
// Approved kSpeech compositions (slices APPR-TTS, APPR-WH, P6c-TF32): Breeze-TTS-2 (P6b: 0.0% WER
// vs upstream, exclusive --gpu speed gate appr-tts-speed2 on spark: 2.853x wall / 1.581x RTF
// faster than upstream), Qwen3-TTS 12Hz 0.6B CustomVoice (P6a-2g/2h: quality gated, exclusive
// --gpu speed gate p6a2h-speed on spark-b: RTF 0.66-1.03x upstream BF16 across C1/C2/C4),
// Whisper-large-v3-turbo (WH / WH-KV-SPEED / WH-FP16-SPEED: 0.0000 WER vs HF transformers across
// 6 real speech clips, exclusive --gpu speed gate wh-fp16-speed9 on spark-b: 0.517x-1.050x HF
// latency), and Kokoro-82M (P6c/P6c-SPEED/P6c-TF32: exact-FP32 0.0% WER & 0.98351 log-STFT cos vs
// kokoro 0.9.4 in p6c-tf32-qval1; exclusive --gpu speed gate p6c-tf32-speed3 on spark: 40.59 ms vs
// 41.50 ms upstream, 0.978x wall / 1.023x faster than PyTorch).
constexpr std::array kQwen3TtsCodec12HzSources{
    SourceReceipt{"config.json", "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167",
                  2336ULL},
    SourceReceipt{"model.safetensors",
                  "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258", 682293092ULL},
    SourceReceipt{"preprocessor_config.json",
                  "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb", 234ULL},
};

constexpr std::array kBreezeTts2Sources{
    SourceReceipt{"config.json", "57849eb756ca1602efe89afcc5c70379dd127f8deeb9f655204d4340190ea929",
                  10161ULL},
    SourceReceipt{"generation_config.json",
                  "2ef3f2c0ab8d9ad241059138a795433c5410fd9954efb9625674ecd2a9529434", 251ULL},
    SourceReceipt{"model-00001-of-00002.safetensors",
                  "abf813781256e10cbe81f2dbb415f897556225d4dfa0282d67aa8ea164e114a9",
                  4961989890ULL},
    SourceReceipt{"model-00002-of-00002.safetensors",
                  "36aa73b1a11361e1774db90d9c63c63303b294c022de112aa51904d940edcef1",
                  2004567152ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "19977e3d96bb502ed3165b48adff094f6bd71ec3d349940d1a3ba6a0060bd5e3", 109004ULL},
    SourceReceipt{"special_tokens_map.json",
                  "194f265bb588d142a16f27d9576104eb3dab3d7ba9961541d2d6e3d5e77e6470", 886ULL},
    SourceReceipt{"tokenizer.json",
                  "d3ec9ac3eb2392389b9f5112e85d8b43316494addb587ba7b7a9d61eac23af96", 33386945ULL},
    SourceReceipt{"tokenizer_config.json",
                  "2c084fd6725c2284e8aa6da095a8d036d48fe79665595bfcd50371821b620e44", 1157960ULL},
};

constexpr std::array kQwen3Tts06bCustomVoiceSources{
    SourceReceipt{"config.json", "81aca2b6fac304944d8acf345272d8a9a727d5fc2e2e66b222ab4729340c7455",
                  4908ULL},
    SourceReceipt{"generation_config.json",
                  "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa", 245ULL},
    SourceReceipt{"merges.txt", "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
                  1671839ULL},
    SourceReceipt{"model.safetensors",
                  "bc3c7e785eb961179c25450d1acff03f839e0002f2f3a5aeb67b5735c0fa2adb",
                  1811626576ULL},
    SourceReceipt{"preprocessor_config.json",
                  "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119", 127ULL},
    SourceReceipt{"tokenizer_config.json",
                  "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670", 7344ULL},
    SourceReceipt{"vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
                  2776833ULL},
};

constexpr std::array kWhisperLargeV3TurboSources{
    SourceReceipt{"added_tokens.json",
                  "3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0", 34648ULL},
    SourceReceipt{"config.json", "c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a",
                  1256ULL},
    SourceReceipt{"generation_config.json",
                  "cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c", 3772ULL},
    SourceReceipt{"model.safetensors",
                  "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
                  1617824864ULL},
    SourceReceipt{"preprocessor_config.json",
                  "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711", 340ULL},
    SourceReceipt{"special_tokens_map.json",
                  "baea4ea09372eb4fca86b4e4346139fd73cb807d5087e9de0948e971739c3e74", 2186ULL},
    SourceReceipt{"tokenizer.json",
                  "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd", 2710337ULL},
    SourceReceipt{"tokenizer_config.json",
                  "844b642c73a91359722f47b35705f7174686df33d252695d8572cf9ac03a6389", 282843ULL},
};

constexpr std::array kBreezeTts2Components{
    SpeechComponentApproval{
        .role = "codec",
        .artifact =
            Approval{
                .name = "breeze-tts-2-codec",
                .label = "BreezeTTS2",
                .architecture = "qwen3_tts_tokenizer_12hz",
                .container = "safetensors",
                .sources = kQwen3TtsCodec12HzSources,
                .tensors = 269,
                .inventory = "6154b0a46039a754fd0df0a36d86c3f8bebc14ece2039259646fc08c7e6c8bc1",
                .spec = "d924afaf148f4cab0bc1a39421a0014443b48e7847fa1ea9e173be796c05b728",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "predictor",
        .artifact =
            Approval{
                .name = "breeze-tts-2-predictor",
                .label = "BreezeTTS2",
                .architecture = "breeze",
                .container = "safetensors",
                .sources = kBreezeTts2Sources,
                .tensors = 112,
                .inventory = "d8058b3a09f17c80d315d7273ba9ee1db65272508925156382ebef06f0cc2ca4",
                .spec = "58bc68d8a28d5a050eb6682202928d580518dda071e1f22b5b455fc2c186fceb",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "talker",
        .artifact =
            Approval{
                .name = "breeze-tts-2-talker",
                .label = "BreezeTTS2",
                .architecture = "breeze",
                .container = "safetensors",
                .sources = kBreezeTts2Sources,
                .tensors = 311,
                .inventory = "0b0c95140506cbec77d865debfecf3081a39566d48a697d8fb4d0e09b6e10b88",
                .spec = "637908a591dc7ca5ebc4c2b25871820a25dd383558f0e2eb8dc40d9272c0445c",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "text_encoder",
        .artifact =
            Approval{
                .name = "breeze-tts-2-text-encoder",
                .label = "BreezeTTS2",
                .architecture = "breeze",
                .container = "safetensors",
                .sources = kBreezeTts2Sources,
                .tensors = 341,
                .inventory = "45c0ca68cf14c954876fe9a5f994d3c30943e0f5192cb5a68890b52a413da275",
                .spec = "44afa9368f37058b11480ebde530d44c6f67951829781e85cfac9774d4200fd9",
                .policy = ApprovedPolicy::kNone}},
};

constexpr std::array kQwen3Tts06bCustomVoiceComponents{
    SpeechComponentApproval{
        .role = "codec",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-0.6b-customvoice-codec",
                .label = "Qwen3TTS06B",
                .architecture = "qwen3_tts_tokenizer_12hz",
                .container = "safetensors",
                .sources = kQwen3TtsCodec12HzSources,
                .tensors = 269,
                .inventory = "6154b0a46039a754fd0df0a36d86c3f8bebc14ece2039259646fc08c7e6c8bc1",
                .spec = "d924afaf148f4cab0bc1a39421a0014443b48e7847fa1ea9e173be796c05b728",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "predictor",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-0.6b-customvoice-predictor",
                .label = "Qwen3TTS06B",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts06bCustomVoiceSources,
                .tensors = 86,
                .inventory = "39c0efa0e6cb7743d1fb34b02030ca8f65e4eec9ce2c0eaab1d29c8e1cbe10f1",
                .spec = "6f7764500778cdcd569db1e45393ebe885836145d500aa935e61c4544af48d01",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "talker",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-0.6b-customvoice-talker",
                .label = "Qwen3TTS06B",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts06bCustomVoiceSources,
                .tensors = 317,
                .inventory = "38cd6f2c7bfbf57fa0c9be59f5000798bbeb4082f9e97ffb352e5abd08273b70",
                .spec = "84fd8aa9c9b6005f7a7e9dc91092a0854da9c72460d787de97ba990b40ad6223",
                .policy = ApprovedPolicy::kNone}},
};

constexpr std::array kQwen3Tts06bBaseSources{
    SourceReceipt{"config.json", "2e714c787c8edb98b05432685cddb634add2de4d4e645f653d68251ef72ba011",
                  4494ULL},
    SourceReceipt{"generation_config.json",
                  "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa", 245ULL},
    SourceReceipt{"merges.txt", "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
                  1671839ULL},
    SourceReceipt{"model.safetensors",
                  "180b3b10eb1c9f1b4db7806d5475bae3071c0243c299d49926bab1da3b6946f6",
                  1829344272ULL},
    SourceReceipt{"preprocessor_config.json",
                  "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119", 127ULL},
    SourceReceipt{"tokenizer_config.json",
                  "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670", 7344ULL},
    SourceReceipt{"vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
                  2776833ULL},
};

constexpr std::array kQwen3Tts06bBaseComponents{
    SpeechComponentApproval{
        .role = "codec",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-0.6b-base-codec",
                .label = "Qwen3TTS06BBase",
                .architecture = "qwen3_tts_tokenizer_12hz",
                .container = "safetensors",
                .sources = kQwen3TtsCodec12HzSources,
                .tensors = 269,
                .inventory = "6154b0a46039a754fd0df0a36d86c3f8bebc14ece2039259646fc08c7e6c8bc1",
                .spec = "d924afaf148f4cab0bc1a39421a0014443b48e7847fa1ea9e173be796c05b728",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "predictor",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-0.6b-base-predictor",
                .label = "Qwen3TTS06BBase",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts06bBaseSources,
                .tensors = 86,
                .inventory = "39c0efa0e6cb7743d1fb34b02030ca8f65e4eec9ce2c0eaab1d29c8e1cbe10f1",
                .spec = "6f7764500778cdcd569db1e45393ebe885836145d500aa935e61c4544af48d01",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "speaker_encoder",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-0.6b-base-speaker-encoder",
                .label = "Qwen3TTS06BBase",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts06bBaseSources,
                .tensors = 76,
                .inventory = "06b5b4b64da347749fedde3a00300fff5d27464aac961491b36787b79a8f8b02",
                .spec = "ac3754e2e1bc3607ef6ac7f6f6ae414baf5a23713b2dd4813be7896b52d34bff",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "talker",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-0.6b-base-talker",
                .label = "Qwen3TTS06BBase",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts06bBaseSources,
                .tensors = 317,
                .inventory = "38cd6f2c7bfbf57fa0c9be59f5000798bbeb4082f9e97ffb352e5abd08273b70",
                .spec = "84fd8aa9c9b6005f7a7e9dc91092a0854da9c72460d787de97ba990b40ad6223",
                .policy = ApprovedPolicy::kNone}},
};

constexpr std::array kQwen3Tts17bBaseSources{
    SourceReceipt{"config.json", "b4f01752d15a488abde3e1ab44723ae4f4b9e68a4037257b098b3737893cc1f9",
                  4494ULL},
    SourceReceipt{"generation_config.json",
                  "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa", 245ULL},
    SourceReceipt{"merges.txt", "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
                  1671839ULL},
    SourceReceipt{"model.safetensors",
                  "38fc7fc51c5e776e840414b6fd443962e9411b9654888fd7913e4da643cb857c",
                  3857413744ULL},
    SourceReceipt{"preprocessor_config.json",
                  "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119", 127ULL},
    SourceReceipt{"tokenizer_config.json",
                  "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670", 7344ULL},
    SourceReceipt{"vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
                  2776833ULL},
};

constexpr std::array kQwen3Tts17bBaseComponents{
    SpeechComponentApproval{
        .role = "codec",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-base-codec",
                .label = "Qwen3TTS17BBase",
                .architecture = "qwen3_tts_tokenizer_12hz",
                .container = "safetensors",
                .sources = kQwen3TtsCodec12HzSources,
                .tensors = 269,
                .inventory = "6154b0a46039a754fd0df0a36d86c3f8bebc14ece2039259646fc08c7e6c8bc1",
                .spec = "d924afaf148f4cab0bc1a39421a0014443b48e7847fa1ea9e173be796c05b728",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "predictor",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-base-predictor",
                .label = "Qwen3TTS17BBase",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts17bBaseSources,
                .tensors = 88,
                .inventory = "ff53c816089c978a03371e2b63b31c24bd5fa8c793f9d124f4a2fa58ff0fde17",
                .spec = "c564549d08e283f889e94c8ce0a589068c7c42533dbcafd23478132deec604c8",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "speaker_encoder",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-base-speaker-encoder",
                .label = "Qwen3TTS17BBase",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts17bBaseSources,
                .tensors = 76,
                .inventory = "80c4377f1ee6d61f2cf309887cf947c01079b287803a4c97cbf2c5e98918303d",
                .spec = "d7b0247016e4f4525612d68564c3e7d62d87a88c5ce3522038eb61061aeb68ec",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "talker",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-base-talker",
                .label = "Qwen3TTS17BBase",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts17bBaseSources,
                .tensors = 317,
                .inventory = "edcef7082c304eb4dc4cfd4f4a0eb2e9caca0fc9e995f4cd66c5dc1597cf287c",
                .spec = "5e19052018b47794b96f8842a1ae47aac1ee219c3878c92f69516d12de176dd2",
                .policy = ApprovedPolicy::kNone}},
};

constexpr std::array kQwen3Tts17bCustomVoiceSources{
    SourceReceipt{"config.json", "17a07f527a1c25ea30b4e023a184482a23d3e279d697b1dc81b1bde498d29cf9",
                  4908ULL},
    SourceReceipt{"generation_config.json",
                  "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa", 245ULL},
    SourceReceipt{"merges.txt", "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
                  1671839ULL},
    SourceReceipt{"model.safetensors",
                  "38b1d5971bdbd982b561cccec982669a53b0537c3cf5e9bd4778ed07bb2f5137",
                  3833402552ULL},
    SourceReceipt{"preprocessor_config.json",
                  "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119", 127ULL},
    SourceReceipt{"tokenizer_config.json",
                  "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670", 7344ULL},
    SourceReceipt{"vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
                  2776833ULL},
};

constexpr std::array kQwen3Tts17bCustomVoiceComponents{
    SpeechComponentApproval{
        .role = "codec",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-customvoice-codec",
                .label = "Qwen3TTS17BCustomVoice",
                .architecture = "qwen3_tts_tokenizer_12hz",
                .container = "safetensors",
                .sources = kQwen3TtsCodec12HzSources,
                .tensors = 269,
                .inventory = "6154b0a46039a754fd0df0a36d86c3f8bebc14ece2039259646fc08c7e6c8bc1",
                .spec = "d924afaf148f4cab0bc1a39421a0014443b48e7847fa1ea9e173be796c05b728",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "predictor",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-customvoice-predictor",
                .label = "Qwen3TTS17BCustomVoice",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts17bCustomVoiceSources,
                .tensors = 88,
                .inventory = "ff53c816089c978a03371e2b63b31c24bd5fa8c793f9d124f4a2fa58ff0fde17",
                .spec = "c564549d08e283f889e94c8ce0a589068c7c42533dbcafd23478132deec604c8",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "talker",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-customvoice-talker",
                .label = "Qwen3TTS17BCustomVoice",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts17bCustomVoiceSources,
                .tensors = 317,
                .inventory = "edcef7082c304eb4dc4cfd4f4a0eb2e9caca0fc9e995f4cd66c5dc1597cf287c",
                .spec = "5e19052018b47794b96f8842a1ae47aac1ee219c3878c92f69516d12de176dd2",
                .policy = ApprovedPolicy::kNone}},
};

constexpr std::array kQwen3Tts17bVoiceDesignSources{
    SourceReceipt{"config.json", "aecd2cc4c1fe9edef1cb7ca7c401685a43879ad43f3f9e883f1c6760b61731e0",
                  4421ULL},
    SourceReceipt{"generation_config.json",
                  "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa", 245ULL},
    SourceReceipt{"merges.txt", "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
                  1671839ULL},
    SourceReceipt{"model.safetensors",
                  "391e8db219f292c515297cdceeb43e4eae67cdde35fa57e79a6a8a532fca0522",
                  3833402552ULL},
    SourceReceipt{"preprocessor_config.json",
                  "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119", 127ULL},
    SourceReceipt{"tokenizer_config.json",
                  "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670", 7344ULL},
    SourceReceipt{"vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
                  2776833ULL},
};

constexpr std::array kQwen3Tts17bVoiceDesignComponents{
    SpeechComponentApproval{
        .role = "codec",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-voicedesign-codec",
                .label = "Qwen3TTS17BVoiceDesign",
                .architecture = "qwen3_tts_tokenizer_12hz",
                .container = "safetensors",
                .sources = kQwen3TtsCodec12HzSources,
                .tensors = 269,
                .inventory = "6154b0a46039a754fd0df0a36d86c3f8bebc14ece2039259646fc08c7e6c8bc1",
                .spec = "d924afaf148f4cab0bc1a39421a0014443b48e7847fa1ea9e173be796c05b728",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "predictor",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-voicedesign-predictor",
                .label = "Qwen3TTS17BVoiceDesign",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts17bVoiceDesignSources,
                .tensors = 88,
                .inventory = "ff53c816089c978a03371e2b63b31c24bd5fa8c793f9d124f4a2fa58ff0fde17",
                .spec = "c564549d08e283f889e94c8ce0a589068c7c42533dbcafd23478132deec604c8",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "talker",
        .artifact =
            Approval{
                .name = "qwen3-tts-12hz-1.7b-voicedesign-talker",
                .label = "Qwen3TTS17BVoiceDesign",
                .architecture = "qwen3_tts",
                .container = "safetensors",
                .sources = kQwen3Tts17bVoiceDesignSources,
                .tensors = 317,
                .inventory = "edcef7082c304eb4dc4cfd4f4a0eb2e9caca0fc9e995f4cd66c5dc1597cf287c",
                .spec = "5e19052018b47794b96f8842a1ae47aac1ee219c3878c92f69516d12de176dd2",
                .policy = ApprovedPolicy::kNone}},
};

constexpr std::array kWhisperLargeV3TurboComponents{
    SpeechComponentApproval{
        .role = "cross_kv",
        .artifact =
            Approval{
                .name = "whisper-large-v3-turbo-cross-kv",
                .label = "WhisperLargeV3Turbo",
                .architecture = "whisper",
                .container = "safetensors",
                .sources = kWhisperLargeV3TurboSources,
                .tensors = 12,
                .inventory = "e0f109b8a1939146cdd70f1007cebe6133ccd97d70ca1fcc34b65e72df4a91aa",
                .spec = "9ae37bd45ecd9be032e02e8fb4b6c3cd2eede3de2342468b61dc8b3aeb9b9cda",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "decoder",
        .artifact =
            Approval{
                .name = "whisper-large-v3-turbo-decoder",
                .label = "WhisperLargeV3Turbo",
                .architecture = "whisper",
                .container = "safetensors",
                .sources = kWhisperLargeV3TurboSources,
                .tensors = 88,
                .inventory = "ad01e7379748181414eaf2459ae200e0eef645d9b25f7380e1117a157da79634",
                .spec = "042a216b087b51f909461f7b3a3e2bc3b95ff8c1c8667670f6a1adcdfca22fbb",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "encoder",
        .artifact =
            Approval{
                .name = "whisper-large-v3-turbo-encoder",
                .label = "WhisperLargeV3Turbo",
                .architecture = "whisper",
                .container = "safetensors",
                .sources = kWhisperLargeV3TurboSources,
                .tensors = 487,
                .inventory = "1519e44820b400e7f6f904356ae2040132abf7f06a2a96f0278632da54a4acc4",
                .spec = "c19a97722e90ffefb6ea3ed0d28126a9ffedaf47d7b4b90b776ae3e4dc1c72ee",
                .policy = ApprovedPolicy::kNone}},
};

constexpr std::array kKokoro82mCompositionSources{
    SourceReceipt{"config.json", "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
                  2351ULL},
    SourceReceipt{"voices/af_alloy.pt",
                  "6d877149dd8b348fbad12e5845b7e43d975390e9f3b68a811d1d86168bef5aa3", 523425ULL},
    SourceReceipt{"voices/af_aoede.pt",
                  "c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4", 523425ULL},
    SourceReceipt{"voices/af_bella.pt",
                  "8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6", 523425ULL},
    SourceReceipt{"voices/af_heart.pt",
                  "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff", 523425ULL},
    SourceReceipt{"voices/af_jessica.pt",
                  "cdfdccb8cc975aa34ee6b89642963b0064237675de0e41a30ae64cc958dd4e87", 523435ULL},
    SourceReceipt{"voices/af_kore.pt",
                  "8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d", 523420ULL},
    SourceReceipt{"voices/af_nicole.pt",
                  "c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da", 523430ULL},
    SourceReceipt{"voices/af_nova.pt",
                  "e0233676ddc21908c37a1f102f6b88a59e4e5c1bd764983616eb9eda629dbcd2", 523420ULL},
    SourceReceipt{"voices/af_river.pt",
                  "e149459bd9c084416b74756b9bd3418256a8b839088abb07d463730c369dab8f", 523425ULL},
    SourceReceipt{"voices/af_sarah.pt",
                  "49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9", 523425ULL},
    SourceReceipt{"voices/af_sky.pt",
                  "c799548aed06e0cb0d655a85a01b48e7f10484d71663f9a3045a5b9362e8512c", 523351ULL},
    SourceReceipt{"voices/am_adam.pt",
                  "ced7e284aba12472891be1da3ab34db84cc05cc02b5889535796dbf2d8b0cb34", 523420ULL},
    SourceReceipt{"voices/am_echo.pt",
                  "8bcfdc852bc985fb45c396c561e571ffb9183930071f962f1b50df5c97b161e8", 523420ULL},
    SourceReceipt{"voices/am_eric.pt",
                  "ada66f0eefff34ec921b1d7474d7ac8bec00cd863c170f1c534916e9b8212aae", 523420ULL},
    SourceReceipt{"voices/am_fenrir.pt",
                  "98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a", 523430ULL},
    SourceReceipt{"voices/am_liam.pt",
                  "c82550757ddb31308b97f30040dda8c2d609a9e2de6135848d0a948368138518", 523420ULL},
    SourceReceipt{"voices/am_michael.pt",
                  "9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37", 523435ULL},
    SourceReceipt{"voices/am_onyx.pt",
                  "e8452be16cd0f6da7b4579eaf7b1e4506e92524882053d86d72b96b9a7fed584", 523420ULL},
    SourceReceipt{"voices/am_puck.pt",
                  "dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223", 523420ULL},
    SourceReceipt{"voices/am_santa.pt",
                  "7f2f7582fa2b1f160e90aafe6d0b442a685e773608b6667e545d743b073e97a7", 523425ULL},
    SourceReceipt{"voices/bf_alice.pt",
                  "d292651b6af6c0d81705c2580dcb4463fccc0ff7b8d618a471dbb4e45655b3f3", 523425ULL},
    SourceReceipt{"voices/bf_emma.pt",
                  "d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701", 523420ULL},
    SourceReceipt{"voices/bf_isabella.pt",
                  "cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd", 523440ULL},
    SourceReceipt{"voices/bf_lily.pt",
                  "6e09c2e481e2d53004d7e5ae7d3a325369e130a6f45c35a6002de75084be9285", 523420ULL},
    SourceReceipt{"voices/bm_daniel.pt",
                  "fc3fce4e9c12ed4dbc8fa9680cfe51ee190a96444ce7c3ad647549a30823fc5d", 523430ULL},
    SourceReceipt{"voices/bm_fable.pt",
                  "d44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c", 523425ULL},
    SourceReceipt{"voices/bm_george.pt",
                  "f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b", 523430ULL},
    SourceReceipt{"voices/bm_lewis.pt",
                  "b5204750dcba01029d2ac9cec17aec3b20a6d64073c579d694a23cb40effbd0e", 523425ULL},
    SourceReceipt{"voices/ef_dora.pt",
                  "d9d69b0f8a2b87a345f269d89639f89dfbd1a6c9da0c498ae36dd34afcf35530", 523420ULL},
    SourceReceipt{"voices/em_alex.pt",
                  "5eac53f767c3f31a081918ba531969aea850bed18fe56419b804d642c6973431", 523420ULL},
    SourceReceipt{"voices/em_santa.pt",
                  "aa8620cb96cec705823efca0d956a63e158e09ad41aca934d354b7f0778f63cb", 523430ULL},
    SourceReceipt{"voices/ff_siwis.pt",
                  "8073bf2d2c4b9543a90f2f0fd2144de4ed157e2d4b79ddeb0d5123066171fbc9", 523425ULL},
    SourceReceipt{"voices/hf_alpha.pt",
                  "06906fe05746d13a79c5c01e21fd7233b05027221a933c9ada650f5aafc8f044", 523425ULL},
    SourceReceipt{"voices/hf_beta.pt",
                  "63c0a1a6272e98d43f4511bba40e30dd9c8ceaf5f39af869509b9f51a71c503e", 523420ULL},
    SourceReceipt{"voices/hm_omega.pt",
                  "b55f02a8e8483fffe0afa566e7d22ed8013acf47ad4f6bbee2795a840155703e", 523425ULL},
    SourceReceipt{"voices/hm_psi.pt",
                  "2f0f055cea4f1083f4ef127ece48d71606347f6557dbb961c0ca5740a2da485b", 523351ULL},
    SourceReceipt{"voices/if_sara.pt",
                  "6c0b253b955fe32f1a1a86006aebe83d050ea95afd0e7be15182f087deedbf55", 523425ULL},
    SourceReceipt{"voices/im_nicola.pt",
                  "234ed06648649f9bd874b37508ea17560b9c993ef85b4ddb3e3a71e062bd2c12", 523341ULL},
    SourceReceipt{"voices/jf_alpha.pt",
                  "1bf4c9dc69e45ee46183b071f4db766349aac5592acbcfeaf051018048a5d787", 523425ULL},
    SourceReceipt{"voices/jf_gongitsune.pt",
                  "1b171917f18f351e65f2bf9657700cd6bfec4e65589c297525b9cf3c20105770", 523351ULL},
    SourceReceipt{"voices/jf_nezumi.pt",
                  "d83f007a7f01783b77014561a7d493d327a0210e143440e91c9b697590d27661", 523420ULL},
    SourceReceipt{"voices/jf_tebukuro.pt",
                  "0d6917904438aec85f73a6fa1f7ac2be6481aae47c697834936930a91796c576", 523435ULL},
    SourceReceipt{"voices/jm_kumo.pt",
                  "98340afd68b1cee84fe0cd95528cfa6d4b39e416aa75a9df64049d52c8b55896", 523425ULL},
    SourceReceipt{"voices/pf_dora.pt",
                  "07e4ff987c5d5a8c3995efd15cc4f0db7c4c15e881b198d8ab7f67ecf51f5eb7", 523425ULL},
    SourceReceipt{"voices/pm_alex.pt",
                  "cf0ba8c573c2480fc54123683a35cf1e2ae130428e441eb91f9149bdb188a526", 523425ULL},
    SourceReceipt{"voices/pm_santa.pt",
                  "d42103169c5c872abbafb9129133af7e942bb9d272c3cc3b95c203e7d7198c29", 523430ULL},
    SourceReceipt{"voices/zf_xiaobei.pt",
                  "9b76be63dab4f4f96962030acc0126a9aee9728608fbbe115e2b58a2bd504df6", 523435ULL},
    SourceReceipt{"voices/zf_xiaoni.pt",
                  "95b49f169bf1640f4f43c25e13daa39f7b98d15d00823e83ef5c14b3ced59e49", 523430ULL},
    SourceReceipt{"voices/zf_xiaoxiao.pt",
                  "cfaf6f2ded1ee56f1ff94fcd2b0e6cdf32e5b794bdc05b44e7439d44aef5887c", 523440ULL},
    SourceReceipt{"voices/zf_xiaoyi.pt",
                  "b5235dbaeef85a4c613bf78af9a88ff63c25bac5f26ba77e36186d8b7ebf05e2", 523430ULL},
    SourceReceipt{"voices/zm_yunjian.pt",
                  "76cbf8bad35901d011d9628a2fdceb7b4f1f127e7a3269cb393b3941eb7fc417", 523435ULL},
    SourceReceipt{"voices/zm_yunxi.pt",
                  "dbe6e1ce7c3dbaf2f5667432947b638b1c6831ccbe154c4610dbcc44f431e27b", 523425ULL},
    SourceReceipt{"voices/zm_yunxia.pt",
                  "bb2b03b08e84d64e1214440ce3b624987fac177f2eeb5bab8571799a3d980acd", 523430ULL},
    SourceReceipt{"voices/zm_yunyang.pt",
                  "5238ac22e0c7f8b6cdd2eddd6e444b8a700b73c4674d9a047d59a94ff96379a2", 523435ULL},
};

constexpr std::array kKokoro82mComponentSources{
    SourceReceipt{"kokoro-v1_0.pth",
                  "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4", 327212226ULL},
    SourceReceipt{"voices/af_alloy.pt",
                  "6d877149dd8b348fbad12e5845b7e43d975390e9f3b68a811d1d86168bef5aa3", 523425ULL},
    SourceReceipt{"voices/af_aoede.pt",
                  "c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4", 523425ULL},
    SourceReceipt{"voices/af_bella.pt",
                  "8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6", 523425ULL},
    SourceReceipt{"voices/af_heart.pt",
                  "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff", 523425ULL},
    SourceReceipt{"voices/af_jessica.pt",
                  "cdfdccb8cc975aa34ee6b89642963b0064237675de0e41a30ae64cc958dd4e87", 523435ULL},
    SourceReceipt{"voices/af_kore.pt",
                  "8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d", 523420ULL},
    SourceReceipt{"voices/af_nicole.pt",
                  "c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da", 523430ULL},
    SourceReceipt{"voices/af_nova.pt",
                  "e0233676ddc21908c37a1f102f6b88a59e4e5c1bd764983616eb9eda629dbcd2", 523420ULL},
    SourceReceipt{"voices/af_river.pt",
                  "e149459bd9c084416b74756b9bd3418256a8b839088abb07d463730c369dab8f", 523425ULL},
    SourceReceipt{"voices/af_sarah.pt",
                  "49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9", 523425ULL},
    SourceReceipt{"voices/af_sky.pt",
                  "c799548aed06e0cb0d655a85a01b48e7f10484d71663f9a3045a5b9362e8512c", 523351ULL},
    SourceReceipt{"voices/am_adam.pt",
                  "ced7e284aba12472891be1da3ab34db84cc05cc02b5889535796dbf2d8b0cb34", 523420ULL},
    SourceReceipt{"voices/am_echo.pt",
                  "8bcfdc852bc985fb45c396c561e571ffb9183930071f962f1b50df5c97b161e8", 523420ULL},
    SourceReceipt{"voices/am_eric.pt",
                  "ada66f0eefff34ec921b1d7474d7ac8bec00cd863c170f1c534916e9b8212aae", 523420ULL},
    SourceReceipt{"voices/am_fenrir.pt",
                  "98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a", 523430ULL},
    SourceReceipt{"voices/am_liam.pt",
                  "c82550757ddb31308b97f30040dda8c2d609a9e2de6135848d0a948368138518", 523420ULL},
    SourceReceipt{"voices/am_michael.pt",
                  "9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37", 523435ULL},
    SourceReceipt{"voices/am_onyx.pt",
                  "e8452be16cd0f6da7b4579eaf7b1e4506e92524882053d86d72b96b9a7fed584", 523420ULL},
    SourceReceipt{"voices/am_puck.pt",
                  "dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223", 523420ULL},
    SourceReceipt{"voices/am_santa.pt",
                  "7f2f7582fa2b1f160e90aafe6d0b442a685e773608b6667e545d743b073e97a7", 523425ULL},
    SourceReceipt{"voices/bf_alice.pt",
                  "d292651b6af6c0d81705c2580dcb4463fccc0ff7b8d618a471dbb4e45655b3f3", 523425ULL},
    SourceReceipt{"voices/bf_emma.pt",
                  "d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701", 523420ULL},
    SourceReceipt{"voices/bf_isabella.pt",
                  "cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd", 523440ULL},
    SourceReceipt{"voices/bf_lily.pt",
                  "6e09c2e481e2d53004d7e5ae7d3a325369e130a6f45c35a6002de75084be9285", 523420ULL},
    SourceReceipt{"voices/bm_daniel.pt",
                  "fc3fce4e9c12ed4dbc8fa9680cfe51ee190a96444ce7c3ad647549a30823fc5d", 523430ULL},
    SourceReceipt{"voices/bm_fable.pt",
                  "d44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c", 523425ULL},
    SourceReceipt{"voices/bm_george.pt",
                  "f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b", 523430ULL},
    SourceReceipt{"voices/bm_lewis.pt",
                  "b5204750dcba01029d2ac9cec17aec3b20a6d64073c579d694a23cb40effbd0e", 523425ULL},
    SourceReceipt{"voices/ef_dora.pt",
                  "d9d69b0f8a2b87a345f269d89639f89dfbd1a6c9da0c498ae36dd34afcf35530", 523420ULL},
    SourceReceipt{"voices/em_alex.pt",
                  "5eac53f767c3f31a081918ba531969aea850bed18fe56419b804d642c6973431", 523420ULL},
    SourceReceipt{"voices/em_santa.pt",
                  "aa8620cb96cec705823efca0d956a63e158e09ad41aca934d354b7f0778f63cb", 523430ULL},
    SourceReceipt{"voices/ff_siwis.pt",
                  "8073bf2d2c4b9543a90f2f0fd2144de4ed157e2d4b79ddeb0d5123066171fbc9", 523425ULL},
    SourceReceipt{"voices/hf_alpha.pt",
                  "06906fe05746d13a79c5c01e21fd7233b05027221a933c9ada650f5aafc8f044", 523425ULL},
    SourceReceipt{"voices/hf_beta.pt",
                  "63c0a1a6272e98d43f4511bba40e30dd9c8ceaf5f39af869509b9f51a71c503e", 523420ULL},
    SourceReceipt{"voices/hm_omega.pt",
                  "b55f02a8e8483fffe0afa566e7d22ed8013acf47ad4f6bbee2795a840155703e", 523425ULL},
    SourceReceipt{"voices/hm_psi.pt",
                  "2f0f055cea4f1083f4ef127ece48d71606347f6557dbb961c0ca5740a2da485b", 523351ULL},
    SourceReceipt{"voices/if_sara.pt",
                  "6c0b253b955fe32f1a1a86006aebe83d050ea95afd0e7be15182f087deedbf55", 523425ULL},
    SourceReceipt{"voices/im_nicola.pt",
                  "234ed06648649f9bd874b37508ea17560b9c993ef85b4ddb3e3a71e062bd2c12", 523341ULL},
    SourceReceipt{"voices/jf_alpha.pt",
                  "1bf4c9dc69e45ee46183b071f4db766349aac5592acbcfeaf051018048a5d787", 523425ULL},
    SourceReceipt{"voices/jf_gongitsune.pt",
                  "1b171917f18f351e65f2bf9657700cd6bfec4e65589c297525b9cf3c20105770", 523351ULL},
    SourceReceipt{"voices/jf_nezumi.pt",
                  "d83f007a7f01783b77014561a7d493d327a0210e143440e91c9b697590d27661", 523420ULL},
    SourceReceipt{"voices/jf_tebukuro.pt",
                  "0d6917904438aec85f73a6fa1f7ac2be6481aae47c697834936930a91796c576", 523435ULL},
    SourceReceipt{"voices/jm_kumo.pt",
                  "98340afd68b1cee84fe0cd95528cfa6d4b39e416aa75a9df64049d52c8b55896", 523425ULL},
    SourceReceipt{"voices/pf_dora.pt",
                  "07e4ff987c5d5a8c3995efd15cc4f0db7c4c15e881b198d8ab7f67ecf51f5eb7", 523425ULL},
    SourceReceipt{"voices/pm_alex.pt",
                  "cf0ba8c573c2480fc54123683a35cf1e2ae130428e441eb91f9149bdb188a526", 523425ULL},
    SourceReceipt{"voices/pm_santa.pt",
                  "d42103169c5c872abbafb9129133af7e942bb9d272c3cc3b95c203e7d7198c29", 523430ULL},
    SourceReceipt{"voices/zf_xiaobei.pt",
                  "9b76be63dab4f4f96962030acc0126a9aee9728608fbbe115e2b58a2bd504df6", 523435ULL},
    SourceReceipt{"voices/zf_xiaoni.pt",
                  "95b49f169bf1640f4f43c25e13daa39f7b98d15d00823e83ef5c14b3ced59e49", 523430ULL},
    SourceReceipt{"voices/zf_xiaoxiao.pt",
                  "cfaf6f2ded1ee56f1ff94fcd2b0e6cdf32e5b794bdc05b44e7439d44aef5887c", 523440ULL},
    SourceReceipt{"voices/zf_xiaoyi.pt",
                  "b5235dbaeef85a4c613bf78af9a88ff63c25bac5f26ba77e36186d8b7ebf05e2", 523430ULL},
    SourceReceipt{"voices/zm_yunjian.pt",
                  "76cbf8bad35901d011d9628a2fdceb7b4f1f127e7a3269cb393b3941eb7fc417", 523435ULL},
    SourceReceipt{"voices/zm_yunxi.pt",
                  "dbe6e1ce7c3dbaf2f5667432947b638b1c6831ccbe154c4610dbcc44f431e27b", 523425ULL},
    SourceReceipt{"voices/zm_yunxia.pt",
                  "bb2b03b08e84d64e1214440ce3b624987fac177f2eeb5bab8571799a3d980acd", 523430ULL},
    SourceReceipt{"voices/zm_yunyang.pt",
                  "5238ac22e0c7f8b6cdd2eddd6e444b8a700b73c4674d9a047d59a94ff96379a2", 523435ULL},
};

constexpr std::array kKokoro82mComponents{
    SpeechComponentApproval{
        .role = "acoustic",
        .artifact =
            Approval{
                .name = "kokoro-82m-acoustic",
                .label = "Kokoro82M",
                .architecture = "kokoro",
                .container = "pytorch_zip",
                .sources = kKokoro82mComponentSources,
                .tensors = 154,
                .inventory = "3027bb17eb86bc7a230127e9c059defb3c2a212b39a724905e6b698e450c13e6",
                .spec = "5e613e53e0f773f078d5283ef01b2a9127dee42bed88613605f93908ac87a654",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "generator",
        .artifact =
            Approval{
                .name = "kokoro-82m-generator",
                .label = "Kokoro82M",
                .architecture = "kokoro",
                .container = "pytorch_zip",
                .sources = kKokoro82mComponentSources,
                .tensors = 301,
                .inventory = "d850338a1c486a1e1fec25f282a89c08da79234687f37429aeda57d3353d09d6",
                .spec = "28cf2fce8b843dd6e4861f28bc09e5e6683601e65e18a7950a31a941fa7961ac",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "predictor",
        .artifact =
            Approval{
                .name = "kokoro-82m-predictor",
                .label = "Kokoro82M",
                .architecture = "kokoro",
                .container = "pytorch_zip",
                .sources = kKokoro82mComponentSources,
                .tensors = 89,
                .inventory = "028e284b4c2550708148ebde484221a93f44e8b7fe21b9f45ed447a1411f52a5",
                .spec = "f4338bcbf6d6cb9bef6248a41860225c07ae69e4edb2fe87611c99d0c2f2974b",
                .policy = ApprovedPolicy::kNone}},
    SpeechComponentApproval{
        .role = "source",
        .artifact =
            Approval{
                .name = "kokoro-82m-source",
                .label = "Kokoro82M",
                .architecture = "kokoro",
                .container = "pytorch_zip",
                .sources = kKokoro82mComponentSources,
                .tensors = 2,
                .inventory = "541fea485ecfef12752d7d254244249811926eb08edc75ed63bddcfad3a0d9dc",
                .spec = "a6ab91541dabb76f10267d6f6188e907d847f55d30deaca5170e501660393764",
                .policy = ApprovedPolicy::kNone}},
};

constexpr std::array kSpeechApprovals{
    // D-142 n=4 interleaved ABBA (spark-b, breeze-9159009e-abba @ 9159009e, 8 distinct prompts
    // at checkpoint-default sampling T=0.9 top_k=50 rep_pen=1.1, 0 runaways across 192 utterances,
    // docs/experiments/m35-perf-audit/breeze-tts2-abba-qualify.md)
    // vs llmp-tts-reference:20261103: QUALIFIED (6/6 faster: c1/c2/c4 inv_rtf 1.6030x/1.7927x/
    // 2.7722x, c1/c2/c4 wall_s 1.5283x/1.7060x/2.6209x).
    SpeechApproval{.name = "breeze-tts-2",
                   .label = "BreezeTTS2",
                   .architecture = "BreezeTTSSpeechPipeline",
                   .sources = {},
                   .spec = "4bb7bcc8177ba545dde0c7e43234b234916ad05b98864b1d1db2082add23860a",
                   .components = kBreezeTts2Components,
                   .performance = PerformanceStatus::kQualified},
    SpeechApproval{.name = "qwen3-tts-12hz-0.6b-customvoice",
                   .label = "Qwen3TTS06B",
                   .architecture = "Qwen3TTSSpeechPipeline",
                   .sources = {},
                   .spec = "13601afb6ba8ea47e7ee04401cd8544a4e24c4ba695c7bd3623c587a35037165",
                   .components = kQwen3Tts06bCustomVoiceComponents,
                   .performance = PerformanceStatus::kQualified},
    // Track A D-142 exclusive --gpu ABBA vs llmp-tts-reference:20261103 (spark-b,
    // trackA-qwen3tts-abba3, n=3,
    // docs/experiments/m35-perf-audit/qwen3-tts-variants-abba-qualify.md):
    // QUALIFIED (6/6 faster: c1/c2/c4 inv_rtf 2.0578x/1.2786x/1.6100x,
    // walls 1.9999x/1.1134x/1.5024x).
    SpeechApproval{.name = "qwen3-tts-12hz-0.6b-base",
                   .label = "Qwen3TTS06BBase",
                   .architecture = "Qwen3TTSSpeechPipeline",
                   .sources = {},
                   .spec = "d6071caedfa28b961b641662666e725dc88e49124966685e4941eca1811e76fa",
                   .components = kQwen3Tts06bBaseComponents,
                   .performance = PerformanceStatus::kQualified},
    // M3.7 W7 D-142 exclusive --gpu ABBA vs llmp-tts-reference:20261103
    // (spark-b, post-d2a3e3c2 speech HTTP micro-batch coalesce, n=3,
    // docs/experiments/m37-roofline/qwen3-tts-17b-abba-qualify.md): QUALIFIED
    // (6/6 faster: c1/c2/c4 inv_rtf 1.9151x/1.5591x/1.5307x, walls
    // 1.9467x/1.4624x/1.4662x; c2_wall_s up from 0.9425x).
    SpeechApproval{.name = "qwen3-tts-12hz-1.7b-base",
                   .label = "Qwen3TTS17BBase",
                   .architecture = "Qwen3TTSSpeechPipeline",
                   .sources = {},
                   .spec = "8d7a280994653ebeda125c0d08f724868f7a0b8ac34b7165f1b98bbdb2d4124f",
                   .components = kQwen3Tts17bBaseComponents,
                   .performance = PerformanceStatus::kQualified},
    // Track A D-142 exclusive --gpu ABBA vs llmp-tts-reference:20261103 (spark-b,
    // trackA-qwen3tts-abba17b + trackA-qwen3tts-abba4-cv-vd, n=7,
    // docs/experiments/m35-perf-audit/qwen3-tts-variants-abba-qualify.md): QUALIFIED
    // (c1/c2 inv_rtf 1.8817x/1.3585x faster, c4 inv_rtf 1.1398x parity,
    // c1/c2 wall 2.0729x/1.2806x faster, c4 wall 0.9706x unresolved).
    SpeechApproval{.name = "qwen3-tts-12hz-1.7b-customvoice",
                   .label = "Qwen3TTS17BCustomVoice",
                   .architecture = "Qwen3TTSSpeechPipeline",
                   .sources = {},
                   .spec = "188a3d920d2d633b99ab034b06fc448780d90a0b5f0631d4bd816d5a91d640a0",
                   .components = kQwen3Tts17bCustomVoiceComponents,
                   .performance = PerformanceStatus::kQualified},
    // Track A D-142 exclusive --gpu ABBA vs llmp-tts-reference:20261103 (spark-b,
    // trackA-qwen3tts-abba17b + trackA-qwen3tts-abba4-cv-vd, n=7,
    // docs/experiments/m35-perf-audit/qwen3-tts-variants-abba-qualify.md): QUALIFIED
    // (6/6 faster: c1/c2/c4 inv_rtf 1.8521x/1.2888x/1.3331x, walls
    // 2.1770x/1.3402x/1.4469x).
    SpeechApproval{.name = "qwen3-tts-12hz-1.7b-voicedesign",
                   .label = "Qwen3TTS17BVoiceDesign",
                   .architecture = "Qwen3TTSSpeechPipeline",
                   .sources = {},
                   .spec = "188a3d920d2d633b99ab034b06fc448780d90a0b5f0631d4bd816d5a91d640a0",
                   .components = kQwen3Tts17bVoiceDesignComponents,
                   .performance = PerformanceStatus::kQualified},
    SpeechApproval{.name = "whisper-large-v3-turbo",
                   .label = "WhisperLargeV3Turbo",
                   .architecture = "WhisperForConditionalGeneration",
                   .sources = {},
                   .spec = "811bd98d0e9873310466ae9556d7495f24e728e69b9b54fd5c7e912dc56b12dd",
                   .components = kWhisperLargeV3TurboComponents,
                   .performance = PerformanceStatus::kQualified},
    SpeechApproval{.name = "kokoro-82m",
                   .label = "Kokoro82M",
                   .architecture = "KokoroModel",
                   .sources = kKokoro82mCompositionSources,
                   .spec = "79df2491a2bd891c38e398d841f39c75e530a2e3a6a345dade395d36505718f6",
                   .components = kKokoro82mComponents,
                   .performance = PerformanceStatus::kQualified},
};
}  // namespace

std::span<const Approval> EncoderApprovals() { return kEncoderApprovals; }

const Approval* FindEncoderApproval(std::string_view architecture,
                                    std::span<const artifact::Source> sources) {
  for (const Approval& a : kEncoderApprovals)
    if (a.architecture == architecture && SourcesMatch(a.sources, sources)) return &a;
  return nullptr;
}
std::span<const ImageApproval> ImageApprovals() { return kImageApprovals; }
std::span<const SpeechApproval> SpeechApprovals() { return kSpeechApprovals; }

bool SourcesMatch(std::span<const SourceReceipt> receipts,
                  std::span<const artifact::Source> sources) {
  if (receipts.size() != sources.size()) return false;
  return std::ranges::all_of(receipts, [&](const SourceReceipt& r) {
    return std::ranges::count_if(sources, [&](const artifact::Source& s) {
             return s.name == r.name && s.bytes.value() == r.bytes &&
                    base::ToHex(s.sha256) == r.sha256;
           }) == 1;
  });
}

const Approval* FindApproval(std::string_view architecture,
                             std::span<const artifact::Source> sources) {
  for (const Approval& a : kApprovals) {
    if (!SourcesMatch(a.sources, sources)) continue;
    if (a.architecture == architecture) return &a;
    // A native import records its checkpoint's own model type, a source
    // dialect of the approval's mapping: the same canonical architecture.
    if (a.mapping != nullptr && spec::FindMapping(architecture, a.container) == &a.mapping())
      return &a;
  }
  return nullptr;
}

const Approval* FindApprovalNamed(std::string_view name) {
  const auto* const found = std::ranges::find(kApprovals, name, &Approval::name);
  return found == kApprovals.end() ? nullptr : &*found;
}

const ImageApproval* FindImageApproval(std::string_view architecture,
                                       std::span<const artifact::Source> sources,
                                       std::span<const artifact::Artifact* const> components,
                                       std::span<const artifact::CompositionComponent> named) {
  for (const ImageApproval& a : kImageApprovals) {
    if (a.architecture != architecture || !SourcesMatch(a.sources, sources) ||
        a.components.size() != components.size() || named.size() != components.size())
      continue;
    bool matches = true;
    for (std::size_t i = 0; i < components.size(); ++i) {
      const artifact::Artifact* component = components[i];
      const Approval& want = a.components[i];
      if (component == nullptr || component->format_version() != 1 ||
          component->id() != named[i].artifact ||
          component->model().architecture != named[i].architecture ||
          named[i].architecture != want.architecture ||
          component->resources().size() != want.tensors ||
          !SourcesMatch(want.sources, component->sources())) {
        matches = false;
        break;
      }
      auto source = spec::SourceOf(*component);
      if (!source || source->container != want.container ||
          !std::ranges::equal(source->folds, want.folds) ||
          source->tensors.size() != want.tensors) {
        matches = false;
        break;
      }
    }
    if (matches) return &a;
  }
  return nullptr;
}

const SpeechApproval* FindSpeechApprovalNamed(std::string_view name) {
  const auto* const found = std::ranges::find(kSpeechApprovals, name, &SpeechApproval::name);
  return found == kSpeechApprovals.end() ? nullptr : &*found;
}

const SpeechApproval* FindSpeechApproval(std::string_view architecture,
                                         std::span<const artifact::Source> sources,
                                         std::span<const artifact::Artifact* const> components,
                                         std::span<const artifact::CompositionComponent> named) {
  for (const SpeechApproval& a : kSpeechApprovals) {
    if (a.architecture != architecture || !SourcesMatch(a.sources, sources) ||
        a.components.size() != components.size() || named.size() != components.size())
      continue;
    bool matches = true;
    for (std::size_t i = 0; i < components.size(); ++i) {
      const artifact::Artifact* component = components[i];
      const SpeechComponentApproval& want = a.components[i];
      if (component == nullptr || component->format_version() != 1 || named[i].role != want.role ||
          component->id() != named[i].artifact ||
          component->model().architecture != named[i].architecture ||
          named[i].architecture != want.artifact.architecture ||
          component->resources().size() != want.artifact.tensors ||
          !SourcesMatch(want.artifact.sources, component->sources())) {
        matches = false;
        break;
      }
      auto source = spec::SourceOf(*component);
      if (!source || source->container != want.artifact.container ||
          !std::ranges::equal(source->folds, want.artifact.folds) ||
          source->tensors.size() != want.artifact.tensors) {
        matches = false;
        break;
      }
    }
    if (matches) return &a;
  }
  return nullptr;
}

}  // namespace llmp::runtime
