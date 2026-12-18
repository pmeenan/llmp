// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Frozen expectations for the v1 equivalence proofs (M3.6, D-113).
//
// A model's v0 artifact and its v1 import must execute bit for bit alike when
// the selected plan is the same. The proofs first compared the two inside one
// process, and the facts were recorded as SHA-256 digests (full prefill
// heads, greedy tokens and logit rows, complete-state images, the state
// after a spill and restore) under tests/unit/data/v1_frozen/<family>.json.
// Serving is v1-only (D-118): the v1 artifacts are asserted against them,
// the regression oracle that outlives the v0 path.
//
// Reading: LLMP_TEST_DATA/v1_frozen/<family>.json, a flat object of strings
// (or LLMP_TEST_V1_FROZEN_DIR/<family>.json). Recording: with
// LLMP_TEST_V1_RECORD=<file> set, Expect appends "<family> <key> <value>"
// lines to the file instead of asserting; tests/unit/data/v1_frozen/
// record_to_json.py turns the lines into the JSON files (or runs CTest and
// updates the JSON files in one command:
//   python3 tests/unit/data/v1_frozen/record_to_json.py \
//       --ctest 'GemmaNativeV1ServingGpu' --provenance '...'
// ). A digest is bound to the selected plans and kernels of the binary that
// recorded it, so a change that legitimately moves bits re-records the file
// and says so; same-binary invariants (finite logits, greedy token argmax,
// spill/restore state equality) are asserted alongside the frozen digests.
//
// The published v1 artifacts' IDs for the tests that take a store: the
// store's v1-ids.json maps each v0 artifact ID to its v1 ID and names them
// (LLMP_TEST_V1_STORE names the store; by default the models directory's
// `artifacts`; tools/speed_gate.py v1_store resolves it the same way).

#ifndef LLMP_TESTS_SUPPORT_V1_FROZEN_H_
#define LLMP_TESTS_SUPPORT_V1_FROZEN_H_

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

#include "base/bytes.h"
#include "base/json.h"
#include "base/sha256.h"

namespace llmp::test_support {

inline std::string HexOfBytes(std::span<const std::byte> bytes) {
  base::Sha256 hash;
  hash.Update(bytes);
  return base::ToHex(hash.Finish());
}
// The digest of the rows' raw bytes, in order.
inline std::string HexOfFloats(std::span<const float> values) {
  return HexOfBytes(std::as_bytes(values));
}
inline std::string HexOfInts(std::span<const std::int32_t> values) {
  return HexOfBytes(std::as_bytes(values));
}
// One digest over several float rows (a generation's logit rows), each row's
// length folded in so a split cannot alias a concatenation.
template <class Rows>
std::string HexOfRows(const Rows& rows) {
  base::Sha256 hash;
  for (const auto& row : rows) {
    const std::uint64_t n = row.size();
    hash.Update(std::as_bytes(std::span(&n, 1)));
    hash.Update(std::as_bytes(std::span<const float>(row.data(), row.size())));
  }
  return base::ToHex(hash.Finish());
}
inline std::string JoinTokens(std::span<const std::int32_t> tokens) {
  std::string out;
  for (const auto token : tokens) {
    if (!out.empty()) out += ',';
    out += std::to_string(token);
  }
  return out;
}

inline std::optional<std::string> ReadWhole(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// A flat JSON object of strings, nothing else.
inline std::map<std::string, std::string> ReadStringMap(const std::string& path,
                                                        const char* object = nullptr) {
  std::map<std::string, std::string> out;
  const auto bytes = ReadWhole(path);
  if (!bytes) return out;
  auto parsed = base::json::Parse(*bytes);
  if (!parsed) return out;
  auto root = parsed->root();
  if (object != nullptr) {
    const auto inner = root.find(object);
    if (!inner || !inner->is_object()) return out;
    root = *inner;
  }
  if (!root.is_object()) return out;
  for (std::size_t i = 0; i < root.size(); ++i)
    if (root.member(i).is_string())
      out.emplace(std::string(root.key(i)), std::string(root.member(i).string()));
  return out;
}

// The test data directory (tests/unit/data): LLMP_TEST_DATA, which CTest
// sets; else the working directory's data/ (a unit test's build directory
// holds a copy); else the source tree's, compiled in (a binary run outside
// CTest on a host with the source tree, M6 F65).
inline std::string TestDataDir() {
  const char* data = std::getenv("LLMP_TEST_DATA");  // NOLINT(concurrency-mt-unsafe)
  if (data != nullptr) return data;
#ifdef LLMP_TEST_SOURCE_DATA
  std::error_code error;
  if (!std::filesystem::exists("data/v1_frozen", error)) return LLMP_TEST_SOURCE_DATA;
#endif
  return "data";
}

class FrozenDigests {
 public:
  explicit FrozenDigests(std::string family) : family_(std::move(family)) {
    const char* record = std::getenv("LLMP_TEST_V1_RECORD");  // NOLINT(concurrency-mt-unsafe)
    if (record != nullptr && record[0] != '\0') {
      record_ = record;
      return;
    }
    const char* dir = std::getenv("LLMP_TEST_V1_FROZEN_DIR");  // NOLINT(concurrency-mt-unsafe)
    std::string path = dir != nullptr ? std::string(dir) + "/" + family_ + ".json"
                                      : TestDataDir() + "/v1_frozen/" + family_ + ".json";
    digests_ = ReadStringMap(path, "digests");
    loaded_ = !digests_.empty();
    path_ = std::move(path);
  }
  bool recording() const { return record_.has_value(); }
  bool loaded() const { return loaded_; }
  // Asserts `value` equals the frozen digest of `key`, or records it.
  void Expect(const std::string& key, const std::string& value) {
    if (record_) {
      std::ofstream out(*record_, std::ios::app);
      out << family_ << ' ' << key << ' ' << value << '\n';
      return;
    }
    const auto found = digests_.find(key);
    if (found == digests_.end()) {
      ADD_FAILURE() << "no frozen digest '" << key << "' for " << family_ << " in " << path_;
      return;
    }
    EXPECT_EQ(value, found->second) << family_ << " " << key << " differs from its frozen digest";
  }

 private:
  std::string family_;
  std::optional<std::string> record_;
  std::map<std::string, std::string> digests_;
  std::string path_;
  bool loaded_ = false;
};

// The standing models directory: LLMP_TEST_MODELS, else $HOME/.local/share/llmp.
inline std::string StandingModelsDir() {
  const char* models = std::getenv("LLMP_TEST_MODELS");  // NOLINT(concurrency-mt-unsafe)
  if (models != nullptr && models[0] != '\0') return models;
  const char* home = std::getenv("HOME");  // NOLINT(concurrency-mt-unsafe)
  return home != nullptr ? std::string(home) + "/.local/share/llmp" : "";
}

// Standing Qwen2 FP16 and EXL3 trajectory inputs and sealed oracles on the Sparks.
inline std::string Qwen2OraclePath(std::string_view file) {
  const auto base = StandingModelsDir();
  if (base.empty()) return "";
  const std::filesystem::path raw =
      std::filesystem::path(base) / "references" / "qwen2-oracles" / file;
  std::error_code ec;
  const auto canon = std::filesystem::canonical(raw, ec);
  return ec ? raw.string() : canon.string();
}

// The published v1 store, resolved one way for every test and tool
// (tools/speed_gate.py v1_store): LLMP_TEST_V1_STORE, else the models
// directory's `artifacts` (a directory or a link to one).
inline std::string V1Store() {
  const char* store = std::getenv("LLMP_TEST_V1_STORE");  // NOLINT(concurrency-mt-unsafe)
  if (store != nullptr && store[0] != '\0') return store;
  const auto base = StandingModelsDir();
  return base.empty() ? "" : base + "/artifacts";
}
// The published v1 IDs, pinned in-tree: tests/unit/data/v1_frozen/v1-ids.json
// (a copy of the store's), read from the test data directory (TestDataDir()).
// A models test that needs an artifact the store does not hold skips
// (LLMP_SKIP_UNLESS_PUBLISHED below); one that is there and wrong fails.
inline std::string V1IdsPath() { return TestDataDir() + "/v1_frozen/v1-ids.json"; }

// The pinned map (V1IdsPath()): its "names" (v0 artifact ID to name) and
// "artifacts" (v0 artifact ID to v1 ID) objects; both empty when the file is
// not there (a binary run outside CTest without LLMP_TEST_DATA).
struct V1IdMap {
  std::map<std::string, std::string> names;
  std::map<std::string, std::string> ids;
  bool loaded() const { return !names.empty() && !ids.empty(); }
};
inline V1IdMap ReadV1IdMap() {
  const auto path = V1IdsPath();
  return {.names = ReadStringMap(path, "names"), .ids = ReadStringMap(path, "artifacts")};
}

// The v1 ID the pinned map names `name` (its "names" map: "gemma2",
// "gemma3", "gemma26", "gemma26-assistant", "gemma31", "gemma31-assistant",
// "qwen38-gguf", "qwen38-modelopt", "qwen38-modelopt-mtp", "qwen38-mlx",
// "deepseek", "deepseek-iq2xxs", "dspark", "qwen2-fp16", "qwen2-exl3-4.0",
// "qwen2-exl3-4.5", "llama32-1b-q8_0", "llama32-1b-q4_k_m", "qwen38-27b-q4_k_m",
// "qwen38-27b-mtp-q4_0", "qwen38-27b-dflash2-q4_0", "ornith-1.5-35b-a3b-q4_k_m",
// "muse-glimmer-30b-q4_k_m", "glm-4.7-flash-q8_0", and the Qwen-Image composition "qwen-image"
// with its "qwen-image-text-encoder", "qwen-image-transformer" and "qwen-image-vae"), nullopt for
// a name it does not have.
inline std::optional<std::string> V1IdNamed(std::string_view name, const V1IdMap& map) {
  for (const auto& [key, named] : map.names) {
    if (named != name) continue;
    const auto found = map.ids.find(key);
    if (found == map.ids.end()) return std::nullopt;
    return found->second;
  }
  return std::nullopt;
}
inline std::optional<std::string> V1IdNamed(std::string_view name) {
  return V1IdNamed(name, ReadV1IdMap());
}

// What a models test prints when a model it needs is not on this host (owner,
// 2026-12-16: models are not kept on the Sparks, so their tests skip). Each
// argument is a name of the pinned map or a 64-digit v1 ID. Empty when nothing
// is absent. Only a store entry that does not exist is absent: an entry that
// is there and does not open, or has another ID, is the test's to fail, and so
// is a name the pinned map lacks (a failure here, so a typo never reads as a
// skip or a pass; M6 F65). Without the pinned map (a binary run outside CTest,
// no LLMP_TEST_DATA) a name cannot be resolved, and the test skips saying so.
// tools/models-split reads the `model absent:` prefix; keep it at the start of
// each line.
inline std::string AbsentPublished(std::span<const std::string> needed,
                                   const std::string& store = V1Store()) {
  std::string out;
  std::optional<V1IdMap> map;
  for (const auto& what : needed) {
    const bool is_id = what.size() == 64 && what.find_first_not_of("0123456789abcdef") == what.npos;
    std::optional<std::string> id;
    if (is_id) {
      id = what;
    } else {
      if (!map) map = ReadV1IdMap();
      if (!map->loaded())
        return "test data absent: the pinned v1 ID map " + V1IdsPath() +
               " is not there, so the published artifact named " + what +
               " cannot be resolved. Run the test under CTest, or set LLMP_TEST_DATA to "
               "tests/unit/data (or the build tree's tests/unit/data)\n";
      id = V1IdNamed(what, *map);
      if (!id) {
        ADD_FAILURE() << "the pinned v1 ID map " << V1IdsPath() << " names no artifact '" << what
                      << "' (a misspelt name, or an entry the map lacks)";
        out += "unknown artifact name: " + what + "\n";
        continue;
      }
    }
    if (store.empty()) {
      out += "model absent: no published v1 store to look in (set LLMP_TEST_V1_STORE, or HOME for "
             "the standing models directory)\n";
      continue;
    }
    std::error_code error;
    const auto status = std::filesystem::symlink_status(std::filesystem::path(store) / *id, error);
    if (status.type() != std::filesystem::file_type::not_found) continue;
    out += "model absent: published v1 artifact " + (is_id ? *id : what + " (" + *id + ")") +
           " is not in " + store + ". Import it: llmp import <checkpoint> --store " + store +
           "   # checkpoint: mise run archive:catalog -- show " + (is_id ? "<model>" : what) +
           ", staged first with mise run stage -- <org/repo@rev>; the import must publish " + *id +
           "\n";
  }
  return out;
}
template <class... Names>
std::string AbsentPublishedOf(const Names&... names) {
  const std::array<std::string, sizeof...(Names)> needed{std::string(names)...};
  return AbsentPublished(needed);
}

namespace v1_store {

inline constexpr std::string_view kQwen38ModelOptTarget =
    "3d39c0923f2418aaefd4aa2cebe7dbe09bfac67ea7a238d5ea44103012dabc58";
inline constexpr std::string_view kQwen38Gguf =
    "f89c9e119d7c54668bd0eb74d46e6ff72e2279afe22fefa9d5ed1fda043b5f01";
inline constexpr std::string_view kQwen38ModelOptDrafter =
    "bc667e074fd32293f691d4aa81285171f9d07916be236394c3fd8ec2174ec5b4";

}  // namespace v1_store

// For a reference input that was lost and has no recorded recipe: the skip
// message when nothing is at `path`, empty otherwise (a file that is there but
// wrong still fails its test). Not a "model absent" skip, so models-split
// reports it as an unexpected one.
inline std::string LostReferenceInput(const std::string& path) {
  std::error_code error;
  if (std::filesystem::symlink_status(path, error).type() != std::filesystem::file_type::not_found)
    return "";
  return "reference input lost: " + path +
         " is absent and no recipe regenerates its pinned bytes (RE-113); put the original file "
         "back to run this case";
}

}  // namespace llmp::test_support


// GTEST_SKIPs, naming each absent one, unless the published store holds every
// named artifact. It returns from the enclosing void function: in a helper,
// the caller checks IsSkipped().
//
//   LLMP_SKIP_UNLESS_PUBLISHED("gemma3", "gemma3-vision");
#define LLMP_SKIP_UNLESS_PUBLISHED(...)                                                \
  do {                                                                                 \
    if (const std::string llmp_absent =                                                \
            ::llmp::test_support::AbsentPublishedOf(__VA_ARGS__);                      \
        !llmp_absent.empty())                                                          \
      GTEST_SKIP() << llmp_absent;                                                     \
  } while (false)

#endif  // LLMP_TESTS_SUPPORT_V1_FROZEN_H_
