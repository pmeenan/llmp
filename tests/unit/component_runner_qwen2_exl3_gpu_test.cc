// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Actual approved EXL3 artifacts: independent ExLlamaV3 target-likelihood
// controls and full-head 145-row reconstruction plus 16 decode suffix steps.
// Separate same-implementation controls create their own uninterrupted reference
// and exercise checkpoint/spill continuation for the approved G/O fixtures.
// Kept controls retire one native owner, then adopt its authenticated v2 files
// into a fresh owner in the same process; they do not simulate a process crash.
// This diagnostic is not the historical1570-linear or750-statistic TierC gate.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "artifact/artifact.h"
#include "base/build_info.h"
#include "base/bytes.h"
#include "base/json.h"
#include "base/sha256.h"
#include "base/xxh3.h"
#include "checked.h"
#include "compiler_inventory.h"
#include "components/defs.h"
#include "components/step.h"
#include "corpus_score.h"
#include "engine/component_source.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/paged_weights.h"
#include "engine/plan_cache.h"
#include "engine/support.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "kernels/exl3/launch.h"
#include "kernels/exl3/selected_source.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/step_program.h"
#include "kernels/ggml/tensors.h"
#include "kernels/reference/decode.h"
#include "planner/pattern.h"
#include "planner/plan.h"
#include "platform/host_probe.h"
#include "platform/kept_files.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_runtime.h"
#include "reference_spread.h"
#include "runner_kernels.h"
#include "runtime/memory_guard.h"
#include "spec/mapping.h"
#include "spec/mappings/dense.h"
#include "spec/stored.h"
#include "v1_frozen.h"

using llmp::test_support::Checked;

namespace {
namespace fs = std::filesystem;
namespace ar = llmp::artifact;
namespace co = llmp::components;
namespace en = llmp::engine;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace sp = llmp::spec;
namespace ts = llmp::test_support;

// Minimal local receipt helper for the standalone EXL3 `SlotLifecycle::Adopt`
// control test below (the runtime's D-105 kept record retired in R5b2f3).
namespace kept {
inline constexpr std::uint32_t kStageFilesVersion = 3;
struct FileId {
  std::uint64_t device = 0;
  std::uint64_t inode = 0;
  std::optional<std::uint64_t> generation;
  bool operator==(const FileId&) const = default;
};
struct StateFile {
  std::string name;
  FileId id;
  std::uint64_t bytes = 0;
  bool operator==(const StateFile&) const = default;
};
struct Identity {
  std::string build;
  std::string artifact;
  std::string drafter;
  std::string layout;
  bool operator==(const Identity&) const = default;
};
struct Extent {
  std::uint32_t region = 0;
  std::uint32_t index = 0;
  llmp::base::Xxh3Digest digest{};
  bool operator==(const Extent&) const = default;
};
struct Record {
  std::uint32_t version = kStageFilesVersion;
  Identity identity;
  std::uint32_t slot = 0;
  std::vector<StateFile> files;
  std::vector<std::uint64_t> regions;
  std::vector<Extent> extents;
  std::vector<std::int32_t> tokens;
  std::uint32_t cursor = 0;
  std::vector<std::uint64_t> decoding;
  std::int64_t used_unix_ms = 0;
  std::vector<int> checkpoints;
  bool operator==(const Record&) const = default;
};
struct Expected {
  std::uint32_t version = kStageFilesVersion;
  Identity identity;
  std::uint32_t slot = 0;
  std::vector<std::uint64_t> regions;
  std::vector<std::uint64_t> layouts;
  std::uint32_t context = 0;
  std::uint32_t vocabulary = 0;
  std::int64_t now_unix_ms = 0;
  std::int64_t retention_ms = 0;
};
inline std::string Encode(const Record& r) {
  std::ostringstream out;
  out << "v=" << r.version << "\nbuild=" << r.identity.build << "\nartifact=" << r.identity.artifact
      << "\ndrafter=" << r.identity.drafter << "\nlayout=" << r.identity.layout
      << "\nslot=" << r.slot << "\ncursor=" << r.cursor << "\nused=" << r.used_unix_ms << '\n';
  for (const auto& f : r.files) {
    out << "file=" << f.name << ',' << f.id.device << ',' << f.id.inode << ','
        << (f.id.generation ? std::to_string(*f.id.generation) : "none") << ',' << f.bytes << '\n';
  }
  for (const auto bytes : r.regions) out << "region=" << bytes << '\n';
  for (const auto& e : r.extents) {
    out << "extent=" << e.region << ',' << e.index << ',' << llmp::base::ToHex(e.digest) << '\n';
  }
  out << "tokens=";
  for (std::size_t i = 0; i < r.tokens.size(); ++i) {
    if (i != 0) out << ',';
    out << r.tokens[i];
  }
  out << '\n';
  return out.str();
}
inline std::expected<Record, std::string> Decode(std::string_view text) {
  Record r;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const auto nl = text.find('\n', pos);
    const std::string_view line =
        text.substr(pos, nl == std::string_view::npos ? text.size() - pos : nl - pos);
    pos = nl == std::string_view::npos ? text.size() : nl + 1;
    const auto eq = line.find('=');
    if (eq == std::string_view::npos) return std::unexpected("bad receipt line");
    const std::string_view k = line.substr(0, eq);
    const std::string_view v = line.substr(eq + 1);
    const auto parse_u64 = [](std::string_view s) -> std::uint64_t {
      return std::strtoull(std::string(s).c_str(), nullptr, 10);
    };
    if (k == "v")
      r.version = static_cast<std::uint32_t>(parse_u64(v));
    else if (k == "build")
      r.identity.build = std::string(v);
    else if (k == "artifact")
      r.identity.artifact = std::string(v);
    else if (k == "drafter")
      r.identity.drafter = std::string(v);
    else if (k == "layout")
      r.identity.layout = std::string(v);
    else if (k == "slot")
      r.slot = static_cast<std::uint32_t>(parse_u64(v));
    else if (k == "cursor")
      r.cursor = static_cast<std::uint32_t>(parse_u64(v));
    else if (k == "used")
      r.used_unix_ms = static_cast<std::int64_t>(std::strtoll(std::string(v).c_str(), nullptr, 10));
    else if (k == "region")
      r.regions.push_back(parse_u64(v));
    else if (k == "file") {
      std::istringstream ss{std::string(v)};
      std::string name, dev, ino, gen, bytes;
      if (!std::getline(ss, name, ',') || !std::getline(ss, dev, ',') ||
          !std::getline(ss, ino, ',') || !std::getline(ss, gen, ',') || !std::getline(ss, bytes))
        return std::unexpected("bad file entry");
      std::optional<std::uint64_t> g;
      if (gen != "none") g = parse_u64(gen);
      r.files.push_back({.name = name,
                         .id = {.device = parse_u64(dev), .inode = parse_u64(ino), .generation = g},
                         .bytes = parse_u64(bytes)});
    } else if (k == "extent") {
      std::istringstream ss{std::string(v)};
      std::string reg, idx, hex;
      if (!std::getline(ss, reg, ',') || !std::getline(ss, idx, ',') || !std::getline(ss, hex))
        return std::unexpected("bad extent entry");
      if (hex.size() != sizeof(llmp::base::Xxh3Digest) * 2)
        return std::unexpected("bad extent digest length");
      llmp::base::Xxh3Digest digest{};
      for (std::size_t i = 0; i < digest.size(); ++i) {
        const auto nib = [](char c) -> int {
          if (c >= '0' && c <= '9') return c - '0';
          if (c >= 'a' && c <= 'f') return c - 'a' + 10;
          return -1;
        };
        const int hi = nib(hex[i * 2]);
        const int lo = nib(hex[(i * 2) + 1]);
        if (hi < 0 || lo < 0) return std::unexpected("bad extent digest");
        digest[i] = static_cast<std::uint8_t>((hi << 4) | lo);
      }
      r.extents.push_back({.region = static_cast<std::uint32_t>(parse_u64(reg)),
                           .index = static_cast<std::uint32_t>(parse_u64(idx)),
                           .digest = digest});
    } else if (k == "tokens") {
      std::istringstream ss{std::string(v)};
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) r.tokens.push_back(static_cast<std::int32_t>(std::stoi(tok)));
      }
    }
  }
  return r;
}
inline std::expected<void, std::string> Check(const Record& r, const Expected& e) {
  if (r.version != e.version || r.identity != e.identity || r.slot != e.slot ||
      r.regions != e.regions || r.tokens.size() > e.context ||
      e.now_unix_ms - r.used_unix_ms > e.retention_ms)
    return std::unexpected("local kept receipt mismatch");
  return {};
}
}  // namespace kept

// Qwen2.5 0.5B Instruct's vocabulary (the fixture's: its logit rows).
constexpr std::uint32_t kVocab = 151936;

std::string Env(const char* name) {
  const char* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  return value ? value : "";
}
// The checked executable identity a kept conversation records: the
// SHA-256 of this test binary, hashed from /proc/self/exe (empty when it
// cannot be read whole). LLMP_EXL3_KEPT_BINARY_SHA256 may name it, and then
// must be it (docs/experiments/m36-exl3-selected's runs pinned it so).
std::string KeptBinarySha256() {
  std::ifstream in("/proc/self/exe", std::ios::binary);
  if (!in) return {};
  llmp::base::Sha256 hash;
  std::vector<char> block(std::size_t{1} << 20U);
  while (in.read(block.data(), static_cast<std::streamsize>(block.size())) || in.gcount() > 0)
    hash.Update(std::as_bytes(std::span(block.data(), static_cast<std::size_t>(in.gcount()))));
  if (in.bad()) return {};
  auto actual = llmp::base::ToHex(hash.Finish());
  if (const auto named = Env("LLMP_EXL3_KEPT_BINARY_SHA256"); !named.empty() && named != actual)
    return {};
  return actual;
}
// Validate the opened regular file before allocating. Reading is bounded
// even if it changes after fstat; a short read or an extra byte is refused.
std::expected<std::string, std::string> Read(const fs::path& path, std::size_t limit,
                                             bool exact = false) {
  struct File {
    int fd;
    ~File() {
      if (fd >= 0) (void)::close(fd);
    }
  } file{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
  struct stat st{};
  if (file.fd < 0 || ::fstat(file.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0)
    return std::unexpected("fixture is not a readable regular file");
  const auto size = static_cast<std::uint64_t>(st.st_size);
  if (size > limit || (exact && size != limit))
    return std::unexpected("fixture file size differs from its bound");
  std::string bytes(static_cast<std::size_t>(size), '\0');
  std::size_t used = 0;
  while (used < bytes.size()) {
    const auto count = ::read(file.fd, bytes.data() + used, bytes.size() - used);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return std::unexpected("fixture read ended before its checked size");
    used += static_cast<std::size_t>(count);
  }
  char extra = 0;
  ssize_t count = 0;
  do {
    count = ::read(file.fd, &extra, 1);
  } while (count < 0 && errno == EINTR);
  if (count != 0) return std::unexpected("fixture changed or failed after its checked size");
  return bytes;
}
// Bound the prepared safetensors headers too: Artifact::Open checks their
// canonical bytes by bounded streaming comparison within the paid metadata peak.
en::Status HeaderBounds(const fs::path& root) {
  std::error_code error;
  std::size_t files = 0;
  std::uint64_t total = 0;
  fs::directory_iterator at(root / "data", error), end;
  if (error) return std::unexpected("cannot inspect fixture shard headers");
  for (; at != end; at.increment(error)) {
    if (error || ++files > 8) return std::unexpected("too many fixture shards");
    const int fd = ::open(at->path().c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return std::unexpected("cannot inspect fixture shard");
    struct stat st{};
    std::array<unsigned char, 8> header{};
    const bool regular = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode);
    ssize_t got = -1;
    if (regular) {
      do {
        got = ::pread(fd, header.data(), header.size(), 0);
      } while (got < 0 && errno == EINTR);
    }
    (void)::close(fd);
    if (got != 8) return std::unexpected("fixture shard has no bounded header");
    std::uint64_t bytes = 0;
    for (std::size_t i = 0; i < header.size(); ++i) bytes |= std::uint64_t{header[i]} << (8 * i);
    if (bytes > 256 * 1024U || total > 1024 * 1024U - bytes)
      return std::unexpected("fixture shard headers exceed paid parser bound");
    total += bytes;
  }
  if (error || files == 0) return std::unexpected("cannot inspect fixture shard inventory");
  return {};
}
std::string Hash(const std::string& bytes) {
  llmp::base::Sha256 hash;
  hash.Update(std::as_bytes(std::span(bytes)));
  return llmp::base::ToHex(hash.Finish());
}

// Released after the runner, once the node has fenced its work.
class KernelSource final : public en::PagedModel {
 public:
  explicit KernelSource(en::PagedNode& node) : kernels(node, 0, 0) {}
  std::uint32_t stream() const override { return 0; }
  const llmp::catalog::Closure& fence_closure() const override { return nothing_; }
  std::vector<llmp::catalog::ExtentId> managed_extents() const override { return {}; }
  en::Status Release() override {
    std::vector<std::string> problems;
    kernels.Release(problems);
    return en::support::Joined(problems);
  }
  llmp::test_support::RunnerKernels kernels;

 private:
  llmp::catalog::Closure nothing_;
};

pl::StepShape Shape(std::uint32_t past, std::uint32_t rows) {
  return {.phase = rows == 1 ? pl::Phase::kDecode : pl::Phase::kPrefill,
          .segments = {{.slot = 0, .rows = rows, .past = past, .read_cells = 256, .outputs = rows}},
          .read_align = 256};
}

// Same reviewed hard-cap inventory as the DeepSeek first screen, plus actual
// numerical provenance and native physical-table growth: 1,024 MiB metadata/retained native
// programs, 768 MiB for the retained initial IR and observations; their exact sum sets the catalog
// payment below. The external funding note names each phase/owner, including BoundGraph::Bind's
// transient copies. These are source bounds, not measured peaks. Guard metadata before parsing and
// reproduce Lowering::Run's descriptor reservation before TensorArena.
constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
constexpr std::uint64_t kProgramHost = 64 * kMiB;
constexpr std::uint64_t kLaunches = 4096;
constexpr std::uint64_t kRuntimePlans = 1 * (kProgramHost + kLaunches * en::kGraphNodeHostBytes);
static_assert(llmp::ir::Graph::kMaxNodes == 65536 && llmp::ir::Graph::kMaxTensors == 131072);
static_assert(sizeof(void*) == 8 && sizeof(std::string) <= 32 && sizeof(std::vector<void*>) <= 24);
static_assert(sizeof(llmp::ir::Node) <= 208 && sizeof(llmp::ir::TensorDesc) == 176);
static_assert(sizeof(llmp::ir::Binding) <= 24 && sizeof(llmp::format::TensorFormat) == 88);
static_assert(sizeof(pl::Selected) <= 128);
static_assert(sizeof(pl::Match) + sizeof(void*) <= 256);
static_assert(sizeof(pl::RootAlignmentFact) <= 16 && sizeof(kn::InputSlot) <= 512);
static_assert(sizeof(std::pair<llmp::ir::TensorDesc, std::uint64_t>) == 184);
static_assert(sizeof(kg::PlanStep) <= 64 && sizeof(kn::TensorUse) <= 64);
static_assert(llmp::execution::Registry::kMaxImplementations == 1024);
// Op-scoped TunedShape (op, heads, kv_heads, kv_len, experts, active_experts) fits within 64 bytes.
static_assert(sizeof(llmp::execution::TunedShape) <= 64);
static_assert(llmp::ir::kMaxSources == 21 && llmp::ir::kMaxOutputs == 8);
// LegacyDescriptorGrowth pays the additional operand storage.
static_assert(sizeof(llmp::execution::OperandMemory) <= 48 &&
              sizeof(llmp::execution::OperandFormat) == 136 &&
              sizeof(llmp::execution::CapabilityQuery) <= 256);
// The inherited inventory's largest overlapping phase (seven graphs;
// this target uses fewer) and the fixed screen's additional live owners.
constexpr std::uint64_t kInheritedCompiler =
    2526477744ULL + llmp::test_support::compiler_inventory::kLegacyCompilerGrowth;
struct BoundStepAbi {
  std::variant<kg::Kernel, kg::RmsNormMulKernel, std::unique_ptr<kg::BoundSelectedCall>> kernel;
  std::vector<void*> nodes;
  std::uint8_t lane = 0;
};
static_assert(sizeof(BoundStepAbi) <= 128 && sizeof(llmp::execution::Choice) <= 40 &&
              sizeof(llmp::execution::Plan::Step) <= 80);
// Source pointers at GGML_MAX_SRC (12 since GGML patch 0023, F4a), which
// covers ir::kMaxSources (11).
constexpr std::uint64_t kBindCopies =
    3 * kLaunches * (40 + 80 + 2 * 129 + 128 + 12 * 8 + 8 + 128) + 256 * 1024 + kMiB;
static_assert(kBindCopies == 10379264);
constexpr std::uint64_t kMetadataOwners =
    3 * ar::kMaxDirectoryEntries * (32 + 2 * 256) +  // directory names/growth
    192 * kMiB +                                     // overlapping bounded JSON documents
    128 * kMiB +                                     // artifact/spec/bindings/catalog owners
    2 * 192 * kMiB + kBindCopies + 4096 * 16384ULL +
    4 * kMiB;  // selected calls, profile facts and transient operands
constexpr std::uint64_t kObservationOwners =
    209977600 +                                        // one extra hard-cap IR graph envelope
    std::uint64_t{145} * 151936 * sizeof(float) +      // complete oracle
    3 * std::uint64_t{145} * 151936 * sizeof(float) +  // outputs, joined row copy, growth overlap
    16 * kMiB;                                         // histories, script, headers, rounding
// The old 2,560MiB subcategory no longer fits; retain the actual whole-owner
// admission checks below rather than inventing a larger rounded subcategory.
static_assert(kMetadataOwners <= 1024 * kMiB);
static_assert(kObservationOwners <= 768 * kMiB);
constexpr std::uint64_t kDomainCap = std::uint64_t{8} << 30U;
constexpr std::size_t kTokenLimit = 1040 * 8;
constexpr std::size_t kOracleBytes = std::size_t{145} * 151936 * sizeof(float);
constexpr std::size_t kFullOracleBytes = std::size_t{161} * 151936 * sizeof(float);
constexpr std::uint64_t kFullRuntimePlans = 2 * kRuntimePlans;
constexpr std::uint64_t kStateCopyLimit = 16 * kMiB;
constexpr std::uint64_t kStateCopies = 2 * kStateCopyLimit;
constexpr std::uint64_t kStateMetadata = kMiB;
static_assert(sizeof(en::SlotLifecycle::Range) <= 32);
// Three persistent range vectors plus temporary returned/copy lists and growth;
// two1024-entry generation capacities and fixed owner/report bookkeeping.
static_assert(12 * 512 * 32 + 2 * 1024 * 16 + 64 * 1024 <= kStateMetadata);
static_assert(kStateCopyLimit <= kOracleBytes);
constexpr std::uint64_t kFullMetadataOwners = kMetadataOwners + kProgramHost;
constexpr std::uint64_t kFullObservationOwners =
    kObservationOwners + kFullOracleBytes - kOracleBytes;
static_assert(kFullMetadataOwners <= 1024 * kMiB);
static_assert(kFullObservationOwners <= 768 * kMiB);
// The complete retained-observation/control envelope exceeds the previous
// 4GiB payment by349,872 bytes with the new physical/provenance types. Derive
// its payment from the actual owner sum, rounded to the catalog's2MiB extent.
constexpr std::uint64_t kHostRequired =
    kInheritedCompiler + kFullMetadataOwners + kFullObservationOwners + 8 * kMiB + kStateMetadata;
constexpr std::uint64_t kHostAllowance = ((kHostRequired + 2 * kMiB - 1) / (2 * kMiB)) * (2 * kMiB);
static_assert(kInheritedCompiler + kMetadataOwners + kObservationOwners <= kHostAllowance);
static_assert(kHostRequired <= kHostAllowance);

std::expected<std::vector<std::int32_t>, std::string> HeldOutPrefix(const std::string& bytes,
                                                                    std::size_t count = 145) {
  // Identical full-file authority to the historical EXL3 LoadIds helper.
  if (bytes.size() != kTokenLimit ||
      Hash(bytes) != "6dd8da897821f5615e7796f4d882795faf306a941f050e2eb68b619096e3fb0c")
    return std::unexpected("not the sealed legacy held-out IDs");
  std::vector<std::int32_t> tokens;
  if (count != 145 && count != 161) return std::unexpected("unpaid EXL3 trajectory length");
  tokens.reserve(count);
  for (std::size_t i = 0; i < 1040; ++i) {
    std::uint64_t id = 0;
    for (std::size_t b = 0; b < 8; ++b)
      id |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i * 8 + b])) << (8 * b);
    if (id >= 151936) return std::unexpected("held-out ID is outside the vocabulary");
    if (i < count) tokens.push_back(static_cast<std::int32_t>(id));
  }
  return tokens;
}

en::Status NativeReservation(const kn::LowerInput& input) {
  const auto& p = input.plan.graph;
  if (input.token->shape.stage != 0 || p.nodes().size() > 4096 || p.tensor_count() > 16384 ||
      input.token->step.inputs.size() > 256 || input.token->step.weights.size() > 4096 ||
      input.token->step.state.size() > 4096 || !input.token->step.saves.empty())
    return std::unexpected("screen bindings exceed paid single-stage inventory");
  const auto inventory = kg::LowerConstructionOf(input);
  if (!inventory) return std::unexpected(inventory.error().detail);
  const auto descriptors = inventory->descriptors;
  if (descriptors > 65536) return std::unexpected("screen native descriptors exceed paid bound");
  std::uint64_t traversal = 2;
  while (traversal / 2 < descriptors) traversal *= 2;
  if (descriptors * ggml_tensor_overhead() + traversal * sizeof(void*) + 4096 > (32U << 20U))
    return std::unexpected("screen native arena exceeds paid bound");
  return {};
}

// Same fixed plan-name/report inventory as the FP16 scorer. CorpusScore owns
// and charges its additional bounded IDs/history/output/row buffers separately.
static_assert(kInheritedCompiler + kFullMetadataOwners + kFullObservationOwners + 8 * kMiB +
                  kStateMetadata <=
              kHostAllowance);

using SelectedProfile = llmp::kernels::exl3::FrozenCache;
constexpr std::string_view ProfileName(SelectedProfile profile) {
  switch (profile) {
    case SelectedProfile::k40G:
      return "40g";
    case SelectedProfile::k45G:
      return "45g";
    case SelectedProfile::k40O:
      return "40o";
    case SelectedProfile::k45O:
      return "45o";
  }
  return {};
}
struct KeptRestart {
  // Transferred only after successful teardown; never a second oracle allocation.
  std::string oracle, record_sha, layout, binary_sha, seal;
  std::optional<llmp::platform::FileIdentity> file;
  std::vector<en::SlotLifecycle::Range> final_pages;
  std::uint64_t final_bytes = 0, saved_bytes = 0;
  std::array<std::string, 2> actual_plans;
  bool prepared = false, retired = false, complete = false;
};
static_assert(sizeof(KeptRestart) <= 512);
static_assert(sizeof(kept::Record) <= 512 && sizeof(kept::Expected) <= 512);
static_assert(sizeof(kept::Extent) <= 64 && sizeof(en::SlotLifecycle::Range) <= 32);
constexpr std::size_t kKeptRecordLimit = 8192;
constexpr std::uint64_t kKeptMetadata = 512 * 1024;
static_assert(12 * 512 * 32 + 2 * 1024 * 16 + 64 * 1024 + kKeptMetadata <= kStateMetadata);
// Address witnesses and the retained PagedWeights list coexist with Evict's
// by-value list (moved into EvictProgram, not copied again). Generation storage
// is already in the old state allowance. 4 KiB covers vector/receipt objects,
// two recipe strings and fixed program bookkeeping; no per-extent text report.
constexpr std::uint64_t kReloadMetadata = 64 * 1024;
static_assert(sizeof(llmp::catalog::ExtentId) == 8);
static_assert(4096 * sizeof(std::uint64_t) + 2 * 1024 * sizeof(llmp::catalog::ExtentId) + 4096 <=
              kReloadMetadata);
static_assert(12 * 512 * 32 + 2 * 1024 * 16 + 64 * 1024 + kKeptMetadata + kReloadMetadata <=
              kStateMetadata);

bool ReloadInventoryFits(std::size_t resources, std::size_t extents, std::size_t extent_capacity) {
  return resources > 0 && resources <= 4096 && extents > 0 && extents <= 1024 &&
         extent_capacity >= extents && extent_capacity <= 1024;
}
bool ReloadGenerationMatches(std::pair<std::uint64_t, std::uint64_t> before,
                             std::pair<std::uint64_t, std::uint64_t> after) {
  return after.first == before.first && after.second > before.second;
}
static_assert(2 * kStateCopyLimit <= kOracleBytes);

// A complete owned in-process receipt, separate from the durable v2 record.
// It binds the actual selected program evidence that Setup cannot obtain.
std::string KeptSeal(const KeptRestart& proof) {
  llmp::base::Sha256 hash;
  hash.Update(proof.record_sha).Update(proof.layout).Update(proof.binary_sha);
  for (const auto& plan : proof.actual_plans) hash.Update(plan);
  hash.Update(std::to_string(proof.final_bytes))
      .Update(":")
      .Update(std::to_string(proof.saved_bytes))
      .Update(":");
  if (proof.file) {
    hash.Update(std::to_string(proof.file->device))
        .Update(":")
        .Update(std::to_string(proof.file->inode))
        .Update(":")
        .Update(proof.file->generation ? std::to_string(*proof.file->generation) : "none");
  }
  for (const auto& range : proof.final_pages)
    hash.Update(":")
        .Update(std::to_string(range.region))
        .Update(":")
        .Update(std::to_string(range.offset))
        .Update(":")
        .Update(std::to_string(range.bytes));
  return llmp::base::ToHex(hash.Finish());
}

bool CanStoreKeptSnapshots(std::uint32_t compared, std::uint64_t final_bytes,
                           std::uint64_t saved_bytes) {
  return compared >= 145 && compared <= 161 && final_bytes > 0 && saved_bytes > 0 &&
         final_bytes <= kStateCopyLimit && saved_bytes <= kStateCopyLimit;
}

struct Lifetime {
  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::string tokens_bytes, oracle;
  std::vector<std::int32_t> tokens;
  std::optional<ar::Artifact> artifact;
  std::vector<sp::SourceValue> values;
  std::optional<sp::Source> source;
  std::optional<sp::ModelSpec> spec;
  std::optional<llmp::model::StateLayoutDerived> layout;
  std::optional<co::StepGraph> step;
  std::vector<pl::StepShape> shapes;
  std::map<std::pair<llmp::ir::WeightRef, llmp::format::PartRole>, std::uint32_t> resource;
  std::unique_ptr<KernelSource> kernel;
  std::unique_ptr<en::ModelRunner> runner;
  std::vector<en::PagedModel*> entered;
  std::array<ts::CorpusPlanRecord, 2> corpus_plans{};
  std::optional<en::WaveComposer> corpus_composer;
  std::unique_ptr<ts::CorpusScore> corpus_scorer;
  std::array<ts::CorpusTargetScore, 803> corpus_scores{};
  std::size_t corpus_score_count = 0;
  void* saved_state = nullptr;
  void* state_readback = nullptr;
  std::vector<llmp::catalog::ExtentId> state_copy_extents;
  std::vector<en::SlotLifecycle::Range> saved_pages, saved_footprint, final_pages;
  std::uint32_t saved_positions = 0;
  std::uint64_t saved_bytes = 0, final_bytes = 0;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> weight_generations;
  std::shared_ptr<KeptRestart> kept;
  std::array<std::string, 2> planned_recipes;
  SelectedProfile selected_profile = SelectedProfile::k40G;
  // Retained across request retirement, including any unknown completion.
  std::vector<std::uint64_t> reload_addresses;
  std::array<std::string, 2> reload_recipes;
  std::uint64_t reload_backings = 0, programs_created = 0, reload_programs = 0,
                reload_state_bytes = 0;
  bool reload_verified = false;
  bool kept_resume = false, kept_completed = false;
  int kept_dir = -1;
  ~Lifetime() {
    if (kept_dir >= 0) (void)::close(kept_dir);
  }
};

// A baseline prefix may be reused only after all its output rows were compared.
// The suffix reference remains live through the end of both restore controls.
bool CanStoreFinalState(std::uint32_t compared_prefix, std::uint64_t bytes) {
  return compared_prefix == 145 && bytes > 0 && bytes <= kStateCopyLimit && bytes <= kOracleBytes;
}

en::Status StateBuffers(Lifetime& life) {
  if (!life.saved_state) {
    const auto occupied = life.node.catalog().OccupancyOf(life.node.domain()).Total().value();
    if (occupied > kDomainCap || kStateCopies > kDomainCap - occupied)
      return std::unexpected("EXL3 state buffers exceed checked domain");
    auto saved = life.node.Pinned(kStateCopyLimit, 0, life.state_copy_extents);
    if (!saved) return std::unexpected(saved.error());
    life.saved_state = *saved;
    auto readback = life.node.Pinned(kStateCopyLimit, 0, life.state_copy_extents);
    if (!readback) return std::unexpected(readback.error());
    life.state_readback = *readback;
  }
  return {};
}

en::Status SaveState(Lifetime& life, bool checkpoint) {
  auto& slots = life.runner->slots();
  if (slots.stages() != 1 || slots.layout(0).bytes > kStateCopyLimit)
    return std::unexpected("EXL3 state exceeds paid single-stage copy bound");
  life.saved_positions = slots.positions(0);
  life.saved_footprint = slots.live(0, 0).used_ranges();
  if (checkpoint) {
    auto pages = slots.CheckpointRanges(0, life.saved_positions);
    if (!pages) return std::unexpected(pages.error());
    life.saved_pages = std::move(*pages);
  } else {
    life.saved_pages = life.saved_footprint;
  }
  if (life.saved_pages.empty() || life.saved_pages.size() > 512 ||
      life.saved_footprint.size() > 512)
    return std::unexpected("EXL3 state range inventory exceeds its bound");
  life.saved_bytes = 0;
  for (const auto& range : life.saved_pages) {
    if (range.region != 0 || range.bytes == 0 || range.bytes > kStateCopyLimit - life.saved_bytes)
      return std::unexpected("EXL3 state copy bytes exceed their bound");
    life.saved_bytes += range.bytes;
  }
  if (auto allocated = StateBuffers(life); !allocated) return allocated;
  return slots.CopyState(0, life.saved_state, life.saved_pages, true);
}

bool SameRanges(std::span<const en::SlotLifecycle::Range> a,
                std::span<const en::SlotLifecycle::Range> b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].region != b[i].region || a[i].offset != b[i].offset || a[i].bytes != b[i].bytes)
      return false;
  return true;
}

en::Status CheckSavedState(Lifetime& life) {
  auto& slots = life.runner->slots();
  if (slots.positions(0) != life.saved_positions || slots.spilled(0) || slots.restoring(0) ||
      !SameRanges(slots.live(0, 0).used_ranges(), life.saved_footprint))
    return std::unexpected("EXL3 restored state counters or footprint differ");
  if (auto copied = slots.CopyState(0, life.state_readback, life.saved_pages, true); !copied)
    return copied;
  if (std::memcmp(life.saved_state, life.state_readback,
                  static_cast<std::size_t>(life.saved_bytes)) != 0)
    return std::unexpected("EXL3 restored state bytes differ");
  return {};
}

std::string ActualRecipe(const ts::CorpusPlanRecord& record) {
  llmp::base::Sha256 hash;
  hash.Update(llmp::base::ToHex(record.identity));
  for (const auto& name : record.implementations) hash.Update(name).Update("\n");
  return llmp::base::ToHex(hash.Finish());
}

// This guard is transparent except for refusing an unqualified recipe before Run.
class KeptProgram final : public kn::StepProgram {
 public:
  KeptProgram(std::unique_ptr<kn::StepProgram> inner, ts::CorpusPlanRecord& record, Lifetime& life)
      : inner_(std::move(inner), record), record_(record), life_(life) {
    ++life_.programs_created;
  }
  void ConstructionPaid() override {
    if (construction_transferred_) return;
    construction_transferred_ = true;
    inner_.ConstructionPaid();
    kn::StepProgram::ConstructionPaid();
  }
  std::uint64_t scratch_bytes() const override { return inner_.scratch_bytes(); }
  std::uint64_t pool_bytes() const override { return inner_.pool_bytes(); }
  std::uint64_t private_pool_bytes() const override { return inner_.private_pool_bytes(); }
  std::uint64_t lane_scratch_bytes() const override { return inner_.lane_scratch_bytes(); }
  kn::PlanCoverage plan_coverage() const override { return inner_.plan_coverage(); }
  std::uint64_t host_bytes() const override { return inner_.host_bytes() + sizeof(*this); }
  std::uint64_t launches() const override { return inner_.launches(); }
  std::span<const kn::InputSlot> inputs() const override { return inner_.inputs(); }
  std::span<const kn::OutputSlot> outputs() const override { return inner_.outputs(); }
  std::span<const kn::TensorUse> tensors() const override { return inner_.tensors(); }
  const llmp::execution::BoundPlan* bound() const override { return inner_.bound(); }
  void StreamPlanReport(const kn::PlanReportSink& sink) const override {
    inner_.StreamPlanReport(sink);
  }
  bool capturable() const override { return inner_.capturable(); }
  std::expected<void, kn::StepFailure> Position(std::span<const std::uint32_t> past) override {
    return inner_.Position(past);
  }
  std::expected<void, kn::StepFailure> Bind(kn::StepLaunch& launch) override {
    if (auto result = inner_.Bind(launch); !result) return result;
    if (life_.reload_verified &&
        (life_.programs_created != life_.reload_programs ||
         ActualRecipe(record_) != life_.reload_recipes[record_.rows == 145 ? 0 : 1]))
      return std::unexpected(
          kn::StepFailure{.detail = "reload changed its retained selected program"});
    if (life_.kept_resume && (life_.kept->seal != KeptSeal(*life_.kept) || record_.rows != 1 ||
                              ActualRecipe(record_) != life_.kept->actual_plans[1]))
      return std::unexpected(kn::StepFailure{.detail = "kept execution recipe differs"});
    return {};
  }
  std::expected<void, kn::StepFailure> Run(kn::StepLaunch& launch,
                                           llmp::providers::NativeStream stream) const override {
    return inner_.Run(launch, stream);
  }

 private:
  bool construction_transferred_ = false;
  ts::CorpusProgram inner_;
  ts::CorpusPlanRecord& record_;
  Lifetime& life_;
};
static_assert(sizeof(KeptProgram) < 1024);

std::string PlannedRecipe(const kn::LowerInput& input, const llmp::execution::Registry& registry) {
  llmp::base::Sha256 hash;
  hash.Update(llmp::base::ToHex(input.plan.graph.Digest()));
  for (const auto& selected : input.plan.steps) {
    hash.Update(llmp::base::ToHex(registry.identity(selected.implementation)))
        .Update(selected.group)
        .Update("\n")
        .Update(selected.batch)
        .Update("\n")
        .Update(std::to_string(selected.lane));
    for (const auto single : selected.singles)
      hash.Update(llmp::base::ToHex(registry.identity(single)));
    for (const auto group : selected.single_groups) hash.Update(group).Update("\n");
  }
  return llmp::base::ToHex(hash.Finish());
}

kept::Identity KeptIdentity(const Lifetime& life, SelectedProfile profile) {
  const auto& build = llmp::base::GetBuildInfo();
  return {.build = std::string(build.version) + ":" + std::string(build.commit) + ":" +
                   life.kept->binary_sha + ":" + std::string(ProfileName(profile)) + ":" +
                   life.planned_recipes[0] + ":" + life.planned_recipes[1],
          .artifact = life.artifact->id(),
          .drafter = {},
          .layout = life.runner->slots().kept_layout_id()};
}

en::Status ReportKeptPlans(const Lifetime& life, bool resumed) {
  std::ostringstream report;
  const auto profile = life.selected_profile;
  const bool mixed_rate = profile == SelectedProfile::k45G || profile == SelectedProfile::k45O;
  const bool optimized = profile == SelectedProfile::k40O || profile == SelectedProfile::k45O;
  const std::string prefix = "exl3.pinned." + std::string(ProfileName(profile)) + ".";
  for (const auto& record : life.corpus_plans) {
    if (resumed && record.rows == 145) {
      if (record.runs != 0) return std::unexpected("fresh kept owner executed a prefill");
      continue;
    }
    const auto expected_runs = record.rows == 145 ? 2U : resumed ? 4U : 28U;
    if (record.runs != expected_runs || record.implementations.empty())
      return std::unexpected("kept actual recipe execution inventory differs");
    const auto count = [&](const char* name) {
      return std::ranges::count(record.implementations, prefix + name);
    };
    const auto total = std::ranges::count_if(
        record.implementations, [](const std::string& name) { return name.starts_with("exl3."); });
    if (record.rows == 145) {
      if (count("linear.reconstruct") != 169 || count("bias_add") != 72 || total != 241)
        return std::unexpected("kept reconstruction recipe differs");
    } else if (record.rows != 1 ||
               count("linear.gemv") != (optimized ? (mixed_rate ? 14 : 48) : 0) ||
               count("linear.gemm") != (optimized ? (mixed_rate ? 35 : 1) : 49) ||
               count("multi_linear.mgemm") != 24 ||
               std::ranges::count(record.implementations, "exl3.device.sibling3_linear.mgemm") !=
                   24 ||
               count("bias_add") != 72 || total != 169) {
      return std::unexpected("kept scalar recipe differs");
    }
    report << "rows=" << record.rows << " bound_plan=" << llmp::base::ToHex(record.identity)
           << " run_or_record=" << record.runs << '\n';
    for (const auto& name : record.implementations) report << name << '\n';
  }
  testing::Test::RecordProperty(resumed ? "kept_resumed_programs" : "kept_predecessor_programs",
                                report.str());
  testing::Test::RecordProperty(resumed ? "kept_resumed_recipe" : "kept_predecessor_recipe",
                                KeptIdentity(life, life.selected_profile).build);
  return {};
}

struct ClosedFile {
  int fd;
  ~ClosedFile() {
    if (fd >= 0) (void)::close(fd);
  }
};

en::Status CheckKeptFile(Lifetime& life, const kept::Record& record, bool sync) {
  auto opened = llmp::platform::OpenPrivateFile(life.kept_dir, "slot-0.state", {.write = sync});
  if (!opened) return std::unexpected("kept state file cannot reopen");
  ClosedFile closed{opened->fd};
  if (!life.kept->file || opened->identity != *life.kept->file || record.files.size() != 1 ||
      opened->bytes != record.files[0].bytes || opened->bytes > kStateCopyLimit)
    return std::unexpected("kept state file identity or extent differs");
  if (sync && !llmp::platform::SyncFileData(opened->fd))
    return std::unexpected("kept state data did not sync");
  if (!life.state_readback || record.extents.empty() || record.extents.size() > 8)
    return std::unexpected("kept file hash inventory exceeds paid bound");
  std::uint64_t packed = 0;
  for (const auto& extent : record.extents) {
    const auto offset = std::uint64_t{extent.index} * en::kPagedExtent;
    if (extent.region != 0 || offset > opened->bytes || en::kPagedExtent > opened->bytes - offset ||
        en::kPagedExtent > kStateCopyLimit - packed)
      return std::unexpected("kept file extent is outside the admitted range");
    std::size_t read = 0;
    while (read < en::kPagedExtent) {
      const auto count = ::pread(opened->fd, static_cast<char*>(life.state_readback) + read,
                                 en::kPagedExtent - read, static_cast<off_t>(offset + read));
      if (count < 0 && errno == EINTR) continue;
      if (count <= 0) return std::unexpected("kept file extent read failed");
      read += static_cast<std::size_t>(count);
    }
    const auto bytes = std::span(static_cast<const std::byte*>(life.state_readback), read);
    if (llmp::base::Xxh3_128(bytes) != extent.digest ||
        std::memcmp(life.state_readback, life.oracle.data() + kStateCopyLimit + packed, read) != 0)
      return std::unexpected("kept file bytes differ from completed state");
    packed += read;
  }
  if (packed != life.kept->saved_bytes)
    return std::unexpected("kept file hash did not cover complete saved state");
  return {};
}

en::Status PublishKept(Lifetime& life) {
  auto& slots = life.runner->slots();
  auto& receipt = *life.kept;
  if (slots.positions(0) != 157 || !slots.spilled(0) || !slots.kept_whole(0) ||
      life.saved_pages.empty() || life.saved_pages.size() > 8 ||
      slots.layout(0).bytes > kStateCopyLimit || slots.layout(0).bytes % en::kPagedExtent != 0)
    return std::unexpected("kept publication exceeds exact whole-extent domain");
  receipt.file = slots.live(0, 0).spill_identity();
  if (!receipt.file) return std::unexpected("kept spill did not use its named file");
  receipt.layout = slots.kept_layout_id();
  kept::Record record;
  record.version = kept::kStageFilesVersion;
  if (life.planned_recipes[0].size() != 64 || life.planned_recipes[1].size() != 64)
    return std::unexpected("kept setup did not measure both recipes");
  record.identity = KeptIdentity(life, life.selected_profile);
  if (record.identity.build.size() > 1024 || record.identity.layout.size() > 1024)
    return std::unexpected("kept identity exceeds metadata allowance");
  record.regions = {slots.layout(0).bytes};
  record.files = {{.name = "slot-0.state",
                   .id = {.device = receipt.file->device,
                          .inode = receipt.file->inode,
                          .generation = receipt.file->generation},
                   .bytes = record.regions[0]}};
  record.tokens.assign(life.tokens.begin(), life.tokens.begin() + 157);
  record.cursor = 157;
  record.used_unix_ms = 1;  // Fixed synthetic retention coordinate, not elapsed wall time.
  std::uint64_t packed = 0;
  for (const auto& range : life.saved_pages) {
    if (range.region != 0 || range.offset % en::kPagedExtent || range.bytes != en::kPagedExtent ||
        range.offset > record.regions[0] || range.bytes > record.regions[0] - range.offset ||
        range.bytes > kStateCopyLimit - packed)
      return std::unexpected("kept state is not the admitted whole-extent footprint");
    record.extents.push_back({.region = 0,
                              .index = static_cast<std::uint32_t>(range.offset / en::kPagedExtent),
                              .digest = llmp::base::Xxh3_128(std::span(
                                  static_cast<const std::byte*>(life.saved_state) + packed,
                                  static_cast<std::size_t>(range.bytes)))});
    packed += range.bytes;
  }
  if (packed != receipt.saved_bytes) return std::unexpected("kept footprint byte count differs");
  if (auto checked = CheckKeptFile(life, record, true); !checked) return checked;
  const auto text = kept::Encode(record);
  if (text.size() > kKeptRecordLimit || llmp::base::json::ParseWorkingBytes(text) > 256 * 1024)
    return std::unexpected("kept record exceeds prepaid parse bound");
  receipt.record_sha = Hash(text);
  if (!llmp::platform::ReplacePrivateFile(life.kept_dir, "slot-0.record", text))
    return std::unexpected("kept record publication failed");
  receipt.seal = KeptSeal(receipt);
  receipt.prepared = true;
  testing::Test::RecordProperty("kept_record_sha256", receipt.record_sha);
  testing::Test::RecordProperty("kept_layout", receipt.layout);
  return {};
}

std::expected<std::vector<en::SlotLifecycle::Range>, std::string> ReadKept(Lifetime& life) {
  auto text = llmp::platform::ReadPrivateFile(life.kept_dir, "slot-0.record", kKeptRecordLimit);
  if (!text || Hash(*text) != life.kept->record_sha ||
      llmp::base::json::ParseWorkingBytes(*text) > 256 * 1024)
    return std::unexpected("kept record seal or parse bound differs");
  auto record = kept::Decode(*text);
  if (!record) return std::unexpected(record.error());
  auto& slots = life.runner->slots();
  const kept::Expected expected{.version = kept::kStageFilesVersion,
                                .identity = KeptIdentity(life, life.selected_profile),
                                .slot = 0,
                                .regions = {slots.layout(0).bytes},
                                .layouts = {slots.layout(0).bytes},
                                .context = slots.layout(0).context,
                                .vocabulary = 151936,
                                .now_unix_ms = 1,
                                .retention_ms = 1};
  if (auto checked = kept::Check(*record, expected); !checked)
    return std::unexpected(checked.error());
  if (record->tokens.size() != 157 || record->cursor != 157 || !record->decoding.empty() ||
      !record->checkpoints.empty() || record->extents.empty() || record->extents.size() > 8 ||
      !std::equal(record->tokens.begin(), record->tokens.end(), life.tokens.begin()) ||
      record->files.size() != 1 || !life.kept->file ||
      record->files[0].id != kept::FileId{.device = life.kept->file->device,
                                          .inode = life.kept->file->inode,
                                          .generation = life.kept->file->generation})
    return std::unexpected("kept record differs from admitted complete footprint");
  auto wrong = expected;
  const bool mixed_profile = life.selected_profile == SelectedProfile::k45G ||
                             life.selected_profile == SelectedProfile::k45O;
  const auto other_profile =
      mixed_profile ? (life.selected_profile == SelectedProfile::k45G ? SelectedProfile::k45O
                                                                      : SelectedProfile::k45G)
                    : (life.selected_profile == SelectedProfile::k40G ? SelectedProfile::k40O
                                                                      : SelectedProfile::k40G);
  wrong.identity = KeptIdentity(life, other_profile);
  if (kept::Check(*record, wrong)) return std::unexpected("kept record accepted another profile");
  wrong = expected;
  wrong.identity.build += ":wrong-plan";
  if (kept::Check(*record, wrong)) return std::unexpected("kept record accepted another plan");
  if (auto checked = CheckKeptFile(life, *record, false); !checked)
    return std::unexpected(checked.error());
  std::vector<en::SlotLifecycle::Range> footprint;
  for (const auto& extent : record->extents)
    footprint.push_back({.region = extent.region,
                         .offset = std::uint64_t{extent.index} * en::kPagedExtent,
                         .bytes = en::kPagedExtent});
  return footprint;
}

TEST(ComponentRunnerExl3Inputs, KeptSnapshotsAndRecipeReceiptRefuseChangedAuthority) {
  EXPECT_FALSE(CanStoreKeptSnapshots(144, 1, 1));
  EXPECT_FALSE(CanStoreKeptSnapshots(162, 1, 1));
  EXPECT_FALSE(CanStoreKeptSnapshots(157, 0, 1));
  EXPECT_FALSE(CanStoreKeptSnapshots(157, 1, 0));
  EXPECT_FALSE(CanStoreKeptSnapshots(157, kStateCopyLimit + 1, 1));
  EXPECT_FALSE(CanStoreKeptSnapshots(157, 1, kStateCopyLimit + 1));
  EXPECT_TRUE(CanStoreKeptSnapshots(157, kStateCopyLimit, kStateCopyLimit));
  KeptRestart receipt;
  receipt.record_sha = std::string(64, 'a');
  receipt.actual_plans = {std::string(64, 'b'), std::string(64, 'c')};
  receipt.final_pages = {{.region = 0, .offset = 0, .bytes = en::kPagedExtent}};
  const auto original = KeptSeal(receipt);
  receipt.actual_plans[1][0] = 'd';
  EXPECT_NE(KeptSeal(receipt), original);
  receipt.actual_plans[1][0] = 'c';
  EXPECT_EQ(KeptSeal(receipt), original);
  receipt.final_pages[0].offset = en::kPagedExtent;
  EXPECT_NE(KeptSeal(receipt), original);
}

TEST(ComponentRunnerExl3Inputs, FinalStateStorageRequiresConsumedPrefixAndBoundedBytes) {
  EXPECT_FALSE(CanStoreFinalState(0, 1));
  EXPECT_FALSE(CanStoreFinalState(144, 1));
  EXPECT_FALSE(CanStoreFinalState(146, 1));
  EXPECT_FALSE(CanStoreFinalState(145, 0));
  EXPECT_FALSE(CanStoreFinalState(145, kStateCopyLimit + 1));
  EXPECT_TRUE(CanStoreFinalState(145, kStateCopyLimit));
}

// Covers assertion returns and every setup failure too. Teardown is once;
// any refusal retains the complete graph of owners, including the node and
// catalog payment. No provider, borrowed spec or callback target is freed
// while a pending state preparation or device operation may still use it.
struct Retire {
  void operator()(Lifetime* life) const {
    const auto retired = life->node.TearDown(life->entered);
    EXPECT_TRUE(retired.has_value()) << (retired ? "" : retired.error());
    if (retired) {
      if (life->kept && !life->kept_resume && life->kept->prepared) {
        life->kept->oracle = std::move(life->oracle);
        life->kept->retired = true;
      }
      if (life->kept && life->kept_resume && life->kept_completed) life->kept->complete = true;
      delete life;
    }
  }
};
using Owner = std::unique_ptr<Lifetime, Retire>;

bool FitsDomain(std::uint64_t available) {
  return available >= kDomainCap && available - kDomainCap >= llmp::runtime::kUncountedMargin;
}

TEST(ComponentRunnerExl3Inputs, ChecksTheWholeDomainBeforeStartup) {
  EXPECT_FALSE(FitsDomain(0));
  EXPECT_FALSE(FitsDomain(kDomainCap - 1));
  EXPECT_FALSE(FitsDomain(kDomainCap + llmp::runtime::kUncountedMargin - 1));
  EXPECT_TRUE(FitsDomain(kDomainCap + llmp::runtime::kUncountedMargin));
  EXPECT_TRUE(FitsDomain(std::numeric_limits<std::uint64_t>::max()));
}

TEST(ComponentRunnerExl3Inputs, RefusesOversizeAndWrongLengthFilesBeforeReading) {
  struct Temporary {
    std::string path = testing::TempDir() + "/qwen2-input-XXXXXX";
    int fd = ::mkstemp(path.data());
    ~Temporary() {
      if (fd >= 0) {
        (void)::close(fd);
        (void)::unlink(path.c_str());
      }
    }
  } file;
  ASSERT_GE(file.fd, 0);
  ASSERT_EQ(::write(file.fd, "abcde", 5), 5);
  const auto exact = Read(file.path, 5, true);
  ASSERT_TRUE(exact.has_value()) << exact.error();
  EXPECT_EQ(*exact, "abcde");
  EXPECT_FALSE(Read(file.path, 4));
  EXPECT_FALSE(Read(file.path, 6, true));
  ASSERT_EQ(::ftruncate(file.fd, static_cast<off_t>(kOracleBytes + 1)), 0);
  const auto oversized = Read(file.path, kOracleBytes, true);
  ASSERT_FALSE(oversized.has_value());
  EXPECT_EQ(oversized.error(), "fixture file size differs from its bound");
  EXPECT_FALSE(Read(testing::TempDir(), kTokenLimit));
  EXPECT_FALSE(HeldOutPrefix("abcde"));
  EXPECT_FALSE(HeldOutPrefix(std::string(kTokenLimit, '\0')));
}

TEST(ComponentRunnerExl3Inputs, ReloadWitnessRefusesUnpaidOrChangedIdentity) {
  EXPECT_TRUE(ReloadInventoryFits(4096, 1024, 1024));
  EXPECT_FALSE(ReloadInventoryFits(4097, 1024, 1024));
  EXPECT_FALSE(ReloadInventoryFits(4096, 1025, 1025));
  EXPECT_FALSE(ReloadInventoryFits(1, 1, 1025));
  EXPECT_FALSE(ReloadInventoryFits(1, 2, 1));
  EXPECT_FALSE(ReloadInventoryFits(0, 1, 1));
  EXPECT_TRUE(ReloadGenerationMatches({7, 3}, {7, 4}));
  EXPECT_FALSE(ReloadGenerationMatches({7, 3}, {8, 4}));
  EXPECT_FALSE(ReloadGenerationMatches({7, 3}, {7, 3}));
  EXPECT_FALSE(ReloadGenerationMatches({7, 3}, {7, 2}));
  EXPECT_FALSE(ReloadGenerationMatches({7, UINT64_MAX}, {7, 0}));
  EXPECT_NE(ProfileName(SelectedProfile::k40G), ProfileName(SelectedProfile::k40O));
  EXPECT_NE(ProfileName(SelectedProfile::k45G), ProfileName(SelectedProfile::k45O));
}

// SHA-256 over the saved state's page coordinates and bytes.
std::string CheckpointDigest(const Lifetime& life) {
  llmp::base::Sha256 digest;
  for (const auto& range : life.saved_pages) {
    digest.Update(std::as_bytes(std::span(&range.region, 1)));
    digest.Update(std::as_bytes(std::span(&range.offset, 1)));
    digest.Update(std::as_bytes(std::span(&range.bytes, 1)));
  }
  digest.Update(std::span(static_cast<const std::byte*>(life.saved_state),
                          static_cast<std::size_t>(life.saved_bytes)));
  return llmp::base::ToHex(digest.Finish()) + ':' + std::to_string(life.saved_bytes) + ':' +
         std::to_string(life.saved_pages.size());
}
// Every output row is requested so narrowing
// cannot change the declared chunks' matrix shapes.
void RunControl(bool full, bool corpus = false, bool mixed_rate = false, bool lifecycle = false,
                bool optimized = false, std::shared_ptr<KeptRestart> kept_restart = {},
                bool kept_resume = false, bool reload_weights = false,
                std::uint32_t corpus_chunk_rows = 7) {
  const bool reference_quality = corpus && corpus_chunk_rows == 128;
  // Corpus256 (F23, M6 fix batch 13): the passage is the first 256 IDs of the committed
  // ExLlamaV3 reference fixture (exl3_reference/{40,45}.json, D2's passage100004), scored
  // in eight-row chunks and judged against that reference's NLLs for the same 255 targets
  // (causal: the reference's prefix rows score exactly these histories). The original
  // corpus256.i32le was lost (RE-113) and its selection was never recorded.
  const bool corpus256 = corpus && corpus_chunk_rows == 8;
  const bool against_reference = reference_quality || corpus256;
  ASSERT_TRUE(corpus_chunk_rows == 7 || (corpus && corpus_chunk_rows == 8) || reference_quality);
  const ts::CorpusScoreLimits score_limits{
      kVocab, corpus_chunk_rows, reference_quality ? 128 * 1024 * 1024U : 64 * 1024 * 1024U};
  std::vector<double> reference_nll, reference_nll_min, reference_nll_max;
  ASSERT_FALSE(reload_weights && !kept_restart);
  ASSERT_FALSE(optimized && !corpus && !lifecycle);
  ASSERT_FALSE(kept_restart && !lifecycle);
  ASSERT_FALSE(kept_resume && (!kept_restart || !kept_restart->retired));
  if (kept_resume) ASSERT_EQ(kept_restart->seal, KeptSeal(*kept_restart));
  ASSERT_FALSE(mixed_rate && !corpus && !lifecycle);
  ASSERT_FALSE(lifecycle && (!full || corpus));
  std::uint32_t token_rows = full ? 161 : 145;
  ASSERT_TRUE(corpus || lifecycle);
  const auto runtime_plans = (full || corpus) ? kFullRuntimePlans : kRuntimePlans;
  auto ids_path = Env(corpus ? "LLMP_QWEN2_CORPUS_IDS" : "LLMP_EXL3_SCREEN_IDS");
  if (ids_path.empty())
    ids_path = ts::Qwen2OraclePath(corpus ? "natural-43.i32le" : "exl3-screen-ids.i64le");
  ASSERT_FALSE(ids_path.empty());
  // An absent model is reported as such before the domain checks.
  if (corpus256) LLMP_SKIP_UNLESS_PUBLISHED(mixed_rate ? "qwen2-exl3-4.5" : "qwen2-exl3-4.0");
  const auto available = llmp::platform::AvailableMemoryBytes();
  ASSERT_TRUE(available.has_value()) << "unknown physical availability";
  ASSERT_TRUE(FitsDomain(*available)) << "the complete domain and driver margin do not fit";
  Owner life(new Lifetime);
  life->kept = std::move(kept_restart);
  life->kept_resume = kept_resume;
  life->selected_profile = optimized ? (mixed_rate ? SelectedProfile::k45O : SelectedProfile::k40O)
                                     : (mixed_rate ? SelectedProfile::k45G : SelectedProfile::k40G);
  auto& node = life->node;
  node.SetHostFloor(0);
  const auto opened_node = node.Open();
  ASSERT_TRUE(opened_node.has_value()) << opened_node.error();
  const auto occupied = node.catalog().OccupancyOf(node.domain()).Total().value();
  ASSERT_LE(occupied, kDomainCap - kHostAllowance);
  const auto payment =
      node.catalog().AddExtent({.domain = node.domain(),
                                .memory_class = llmp::catalog::MemoryClass::kRuntime,
                                .recovery = llmp::catalog::Recovery::kPinned,
                                .size = llmp::base::Bytes(kHostAllowance),
                                .content = {}},
                               true);
  ASSERT_TRUE(payment.has_value());
  ASSERT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), occupied + kHostAllowance);
  std::expected<std::string, std::string> ids_read;
  if (against_reference) {
    const auto fixture =
        fs::path(Env("LLMP_TEST_DATA")) / "exl3_reference" / (mixed_rate ? "45.json" : "40.json");
    auto text = Read(fixture.string(), 65536, false);
    ASSERT_TRUE(text.has_value()) << text.error();
    ASSERT_EQ(Hash(*text),
              mixed_rate ? "898e12c236193f895ab623408aca44e41d4046b7e4bc2cf4d964091376110f78"
                         : "b752dfd7c4b0a0ad1b89031bde6c90751b52670eac84dae7ace60bb45b485c05");
    auto parsed = llmp::base::json::Parse(*text);
    ASSERT_TRUE(parsed.has_value());
    const auto ids = parsed->root().find("token_ids");
    const auto nll = parsed->root().find("target_nll");
    ASSERT_TRUE(ids && ids->is_array() && ids->size() == 803);
    ASSERT_TRUE(nll && nll->is_array() && nll->size() == 802);
    std::string bytes;
    for (std::size_t i = 0; i < ids->size(); ++i) {
      const auto id = ids->at(i).int64();
      ASSERT_TRUE(id && *id >= 0 && *id < kVocab);
      for (int byte = 0; byte < 4; ++byte)
        bytes.push_back(static_cast<char>((static_cast<std::uint64_t>(*id) >> (byte * 8)) & 255));
    }
    for (std::size_t i = 0; i < nll->size(); ++i) {
      const auto value = nll->at(i).float64();
      ASSERT_TRUE(value && std::isfinite(*value) && *value >= 0);
      reference_nll.push_back(*value);
    }
    if (corpus256) {
      bytes.resize(256 * 4);
      reference_nll.resize(255);
      // D-151: load the reference's own per-target chunk/GEMV spread interval
      // measured from llmp-exl3-reference:20261103 on these same 256 IDs.
      const auto spread_path =
          fs::path(Env("LLMP_TEST_DATA")) / "exl3_reference" /
          (mixed_rate ? "45-corpus256-spread.json" : "40-corpus256-spread.json");
      auto spread_text = Read(spread_path.string(), 65536, false);
      ASSERT_TRUE(spread_text.has_value()) << spread_text.error();
      ASSERT_EQ(Hash(*spread_text),
                mixed_rate ? "391035526e22858faf74850d64f8da8063829b0477ac7c2fb7f93b63208ecd6b"
                           : "c03bec17d2d912ea85d118f426031afa399feced4cf498ab5de590d4e7a7181e");
      auto spread_parsed = llmp::base::json::Parse(*spread_text);
      ASSERT_TRUE(spread_parsed.has_value());
      const auto mins = spread_parsed->root().find("target_nll_min");
      const auto maxs = spread_parsed->root().find("target_nll_max");
      ASSERT_TRUE(mins && mins->is_array() && mins->size() == 255);
      ASSERT_TRUE(maxs && maxs->is_array() && maxs->size() == 255);
      reference_nll_min.reserve(255);
      reference_nll_max.reserve(255);
      for (std::size_t i = 0; i < 255; ++i) {
        const auto lo = mins->at(i).float64();
        const auto hi = maxs->at(i).float64();
        ASSERT_TRUE(lo && hi && std::isfinite(*lo) && std::isfinite(*hi) && *lo <= *hi);
        reference_nll_min.push_back(*lo);
        reference_nll_max.push_back(*hi);
      }
    }
    ids_read = std::move(bytes);
  } else {
    ids_read = Read(ids_path, corpus ? 1024 : kTokenLimit, !corpus);
  }
  ASSERT_TRUE(ids_read.has_value()) << ids_read.error();
  life->tokens_bytes = std::move(*ids_read);
  if (corpus) {
    auto seal = corpus256 ? std::string() : Env("LLMP_QWEN2_CORPUS_IDS_SHA256");
    if (seal.empty()) {
      seal = corpus256 ? "1c69e34138fa77ed510fd4c8a87e43e1c123c0d7fd80c95776631d5d5a5c347e"
                       : "1b1c01818993d60cad3b4046c2ba22c24d81af32434fc65977a3faf12a4a9e40";
    }
    ASSERT_EQ(seal.size(), 64U);
    if (!reference_quality) ASSERT_EQ(Hash(life->tokens_bytes), seal);
    ASSERT_EQ(life->tokens_bytes.size() % 4, 0U);
    token_rows = static_cast<std::uint32_t>(life->tokens_bytes.size() / 4);
    ASSERT_GE(token_rows, 2U);
    ASSERT_LE(token_rows, reference_quality ? 803U : 256U);
    if (corpus_chunk_rows == 8) ASSERT_EQ(token_rows, 256U);
    for (std::size_t i = 0; i < token_rows; ++i) {
      std::uint32_t id = 0;
      for (int byte = 3; byte >= 0; --byte)
        id = (id << 8U) |
             static_cast<unsigned char>(life->tokens_bytes[i * 4 + static_cast<std::size_t>(byte)]);
      ASSERT_LT(id, 151936U);
      life->tokens.push_back(static_cast<std::int32_t>(id));
    }
  } else {
    // Preserve full-file authority for the same-implementation trajectory IDs.
    auto prefix = HeldOutPrefix(life->tokens_bytes, token_rows);
    ASSERT_TRUE(prefix.has_value()) << prefix.error();
    life->tokens = std::move(*prefix);
    // The same allocation holds the uninterrupted candidate reference.
    if (life->kept_resume) {
      ASSERT_EQ(life->kept->oracle.size(), kFullOracleBytes);
      life->oracle = std::move(life->kept->oracle);
    } else {
      life->oracle.resize(kFullOracleBytes);
    }
  }
  auto& tokens = life->tokens;
  const auto& oracle = life->oracle;
  const std::size_t row_bytes = std::size_t{kVocab} * sizeof(float);
  std::uint64_t corpus_charge = 0;
  if (corpus) {
    const std::array documents{ts::CorpusDocument{.slot = 0, .tokens = tokens}};
    auto bound = ts::CorpusScore::Bound(documents, score_limits);
    ASSERT_TRUE(bound.has_value()) << bound.error();
    corpus_charge = *bound;
    ASSERT_LE(corpus_charge, reference_quality ? 314572800U : 21108224U);
  }
  if (!corpus) ASSERT_EQ(oracle.size(), token_rows * row_bytes);
  // The published v1 import of the checkpoint (LLMP_TEST_V1_STORE and its
  // v1-ids.json), held to the sealed oracle and the frozen digests (which its
  // v0 import also met, bit for bit).
  const std::string store = ts::V1Store();
  const auto mapped = ts::V1IdNamed(mixed_rate ? "qwen2-exl3-4.5" : "qwen2-exl3-4.0");
  LLMP_SKIP_UNLESS_PUBLISHED(mixed_rate ? "qwen2-exl3-4.5" : "qwen2-exl3-4.0");
  if (!mapped) GTEST_FAIL() << "no published v1 EXL3 fixture in " << store;
  const std::string artifact_id = *mapped;
  const fs::path root = fs::path(store) / artifact_id;
  if (!fs::is_directory(root)) GTEST_FAIL() << "fixture not installed: " << root;
  // These pure filesystem bounds precede both artifact parser calls. The
  // checked manifest identity fixes the index's declared length/hash too.
  std::error_code metadata_error;
  const auto manifest_bytes = fs::file_size(root / "manifest.json", metadata_error);
  ASSERT_FALSE(metadata_error);
  ASSERT_LE(manifest_bytes, 64 * 1024U);
  const auto index_bytes = fs::file_size(root / "index.json", metadata_error);
  ASSERT_FALSE(metadata_error);
  ASSERT_LE(index_bytes, kMiB);
  const auto headers = HeaderBounds(root);
  ASSERT_TRUE(headers.has_value()) << headers.error();
  auto opened = ar::Artifact::Open(root, {.expected_id = artifact_id});
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();
  ASSERT_EQ(opened->format_version(), 1U);
  life->artifact.emplace(std::move(*opened));
  auto& artifact = life->artifact;
  ASSERT_LE(artifact->resources().size(), 1024U);
  ASSERT_LE(artifact->groups().size(), 64U);
  ASSERT_LE(artifact->chunk_sha256().size(), 1024U);
  const auto& mapping = sp::mappings::Qwen2Mapping();
  // The stored spec and the artifact's own tensor formats and parts execute
  // unchanged; the mapping's policy has no gate, so its plans take no values.
  auto bound_source = sp::SourceOf(*artifact);
  ASSERT_TRUE(bound_source.has_value()) << bound_source.error();
  life->source.emplace(std::move(*bound_source));
  auto stored = sp::StoredSpec(*artifact);
  ASSERT_TRUE(stored.has_value()) << stored.error();
  life->spec.emplace(std::move(*stored));
  auto& source = life->source;
  ASSERT_LE(source->tensors.size(), 1024U);
  if (corpus || lifecycle) {
    // Count each logical product once. Every physical part retains the source
    // encoding; the normal binding/lowering verifies its exact extent and role.
    std::array<std::uint32_t, 9> rates{};
    std::array<std::uint32_t, 4> parts{};
    for (const auto& tensor : source->tensors) {
      if (tensor.format.encoding != llmp::format::Encoding::kExl3Trellis) continue;
      const auto bits = tensor.format.params.k_bits;
      ASSERT_LT(bits, rates.size());
      switch (tensor.part) {
        case llmp::format::PartRole::kCodes:
          ++rates[bits];
          ++parts[0];
          break;
        case llmp::format::PartRole::kInputSigns:
          ++parts[1];
          break;
        case llmp::format::PartRole::kOutputSigns:
          ++parts[2];
          break;
        case llmp::format::PartRole::kCodebookMarker:
          ++parts[3];
          break;
        default:
          FAIL() << "unexpected EXL3 physical weight part";
      }
    }
    const std::array<std::uint32_t, 9> expected =
        mixed_rate ? std::array<std::uint32_t, 9>{0, 0, 0, 0, 42, 118, 8, 0, 1}
                   : std::array<std::uint32_t, 9>{0, 0, 0, 0, 168, 0, 0, 0, 1};
    ASSERT_EQ(rates, expected);
    ASSERT_EQ(parts, (std::array<std::uint32_t, 4>{169, 169, 169, 169}));
    testing::Test::RecordProperty("corpus_artifact_id", artifact_id);
    testing::Test::RecordProperty("corpus_exl3_rates",
                                  mixed_rate ? "4:42,5:118,6:8,8:1" : "4:168,8:1");
    testing::Test::RecordProperty("corpus_exl3_parts",
                                  "codes:169,input_signs:169,output_signs:169,marker:169");
  }
  for (const auto& tensor : source->tensors) ASSERT_LE(tensor.name.size(), 128U);
  auto& spec = life->spec;
  // Qwen2.5 0.5B: 24 layers of width 896.
  ASSERT_EQ(spec->stages.front().stream.width, 896U);
  ASSERT_EQ(spec->stages.size(), 1U);
  ASSERT_EQ(spec->stages.front().layers.size(), 24U);
  std::uint64_t components = 0, parameters = 0, weights_bound = 0;
  const auto count_component = [&](const sp::ComponentRef& component) {
    ++components;
    parameters += component.params.size();
    weights_bound += component.weights.size();
  };
  const auto& stage = spec->stages.front();
  ASSERT_TRUE(stage.side.empty());
  ASSERT_FALSE(stage.stream.mixing.has_value());
  ASSERT_TRUE(stage.heads.mtp.empty());
  if (stage.embedding) count_component(*stage.embedding);
  for (const auto& layer : stage.layers)
    for (const auto& component : layer.components) count_component(component);
  if (stage.heads.final_norm) count_component(*stage.heads.final_norm);
  if (stage.heads.output) count_component(*stage.heads.output);
  ASSERT_EQ(components, 51U);
  ASSERT_LE(parameters, 2048U);
  ASSERT_LE(weights_bound, 1024U);
  auto derived = co::StageLayout(*spec, 0, reference_quality ? 1024 : 512, 145);
  ASSERT_TRUE(derived.has_value()) << derived.error();
  life->layout.emplace(std::move(*derived));
  auto& layout = life->layout;
  auto bound_identity = spec->Digest();
  if (lifecycle) {
    const std::array<std::string_view, 1> artifacts{artifact->id()};
    auto bound = sp::BoundDigest(*spec, artifacts);
    ASSERT_TRUE(bound.has_value()) << bound.error();
    bound_identity = *bound;
    ASSERT_LE(layout->bytes, kStateCopyLimit);
    testing::Test::RecordProperty("lifecycle_bound_model", llmp::base::ToHex(bound_identity));
    life->corpus_plans[0].rows = 145;
    life->corpus_plans[1].rows = 1;
  }
  auto& shapes = life->shapes;
  if (corpus) {
    for (std::uint32_t past = 0; past < token_rows; past += corpus_chunk_rows) {
      auto shape = Shape(past, std::min(corpus_chunk_rows, token_rows - past));
      shape.phase = pl::Phase::kScore;
      if (reference_quality) {
        shape.read_align = 1024;
        shape.segments.front().read_cells = 1024;
      }
      life->corpus_plans[shape.rows() == corpus_chunk_rows ? 0U : 1U].rows = shape.rows();
      shapes.push_back(std::move(shape));
    }
  } else {
    shapes.push_back(Shape(0, 145));
    if (full)
      for (std::uint32_t past = 145; past < 161; ++past) shapes.push_back(Shape(past, 1));
  }
  auto& resource = life->resource;
  auto built_step =
      co::BuildStep(*spec, 0, shapes.front(), {.tensors = source->tensors, .state = &*layout});
  ASSERT_TRUE(built_step.has_value()) << built_step.error();
  life->step.emplace(std::move(*built_step));
  for (const co::StepWeight& weight : life->step->weights) {
    ASSERT_TRUE(weight.parts.size() == 1 || weight.parts.size() == 4);
    for (const auto& [name, role] : weight.parts) {
      const auto found = artifact->FindResource(name);
      ASSERT_TRUE(found.has_value()) << name;
      ASSERT_TRUE(resource.emplace(std::pair{weight.ref, role}, *found).second);
    }
  }
  const auto parsed_policy = pl::ParsePolicy(mapping.policies.front().text);
  ASSERT_TRUE(parsed_policy.has_value()) << parsed_policy.error();
  const pl::Policy policy = *parsed_policy;
  std::string scratch = Env("LLMP_TEST_SCRATCH");
  if (scratch.empty()) scratch = testing::TempDir();
  const fs::path spill = fs::path(scratch) / "qwen2-exl3-screen";
  fs::create_directories(spill);
  if (life->kept) {
    const auto directory = spill / ("kept-" + std::string(ProfileName(life->selected_profile)));
    auto opened_directory = llmp::platform::OpenPrivateDirectory(-1, directory.c_str());
    ASSERT_TRUE(opened_directory.has_value());
    life->kept_dir = *opened_directory;
    const auto binary_sha = KeptBinarySha256();
    ASSERT_EQ(binary_sha.size(), 64U)
        << "the test binary's SHA-256 is unreadable, or LLMP_EXL3_KEPT_BINARY_SHA256 is not it";
    ASSERT_TRUE(std::ranges::all_of(
        binary_sha, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }));
    if (life->kept_resume)
      ASSERT_EQ(binary_sha, life->kept->binary_sha);
    else
      life->kept->binary_sha = binary_sha;
  }
  life->kernel = std::make_unique<KernelSource>(node);
  auto& kernel = life->kernel;
  auto& runner = life->runner;
  auto& entered = life->entered;
  ts::FrozenDigests frozen("qwen2_exl3");
  const auto ran = [&]() -> en::Status {
    entered.push_back(kernel.get());
    std::optional<llmp::kernels::exl3::GemvCapacity> gemv;
    if (optimized) {
      auto queried = llmp::kernels::exl3::QueryGemvCapacity(0);
      if (!queried) return std::unexpected(queried.error());
      gemv = *queried;
      std::ostringstream receipt;
      for (std::size_t rate = 0; rate < llmp::kernels::exl3::kGemvVariants.size(); ++rate) {
        receipt << "cb="
                << llmp::kernels::exl3::UpstreamCodebook(
                       llmp::kernels::exl3::kGemvVariants[rate].codebook)
                << " K=" << llmp::kernels::exl3::kGemvVariants[rate].bits << '\n';
        for (const auto& output : gemv->blocks[rate])
          for (const auto& rows : output)
            for (const auto blocks : rows) receipt << blocks << '\n';
      }
      testing::Test::RecordProperty("corpus_gemv_capacity", receipt.str());
    }
    const auto cache = optimized    ? (mixed_rate ? llmp::kernels::exl3::FrozenCache::k45O
                                                  : llmp::kernels::exl3::FrozenCache::k40O)
                       : mixed_rate ? llmp::kernels::exl3::FrozenCache::k45G
                                    : llmp::kernels::exl3::FrozenCache::k40G;
    life->selected_profile = cache;
    auto selected = reference_quality ? llmp::kernels::exl3::DeviceSelectedSource(0)
                                      : llmp::kernels::exl3::SelectedSource(cache, gemv);
    if (!selected) return std::unexpected(selected.error());
    if (auto x = kernel->kernels.Create(
            {.lower = {.index_scratch_limit = 32 * kMiB}, .selected = std::move(*selected)});
        !x)
      return x;
    // A bounded subledger of the already cataloged whole-host envelope's
    // native category; no second native catalog payment. Retained plans have
    // their separate kMetadataOwners category before ConstructionPaid.
    auto native_used = std::make_shared<std::uint64_t>(0);
    if (auto funded = kernel->kernels->FundConstruction(
            [native_used](std::uint64_t n) {
              constexpr auto limit = llmp::test_support::compiler_inventory::NativeBytes(
                                         65536, llmp::ir::Graph::kMaxTensors) +
                                     512;
              if (*native_used > limit || n > limit - *native_used) return false;
              *native_used += n;
              return true;
            },
            [native_used](std::uint64_t n) {
              EXPECT_LE(n, *native_used);
              if (n <= *native_used) *native_used -= n;
            });
        !funded)
      return std::unexpected(funded.error());
    auto weights = std::make_unique<en::PagedWeights>();
    if (auto x = weights->Open(root); !x) return x;
    en::PagedWeights* paged = weights.get();
    auto checked_backend = kernel->kernels->Backend();
    const auto lower = checked_backend.lower;
    checked_backend.lower = [lower](const kn::LowerInput& input)
        -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> {
      if (auto checked = NativeReservation(input); !checked)
        return std::unexpected(checked.error());
      auto program = lower(input);
      if (!program) return std::unexpected(program.error());
      // Before cache installation, required charges or graph capture. The
      // temporary program is still covered by the prepaid compiler row.
      if ((*program)->host_bytes() > kProgramHost || (*program)->launches() > kLaunches)
        return std::unexpected("program exceeds paid retained-plan bound");
      return program;
    };
    if (corpus || lifecycle) {
      auto guarded = std::move(checked_backend.lower);
      if (corpus) guarded = ts::GuardCorpusLower(std::move(guarded), kVocab);
      checked_backend.lower = [held = life.get(), registry = checked_backend.registry, lifecycle,
                               vocabulary = kVocab,
                               guarded = std::move(guarded)](const kn::LowerInput& input)
          -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> {
        auto program = guarded(input);
        if (!program) return program;
        if (lifecycle) {
          const auto head = input.token->step.logits;
          if (!head.valid() || head.v >= input.token->step.graph.tensor_count() ||
              input.token->step.greedy.valid() || input.token->step.features.valid() ||
              input.token->shape.segments.size() != 1 ||
              input.token->shape.outputs() != input.token->shape.rows())
            return std::unexpected("lifecycle requires one complete target head");
          const auto& desc = input.token->step.graph.tensor(head);
          const auto outputs = (*program)->outputs();
          if (desc.format.encoding != llmp::format::Encoding::kF32 ||
              desc.shape() != llmp::ir::ShapeOf({vocabulary, input.token->shape.rows()}) ||
              !llmp::ir::IsContiguous(desc) || outputs.size() != 1 ||
              outputs.front().tensor != head || outputs.front().segment != 0 ||
              outputs.front().features() ||
              outputs.front().bytes !=
                  std::uint64_t{vocabulary} * input.token->shape.rows() * sizeof(float))
            return std::unexpected("lifecycle lowered head identity or geometry differs");
        }
        const auto rows = input.token->shape.rows();
        if (held->kept) {
          if (!registry || (rows != 145 && rows != 1))
            return std::unexpected("kept planned recipe has unexpected shape or registry");
          auto& saved = held->planned_recipes[rows == 145 ? 0U : 1U];
          const auto recipe = PlannedRecipe(input, *registry);
          if (input.addresses.measuring() && saved.empty())
            saved = recipe;
          else if (saved != recipe)
            return std::unexpected("kept measured recipe differs before execution");
        }
        if (input.addresses.measuring()) return program;
        auto* record = &held->corpus_plans[rows == held->corpus_plans[0].rows ? 0U : 1U];
        const auto wrapper_bytes =
            sizeof(ts::CorpusProgram) + (held->kept ? sizeof(KeptProgram) : 0U);
        if (record->rows != rows || (*program)->host_bytes() > kProgramHost - wrapper_bytes)
          return std::unexpected("corpus exceeded measured shape or retained program bound");
        if (held->kept) return std::make_unique<KeptProgram>(std::move(*program), *record, *held);
        return std::make_unique<ts::CorpusProgram>(std::move(*program), *record);
      };
    }
    auto component = en::ComponentStepSource::Create(
        {.spec = &*spec,
         .stage = 0,
         .bindings = {.tensors = source->tensors, .state = &*layout},
         .bound_digest = bound_identity,
         .mapping = &mapping,
         .values = life->values,
         .slots = 1,
         .policy = policy,
         .backend = std::move(checked_backend),
         .require_capture = false});
    if (!component) return std::unexpected(component.error());
    std::vector<pl::StepShape> keys;
    if (corpus) {
      std::vector<std::vector<std::uint64_t>> parameters;
      for (const auto& shape : shapes) {
        const auto values = (*component)->ShapeParameters(shape);
        if (values.size() > 1024) return std::unexpected("corpus shape parameter bound");
        const auto found = std::find(keys.begin(), keys.end(), shape);
        if (found == keys.end()) {
          if (keys.size() == 2) return std::unexpected("corpus exceeds two paid score keys");
          keys.push_back(shape);
          parameters.push_back(values);
        } else if (parameters[static_cast<std::size_t>(found - keys.begin())] != values) {
          return std::unexpected("corpus position changes paid score key");
        }
      }
      if (keys.empty()) return std::unexpected("corpus has no score shape");
    } else {
      // Both canonical shape keys and every position's baked parameters
      // are authenticated before Setup, which can allocate native programs.
      if (shapes.size() != (full ? 17U : 1U) || shapes.front() != Shape(0, 145))
        return std::unexpected("EXL3 trajectory exceeds its paid shape inventory");
      const auto prefill_parameters = (*component)->ShapeParameters(shapes.front());
      if (prefill_parameters.size() > 1024)
        return std::unexpected("shape parameters exceed paid metadata");
      if (full) {
        const auto decode = Shape(145, 1);
        const auto decode_parameters = (*component)->ShapeParameters(decode);
        if (decode == shapes.front() || decode_parameters.size() > 1024)
          return std::unexpected("EXL3 decode key exceeds paid metadata");
        for (std::size_t i = 1; i < shapes.size(); ++i) {
          if (shapes[i].segments.front().past != 144 + i || shapes[i] != decode ||
              (*component)->ShapeParameters(shapes[i]) != decode_parameters)
            return std::unexpected("EXL3 suffix changes the paid decode key");
        }
      }
      keys = {shapes.front()};
      if (full) keys.push_back(shapes[1]);
    }
    en::RunnerConfig config;
    config.graphs = false;
    config.slots = {.model = "qwen2-exl3-shared-screen",
                    .slots = 1,
                    .stages = {{.name = "target", .layout = *layout}},
                    .spec = bound_identity,
                    .read_align = reference_quality ? 1024U : 256U,
                    .spill_place = {},
                    .spill_directory = spill,
                    .invalidate = {},
                    .drop_plans = {}};
    std::vector<en::GroupPlace> places(paged->artifact().groups().size(), en::GroupPlace::kDevice);
    config.weights.push_back(
        {.weights = std::move(weights), .places = std::move(places), .slabs = {}});
    if (life->kept) {
      config.slots.spill_place = [held = life.get()](std::uint32_t slot, std::uint32_t stage) {
        (void)slot;
        (void)stage;
        return en::LiveState::SpillPlace{
            .directory = {},
            .dir = held->kept_dir,
            .name = "slot-0.state",
            .keep = held->kept_resume,
            .expect = held->kept_resume ? held->kept->file : std::nullopt};
      };
    }
    config.setup_shapes = keys;
    config.launch = [held = life.get()](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return held->kernel->kernels->Launch(
          {.base = held->node.pool().base, .size = llmp::base::Bytes(held->node.pool().bytes)});
    };
    llmp::test_support::RunnerKernelConfig(config, kernel->kernels.backend(), "EXL3 shared");
    config.weight_address = [held = life.get(), paged](
                                const llmp::ir::WeightRef& ref,
                                llmp::format::PartRole role) -> std::uint64_t {
      const auto found = held->resource.find({ref, role});
      return found == held->resource.end() ? 0 : paged->resource_address(found->second);
    };
    auto made = en::ModelRunner::Create(node, std::move(config), std::move(*component), 0, 0);
    if (!made) return std::unexpected(made.error());
    runner = std::move(*made);
    entered.insert(entered.begin(), runner.get());
    if (auto x = runner->Setup(); !x) return x;
    const auto before_workspace = node.catalog().OccupancyOf(node.domain()).Total().value();
    const auto pool = std::max<std::uint64_t>(runner->pool_needed(), en::kPagedExtent);
    // Include both regions' page rounding before MapWorkspace allocates.
    if (before_workspace > kDomainCap || 2 * en::kPagedExtent > kDomainCap - before_workspace ||
        runner->activations_needed() > kDomainCap - before_workspace - 2 * en::kPagedExtent ||
        pool > kDomainCap - before_workspace - 2 * en::kPagedExtent - runner->activations_needed())
      return std::unexpected("workspace exceeds the checked domain");
    if (auto x =
            node.MapWorkspace(runner->activations_needed(),
                              std::max<std::uint64_t>(runner->pool_needed(), en::kPagedExtent));
        !x)
      return x;
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    if (fixed > kDomainCap) return std::unexpected("startup footprint exceeds the checked domain");
    if (paged->extents().size() > (kDomainCap - fixed) / en::kPagedExtent)
      return std::unexpected("weight extents exceed the checked domain");
    const auto weights_bytes = paged->extents().size() * en::kPagedExtent;
    if (weights_bytes > kDomainCap - fixed || runtime_plans > kDomainCap - fixed - weights_bytes ||
        corpus_charge > kDomainCap - fixed - weights_bytes - runtime_plans ||
        (lifecycle ? kStateCopies : 0) >
            kDomainCap - fixed - weights_bytes - runtime_plans - corpus_charge ||
        node.StateCapacity() > (kDomainCap - fixed - weights_bytes - runtime_plans - corpus_charge -
                                (lifecycle ? kStateCopies : 0)) /
                                   4)
      return std::unexpected("weights and state exceed the checked domain");
    if (auto x = node.Start(llmp::base::Bytes(kDomainCap)); !x) return x;
    if (auto x = runner->Register(); !x) return x;
    if (auto x = runner->Bind(); !x) return x;
    node.Run();
    if (auto x = runner->slots().SelectSlots(std::vector<std::uint32_t>{0}); !x) return x;
    if (corpus) {
      llmp::model::Batching batching;
      batching.max_segments = 1;
      auto composer = en::WaveComposer::For(batching, runner->slots());
      if (!composer) return std::unexpected(composer.error());
      life->corpus_composer.emplace(std::move(*composer));
      const std::array documents{ts::CorpusDocument{.slot = 0, .tokens = tokens}};
      auto scorer = ts::CorpusScore::Make(
          node, *runner, *life->corpus_composer, documents, score_limits,
          [held = life.get()](const ts::CorpusTargetScore& score) -> en::Status {
            if (held->corpus_score_count == held->corpus_scores.size())
              return std::unexpected("corpus NLL report exceeds prepaid rows");
            held->corpus_scores[held->corpus_score_count++] = score;
            return {};
          });
      if (!scorer) return std::unexpected(scorer.error());
      life->corpus_scorer = std::move(*scorer);
      auto scored = node.WithRequest(
          0, runner->slots().execution(), "fixed teacher corpus", [&]() -> en::Status {
            for (std::size_t i = 0; i < shapes.size(); ++i) {
              auto done = life->corpus_scorer->Step();
              if (!done) return std::unexpected(done.error());
              if (*done != (i + 1 == shapes.size()))
                return std::unexpected("corpus completion differs from fixed chunk schedule");
            }
            return {};
          });
      if (!scored) return scored;
      const auto& result = life->corpus_scorer->result();
      if (!life->corpus_scorer->complete() || result.inputs != token_rows ||
          result.targets != token_rows - 1 || life->corpus_score_count != token_rows - 1 ||
          result.steps != shapes.size() || runner->slots().positions(0) != token_rows)
        return std::unexpected("corpus target coverage or state frontier differs");
      std::ostringstream report;
      report << std::setprecision(17);
      for (std::size_t i = 0; i < life->corpus_score_count; ++i) {
        const auto& score = life->corpus_scores[i];
        if (score.document || score.slot || score.position != i + 1 ||
            score.target != tokens[i + 1])
          return std::unexpected("corpus NLL coordinates differ from fixed teacher IDs");
        report << score.document << ',' << score.slot << ',' << score.position << ','
               << score.target << ',' << score.nll << '\n';
      }
      if (against_reference) {
        if (life->corpus_score_count != reference_nll.size())
          return std::unexpected("independent reference target coverage differs");
        std::vector<double> actual_nll(reference_nll.size());
        double truth_sum = 0;
        for (std::size_t i = 0; i < reference_nll.size(); ++i) {
          actual_nll[i] = life->corpus_scores[i].nll;
          if (!std::isfinite(actual_nll[i]) || !std::isfinite(reference_nll[i]))
            return std::unexpected("non-finite corpus NLL score");
          truth_sum += reference_nll[i];
        }
        const auto& lo = corpus256 ? reference_nll_min : reference_nll;
        const auto& hi = corpus256 ? reference_nll_max : reference_nll;
        auto spread = ts::EvaluateReferenceSpread(actual_nll, reference_nll, lo, hi);
        if (!spread) return std::unexpected(spread.error());
        EXPECT_TRUE(std::isfinite(spread->raw_max_abs));
        EXPECT_TRUE(std::isfinite(spread->excess_max_abs));
        const auto targets = static_cast<double>(reference_nll.size());
        EXPECT_LE(std::abs(result.total_nll - truth_sum) / targets, 0.01);
        // Conservative floor of D2's predeclared per-rate bounds (0.00563/0.00561),
        // fixed before reading this candidate's scores; never derived from them.
        // Under D-151, Corpus256 judges excess beyond the reference's own measured
        // chunk/GEMV spread interval while keeping raw deltas recorded below.
        EXPECT_LE(spread->excess_mean_abs, 0.0056);
        EXPECT_LE(spread->excess_max_abs, 0.5);
        testing::Test::RecordProperty("reference_mean_nll", std::to_string(truth_sum / targets));
        testing::Test::RecordProperty("reference_paired_mean_absolute_nll",
                                      std::to_string(spread->raw_mean_abs));
        testing::Test::RecordProperty("reference_maximum_absolute_nll",
                                      std::to_string(spread->raw_max_abs));
        testing::Test::RecordProperty("reference_spread_excess_mean_nll",
                                      std::to_string(spread->excess_mean_abs));
        testing::Test::RecordProperty("reference_spread_excess_max_nll",
                                      std::to_string(spread->excess_max_abs));
        testing::Test::RecordProperty("reference_spread_max_span",
                                      std::to_string(spread->ref_span_max));
      }
      testing::Test::RecordProperty("corpus_nll_rows", report.str());
      testing::Test::RecordProperty("corpus_ids_sha256", Hash(life->tokens_bytes));
      testing::Test::RecordProperty("corpus_targets", std::to_string(result.targets));
      testing::Test::RecordProperty("corpus_chunk_rows", std::to_string(corpus_chunk_rows));
      testing::Test::RecordProperty("corpus_steps", std::to_string(result.steps));
      report.str("");
      report.clear();
      report << std::setprecision(17) << result.total_nll;
      testing::Test::RecordProperty("corpus_total_nll", report.str());
      testing::Test::RecordProperty(
          "corpus_policy", reference_quality ? "production-device-selected-exl3"
                           : optimized  ? (mixed_rate ? "existing-exl3-45o" : "existing-exl3-40o")
                           : mixed_rate ? "existing-exl3-45g"
                                        : "existing-exl3-40g");
      report.str("");
      report.clear();
      for (const auto& plan : life->corpus_plans) {
        if (!plan.rows) continue;
        if (!plan.runs || plan.implementations.empty())
          return std::unexpected("corpus selected program never entered execution");
        const std::string optimized_prefix = mixed_rate ? "exl3.pinned.45o." : "exl3.pinned.40o.";
        if (optimized && !reference_quality &&
            (std::ranges::count(plan.implementations, optimized_prefix + "linear.gemv") !=
                 (mixed_rate ? 14 : 48) ||
             std::ranges::count(plan.implementations, optimized_prefix + "linear.gemm") !=
                 (mixed_rate ? 35 : 1) ||
             std::ranges::count(plan.implementations, optimized_prefix + "multi_linear.mgemm") !=
                 24 ||
             std::ranges::count(plan.implementations, "exl3.device.sibling3_linear.mgemm") != 24 ||
             std::ranges::count(plan.implementations, optimized_prefix + "bias_add") != 72 ||
             std::ranges::count_if(plan.implementations, [](const std::string& name) {
               return name.starts_with("exl3.");
             }) != 169))
          return std::unexpected(std::format(
              "optimized corpus selected GEMV inventory differs: gemv={} gemm={} mgemm={} "
              "sib3={} bias={} exl3={}",
              std::ranges::count(plan.implementations, optimized_prefix + "linear.gemv"),
              std::ranges::count(plan.implementations, optimized_prefix + "linear.gemm"),
              std::ranges::count(plan.implementations, optimized_prefix + "multi_linear.mgemm"),
              std::ranges::count(plan.implementations, "exl3.device.sibling3_linear.mgemm"),
              std::ranges::count(plan.implementations, optimized_prefix + "bias_add"),
              std::ranges::count_if(plan.implementations, [](const std::string& name) {
                return name.starts_with("exl3.");
              })));
        if (reference_quality) {
          std::size_t products = 0, biases = 0;
          for (const auto& name : plan.implementations) {
            if (!name.starts_with("exl3.")) continue;
            if (name.find(".multi_linear.") != std::string::npos)
              products += 2;
            else if (name.find(".linear.") != std::string::npos)
              ++products;
            else if (name.ends_with(".bias_add"))
              ++biases;
            else
              return std::unexpected("reference quality selected an unknown EXL3 operation");
          }
          if (products != 169 || biases != 72)
            return std::unexpected("reference quality logical EXL3 product/bias coverage differs");
        }
        if (mixed_rate && !optimized &&
            (std::ranges::count(plan.implementations, "exl3.pinned.45g.linear.gemm") != 49 ||
             std::ranges::count(plan.implementations, "exl3.pinned.45g.multi_linear.mgemm") != 24 ||
             std::ranges::count(plan.implementations, "exl3.device.sibling3_linear.mgemm") != 24 ||
             std::ranges::count(plan.implementations, "exl3.pinned.45g.bias_add") != 72 ||
             std::ranges::count_if(plan.implementations, [](const std::string& name) {
               return name.starts_with("exl3.");
             }) != 169))
          return std::unexpected(std::format(
              "mixed-rate corpus selected packed inventory differs: gemm={} mgemm={} sib3={} "
              "bias={} exl3={}",
              std::ranges::count(plan.implementations, "exl3.pinned.45g.linear.gemm"),
              std::ranges::count(plan.implementations, "exl3.pinned.45g.multi_linear.mgemm"),
              std::ranges::count(plan.implementations, "exl3.device.sibling3_linear.mgemm"),
              std::ranges::count(plan.implementations, "exl3.pinned.45g.bias_add"),
              std::ranges::count_if(plan.implementations, [](const std::string& name) {
                return name.starts_with("exl3.");
              })));
        report << "rows=" << plan.rows << " bound_plan=" << llmp::base::ToHex(plan.identity)
               << " run_or_record=" << plan.runs << '\n';
        for (const auto& name : plan.implementations) report << name << '\n';
      }
      testing::Test::RecordProperty("corpus_selected_programs", report.str());
      return {};
    }
    if (lifecycle) {
      if (paged->extents().size() > 1024)
        return std::unexpected("EXL3 immutable weight witness bound");
      std::uint32_t compared_rows = 0, executed_steps = 0;
      const auto run_step = [&](const pl::StepShape& shape, bool baseline) -> en::Status {
        const auto& segment = shape.segments.front();
        const std::vector<en::SegmentWork> work{
            {.tokens = std::span(tokens).subspan(segment.past, segment.rows), .bytes = {}}};
        const auto result = runner->RunStep(
            {.shape = shape, .work = work, .step_bytes = {}, .advance = true, .ahead = {}});
        if (!result) return std::unexpected(result.error().what);
        if (result->outputs.size() != 1 ||
            result->outputs.front().size() != segment.rows * row_bytes)
          return std::unexpected("EXL3 lifecycle output geometry differs");
        const auto& got = result->outputs.front();
        for (std::size_t i = 0; i < got.size(); i += sizeof(float)) {
          float value = 0;
          std::memcpy(&value, got.data() + i, sizeof(value));
          if (!std::isfinite(value)) return std::unexpected("EXL3 lifecycle nonfinite logit");
        }
        char* expected = life->oracle.data() + segment.past * row_bytes;
        if (baseline) {
          std::memcpy(expected, got.data(), got.size());
        } else {
          if (std::memcmp(expected, got.data(), got.size()) != 0)
            return std::unexpected("EXL3 lifecycle differs from uninterrupted candidate");
          compared_rows += segment.rows;
        }
        if (runner->slots().positions(0) != segment.past + segment.rows)
          return std::unexpected("EXL3 lifecycle position differs");
        ++executed_steps;
        return {};
      };
      if (life->kept) {
        auto& proof = *life->kept;
        bool after_reload = false;
        const auto kept_work = [&]() -> en::Status {
          auto& slots = runner->slots();
          const auto empty = [&]() {
            return slots.positions(0) == 0 && !slots.spilled(0) && !slots.restoring(0) &&
                   !slots.borrowed(0) && slots.used_bytes(0) == 0;
          };
          constexpr std::array<std::uint32_t, 1> singleton{0};
          if (life->kept_resume) {
            // Adopt requires an idle slot, even within a live node request.
            // Setup has submitted no model work and owns no state backing.
            if (auto x = slots.SelectSlots({}); !x) return x;
            if (slots.held(0)) return std::unexpected("fresh kept slot is still held");
            if (!proof.retired || !empty() || !slots.kept_state().empty() ||
                slots.live(0, 0).spill_identity() != proof.file ||
                slots.kept_layout_id() != proof.layout || life->planned_recipes[0].size() != 64 ||
                life->planned_recipes[1].size() != 64)
              return std::unexpected("kept owner was not freshly and identically opened");
            if (auto x = StateBuffers(*life); !x) return x;
            auto footprint = ReadKept(*life);
            if (!footprint) return std::unexpected(footprint.error());
            if (slots.Adopt(0, 157, *footprint, "wrong-layout") || !empty())
              return std::unexpected("kept wrong-layout refusal changed the fresh slot");
            auto short_footprint = *footprint;
            short_footprint.pop_back();
            if (slots.Adopt(0, 157, short_footprint, proof.layout) || !empty())
              return std::unexpected("kept incomplete-footprint refusal changed the fresh slot");
            if (auto x = slots.Adopt(0, 157, *footprint, proof.layout); !x) return x;
            if (slots.positions(0) != 157 || !slots.spilled(0) || !slots.adopted(0) ||
                slots.used_bytes(0) != 0)
              return std::unexpected("kept adoption did not remain unread and spilled");
            if (auto x = slots.SelectSlots(singleton); !x) return x;
            if (auto x = slots.Restore(0); !x) return x;
            if (auto x = SaveState(*life, false); !x) return x;
            if (life->saved_positions != 157 || life->saved_bytes != proof.saved_bytes ||
                !SameRanges(life->saved_pages, *footprint) ||
                std::memcmp(life->saved_state, life->oracle.data() + kStateCopyLimit,
                            static_cast<std::size_t>(proof.saved_bytes)) != 0)
              return std::unexpected("kept restored full state differs from its predecessor");
            for (std::uint32_t past = 157; past < 161; ++past)
              if (auto x = run_step(Shape(past, 1), false); !x) return x;
            if (auto x = SaveState(*life, false); !x) return x;
            if (slots.positions(0) != 161 || compared_rows != 4 || executed_steps != 4 ||
                life->saved_bytes != proof.final_bytes ||
                !SameRanges(life->saved_pages, proof.final_pages) ||
                std::memcmp(life->saved_state, life->oracle.data(),
                            static_cast<std::size_t>(proof.final_bytes)) != 0)
              return std::unexpected("kept continuation differs from uninterrupted state");
            if (auto x = ReportKeptPlans(*life, true); !x) return x;
            life->kept_completed = true;  // Published only by a successful final teardown.
            testing::Test::RecordProperty("kept_compared_rows", "161");
            testing::Test::RecordProperty("kept_executed_steps", "34");
            testing::Test::RecordProperty("kept_final_positions", "161");
            testing::Test::RecordProperty("kept_restored_bytes", std::to_string(proof.saved_bytes));
            testing::Test::RecordProperty("kept_final_state_bytes",
                                          std::to_string(proof.final_bytes));
          } else {
            if (!after_reload) {
              for (const auto& shape : shapes)
                if (auto x = run_step(shape, true); !x) return x;
              if (auto x = SaveState(*life, false); !x) return x;
              if (life->saved_positions != 161) return std::unexpected("kept baseline position");
              proof.final_pages = life->saved_pages;
              proof.final_bytes = life->saved_bytes;
              for (const auto id : paged->extents()) {
                const auto extent = node.catalog().Describe(id);
                if (!extent || extent->state != llmp::catalog::ExtentState::kResident)
                  return std::unexpected("kept baseline weight not resident");
                life->weight_generations.emplace_back(extent->content_generation,
                                                      extent->backing_generation);
              }
              if (auto x = slots.Clear(0); !x) return x;
              // All baseline work and copies completed before dropping its lease.
              if (auto x = slots.SelectSlots({}); !x) return x;
              if (slots.held(0)) return std::unexpected("cleared kept slot is still held");
              if (!empty() || slots.kept_state().empty() ||
                  slots.Adopt(0, 161, proof.final_pages, slots.kept_layout_id()) || !empty())
                return std::unexpected("kept adoption accepted cleared retained backing");
              if (auto x = slots.SelectSlots(singleton); !x) return x;
            }
            for (const auto& shape : shapes) {
              const auto past = shape.segments.front().past;
              if (after_reload && past == 0) continue;
              if (past == 157) break;
              if (auto x = run_step(shape, false); !x) return x;
              if (past == 0) {
                if (!CanStoreFinalState(compared_rows, proof.final_bytes))
                  return std::unexpected("kept final state would overwrite live oracle rows");
                std::memcpy(life->oracle.data(), life->saved_state,
                            static_cast<std::size_t>(proof.final_bytes));
                if (reload_weights) {
                  // The complete145 snapshot remains pinned until reload is
                  // checked before any following scalar operation.
                  if (auto x = SaveState(*life, false); !x) return x;
                  return {};
                }
              }
            }
            if (slots.positions(0) != 157 || compared_rows != 157 || executed_steps != 30)
              return std::unexpected("kept predecessor complete execution inventory differs");
            if (auto x = SaveState(*life, false); !x) return x;
            proof.saved_bytes = life->saved_bytes;
            if (!CanStoreKeptSnapshots(compared_rows, proof.final_bytes, proof.saved_bytes))
              return std::unexpected("kept snapshots exceed retired disjoint prefix");
            std::memcpy(life->oracle.data() + kStateCopyLimit, life->saved_state,
                        static_cast<std::size_t>(proof.saved_bytes));
            if (auto x = slots.Spill(0); !x) return x;
            for (std::size_t i = 0; i < paged->extents().size(); ++i) {
              const auto extent = node.catalog().Describe(paged->extents()[i]);
              if (!extent || extent->state != llmp::catalog::ExtentState::kResident ||
                  life->weight_generations[i] !=
                      std::pair{extent->content_generation, extent->backing_generation})
                return std::unexpected("kept predecessor weight identity changed");
            }
            if (auto x = ReportKeptPlans(*life, false); !x) return x;
            for (std::size_t i = 0; i < proof.actual_plans.size(); ++i)
              proof.actual_plans[i] = ActualRecipe(life->corpus_plans[i]);
            if (auto x = PublishKept(*life); !x) return x;
            testing::Test::RecordProperty("kept_predecessor_steps", "30");
            testing::Test::RecordProperty("kept_predecessor_compared_rows", "157");
            testing::Test::RecordProperty("kept_immutable_weight_extents",
                                          std::to_string(paged->extents().size()));
          }
          return {};
        };
        if (auto x = node.WithRequest(0, runner->slots().execution(),
                                      "EXL3 fresh-owner kept control", kept_work);
            !x)
          return x;
        if (!reload_weights || life->kept_resume) return {};
        // A real completed EndRequest released the immutable closure. Dropping
        // slot selection inside kept_work would not establish this condition.
        if (node.InRequest(0) || runner->slots().positions(0) != 145 || compared_rows != 145 ||
            executed_steps != 18 || life->saved_positions != 145 ||
            !ReloadInventoryFits(artifact->resources().size(), paged->extents().size(),
                                 paged->extents().capacity()))
          return std::unexpected("reload boundary or metadata inventory differs");
        life->reload_addresses.resize(artifact->resources().size());
        if (life->reload_addresses.capacity() > 4096)
          return std::unexpected("reload address capacity exceeds payment");
        for (std::size_t i = 0; i < life->reload_addresses.size(); ++i)
          life->reload_addresses[i] = paged->resource_address(static_cast<std::uint32_t>(i));
        life->reload_backings = node.memory().backings();
        for (std::size_t i = 0; i < paged->extents().size(); ++i) {
          const auto extent = node.catalog().Describe(paged->extents()[i]);
          if (!extent || extent->state != llmp::catalog::ExtentState::kResident ||
              extent->leases != 0 || extent->registrations != 0 ||
              life->weight_generations[i] !=
                  std::pair{extent->content_generation, extent->backing_generation})
            return std::unexpected("reload begins with held or changed weight backing");
        }
        for (std::size_t i = 0; i < life->reload_recipes.size(); ++i)
          life->reload_recipes[i] = ActualRecipe(life->corpus_plans[i]);
        life->reload_programs = life->programs_created;
        life->reload_state_bytes = life->saved_bytes;
        if (life->reload_programs != 2)
          return std::unexpected("reload expected exactly two retained programs");
        if (auto x = node.Evict(paged->extents()); !x) return x;
        if (node.memory().backings() + paged->extents().size() != life->reload_backings)
          return std::unexpected("reload did not release every immutable backing");
        for (const auto id : paged->extents()) {
          const auto extent = node.catalog().Describe(id);
          if (!extent || extent->state != llmp::catalog::ExtentState::kNonresident ||
              extent->leases != 0 || extent->registrations != 0)
            return std::unexpected("reload left a resident or held weight");
        }
        return node.WithRequest(
            0, runner->slots().execution(), "EXL3 weight reload continuation", [&]() -> en::Status {
              if (node.memory().backings() != life->reload_backings)
                return std::unexpected("reload backing count differs");
              for (std::size_t i = 0; i < paged->extents().size(); ++i) {
                const auto extent = node.catalog().Describe(paged->extents()[i]);
                if (!extent || extent->state != llmp::catalog::ExtentState::kResident ||
                    !ReloadGenerationMatches(
                        life->weight_generations[i],
                        {extent->content_generation, extent->backing_generation}))
                  return std::unexpected("reload content or advanced backing generation differs");
                // Subsequent kept/spill checks require this exact new backing, not
                // stale pre-eviction generations and not unbounded further changes.
                life->weight_generations[i] = {extent->content_generation,
                                               extent->backing_generation};
              }
              if (auto x = runner->slots().CheckPlaces(); !x) return x;
              llmp::base::Sha256 addresses;
              for (std::size_t i = 0; i < life->reload_addresses.size(); ++i) {
                const auto address = paged->resource_address(static_cast<std::uint32_t>(i));
                if (address != life->reload_addresses[i])
                  return std::unexpected("reload changed an immutable resource address");
                addresses.Update(std::as_bytes(std::span(&address, 1)));
              }
              if (auto x = CheckSavedState(*life); !x) return x;
              life->reload_verified = true;
              after_reload = true;
              if (auto x = kept_work(); !x) return x;
              if (life->programs_created != life->reload_programs)
                return std::unexpected("reload reconstructed a retained program");
              testing::Test::RecordProperty("reload_weight_extents",
                                            std::to_string(paged->extents().size()));
              testing::Test::RecordProperty("reload_resource_addresses",
                                            std::to_string(life->reload_addresses.size()));
              testing::Test::RecordProperty("reload_address_sha256",
                                            llmp::base::ToHex(addresses.Finish()));
              testing::Test::RecordProperty("reload_unchanged_state_positions", "145");
              testing::Test::RecordProperty("reload_unchanged_state_bytes",
                                            std::to_string(life->reload_state_bytes));
              testing::Test::RecordProperty("reload_retained_programs",
                                            std::to_string(life->reload_programs));
              testing::Test::RecordProperty("reload_count", "1");
              return {};
            });
      }
      return node.WithRequest(
          0, runner->slots().execution(), "EXL3 same-plan state control", [&]() -> en::Status {
            for (const auto& shape : shapes)
              if (auto x = run_step(shape, true); !x) return x;
            if (auto x = SaveState(*life, false); !x) return x;
            if (life->saved_positions != 161) return std::unexpected("baseline state position");
            life->final_pages = life->saved_pages;
            life->final_bytes = life->saved_bytes;
            // The 161 baseline rows and the final state, frozen (the v0 import
            // met the same digests; the later passes equal the baseline).
            frozen.Expect(std::string(ProfileName(life->selected_profile)) + ".rows",
                          ts::HexOfBytes(std::as_bytes(
                              std::span(life->oracle.data(), std::size_t{161} * row_bytes))));
            frozen.Expect(std::string(ProfileName(life->selected_profile)) + ".final_state",
                          CheckpointDigest(*life));
            for (const auto id : paged->extents()) {
              const auto extent = node.catalog().Describe(id);
              if (!extent || extent->state != llmp::catalog::ExtentState::kResident)
                return std::unexpected("baseline weight not resident");
              life->weight_generations.emplace_back(extent->content_generation,
                                                    extent->backing_generation);
            }
            if (auto x = runner->slots().Clear(0); !x) return x;
            auto& slots = runner->slots();
            if (slots.positions(0) || slots.spilled(0) || slots.restoring(0) ||
                slots.verify_pending(0) || slots.borrowed(0))
              return std::unexpected("EXL3 lifecycle clear incomplete");
            for (const auto& shape : shapes) {
              const auto past = shape.segments.front().past;
              if (past == 153) {
                if (auto x = slots.CopyState(0, life->state_readback, life->saved_pages, true); !x)
                  return x;
                if (std::memcmp(life->saved_state, life->state_readback,
                                static_cast<std::size_t>(life->saved_bytes)) == 0)
                  return std::unexpected("EXL3 checkpoint saw no changed state");
                if (auto x = slots.PrepareRestore(0, life->saved_positions, life->saved_footprint,
                                                  slots.kept_layout_id());
                    !x)
                  return x;
                if (!slots.restoring(0)) return std::unexpected("EXL3 checkpoint not preparing");
                if (auto x = slots.CopyState(0, life->saved_state, life->saved_pages, false); !x)
                  return x;
                if (auto x = slots.CompleteRestore(0, life->saved_positions); !x) return x;
                if (auto x = CheckSavedState(*life); !x) return x;
                testing::Test::RecordProperty("checkpoint_bytes_restored",
                                              std::to_string(life->saved_bytes));
                for (std::uint32_t replay = 145; replay < 153; ++replay)
                  if (auto x = run_step(Shape(replay, 1), false); !x) return x;
              }
              if (past == 157) {
                if (auto x = SaveState(*life, false); !x) return x;
                if (auto x = slots.Spill(0); !x) return x;
                if (!slots.spilled(0) || !slots.kept_whole(0))
                  return std::unexpected("EXL3 spill did not retain whole state");
                if (auto x = slots.Restore(0); !x) return x;
                if (auto x = CheckSavedState(*life); !x) return x;
                testing::Test::RecordProperty("spill_bytes_restored",
                                              std::to_string(life->saved_bytes));
              }
              if (auto x = run_step(shape, false); !x) return x;
              if (past == 0) {
                if (!CanStoreFinalState(compared_rows, life->final_bytes))
                  return std::unexpected("EXL3 baseline state cannot reuse live oracle bytes");
                std::memcpy(life->oracle.data(), life->saved_state,
                            static_cast<std::size_t>(life->final_bytes));
                if (auto x = SaveState(*life, true); !x) return x;
                if (life->saved_positions != 145)
                  return std::unexpected("EXL3 checkpoint position");
                frozen.Expect(
                    std::string(ProfileName(life->selected_profile)) + ".checkpoint_state",
                    CheckpointDigest(*life));
              }
            }
            if (slots.positions(0) != 161 || compared_rows != 169 || executed_steps != 42 ||
                !SameRanges(slots.live(0, 0).used_ranges(), life->final_pages))
              return std::unexpected("EXL3 lifecycle final inventory differs");
            if (auto x = slots.CopyState(0, life->state_readback, life->final_pages, true); !x)
              return x;
            if (std::memcmp(life->oracle.data(), life->state_readback,
                            static_cast<std::size_t>(life->final_bytes)) != 0)
              return std::unexpected("EXL3 final state differs from uninterrupted candidate");
            for (std::size_t i = 0; i < paged->extents().size(); ++i) {
              const auto extent = node.catalog().Describe(paged->extents()[i]);
              if (!extent || extent->state != llmp::catalog::ExtentState::kResident ||
                  life->weight_generations[i] !=
                      std::pair{extent->content_generation, extent->backing_generation})
                return std::unexpected("EXL3 weight identity changed across state operations");
            }
            std::ostringstream report;
            for (const auto& record : life->corpus_plans) {
              if (record.implementations.empty() || record.runs != (record.rows == 145 ? 2U : 40U))
                return std::unexpected("EXL3 lifecycle selected execution inventory differs");
              if (optimized) {
                const std::string prefix = mixed_rate ? "exl3.pinned.45o." : "exl3.pinned.40o.";
                const auto count = [&](const char* operation) {
                  return std::ranges::count(record.implementations, prefix + operation);
                };
                const auto selected_count = std::ranges::count_if(
                    record.implementations,
                    [](const std::string& name) { return name.starts_with("exl3."); });
                if (record.rows == 145) {
                  if (count("linear.reconstruct") != 169 || count("bias_add") != 72 ||
                      selected_count != 241)
                    return std::unexpected("EXL3 O lifecycle reconstruction inventory differs");
                } else if (record.rows == 1) {
                  const auto sib3_count = std::ranges::count(record.implementations,
                                                             "exl3.device.sibling3_linear.mgemm");
                  if (count("linear.gemv") != (mixed_rate ? 14 : 48) ||
                      count("linear.gemm") != (mixed_rate ? 35 : 1) ||
                      count("multi_linear.mgemm") != 24 || sib3_count != 24 ||
                      count("bias_add") != 72 || selected_count != 169)
                    return std::unexpected(std::format(
                        "EXL3 O lifecycle scalar inventory differs: gemv={} gemm={} mgemm={} "
                        "sib3={} bias={} exl3={}",
                        count("linear.gemv"), count("linear.gemm"), count("multi_linear.mgemm"),
                        sib3_count, count("bias_add"), selected_count));
                } else {
                  return std::unexpected("EXL3 O lifecycle unexpected selected rows");
                }
              }
              report << "rows=" << record.rows
                     << " bound_plan=" << llmp::base::ToHex(record.identity)
                     << " run_or_record=" << record.runs << '\n';
              for (const auto& name : record.implementations) report << name << '\n';
            }
            testing::Test::RecordProperty("lifecycle_selected_programs", report.str());
            testing::Test::RecordProperty("lifecycle_compared_rows", "169");
            testing::Test::RecordProperty("lifecycle_executed_steps", "42");
            testing::Test::RecordProperty("lifecycle_final_positions", "161");
            testing::Test::RecordProperty("lifecycle_final_state_bytes",
                                          std::to_string(life->final_bytes));
            testing::Test::RecordProperty("lifecycle_immutable_weight_extents",
                                          std::to_string(paged->extents().size()));
            return {};
          });
    }
    return std::unexpected("unsupported EXL3 control mode");
  }();
  if (!ran && life->kept) {
    life->kept->prepared = false;
    life->kept_completed = false;
  }
  EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error());
  EXPECT_EQ(node.host_overcharges(), 0U);
  // Retire also runs on every earlier ASSERT return. Failure retains the
  // whole Lifetime, not only the runner and its kernel resources.
  life.reset();
}
TEST(ComponentRunnerExl3Gpu, SameFormat40IndependentReferenceQuality) {
  RunControl(false, true, false, false, true, {}, false, false, 128);
}
TEST(ComponentRunnerExl3Gpu, SameFormat45IndependentReferenceQuality) {
  RunControl(false, true, true, false, true, {}, false, false, 128);
}
TEST(ComponentRunnerExl3Gpu, FixedTeacherCorpusScoresEveryTarget) { RunControl(false, true); }
TEST(ComponentRunnerExl3Gpu, MixedRate45GFixedTeacherCorpusScoresEveryTarget) {
  RunControl(false, true, true);
}
TEST(ComponentRunnerExl3Gpu, SameImplementation40GCheckpointSpillContinuation) {
  RunControl(true, false, false, true);
}
TEST(ComponentRunnerExl3Gpu, SameImplementation45GCheckpointSpillContinuation) {
  RunControl(true, false, true, true);
}
TEST(ComponentRunnerExl3Gpu, Optimized40OFixedTeacherCorpusScoresEveryTarget) {
  RunControl(false, true, false, false, true);
}
TEST(ComponentRunnerExl3Gpu, Optimized45OFixedTeacherCorpusScoresEveryTarget) {
  RunControl(false, true, true, false, true);
}
// The first 256 IDs of the ExLlamaV3 fixture's passage from fresh state, eight-row chunks, 255
// targets against ExLlamaV3's own NLLs (F23).
TEST(ComponentRunnerExl3Gpu, Corpus256Scores40G) {
  RunControl(false, true, false, false, false, {}, false, false, 8);
}
TEST(ComponentRunnerExl3Gpu, Corpus256Scores45G) {
  RunControl(false, true, true, false, false, {}, false, false, 8);
}
TEST(ComponentRunnerExl3Gpu, Corpus256Scores40O) {
  RunControl(false, true, false, false, true, {}, false, false, 8);
}
TEST(ComponentRunnerExl3Gpu, Corpus256Scores45O) {
  RunControl(false, true, true, false, true, {}, false, false, 8);
}
TEST(ComponentRunnerExl3Gpu, SameImplementation40OCheckpointSpillContinuation) {
  RunControl(true, false, false, true, true);
}
TEST(ComponentRunnerExl3Gpu, SameImplementation45OCheckpointSpillContinuation) {
  RunControl(true, false, true, true, true);
}
TEST(ComponentRunnerExl3Gpu, OptimizedKeptStateAdoptsIntoFreshOwner) {
  auto proof = std::make_shared<KeptRestart>();
  RunControl(true, false, false, true, true, proof);
  if (testing::Test::IsSkipped()) return;
  ASSERT_FALSE(testing::Test::HasFailure());
  ASSERT_TRUE(proof->retired);
  ASSERT_EQ(proof->oracle.size(), kFullOracleBytes);
  RunControl(true, false, false, true, true, proof, true);
  if (testing::Test::IsSkipped()) return;
  ASSERT_FALSE(testing::Test::HasFailure());
  EXPECT_TRUE(proof->complete);
}
TEST(ComponentRunnerExl3Gpu, MixedRateOptimizedKeptStateAdoptsIntoFreshOwner) {
  auto proof = std::make_shared<KeptRestart>();
  RunControl(true, false, true, true, true, proof);
  if (testing::Test::IsSkipped()) return;
  ASSERT_FALSE(testing::Test::HasFailure());
  ASSERT_TRUE(proof->retired);
  ASSERT_EQ(proof->oracle.size(), kFullOracleBytes);
  RunControl(true, false, true, true, true, proof, true);
  if (testing::Test::IsSkipped()) return;
  ASSERT_FALSE(testing::Test::HasFailure());
  EXPECT_TRUE(proof->complete);
}
// One four-profile slice: unchanged-address backing reload plus fresh owner,
// not a virtual-address relocation or an OS process restart.
void RunReloadControl(bool mixed_rate, bool optimized) {
  auto proof = std::make_shared<KeptRestart>();
  RunControl(true, false, mixed_rate, true, optimized, proof, false, true);
  if (testing::Test::IsSkipped()) return;
  ASSERT_FALSE(testing::Test::HasFailure());
  ASSERT_TRUE(proof->retired);
  ASSERT_EQ(proof->oracle.size(), kFullOracleBytes);
  RunControl(true, false, mixed_rate, true, optimized, proof, true, true);
  if (testing::Test::IsSkipped()) return;
  ASSERT_FALSE(testing::Test::HasFailure());
  EXPECT_TRUE(proof->complete);
}
TEST(ComponentRunnerExl3Gpu, WeightReloadAndFreshOwner40G) { RunReloadControl(false, false); }
TEST(ComponentRunnerExl3Gpu, WeightReloadAndFreshOwner45G) { RunReloadControl(true, false); }
TEST(ComponentRunnerExl3Gpu, WeightReloadAndFreshOwner40O) { RunReloadControl(false, true); }
TEST(ComponentRunnerExl3Gpu, WeightReloadAndFreshOwner45O) { RunReloadControl(true, true); }

namespace {

// Independent CPU reference decoder for EXL3 trellis tiles + 128-point
// Walsh-Hadamard transform (matching kernels/reference/decode_exl3.cc).
void DecodeExl3ExpertRowsCpu(const llmp::format::TensorFormat& f, std::span<const std::byte> codes,
                             std::span<const std::byte> suh, std::span<const std::byte> svh,
                             std::span<float> out) {
  using llmp::format::Codebook;
  constexpr std::uint64_t kTile = 16;
  constexpr std::uint64_t kPositions = 256;
  constexpr std::uint64_t kHadamardBlock = 128;

  const auto f16_to_f32 = [](std::uint16_t bits) -> float {
    __half h{};
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
  };
  const auto f32_to_f16 = [](float val) -> std::uint16_t {
    const __half h = __float2half_rn(val);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
  };
  const auto codebook_value = [&](Codebook cb, std::uint16_t state) -> std::uint16_t {
    std::uint32_t x = state;
    const auto lop3 = [](std::uint32_t v) { return (v & 0x8FFF8FFFU) ^ 0x3B603B60U; };
    const auto half_sum = [&](std::uint32_t v) {
      return f32_to_f16(f16_to_f32(static_cast<std::uint16_t>(v & 0xFFFFU)) +
                        f16_to_f32(static_cast<std::uint16_t>(v >> 16U)));
    };
    switch (cb) {
      case Codebook::k3Inst:
        x = (x * 89226354U) + 64248484U;
        return half_sum(lop3(x));
      case Codebook::kMcg:
        x *= 0xCBAC1FEDU;
        return half_sum(lop3(x));
      case Codebook::kMul1: {
        x *= 0x83DCD12DU;
        const std::uint32_t sum =
            (x & 0xFFU) + ((x >> 8U) & 0xFFU) + ((x >> 16U) & 0xFFU) + (x >> 24U) + 0x6400U;
        const float h = f16_to_f32(static_cast<std::uint16_t>(sum & 0xFFFFU));
        return f32_to_f16(std::fma(h, f16_to_f32(0x1EEEU), f16_to_f32(0xC931U)));
      }
      case Codebook::kNone:
        break;
    }
    return 0x7E00U;
  };

  std::array<std::uint8_t, kPositions> placement{};
  for (int lane = 0; lane < 32; ++lane) {
    if ((lane & 4) != 0) continue;
    for (int reg = 0; reg < 4; ++reg) {
      for (int high = 0; high < 2; ++high) {
        const int row = ((lane % 4) * 2) + ((reg % 2) * 8) + high;
        const int pair = (lane / 8) + ((reg / 2) * 4);
        const int pos = (8 * lane) + (2 * reg) + high;
        placement.at(static_cast<std::size_t>(pos)) =
            static_cast<std::uint8_t>((row * 16) + (2 * pair));
        placement.at(static_cast<std::size_t>(pos + 32)) =
            static_cast<std::uint8_t>((row * 16) + (2 * pair) + 1);
      }
    }
  }

  const auto word = [](std::span<const std::byte> tile, std::uint32_t w) -> std::uint32_t {
    std::uint32_t v = 0;
    std::memcpy(&v, tile.data() + (std::size_t{4} * w), sizeof(v));
    return v;
  };

  const auto decode_tile = [&](std::span<const std::byte> tile,
                               std::array<std::uint16_t, kPositions>& dst) {
    const std::uint32_t bits = f.params.k_bits;
    if (!f.params.half_bit) {
      const std::uint32_t words = bits * 256 / 32;
      for (std::uint32_t t = 0; t < kPositions; ++t) {
        const std::uint32_t b0 = (t * bits) + bits - 16 + (256 * bits);
        const std::uint32_t b1 = b0 + 16;
        const std::uint32_t i0 = b0 / 32;
        const std::uint32_t i1 = (b1 - 1) / 32;
        const std::uint32_t s0 = ((i1 + 1) * 32) - b1;
        const std::uint64_t merged =
            (std::uint64_t{word(tile, i0 % words)} << 32U) | word(tile, i1 % words);
        const auto st = static_cast<std::uint16_t>((merged >> s0) & 0xFFFFU);
        dst[placement[t]] = codebook_value(f.params.codebook, st);
      }
      return;
    }
    const int ka = static_cast<int>(bits);
    const int bits2 = 2 * ka + 1;
    const int words = 4 * bits2;
    const int gspan = 18 + 3 * ka;
    const auto extract_group = [&](int e) -> std::uint64_t {
      const int hi = (e - 1) / 32;
      const int lo = (e - gspan) / 32;
      const int s = (hi + 1) * 32 - e;
      const auto w_hi = static_cast<__uint128_t>(
          word(tile, static_cast<std::uint32_t>(hi) % static_cast<std::uint32_t>(words)));
      if (hi == lo) return static_cast<std::uint64_t>(((w_hi << 32U) | w_hi) >> s);
      const auto w_mid = static_cast<__uint128_t>(word(
          tile, static_cast<std::uint32_t>(hi - 1 + words) % static_cast<std::uint32_t>(words)));
      if (hi == lo + 1) return static_cast<std::uint64_t>(((w_mid << 32U) | w_hi) >> s);
      const auto w_lo = static_cast<__uint128_t>(
          word(tile, static_cast<std::uint32_t>(lo + words) % static_cast<std::uint32_t>(words)));
      const __uint128_t merged = (w_lo << 64U) | (w_mid << 32U) | w_hi;
      return static_cast<std::uint64_t>(merged >> s);
    };
    for (int lane = 0; lane < 32; ++lane) {
      const int t_offset = 8 * lane;
      const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
      const int e3 = e7 - 2 * bits2;
      std::uint64_t w[8];
      w[7] = extract_group(e7);
      w[6] = w[7] >> (ka + 1);
      w[5] = w[6] >> ka;
      w[4] = w[5] >> (ka + 1);
      w[3] = extract_group(e3);
      w[2] = w[3] >> (ka + 1);
      w[1] = w[2] >> ka;
      w[0] = w[1] >> (ka + 1);
      for (int i = 0; i < 8; ++i) {
        dst[placement[static_cast<std::size_t>(t_offset + i)]] =
            codebook_value(f.params.codebook, static_cast<std::uint16_t>(w[i] & 0xFFFFU));
      }
    }
  };

  const auto hadamard = [](double* v) {
    for (std::uint64_t h = 1; h < kHadamardBlock; h *= 2) {
      for (std::uint64_t i = 0; i < kHadamardBlock; i += 2 * h) {
        for (std::uint64_t j = i; j < i + h; ++j) {
          const double a = v[j];
          const double b = v[j + h];
          v[j] = a + b;
          v[j + h] = a - b;
        }
      }
    }
  };

  const std::uint64_t k = f.shape.ne[0];
  const std::uint64_t n_cols = f.shape.ne[1];
  const std::uint64_t tile_bytes =
      std::uint64_t{32} * f.params.k_bits + (f.params.half_bit ? 16U : 0U);
  std::vector<double> block(k * kHadamardBlock);
  std::vector<double> column(k);
  std::array<std::uint16_t, kPositions> tile{};
  constexpr std::uint64_t kTilesPerBlock = kHadamardBlock / kTile;
  for (std::uint64_t b = 0; b * kHadamardBlock < n_cols; ++b) {
    for (std::uint64_t kt = 0; kt < k / kTile; ++kt) {
      for (std::uint64_t j = 0; j < kTilesPerBlock; ++j) {
        const std::uint64_t nt = (b * kTilesPerBlock) + j;
        const auto tile_span =
            codes.subspan(((kt * (n_cols / kTile)) + nt) * tile_bytes, tile_bytes);
        decode_tile(tile_span, tile);
        for (std::uint64_t r = 0; r < kTile; ++r) {
          for (std::uint64_t c = 0; c < kTile; ++c) {
            block[((kt * kTile + r) * kHadamardBlock) + (j * kTile) + c] =
                f16_to_f32(tile.at((r * kTile) + c));
          }
        }
      }
    }
    for (std::uint64_t row = 0; row < k; ++row) {
      hadamard(&block[row * kHadamardBlock]);
    }
    for (std::uint64_t n = b * kHadamardBlock; n < (b + 1) * kHadamardBlock; ++n) {
      const std::uint64_t j = n - (b * kHadamardBlock);
      for (std::uint64_t row = 0; row < k; ++row) {
        column[row] = block[(row * kHadamardBlock) + j];
      }
      for (std::uint64_t kb = 0; kb < k; kb += kHadamardBlock) {
        hadamard(&column[kb]);
      }
      std::uint16_t sv_bits = 0;
      std::memcpy(&sv_bits, svh.data() + 2 * n, sizeof(sv_bits));
      const double sv = f16_to_f32(sv_bits);
      float* y = out.data() + (n * k);
      for (std::uint64_t row = 0; row < k; ++row) {
        std::uint16_t su_bits = 0;
        std::memcpy(&su_bits, suh.data() + 2 * row, sizeof(su_bits));
        y[row] = static_cast<float>(column[row] * f16_to_f32(su_bits) * sv / 128.0);
      }
    }
  }
}

}  // namespace

struct RoutedCase {
  llmp::format::Codebook codebook;
  std::uint8_t k_bits;
  bool half_bit;
  std::uint32_t k;
  std::uint32_t n;
  std::uint32_t experts;
  std::uint32_t used;
  std::uint32_t tokens;
  std::uint32_t x_lanes;
  llmp::format::Encoding x_encoding;
  bool pitched_expert_array;
  bool include_out_of_range_id;
  // Each token picks `used` distinct experts at random (uneven per-expert
  // counts, as a router's top-k gives) instead of (t * used + u) % experts.
  bool random_ids = false;
  // The plan's step rows; 0 means used * tokens.
  std::uint32_t step_rows = 0;
  // Only pairs whose expert is a multiple of this are compared (1: all), so a
  // large case decodes a bounded subset of its experts on the CPU.
  std::uint32_t checked_expert_stride = 1;
  // The grouped product's edge cases (slice D2f-2b), applied after the IDs above:
  // kOneExpert sends every token's first slot to expert 1 (its row count is the token
  // count), kDuplicates repeats a token's first expert in its second slot (a tie the
  // router could give), kDropped puts IDs outside [0, experts) in every seventh pair.
  // kEvenExperts maps every ID to an even expert (half the experts get no rows).
  enum class Pattern : std::uint8_t { kPlain, kOneExpert, kDuplicates, kDropped, kEvenExperts };
  Pattern pattern = Pattern::kPlain;
  // The plan must be row-invariant (D-092 verify plans): the per-pair product.
  bool row_invariant = false;
  // The case exists to test the grouped product: it must select it.
  bool must_group = false;
};

constexpr std::array<RoutedCase, 4> kSmallRoutedCases{{
    {llmp::format::Codebook::kMcg, 4, false, 256, 256, 6, 2, 3, 1, llmp::format::Encoding::kF16,
     false, true},
    {llmp::format::Codebook::kMcg, 4, false, 256, 384, 4, 2, 2, 2, llmp::format::Encoding::kF32,
     true, false},
    {llmp::format::Codebook::k3Inst, 3, false, 256, 256, 4, 2, 2, 1, llmp::format::Encoding::kF32,
     false, false},
    {llmp::format::Codebook::kMul1, 2, true, 256, 256, 4, 2, 2, 2, llmp::format::Encoding::kF16,
     true, false},
}};

// Routes x through one MatMulId of EXL3 expert weights by the planner and the
// selected source, then compares every checked pair with the CPU trellis +
// Hadamard reference (DecodeExl3ExpertRowsCpu).
void RunRoutedMatMulIdCases(std::span<const RoutedCase> cases, bool replay = false) {
  namespace ex = llmp::kernels::exl3;
  namespace fmt = llmp::format;
  namespace ir = llmp::ir;
  using fmt::Encoding;

  auto packed_cap = ex::QueryPackedCapacity(0);
  ASSERT_TRUE(packed_cap.has_value()) << packed_cap.error();
  auto gemv_cap = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(gemv_cap.has_value()) << gemv_cap.error();
  auto generic_source =
      ex::SelectedSource(ex::FrozenCache::k40G, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(generic_source.has_value()) << generic_source.error();

  auto declarations = kg::Implementations();
  std::vector<std::string> preferred;
  // Tokens from which the grouped product takes the routed product.
  std::uint64_t grouped_min_rows = 0;
  for (auto& impl : (*generic_source)->Implementations()) {
    if (impl.name == "exl3.device.moe.matmul_id.grouped")
      grouped_min_rows = impl.capability->shape.min_rows;
    preferred.push_back(impl.name);
    declarations.push_back(std::move(impl));
  }
  ASSERT_GT(grouped_min_rows, 8U);
  auto registry = llmp::execution::Registry::Create(std::move(declarations));
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;

  auto execution = llmp::providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(execution.has_value()) << execution.error().detail;
  auto stream = (*execution)->CreateStream();
  ASSERT_TRUE(stream.has_value()) << stream.error().detail;

  auto free_cuda = [](void* ptr) {
    if (ptr != nullptr) EXPECT_EQ(cudaFree(ptr), cudaSuccess);
  };
  std::vector<std::unique_ptr<void, decltype(free_cuda)>> allocations;
  const auto allocate = [&](std::uint64_t bytes) -> std::uint64_t {
    void* ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&ptr, std::max<std::uint64_t>(bytes, 256U)), cudaSuccess);
    allocations.emplace_back(ptr, free_cuda);
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
  };

  const auto persistent_bytes = (*generic_source)->persistent_bytes();
  auto launch = (*generic_source)
                    ->Launch(0, **execution, *stream,
                             {.base = allocate(persistent_bytes), .bytes = persistent_bytes});
  ASSERT_TRUE(launch.has_value()) << launch.error().detail;

  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  const auto next_u32 = [&]() -> std::uint32_t {
    rng ^= rng >> 12U;
    rng ^= rng << 25U;
    rng ^= rng >> 27U;
    return static_cast<std::uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32U);
  };

  for (std::size_t case_idx = 0; case_idx < cases.size(); ++case_idx) {
    const auto& cfg = cases[case_idx];
    // Each case's device buffers go when it ends.
    struct Release {
      decltype(allocations)& owned;
      std::size_t keep;
      ~Release() { owned.erase(owned.begin() + static_cast<std::ptrdiff_t>(keep), owned.end()); }
    } release{allocations, allocations.size()};
    SCOPED_TRACE(
        std::format("case={} codebook={} bits={}{} k={} n={} E={} U={} T={} B1={} x={} "
                    "random_ids={}",
                    case_idx, static_cast<int>(cfg.codebook), cfg.k_bits, cfg.half_bit ? ".5" : "",
                    cfg.k, cfg.n, cfg.experts, cfg.used, cfg.tokens, cfg.x_lanes,
                    cfg.x_encoding == Encoding::kF32 ? "f32" : "f16", cfg.random_ids));

    fmt::TensorFormat weights_fmt{
        .encoding = Encoding::kExl3Trellis,
        .params = {.k_bits = cfg.k_bits, .codebook = cfg.codebook, .half_bit = cfg.half_bit},
        .layout = fmt::Layout::kExl3Tiles,
        .shape = *fmt::ShapeOf(std::array<std::uint64_t, 3>{cfg.k, cfg.n, cfg.experts})};
    auto one_expert_fmt = weights_fmt;
    one_expert_fmt.shape = *fmt::ShapeOf(std::array<std::uint64_t, 2>{cfg.k, cfg.n});

    const auto one_parts = fmt::PartsOf(one_expert_fmt);
    ASSERT_TRUE(one_parts.has_value());

    const std::size_t single_codes_bytes =
        ex::TrellisBytes(ex::Weights{.k = static_cast<int>(cfg.k),
                                     .n = static_cast<int>(cfg.n),
                                     .bits = cfg.k_bits,
                                     .codebook = cfg.codebook,
                                     .half_bit = cfg.half_bit});
    const std::size_t single_suh_bytes = static_cast<std::size_t>(cfg.k) * sizeof(__half);
    const std::size_t single_svh_bytes = static_cast<std::size_t>(cfg.n) * sizeof(__half);
    const std::size_t single_marker_bytes =
        cfg.codebook == fmt::Codebook::k3Inst ? 0U : sizeof(std::uint32_t);

    const std::size_t codes_pitch = cfg.pitched_expert_array
                                        ? ((single_codes_bytes + 511U) / 512U) * 512U + 256U
                                        : single_codes_bytes;
    const std::size_t suh_pitch = cfg.pitched_expert_array
                                      ? ((single_suh_bytes + 255U) / 256U) * 256U + 128U
                                      : single_suh_bytes;
    const std::size_t svh_pitch = cfg.pitched_expert_array
                                      ? ((single_svh_bytes + 255U) / 256U) * 256U + 128U
                                      : single_svh_bytes;
    const std::size_t marker_pitch = single_marker_bytes;

    std::vector<std::byte> host_codes(codes_pitch * (cfg.experts - 1U) + single_codes_bytes);
    std::vector<std::byte> host_suh(suh_pitch * (cfg.experts - 1U) + single_suh_bytes);
    std::vector<std::byte> host_svh(svh_pitch * (cfg.experts - 1U) + single_svh_bytes);
    std::vector<std::byte> host_marker(
        single_marker_bytes == 0U ? 0U : marker_pitch * (cfg.experts - 1U) + single_marker_bytes);

    // Decoded on first use by a checked pair.
    std::vector<std::vector<float>> decoded_experts(cfg.experts);

    for (std::uint32_t e = 0; e < cfg.experts; ++e) {
      auto* codes_e = reinterpret_cast<std::uint16_t*>(host_codes.data() + e * codes_pitch);
      for (std::size_t i = 0; i < single_codes_bytes / sizeof(std::uint16_t); ++i) {
        codes_e[i] = static_cast<std::uint16_t>(next_u32() & 0xFFFFU);
      }
      auto* suh_e = reinterpret_cast<__half*>(host_suh.data() + e * suh_pitch);
      for (std::uint32_t i = 0; i < cfg.k; ++i) {
        const float sign = (next_u32() & 1U) != 0U ? 1.0f : -1.0f;
        suh_e[i] = __float2half_rn(sign);
      }
      auto* svh_e = reinterpret_cast<__half*>(host_svh.data() + e * svh_pitch);
      for (std::uint32_t i = 0; i < cfg.n; ++i) {
        const float val =
            (static_cast<float>(static_cast<int>(next_u32() % 9U) - 4) * 0.25f) + 0.5f;
        svh_e[i] = __float2half_rn(val);
      }
      if (single_marker_bytes != 0U) {
        const std::uint32_t marker_val =
            cfg.codebook == fmt::Codebook::kMcg ? 0x77c856d9U : 0x168937a9U;
        std::memcpy(host_marker.data() + e * marker_pitch, &marker_val, sizeof(marker_val));
      }
    }

    const std::size_t x_elements = static_cast<std::size_t>(cfg.k) * cfg.x_lanes * cfg.tokens;
    std::vector<float> host_x_f32(x_elements);
    std::vector<__half> host_x_f16(x_elements);
    for (std::size_t i = 0; i < x_elements; ++i) {
      const float v = static_cast<float>(static_cast<int>(next_u32() % 21U) - 10) * 0.125f;
      host_x_f16[i] = __float2half_rn(v);
      host_x_f32[i] = __half2float(host_x_f16[i]);
    }

    std::vector<std::int32_t> host_ids(static_cast<std::size_t>(cfg.used) * cfg.tokens);
    for (std::uint32_t t = 0; t < cfg.tokens; ++t) {
      for (std::uint32_t u = 0; u < cfg.used; ++u) {
        host_ids[static_cast<std::size_t>(t) * cfg.used + u] =
            static_cast<std::int32_t>((t * cfg.used + u) % cfg.experts);
      }
      if (!cfg.random_ids) continue;
      // A partial Fisher-Yates draw: `used` distinct experts per token.
      std::vector<std::int32_t> pool(cfg.experts);
      for (std::uint32_t e = 0; e < cfg.experts; ++e) pool[e] = static_cast<std::int32_t>(e);
      for (std::uint32_t u = 0; u < cfg.used; ++u) {
        const auto pick = u + next_u32() % (cfg.experts - u);
        std::swap(pool[u], pool[pick]);
        host_ids[static_cast<std::size_t>(t) * cfg.used + u] = pool[u];
      }
    }
    if (cfg.include_out_of_range_id && cfg.tokens > 1 && cfg.used > 1) {
      host_ids[1 * cfg.used + 1] = -1;
    }
    for (std::uint32_t t = 0; t < cfg.tokens; ++t) {
      auto* row = host_ids.data() + static_cast<std::size_t>(t) * cfg.used;
      switch (cfg.pattern) {
        case RoutedCase::Pattern::kPlain:
          break;
        case RoutedCase::Pattern::kOneExpert:
          for (std::uint32_t u = 1; u < cfg.used; ++u)
            if (row[u] == 1) row[u] = row[0] == 1 ? 0 : row[0];
          row[0] = 1;
          break;
        case RoutedCase::Pattern::kDuplicates:
          if (cfg.used > 1) row[1] = row[0];
          break;
        case RoutedCase::Pattern::kEvenExperts:
          for (std::uint32_t u = 0; u < cfg.used; ++u)
            row[u] =
                static_cast<std::int32_t>((static_cast<std::uint32_t>(row[u]) * 2U) % cfg.experts);
          break;
        case RoutedCase::Pattern::kDropped:
          for (std::uint32_t u = 0; u < cfg.used; ++u)
            if ((t * cfg.used + u) % 7U == 3U)
              row[u] = (u % 2U) == 0U ? -1 - static_cast<std::int32_t>(t)
                                      : static_cast<std::int32_t>(cfg.experts + t);
          break;
      }
    }

    std::vector<float> expected_y(static_cast<std::size_t>(cfg.n) * cfg.used * cfg.tokens, 0.0f);
    std::vector<bool> checked(static_cast<std::size_t>(cfg.used) * cfg.tokens, true);
    for (std::uint32_t t = 0; t < cfg.tokens; ++t) {
      for (std::uint32_t u = 0; u < cfg.used; ++u) {
        const std::size_t pair = static_cast<std::size_t>(t) * cfg.used + u;
        const std::int32_t e = host_ids[pair];
        if (e < 0 || static_cast<std::uint32_t>(e) >= cfg.experts) continue;
        if (static_cast<std::uint32_t>(e) % cfg.checked_expert_stride != 0) {
          checked[pair] = false;
          continue;
        }
        const std::size_t x_lane = cfg.x_lanes == 1U ? 0U : u;
        const float* x_row =
            host_x_f32.data() + (static_cast<std::size_t>(t) * cfg.x_lanes + x_lane) * cfg.k;
        auto& w_e = decoded_experts[static_cast<std::size_t>(e)];
        if (w_e.empty()) {
          const auto ue = static_cast<std::size_t>(e);
          w_e.resize(static_cast<std::size_t>(cfg.k) * cfg.n);
          DecodeExl3ExpertRowsCpu(
              one_expert_fmt, std::span(host_codes.data() + ue * codes_pitch, single_codes_bytes),
              std::span(host_suh.data() + ue * suh_pitch, single_suh_bytes),
              std::span(host_svh.data() + ue * svh_pitch, single_svh_bytes), w_e);
        }
        float* y_row = expected_y.data() + pair * cfg.n;
        for (std::uint32_t col = 0; col < cfg.n; ++col) {
          double sum = 0.0;
          const float* w_col = w_e.data() + static_cast<std::size_t>(col) * cfg.k;
          for (std::uint32_t k_i = 0; k_i < cfg.k; ++k_i) {
            sum += static_cast<double>(x_row[k_i]) * static_cast<double>(w_col[k_i]);
          }
          y_row[col] = static_cast<float>(sum);
        }
      }
    }

    ir::Builder b;
    const ir::WeightRef w_ref{.stage = 0,
                              .component = 0,
                              .role = 0,
                              .layer = 0,
                              .expert_array = cfg.pitched_expert_array};
    const auto w_id = b.Weight(weights_fmt, w_ref, "w");
    const auto x_id = b.Input(ir::Dense(cfg.x_encoding, *fmt::ShapeOf(std::array<std::uint64_t, 3>{
                                                            cfg.k, cfg.x_lanes, cfg.tokens})),
                              "x");
    const auto ids_id =
        b.Input(ir::Dense(Encoding::kI32,
                          *fmt::ShapeOf(std::array<std::uint64_t, 2>{cfg.used, cfg.tokens})),
                "ids");
    const auto y_id = b.MatMulId(w_id, x_id, ids_id);
    const auto y_flat =
        b.Reshape(y_id, *fmt::ShapeOf(std::array<std::uint64_t, 2>{cfg.n, cfg.used * cfg.tokens}));
    b.Output(y_flat);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    co::StepGraph step{std::move(*graph), {}, {}, {}};
    std::vector<std::pair<std::string, fmt::PartRole>> weight_parts{
        {"w.trellis", fmt::PartRole::kCodes},
        {"w.suh", fmt::PartRole::kInputSigns},
        {"w.svh", fmt::PartRole::kOutputSigns}};
    if (single_marker_bytes != 0U) {
      weight_parts.emplace_back(cfg.codebook == fmt::Codebook::kMcg ? "w.mcg" : "w.mul1",
                                fmt::PartRole::kCodebookMarker);
    }
    step.weights.push_back({.tensor = w_id, .ref = w_ref, .parts = weight_parts});
    step.inputs.push_back({.tensor = x_id, .kind = co::InputKind::kTokens});
    step.inputs.push_back({.tensor = ids_id, .kind = co::InputKind::kTokens});
    step.logits = y_flat;

    pl::Policy policy;
    policy.vector_rows = 16;
    policy.row_invariant = cfg.row_invariant;
    const pl::StepShape shape{
        .phase = replay && cfg.tokens == 1 ? pl::Phase::kDecode : pl::Phase::kPrefill,
        .segments = {{.slot = 0,
                      .rows = cfg.step_rows != 0 ? cfg.step_rows : cfg.used * cfg.tokens,
                      .past = 0,
                      .read_cells = 256,
                      .outputs = cfg.used * cfg.tokens}}};
    pl::PlanOptions plan_opts;
    plan_opts.staged = std::vector<ir::TensorId>{x_id, ids_id};
    plan_opts.written = &kg::WrittenBytes;
    plan_opts.within = &kg::WithinRoot;
    plan_opts.shape = &shape;
    auto plan = pl::Plan(step.graph.Clone(), *registry,
                         {.device_class = "sm_121",
                          .arch = static_cast<std::uint32_t>(packed_cap->arch),
                          .tuned = (*generic_source)->Tuning(packed_cap->arch),
                          .preferred = preferred},
                         policy, plan_opts);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;

    const auto d_codes = allocate(host_codes.size());
    const auto d_suh = allocate(host_suh.size());
    const auto d_svh = allocate(host_svh.size());
    const auto d_marker = single_marker_bytes != 0U ? allocate(host_marker.size()) : 0ULL;
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_codes), host_codes.data(), host_codes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_suh), host_suh.data(), host_suh.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_svh), host_svh.data(), host_svh.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    if (single_marker_bytes != 0U) {
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_marker), host_marker.data(),
                           host_marker.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    kn::Addresses addresses;
    addresses.weight = [&](const ir::WeightRef&, fmt::PartRole role) -> std::uint64_t {
      switch (role) {
        case fmt::PartRole::kCodes:
          return d_codes;
        case fmt::PartRole::kInputSigns:
          return d_suh;
        case fmt::PartRole::kOutputSigns:
          return d_svh;
        case fmt::PartRole::kCodebookMarker:
          return d_marker;
        default:
          return 0;
      }
    };
    if (cfg.pitched_expert_array) {
      addresses.expert_part = [&](std::uint32_t,
                                  std::string_view name) -> std::optional<kn::ExpertPartBinding> {
        if (name == "w.trellis") {
          return kn::ExpertPartBinding{.address = d_codes,
                                       .bytes = host_codes.size(),
                                       .pitch = codes_pitch,
                                       .format = one_expert_fmt,
                                       .role = fmt::PartRole::kCodes};
        }
        if (name == "w.suh") {
          return kn::ExpertPartBinding{.address = d_suh,
                                       .bytes = host_suh.size(),
                                       .pitch = suh_pitch,
                                       .format = one_expert_fmt,
                                       .role = fmt::PartRole::kInputSigns};
        }
        if (name == "w.svh") {
          return kn::ExpertPartBinding{.address = d_svh,
                                       .bytes = host_svh.size(),
                                       .pitch = svh_pitch,
                                       .format = one_expert_fmt,
                                       .role = fmt::PartRole::kOutputSigns};
        }
        if (name == "w.mcg" || name == "w.mul1") {
          return kn::ExpertPartBinding{.address = d_marker,
                                       .bytes = host_marker.size(),
                                       .pitch = marker_pitch,
                                       .format = one_expert_fmt,
                                       .role = fmt::PartRole::kCodebookMarker};
        }
        return std::nullopt;
      };
    }

    kg::DeviceChoices choices;
    choices.mul_mat = [](const ggml_tensor*) -> std::expected<kg::MulMatPath, kg::KernelFailure> {
      return kg::MulMatPath::kCublas;
    };
    const kn::LowerInput lower_in{*plan, step, shape, addresses, 256};
    auto lowered =
        kg::LowerStep(lower_in, *registry, choices, {.selected_source = generic_source->get()});
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_EQ(lowered->selected.size(), 1U);
    const bool expect_grouped =
        !cfg.row_invariant && ex::GroupedRouted(cfg.tokens, cfg.used, cfg.experts);
    if (cfg.pattern != RoutedCase::Pattern::kPlain || cfg.must_group)
      ASSERT_TRUE(expect_grouped) << "an edge case of the grouped product must select it";
    const std::string routed_impl =
        expect_grouped ? "exl3.device.moe.matmul_id.grouped" : "exl3.device.moe.matmul_id";
    const std::string expected_impl =
        cfg.x_encoding == Encoding::kF32 ? routed_impl + ".f32_input" : routed_impl;
    EXPECT_EQ(lowered->selected[0].implementation->name, expected_impl);

    const std::size_t x_bytes =
        x_elements * (cfg.x_encoding == Encoding::kF32 ? sizeof(float) : sizeof(__half));
    const std::size_t ids_bytes = host_ids.size() * sizeof(std::int32_t);
    const std::size_t y_bytes = expected_y.size() * sizeof(float);
    const auto d_x = allocate(x_bytes);
    const auto d_ids = allocate(ids_bytes);
    const auto d_y = allocate(y_bytes);
    ASSERT_EQ(
        cudaMemcpy(reinterpret_cast<void*>(d_x),
                   cfg.x_encoding == Encoding::kF32 ? static_cast<const void*>(host_x_f32.data())
                                                    : static_cast<const void*>(host_x_f16.data()),
                   x_bytes, cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_ids), host_ids.data(), ids_bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(d_y), 0x7F, y_bytes), cudaSuccess);

    lowered->selected[0].tensor->data = reinterpret_cast<void*>(d_y);
    for (const auto& leaf : lowered->leaves) {
      if (leaf.part.has_value()) {
        leaf.tensor->data = reinterpret_cast<void*>(addresses.weight({}, *leaf.part));
      } else if (leaf.primitive == x_id) {
        leaf.tensor->data = reinterpret_cast<void*>(d_x);
      } else if (leaf.primitive == ids_id) {
        leaf.tensor->data = reinterpret_cast<void*>(d_ids);
      }
    }

    const auto scratch_bytes = lowered->selected[0].call->scratch_bytes();
    const auto d_scratch = allocate(scratch_bytes);
    auto bound_call =
        lowered->selected[0].call->Bind(*lowered->selected[0].implementation, **launch,
                                        {.base = d_scratch, .bytes = scratch_bytes});
    ASSERT_TRUE(bound_call.has_value()) << bound_call.error().detail;
    EXPECT_EQ(lowered->selected[0].call->capturable(**launch), !expect_grouped);

    // The legacy-stream weight copies above are not ordered with the
    // non-blocking work stream (CatFlake).
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto native_stream = (*execution)->Submission(*stream);
    ASSERT_TRUE(native_stream.has_value()) << native_stream.error().detail;
    auto run_status = (*bound_call)->Run(*native_stream);
    ASSERT_TRUE(run_status.has_value()) << run_status.error().detail;

    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native_stream->handle)), cudaSuccess);

    std::vector<float> got_y(expected_y.size(), 0.0f);
    ASSERT_EQ(cudaMemcpy(got_y.data(), reinterpret_cast<const void*>(d_y), y_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    if (replay) {
      ASSERT_FALSE(expect_grouped);
      const auto cuda_stream = static_cast<cudaStream_t>(native_stream->handle);
      cudaGraph_t captured_graph = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
      auto capture = (*bound_call)->Run(*native_stream);
      ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &captured_graph), cudaSuccess);
      ASSERT_TRUE(capture) << capture.error().detail;
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, captured_graph, 0), cudaSuccess);
      std::vector<float> eager(got_y.size()), replayed(got_y.size());
      auto ids = host_ids;
      for (int id : {0, -1, 2}) {
        ids.front() = id;
        ASSERT_EQ(cudaMemcpyAsync(reinterpret_cast<void*>(d_ids), ids.data(), ids_bytes,
                                  cudaMemcpyHostToDevice, cuda_stream),
                  cudaSuccess);
        for (bool use_graph : {false, true}) {
          ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(d_y), use_graph ? 0x7f : 0x55, y_bytes,
                                    cuda_stream),
                    cudaSuccess);
          if (use_graph) {
            ASSERT_EQ(cudaGraphLaunch(exec, cuda_stream), cudaSuccess);
          } else {
            ASSERT_TRUE((*bound_call)->Run(*native_stream));
          }
          ASSERT_EQ(cudaMemcpyAsync((use_graph ? replayed : eager).data(),
                                    reinterpret_cast<const void*>(d_y), y_bytes,
                                    cudaMemcpyDeviceToHost, cuda_stream),
                    cudaSuccess);
          ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        }
        EXPECT_EQ(replayed, eager);
        if (id == -1) {
          for (std::size_t j = 0; j < cfg.n; ++j) EXPECT_EQ(replayed[j], 0.F);
        }
      }
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(captured_graph), cudaSuccess);
    }

    double diff_sq = 0.0;
    double ref_sq = 0.0;
    // The small cases' absolute bound, scaled by sqrt(K / 256) for longer sums.
    const float element_bound =
        2.5e-2f * std::max(1.0f, std::sqrt(static_cast<float>(cfg.k) / 256.0f));
    // The grouped product multiplies weights reconstructed by upstream's
    // reconstruct_had kernels, whose F16 butterflies bound a 128 x 128 block's
    // relative L2 error by 2^-7 (exl3_trellis_test's CheckFused); an output
    // is a sum over k of such weights, so its error is about 2^-7 of its
    // pair's RMS, and four standard deviations of that is 2^-5. The pair and
    // overall relative RMS bounds below are the per-pair product's, unchanged.
    const bool grouped = routed_impl.ends_with(".grouped");
    std::vector<float> pair_rms(checked.size(), 0.0f);
    for (std::size_t pair = 0; grouped && pair < checked.size(); ++pair) {
      double sq = 0.0;
      for (std::size_t c = 0; c < cfg.n; ++c)
        sq += static_cast<double>(expected_y[pair * cfg.n + c]) *
              static_cast<double>(expected_y[pair * cfg.n + c]);
      pair_rms[pair] = static_cast<float>(std::sqrt(sq / static_cast<double>(cfg.n)));
    }
    std::size_t reported = 0, wrong_pairs = 0;
    for (std::size_t pair = 0; pair < checked.size(); ++pair) {
      if (!checked[pair]) continue;
      double pair_diff = 0.0, pair_ref = 0.0;
      for (std::size_t c = 0; c < cfg.n; ++c) {
        const std::size_t i = pair * cfg.n + c;
        const double d = static_cast<double>(got_y[i]) - static_cast<double>(expected_y[i]);
        pair_diff += d * d;
        pair_ref += static_cast<double>(expected_y[i]) * static_cast<double>(expected_y[i]);
      }
      if (pair_diff > 1e-5 * std::max(pair_ref, 1e-12)) {
        ++wrong_pairs;
        if (reported++ < 8)
          ADD_FAILURE() << "pair=" << pair << " (token " << pair / cfg.used << ", slot "
                        << pair % cfg.used << ", expert " << host_ids[pair]
                        << ") rel_rms=" << std::sqrt(pair_diff / std::max(pair_ref, 1e-12));
      }
    }
    EXPECT_EQ(wrong_pairs, 0U);
    for (std::size_t i = 0; i < expected_y.size(); ++i) {
      if (!checked[i / cfg.n]) continue;
      const float bound =
          grouped ? std::max(element_bound, 0x1p-5f * pair_rms[i / cfg.n]) : element_bound;
      if (reported < 8 && std::fabs(got_y[i] - expected_y[i]) > bound) {
        ++reported;
        ADD_FAILURE() << "index=" << i << " got " << got_y[i] << " want " << expected_y[i];
      }
      const double d = static_cast<double>(got_y[i]) - static_cast<double>(expected_y[i]);
      diff_sq += d * d;
      ref_sq += static_cast<double>(expected_y[i]) * static_cast<double>(expected_y[i]);
    }
    const double rel_rms = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
    EXPECT_LT(rel_rms, 1.5e-3);
  }
}

TEST(ComponentRunnerExl3Gpu, Exl3MatMulIdReplaysChangingForeignSlots) {
  auto cases = kSmallRoutedCases;
  cases.back().tokens = 1;
  cases.back().used = 1;
  cases.back().x_lanes = 1;
  RunRoutedMatMulIdCases(cases, true);
}

// Gemma 4 26B-A4B's routed experts (width 2816, expert hidden 704 padded to
// 768, top-8 of 128) at every row count a prefill chunk or decode step
// gives (1, 8, 64, 512), at each MCG rate its EXL3 checkpoints use (2, 3, 4)
// and the half-bit MUL1 rates, as gate/up (one shared input row per token)
// and as down (one input row per pair). Router-like ids give uneven
// per-expert counts; only pairs on every fifth expert are decoded on the CPU.
TEST(ComponentRunnerExl3Gpu, Exl3MatMulIdRoutedGemmaShapesMatchReference) {
  using llmp::format::Codebook;
  using llmp::format::Encoding;
  struct Rate {
    Codebook codebook;
    std::uint8_t bits;
    bool half_bit;
  };
  constexpr std::array<Rate, 6> kRates{{{Codebook::kMcg, 2, false},
                                        {Codebook::kMcg, 3, false},
                                        {Codebook::kMcg, 4, false},
                                        {Codebook::kMul1, 1, true},
                                        {Codebook::kMul1, 2, true},
                                        {Codebook::kMul1, 3, true}}};
  std::vector<RoutedCase> cases;
  for (const auto& rate : kRates) {
    for (const std::uint32_t tokens : {1U, 8U, 64U, 512U}) {
      for (const bool down : {false, true}) {
        for (const auto x_encoding : {Encoding::kF32, Encoding::kF16})
          cases.push_back({.codebook = rate.codebook,
                           .k_bits = rate.bits,
                           .half_bit = rate.half_bit,
                           .k = down ? 768U : 2816U,
                           .n = down ? 2816U : 768U,
                           .experts = 128,
                           .used = 8,
                           .tokens = tokens,
                           .x_lanes = down ? 8U : 1U,
                           .x_encoding = x_encoding,
                           .pitched_expert_array = true,
                           .include_out_of_range_id = false,
                           .random_ids = true,
                           .step_rows = tokens,
                           .checked_expert_stride = 5});
      }
    }
  }
  // A 4-slot step of 1,024 rows: 8,192 routed pairs, past the former
  // 4,096-pair bound, at the MCG rates of Gemma 4's EXL3 checkpoints.
  for (std::size_t r = 0; r < 3; ++r) {
    for (const bool down : {false, true}) {
      cases.push_back({.codebook = kRates[r].codebook,
                       .k_bits = kRates[r].bits,
                       .half_bit = kRates[r].half_bit,
                       .k = down ? 768U : 2816U,
                       .n = down ? 2816U : 768U,
                       .experts = 128,
                       .used = 8,
                       .tokens = 1024,
                       .x_lanes = down ? 8U : 1U,
                       .x_encoding = Encoding::kF32,
                       .pitched_expert_array = true,
                       .include_out_of_range_id = false,
                       .random_ids = true,
                       .step_rows = 1024,
                       .checked_expert_stride = 5});
    }
  }
  RunRoutedMatMulIdCases(cases);
}

// The grouped routed product's edge cases (slice D2f-2b), at and past the row
// count from which it is selected: experts with no rows (128 experts, 2 a token),
// every token on one expert, a token's expert repeated, IDs outside the expert
// range (zero rows), row counts that are not tile multiples, both input lanes and
// encodings, two rates, and expert counts that split into unequal reconstruction
// batches (129 experts of Gemma's gate shape: 65 then 64).
TEST(ComponentRunnerExl3Gpu, Exl3MatMulIdGroupedEdgeCasesMatchReference) {
  using llmp::format::Codebook;
  using llmp::format::Encoding;
  using Pattern = RoutedCase::Pattern;
  std::vector<RoutedCase> cases;
  struct Rate {
    Codebook codebook;
    std::uint8_t bits;
    bool half_bit;
  };
  for (const Rate rate : {Rate{Codebook::kMcg, 4, false}, Rate{Codebook::kMul1, 2, true}}) {
    for (const auto pattern :
         {Pattern::kPlain, Pattern::kOneExpert, Pattern::kDuplicates, Pattern::kDropped}) {
      for (const std::uint32_t tokens : {64U, 65U, 203U}) {
        for (const bool per_pair : {false, true}) {
          cases.push_back({.codebook = rate.codebook,
                           .k_bits = rate.bits,
                           .half_bit = rate.half_bit,
                           .k = 256,
                           .n = 384,
                           .experts = 6,
                           .used = 2,
                           .tokens = tokens,
                           .x_lanes = per_pair ? 2U : 1U,
                           .x_encoding = per_pair ? Encoding::kF16 : Encoding::kF32,
                           .pitched_expert_array = true,
                           .include_out_of_range_id = false,
                           .random_ids = true,
                           .step_rows = tokens,
                           .pattern = pattern});
        }
      }
    }
    // Half the experts empty.
    cases.push_back({.codebook = rate.codebook,
                     .k_bits = rate.bits,
                     .half_bit = rate.half_bit,
                     .k = 256,
                     .n = 256,
                     .experts = 128,
                     .used = 8,
                     .tokens = 512,
                     .x_lanes = 1,
                     .x_encoding = Encoding::kF32,
                     .pitched_expert_array = true,
                     .include_out_of_range_id = false,
                     .random_ids = true,
                     .step_rows = 512,
                     .pattern = Pattern::kEvenExperts});
  }
  // Gemma's shapes with every token's first slot on one expert, all experts checked.
  for (const bool down : {false, true}) {
    cases.push_back({.codebook = Codebook::kMcg,
                     .k_bits = 3,
                     .half_bit = false,
                     .k = down ? 768U : 2816U,
                     .n = down ? 2816U : 768U,
                     .experts = 16,
                     .used = 8,
                     .tokens = 512,
                     .x_lanes = down ? 8U : 1U,
                     .x_encoding = Encoding::kF32,
                     .pitched_expert_array = true,
                     .include_out_of_range_id = false,
                     .random_ids = true,
                     .step_rows = 512,
                     .pattern = Pattern::kOneExpert});
  }
  // Two unequal reconstruction batches.
  cases.push_back({.codebook = Codebook::kMcg,
                   .k_bits = 2,
                   .half_bit = false,
                   .k = 2816,
                   .n = 768,
                   .experts = 129,
                   .used = 8,
                   .tokens = 256,
                   .x_lanes = 1,
                   .x_encoding = Encoding::kF32,
                   .pitched_expert_array = true,
                   .include_out_of_range_id = false,
                   .random_ids = true,
                   .step_rows = 256,
                   .checked_expert_stride = 8});
  for (auto& c : cases) c.must_group = true;
  // D-092 verify plans keep the per-pair product at prefill rows: Gemma's shapes
  // at 512 rows under a row-invariant policy.
  for (const bool down : {false, true}) {
    cases.push_back({.codebook = Codebook::kMcg,
                     .k_bits = 4,
                     .half_bit = false,
                     .k = down ? 768U : 2816U,
                     .n = down ? 2816U : 768U,
                     .experts = 128,
                     .used = 8,
                     .tokens = 512,
                     .x_lanes = down ? 8U : 1U,
                     .x_encoding = Encoding::kF32,
                     .pitched_expert_array = true,
                     .include_out_of_range_id = false,
                     .random_ids = true,
                     .step_rows = 512,
                     .checked_expert_stride = 5,
                     .row_invariant = true});
  }
  RunRoutedMatMulIdCases(cases);
}

TEST(ComponentRunnerExl3Gpu, Exl3MatMulIdRoutedMoEMatchesReferenceAndMeasuresThroughput) {
  namespace ex = llmp::kernels::exl3;
  namespace fmt = llmp::format;
  namespace ir = llmp::ir;
  using fmt::Encoding;

  auto packed_cap = ex::QueryPackedCapacity(0);
  ASSERT_TRUE(packed_cap.has_value()) << packed_cap.error();
  auto gemv_cap = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(gemv_cap.has_value()) << gemv_cap.error();
  auto generic_source =
      ex::SelectedSource(ex::FrozenCache::k40G, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(generic_source.has_value()) << generic_source.error();

  auto declarations = kg::Implementations();
  std::vector<std::string> preferred;
  for (auto& impl : (*generic_source)->Implementations()) {
    preferred.push_back(impl.name);
    declarations.push_back(std::move(impl));
  }
  auto registry = llmp::execution::Registry::Create(std::move(declarations));
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;

  auto execution = llmp::providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(execution.has_value()) << execution.error().detail;
  auto stream = (*execution)->CreateStream();
  ASSERT_TRUE(stream.has_value()) << stream.error().detail;

  auto free_cuda = [](void* ptr) {
    if (ptr != nullptr) EXPECT_EQ(cudaFree(ptr), cudaSuccess);
  };
  std::vector<std::unique_ptr<void, decltype(free_cuda)>> allocations;
  const auto allocate = [&](std::uint64_t bytes) -> std::uint64_t {
    void* ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&ptr, std::max<std::uint64_t>(bytes, 256U)), cudaSuccess);
    allocations.emplace_back(ptr, free_cuda);
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
  };

  const auto persistent_bytes = (*generic_source)->persistent_bytes();
  auto launch = (*generic_source)
                    ->Launch(0, **execution, *stream,
                             {.base = allocate(persistent_bytes), .bytes = persistent_bytes});
  ASSERT_TRUE(launch.has_value()) << launch.error().detail;

  RunRoutedMatMulIdCases(kSmallRoutedCases);
  if (testing::Test::HasFatalFailure()) return;

  // Throughput benchmark on routed MoE kMatMulId (K=1024, N=1024, E=16, U=4, T=8).
  {
    constexpr int kBenchK = 1024;
    constexpr int kBenchN = 1024;
    constexpr int kBenchE = 16;
    constexpr int kBenchU = 4;
    constexpr int kBenchT = 8;
    constexpr int kBenchPairs = kBenchU * kBenchT;
    constexpr std::uint8_t kBenchBits = 4;
    const std::size_t single_codes = ex::TrellisBytes(ex::Weights{.k = kBenchK,
                                                                  .n = kBenchN,
                                                                  .bits = kBenchBits,
                                                                  .codebook = fmt::Codebook::kMcg,
                                                                  .half_bit = false});
    const std::size_t single_suh = static_cast<std::size_t>(kBenchK) * sizeof(__half);
    const std::size_t single_svh = static_cast<std::size_t>(kBenchN) * sizeof(__half);
    const auto d_codes = allocate(single_codes * kBenchE);
    const auto d_suh = allocate(single_suh * kBenchE);
    const auto d_svh = allocate(single_svh * kBenchE);
    const auto d_x = allocate(static_cast<std::size_t>(kBenchK) * kBenchT * sizeof(__half));
    const auto d_ids = allocate(static_cast<std::size_t>(kBenchPairs) * sizeof(std::int32_t));
    const auto d_y = allocate(static_cast<std::size_t>(kBenchN) * kBenchPairs * sizeof(float));
    const auto d_tables = allocate(768U);

    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(d_codes), 0x55, single_codes * kBenchE),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(d_suh), 0x3C, single_suh * kBenchE), cudaSuccess);
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(d_svh), 0x3C, single_svh * kBenchE), cudaSuccess);
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(d_x), 0x3C,
                         static_cast<std::size_t>(kBenchK) * kBenchT * sizeof(__half)),
              cudaSuccess);
    std::vector<std::int32_t> bench_ids(kBenchPairs);
    for (int i = 0; i < kBenchPairs; ++i) bench_ids[static_cast<std::size_t>(i)] = i % kBenchE;
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_ids), bench_ids.data(),
                         bench_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    auto plan = ex::DefaultMultiGemmPlan(fmt::Codebook::kMcg, *packed_cap, kBenchPairs, kBenchK,
                                         kBenchN, kBenchBits, ex::Output::kF32, false);
    ASSERT_TRUE(plan.has_value());

    const ex::RoutedLinearOperands ops{
        .weights = {.trellis = d_codes,
                    .suh = d_suh,
                    .svh = d_svh,
                    .k = kBenchK,
                    .n = kBenchN,
                    .bits = kBenchBits,
                    .codebook = fmt::Codebook::kMcg,
                    .half_bit = false},
        .trellis_pitch = single_codes,
        .suh_pitch = single_suh,
        .svh_pitch = single_svh,
        .experts = kBenchE,
        .ids = d_ids,
        .ids_stride = static_cast<std::uint64_t>(kBenchU) * sizeof(std::int32_t),
        .used = kBenchU,
        .tokens = kBenchT,
        .x = d_x,
        .x_lanes = 1,
        .x_is_f32 = false,
        .x_prepared = allocate(static_cast<std::size_t>(kBenchPairs) * kBenchK * sizeof(__half)),
        .trellis_table = d_tables,
        .suh_table = d_tables + 256U,
        .svh_table = d_tables + 512U,
        .a_had = allocate(static_cast<std::size_t>(kBenchPairs) * kBenchK * sizeof(__half)),
        .y = d_y,
        .output = ex::Output::kF32};

    auto raw_ctx = ex::LaunchContext::Create(0, **execution, *stream, allocate(ex::kLockBytes));
    ASSERT_TRUE(raw_ctx.has_value()) << raw_ctx.error().detail;
    for (int w = 0; w < 10; ++w) {
      auto st = (*raw_ctx)->RoutedGemm(ops, *plan);
      ASSERT_TRUE(st.has_value()) << st.error().detail;
    }
    const auto cuda_stream = static_cast<cudaStream_t>((*execution)->Submission(*stream)->handle);
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);

    // Verify RoutedGemm is CUDA-graph capturable and replays identically.
    {
      std::vector<float> eager_y(static_cast<std::size_t>(kBenchN) * kBenchPairs, 0.0f);
      ASSERT_EQ(cudaMemcpy(eager_y.data(), reinterpret_cast<const void*>(d_y),
                           eager_y.size() * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(d_y), 0, eager_y.size() * sizeof(float),
                                cuda_stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);

      cudaGraph_t graph = nullptr;
      cudaGraphExec_t graph_exec = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
      auto cap_st = (*raw_ctx)->RoutedGemm(ops, *plan);
      ASSERT_TRUE(cap_st.has_value()) << cap_st.error().detail;
      ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
      ASSERT_NE(graph, nullptr);
      ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(graph_exec, cuda_stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);

      std::vector<float> replay_y(eager_y.size(), 0.0f);
      ASSERT_EQ(cudaMemcpy(replay_y.data(), reinterpret_cast<const void*>(d_y),
                           replay_y.size() * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(replay_y, eager_y);
      ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
      ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    ASSERT_EQ(cudaEventCreate(&ev_start), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev_stop), cudaSuccess);
    constexpr int kTimedIters = 50;
    ASSERT_EQ(cudaEventRecord(ev_start, cuda_stream), cudaSuccess);
    for (int it = 0; it < kTimedIters; ++it) {
      auto st = (*raw_ctx)->RoutedGemm(ops, *plan);
      ASSERT_TRUE(st.has_value()) << st.error().detail;
    }
    ASSERT_EQ(cudaEventRecord(ev_stop, cuda_stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
    float elapsed_ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(ev_start), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(ev_stop), cudaSuccess);
    raw_ctx->reset();

    const double mean_us = (static_cast<double>(elapsed_ms) * 1000.0) / kTimedIters;
    const double active_bytes = static_cast<double>(kBenchPairs) *
                                static_cast<double>(single_codes + single_suh + single_svh);
    const double gbps = (active_bytes / (mean_us * 1e-6)) / 1e9;
    const double tflops =
        (2.0 * kBenchPairs * static_cast<double>(kBenchK) * static_cast<double>(kBenchN)) /
        (mean_us * 1e-6) / 1e12;
    EXPECT_GT(mean_us, 0.0);
    EXPECT_TRUE(std::isfinite(gbps));
    testing::Test::RecordProperty("routed_moe_latency_us", std::format("{:.2f}", mean_us));
    testing::Test::RecordProperty("routed_moe_bandwidth_gbps", std::format("{:.2f}", gbps));
    testing::Test::RecordProperty("routed_moe_tflops", std::format("{:.3f}", tflops));
  }

  // GPU row-invariance check across multi-tile shapes (split-K > 1), batch sizes 1..128,
  // all codebooks (kMcg, k3Inst, kMul1), half-bit, MultiGemm, and RoutedGemm.
  {
    constexpr int kRowInvK = 512;
    constexpr int kRowInvN = 256;
    constexpr int kMaxRows = 128;
    const auto d_x = allocate(static_cast<std::size_t>(kMaxRows) * kRowInvK * sizeof(__half));
    const auto d_a_had =
        allocate(2ULL * static_cast<std::size_t>(kMaxRows) * kRowInvK * sizeof(__half));
    const auto d_y = allocate(2ULL * static_cast<std::size_t>(kMaxRows) * kRowInvN * sizeof(float));
    const auto d_suh = allocate(static_cast<std::size_t>(kRowInvK) * sizeof(__half));
    const auto d_svh = allocate(static_cast<std::size_t>(kRowInvN) * sizeof(__half));

    std::vector<__half> h_suh(kRowInvK, __float2half(1.0f));
    std::vector<__half> h_svh(kRowInvN, __float2half(1.0f));
    std::vector<__half> h_x(static_cast<std::size_t>(kMaxRows) * kRowInvK);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
      const float val =
          (static_cast<float>(static_cast<int>((i * 73U + 19U) % 200U) - 100)) * 0.01f;
      h_x[i] = __float2half(val);
    }
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_suh), h_suh.data(),
                         h_suh.size() * sizeof(__half), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_svh), h_svh.data(),
                         h_svh.size() * sizeof(__half), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_x), h_x.data(), h_x.size() * sizeof(__half),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    auto raw_ctx = ex::LaunchContext::Create(0, **execution, *stream, allocate(ex::kLockBytes));
    ASSERT_TRUE(raw_ctx.has_value()) << raw_ctx.error().detail;
    const auto cuda_stream = static_cast<cudaStream_t>((*execution)->Submission(*stream)->handle);

    struct VariantSpec {
      fmt::Codebook codebook;
      std::uint8_t bits;
      bool half_bit;
    };
    constexpr std::array<VariantSpec, 4> kVariants{{
        {fmt::Codebook::kMcg, 4, false},
        {fmt::Codebook::k3Inst, 4, false},
        {fmt::Codebook::kMul1, 4, false},
        {fmt::Codebook::kMul1, 2, true},
    }};

    for (const auto& var : kVariants) {
      const ex::Weights weights_desc{.k = kRowInvK,
                                     .n = kRowInvN,
                                     .bits = var.bits,
                                     .codebook = var.codebook,
                                     .half_bit = var.half_bit};
      const std::size_t codes_bytes = ex::TrellisBytes(weights_desc);
      const auto d_codes = allocate(codes_bytes);
      std::vector<std::uint8_t> h_codes(codes_bytes);
      for (std::size_t i = 0; i < h_codes.size(); ++i) {
        h_codes[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xFFU);
      }
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_codes), h_codes.data(), codes_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

      std::vector<std::vector<float>> solo_y(kMaxRows, std::vector<float>(kRowInvN, 0.0f));
      const auto solo_plan = ex::DefaultGemmPlan(var.codebook, *packed_cap, 1, kRowInvK, kRowInvN,
                                                 var.bits, ex::Output::kF32, var.half_bit);
      ASSERT_TRUE(solo_plan.has_value());
      for (int r = 0; r < kMaxRows; ++r) {
        const ex::LinearOperands solo_ops{
            .weights = {.trellis = d_codes,
                        .suh = d_suh,
                        .svh = d_svh,
                        .k = kRowInvK,
                        .n = kRowInvN,
                        .bits = var.bits,
                        .codebook = var.codebook,
                        .half_bit = var.half_bit},
            .x = d_x + static_cast<std::uint64_t>(r) * kRowInvK * sizeof(__half),
            .a_had = d_a_had,
            .y = d_y,
            .output = ex::Output::kF32,
            .m = 1};
        auto st = (*raw_ctx)->Gemm(solo_ops, *solo_plan);
        ASSERT_TRUE(st.has_value()) << st.error().detail;
        ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(solo_y[static_cast<std::size_t>(r)].data(),
                             reinterpret_cast<const void*>(d_y), kRowInvN * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }

      for (const int batch_rows : {1, 2, 8, 9, 16, 17, 64, 128}) {
        const auto batch_plan =
            ex::DefaultGemmPlan(var.codebook, *packed_cap, batch_rows, kRowInvK, kRowInvN, var.bits,
                                ex::Output::kF32, var.half_bit);
        ASSERT_TRUE(batch_plan.has_value());
        EXPECT_EQ(batch_plan->shape, solo_plan->shape);
        EXPECT_EQ(batch_plan->blocks, solo_plan->blocks);
        const ex::LinearOperands batch_ops{.weights = {.trellis = d_codes,
                                                       .suh = d_suh,
                                                       .svh = d_svh,
                                                       .k = kRowInvK,
                                                       .n = kRowInvN,
                                                       .bits = var.bits,
                                                       .codebook = var.codebook,
                                                       .half_bit = var.half_bit},
                                           .x = d_x,
                                           .a_had = d_a_had,
                                           .y = d_y,
                                           .output = ex::Output::kF32,
                                           .m = batch_rows};
        auto st = (*raw_ctx)->Gemm(batch_ops, *batch_plan);
        ASSERT_TRUE(st.has_value()) << st.error().detail;
        ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        std::vector<float> batch_y(static_cast<std::size_t>(batch_rows) * kRowInvN, 0.0f);
        ASSERT_EQ(cudaMemcpy(batch_y.data(), reinterpret_cast<const void*>(d_y),
                             batch_y.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (int r = 0; r < batch_rows; ++r) {
          for (int col = 0; col < kRowInvN; ++col) {
            ASSERT_EQ(batch_y[static_cast<std::size_t>(r * kRowInvN + col)],
                      solo_y[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)])
                << "GPU Gemm row-invariance mismatch at row=" << r << " col=" << col
                << " batch_rows=" << batch_rows << " bits=" << static_cast<int>(var.bits)
                << " half_bit=" << var.half_bit;
          }
        }
      }

      // Check MultiGemm row-invariance at batch_rows in {1, 16, 128}.
      // DefaultMultiGemmPlan may select a different concurrency/split-K block
      // count than DefaultGemmPlan (Track 2BC), so compare MultiGemm(batch_rows)
      // bit-for-bit against MultiGemm(1) per row, and check MultiGemm(1) against
      // solo_y within FP32 reduction rounding.
      const ex::Weights w_pair{.trellis = d_codes,
                               .suh = d_suh,
                               .svh = d_svh,
                               .k = kRowInvK,
                               .n = kRowInvN,
                               .bits = var.bits,
                               .codebook = var.codebook,
                               .half_bit = var.half_bit};
      const auto mgemm_tables = ex::MultiGemmTables(w_pair, w_pair);
      const auto d_mgemm_tables = allocate(48U);
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_mgemm_tables), mgemm_tables.data(),
                           mgemm_tables.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
      std::vector<std::vector<float>> mgemm_solo_y(solo_y.size(),
                                                   std::vector<float>(kRowInvN, 0.0f));
      {
        const auto mplan1 =
            ex::DefaultMultiGemmPlan(var.codebook, *packed_cap, 1, kRowInvK, kRowInvN, var.bits,
                                     ex::Output::kF32, var.half_bit);
        ASSERT_TRUE(mplan1.has_value());
        for (int r = 0; r < static_cast<int>(solo_y.size()); ++r) {
          const ex::MultiLinearOperands mops1{
              .first = w_pair,
              .second = w_pair,
              .trellis_table = d_mgemm_tables,
              .suh_table = d_mgemm_tables + 16U,
              .svh_table = d_mgemm_tables + 32U,
              .written = mgemm_tables,
              .x = d_x + static_cast<std::uint64_t>(r * kRowInvK) * sizeof(__half),
              .a_had = d_a_had,
              .y = d_y,
              .output = ex::Output::kF32,
              .m = 1};
          auto st = (*raw_ctx)->MultiGemm(mops1, *mplan1);
          ASSERT_TRUE(st.has_value()) << st.error().detail;
          ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
          std::vector<float> row_y(2ULL * kRowInvN, 0.0f);
          ASSERT_EQ(cudaMemcpy(row_y.data(), reinterpret_cast<const void*>(d_y),
                               row_y.size() * sizeof(float), cudaMemcpyDeviceToHost),
                    cudaSuccess);
          for (int col = 0; col < kRowInvN; ++col) {
            ASSERT_EQ(row_y[static_cast<std::size_t>(col)],
                      row_y[static_cast<std::size_t>(kRowInvN + col)])
                << "GPU MultiGemm leg mismatch at row=" << r << " col=" << col;
            ASSERT_NEAR(row_y[static_cast<std::size_t>(col)],
                        solo_y[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)], 1e-4F)
                << "GPU MultiGemm(1) vs solo Gemm mismatch at row=" << r << " col=" << col;
            mgemm_solo_y[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)] =
                row_y[static_cast<std::size_t>(col)];
          }
        }
      }
      for (const int batch_rows : {1, 8, 9, 16, 17, 128}) {
        const auto mplan =
            ex::DefaultMultiGemmPlan(var.codebook, *packed_cap, batch_rows, kRowInvK, kRowInvN,
                                     var.bits, ex::Output::kF32, var.half_bit);
        ASSERT_TRUE(mplan.has_value());
        const ex::MultiLinearOperands mops{.first = w_pair,
                                           .second = w_pair,
                                           .trellis_table = d_mgemm_tables,
                                           .suh_table = d_mgemm_tables + 16U,
                                           .svh_table = d_mgemm_tables + 32U,
                                           .written = mgemm_tables,
                                           .x = d_x,
                                           .a_had = d_a_had,
                                           .y = d_y,
                                           .output = ex::Output::kF32,
                                           .m = batch_rows};
        auto st = (*raw_ctx)->MultiGemm(mops, *mplan);
        ASSERT_TRUE(st.has_value()) << st.error().detail;
        ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        std::vector<float> mgemm_y(2ULL * static_cast<std::size_t>(batch_rows) * kRowInvN, 0.0f);
        ASSERT_EQ(cudaMemcpy(mgemm_y.data(), reinterpret_cast<const void*>(d_y),
                             mgemm_y.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (int leg = 0; leg < 2; ++leg) {
          for (int r = 0; r < batch_rows; ++r) {
            for (int col = 0; col < kRowInvN; ++col) {
              const std::size_t idx =
                  static_cast<std::size_t>((leg * batch_rows + r) * kRowInvN + col);
              ASSERT_EQ(mgemm_y[idx],
                        mgemm_solo_y[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)])
                  << "GPU MultiGemm row-invariance mismatch at leg=" << leg << " row=" << r
                  << " col=" << col << " batch_rows=" << batch_rows;
            }
          }
        }
      }
    }

    // Check RoutedGemm row-invariance across tokens in {1, 8, 32} with used = 4 (up to 128 pairs).
    {
      constexpr int kRoutedE = 4;
      constexpr int kRoutedU = 4;
      constexpr int kMaxTokens = 32;
      constexpr int kMaxPairs = kRoutedU * kMaxTokens;
      const ex::Weights r_desc{.k = kRowInvK,
                               .n = kRowInvN,
                               .bits = 4,
                               .codebook = fmt::Codebook::kMcg,
                               .half_bit = false};
      const std::size_t single_codes = ex::TrellisBytes(r_desc);
      const std::size_t single_suh = static_cast<std::size_t>(kRowInvK) * sizeof(__half);
      const std::size_t single_svh = static_cast<std::size_t>(kRowInvN) * sizeof(__half);
      const auto d_rcodes = allocate(single_codes * kRoutedE);
      const auto d_rsuh = allocate(single_suh * kRoutedE);
      const auto d_rsvh = allocate(single_svh * kRoutedE);
      const auto d_rids = allocate(static_cast<std::size_t>(kMaxPairs) * sizeof(std::int32_t));
      const auto d_rtables = allocate(3ULL * static_cast<std::size_t>(kMaxPairs) * 8U);
      const auto d_rx_prep =
          allocate(static_cast<std::size_t>(kMaxPairs) * kRowInvK * sizeof(__half));

      std::vector<std::uint8_t> h_rcodes(single_codes * kRoutedE);
      for (std::size_t i = 0; i < h_rcodes.size(); ++i) {
        h_rcodes[i] = static_cast<std::uint8_t>((i * 97U + 31U) & 0xFFU);
      }
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_rcodes), h_rcodes.data(), h_rcodes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      for (int e = 0; e < kRoutedE; ++e) {
        ASSERT_EQ(
            cudaMemcpy(reinterpret_cast<void*>(d_rsuh + static_cast<std::size_t>(e) * single_suh),
                       h_suh.data(), single_suh, cudaMemcpyHostToDevice),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(reinterpret_cast<void*>(d_rsvh + static_cast<std::size_t>(e) * single_svh),
                       h_svh.data(), single_svh, cudaMemcpyHostToDevice),
            cudaSuccess);
      }
      std::vector<std::int32_t> h_ids(kMaxPairs);
      for (int p = 0; p < kMaxPairs; ++p) h_ids[static_cast<std::size_t>(p)] = p % kRoutedE;
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_rids), h_ids.data(),
                           h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

      std::vector<std::vector<float>> solo_routed(kMaxTokens,
                                                  std::vector<float>(kRoutedU * kRowInvN, 0.0f));
      for (int t = 0; t < kMaxTokens; ++t) {
        auto plan1 = ex::DefaultMultiGemmPlan(fmt::Codebook::kMcg, *packed_cap, 1, kRowInvK,
                                              kRowInvN, 4, ex::Output::kF32, false);
        ASSERT_TRUE(plan1.has_value());
        plan1->concurrency = std::min(plan1->concurrency, kRoutedU);
        const ex::RoutedLinearOperands ops1{
            .weights = {.trellis = d_rcodes,
                        .suh = d_rsuh,
                        .svh = d_rsvh,
                        .k = kRowInvK,
                        .n = kRowInvN,
                        .bits = 4,
                        .codebook = fmt::Codebook::kMcg,
                        .half_bit = false},
            .trellis_pitch = single_codes,
            .suh_pitch = single_suh,
            .svh_pitch = single_svh,
            .experts = kRoutedE,
            .ids = d_rids + static_cast<std::uint64_t>(t * kRoutedU) * sizeof(std::int32_t),
            .ids_stride = static_cast<std::uint64_t>(kRoutedU) * sizeof(std::int32_t),
            .used = kRoutedU,
            .tokens = 1,
            .x = d_x + static_cast<std::uint64_t>(t) * kRowInvK * sizeof(__half),
            .x_lanes = 1,
            .x_is_f32 = false,
            .x_prepared = 0,
            .trellis_table = d_rtables,
            .suh_table = d_rtables + static_cast<std::uint64_t>(kMaxPairs) * 8U,
            .svh_table = d_rtables + static_cast<std::uint64_t>(kMaxPairs) * 16U,
            .a_had = d_a_had,
            .y = d_y,
            .output = ex::Output::kF32};
        auto st = (*raw_ctx)->RoutedGemm(ops1, *plan1);
        ASSERT_TRUE(st.has_value()) << st.error().detail;
        ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(solo_routed[static_cast<std::size_t>(t)].data(),
                             reinterpret_cast<const void*>(d_y),
                             solo_routed[static_cast<std::size_t>(t)].size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }

      for (const int batch_tokens : {1, 8, 32}) {
        const int pairs = batch_tokens * kRoutedU;
        auto plan_b = ex::DefaultMultiGemmPlan(fmt::Codebook::kMcg, *packed_cap, 1, kRowInvK,
                                               kRowInvN, 4, ex::Output::kF32, false);
        ASSERT_TRUE(plan_b.has_value());
        plan_b->concurrency = std::min(plan_b->concurrency, pairs);
        const ex::RoutedLinearOperands ops_b{
            .weights = {.trellis = d_rcodes,
                        .suh = d_rsuh,
                        .svh = d_rsvh,
                        .k = kRowInvK,
                        .n = kRowInvN,
                        .bits = 4,
                        .codebook = fmt::Codebook::kMcg,
                        .half_bit = false},
            .trellis_pitch = single_codes,
            .suh_pitch = single_suh,
            .svh_pitch = single_svh,
            .experts = kRoutedE,
            .ids = d_rids,
            .ids_stride = static_cast<std::uint64_t>(kRoutedU) * sizeof(std::int32_t),
            .used = kRoutedU,
            .tokens = batch_tokens,
            .x = d_x,
            .x_lanes = 1,
            .x_is_f32 = false,
            .x_prepared = (batch_tokens > 1) ? d_rx_prep : 0,
            .trellis_table = d_rtables,
            .suh_table = d_rtables + static_cast<std::uint64_t>(kMaxPairs) * 8U,
            .svh_table = d_rtables + static_cast<std::uint64_t>(kMaxPairs) * 16U,
            .a_had = d_a_had,
            .y = d_y,
            .output = ex::Output::kF32};
        auto st = (*raw_ctx)->RoutedGemm(ops_b, *plan_b);
        ASSERT_TRUE(st.has_value()) << st.error().detail;
        ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        std::vector<float> batch_routed(static_cast<std::size_t>(pairs) * kRowInvN, 0.0f);
        ASSERT_EQ(cudaMemcpy(batch_routed.data(), reinterpret_cast<const void*>(d_y),
                             batch_routed.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (int t = 0; t < batch_tokens; ++t) {
          for (int i = 0; i < kRoutedU * kRowInvN; ++i) {
            ASSERT_EQ(batch_routed[static_cast<std::size_t>(t * kRoutedU * kRowInvN + i)],
                      solo_routed[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)])
                << "GPU RoutedGemm row-invariance mismatch at token=" << t << " elem=" << i
                << " batch_tokens=" << batch_tokens;
          }
        }
      }
    }

    raw_ctx->reset();
  }

  const auto native = Checked((*execution)->Submission(*stream));
  const auto fence = Checked((*execution)->Record(*stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  EXPECT_EQ(Checked((*execution)->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE((*execution)->Release(fence));
  launch->reset();
  EXPECT_TRUE((*execution)->DestroyStream(*stream));
}
// D2f-2: ExLlamaV3's fused decode MoE (exl3.device.moe.coop) for the whole
// routed-experts node (ir::FusedKind::kRoutedExperts), against the
// independent CPU trellis + Hadamard decoder and an FP64 forward: Gemma 4
// 26B-A4B's geometry (W 2816, F 704 padded to 768, top-8 of 128 experts),
// mcg and mul1 at K 2/3/4 and mul1 2.5, gate/up and down at different rates,
// 1, 2, 4 and 8 tokens with experts repeated across tokens (expert runs), an
// out-of-range id, the down scale and both GLUs the kernel has. The bound is
// the routed product test's relative RMS (1.5e-3). F8b: the fused prefill
// MoE (exl3.device.moe.fused) on the same node from 9 tokens, its row tiers,
// rates and row windows (the cases' comment), to the same bound; each case
// runs twice and must repeat its output bit for bit. Then the declarations:
// not row-invariant, so a D-092 verify plan keeps the per-projection
// products, and 9 tokens take the fused prefill MoE.
TEST(ComponentRunnerExl3Gpu, Exl3FusedMoeCoopMatchesReference) {
  namespace ex = llmp::kernels::exl3;
  namespace fmt = llmp::format;
  namespace ir = llmp::ir;
  using fmt::Encoding;

  auto packed_cap = ex::QueryPackedCapacity(0);
  ASSERT_TRUE(packed_cap.has_value()) << packed_cap.error();
  auto gemv_cap = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(gemv_cap.has_value()) << gemv_cap.error();
  auto generic_source =
      ex::SelectedSource(ex::FrozenCache::k40G, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(generic_source.has_value()) << generic_source.error();

  auto declarations = kg::Implementations();
  std::vector<std::string> preferred;
  bool declared = false, declared_fused = false;
  for (auto& impl : (*generic_source)->Implementations()) {
    if (impl.name == "exl3.device.moe.coop") {
      declared = true;
      ASSERT_TRUE(impl.capability.has_value());
      EXPECT_FALSE(impl.capability->row_invariant);
      EXPECT_TRUE(impl.capability->capturable);
      EXPECT_EQ(impl.capability->shape.max_rows, static_cast<std::uint64_t>(ex::kMoeCoopMaxTokens));
    }
    if (impl.name == "exl3.device.moe.fused") {
      declared_fused = true;
      ASSERT_TRUE(impl.capability.has_value());
      EXPECT_FALSE(impl.capability->row_invariant);
      EXPECT_FALSE(impl.capability->capturable);
      EXPECT_EQ(impl.capability->shape.min_rows, 9U);
    }
    preferred.push_back(impl.name);
    declarations.push_back(std::move(impl));
  }
  ASSERT_TRUE(declared);
  ASSERT_TRUE(declared_fused);
  auto registry = llmp::execution::Registry::Create(std::move(declarations));
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;

  auto execution = llmp::providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(execution.has_value()) << execution.error().detail;
  auto stream = (*execution)->CreateStream();
  ASSERT_TRUE(stream.has_value()) << stream.error().detail;

  auto free_cuda = [](void* ptr) {
    if (ptr != nullptr) EXPECT_EQ(cudaFree(ptr), cudaSuccess);
  };
  using Allocation = std::unique_ptr<void, decltype(free_cuda)>;
  std::vector<Allocation> persistent;
  const auto allocate_in = [&](std::vector<Allocation>& owner, std::uint64_t bytes) {
    void* ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&ptr, std::max<std::uint64_t>(bytes, 256U)), cudaSuccess);
    owner.emplace_back(ptr, free_cuda);
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
  };
  const auto persistent_bytes = (*generic_source)->persistent_bytes();
  auto launch =
      (*generic_source)
          ->Launch(0, **execution, *stream,
                   {.base = allocate_in(persistent, persistent_bytes), .bytes = persistent_bytes});
  ASSERT_TRUE(launch.has_value()) << launch.error().detail;

  constexpr std::uint32_t kW = 2816, kF = 768, kE = 128, kU = 8;
  // The experts the routing picks from: few enough that tokens share
  // experts (runs) and the reference decodes only these.
  constexpr std::array<std::int32_t, 40> kPool{
      3,  17, 31, 42, 64, 77, 90, 101, 115, 126, 127, 0,  5,   9,   12,  20,  24,  28,  35,  38,
      46, 50, 53, 57, 60, 68, 71, 74,  81,  85,  94,  97, 105, 108, 111, 118, 120, 122, 124, 125};
  struct Case {
    fmt::Codebook codebook;
    std::uint8_t gu_bits;
    bool gu_half;
    std::uint8_t d_bits;
    bool d_half;
    std::uint32_t tokens;
    Encoding x;
    bool scale;
    bool invalid_id;
    ir::GluKind glu;
    bool pitched;  // expert arrays with padded per-expert pitches
    // Pool experts a token's top-8 draws from (kPool's first `pool`); 8 puts
    // every token on the same 8 experts (one run each of `tokens` rows).
    std::size_t pool = 11;
    // The heavy-expert tier's bound (slice D2f-2e): -1 the policy, 0 none.
    int heavy = -1;
    // Every token's first four experts are the pool's first four (`tokens`
    // rows each), the other four rotate over the rest: heavy and light
    // experts in one call.
    bool skew = false;
    float limit = 0.0f;
    bool biases = false;
    Encoding bias_enc = Encoding::kF16;
    std::uint32_t logical_w = kW;
    std::uint32_t logical_f = kF;
  };
  // Cases 0-4 take the decode MoE (exl3.device.moe.coop), 5-10 the fused
  // prefill MoE (exl3.device.moe.fused, slice F8b): its 16-, 32- and 64-row
  // tiers (12, 24, 40 and 72 tokens over 11 experts: about 9, 17, 29 and 52
  // rows an expert), a uniform half-integer rate, mixed rates (the runtime-
  // rate kernel), MCG and, at 264 tokens on 8 experts with the heavy tier
  // off, the row windows (256 + 8 rows an expert). 11-14 add the
  // heavy-expert tier (slice D2f-2e): four experts of 72 rows above a bound
  // of 60 beside seven of about 41 below it (MCG, and mul1 at a half rate,
  // with an invalid ID, F32 and F16 inputs), all 40 experts of 8 rows above a
  // bound of 1 (three batches of 15 with live experts, six empty), and MCG's
  // policy bound (256) at 264 rows an expert. 15-19 cover swiglu_oai + expert
  // biases (F16 and F32) + 128-padded trellis widths (2752->2816, 704->768)
  // across decode (coop + CUDA graph capture), prefill (fused), and the heavy
  // tier (GO-EXL3-SPEED).
  const std::array<Case, 22> cases{{
      {fmt::Codebook::kMcg, 3, false, 4, false, 1, Encoding::kF16, true, false,
       ir::GluKind::kGeGluTanh, false},
      {fmt::Codebook::kMcg, 2, false, 3, false, 2, Encoding::kF32, true, true, ir::GluKind::kSwiGlu,
       true},
      {fmt::Codebook::kMul1, 4, false, 2, false, 4, Encoding::kF32, false, false,
       ir::GluKind::kGeGluTanh, false},
      {fmt::Codebook::kMul1, 2, true, 3, false, 8, Encoding::kF16, true, false,
       ir::GluKind::kGeGluTanh, true},
      {fmt::Codebook::kMcg, 4, false, 4, false, 8, Encoding::kF32, true, false,
       ir::GluKind::kSwiGlu, false},
      {fmt::Codebook::kMul1, 2, false, 2, false, 12, Encoding::kF32, true, true,
       ir::GluKind::kSwiGlu, false},
      {fmt::Codebook::kMul1, 2, false, 3, false, 24, Encoding::kF16, true, false,
       ir::GluKind::kSwiGlu, true},
      {fmt::Codebook::kMul1, 2, true, 2, true, 40, Encoding::kF32, false, false,
       ir::GluKind::kGeGluTanh, false},
      {fmt::Codebook::kMul1, 4, false, 4, false, 72, Encoding::kF32, true, false,
       ir::GluKind::kSwiGlu, false},
      {fmt::Codebook::kMcg, 3, false, 4, false, 40, Encoding::kF16, true, true,
       ir::GluKind::kGeGluTanh, true},
      {fmt::Codebook::kMul1, 3, false, 3, false, 264, Encoding::kF16, true, false,
       ir::GluKind::kSwiGlu, false, 8, 0},
      {fmt::Codebook::kMcg, 4, false, 4, false, 72, Encoding::kF32, true, true,
       ir::GluKind::kSwiGlu, true, 11, 60, true},
      {fmt::Codebook::kMul1, 2, true, 3, false, 72, Encoding::kF16, true, false,
       ir::GluKind::kGeGluTanh, false, 11, 60, true},
      {fmt::Codebook::kMul1, 2, false, 2, false, 40, Encoding::kF32, true, false,
       ir::GluKind::kGeGluTanh, false, 40, 1},
      {fmt::Codebook::kMcg, 4, false, 3, false, 264, Encoding::kF16, true, false,
       ir::GluKind::kSwiGlu, false, 8},
      {fmt::Codebook::kMul1, 4, false, 4, false, 1, Encoding::kF32, false, false,
       ir::GluKind::kSwiGluOai, false, 11, -1, false, 7.0f, true, Encoding::kF16, 2752, 704},
      {fmt::Codebook::kMul1, 4, false, 4, false, 4, Encoding::kF32, false, true,
       ir::GluKind::kSwiGluOai, true, 11, -1, false, 7.0f, true, Encoding::kF16, 2752, 704},
      {fmt::Codebook::kMul1, 4, false, 4, false, 24, Encoding::kF32, false, false,
       ir::GluKind::kSwiGluOai, false, 11, 0, false, 7.0f, true, Encoding::kF16, 2752, 704},
      {fmt::Codebook::kMul1, 4, false, 4, false, 72, Encoding::kF16, false, true,
       ir::GluKind::kSwiGluOai, true, 11, 0, false, 7.0f, true, Encoding::kF32, 2752, 704},
      {fmt::Codebook::kMcg, 4, false, 4, false, 40, Encoding::kF32, false, false,
       ir::GluKind::kSwiGluOai, false, 11, 16, true, 7.0f, true, Encoding::kF16, 2752, 704},
      // W2-3: multi-sub-chunk fused MoE (1200 tokens -> 2 sub-chunks on 24 MiB L2)
      // with descending order, F16 output_scratch, and heavy tier on both mul1 and MCG.
      {fmt::Codebook::kMul1, 4, false, 4, false, 1200, Encoding::kF16, true, false,
       ir::GluKind::kSwiGlu, false, 11, 128, true},
      {fmt::Codebook::kMcg, 4, false, 4, false, 1200, Encoding::kF32, false, false,
       ir::GluKind::kSwiGlu, false, 11, 128, false},
  }};

  std::uint64_t rng = 0x243f6a8885a308d3ULL;
  const auto next_u32 = [&]() -> std::uint32_t {
    rng ^= rng >> 12U;
    rng ^= rng << 25U;
    rng ^= rng >> 27U;
    return static_cast<std::uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32U);
  };
  struct Projection {
    fmt::TensorFormat one;                                // one expert's [k, n]
    fmt::TensorFormat all;                                // [k, n, E]
    std::size_t codes = 0, suh = 0, svh = 0, marker = 0;  // one expert's bytes
    std::array<std::size_t, 4> pitch{};                   // codes, suh, svh, marker
    std::vector<std::byte> host_codes, host_suh, host_svh, host_marker;
    std::map<std::int32_t, std::vector<float>> decoded;  // [n][k] per pool expert
  };
  const auto make_projection = [&](fmt::Codebook codebook, std::uint8_t bits, bool half,
                                   std::uint32_t k, std::uint32_t n, bool pitched,
                                   std::size_t pool = 11) {
    Projection p;
    p.all = {.encoding = Encoding::kExl3Trellis,
             .params = {.k_bits = bits, .codebook = codebook, .half_bit = half},
             .layout = fmt::Layout::kExl3Tiles,
             .shape = *fmt::ShapeOf(std::array<std::uint64_t, 3>{k, n, kE})};
    p.one = p.all;
    p.one.shape = *fmt::ShapeOf(std::array<std::uint64_t, 2>{k, n});
    p.codes = ex::TrellisBytes(ex::Weights{.k = static_cast<int>(k),
                                           .n = static_cast<int>(n),
                                           .bits = bits,
                                           .codebook = codebook,
                                           .half_bit = half});
    p.suh = static_cast<std::size_t>(k) * sizeof(__half);
    p.svh = static_cast<std::size_t>(n) * sizeof(__half);
    p.marker = codebook == fmt::Codebook::k3Inst ? 0U : sizeof(std::uint32_t);
    const auto pad = [&](std::size_t bytes, std::size_t to) {
      return pitched ? (bytes + to - 1) / to * to + to / 2 : bytes;
    };
    p.pitch = {pad(p.codes, 512), pad(p.suh, 256), pad(p.svh, 256), p.marker};
    const std::array<std::size_t, 4> one{p.codes, p.suh, p.svh, p.marker};
    std::array<std::vector<std::byte>*, 4> hosts{&p.host_codes, &p.host_suh, &p.host_svh,
                                                 &p.host_marker};
    for (std::size_t part = 0; part < 4; ++part)
      hosts[part]->assign(one[part] == 0 ? 0 : p.pitch[part] * (kE - 1) + one[part], std::byte{0});
    const std::uint32_t marker = codebook == fmt::Codebook::kMcg ? 0x77c856d9U : 0x168937a9U;
    for (std::uint32_t e = 0; e < kE; ++e) {
      auto* codes = reinterpret_cast<std::uint16_t*>(p.host_codes.data() + e * p.pitch[0]);
      for (std::size_t i = 0; i < p.codes / 2; ++i)
        codes[i] = static_cast<std::uint16_t>(next_u32() & 0xFFFFU);
      auto* suh = reinterpret_cast<__half*>(p.host_suh.data() + e * p.pitch[1]);
      for (std::uint32_t i = 0; i < k; ++i)
        suh[i] = __float2half_rn((next_u32() & 1U) != 0U ? 1.0f : -1.0f);
      auto* svh = reinterpret_cast<__half*>(p.host_svh.data() + e * p.pitch[2]);
      for (std::uint32_t i = 0; i < n; ++i)
        svh[i] = __float2half_rn(
            (static_cast<float>(static_cast<int>(next_u32() % 9U) - 4) * 0.25f + 0.5f) * 0.0625f);
      if (p.marker != 0)
        std::memcpy(p.host_marker.data() + e * p.pitch[3], &marker, sizeof(marker));
    }
    for (std::size_t i = 0; i < pool; ++i) {
      const std::int32_t e = kPool[i];
      auto& out = p.decoded[e];
      out.resize(static_cast<std::size_t>(k) * n);
      const auto at = static_cast<std::size_t>(e);
      DecodeExl3ExpertRowsCpu(p.one, std::span(p.host_codes.data() + at * p.pitch[0], p.codes),
                              std::span(p.host_suh.data() + at * p.pitch[1], p.suh),
                              std::span(p.host_svh.data() + at * p.pitch[2], p.svh), out);
    }
    return p;
  };
  const auto glu = [](ir::GluKind kind, double g, double u, float limit = 0.0f) {
    if (kind == ir::GluKind::kSwiGluOai) {
      const double gc = limit != 0.0f ? std::min(g, static_cast<double>(limit)) : g;
      const double uc = limit != 0.0f
                            ? std::clamp(u, -static_cast<double>(limit), static_cast<double>(limit))
                            : u;
      return (uc + 1.0) * (gc / (1.0 + std::exp(-1.702 * gc)));
    }
    if (kind == ir::GluKind::kSwiGlu) return g / (1.0 + std::exp(-g)) * u;
    const double c = std::sqrt(2.0 / std::numbers::pi);
    return 0.5 * g * (1.0 + std::tanh(c * (g + 0.044715 * g * g * g))) * u;
  };

  // Plans `graph` with these options and returns its implementations' names.
  const auto plan_step =
      [&](co::StepGraph& step, std::uint32_t tokens, bool row_invariant,
          const std::vector<ir::TensorId>& staged) -> std::expected<pl::StepPlan, pl::PlanFailure> {
    pl::Policy policy;
    policy.vector_rows = 16;
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.slot = 0, .rows = tokens, .past = 0, .read_cells = 256, .outputs = tokens}}};
    pl::PlanOptions plan_opts;
    plan_opts.staged = staged;
    plan_opts.written = &kg::WrittenBytes;
    plan_opts.within = &kg::WithinRoot;
    plan_opts.shape = &shape;
    plan_opts.row_invariant = row_invariant;
    return pl::Plan(step.graph.Clone(), *registry,
                    {.device_class = "sm_121",
                     .arch = static_cast<std::uint32_t>(packed_cap->arch),
                     .tuned = (*generic_source)->Tuning(packed_cap->arch),
                     .preferred = preferred},
                    policy, plan_opts);
  };
  struct Built {
    std::optional<co::StepGraph> step;
    std::array<ir::TensorId, 3> weights{};
    ir::TensorId x{}, ids{}, routing{}, scale{}, g_bias{}, u_bias{}, d_bias{}, y{}, logits{};
  };
  const auto build = [&](const std::array<const Projection*, 3>& projections, Encoding x_enc,
                         std::uint32_t tokens, bool with_scale, ir::GluKind kind, bool pitched,
                         bool route, float limit = 0.0f, bool with_biases = false,
                         Encoding bias_enc = Encoding::kF16, std::uint32_t logical_w = 0,
                         std::uint32_t logical_f = 0) {
    Built built;
    ir::Builder b;
    std::array<ir::WeightRef, 3> refs{};
    for (std::uint16_t j = 0; j < 3; ++j) {
      refs[j] = {.stage = 0, .component = 0, .role = j, .layer = 0, .expert_array = pitched};
      built.weights[j] = b.Weight(projections[j]->all, refs[j], std::format("w{}", j));
    }
    const std::uint32_t width =
        logical_w > 0 ? logical_w : static_cast<std::uint32_t>(projections[0]->all.shape.ne[0]);
    const std::uint32_t hidden =
        logical_f > 0 ? logical_f : static_cast<std::uint32_t>(projections[0]->all.shape.ne[1]);
    built.x =
        b.Input(ir::Dense(x_enc, *fmt::ShapeOf(std::array<std::uint64_t, 2>{width, tokens})), "x");
    if (route) {
      // GGML's fused top-k route writes its ids at a pitch of `experts`
      // (a pitched selected output), which the lowering hands the fused node.
      built.logits = b.Input(
          ir::Dense(Encoding::kF32, *fmt::ShapeOf(std::array<std::uint64_t, 2>{kE, tokens})),
          "logits");
      const auto routed =
          b.Route(built.logits, {}, {}, {}, {.normalize = true, .experts = kE, .used = kU});
      built.ids = routed[0];
      built.routing = routed[1];
    } else {
      built.ids = b.Input(
          ir::Dense(Encoding::kI32, *fmt::ShapeOf(std::array<std::uint64_t, 2>{kU, tokens})),
          "ids");
      built.routing = b.Input(
          ir::Dense(Encoding::kF32, *fmt::ShapeOf(std::array<std::uint64_t, 2>{kU, tokens})), "rw");
    }
    std::vector<ir::TensorId> sources{built.weights[0], built.weights[1], built.weights[2],
                                      built.x,          built.ids,        built.routing};
    if (with_scale) {
      built.scale = b.Input(
          ir::Dense(Encoding::kF32, *fmt::ShapeOf(std::array<std::uint64_t, 1>{kE})), "scale");
      sources.push_back(built.scale);
    } else if (with_biases) {
      sources.push_back(ir::TensorId{});
    }
    if (with_biases) {
      built.g_bias = b.Input(
          ir::Dense(bias_enc, *fmt::ShapeOf(std::array<std::uint64_t, 2>{hidden, kE})), "gb");
      built.u_bias = b.Input(
          ir::Dense(bias_enc, *fmt::ShapeOf(std::array<std::uint64_t, 2>{hidden, kE})), "ub");
      built.d_bias = b.Input(
          ir::Dense(bias_enc, *fmt::ShapeOf(std::array<std::uint64_t, 2>{width, kE})), "db");
      sources.push_back(built.g_bias);
      sources.push_back(built.u_bias);
      sources.push_back(built.d_bias);
    }
    const ir::MoeExpertsParams params{.glu = {.kind = kind, .limit = limit}, .hidden = hidden};
    built.y = b.Fused(ir::FusedKind::kRoutedExperts, sources, params).ids[0];
    b.Output(built.y);
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph.has_value()) << graph.error().detail;
    built.step.emplace(co::StepGraph{std::move(*graph), {}, {}, {}});
    for (std::size_t j = 0; j < 3; ++j) {
      const auto name = std::format("w{}", j);
      std::vector<std::pair<std::string, fmt::PartRole>> parts{
          {name + ".trellis", fmt::PartRole::kCodes},
          {name + ".suh", fmt::PartRole::kInputSigns},
          {name + ".svh", fmt::PartRole::kOutputSigns}};
      if (projections[j]->marker != 0U)
        parts.emplace_back(
            name + (projections[j]->all.params.codebook == fmt::Codebook::kMcg ? ".mcg" : ".mul1"),
            fmt::PartRole::kCodebookMarker);
      built.step->weights.push_back({.tensor = built.weights[j], .ref = refs[j], .parts = parts});
    }
    for (const auto input : {built.x, built.ids, built.routing, built.scale, built.g_bias,
                             built.u_bias, built.d_bias, built.logits})
      if (input.valid() && (!route || (input != built.ids && input != built.routing)))
        built.step->inputs.push_back({.tensor = input, .kind = co::InputKind::kTokens});
    built.step->logits = built.y;
    return built;
  };
  const auto staged_of = [](const Built& built) {
    std::vector<ir::TensorId> staged{built.x};
    if (built.logits.valid()) {
      staged.push_back(built.logits);
    } else {
      staged.push_back(built.ids);
      staged.push_back(built.routing);
    }
    if (built.scale.valid()) staged.push_back(built.scale);
    if (built.g_bias.valid()) staged.push_back(built.g_bias);
    if (built.u_bias.valid()) staged.push_back(built.u_bias);
    if (built.d_bias.valid()) staged.push_back(built.d_bias);
    return staged;
  };

  for (std::size_t case_idx = 0; case_idx < cases.size(); ++case_idx) {
    const auto& cfg = cases[case_idx];
    const bool expect_coop =
        cfg.tokens <= ex::kMoeCoopMaxTokens && (cfg.tokens * kU) <= ex::kMoeCoopMaxSlots;
    // The fused prefill MoE requires F16 MMA (AcceptsMoeFused).
    if (!expect_coop &&
        (llmp::execution::FeaturesForArch(packed_cap->arch) & llmp::execution::kF16Mma) == 0U) {
      std::printf("[ NOTE     ] fused MoE case %zu: sm_%u offers no fused prefill MoE\n", case_idx,
                  packed_cap->arch);
      continue;
    }
    SCOPED_TRACE(std::format("case={} cb={} gu={}{} d={}{} T={} x={} scale={}", case_idx,
                             static_cast<int>(cfg.codebook), cfg.gu_bits, cfg.gu_half ? ".5" : "",
                             cfg.d_bits, cfg.d_half ? ".5" : "", cfg.tokens,
                             cfg.x == Encoding::kF32 ? "f32" : "f16", cfg.scale));
    std::vector<Allocation> owned;
    const auto allocate = [&](std::uint64_t bytes) { return allocate_in(owned, bytes); };
    const std::array<Projection, 3> projections{
        make_projection(cfg.codebook, cfg.gu_bits, cfg.gu_half, kW, kF, cfg.pitched, cfg.pool),
        make_projection(cfg.codebook, cfg.gu_bits, cfg.gu_half, kW, kF, cfg.pitched, cfg.pool),
        make_projection(cfg.codebook, cfg.d_bits, cfg.d_half, kF, kW, cfg.pitched, cfg.pool)};
    const std::uint32_t lw = cfg.logical_w, lf = cfg.logical_f;
    const std::size_t slots = static_cast<std::size_t>(kU) * cfg.tokens;
    std::vector<__half> x_f16(static_cast<std::size_t>(lw) * cfg.tokens);
    std::vector<float> x_f32(x_f16.size());
    for (std::size_t i = 0; i < x_f16.size(); ++i) {
      x_f16[i] =
          __float2half_rn(static_cast<float>(static_cast<int>(next_u32() % 21U) - 10) * 0.03125f);
      x_f32[i] = __half2float(x_f16[i]);
    }
    std::vector<std::int32_t> ids(slots);
    std::vector<float> routing(slots);
    for (std::uint32_t t = 0; t < cfg.tokens; ++t) {
      // Eight distinct pool experts a token, a rotating window: every token
      // shares experts with its neighbours.
      for (std::uint32_t u = 0; u < kU; ++u) {
        ids[t * kU + u] = !cfg.skew ? kPool[(t * 3U + u) % cfg.pool]
                          : u < 4   ? kPool[u]
                                    : kPool[4U + ((t * 3U + u) % (cfg.pool - 4U))];
        routing[t * kU + u] = 0.05f + static_cast<float>(next_u32() % 64U) / 256.0f;
      }
    }
    if (cfg.invalid_id) ids[1 * kU + 3] = -1;
    std::vector<float> scale(kE);
    for (auto& s : scale) s = 0.5f + static_cast<float>(next_u32() % 64U) / 64.0f;
    std::vector<float> gb_f32(cfg.biases ? static_cast<std::size_t>(lf) * kE : 0U);
    std::vector<float> ub_f32(cfg.biases ? static_cast<std::size_t>(lf) * kE : 0U);
    std::vector<float> db_f32(cfg.biases ? static_cast<std::size_t>(lw) * kE : 0U);
    std::vector<__half> gb_f16(gb_f32.size()), ub_f16(ub_f32.size()), db_f16(db_f32.size());
    const auto fill_bias = [&](std::vector<float>& f32, std::vector<__half>& f16) {
      for (std::size_t i = 0; i < f32.size(); ++i) {
        const float v = static_cast<float>(static_cast<int>(next_u32() % 25U) - 12) * 0.0625f;
        f16[i] = __float2half_rn(v);
        f32[i] = cfg.bias_enc == Encoding::kF16 ? __half2float(f16[i]) : v;
      }
    };
    fill_bias(gb_f32, gb_f16);
    fill_bias(ub_f32, ub_f16);
    fill_bias(db_f32, db_f16);

    std::vector<double> expected(static_cast<std::size_t>(lw) * cfg.tokens, 0.0);
    std::vector<double> act(lf);
    // The FP64 reference of every token, or past 72 tokens of the first 8,
    // every 16th and the last 16 (each expert's second window).
    const auto checked = [&](std::uint32_t t) {
      return cfg.tokens <= 72 || t < 8 || t % 16 == 0 || t + 16 >= cfg.tokens;
    };
    for (std::uint32_t t = 0; t < cfg.tokens; ++t) {
      if (!checked(t)) continue;
      const float* xr = x_f32.data() + static_cast<std::size_t>(t) * lw;
      for (std::uint32_t u = 0; u < kU; ++u) {
        const std::int32_t e = ids[t * kU + u];
        if (e < 0) continue;
        const double weight = static_cast<double>(routing[t * kU + u]) *
                              (cfg.scale ? scale[static_cast<std::size_t>(e)] : 1.0);
        const auto& g = projections[0].decoded.at(e);
        const auto& up = projections[1].decoded.at(e);
        const auto& d = projections[2].decoded.at(e);
        for (std::uint32_t j = 0; j < lf; ++j) {
          double sg = 0.0, su = 0.0;
          for (std::uint32_t i = 0; i < lw; ++i) {
            sg += static_cast<double>(g[static_cast<std::size_t>(j) * kW + i]) * xr[i];
            su += static_cast<double>(up[static_cast<std::size_t>(j) * kW + i]) * xr[i];
          }
          if (cfg.biases) {
            sg += static_cast<double>(gb_f32[static_cast<std::size_t>(e) * lf + j]);
            su += static_cast<double>(ub_f32[static_cast<std::size_t>(e) * lf + j]);
          }
          act[j] = glu(cfg.glu, sg, su, cfg.limit);
        }
        for (std::uint32_t c = 0; c < lw; ++c) {
          double s = 0.0;
          for (std::uint32_t j = 0; j < lf; ++j)
            s += static_cast<double>(d[static_cast<std::size_t>(c) * kF + j]) * act[j];
          if (cfg.biases) s += static_cast<double>(db_f32[static_cast<std::size_t>(e) * lw + c]);
          expected[static_cast<std::size_t>(t) * lw + c] += weight * s;
        }
      }
    }

    // The heavy-expert bound the fused prefill MoE's call takes when lowered.
    ex::SetHeavyExpertRowsOverride(cfg.heavy);
    struct ResetHeavy {
      ~ResetHeavy() { llmp::kernels::exl3::SetHeavyExpertRowsOverride(-1); }
    } reset_heavy;
    auto built =
        build({&projections[0], &projections[1], &projections[2]}, cfg.x, cfg.tokens, cfg.scale,
              cfg.glu, cfg.pitched, false, cfg.limit, cfg.biases, cfg.bias_enc, lw, lf);
    auto plan = plan_step(*built.step, cfg.tokens, false, staged_of(built));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;

    std::array<std::array<std::uint64_t, 4>, 3> device{};
    for (std::size_t j = 0; j < 3; ++j) {
      const auto& p = projections[j];
      const std::array<const std::vector<std::byte>*, 4> hosts{&p.host_codes, &p.host_suh,
                                                               &p.host_svh, &p.host_marker};
      for (std::size_t part = 0; part < 4; ++part) {
        if (hosts[part]->empty()) continue;
        device[j][part] = allocate(hosts[part]->size());
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(device[j][part]), hosts[part]->data(),
                             hosts[part]->size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
    }
    const auto part_index = [](fmt::PartRole role) -> std::size_t {
      switch (role) {
        case fmt::PartRole::kCodes:
          return 0;
        case fmt::PartRole::kInputSigns:
          return 1;
        case fmt::PartRole::kOutputSigns:
          return 2;
        default:
          return 3;
      }
    };
    kn::Addresses addresses;
    addresses.weight = [&](const ir::WeightRef& ref, fmt::PartRole role) -> std::uint64_t {
      return ref.role < 3 ? device[ref.role][part_index(role)] : 0;
    };
    if (cfg.pitched) {
      addresses.expert_part = [&](std::uint32_t,
                                  std::string_view name) -> std::optional<kn::ExpertPartBinding> {
        constexpr std::array<std::pair<std::string_view, fmt::PartRole>, 5> kSuffixes{{
            {".trellis", fmt::PartRole::kCodes},
            {".suh", fmt::PartRole::kInputSigns},
            {".svh", fmt::PartRole::kOutputSigns},
            {".mcg", fmt::PartRole::kCodebookMarker},
            {".mul1", fmt::PartRole::kCodebookMarker},
        }};
        if (name.size() < 3 || name[0] != 'w' || name[1] < '0' || name[1] > '2') return {};
        const auto j = static_cast<std::size_t>(name[1] - '0');
        for (const auto& [suffix, role] : kSuffixes) {
          if (name.substr(2) != suffix) continue;
          const auto part = part_index(role);
          const std::array<const std::vector<std::byte>*, 4> hosts{
              &projections[j].host_codes, &projections[j].host_suh, &projections[j].host_svh,
              &projections[j].host_marker};
          return kn::ExpertPartBinding{.address = device[j][part],
                                       .bytes = hosts[part]->size(),
                                       .pitch = projections[j].pitch[part],
                                       .format = projections[j].one,
                                       .role = role};
        }
        return {};
      };
    }
    kg::DeviceChoices choices;
    choices.mul_mat = [](const ggml_tensor*) -> std::expected<kg::MulMatPath, kg::KernelFailure> {
      return kg::MulMatPath::kCublas;
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {
            {.slot = 0, .rows = cfg.tokens, .past = 0, .read_cells = 256, .outputs = cfg.tokens}}};
    const kn::LowerInput lower_in{*plan, *built.step, shape, addresses, 256};
    auto lowered =
        kg::LowerStep(lower_in, *registry, choices, {.selected_source = generic_source->get()});
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_EQ(lowered->selected.size(), 1U);
    EXPECT_EQ(lowered->selected[0].implementation->name,
              expect_coop ? "exl3.device.moe.coop" : "exl3.device.moe.fused");
    if (!expect_coop) {
      // The heavy tier engaged exactly where its bound says: lowering drops it
      // silently when a condition fails, which would leave the fused kernel
      // answering for every expert and these cases passing without the tier.
      // A fused-only single-chunk call queues 7 launches (lazy zero + prepare +
      // 4 PromptMoE kernels + gather); the heavy tier adds its plan, gather and
      // 9 a batch.
      const int bound =
          cfg.heavy >= 0 ? cfg.heavy : ex::HeavyExpertRowsForShape(cfg.codebook, kW, kF, 0);
      const bool expect_heavy = bound > 0 && cfg.tokens > static_cast<std::uint32_t>(bound);
      const auto launches = lowered->selected[0].call->launches();
      if (expect_heavy)
        EXPECT_GE(launches, 7U + 1U + 9U) << "the heavy-expert tier did not engage";
      else
        EXPECT_EQ(launches, 7U) << "the heavy-expert tier engaged beyond its bound";
    }

    const std::size_t x_bytes =
        x_f16.size() * (cfg.x == Encoding::kF32 ? sizeof(float) : sizeof(__half));
    const auto d_x = allocate(x_bytes);
    const auto d_ids = allocate(slots * sizeof(std::int32_t));
    const auto d_rw = allocate(slots * sizeof(float));
    const auto d_scale = allocate(kE * sizeof(float));
    const std::size_t b_elem = cfg.bias_enc == Encoding::kF32 ? sizeof(float) : sizeof(__half);
    const auto d_gb = cfg.biases ? allocate(gb_f32.size() * b_elem) : 0U;
    const auto d_ub = cfg.biases ? allocate(ub_f32.size() * b_elem) : 0U;
    const auto d_db = cfg.biases ? allocate(db_f32.size() * b_elem) : 0U;
    const auto d_y = allocate(expected.size() * sizeof(float));
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_x),
                         cfg.x == Encoding::kF32 ? static_cast<const void*>(x_f32.data())
                                                 : static_cast<const void*>(x_f16.data()),
                         x_bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(reinterpret_cast<void*>(d_ids), ids.data(), slots * 4U, cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_rw), routing.data(), slots * 4U,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(reinterpret_cast<void*>(d_scale), scale.data(), kE * 4U, cudaMemcpyHostToDevice),
        cudaSuccess);
    if (cfg.biases) {
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_gb),
                           cfg.bias_enc == Encoding::kF32 ? static_cast<const void*>(gb_f32.data())
                                                          : static_cast<const void*>(gb_f16.data()),
                           gb_f32.size() * b_elem, cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_ub),
                           cfg.bias_enc == Encoding::kF32 ? static_cast<const void*>(ub_f32.data())
                                                          : static_cast<const void*>(ub_f16.data()),
                           ub_f32.size() * b_elem, cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_db),
                           cfg.bias_enc == Encoding::kF32 ? static_cast<const void*>(db_f32.data())
                                                          : static_cast<const void*>(db_f16.data()),
                           db_f32.size() * b_elem, cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(d_y), 0x7F, expected.size() * sizeof(float)),
              cudaSuccess);
    lowered->selected[0].tensor->data = reinterpret_cast<void*>(d_y);
    for (const auto& leaf : lowered->leaves) {
      if (leaf.part.has_value()) {
        for (std::size_t j = 0; j < 3; ++j)
          if (leaf.primitive == built.weights[j])
            leaf.tensor->data = reinterpret_cast<void*>(device[j][part_index(*leaf.part)]);
      } else if (leaf.primitive == built.x) {
        leaf.tensor->data = reinterpret_cast<void*>(d_x);
      } else if (leaf.primitive == built.ids) {
        leaf.tensor->data = reinterpret_cast<void*>(d_ids);
      } else if (leaf.primitive == built.routing) {
        leaf.tensor->data = reinterpret_cast<void*>(d_rw);
      } else if (leaf.primitive == built.scale) {
        leaf.tensor->data = reinterpret_cast<void*>(d_scale);
      } else if (leaf.primitive == built.g_bias) {
        leaf.tensor->data = reinterpret_cast<void*>(d_gb);
      } else if (leaf.primitive == built.u_bias) {
        leaf.tensor->data = reinterpret_cast<void*>(d_ub);
      } else if (leaf.primitive == built.d_bias) {
        leaf.tensor->data = reinterpret_cast<void*>(d_db);
      }
    }
    const auto scratch_bytes = lowered->selected[0].call->scratch_bytes();
    const auto d_scratch = allocate(scratch_bytes);
    // Garbage counters: the call zeroes its own.
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(d_scratch), 0x5A, scratch_bytes), cudaSuccess);
    auto bound = lowered->selected[0].call->Bind(*lowered->selected[0].implementation, **launch,
                                                 {.base = d_scratch, .bytes = scratch_bytes});
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto native_stream = (*execution)->Submission(*stream);
    ASSERT_TRUE(native_stream.has_value()) << native_stream.error().detail;
    // Twice: the second run starts from the counters (and the fused
    // prefill MoE's scheduler state) the first left, and repeats its output
    // bit for bit.
    std::vector<float> first(expected.size());
    for (int run = 0; run < 2; ++run) {
      auto ran = (*bound)->Run(*native_stream);
      ASSERT_TRUE(ran.has_value()) << ran.error().detail;
      if (run == 0) {
        ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native_stream->handle)),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(first.data(), reinterpret_cast<const void*>(d_y), first.size() * 4U,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
    }
    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native_stream->handle)), cudaSuccess);
    std::vector<float> got(expected.size());
    ASSERT_EQ(cudaMemcpy(got.data(), reinterpret_cast<const void*>(d_y), got.size() * 4U,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    double diff_sq = 0.0, ref_sq = 0.0;
    bool finite = true;
    const bool is_capturable = lowered->selected[0].call->capturable(**launch);
    if (expect_coop || !is_capturable) {
      EXPECT_EQ(std::memcmp(first.data(), got.data(), got.size() * 4U), 0)
          << "a second run changed the output";
    } else {
      double repeat_diff_sq = 0.0, repeat_ref_sq = 0.0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        const double d = static_cast<double>(first[i]) - static_cast<double>(got[i]);
        repeat_diff_sq += d * d;
        repeat_ref_sq += static_cast<double>(first[i]) * static_cast<double>(first[i]);
      }
      EXPECT_LT(std::sqrt(repeat_diff_sq / std::max(repeat_ref_sq, 1e-30)), 1e-4);
    }
    // D2f-2c / W3-C: decode MoE (coop) and pure-PromptMoE (heavy_rows == 0)
    // are both capturable once the first run zeroed the lock area; capture and
    // replay twice over a poisoned output and scratch.
    if (expect_coop || is_capturable) {
      ASSERT_TRUE(is_capturable);
      const auto cuda_stream = static_cast<cudaStream_t>(native_stream->handle);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
      auto captured = (*bound)->Run(*native_stream);
      ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
      ASSERT_TRUE(captured.has_value()) << captured.error().detail;
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      for (int replay = 0; replay < 2; ++replay) {
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(d_y), 0x7F,
                                  expected.size() * sizeof(float), cuda_stream),
                  cudaSuccess);
        ASSERT_EQ(
            cudaMemsetAsync(reinterpret_cast<void*>(d_scratch), 0x5A, scratch_bytes, cuda_stream),
            cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, cuda_stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        std::vector<float> replayed(expected.size());
        ASSERT_EQ(cudaMemcpy(replayed.data(), reinterpret_cast<const void*>(d_y),
                             replayed.size() * 4U, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        if (expect_coop) {
          EXPECT_EQ(std::memcmp(first.data(), replayed.data(), replayed.size() * 4U), 0)
              << "a replay of the captured fused MoE changed the output";
        } else {
          double rep_diff_sq = 0.0, rep_ref_sq = 0.0;
          for (std::size_t i = 0; i < replayed.size(); ++i) {
            ASSERT_TRUE(std::isfinite(replayed[i]));
            const double d = static_cast<double>(first[i]) - static_cast<double>(replayed[i]);
            rep_diff_sq += d * d;
            rep_ref_sq += static_cast<double>(first[i]) * static_cast<double>(first[i]);
          }
          EXPECT_LT(std::sqrt(rep_diff_sq / std::max(rep_ref_sq, 1e-30)), 1e-4);
        }
      }
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
      finite = finite && std::isfinite(got[i]);
      if (!checked(static_cast<std::uint32_t>(i / lw))) continue;
      const double d = static_cast<double>(got[i]) - expected[i];
      diff_sq += d * d;
      ref_sq += expected[i] * expected[i];
    }
    const double rel_rms = std::sqrt(diff_sq / std::max(ref_sq, 1e-30));
    std::printf("[ RESULT   ] fused MoE case %zu rel_rms %.3e ref_rms %.3e\n", case_idx, rel_rms,
                std::sqrt(ref_sq / static_cast<double>(got.size())));
    EXPECT_TRUE(finite);
    EXPECT_GT(ref_sq, 0.0);
    EXPECT_LT(rel_rms, 1.5e-3);
  }

  // Not row-invariant: a D-092 verify plan keeps the per-projection products;
  // past kMoeCoopMaxTokens (32, bounded by 256 slots) the fused prefill MoE takes the node.
  {
    const auto small_gu = make_projection(fmt::Codebook::kMcg, 4, false, 256, 256, false);
    const auto small_d = make_projection(fmt::Codebook::kMcg, 4, false, 256, 256, false);
    const bool has_f16_mma =
        (llmp::execution::FeaturesForArch(packed_cap->arch) & llmp::execution::kF16Mma) != 0U;
    for (const auto& [tokens, row_invariant] :
         {std::pair{2U, true}, std::pair{9U, false}, std::pair{32U, false}, std::pair{33U, false},
          std::pair{2U, false}}) {
      SCOPED_TRACE(std::format("tokens={} row_invariant={}", tokens, row_invariant));
      auto built = build({&small_gu, &small_gu, &small_d}, Encoding::kF16, tokens, true,
                         ir::GluKind::kSwiGlu, false, false);
      auto plan = plan_step(*built.step, tokens, row_invariant, staged_of(built));
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      bool coop = false, fused = false;
      for (const auto& selected : plan->steps) {
        coop = coop || registry->at(selected.implementation).name == "exl3.device.moe.coop";
        fused = fused || registry->at(selected.implementation).name == "exl3.device.moe.fused";
      }
      const bool expect_coop_plan = tokens <= ex::kMoeCoopMaxTokens &&
                                    (tokens * kU) <= ex::kMoeCoopMaxSlots && !row_invariant;
      const bool expect_fused_plan = !expect_coop_plan && !row_invariant && has_f16_mma;
      EXPECT_EQ(coop, expect_coop_plan);
      EXPECT_EQ(fused, expect_fused_plan);
    }
    // Fed by GGML's pitched top-k route at 2 tokens, the node lowers onto
    // the route's pitched ids.
    auto built = build({&small_gu, &small_gu, &small_d}, Encoding::kF16, 2, true,
                       ir::GluKind::kSwiGlu, false, true);
    auto plan = plan_step(*built.step, 2, false, staged_of(built));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    kn::Addresses addresses;
    addresses.weight = [](const ir::WeightRef&, fmt::PartRole) -> std::uint64_t {
      return 1ULL << 32U;
    };
    kg::DeviceChoices choices;
    choices.mul_mat = [](const ggml_tensor*) -> std::expected<kg::MulMatPath, kg::KernelFailure> {
      return kg::MulMatPath::kCublas;
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.slot = 0, .rows = 2, .past = 0, .read_cells = 256, .outputs = 2}}};
    const kn::LowerInput lower_in{*plan, *built.step, shape, addresses, 256};
    auto lowered =
        kg::LowerStep(lower_in, *registry, choices, {.selected_source = generic_source->get()});
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    bool coop = false;
    for (const auto& selected : lowered->selected)
      coop = coop || selected.implementation->name == "exl3.device.moe.coop";
    EXPECT_TRUE(coop);
  }
}

// Generic padded-width EXL3 product execution (GO-EXL3): logical [192, 192]
// linear backed by a 128-aligned [256, 256] EXL3 mul1 4-bit trellis, run via
// components::defs::Linear (Op::kPad -> Op::kMatMul -> View -> Cont) at decode
// (1 row) and prefill (16 rows). Verifies exact logical output width 192,
// agreement with the CPU reference over the [0..192) submatrix, and zero
// leakage from non-zero padded suh/svh/weight entries.
TEST(ComponentRunnerExl3Gpu, Exl3PaddedWidthLinearMatchesReference) {
  namespace ex = llmp::kernels::exl3;
  namespace fmt = llmp::format;
  namespace ir = llmp::ir;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    GTEST_SKIP() << "no CUDA device";
  }
  const int device = 0;
  ASSERT_EQ(cudaSetDevice(device), cudaSuccess);
  auto packed_cap = ex::QueryPackedCapacity(device);
  ASSERT_TRUE(packed_cap.has_value()) << packed_cap.error();
  auto gemv_cap = ex::QueryGemvCapacity(device);
  ASSERT_TRUE(gemv_cap.has_value()) << gemv_cap.error();
  auto generic_source =
      ex::SelectedSource(ex::FrozenCache::k45O, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(generic_source.has_value()) << generic_source.error();

  auto declarations = kg::Implementations();
  for (auto& impl : (*generic_source)->Implementations()) {
    declarations.push_back(std::move(impl));
  }
  auto registry = llmp::execution::Registry::Create(std::move(declarations));
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;
  auto execution = llmp::providers::cuda::OpenDeviceExecution(device);
  ASSERT_TRUE(execution.has_value()) << execution.error().detail;
  auto stream = (*execution)->CreateStream();
  ASSERT_TRUE(stream.has_value()) << stream.error().detail;

  std::vector<void*> device_allocs;
  const auto cleanup = [&]() {
    for (void* p : device_allocs) cudaFree(p);
  };
  const auto alloc_dev = [&](std::size_t bytes) -> std::uint64_t {
    void* p = nullptr;
    const std::size_t n = std::max<std::size_t>(bytes, 256);
    EXPECT_EQ(cudaMalloc(&p, n), cudaSuccess);
    device_allocs.push_back(p);
    return reinterpret_cast<std::uint64_t>(p);
  };

  constexpr std::size_t kGgmlWorkspace = 64ULL << 20U;
  auto ggml_launch = kg::LaunchContext::Create(
      device, **execution, *stream,
      {.base = alloc_dev(kGgmlWorkspace), .size = llmp::base::Bytes{kGgmlWorkspace}});
  ASSERT_TRUE(ggml_launch.has_value()) << ggml_launch.error().detail;

  constexpr std::uint64_t kLogicalK = 192;
  constexpr std::uint64_t kLogicalN = 192;
  constexpr std::uint64_t kPadK = 256;
  constexpr std::uint64_t kPadN = 256;

  const fmt::TensorFormat w_fmt{
      .encoding = fmt::Encoding::kExl3Trellis,
      .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1, .tensor_scale = false},
      .layout = fmt::Layout::kExl3Tiles,
      .shape = *fmt::ShapeOf(std::array<std::uint64_t, 2>{kPadK, kPadN})};
  const auto parts = fmt::PartsOf(w_fmt);
  ASSERT_TRUE(parts.has_value());
  const std::size_t codes_bytes =
      static_cast<std::size_t>(parts->Find(fmt::PartRole::kCodes)->bytes);
  const std::size_t suh_bytes =
      static_cast<std::size_t>(parts->Find(fmt::PartRole::kInputSigns)->bytes);
  const std::size_t svh_bytes =
      static_cast<std::size_t>(parts->Find(fmt::PartRole::kOutputSigns)->bytes);
  const std::size_t marker_bytes =
      static_cast<std::size_t>(parts->Find(fmt::PartRole::kCodebookMarker)->bytes);

  std::vector<std::byte> host_codes(codes_bytes);
  std::vector<std::byte> host_suh(suh_bytes);
  std::vector<std::byte> host_svh(svh_bytes);
  std::vector<std::byte> host_marker(marker_bytes, std::byte{0});
  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  const auto next_u32 = [&]() -> std::uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(rng >> 32U);
  };
  for (std::size_t i = 0; i < codes_bytes; ++i) {
    host_codes[i] = static_cast<std::byte>(next_u32() & 0xFFU);
  }
  const auto fill_signs = [&](std::vector<std::byte>& dst, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      const float v = (next_u32() & 1U) != 0U ? 0.125F : -0.125F;
      const __half h = __float2half(v);
      std::memcpy(dst.data() + i * sizeof(__half), &h, sizeof(__half));
    }
  };
  // Fill all 256 entries of suh and svh (including padded [192..255]) with
  // non-zero values to prove padding never leaks into the logical 192 output.
  fill_signs(host_suh, kPadK);
  fill_signs(host_svh, kPadN);

  std::vector<float> decoded_w(static_cast<std::size_t>(kPadK * kPadN));
  DecodeExl3ExpertRowsCpu(w_fmt, host_codes, host_suh, host_svh, decoded_w);

  const auto d_codes = alloc_dev(codes_bytes);
  const auto d_suh = alloc_dev(suh_bytes);
  const auto d_svh = alloc_dev(svh_bytes);
  const auto d_marker = alloc_dev(marker_bytes);
  const auto d_persistent = alloc_dev((*generic_source)->persistent_bytes());
  ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_codes), host_codes.data(), codes_bytes,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_suh), host_suh.data(), suh_bytes,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_svh), host_svh.data(), svh_bytes,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(d_marker), host_marker.data(), marker_bytes,
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  auto exl3_launch =
      (*generic_source)
          ->Launch(device, **execution, *stream,
                   {.base = d_persistent, .bytes = (*generic_source)->persistent_bytes()});
  ASSERT_TRUE(exl3_launch.has_value()) << exl3_launch.error().detail;

  for (const std::uint32_t rows : {1U, 16U}) {
    SCOPED_TRACE(std::format("rows={}", rows));
    std::vector<float> host_x(static_cast<std::size_t>(kLogicalK) * rows);
    for (float& v : host_x) {
      v = (static_cast<float>(next_u32() & 0xFFFFU) / 32768.0F) - 1.0F;
    }
    // Reference: exact product over logical [0..192) input and [0..192) output.
    std::vector<float> expected_y(static_cast<std::size_t>(kLogicalN) * rows, 0.0F);
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint64_t j = 0; j < kLogicalN; ++j) {
        double sum = 0.0;
        for (std::uint64_t i = 0; i < kLogicalK; ++i) {
          sum += static_cast<double>(host_x[r * kLogicalK + i]) *
                 static_cast<double>(decoded_w[j * kPadK + i]);
        }
        expected_y[r * kLogicalN + j] = static_cast<float>(sum);
      }
    }

    ir::Builder b;
    const ir::WeightRef w_ref{.stage = 0, .component = 0, .role = 0, .layer = 0};
    const auto w_id = b.Weight(w_fmt, w_ref, "w");
    const auto x_id =
        b.Input(ir::Dense(fmt::Encoding::kF32,
                          *fmt::ShapeOf(std::array<std::uint64_t, 2>{kLogicalK, rows})),
                "x");
    const auto y_id = co::defs::Linear(b, w_id, x_id, kLogicalN);
    ASSERT_EQ(b.tensor(y_id).ne(0), kLogicalN);
    ASSERT_EQ(b.tensor(y_id).ne(1), rows);
    b.Output(y_id);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    co::StepGraph step{std::move(*graph), {}, {}, {}};
    step.weights.push_back({.tensor = w_id,
                            .ref = w_ref,
                            .parts = {{"w.trellis", fmt::PartRole::kCodes},
                                      {"w.suh", fmt::PartRole::kInputSigns},
                                      {"w.svh", fmt::PartRole::kOutputSigns},
                                      {"w.mul1", fmt::PartRole::kCodebookMarker}}});
    step.inputs.push_back({.tensor = x_id, .kind = co::InputKind::kTokens});
    step.logits = y_id;

    pl::Policy policy;
    policy.vector_rows = 16;
    const pl::StepShape shape{
        .phase = rows == 1U ? pl::Phase::kDecode : pl::Phase::kPrefill,
        .segments = {{.slot = 0, .rows = rows, .past = 0, .read_cells = 256, .outputs = rows}}};
    pl::PlanOptions plan_opts;
    plan_opts.staged = std::vector<ir::TensorId>{x_id};
    plan_opts.written = &kg::WrittenBytes;
    plan_opts.within = &kg::WithinRoot;
    plan_opts.shape = &shape;
    auto plan = pl::Plan(step.graph.Clone(), *registry,
                         {.device_class = "sm_121",
                          .arch = static_cast<std::uint32_t>(packed_cap->arch),
                          .tuned = (*generic_source)->Tuning(packed_cap->arch),
                          .preferred = {}},
                         policy, plan_opts);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;

    kn::Addresses addresses;
    addresses.weight = [&](const ir::WeightRef&, fmt::PartRole role) -> std::uint64_t {
      switch (role) {
        case fmt::PartRole::kCodes:
          return d_codes;
        case fmt::PartRole::kInputSigns:
          return d_suh;
        case fmt::PartRole::kOutputSigns:
          return d_svh;
        case fmt::PartRole::kCodebookMarker:
          return d_marker;
        default:
          return 0;
      }
    };
    addresses.weight_alignment = [](const ir::WeightRef&, fmt::PartRole) { return 256ULL; };
    addresses.activation_alignment = 256;
    const auto choices = kg::DeviceChoicesOf(**ggml_launch);
    const kg::LowerOptions lower_opts{.selected_source = generic_source->get()};
    auto measured =
        kg::LowerStep({*plan, step, shape, addresses, 256}, *registry, choices, lower_opts);
    ASSERT_TRUE(measured.has_value()) << measured.error().detail;
    const std::uint64_t act_bytes =
        std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
    addresses.activations = alloc_dev(static_cast<std::size_t>(act_bytes));
    addresses.activation_bytes = act_bytes;
    auto lowered =
        kg::LowerStep({*plan, step, shape, addresses, 256}, *registry, choices, lower_opts);
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;

    ASSERT_EQ(lowered->inputs.size(), 1U);
    ASSERT_EQ(lowered->inputs[0].bytes, host_x.size() * sizeof(float));
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(lowered->inputs[0].device_address), host_x.data(),
                         lowered->inputs[0].bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::uint64_t max_sel_scratch = 0;
    for (const auto& sel : lowered->selected) {
      max_sel_scratch = std::max(max_sel_scratch, sel.call->scratch_bytes());
    }
    const auto d_sel_scratch =
        max_sel_scratch > 0 ? alloc_dev(static_cast<std::size_t>(max_sel_scratch)) : 0ULL;
    auto bound =
        kg::BoundGraph::Bind(*registry, lowered->plan, lowered->selected, exl3_launch->get(),
                             {.base = d_sel_scratch, .bytes = max_sel_scratch});
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    auto ran = bound->Run(**ggml_launch);
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    const auto native_stream = (*execution)->Submission(*stream);
    ASSERT_TRUE(native_stream.has_value()) << native_stream.error().detail;
    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native_stream->handle)), cudaSuccess);

    ASSERT_FALSE(lowered->keep.empty());
    ASSERT_NE(lowered->keep[0], nullptr);
    ASSERT_EQ(ggml_nbytes(lowered->keep[0]), expected_y.size() * sizeof(float));
    std::vector<float> got_y(expected_y.size(), 0.0F);
    ASSERT_EQ(cudaMemcpy(got_y.data(), lowered->keep[0]->data, ggml_nbytes(lowered->keep[0]),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < got_y.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got_y[i]));
      const double d = static_cast<double>(got_y[i]) - static_cast<double>(expected_y[i]);
      diff_sq += d * d;
      ref_sq += static_cast<double>(expected_y[i]) * static_cast<double>(expected_y[i]);
    }
    const double rel_rms = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
    EXPECT_GT(ref_sq, 0.0);
    EXPECT_LT(rel_rms, 1.5e-3);
  }
  cleanup();
}

}  // namespace
