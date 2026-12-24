// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <latch>
#include <memory>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "artifact/artifact.h"
#include "artifact_writer.h"
#include "catalog/catalog.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "runtime/component_admission.h"
#include "runtime/model_index_cache.h"
#include "runtime/model_settings.h"

namespace llmp::runtime {
namespace {

namespace fs = std::filesystem;

class TempDir {
 public:
  TempDir() {
    static std::atomic<std::uint64_t> seq{0};
    path_ = fs::temp_directory_path() /
            std::format("llmp-m5-10-test-{}-{}", ::getpid(), seq.fetch_add(1));
    std::error_code ec;
    fs::remove_all(path_, ec);
    fs::create_directories(path_, ec);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

fs::path PublishToyArtifact(const fs::path& store, std::string_view tag) {
  test::V1Plan plan;
  plan.architecture = "toy";
  plan.container = "gguf";
  plan.sources = {{std::format("toy-{}.gguf", tag), std::format("toy source bytes {}", tag)}};

  format::TensorFormat fmt;
  fmt.encoding = format::Encoding::kF16;
  fmt.layout = format::Layout::kDense;
  fmt.shape.rank = 2;
  fmt.shape.ne = {16, 16, 1, 1};

  test::V1Group group;
  group.kind = artifact::GroupKind::kLayer;
  group.layer = 0;
  group.resources.push_back(test::V1Resource{
      .name = "blk.0.attn_q.weight",
      .format = fmt,
      .part = format::PartRole::kData,
  });
  plan.groups.push_back(std::move(group));

  return test::Publish(store, test::Render(plan));
}

ModelIndexEntry MakeSampleEntry(std::string_view id, std::string_view content_sha,
                                const ModelIndexEnvironment& env,
                                SupportStatus status = SupportStatus::kSupported) {
  ModelIndexEntry e;
  e.key = ModelIndexCacheKey{
      .artifact_id = std::string(id),
      .content_sha256 = std::string(content_sha),
      .build_id = env.build_id,
      .profile = env.profile,
      .platform_capabilities_digest = env.platform_capabilities_digest,
  };
  e.support_status = status;
  if (status == SupportStatus::kUnsupported) {
    e.unsupported_reason = "unsupported test op";
  }
  e.architecture = "llama";
  e.container = "gguf";
  e.pipeline = "llm";
  e.modalities = {"text"};
  e.context_length = 8192;
  e.parameter_count = 7'000'000'000ULL;
  e.weight_bytes = 4'000'000'000ULL;
  e.template_hash = "abc123";
  e.operations = {"attention.dense", "ffn.swiglu", "norm.rms"};
  e.resource_count = 128;
  e.group_count = 32;
  e.shard_count = 1;
  e.estimated_detail_bytes = std::uint64_t{256} << 10U;
  e.estimated_plan_bytes = std::uint64_t{512} << 10U;
  e.fingerprint = ModelIndexFingerprint{
      .manifest_size = 1024,
      .manifest_mtime_ns = 123456789,
      .index_size = 4096,
      .index_mtime_ns = 987654321,
  };
  return e;
}

TEST(ModelIndexCacheTest, SaveLoadHitMissInvalidationAndPruning) {
  TempDir tmp;
  const fs::path state_dir = tmp.path() / "state";
  const ModelIndexEnvironment env{
      .build_id = "0.5.0-test+abc",
      .profile = "spark-v1",
      .platform_capabilities_digest = "capdigest-sm121",
  };

  const std::string id1(64, 'a');
  const std::string id2(64, 'b');
  const std::string sha1(64, '1');
  const std::string sha2(64, '2');

  ModelIndexCache cache;
  auto e1 = MakeSampleEntry(id1, sha1, env, SupportStatus::kSupported);
  auto e2 = MakeSampleEntry(id2, sha2, env, SupportStatus::kUnsupported);
  cache.Upsert(e1);
  cache.Upsert(e2);

  ASSERT_TRUE(cache.Save(state_dir).has_value());

  const auto loaded = ModelIndexCache::Load(state_dir);
  EXPECT_TRUE(loaded.loaded_from_disk);
  EXPECT_FALSE(loaded.discarded_corrupt);
  EXPECT_EQ(loaded.cache.size(), 2U);

  // Exact match hits.
  const ModelIndexEntry* hit1 = loaded.cache.Find(e1.key, e1.fingerprint);
  ASSERT_NE(hit1, nullptr);
  EXPECT_EQ(hit1->support_status, SupportStatus::kSupported);
  EXPECT_EQ(hit1->context_length, 8192U);
  EXPECT_EQ(hit1->estimated_f_reservation_bytes(), (std::uint64_t{768} << 10U));

  const ModelIndexEntry* hit2 = loaded.cache.Find(e2.key, e2.fingerprint);
  ASSERT_NE(hit2, nullptr);
  EXPECT_EQ(hit2->support_status, SupportStatus::kUnsupported);
  EXPECT_EQ(hit2->unsupported_reason, "unsupported test op");

  // Content digest change misses.
  auto bad_content = e1.key;
  bad_content.content_sha256 = std::string(64, 'f');
  EXPECT_EQ(loaded.cache.Find(bad_content, e1.fingerprint), nullptr);

  // Build ID change misses.
  auto bad_build = e1.key;
  bad_build.build_id = "0.5.1-other";
  EXPECT_EQ(loaded.cache.Find(bad_build, e1.fingerprint), nullptr);

  // Capability digest change misses.
  auto bad_caps = e1.key;
  bad_caps.platform_capabilities_digest = "capdigest-sm86";
  EXPECT_EQ(loaded.cache.Find(bad_caps, e1.fingerprint), nullptr);

  // Fingerprint mtime/size change misses.
  auto bad_fp = e1.fingerprint;
  bad_fp.index_mtime_ns += 1;
  EXPECT_EQ(loaded.cache.Find(e1.key, bad_fp), nullptr);

  // Pruning removes absent artifacts and mismatched environments.
  ModelIndexCache pruned_cache = loaded.cache;
  const std::set<std::string> present = {id1};
  EXPECT_EQ(pruned_cache.Prune(present, env), 1U);
  EXPECT_EQ(pruned_cache.size(), 1U);
  EXPECT_NE(pruned_cache.FindByArtifactId(id1), nullptr);
  EXPECT_EQ(pruned_cache.FindByArtifactId(id2), nullptr);

  ModelIndexEnvironment new_env = env;
  new_env.build_id = "0.6.0-upgrade";
  EXPECT_EQ(pruned_cache.Prune(present, new_env), 1U);
  EXPECT_TRUE(pruned_cache.empty());
}

TEST(ModelIndexCacheTest, DiscardsCorruptTruncatedAndVersionMismatchedCache) {
  TempDir tmp;
  const fs::path state_dir = tmp.path() / "state";
  fs::create_directories(state_dir);
  const fs::path cache_file = state_dir / kModelIndexCacheFilename;

  // 1. Corrupt/truncated JSON.
  {
    std::ofstream out(cache_file);
    out << "{\"format\":\"llmp-model-index-cache-v1\",\"entries\":[{";
  }
  auto r1 = ModelIndexCache::Load(state_dir);
  EXPECT_FALSE(r1.loaded_from_disk);
  EXPECT_TRUE(r1.discarded_corrupt);
  EXPECT_TRUE(r1.cache.empty());

  // 2. Version mismatch.
  {
    std::ofstream out(cache_file);
    out << "{\"format\":\"llmp-model-index-cache-v99\",\"checksum\":\"00\",\"entries\":[]}\n";
  }
  auto r2 = ModelIndexCache::Load(state_dir);
  EXPECT_FALSE(r2.loaded_from_disk);
  EXPECT_TRUE(r2.discarded_corrupt);
  EXPECT_TRUE(r2.cache.empty());

  // 3. Tampered checksum.
  const ModelIndexEnvironment env{
      .build_id = "b1", .profile = "p1", .platform_capabilities_digest = "c1"};
  ModelIndexCache good;
  good.Upsert(MakeSampleEntry(std::string(64, 'a'), std::string(64, '1'), env));
  ASSERT_TRUE(good.Save(state_dir).has_value());
  {
    std::ifstream in(cache_file);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto pos = text.find("\"context_length\":8192");
    ASSERT_NE(pos, std::string::npos);
    text.replace(pos, 21, "\"context_length\":4096");
    std::ofstream out(cache_file, std::ios::trunc);
    out << text;
  }
  auto r3 = ModelIndexCache::Load(state_dir);
  EXPECT_FALSE(r3.loaded_from_disk);
  EXPECT_TRUE(r3.discarded_corrupt);
  EXPECT_TRUE(r3.cache.empty());
}

TEST(ModelLifecycleTest, RankDirectoriesUseContentAndRequireExactAssignment) {
  TempDir tmp;
  const auto store = tmp.path();
  auto original = PublishToyArtifact(store, "rank");
  const auto base_id = original.filename().string();
  ASSERT_TRUE(OpenInstalled(store, base_id));
  std::ifstream file(original / "manifest.json");
  std::string doc(std::istreambuf_iterator<char>{file}, {});
  const std::string assignment =
      R"({"choices":[{"component":0,"devices":[0,1],"option":0}],"devices":[0,1],"plan":")" +
      base_id + R"("})";
  const auto digest = base::ToHex(base::Sha256().Update(assignment).Finish());
  auto at = doc.find(R"("source":)");
  ASSERT_NE(at, std::string::npos);
  doc.insert(at, R"("partition":{"assignment":)" + assignment + R"(,"assignment_sha256":")" +
                     digest + R"(","base_model_id":")" + base_id +
                     R"(","rank":1,"world_size":2},)");
  auto parsed = artifact::json::Parse(doc);
  ASSERT_TRUE(parsed);
  const auto content = artifact::ContentDigestHex(parsed->root());
  const auto rank = store / content;
  fs::copy(original, rank, fs::copy_options::recursive);
  std::ofstream(rank / "manifest.json") << doc;
  std::ofstream(rank / "content.sha256") << artifact::ContentRecord(content);
  auto shallow = ShallowCheckArtifact(rank);
  ASSERT_TRUE(shallow) << shallow.error();
  ASSERT_TRUE(shallow->partition);
  auto opened = OpenRankArtifact(store, base_id, digest, 1);
  ASSERT_TRUE(opened) << opened.error();
  EXPECT_EQ(opened->content_digest(), content);
  EXPECT_FALSE(OpenInstalled(store, content));
  config::ModelEntry entry;
  entry.artifact = content;
  EXPECT_FALSE(ReadArtifactFacts(entry, store));
  entry.artifact = base_id;
  entry.drafter = content;
  EXPECT_FALSE(ReadArtifactFacts(entry, store, nullptr, {}, true));
  EXPECT_FALSE(OpenRankArtifact(store, base_id, digest, 0));
  EXPECT_FALSE(OpenRankArtifact(store, base_id, base_id, 1));
  EXPECT_FALSE(ShallowCheckArtifact(rank, base_id));
  EXPECT_FALSE(ShallowCheckArtifact(original, content));
}

TEST(ModelLifecycleTest, ShallowCheckValidatesAndRejectsTamperedArtifacts) {
  TempDir tmp;
  const fs::path store = tmp.path() / "installed";
  fs::create_directories(store);

  const fs::path art_dir = PublishToyArtifact(store, "shallow-ok");
  auto ok = ShallowCheckArtifact(art_dir);
  ASSERT_TRUE(ok.has_value()) << ok.error();
  EXPECT_EQ(ok->artifact_id, art_dir.filename().string());
  EXPECT_EQ(ok->architecture, "toy");
  EXPECT_EQ(ok->container, "gguf");
  EXPECT_GT(ok->fingerprint.manifest_size, 0U);
  EXPECT_GT(ok->fingerprint.index_size, 0U);

  // Extra unexpected file fails shallow check.
  {
    std::ofstream extra(art_dir / "rogue.txt");
    extra << "unexpected";
  }
  EXPECT_FALSE(ShallowCheckArtifact(art_dir).has_value());
  fs::remove(art_dir / "rogue.txt");
  EXPECT_TRUE(ShallowCheckArtifact(art_dir).has_value());

  // Symlink inside artifact fails shallow check.
  std::error_code ec;
  fs::create_symlink(art_dir / "manifest.json", art_dir / "meta" / "link.json", ec);
  if (!ec) {
    EXPECT_FALSE(ShallowCheckArtifact(art_dir).has_value());
    fs::remove(art_dir / "meta" / "link.json", ec);
  }
}

TEST(ModelLifecycleTest, DeferredBackgroundRegistrationReturns503ThenReady) {
  TempDir tmp;
  const fs::path store = tmp.path() / "installed";
  const fs::path state = tmp.path() / "state";
  fs::create_directories(store);
  fs::create_directories(state);

  const fs::path art_dir = PublishToyArtifact(store, "deferred-bg");
  const std::string art_id = art_dir.filename().string();
  const ModelIndexEnvironment env{
      .build_id = "0.5.0-bg",
      .profile = "default",
      .platform_capabilities_digest = "caps-1",
  };

  ModelLifecycleRegistry registry;
  const std::vector<ModelLifecycleRegistry::ArtifactTarget> targets = {
      {.alias = "toy-model", .artifact_id = art_id}};

  // Cold startup: shallow check passes, cache misses -> kPendingRegistration.
  registry.ScanInstalled(store, state, env, targets);
  EXPECT_EQ(registry.StateOf("toy-model"), ModelRegistrationState::kPendingRegistration);
  EXPECT_EQ(registry.PendingCount(), 1U);

  // Request while pending gets structured 503 + Retry-After.
  const auto refusal = registry.CheckRegistrationReady("toy-model");
  ASSERT_TRUE(refusal.has_value());
  EXPECT_EQ(refusal->error.status, 503);
  EXPECT_EQ(refusal->error.code, "model_registration_pending");
  EXPECT_GT(refusal->retry_after_seconds, 0U);

  // Start background registration blocked on a latch so we observe pending state deterministically.
  std::latch started(1);
  std::latch allow_finish(1);
  std::atomic<int> registrar_calls{0};

  registry.StartBackgroundRegistration(
      [&](const std::string& /*alias*/, const fs::path& path, const ShallowArtifactSummary& shallow,
          const ModelIndexEnvironment& e) -> std::expected<ModelIndexEntry, std::string> {
        registrar_calls.fetch_add(1);
        started.count_down();
        allow_finish.wait();
        auto opened = artifact::Artifact::Open(path);
        if (!opened) return std::unexpected(opened.error().ToString());
        auto entry = BuildModelIndexEntry(*opened, e, shallow.fingerprint);
        // Mark supported for this synthetic toy artifact so readiness transitions to kRegistered.
        entry.support_status = SupportStatus::kSupported;
        entry.unsupported_reason.clear();
        return entry;
      });

  started.wait();
  // Still pending while worker is running.
  const auto mid_refusal = registry.CheckRegistrationReady("toy-model");
  ASSERT_TRUE(mid_refusal.has_value());
  EXPECT_EQ(mid_refusal->error.status, 503);

  allow_finish.count_down();
  registry.WaitForBackgroundRegistration();

  EXPECT_EQ(registrar_calls.load(), 1);
  EXPECT_EQ(registry.StateOf("toy-model"), ModelRegistrationState::kRegistered);
  EXPECT_EQ(registry.PendingCount(), 0U);
  EXPECT_FALSE(registry.CheckRegistrationReady("toy-model").has_value());

  // Warm restart hits cache immediately without running background registration.
  ModelLifecycleRegistry warm_registry;
  warm_registry.ScanInstalled(store, state, env, targets);
  EXPECT_TRUE(warm_registry.cache_loaded_from_disk());
  EXPECT_EQ(warm_registry.StateOf("toy-model"), ModelRegistrationState::kRegistered);
  EXPECT_EQ(warm_registry.PendingCount(), 0U);
  EXPECT_EQ(warm_registry.telemetry().cache_hits, 1U);
  EXPECT_EQ(warm_registry.telemetry().cache_misses, 0U);
}

// D-145: /readyz waits on PendingCount, so a background registration that
// fails must settle the model (kFailed) and drop it from the lock-free
// pending count, or one broken artifact would hold readiness forever.
TEST(ModelLifecycleTest, FailedBackgroundRegistrationLeavesThePendingCount) {
  TempDir tmp;
  const fs::path store = tmp.path() / "installed";
  const fs::path state = tmp.path() / "state";
  fs::create_directories(store);
  fs::create_directories(state);
  const std::string good_id = PublishToyArtifact(store, "bg-good").filename().string();
  const std::string bad_id = PublishToyArtifact(store, "bg-bad").filename().string();
  const ModelIndexEnvironment env{
      .build_id = "0.5.0-bg-fail",
      .profile = "default",
      .platform_capabilities_digest = "caps-1",
  };
  ModelLifecycleRegistry registry;
  const std::vector<ModelLifecycleRegistry::ArtifactTarget> targets = {
      {.alias = "good", .artifact_id = good_id}, {.alias = "bad", .artifact_id = bad_id}};
  registry.ScanInstalled(store, state, env, targets);
  ASSERT_EQ(registry.PendingCount(), 2U);

  registry.StartBackgroundRegistration(
      [&](const std::string& alias, const fs::path& path, const ShallowArtifactSummary& shallow,
          const ModelIndexEnvironment& e) -> std::expected<ModelIndexEntry, std::string> {
        if (alias == "bad") {
          return std::unexpected("synthetic registration failure");
        }
        auto opened = artifact::Artifact::Open(path);
        if (!opened) return std::unexpected(opened.error().ToString());
        auto entry = BuildModelIndexEntry(*opened, e, shallow.fingerprint);
        entry.support_status = SupportStatus::kSupported;
        entry.unsupported_reason.clear();
        return entry;
      });
  registry.WaitForBackgroundRegistration();
  EXPECT_EQ(registry.StateOf("bad"), ModelRegistrationState::kFailed);
  EXPECT_EQ(registry.StateOf("good"), ModelRegistrationState::kRegistered);
  EXPECT_EQ(registry.PendingCount(), 0U);
  EXPECT_EQ(registry.telemetry().background_failed, 1U);
}

TEST(ModelLifecycleTest, OnDemandDetailBuildsInFReservationDropsWhenIdleAndRebuilds) {
  TempDir tmp;
  const fs::path store = tmp.path() / "installed";
  const fs::path state = tmp.path() / "state";
  fs::create_directories(store);
  fs::create_directories(state);

  const fs::path art_dir = PublishToyArtifact(store, "ondemand-detail");
  const std::string art_id = art_dir.filename().string();
  const ModelIndexEnvironment env{
      .build_id = "0.5.0-detail",
      .profile = "default",
      .platform_capabilities_digest = "caps-2",
  };

  ModelLifecycleRegistry registry;
  const std::vector<ModelLifecycleRegistry::ArtifactTarget> targets = {
      {.alias = "detail-model", .artifact_id = art_id}};
  registry.ScanInstalled(store, state, env, targets);
  const auto shallow = registry.ShallowOf("detail-model");
  ASSERT_TRUE(shallow.has_value());

  auto entry = MakeSampleEntry(art_id, shallow->content_sha256, env, SupportStatus::kSupported);
  entry.fingerprint = shallow->fingerprint;
  registry.RecordRegisteredEntry("detail-model", entry);

  catalog::Catalog catalog;
  const catalog::DomainId domain = catalog.AddDomain("test-domain");
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);
  EXPECT_FALSE(registry.HasDetail("detail-model"));

  std::atomic<int> build_count{0};
  const auto builder =
      [&](const ModelIndexEntry& /*e*/,
          std::uint64_t /*f_bytes*/) -> std::expected<std::shared_ptr<void>, std::string> {
    const int n = build_count.fetch_add(1) + 1;
    return std::make_shared<int>(n);
  };

  // F budget too small refuses cleanly with 503 and zero catalog leak.
  const auto refused =
      registry.AcquireDetail("detail-model", catalog, domain, 1024 /*too small*/, builder);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().error.status, 503);
  EXPECT_EQ(refused.error().error.code, "capacity_refused");
  EXPECT_EQ(build_count.load(), 0);
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);

  // First real acquisition builds detail inside F reservation.
  const std::uint64_t f_cap = std::uint64_t{32} << 20U;
  auto lease1 = registry.AcquireDetail("detail-model", catalog, domain, f_cap, builder);
  ASSERT_TRUE(lease1.has_value()) << lease1.error().error.message;
  EXPECT_TRUE(lease1->rebuilt());
  EXPECT_EQ(lease1->generation(), 1U);
  EXPECT_EQ(build_count.load(), 1);
  EXPECT_TRUE(registry.HasDetail("detail-model"));
  const std::uint64_t reserved = lease1->reserved_f_bytes();
  EXPECT_GT(reserved, 0U);
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), reserved);

  // Second acquisition reuses cached detail without rebuilding.
  auto lease2 = registry.AcquireDetail("detail-model", catalog, domain, f_cap, builder);
  ASSERT_TRUE(lease2.has_value());
  EXPECT_FALSE(lease2->rebuilt());
  EXPECT_EQ(lease2->generation(), 1U);
  EXPECT_EQ(build_count.load(), 1);

  // Cannot drop while leases are held.
  EXPECT_EQ(registry.DropIdleDetail("detail-model"), 0U);
  EXPECT_TRUE(registry.HasDetail("detail-model"));

  lease1->Release();
  lease2->Release();

  // Cannot drop while chunks are marked resident.
  registry.SetResidentChunks("detail-model", true);
  EXPECT_EQ(registry.DropIdleDetail("detail-model"), 0U);
  registry.SetResidentChunks("detail-model", false);

  // Now idle: DropIdleDetail frees detail and releases F catalog extent.
  const std::uint64_t freed = registry.DropIdleDetail("detail-model");
  EXPECT_EQ(freed, reserved);
  EXPECT_FALSE(registry.HasDetail("detail-model"));
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);

  // Next use cleanly rebuilds inside a fresh F reservation with generation == 2.
  auto lease3 = registry.AcquireDetail("detail-model", catalog, domain, f_cap, builder);
  ASSERT_TRUE(lease3.has_value());
  EXPECT_TRUE(lease3->rebuilt());
  EXPECT_EQ(lease3->generation(), 2U);
  EXPECT_EQ(build_count.load(), 2);
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), reserved);

  const auto telem = registry.telemetry();
  EXPECT_EQ(telem.detail_builds, 2U);
  EXPECT_EQ(telem.detail_drops, 1U);
  EXPECT_EQ(telem.active_detail_f_bytes, reserved);

  lease3->Release();
  EXPECT_EQ(registry.DropAllIdleDetails(), reserved);
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);
}

TEST(ModelLifecycleTest, Scaling50SyntheticArtifactsWarmCacheSkipsHeavyParsing) {
  TempDir tmp;
  const fs::path store = tmp.path() / "installed";
  const fs::path state = tmp.path() / "state";
  fs::create_directories(store);
  fs::create_directories(state);

  constexpr std::size_t kArtifactCount = 50;
  std::vector<ModelLifecycleRegistry::ArtifactTarget> targets;
  targets.reserve(kArtifactCount);
  std::vector<fs::path> artifact_paths;
  artifact_paths.reserve(kArtifactCount);

  for (std::size_t i = 0; i < kArtifactCount; ++i) {
    const fs::path dir = PublishToyArtifact(store, std::format("scale-{:03d}", i));
    artifact_paths.push_back(dir);
    targets.push_back(ModelLifecycleRegistry::ArtifactTarget{
        .alias = std::format("model-{:03d}", i),
        .artifact_id = dir.filename().string(),
    });
  }

  const ModelIndexEnvironment env{
      .build_id = "0.5.0-scale",
      .profile = "spark-v1",
      .platform_capabilities_digest = "caps-scale",
  };

  // Cold startup: all 50 miss cache, register in background, and persist cache.
  ModelLifecycleRegistry cold;
  cold.ScanInstalled(store, state, env, targets);
  EXPECT_EQ(cold.telemetry().total_artifacts, kArtifactCount);
  EXPECT_EQ(cold.telemetry().cache_hits, 0U);
  EXPECT_EQ(cold.telemetry().cache_misses, kArtifactCount);
  EXPECT_EQ(cold.PendingCount(), kArtifactCount);

  std::atomic<std::size_t> heavy_parses{0};
  cold.StartBackgroundRegistration(
      [&](const std::string& /*alias*/, const fs::path& path, const ShallowArtifactSummary& shallow,
          const ModelIndexEnvironment& e) -> std::expected<ModelIndexEntry, std::string> {
        heavy_parses.fetch_add(1);
        auto opened = artifact::Artifact::Open(path);
        if (!opened) return std::unexpected(opened.error().ToString());
        auto entry = BuildModelIndexEntry(*opened, e, shallow.fingerprint);
        entry.support_status = SupportStatus::kSupported;
        entry.unsupported_reason.clear();
        return entry;
      });
  cold.WaitForBackgroundRegistration();
  EXPECT_EQ(heavy_parses.load(), kArtifactCount);
  EXPECT_EQ(cold.PendingCount(), 0U);

  // Warm startup: all 50 hit compact cache with zero heavy index parses.
  heavy_parses.store(0);
  ModelLifecycleRegistry warm;
  warm.ScanInstalled(store, state, env, targets);
  const auto warm_telem = warm.telemetry();
  EXPECT_TRUE(warm.cache_loaded_from_disk());
  EXPECT_EQ(warm_telem.total_artifacts, kArtifactCount);
  EXPECT_EQ(warm_telem.cache_hits, kArtifactCount);
  EXPECT_EQ(warm_telem.cache_misses, 0U);
  EXPECT_EQ(warm_telem.shallow_failures, 0U);
  EXPECT_EQ(warm.PendingCount(), 0U);
  EXPECT_GT(warm_telem.compact_metadata_bytes, 0U);

  warm.StartBackgroundRegistration(
      [&](const std::string&, const fs::path&, const ShallowArtifactSummary&,
          const ModelIndexEnvironment&) -> std::expected<ModelIndexEntry, std::string> {
        heavy_parses.fetch_add(1);
        return std::unexpected("should not run on warm cache");
      });
  warm.WaitForBackgroundRegistration();
  EXPECT_EQ(heavy_parses.load(), 0U);

  // Remove 10 artifacts and verify automatic pruning on next startup.
  constexpr std::size_t kRemoveCount = 10;
  std::vector<ModelLifecycleRegistry::ArtifactTarget> remaining(
      targets.begin() + static_cast<std::ptrdiff_t>(kRemoveCount), targets.end());
  for (std::size_t i = 0; i < kRemoveCount; ++i) {
    std::error_code ec;
    fs::remove_all(artifact_paths[i], ec);
  }
  ModelLifecycleRegistry after_prune;
  after_prune.ScanInstalled(store, state, env, remaining);
  EXPECT_EQ(after_prune.telemetry().pruned_entries, kRemoveCount);
  EXPECT_EQ(after_prune.telemetry().cache_hits, kArtifactCount - kRemoveCount);
  EXPECT_EQ(after_prune.telemetry().cache_misses, 0U);
}

TEST(ModelLifecycleTest, AdversarialDetailBuilderSafetyConcurrencyAndAliases) {
  TempDir tmp;
  const fs::path store = tmp.path() / "installed";
  const fs::path state = tmp.path() / "state";
  fs::create_directories(store);
  fs::create_directories(state);

  const fs::path art_dir = PublishToyArtifact(store, "adversarial-detail");
  const std::string art_id = art_dir.filename().string();
  const ModelIndexEnvironment env{
      .build_id = "0.5.0-adv",
      .profile = "default",
      .platform_capabilities_digest = "caps-adv",
  };

  // Symlinked cache file is discarded rather than followed.
  {
    const fs::path real_target = tmp.path() / "outside.json";
    std::ofstream out(real_target);
    out << "{\"format\":\"llmp-model-index-cache-v1\",\"checksum\":\"00\",\"entries\":[]}\n";
    std::error_code ec;
    fs::create_symlink(real_target, state / kModelIndexCacheFilename, ec);
    if (!ec) {
      const auto sym_res = ModelIndexCache::Load(state);
      EXPECT_FALSE(sym_res.loaded_from_disk);
      EXPECT_TRUE(sym_res.discarded_corrupt);
      fs::remove(state / kModelIndexCacheFilename, ec);
    }
  }

  // Two aliases to the same artifact_id deduplicate scan and pending queue.
  const std::string missing_id(64, 'e');
  ModelLifecycleRegistry registry;
  const std::vector<ModelLifecycleRegistry::ArtifactTarget> targets = {
      {.alias = "alias-a", .artifact_id = art_id},
      {.alias = "alias-b", .artifact_id = art_id},
      {.alias = "broken-model", .artifact_id = missing_id},
  };
  registry.ScanInstalled(store, state, env, targets);
  EXPECT_EQ(registry.telemetry().total_artifacts, 2U);
  EXPECT_EQ(registry.PendingCount(), 1U);
  EXPECT_TRUE(registry.Contains("alias-a"));
  EXPECT_TRUE(registry.Contains("alias-b"));
  EXPECT_TRUE(registry.Contains("broken-model"));

  // Shallow-failed artifact returns 503 model_registration_failed, not 404.
  const auto broken_refusal = registry.CheckRegistrationReady("broken-model");
  ASSERT_TRUE(broken_refusal.has_value());
  EXPECT_EQ(broken_refusal->error.status, 503);
  EXPECT_EQ(broken_refusal->error.code, "model_registration_failed");

  const auto shallow = registry.ShallowOf("alias-a");
  ASSERT_TRUE(shallow.has_value());
  auto entry = MakeSampleEntry(art_id, shallow->content_sha256, env, SupportStatus::kSupported);
  entry.fingerprint = shallow->fingerprint;
  registry.RecordRegisteredEntry("alias-a", entry);
  EXPECT_EQ(registry.PendingCount(), 0U);  // on-demand registration settles it too

  catalog::Catalog catalog;
  const catalog::DomainId domain = catalog.AddDomain("adv-domain");
  const std::uint64_t f_cap = std::uint64_t{32} << 20U;

  // Empty builder refuses cleanly without aborting or leaking F.
  const auto empty_res = registry.AcquireDetail("alias-a", catalog, domain, f_cap, {});
  ASSERT_FALSE(empty_res.has_value());
  EXPECT_EQ(empty_res.error().error.code, "detail_build_failed");
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);

  // Null payload from builder refuses cleanly and leaks zero F reservation.
  const auto null_res = registry.AcquireDetail(
      "alias-a", catalog, domain, f_cap,
      [](const ModelIndexEntry&, std::uint64_t)
          -> std::expected<std::shared_ptr<void>, std::string> { return std::shared_ptr<void>{}; });
  ASSERT_FALSE(null_res.has_value());
  EXPECT_EQ(null_res.error().error.code, "detail_build_failed");
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);
  EXPECT_FALSE(registry.HasDetail("alias-a"));

  // Builder error leaks zero F reservation.
  const auto err_res = registry.AcquireDetail(
      "alias-a", catalog, domain, f_cap,
      [](const ModelIndexEntry&,
         std::uint64_t) -> std::expected<std::shared_ptr<void>, std::string> {
        return std::unexpected("synthetic build error");
      });
  ASSERT_FALSE(err_res.has_value());
  EXPECT_EQ(err_res.error().error.code, "detail_build_failed");
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);

  // Concurrent AcquireDetail + re-entrant registry query inside builder:
  // no deadlock, builder runs exactly once.
  std::latch entered_builder(1);
  std::latch release_builder(1);
  std::atomic<int> calls{0};
  std::expected<ModelLifecycleRegistry::DetailLease, RegistrationRefusal> lease_t1 =
      std::unexpected(RegistrationRefusal{});
  std::expected<ModelLifecycleRegistry::DetailLease, RegistrationRefusal> lease_t2 =
      std::unexpected(RegistrationRefusal{});

  const auto blocking_builder =
      [&](const ModelIndexEntry&,
          std::uint64_t) -> std::expected<std::shared_ptr<void>, std::string> {
    calls.fetch_add(1);
    // Re-entrant query while building must not deadlock.
    EXPECT_EQ(registry.StateOf("alias-a"), ModelRegistrationState::kRegistered);
    entered_builder.count_down();
    release_builder.wait();
    return std::make_shared<int>(42);
  };

  std::jthread t1([&] {
    lease_t1 = registry.AcquireDetail("alias-a", catalog, domain, f_cap, blocking_builder);
  });
  entered_builder.wait();
  std::jthread t2([&] {
    lease_t2 = registry.AcquireDetail("alias-b", catalog, domain, f_cap, blocking_builder);
  });
  // Give t2 a moment to block on cv_ before releasing builder.
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  release_builder.count_down();
  t1.join();
  t2.join();

  ASSERT_TRUE(lease_t1.has_value());
  ASSERT_TRUE(lease_t2.has_value());
  EXPECT_EQ(calls.load(), 1);
  EXPECT_EQ(lease_t1->generation(), 1U);
  EXPECT_EQ(lease_t2->generation(), 1U);
  EXPECT_NE(lease_t1->rebuilt(), lease_t2->rebuilt());

  lease_t1->Release();
  lease_t2->Release();
  EXPECT_GT(registry.DropIdleDetail("alias-a"), 0U);
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);

  // EstimateDetailReservationBytes saturates instead of overflowing.
  ModelIndexEntry huge = entry;
  huge.fingerprint.index_size = std::numeric_limits<std::uint64_t>::max() / 2;
  EXPECT_EQ(EstimateDetailReservationBytes(huge), std::numeric_limits<std::uint64_t>::max());
}

}  // namespace
}  // namespace llmp::runtime
