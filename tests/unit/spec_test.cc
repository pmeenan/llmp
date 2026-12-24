// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The model spec (spec/spec.h): its canonical JSON round trip and digest,
// its refusals of untrusted JSON, the bound digest; the architecture
// mappings (spec/mapping.h) validated as data and applied to the Gemma 2
// and Gemma 3 tensor tables (tests/unit/data) with today's profiles.

#include "spec/spec.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/json.h"
#include "base/gguf.h"
#include "base/sha256.h"
#include "components/step.h"
#include "families/dsv4.h"
#include "families/gemma.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/gguf.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "spec/expr.h"
#include "spec/image_family.h"
#include "spec/mapping.h"
#include "spec/mappings/dense.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/dsv4.h"
#include "spec/mappings/frontier.h"
#include "spec/mappings/gemma2.h"
#include "spec/mappings/gemma3.h"
#include "spec/mappings/gemma4.h"
#include "spec/mappings/glm5.h"
#include "spec/mappings/inkling.h"
#include "spec/mappings/lfm2.h"
#include "spec/mappings/ming_transformer.h"
#include "spec/mappings/mla.h"
#include "spec/mappings/nemotron_h.h"
#include "spec/mappings/qwen35.h"
#include "spec/mappings/qwen38.h"
#include "spec/mappings/qwen_image_vae.h"
#include "spec/mappings/rules.h"
#include "spec/stage_recipe.h"
#include "spec_fixtures.h"
#include "state_layouts.h"

namespace llmp::spec {
namespace {

namespace fam = llmp::test_support::families;

ComponentRef C(std::string kind, std::vector<Param> params, std::vector<WeightBinding> weights) {
  return {.kind = std::move(kind),
          .version = 1,
          .params = std::move(params),
          .weights = std::move(weights)};
}

WeightBinding W(std::string role, std::string tensor) {
  return {.role = std::move(role), .tensor = std::move(tensor)};
}

// A small spec using every part of the format: a target with two
// hyper-connection streams, a side input, taps, an MTP head and a softcap,
// and a drafter reading the target's tap and borrowing its state.
ModelSpec Fixture() {
  Stage target{.name = "target", .role = StageRole::kTarget, .artifact = 0, .context = 4096};
  target.embedding = C("embedding.token", {{"scale", 8.0}}, {W("table", "token_embd.weight")});
  target.stream = {.streams = 2,
                   .width = 64,
                   .mixing = C("residual.hyper", {{"kind", std::string("sigmoid")}}, {})};
  target.side = {SideInput{
      .name = "ngram", .source = C("side.table", {}, {W("table", "ngram.weight")}), .layers = {0}}};
  for (std::uint32_t il = 0; il < 2; ++il) {
    target.layers.push_back(Layer{
        .components = {
            C("attention.dense",
              {{"eps", 1e-6},
               {"heads", std::int64_t{4}},
               {"qk_norm", false},
               {"rope_sections", std::vector<std::int64_t>{3, 3, 2}},
               {"rotation", std::string("neox")},
               {"window", std::int64_t{il == 0 ? 128 : 0}}},
              {W("k", std::format("blk.{}.attn_k.weight", il)),
               WeightBinding{.role = "q",
                             .tensor = std::format("blk.{}.attn_q.weight", il),
                             .part = format::PartRole::kBlockScales},
               W("q", std::format("blk.{}.attn_q.weight", il))}),
            C("ffn.moe", {{"factors", std::vector<double>{0.5, -2.25}}, {"used", std::int64_t{2}}},
              {WeightBinding{.role = "gate",
                             .tensor = std::format("blk.{}.ffn_gate_exps.weight", il),
                             .experts = true}}),
        }});
  }
  target.taps = {FeatureTap{.name = "features", .layer = 1, .point = TapPoint::kLayerOut},
                 FeatureTap{.name = "post_norm", .layer = 0, .point = TapPoint::kPostFinalNorm},
                 FeatureTap{.name = "streams", .layer = 0, .point = TapPoint::kStreams}};
  target.heads.final_norm = C("norm.rms", {{"eps", 1e-6}}, {W("weight", "output_norm.weight")});
  target.heads.output = C("head.linear", {}, {W("weight", "token_embd.weight")});
  target.heads.softcap = 30.0;
  target.heads.mtp = {
      C("head.mtp", {{"depth", std::int64_t{1}}}, {W("proj", "mtp.0.proj.weight")})};

  Stage drafter{.name = "assistant", .role = StageRole::kDrafter, .artifact = 1};
  drafter.stream = {.width = 32};
  drafter.layers.push_back(
      Layer{.components = {C("attention.query_only", {{"kv_layer", std::int64_t{1}}}, {})}});
  drafter.reads = {Read{.stage = "target", .kind = ReadKind::kTap, .name = "post_norm"},
                   Read{.stage = "target", .kind = ReadKind::kState, .name = "kv"}};

  target.folds = {"norm.plus_one"};

  ModelSpec spec{.pipeline = PipelineKind::kLlm, .stages = {target, drafter}};
  Canonicalize(spec);
  return spec;
}

std::string Replace(std::string text, std::string_view from, std::string_view to) {
  const std::size_t at = text.find(from);
  EXPECT_NE(at, std::string::npos) << from;
  if (at != std::string::npos) {
    text.replace(at, from.size(), to);
  }
  return text;
}

TEST(SpecTest, CanonicalJsonRoundTrips) {
  const ModelSpec spec = Fixture();
  ASSERT_TRUE(Validate(spec).has_value()) << Validate(spec).error();
  const std::string text = ToJson(spec);
  EXPECT_TRUE(text.ends_with("}\n"));
  // Reals in their shortest round-trip form, flags, names and both lists.
  EXPECT_NE(text.find(R"("eps":"1e-06")"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("factors":["0.5","-2.25"])"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("rope_sections":[3,3,2])"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("qk_norm":false)"), std::string::npos) << text;
  EXPECT_NE(text.find(R"({"experts":true,"part":"data","role":"gate")"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("softcap":"30")"), std::string::npos) << text;
  // The artifact JSON reader calls the writer's bytes canonical.
  const auto doc = artifact::json::Parse(text);
  ASSERT_TRUE(doc.has_value());
  EXPECT_TRUE(doc->canonical());

  auto back = FromJson(text);
  ASSERT_TRUE(back.has_value()) << back.error();
  EXPECT_EQ(*back, spec);
  EXPECT_EQ(ToJson(*back), text);
  EXPECT_EQ(spec.Digest(), base::Sha256().Update(text).Finish());
  // Order of construction does not matter once canonical.
  ModelSpec shuffled = spec;
  std::ranges::reverse(shuffled.stages[0].taps);
  std::ranges::reverse(shuffled.stages[0].layers[0].components[0].params);
  Canonicalize(shuffled);
  EXPECT_EQ(shuffled.Digest(), spec.Digest());
  // Any change is another digest.
  ModelSpec other = spec;
  other.stages[0].layers[1].components[0].params[0].value = 1e-5;
  EXPECT_NE(other.Digest(), spec.Digest());
  // Image stage links and exports round-trip canonically and validate.
  Stage vae{.name = "vae", .role = StageRole::kVae, .artifact = 0};
  vae.stream = {.width = 16};
  vae.layers.push_back(Layer{.components = {C("norm.rms", {{"eps", 1e-6}}, {W("weight", "w")}),
                                            C("residual.spatial", {}, {})}});
  vae.links = {GraphLink{.input = 0}, GraphLink{.input = 1, .auxiliary = 0}};
  vae.exports = {2};
  ModelSpec img{.pipeline = PipelineKind::kImage, .stages = {vae}};
  Canonicalize(img);
  ASSERT_TRUE(Validate(img).has_value()) << Validate(img).error();
  const std::string img_json = ToJson(img);
  auto img_back = FromJson(img_json);
  ASSERT_TRUE(img_back.has_value()) << img_back.error();
  EXPECT_EQ(*img_back, img);
  EXPECT_EQ(ToJson(*img_back), img_json);
  ModelSpec bad_links = img;
  bad_links.stages[0].links.pop_back();
  EXPECT_FALSE(Validate(bad_links).has_value());
  ModelSpec bad_exports = img;
  bad_exports.stages[0].exports = {0};
  EXPECT_FALSE(Validate(bad_exports).has_value());
}

TEST(SpecTest, RefusesWhatIsNotCanonicalOrValid) {
  const std::string good = ToJson(Fixture());
  ASSERT_TRUE(FromJson(good).has_value());
  const std::vector<std::pair<std::string, std::string>> bad = {
      {"whitespace", Replace(good, R"("version":1)", R"("version": 1)")},
      {"no newline", good.substr(0, good.size() - 1)},
      {"unknown key", Replace(good, R"("folds":)", R"("extra":1,"folds":)")},
      {"duplicate key",
       Replace(good, R"("pipeline":"llm")", R"("pipeline":"llm","pipeline":"llm")")},
      {"newer version", Replace(good, R"("version":1})", R"("version":2})")},
      {"unknown fold", Replace(good, R"("norm.plus_one")", R"("norm.times_two")")},
      {"fold twice", Replace(good, R"("folds":["norm.plus_one"])",
                             R"("folds":["norm.plus_one","norm.plus_one"])")},
      // Folds are a stage's, never the model's.
      {"model-wide folds", Replace(good, R"({"pipeline":)", R"({"folds":[],"pipeline":)")},
      {"stage without folds", Replace(good, R"("folds":[],)", "")},
      {"unknown pipeline", Replace(good, R"("pipeline":"llm")", R"("pipeline":"audio")")},
      {"artifact index", Replace(good, R"("artifact":1)", R"("artifact":16)")},
      {"component version", Replace(good, R"("kind":"head.linear","params":{},"version":1)",
                                    R"("kind":"head.linear","params":{},"version":65536)")},
      {"version 0", Replace(good, R"("kind":"head.linear","params":{},"version":1)",
                            R"("kind":"head.linear","params":{},"version":0)")},
      {"integer past 64 bits", Replace(good, R"("used":2)", R"("used":99999999999999999999)")},
      {"real not shortest", Replace(good, R"("scale":"8")", R"("scale":"8.0")")},
      {"real out of range", Replace(good, R"("scale":"8")", R"("scale":"1e400")")},
      {"mixed list", Replace(good, R"([3,3,2])", R"([3,"3",2])")},
      {"string not a name", Replace(good, R"("neox")", R"("Neox")")},
      {"unknown part", Replace(good, R"("part":"block_scales")", R"("part":"scales")")},
      {"experts false", Replace(good, R"({"experts":true,)", R"({"experts":false,)")},
      {"weights unsorted", Replace(good, R"("role":"k","tensor":"blk.0.attn_k.weight")",
                                   R"("role":"r","tensor":"blk.0.attn_k.weight")")},
      {"tap past the layers",
       Replace(good, R"("layer":1,"name":"features")", R"("layer":2,"name":"features")")},
      {"read of no tap", Replace(good, R"("name":"post_norm","stage":"target")",
                                 R"("name":"posts","stage":"target")")},
      {"read of itself",
       Replace(good, R"("name":"kv","stage":"target")", R"("name":"kv","stage":"assistant")")},
      {"streams without mixing",
       Replace(good, R"("streams":1,"width":32)", R"("streams":2,"width":32)")},
      {"too many streams",
       Replace(good, R"("streams":2,"width":64)", R"("streams":17,"width":64)")},
      {"two targets", Replace(good, R"("role":"drafter")", R"("role":"target")")},
      {"stage name twice", Replace(good, R"("name":"assistant")", R"("name":"target")")},
      {"softcap zero", Replace(good, R"("softcap":"30")", R"("softcap":"0")")},
      {"side layer past",
       Replace(good, R"("layers":[0],"name":"ngram")", R"("layers":[2],"name":"ngram")")},
      {"escape", Replace(good, R"("token_embd.weight")", R"("token\"embd.weight")")},
      // -0 compares equal to 0 but would be a second encoding and digest.
      {"negative zero", Replace(good, R"("scale":"8")", R"("scale":"-0")")},
      {"negative zero listed", Replace(good, R"(["0.5","-2.25"])", R"(["-0","-2.25"])")},
      {"integer -0", Replace(good, R"("used":2)", R"("used":-0)")},
      {"not a number", Replace(good, R"(["0.5","-2.25"])", R"(["nan","-2.25"])")},
      {"negative infinity", Replace(good, R"("scale":"8")", R"("scale":"-inf")")},
      {"exponent not shortest", Replace(good, R"("eps":"1e-06")", R"("eps":"1e-6")")},
      {"leading zero", Replace(good, R"("scale":"8")", R"("scale":"08")")},
      {"plus sign", Replace(good, R"("scale":"8")", R"("scale":"+8")")},
      {"hexadecimal", Replace(good, R"("scale":"8")", R"("scale":"0x8")")},
      {"empty string", Replace(good, R"("neox")", R"("")")},
      {"key not a name", Replace(good, R"("qk_norm":false)", R"("qk-norm":false)")},
      // A ninth level: a list inside a list parameter.
      {"nesting past eight", Replace(good, R"([3,3,2])", R"([[3],3,2])")},
      {"final norm tap at another layer",
       Replace(good, R"("layer":0,"name":"post_norm")", R"("layer":1,"name":"post_norm")")},
      {"reads unsorted", Replace(good,
                                 R"({"kind":"tap","name":"post_norm","stage":"target"},)"
                                 R"({"kind":"state","name":"kv","stage":"target"})",
                                 R"({"kind":"state","name":"kv","stage":"target"},)"
                                 R"({"kind":"tap","name":"post_norm","stage":"target"})")},
      {"kind not dotted names",
       Replace(good, R"("kind":"head.linear")", R"("kind":"head..linear")")},
      {"stage name not a name", Replace(good, R"("name":"assistant")", R"("name":"Assistant")")},
      {"data after", good + "{}\n"},
  };
  for (const auto& [what, text] : bad) {
    const auto parsed = FromJson(text);
    EXPECT_FALSE(parsed.has_value()) << what;
  }
  EXPECT_FALSE(FromJson(std::string(kMaxSpecBytes + 1, ' ')).has_value());
  // A newer spec is refused for its version, whatever keys it holds.
  const auto newer = FromJson(Replace(Replace(good, R"({"pipeline":)", R"({"extra":1,"pipeline":)"),
                                      R"("version":1})", R"("version":2})"));
  ASSERT_FALSE(newer.has_value());
  EXPECT_TRUE(newer.error().starts_with("version")) << newer.error();
  // Validate's own rules on built specs.
  ModelSpec empty_reals = Fixture();
  empty_reals.stages[0].layers[0].components[1].params[0].value = std::vector<double>{};
  EXPECT_FALSE(Validate(empty_reals).has_value());
  ModelSpec nan = Fixture();
  nan.stages[0].heads.softcap = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(Validate(nan).has_value());
  ModelSpec unsorted = Fixture();
  std::ranges::reverse(unsorted.stages[0].taps);
  EXPECT_FALSE(Validate(unsorted).has_value());
  ModelSpec unsorted_folds = Fixture();
  unsorted_folds.stages[1].folds = {"ssm.a_neg_exp", "norm.plus_one"};
  EXPECT_FALSE(Validate(unsorted_folds).has_value());
  Canonicalize(unsorted_folds);
  EXPECT_TRUE(Validate(unsorted_folds).has_value());
  ModelSpec uncatalogued = Fixture();
  uncatalogued.stages[1].folds = {"norm.times_two"};
  EXPECT_FALSE(Validate(uncatalogued).has_value());
  // Stages of one artifact carry that artifact's folds: the same list.
  ModelSpec one_artifact = Fixture();
  one_artifact.stages[1].artifact = one_artifact.stages[0].artifact;
  const auto differing = Validate(one_artifact);
  ASSERT_FALSE(differing.has_value());
  EXPECT_NE(differing.error().find("runs from the same artifact"), std::string::npos)
      << differing.error();
  one_artifact.stages[1].folds = one_artifact.stages[0].folds;
  EXPECT_TRUE(Validate(one_artifact).has_value()) << Validate(one_artifact).error();
  ModelSpec negative_zero = Fixture();
  negative_zero.stages[0].embedding->params[0].value = -0.0;
  EXPECT_FALSE(Validate(negative_zero).has_value());
  ModelSpec negative_zero_listed = Fixture();
  negative_zero_listed.stages[0].layers[0].components[1].params[0].value =
      std::vector<double>{0.5, -0.0};
  EXPECT_FALSE(Validate(negative_zero_listed).has_value());
}

// A binding's tensor is its holding stage's: the reading stage's own, or
// the stage WeightBinding::stage names, whose artifact and folds it has.
TEST(SpecTest, ABindingsTensorIsItsHoldingStages) {
  const ModelSpec spec = Fixture();
  const Stage& target = spec.stages[0];
  const Stage& drafter = spec.stages[1];
  ASSERT_EQ(target.name, "target");
  ASSERT_EQ(drafter.name, "assistant");
  const WeightBinding own = W("weight", "blk.0.attn_norm.weight");
  WeightBinding shared = W("table", "token_embd.weight");
  shared.stage = "target";
  EXPECT_EQ(HoldingStage(spec, drafter, own), &drafter);
  const Stage* holder = HoldingStage(spec, drafter, shared);
  ASSERT_EQ(holder, &target);
  EXPECT_EQ(holder->artifact, 0U);
  EXPECT_EQ(holder->folds, std::vector<std::string>{"norm.plus_one"});
  EXPECT_TRUE(drafter.folds.empty());
  WeightBinding dangling = shared;
  dangling.stage = "nowhere";
  EXPECT_EQ(HoldingStage(spec, drafter, dangling), nullptr);
}

TEST(SpecTest, CanonicalEdgesRoundTrip) {
  // Reals at the edges of their text, a name that reads like a number's
  // spelling, and the integer extremes: each one encoding, read back.
  ModelSpec spec = Fixture();
  std::vector<Param>& params = spec.stages[0].layers[0].components[0].params;
  params.push_back({"big", std::numeric_limits<double>::max()});
  params.push_back({"huge", std::numeric_limits<std::int64_t>::min()});
  params.push_back({"name_nan", std::string("nan")});
  params.push_back({"subnormal", std::numeric_limits<double>::denorm_min()});
  params.push_back({"tenth", 0.1});
  params.push_back({"zero", 0.0});
  params.push_back({"empty", std::vector<std::int64_t>{}});
  Canonicalize(spec);
  ASSERT_TRUE(Validate(spec).has_value()) << Validate(spec).error();
  const std::string text = ToJson(spec);
  EXPECT_NE(text.find(R"("big":"1.7976931348623157e+308")"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("huge":-9223372036854775808)"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("subnormal":"5e-324")"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("tenth":"0.1")"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("zero":"0")"), std::string::npos) << text;
  EXPECT_NE(text.find(R"("empty":[])"), std::string::npos) << text;
  auto back = FromJson(text);
  ASSERT_TRUE(back.has_value()) << back.error();
  EXPECT_EQ(*back, spec);
  EXPECT_EQ(ToJson(*back), text);
  // "nan" is a name, not a real.
  EXPECT_EQ(back->stages[0].layers[0].components[0].Find("name_nan")->value,
            ParamValue(std::string("nan")));
}

TEST(SpecTest, BoundDigestCarriesTheArtifacts) {
  const ModelSpec spec = Fixture();
  const std::array<std::string_view, 2> a = {"aaaa", "bbbb"};
  const std::array<std::string_view, 2> b = {"aaaa", "cccc"};
  const auto da = BoundDigest(spec, a);
  const auto db = BoundDigest(spec, b);
  ASSERT_TRUE(da.has_value() && db.has_value());
  EXPECT_NE(*da, *db);
  EXPECT_NE(*da, spec.Digest());
  EXPECT_EQ(*da, *BoundDigest(spec, a));
  // The drafter's artifact 1 must be bound, and IDs are not empty.
  const std::array<std::string_view, 1> one = {"aaaa"};
  EXPECT_FALSE(BoundDigest(spec, one).has_value());
  const std::array<std::string_view, 2> blank = {"aaaa", ""};
  EXPECT_FALSE(BoundDigest(spec, blank).has_value());
  // Length-prefixed: moving bytes between IDs is another binding.
  const std::array<std::string_view, 2> shifted = {"aaaab", "bbb"};
  EXPECT_NE(*BoundDigest(spec, shifted), *da);
  // A spec Validate refuses (here unsorted, so not its canonical twin's
  // digest) binds nothing.
  ModelSpec unsorted = spec;
  std::ranges::reverse(unsorted.stages[0].taps);
  EXPECT_FALSE(BoundDigest(unsorted, a).has_value());
}

// ---------------------------------------------------------------- mappings

TEST(MappingTest, CompiledMappingsAreValid) {
  ASSERT_FALSE(Mappings().empty());
  for (const Mapping* m : Mappings()) {
    const auto ok = ValidateMapping(*m);
    EXPECT_TRUE(ok.has_value()) << m->architecture << ": " << (ok ? "" : ok.error());
    for (const auto container : m->containers)
      EXPECT_EQ(FindMapping(m->architecture, container, m->version), m);
  }
  EXPECT_EQ(FindMapping("gemma9"), nullptr);
  EXPECT_EQ(FindMapping("gemma4-assistant")->role, StageRole::kDrafter);
  EXPECT_EQ(FindFold("norm.plus_one")->name, "norm.plus_one");
  EXPECT_EQ(FindFold("norm.times_two"), nullptr);
}

TEST(MappingTest, Gemma4AndQwen38UseOneCanonicalMappingWithMoveStableDialects) {
  const auto check_canonical = [&](const Mapping& mapping,
                                   std::span<const std::string_view> expected_containers) {
    EXPECT_EQ(std::ranges::count_if(Mappings(),
                                    [&](const Mapping* candidate) {
                                      return candidate->architecture == mapping.architecture;
                                    }),
              1);
    EXPECT_EQ(mapping.containers.size(), expected_containers.size());
    EXPECT_TRUE(std::ranges::equal(mapping.containers, expected_containers));
    for (const auto container : expected_containers)
      EXPECT_EQ(FindMapping(mapping.architecture, container, mapping.version), &mapping);
    for (const SourceDialect& dialect : mapping.dialects) {
      auto selected = ResolveSourceMapping(mapping, dialect.architecture, dialect.container);
      ASSERT_TRUE(selected) << dialect.architecture << "/" << dialect.container << ": "
                            << selected.error();
      EXPECT_EQ(selected->mapping.architecture, mapping.architecture);
      EXPECT_EQ(selected->mapping.version, mapping.version);
      EXPECT_EQ(selected->mapping.extended_components,
                dialect.extended_components.value_or(mapping.extended_components));
      if (mapping.architecture == "gemma4" && dialect.container == "gguf") {
        EXPECT_TRUE(selected->mapping.context_key.empty());
        EXPECT_TRUE(selected->mapping.key_prefix.empty());
        EXPECT_EQ(KeyPrefix(selected->mapping), mapping.architecture);
      }
      if (mapping.architecture == "qwen4exp")
        EXPECT_EQ(selected->mapping.context_key.empty(), dialect.container == "gguf");
      if (mapping.architecture == "qwen4exp" && dialect.container == "gguf") {
        EXPECT_TRUE(selected->mapping.key_prefix.empty());
        EXPECT_EQ(KeyPrefix(selected->mapping), mapping.architecture);
      }
      if (mapping.architecture == "qwen4exp-mtp")
        EXPECT_TRUE(selected->mapping.context_key.empty());
      EXPECT_TRUE(std::ranges::contains(selected->mapping.containers, dialect.container));
      EXPECT_TRUE(
          dialect.architecture == mapping.architecture ||
          std::ranges::contains(selected->mapping.source_architectures, dialect.architecture));
      EXPECT_TRUE(ValidateMapping(selected->mapping));
      EXPECT_EQ(selected->mapping.slots.size(), mapping.slots.size());
      for (std::size_t i = 0; i < mapping.slots.size(); ++i) {
        EXPECT_EQ(selected->mapping.slots[i].slot, mapping.slots[i].slot);
        EXPECT_EQ(selected->mapping.slots[i].site, mapping.slots[i].site);
        EXPECT_EQ(selected->mapping.slots[i].kind, mapping.slots[i].kind);
      }
      if (mapping.architecture == "qwen4exp" && dialect.container != "gguf") {
        EXPECT_TRUE(selected->mapping.row_indices.empty());
        const auto native_ngram =
            std::ranges::find(selected->mapping.slots, "ngram", &SlotRule::slot);
        ASSERT_NE(native_ngram, selected->mapping.slots.end());
        EXPECT_EQ(native_ngram->layers_key, "ple.layers");
        EXPECT_EQ(native_ngram->layers_alias, "ple.layer_ids");
        EXPECT_EQ(native_ngram->alias_index_base, 1);
        const auto native_ple = std::ranges::find(selected->mapping.slots, "ple", &SlotRule::slot);
        ASSERT_NE(native_ple, selected->mapping.slots.end());
        EXPECT_EQ(native_ple->layers_key, "ple.layers");
        EXPECT_EQ(native_ple->layers_alias, "ple.layer_ids");
        EXPECT_EQ(native_ple->alias_index_base, 1);
      } else if (mapping.architecture == "qwen4exp" && dialect.container == "gguf") {
        EXPECT_FALSE(selected->mapping.row_indices.empty());
      }
      for (const ParamRule& param : selected->mapping.params)
        EXPECT_TRUE(std::ranges::any_of(mapping.params,
                                        [&](const ParamRule& canonical) {
                                          return canonical.slot == param.slot &&
                                                 canonical.param == param.param;
                                        }))
            << dialect.architecture << "/" << dialect.container << " " << param.slot << "."
            << param.param;
      if (!selected->slots.empty())
        EXPECT_EQ(selected->mapping.slots.data(), selected->slots.data());
      if (!selected->drafts.empty()) {
        ASSERT_EQ(selected->drafts.size(), 1U);
        EXPECT_EQ(selected->mapping.draft, &selected->drafts.front());
        EXPECT_EQ(selected->mapping.draft->values.data(), dialect.draft_values.data());
      }
      auto moved = std::move(*selected);
      EXPECT_TRUE(moved.slots.empty() || moved.mapping.slots.data() == moved.slots.data());
      if (!moved.drafts.empty()) {
        ASSERT_EQ(moved.mapping.draft, &moved.drafts.front());
        EXPECT_EQ(moved.mapping.draft->values.data(), dialect.draft_values.data());
      }
      ResolvedMapping assigned(mapping);
      assigned = std::move(moved);
      EXPECT_TRUE(assigned.slots.empty() || assigned.mapping.slots.data() == assigned.slots.data());
      if (!assigned.drafts.empty()) {
        ASSERT_EQ(assigned.mapping.draft, &assigned.drafts.front());
        EXPECT_EQ(assigned.mapping.draft->values.data(), dialect.draft_values.data());
      }
    }
  };

  const auto& gemma4 = mappings::Gemma4Mapping();
  const auto& qwen = mappings::Qwen38Mapping();
  const auto& mtp = mappings::Qwen38MtpMapping();
  check_canonical(gemma4, gemma4.containers);
  check_canonical(qwen, qwen.containers);
  check_canonical(mtp, mtp.containers);
  EXPECT_EQ(&mappings::Qwen38GgufMapping(), &qwen);
  EXPECT_EQ(&mappings::Qwen38NativeMapping(), &qwen);
  EXPECT_EQ(&mappings::Qwen38MtpNativeMapping(), &mtp);
  EXPECT_EQ(FindMapping("gemma4_text", "safetensors"), &gemma4);
  EXPECT_EQ(FindMapping("gemma4_unified", "safetensors"), &gemma4);
  EXPECT_EQ(FindMapping("gemma4_unified_text", "safetensors"), &gemma4);
  EXPECT_EQ(FindMapping("gemma4_unified", "mlx"), &gemma4);
  EXPECT_EQ(FindMapping("gemma4_unified", "exl3"), &gemma4);
  EXPECT_EQ(FindMapping("qwen3_8_flash_next", "mlx"), &qwen);
  EXPECT_EQ(FindMapping("qwen4_exp", "safetensors"), &qwen);
  EXPECT_EQ(FindMapping("qwen4exp-mtp", "mlx"), &mtp);
  EXPECT_EQ(FindMapping("qwen4exp-mtp", "gguf"), &mtp);

  const auto canonical_mtp = ResolveSourceMapping(mtp, "qwen4exp-mtp", "safetensors");
  const auto alias_mtp = ResolveSourceMapping(mtp, "qwen3_8_flash_next", "safetensors");
  ASSERT_TRUE(canonical_mtp);
  ASSERT_TRUE(alias_mtp);
  for (const auto* selected : {&*canonical_mtp, &*alias_mtp}) {
    EXPECT_TRUE(std::ranges::any_of(selected->mapping.tensors, [](const TensorRule& rule) {
      return rule.pattern == "blk.{layer}.ffn_gate_up_exps.weight";
    }));
    EXPECT_FALSE(std::ranges::any_of(selected->mapping.tensors, [](const TensorRule& rule) {
      return rule.pattern == "blk.{layer}.ffn_gate_up_exps.codes";
    }));
  }

  const auto gguf = PolicyRules(qwen, {"qwen4exp", "gguf"});
  const auto native = PolicyRules(qwen, {"qwen3_8_flash_next", "safetensors"});
  const auto mlx = PolicyRules(qwen, {"qwen4exp", "mlx"});
  ASSERT_TRUE(gguf);
  ASSERT_TRUE(native);
  ASSERT_TRUE(mlx);
  ASSERT_FALSE(gguf->empty());
  ASSERT_FALSE(native->empty());
  ASSERT_EQ(mlx->size(), 2U);
  EXPECT_NE(gguf->front().gate, native->front().gate);
  EXPECT_EQ(native->front().text, qwen.policies.front().text);
  EXPECT_TRUE(std::ranges::all_of(*gguf, &PolicyRule::common_read));
  EXPECT_TRUE(std::ranges::all_of(*native, &PolicyRule::common_read));
  EXPECT_TRUE(std::ranges::all_of(*mlx, &PolicyRule::common_read));
  EXPECT_EQ((*mlx)[1].text, "max_decode_rows 16\n");
  EXPECT_FALSE((*mlx)[1].text.contains("owner_row_invariant"));
  EXPECT_TRUE(PolicyRules(qwen, {{}, "safetensors"}));
  EXPECT_FALSE(PolicyRules(qwen, {"qwen4exp", {}}));

  auto ambiguous_policy_mapping = qwen;
  std::array ambiguous_policy_dialects{qwen.dialects[1], qwen.dialects[2]};
  for (auto& dialect : ambiguous_policy_dialects) dialect.container = "safetensors";
  ambiguous_policy_dialects[0].policies = native.value();
  ambiguous_policy_dialects[1].policies = {};
  ambiguous_policy_mapping.dialects = ambiguous_policy_dialects;
  EXPECT_FALSE(PolicyRules(ambiguous_policy_mapping, {{}, "safetensors"}));

  auto bad_alias_mapping = qwen;
  auto bad_alias_dialect = qwen.dialects[1];
  const auto expert_alias =
      std::ranges::find_if(bad_alias_dialect.tensor_aliases, [](const TensorAlias& alias) {
        return alias.source.contains("{layer}") && alias.source.contains("{expert}");
      });
  ASSERT_NE(expert_alias, bad_alias_dialect.tensor_aliases.end());
  const TensorAlias bad_order{.source = "model.layers.{expert}.mlp.{layer}.gate_proj.weight",
                              .canonical = expert_alias->canonical};
  const std::array bad_aliases{bad_order};
  bad_alias_dialect.tensor_aliases = bad_aliases;
  bad_alias_mapping.dialects = std::span(&bad_alias_dialect, 1);
  EXPECT_FALSE(ResolveSourceMapping(bad_alias_mapping, bad_alias_dialect.architecture,
                                    bad_alias_dialect.container));
}

TEST(MappingTest, SourceIntervalsDeriveAndValidateExplicitLayerSchedules) {
  auto mapping = mappings::Gemma2Mapping();
  mapping.layer_type_interval_key = "full_attention_interval";
  mapping.layer_type_key = "explicit_types";
  const std::array codes{LayerTypeCode{.value = 0, .type = 'l'},
                         LayerTypeCode{.value = 1, .type = 'g'}};
  mapping.layer_type_codes = codes;
  ASSERT_TRUE(ValidateMapping(mapping));
  auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  values.push_back({"gemma2.full_attention_interval", std::int64_t{3}});
  auto model = Synthesize(mapping, test_support::Gemma2Source(), values);
  ASSERT_TRUE(model) << model.error();
  std::vector<std::int64_t> types;
  for (std::size_t layer = 0; layer < model->stages.front().layers.size(); ++layer) {
    const bool full = (layer + 1) % 3 == 0;
    types.push_back(full ? 1 : 0);
    const auto& attention = model->stages.front().layers[layer].components.front();
    EXPECT_EQ(std::get<std::int64_t>(attention.Find("window")->value) == 0, full);
  }
  values.push_back({"gemma2.explicit_types", types});
  EXPECT_TRUE(Synthesize(mapping, test_support::Gemma2Source(), values));
  types.front() = 1;
  values.back().value = types;
  EXPECT_FALSE(Synthesize(mapping, test_support::Gemma2Source(), values));
  values.pop_back();
  values.back().value = std::int64_t{0};
  EXPECT_FALSE(Synthesize(mapping, test_support::Gemma2Source(), values));
}

// A looped stage (D-141): stored layers [6, 12) of a 26-layer checkpoint
// run three passes, 38 visits. Each visit is a stage layer with its own
// state that binds its stored layer's tensors, the same tensors every pass.
TEST(MappingTest, LayerScheduleUnrollsLoopedLayersOverSharedWeights) {
  auto mapping = mappings::Gemma2Mapping();
  mapping.schedule = {.loop_start_key = "loop.core_start",
                      .loop_end_key = "loop.core_end",
                      .passes_key = "loop.num_passes"};
  ASSERT_TRUE(ValidateMapping(mapping));
  const auto source = test_support::Gemma2Source();
  auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  auto flat = Synthesize(mapping, source, values);
  ASSERT_TRUE(flat) << flat.error();  // no loop keys: the identity schedule
  const auto& stored = flat->stages.front().layers;
  ASSERT_EQ(stored.size(), 26U);
  auto looped_values = values;
  looped_values.push_back({"gemma2.loop.core_start", std::int64_t{6}});
  looped_values.push_back({"gemma2.loop.core_end", std::int64_t{12}});
  looped_values.push_back({"gemma2.loop.num_passes", std::int64_t{3}});
  auto looped = Synthesize(mapping, source, looped_values);
  ASSERT_TRUE(looped) << looped.error();
  const auto& visits = looped->stages.front().layers;
  ASSERT_EQ(visits.size(), 26U + 2U * 6U);
  std::vector<std::uint32_t> layer_of;
  for (std::uint32_t l = 0; l < 6; ++l) layer_of.push_back(l);
  for (int pass = 0; pass < 3; ++pass)
    for (std::uint32_t l = 6; l < 12; ++l) layer_of.push_back(l);
  for (std::uint32_t l = 12; l < 26; ++l) layer_of.push_back(l);
  ASSERT_EQ(layer_of.size(), visits.size());
  // Every visit is its stored layer: the same components, parameters and
  // tensors (weights bound once: a binding names a tensor, not a visit).
  for (std::size_t v = 0; v < visits.size(); ++v) EXPECT_EQ(visits[v], stored[layer_of[v]]) << v;
  // The tensors are the checkpoint's, each bound at least once.
  ASSERT_TRUE(components::ValidateSpec(*looped, source.tensors));
  // The state is per visit: each stage layer its own K and V.
  const auto flat_layout = test_support::StageLayoutUniform(*flat, 0, 4096, 16, 256);
  const auto layout = test_support::StageLayoutUniform(*looped, 0, 4096, 16, 256);
  ASSERT_TRUE(flat_layout && layout);
  std::vector<std::size_t> per_visit(visits.size(), 0);
  std::set<std::pair<std::uint64_t, std::uint64_t>> ranges;
  for (const auto& item : layout->items) {
    ASSERT_LT(item.layer, visits.size());
    ++per_visit[item.layer];
    EXPECT_TRUE(ranges.emplace(item.offset, item.bytes).second) << "visits share state bytes";
  }
  for (std::size_t v = 0; v < visits.size(); ++v) EXPECT_EQ(per_visit[v], 2U) << v;
  EXPECT_EQ(layout->items.size(), flat_layout->items.size() + 2U * 6U * 2U);

  // The general form: a list of each visit's stored layer.
  auto listed = mapping;
  listed.schedule = {.visits_key = "loop.visits"};
  ASSERT_TRUE(ValidateMapping(listed));
  auto listed_values = values;
  std::vector<std::int64_t> list(layer_of.begin(), layer_of.end());
  listed_values.push_back({"gemma2.loop.visits", list});
  auto by_list = Synthesize(listed, source, listed_values);
  ASSERT_TRUE(by_list) << by_list.error();
  EXPECT_EQ(by_list->stages.front().layers, visits);
}

// The pass and visit as data: a slot only from a later pass (a looped
// layer's message gate), and a parameter that is the visit's pass.
TEST(MappingTest, LayerSchedulePassesGateSlotsAndParameters) {
  auto base = mappings::Gemma2Mapping();
  std::vector<SlotRule> slots(base.slots.begin(), base.slots.end());
  slots.push_back({.slot = "message", .site = Site::kLayer, .kind = "norm.rms", .from_pass = 1});
  std::vector<TensorRule> tensors(base.tensors.begin(), base.tensors.end());
  tensors.push_back(
      {.pattern = "blk.{layer}.message_norm.weight", .slot = "message", .role = "weight"});
  std::vector<ParamRule> params(base.params.begin(), base.params.end());
  params.push_back({.slot = "message",
                    .param = "pass",
                    .transform = Transform::kIndex,
                    .value = {.text = "pass"}});
  params.push_back({.slot = "message",
                    .param = "visit",
                    .transform = Transform::kIndex,
                    .value = {.text = "visit"}});
  params.push_back({.slot = "message",
                    .param = "stored",
                    .transform = Transform::kIndex,
                    .value = {.text = "layer"}});
  params.push_back({.slot = "message",
                    .param = "passes",
                    .transform = Transform::kIndex,
                    .value = {.text = "passes"}});
  auto mapping = base;
  mapping.slots = slots;
  mapping.tensors = tensors;
  mapping.params = params;
  mapping.schedule = {.loop_start_key = "loop.core_start",
                      .loop_end_key = "loop.core_end",
                      .passes_key = "loop.num_passes"};
  ASSERT_TRUE(ValidateMapping(mapping)) << ValidateMapping(mapping).error();
  auto source = test_support::Gemma2Source();
  const auto norm =
      std::ranges::find(source.tensors, "blk.0.attn_norm.weight", &SourceTensor::name);
  ASSERT_NE(norm, source.tensors.end());
  const auto format = norm->format;
  for (std::uint32_t l = 6; l < 12; ++l)
    source.tensors.push_back(
        {.name = std::format("blk.{}.message_norm.weight", l), .format = format});
  auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  values.push_back({"gemma2.loop.core_start", std::int64_t{6}});
  values.push_back({"gemma2.loop.core_end", std::int64_t{12}});
  values.push_back({"gemma2.loop.num_passes", std::int64_t{3}});
  auto model = Synthesize(mapping, source, values);
  ASSERT_TRUE(model) << model.error();
  const auto& layers = model->stages.front().layers;
  ASSERT_EQ(layers.size(), 38U);
  for (std::uint32_t v = 0; v < layers.size(); ++v) {
    const auto message = std::ranges::find_if(layers[v].components, [](const ComponentRef& c) {
      return c.weights.size() == 1 && c.weights[0].tensor.ends_with(".message_norm.weight");
    });
    const bool looped = v >= 6 && v < 24;
    const std::int64_t pass = looped ? (v - 6) / 6 : 0;
    ASSERT_EQ(message != layers[v].components.end(), pass >= 1) << v;
    if (pass == 0) continue;
    const std::int64_t stored = 6 + (v - 6) % 6;
    EXPECT_EQ(std::get<std::int64_t>(message->Find("pass")->value), pass);
    EXPECT_EQ(std::get<std::int64_t>(message->Find("visit")->value), std::int64_t{v});
    EXPECT_EQ(std::get<std::int64_t>(message->Find("stored")->value), stored);
    EXPECT_EQ(std::get<std::int64_t>(message->Find("passes")->value), 3);
    ASSERT_EQ(message->weights.size(), 1U);
    EXPECT_EQ(message->weights[0].tensor, std::format("blk.{}.message_norm.weight", stored));
  }
  // A later pass's tensor at a stored layer outside the loop has no visit
  // that reads it: refused, not dropped.
  auto stray = source;
  stray.tensors.push_back({.name = "blk.2.message_norm.weight", .format = format});
  EXPECT_FALSE(Synthesize(mapping, stray, values));
  // A pass or an index needs a schedule, a layer slot and an index name.
  auto unscheduled = mapping;
  unscheduled.schedule = {};
  EXPECT_FALSE(ValidateMapping(unscheduled));
  auto bad_index = params;
  bad_index.back().value.text = "token";
  auto bad = mapping;
  bad.params = bad_index;
  EXPECT_FALSE(ValidateMapping(bad));
  bad_index.back() = {.slot = "embedding",
                      .param = "pass",
                      .transform = Transform::kIndex,
                      .value = {.text = "pass"}};
  bad.params = bad_index;
  EXPECT_FALSE(ValidateMapping(bad));
}

// A schedule that is not one: refused at the mapping or the source.
TEST(MappingTest, InconsistentLayerSchedulesAreRefused) {
  auto mapping = mappings::Gemma2Mapping();
  mapping.schedule = {.loop_start_key = "loop.core_start",
                      .loop_end_key = "loop.core_end",
                      .passes_key = "loop.num_passes",
                      .visits_key = "loop.visits"};
  ASSERT_TRUE(ValidateMapping(mapping));
  // A loop without all its keys, or a key twice, or the layer count's.
  auto partial = mapping;
  partial.schedule.passes_key = {};
  EXPECT_FALSE(ValidateMapping(partial));
  auto twice = mapping;
  twice.schedule.loop_end_key = "loop.core_start";
  EXPECT_FALSE(ValidateMapping(twice));
  auto count = mapping;
  count.schedule.visits_key = mapping.layer_count_key;
  EXPECT_FALSE(ValidateMapping(count));

  const auto source = test_support::Gemma2Source();
  const auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  const auto with = [&](std::vector<SourceValue> extra) {
    auto v = values;
    for (auto& e : extra) {
      e.key = std::format("gemma2.{}", e.key);
      v.push_back(std::move(e));
    }
    return Synthesize(mapping, source, v);
  };
  const auto loop = [](std::int64_t start, std::int64_t end, std::int64_t passes) {
    return std::vector<SourceValue>{
        {"loop.core_start", start}, {"loop.core_end", end}, {"loop.num_passes", passes}};
  };
  EXPECT_TRUE(with(loop(6, 12, 3)));
  EXPECT_TRUE(with(loop(0, 26, 1)));     // one pass: the identity
  EXPECT_FALSE(with(loop(12, 6, 3)));    // ends before it starts
  EXPECT_FALSE(with(loop(6, 6, 3)));     // no layer
  EXPECT_FALSE(with(loop(6, 27, 3)));    // past the stored layers
  EXPECT_FALSE(with(loop(-1, 12, 3)));   // before them
  EXPECT_FALSE(with(loop(6, 12, 0)));    // no pass
  EXPECT_FALSE(with(loop(0, 26, 200)));  // past kMaxLayers visits
  EXPECT_FALSE(with({{"loop.core_start", std::int64_t{6}}, {"loop.num_passes", std::int64_t{3}}}));
  EXPECT_FALSE(with({{"loop.core_start", 6.0},
                     {"loop.core_end", std::int64_t{12}},
                     {"loop.num_passes", std::int64_t{3}}}));  // not an integer
  std::vector<std::int64_t> all(26);
  std::iota(all.begin(), all.end(), 0);
  EXPECT_TRUE(with({{"loop.visits", all}}));
  auto unvisited = all;
  unvisited.erase(unvisited.begin() + 4);
  EXPECT_FALSE(with({{"loop.visits", unvisited}}));  // stored layer 4 read by nothing
  auto past = all;
  past.push_back(26);
  EXPECT_FALSE(with({{"loop.visits", past}}));
  EXPECT_FALSE(with({{"loop.visits", std::vector<std::int64_t>{}}}));
  auto both = loop(6, 12, 3);
  both.push_back({"loop.visits", all});
  EXPECT_FALSE(with(both));  // a list beside a loop
}

TEST(MappingTest, ExplicitFlagsSupplyTheScheduleWhenIntervalIsAbsent) {
  auto mapping = mappings::Gemma2Mapping();
  mapping.layer_type_interval_key = "full_attention_interval";
  mapping.layer_flags_key = "full_attention_flags";
  mapping.layer_flag_type = 'g';
  auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  const auto source = test_support::Gemma2Source();
  auto original = Synthesize(mapping, source, values);
  ASSERT_TRUE(original) << original.error();
  std::vector<std::int64_t> flags(original->stages.front().layers.size());
  for (std::size_t layer = 0; layer < flags.size(); ++layer) flags[layer] = (layer + 1) % 3 == 0;
  values.push_back({"gemma2.full_attention_flags", flags});
  auto model = Synthesize(mapping, source, values);
  ASSERT_TRUE(model) << model.error();
  for (std::size_t layer = 0; layer < flags.size(); ++layer) {
    const auto& attention = model->stages.front().layers[layer].components.front();
    EXPECT_EQ(std::get<std::int64_t>(attention.Find("window")->value) == 0, flags[layer] != 0);
  }
  values.push_back({"gemma2.full_attention_interval", std::int64_t{3}});
  EXPECT_TRUE(Synthesize(mapping, source, values));
  values.back().value = std::int64_t{4};
  EXPECT_FALSE(Synthesize(mapping, source, values));
}

// A container's form of a canonical table is an overlay by rule identity
// (spec/mappings/rules.h): edits by slot, role and part (slot, parameter
// and key), in order, then the container's own rules.
constexpr std::array kOverlayBase{
    TensorRule{.pattern = "a.weight", .slot = "s", .role = "a"},
    TensorRule{.pattern = "b.codes", .slot = "s", .role = "b", .part = format::PartRole::kCodes},
    TensorRule{
        .pattern = "b.scales", .slot = "s", .role = "b", .part = format::PartRole::kBlockScales},
};
constexpr std::array kOverlayEdits{
    mappings::TensorEdit{
        .slot = "s", .role = "b", .part = format::PartRole::kBlockScales, .drop = true},
    mappings::TensorEdit{.slot = "s",
                         .role = "b",
                         .part = format::PartRole::kCodes,
                         .pattern = "b.weight",
                         .optional = true,
                         .any_part = true},
};
constexpr std::array kOverlayExtra{TensorRule{.pattern = "c.weight", .slot = "s", .role = "c"}};
constexpr auto kOverlaid = mappings::Overlay<kOverlayBase, kOverlayEdits, kOverlayExtra>();
constexpr std::array kParamBase{
    mappings::FromKey("x", "eps", "e", ValueType::kReal),
    mappings::FromKey("y", "eps", "e", ValueType::kReal),
    mappings::FromKey("y", "rows", "r", ValueType::kInt),
    mappings::Int("y", "rows", 4),
    mappings::Flag("y", "gone", true),
};
constexpr std::array kParamEdits{
    mappings::ParamEdit{.param = "eps", .transform = Transform::kFloat32},
    mappings::ParamEdit{.slot = "y",
                        .param = "rows",
                        .key = "r",
                        .optional = true,
                        .then = mappings::Int("y", "rows", 8)},
    mappings::ParamEdit{.slot = "y", .param = "gone", .drop = true},
};
constexpr auto kParamOverlaid =
    mappings::Overlay<kParamBase, kParamEdits, mappings::kNoParamRules>();
// A drafter's values inverted from forward rules: plain keys of its slots
// and the stage's, each once, a key required equal to one after it.
constexpr std::array kInvertSlots{
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"}};
constexpr std::array kInvertParams{
    mappings::FromKey(kStageSlot, "context", "context_length", ValueType::kInt),
    mappings::FromKey("attention", "heads", "head_count", ValueType::kInt),
    mappings::FromKey("attention", "scale", "key_length", ValueType::kReal, Transform::kRsqrt),
    mappings::FromKey("attention", "head_dim", "key_length", ValueType::kInt),
    mappings::FromKey("attention", "kv_heads", "head_count", ValueType::kInt),
    mappings::PerLayer("attention", "ratio", "ratios", ValueType::kInt),
    mappings::FromKey("attention", "mode", "llmp.fact", ValueType::kString),
    mappings::FromKey("other", "width", "other_width", ValueType::kInt),
};
constexpr std::array kInvertRequirements{
    ScalarRequirement{.key = "value_length", .equals_key = "key_length"}};
constexpr auto kInverted =
    mappings::InvertedValues<kInvertParams, kInvertSlots, kInvertRequirements>();

TEST(MappingTest, ContainerTablesAreOverlaysByRuleIdentity) {
  ASSERT_EQ(kOverlaid.size(), 3U);
  EXPECT_EQ(kOverlaid[0].pattern, "a.weight");
  EXPECT_EQ(kOverlaid[1].pattern, "b.weight");
  EXPECT_EQ(kOverlaid[1].part, format::PartRole::kCodes);
  EXPECT_TRUE(kOverlaid[1].optional);
  EXPECT_TRUE(kOverlaid[1].any_part);
  EXPECT_EQ(kOverlaid[2].pattern, "c.weight");
  ASSERT_EQ(kParamOverlaid.size(), 5U);
  EXPECT_EQ(kParamOverlaid[0].transform, Transform::kFloat32);  // every slot's eps
  EXPECT_EQ(kParamOverlaid[1].transform, Transform::kFloat32);
  EXPECT_TRUE(kParamOverlaid[2].optional);  // the keyed rows rule, then its insert
  EXPECT_EQ(kParamOverlaid[3].value.integer, 8);
  EXPECT_EQ(kParamOverlaid[4].value.integer, 4);  // the unkeyed rule is untouched
  EXPECT_TRUE(
      std::ranges::none_of(kParamOverlaid, [](const ParamRule& r) { return r.param == "gone"; }));

  ASSERT_EQ(kInverted.size(), 5U);
  EXPECT_EQ(kInverted[0].key, "context_length");
  EXPECT_EQ(kInverted[0].origin, ValueOrigin::kContext);
  EXPECT_EQ(kInverted[1].key, "head_count");
  EXPECT_EQ(kInverted[1].origin, ValueOrigin::kComponent);
  EXPECT_EQ(kInverted[1].kind, "attention.dense");
  EXPECT_EQ(kInverted[1].param, "heads");
  // A transformed rule is not its key's value; the plain rule after it is.
  EXPECT_EQ(kInverted[2].key, "key_length");
  EXPECT_EQ(kInverted[2].param, "head_dim");
  EXPECT_EQ(kInverted[3].key, "value_length");
  EXPECT_EQ(kInverted[3].param, "head_dim");
  EXPECT_EQ(kInverted[4].key, "ratios");
  EXPECT_TRUE(kInverted[4].list);
}

// Qwen3.8's MTP drafter extracts what its kept metadata may lack from its
// target's spec: the block's keys from the components that read them (its
// forward rules inverted), its own facts from its tensors.
TEST(MappingTest, Qwen38DrafterValuesInvertTheBlockRules) {
  const Mapping& mtp = mappings::Qwen38MtpMapping();
  ASSERT_FALSE(mtp.dialects.empty());
  const auto values = mtp.dialects.front().draft_values;
  std::vector<std::string_view> keys;
  for (const ValueRule& rule : values) {
    keys.push_back(rule.key);
    if (rule.origin != ValueOrigin::kComponent) continue;
    // Each from a component kind the drafter itself has.
    EXPECT_TRUE(std::ranges::any_of(mtp.slots, [&](const SlotRule& slot) {
      return slot.kind == rule.kind;
    })) << rule.key;
  }
  std::ranges::sort(keys);
  std::vector<std::string_view> expected{"attention.compress_ratios",
                                         "attention.head_count",
                                         "attention.head_count_kv",
                                         "attention.indexer.head_count",
                                         "attention.indexer.key_length",
                                         "attention.indexer.top_k",
                                         "attention.key_length",
                                         "attention.layer_norm_rms_epsilon",
                                         "attention.value_length",
                                         "block_count",
                                         "context_length",
                                         "draft_head_rows",
                                         "draft_vocab",
                                         "draft_vocab",
                                         "embedding_length",
                                         "expert_count",
                                         "expert_feed_forward_length",
                                         "expert_shared_feed_forward_length",
                                         "expert_used_count",
                                         "hyper_connection.count",
                                         "hyper_connection.low_rank",
                                         "llmp.qwen4exp.expert_scales",
                                         "llmp.qwen4exp.experts_stacked",
                                         "llmp.qwen4exp.indexer",
                                         "rope.dimension_count",
                                         "rope.dimension_sections",
                                         "rope.freq_base"};
  std::ranges::sort(expected);
  EXPECT_EQ(keys, expected);
}

TEST(MappingTest, InvalidMappingsAreRefused) {
  const Mapping& good = mappings::Gemma2Mapping();
  // Each policy rule's text: printable lines (the planner's own rules are
  // its), not empty, at most kMaxPolicyText bytes.
  const std::string long_text(kMaxPolicyText + 1, '\n');
  for (const std::string_view policy :
       {std::string_view("max_decode_rows 16"), std::string_view("disable x\n\t\n"),
        std::string_view(), std::string_view(long_text)}) {
    Mapping m = good;
    const std::array rules{PolicyRule{.text = "max_decode_rows 16\n"}, PolicyRule{.text = policy}};
    m.policies = rules;
    EXPECT_FALSE(ValidateMapping(m).has_value()) << policy;
  }
  // The lossy FP4 activations are the alias's opt-in alone (D-130): a
  // mapping's policy enabling them is refused, in the canonical text
  // planner::ToText writes (planner_test's ProductChoices pins it), also
  // past other choices; a disabled default-on choice is not. MXFP8
  // activations (G6a) are likewise the alias's choice, and a checkpoint's
  // declared W4A4 the artifact's per-linear fact the runtime reads.
  for (const std::string_view policy :
       {std::string_view("max_decode_rows 16\nproduct fp4_activations\n"),
        std::string_view("max_decode_rows 16\nvector_rows 16\nproduct declared_fp4_inputs\n"),
        std::string_view("max_decode_rows 16\nproduct d2r_experts\nproduct fp4_activations\n"
                         "no_product pair_glu\n"),
        std::string_view("max_decode_rows 16\nproduct mxfp8_activations\n"),
        std::string_view("max_decode_rows 16\nproduct d2r_experts\nproduct mxfp8_activations\n"
                         "no_product pair_glu\n"),
        // XM8c: the NVFP4 decode options no mapping may enable.
        std::string_view("max_decode_rows 16\nproduct nvfp4_int8_activations\n"),
        std::string_view("max_decode_rows 16\nproduct declared_fp4_decode\n")}) {
    Mapping m = good;
    const std::array rules{PolicyRule{.text = policy}};
    m.policies = rules;
    EXPECT_FALSE(ValidateMapping(m).has_value()) << policy;
  }
  {
    Mapping m = good;
    const std::array rules{PolicyRule{.text = "max_decode_rows 16\nproduct d2r_experts\n"}};
    m.policies = rules;
    EXPECT_TRUE(ValidateMapping(m).has_value());
  }
  const auto with_tensor = [&](TensorRule rule) {
    std::vector<TensorRule> rules(good.tensors.begin(), good.tensors.end());
    rules.push_back(rule);
    Mapping m = good;
    m.tensors = rules;
    return ValidateMapping(m).has_value();
  };
  EXPECT_FALSE(with_tensor({.pattern = "blk.{layer}.{layer}.x", .slot = "ffn", .role = "x"}));
  EXPECT_FALSE(with_tensor({.pattern = "token_{layer}.x", .slot = "embedding", .role = "x"}));
  EXPECT_FALSE(with_tensor({.pattern = "blk.{layer}.x", .slot = "nothing", .role = "x"}));
  EXPECT_FALSE(with_tensor({.pattern = "blk.{layer}.ffn_up.weight", .slot = "ffn", .role = "x"}));
  EXPECT_FALSE(with_tensor({.pattern = "blk.{layer}.y", .slot = "ffn", .role = "up"}));
  EXPECT_FALSE(with_tensor({.pattern = "blk.{layer}.y z", .slot = "ffn", .role = "y"}));
  const auto with_param = [&](ParamRule rule) {
    std::vector<ParamRule> rules(good.params.begin(), good.params.end());
    rules.push_back(rule);
    Mapping m = good;
    m.params = rules;
    return ValidateMapping(m).has_value();
  };
  EXPECT_TRUE(with_param({.slot = "ffn", .param = "extra", .key = "k", .type = ValueType::kInt}));
  EXPECT_FALSE(with_param({.slot = "ffn",
                           .param = "x",
                           .key = "k",
                           .type = ValueType::kInt,
                           .transform = Transform::kSqrt}));
  EXPECT_FALSE(with_param({.slot = "ffn", .param = "x", .layer_types = "z", .key = "k"}));
  EXPECT_FALSE(with_param({.slot = "final_norm", .param = "x", .layer_types = "l", .key = "k"}));
  EXPECT_FALSE(with_param({.slot = "stage", .param = "width", .key = "k"}));
  EXPECT_FALSE(with_param(
      {.slot = "ffn", .param = "x", .type = ValueType::kString, .value = {.text = "Bad"}}));
  EXPECT_FALSE(with_param(
      {.slot = "", .param = "x", .key = "k", .type = ValueType::kString, .value = {.text = "a"}}));
  Mapping folds = good;
  const std::array unknown = {FoldRule{.fold = "norm.times_two", .container = "gguf"}};
  folds.folds = unknown;
  EXPECT_FALSE(ValidateMapping(folds).has_value());
  Mapping types = good;
  types.layer_types = "lG";
  EXPECT_FALSE(ValidateMapping(types).has_value());
  const std::array slots = {SlotRule{.slot = "stage", .kind = "a.b"}};
  Mapping pseudo = good;
  pseudo.slots = slots;
  EXPECT_FALSE(ValidateMapping(pseudo).has_value());
  // Rules for one role and part split the layer types; none may bind a
  // layer type twice (no types: every type).
  const Mapping& g4 = mappings::Gemma4Mapping();
  // Its V bound at the local layers only (without the mapping's optional
  // global-layer V rule), then the rule under test.
  const auto with_g4_tensor = [&](TensorRule rule) {
    std::vector<TensorRule> rules;
    for (const TensorRule& t : g4.tensors) {
      if (t.slot != "attention" || t.role != "v" || t.layer_types != "g") rules.push_back(t);
    }
    rules.push_back(rule);
    Mapping m = g4;
    m.tensors = rules;
    return ValidateMapping(m).has_value();
  };
  EXPECT_TRUE(with_g4_tensor({.pattern = "blk.{layer}.attn_v_g.weight",
                              .slot = "attention",
                              .role = "v",
                              .layer_types = "g"}));
  EXPECT_FALSE(with_g4_tensor({.pattern = "blk.{layer}.attn_v_g.weight",
                               .slot = "attention",
                               .role = "v",
                               .layer_types = "lg"}));
  EXPECT_FALSE(
      with_g4_tensor({.pattern = "blk.{layer}.attn_v_g.weight", .slot = "attention", .role = "v"}));
  EXPECT_FALSE(with_tensor(
      {.pattern = "blk.{layer}.ffn_up_l.weight", .slot = "ffn", .role = "up", .layer_types = "l"}));
  // A second embedding, final norm or output only as the other gate's
  // alternative of a gated one.
  const auto with_slot = [&](const Mapping& base, std::vector<SlotRule> more) {
    std::vector<SlotRule> all(base.slots.begin(), base.slots.end());
    all.insert(all.end(), more.begin(), more.end());
    Mapping m = base;
    m.slots = all;
    return ValidateMapping(m).has_value();
  };
  EXPECT_FALSE(with_slot(
      good, {{.slot = "norm2", .site = Site::kFinalNorm, .kind = "norm.rms", .gate = "k"}}));
  Mapping gated = good;
  std::vector<SlotRule> gated_slots;
  for (SlotRule s : good.slots) {
    if (s.site == Site::kFinalNorm) s.gate = "k";
    gated_slots.push_back(s);
  }
  gated.slots = gated_slots;
  ASSERT_TRUE(ValidateMapping(gated).has_value());
  EXPECT_TRUE(with_slot(gated, {{.slot = "norm2",
                                 .site = Site::kFinalNorm,
                                 .kind = "norm.rms",
                                 .gate = "k",
                                 .gate_absent = true}}));
  EXPECT_FALSE(with_slot(
      gated, {{.slot = "norm2", .site = Site::kFinalNorm, .kind = "norm.rms", .gate = "k"}}));
  EXPECT_FALSE(with_slot(gated, {{.slot = "norm2", .site = Site::kFinalNorm, .kind = "norm.rms"}}));
}

const Param& P(const ComponentRef& c, std::string_view name) {
  const Param* p = c.Find(name);
  EXPECT_NE(p, nullptr) << c.kind << "." << name;
  static const Param none{};
  return p != nullptr ? *p : none;
}

std::string Tensor(const ComponentRef& c, std::string_view role) {
  const auto found = std::ranges::find(c.weights, role, &WeightBinding::role);
  return found == c.weights.end() ? std::string() : found->tensor;
}

TEST(MappingTest, Gemma2SpecFromItsTensorsAndProfile) {
  const auto values = fam::Gemma2Values(fam::Gemma2_2B());
  ASSERT_TRUE(values.has_value()) << values.error();
  const auto spec = Synthesize(mappings::Gemma2Mapping(), test_support::Gemma2Source(), *values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  ASSERT_EQ(spec->stages.size(), 1U);
  const Stage& s = spec->stages[0];
  EXPECT_EQ(s.folds, std::vector<std::string>{"norm.plus_one"});
  EXPECT_EQ(s.context, 8192U);
  EXPECT_EQ(s.stream.width, 2304U);
  EXPECT_EQ(s.stream.streams, 1U);
  EXPECT_EQ(s.heads.softcap, 30.0);
  ASSERT_TRUE(s.embedding && s.heads.final_norm && s.heads.output);
  EXPECT_EQ(P(*s.embedding, "scale").value, ParamValue(48.0));
  // The tied head reads the embedding.
  EXPECT_EQ(Tensor(*s.heads.output, "weight"), "token_embd.weight");
  ASSERT_EQ(s.layers.size(), 26U);
  for (std::uint32_t il = 0; il < 26; ++il) {
    ASSERT_EQ(s.layers[il].components.size(), 2U);
    const ComponentRef& a = s.layers[il].components[0];
    const ComponentRef& f = s.layers[il].components[1];
    EXPECT_EQ(a.kind, "attention.dense");
    EXPECT_EQ(f.kind, "ffn.glu");
    EXPECT_EQ(P(a, "window").value, ParamValue(std::int64_t{il % 2 == 0 ? 4096 : 0})) << il;
    EXPECT_EQ(P(a, "scale").value, ParamValue(0.0625));
    EXPECT_EQ(P(a, "softcap").value, ParamValue(50.0));
    EXPECT_EQ(P(a, "rope_base").value, ParamValue(10000.0));
    EXPECT_EQ(P(a, "rope_dims").value, ParamValue(std::int64_t{256}));
    EXPECT_EQ(P(a, "eps").value, ParamValue(static_cast<double>(1.0e-6F)));
    EXPECT_EQ(a.weights.size(), 6U);
    EXPECT_EQ(Tensor(a, "q"), std::format("blk.{}.attn_q.weight", il));
    EXPECT_EQ(P(f, "hidden").value, ParamValue(std::int64_t{9216}));
    EXPECT_EQ(P(f, "activation").value, ParamValue(std::string("gelu_tanh")));
    EXPECT_EQ(f.weights.size(), 5U);
  }
  // Canonical and stable: it round-trips and a second synthesis agrees.
  auto back = FromJson(ToJson(*spec));
  ASSERT_TRUE(back.has_value()) << back.error();
  EXPECT_EQ(*back, *spec);
  const auto again = Synthesize(mappings::Gemma2Mapping(), test_support::Gemma2Source(), *values);
  ASSERT_TRUE(again.has_value());
  EXPECT_EQ(again->Digest(), spec->Digest());
  // A source of another container carries no GGUF fold.
  Source other = test_support::Gemma2Source();
  other.container = "safetensors";
  Mapping synthetic = mappings::Gemma2Mapping();
  synthetic.dialects = {};
  synthetic.containers = {};  // exercise fold semantics in an explicitly neutral test mapping
  const auto unfolded = Synthesize(synthetic, other, *values);
  ASSERT_TRUE(unfolded.has_value());
  EXPECT_TRUE(unfolded->stages[0].folds.empty());
  EXPECT_NE(unfolded->Digest(), spec->Digest());
  // One whose importer applied the fold (a v1 artifact's record) carries
  // it as GGUF's converter's: the same spec.
  other.folds = {"norm.plus_one"};
  const auto imported = Synthesize(synthetic, other, *values);
  ASSERT_TRUE(imported.has_value()) << imported.error();
  EXPECT_EQ(imported->Digest(), spec->Digest());
  // A fold outside the catalog is refused, never ignored.
  other.folds = {"norm.times_two"};
  EXPECT_FALSE(Synthesize(mappings::Gemma2Mapping(), other, *values).has_value());
}

TEST(MappingTest, Gemma3SpecFromItsTensorsAndProfile) {
  const auto values = fam::Gemma3Values(fam::Gemma3_4BQat());
  ASSERT_TRUE(values.has_value()) << values.error();
  const auto spec = Synthesize(mappings::Gemma3Mapping(), test_support::Gemma3Source(), *values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const Stage& s = spec->stages[0];
  EXPECT_EQ(s.context, 131072U);
  EXPECT_EQ(s.stream.width, 2560U);
  EXPECT_FALSE(s.heads.softcap.has_value());
  EXPECT_EQ(P(*s.embedding, "scale").value, ParamValue(std::sqrt(2560.0)));
  ASSERT_EQ(s.layers.size(), 34U);
  for (std::uint32_t il = 0; il < 34; ++il) {
    const ComponentRef& a = s.layers[il].components.at(0);
    const bool local = (il + 1) % 6 != 0;
    EXPECT_EQ(P(a, "window").value, ParamValue(std::int64_t{local ? 1024 : 0})) << il;
    EXPECT_EQ(P(a, "rope_base").value, ParamValue(local ? 10000.0 : 1000000.0)) << il;
    EXPECT_EQ(P(a, "rope_scale").value, ParamValue(local ? 1.0 : 0.125)) << il;
    EXPECT_EQ(P(a, "qk_norm").value, ParamValue(true));
    EXPECT_EQ(P(a, "softcap").value, ParamValue(0.0));
    EXPECT_EQ(Tensor(a, "k_norm"), std::format("blk.{}.attn_k_norm.weight", il));
    EXPECT_EQ(a.weights.size(), 8U);
  }
  EXPECT_EQ(Tensor(*s.heads.output, "weight"), "token_embd.weight");
}

TEST(MappingTest, OptionalCheckpointKeysAreRead) {
  // Keys llama.cpp reads when a checkpoint has them: a sliding-window
  // rotation base, Gemma 3's final softcap, and a layer pattern that must
  // agree with the mapping's.
  const auto with = [](std::vector<SourceValue> v, std::string_view key, ParamValue value) {
    v.push_back({.key = std::string(key), .value = std::move(value)});
    return v;
  };
  const auto g2 = *fam::Gemma2Values(fam::Gemma2_2B());
  const Mapping& m2 = mappings::Gemma2Mapping();
  const auto swa2 =
      Synthesize(m2, test_support::Gemma2Source(), with(g2, "gemma2.rope.freq_base_swa", 500.0));
  ASSERT_TRUE(swa2.has_value()) << swa2.error();
  EXPECT_EQ(P(swa2->stages[0].layers[0].components[0], "rope_base").value, ParamValue(500.0));
  EXPECT_EQ(P(swa2->stages[0].layers[1].components[0], "rope_base").value, ParamValue(10000.0));
  EXPECT_TRUE(Synthesize(m2, test_support::Gemma2Source(),
                         with(g2, "gemma2.attention.sliding_window_pattern", std::int64_t{2}))
                  .has_value());
  EXPECT_FALSE(Synthesize(m2, test_support::Gemma2Source(),
                          with(g2, "gemma2.attention.sliding_window_pattern", std::int64_t{3}))
                   .has_value());

  const auto g3 = *fam::Gemma3Values(fam::Gemma3_4BQat());
  const Mapping& m3 = mappings::Gemma3Mapping();
  auto v3 = with(g3, "gemma3.final_logit_softcapping", 30.0);
  v3 = with(v3, "gemma3.rope.freq_base_swa", 20000.0);
  const auto s3 = Synthesize(m3, test_support::Gemma3Source(), v3);
  ASSERT_TRUE(s3.has_value()) << s3.error();
  EXPECT_EQ(s3->stages[0].heads.softcap, 30.0);
  EXPECT_EQ(P(s3->stages[0].layers[0].components[0], "rope_base").value, ParamValue(20000.0));
  EXPECT_EQ(P(s3->stages[0].layers[5].components[0], "rope_base").value, ParamValue(1000000.0));
  // A 0 softcap is refused rather than read as none.
  EXPECT_FALSE(
      Synthesize(m3, test_support::Gemma3Source(), with(g3, "gemma3.final_logit_softcapping", 0.0))
          .has_value());
  EXPECT_FALSE(Synthesize(m3, test_support::Gemma3Source(),
                          with(g3, "gemma3.attention.sliding_window_pattern", std::int64_t{2}))
                   .has_value());
}

TEST(MappingTest, SynthesisRefusesWhatTheMappingDoesNotCover) {
  const auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  const Mapping& m = mappings::Gemma2Mapping();
  {
    Source s = test_support::Gemma2Source();
    s.tensors.push_back({.name = "blk.0.extra.weight"});
    EXPECT_FALSE(Synthesize(m, s, values).has_value());
  }
  {
    Source s = test_support::Gemma2Source();
    std::erase_if(s.tensors, [](const SourceTensor& t) { return t.name == "blk.3.ffn_up.weight"; });
    const auto r = Synthesize(m, s, values);
    ASSERT_FALSE(r.has_value());
    EXPECT_NE(r.error().find("blk.3.ffn_up.weight"), std::string::npos) << r.error();
  }
  {
    // A layer past the count matches no rule.
    Source s = test_support::Gemma2Source();
    s.tensors.push_back({.name = "blk.26.attn_q.weight"});
    EXPECT_FALSE(Synthesize(m, s, values).has_value());
  }
  {
    Source s = test_support::Gemma2Source();
    s.tensors[0].part = format::PartRole::kCodes;
    EXPECT_FALSE(Synthesize(m, s, values).has_value());
  }
  {
    Source s = test_support::Gemma2Source();
    s.architecture = "gemma3";
    EXPECT_FALSE(Synthesize(m, s, values).has_value());
  }
  {
    auto v = values;
    std::erase_if(v, [](const SourceValue& x) { return x.key == "gemma2.attention.head_count"; });
    EXPECT_FALSE(Synthesize(m, test_support::Gemma2Source(), v).has_value());
    auto twice = values;
    twice.push_back(values.front());
    EXPECT_FALSE(Synthesize(m, test_support::Gemma2Source(), twice).has_value());
    auto wrong = values;
    wrong.push_back({.key = "gemma2.rope.scaling.type", .value = std::string("yarn")});
    EXPECT_FALSE(Synthesize(m, test_support::Gemma2Source(), wrong).has_value());
    auto typed = values;
    std::ranges::find(typed, std::string_view("gemma2.attention.head_count"), &SourceValue::key)
        ->value = 8.0;
    EXPECT_FALSE(Synthesize(m, test_support::Gemma2Source(), typed).has_value());
  }
  {
    // Gemma 3's global layers scale linearly, only.
    auto v = *fam::Gemma3Values(fam::Gemma3_4BQat());
    std::ranges::find(v, std::string_view("gemma3.rope.scaling.type"), &SourceValue::key)->value =
        std::string("yarn");
    EXPECT_FALSE(
        Synthesize(mappings::Gemma3Mapping(), test_support::Gemma3Source(), v).has_value());
  }
}

// ------------------------------------------------------------------ Gemma 4

const fam::Gemma4Profile& G4(std::uint32_t size) {
  return size == 26 ? fam::Gemma4_26BA4B() : fam::Gemma4_31B();
}

// The spec from the profile's values is the spec from the checkpoint's
// own GGUF metadata (the fixture's), and holds what today's builder reads.
TEST(MappingTest, Gemma4SpecsFromTheirTablesAndProfiles) {
  for (const std::uint32_t size : {26U, 31U}) {
    SCOPED_TRACE(size);
    const auto& p = G4(size);
    const auto values = fam::Gemma4Values(p);
    ASSERT_TRUE(values.has_value()) << values.error();
    const Source source = test_support::Gemma4Source(size);
    const auto spec = Synthesize(mappings::Gemma4Mapping(), source, *values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    const auto from_gguf =
        Synthesize(mappings::Gemma4Mapping(), source, test_support::Gemma4FixtureValues(size));
    ASSERT_TRUE(from_gguf.has_value()) << from_gguf.error();
    EXPECT_EQ(*from_gguf, *spec);
    // No norm fold: the converter keeps Gemma 4's norm weights as they are.
    EXPECT_TRUE(spec->stages[0].folds.empty());
    const Stage& s = spec->stages[0];
    EXPECT_EQ(s.context, p.context);
    EXPECT_EQ(s.stream.width, p.width);
    EXPECT_EQ(s.heads.softcap, 30.0);
    EXPECT_EQ(Tensor(*s.heads.output, "weight"), "token_embd.weight");
    ASSERT_EQ(s.layers.size(), p.layers);
    for (std::uint32_t il = 0; il < p.layers; ++il) {
      SCOPED_TRACE(il);
      ASSERT_EQ(s.layers[il].components.size(), 3U);
      const ComponentRef& a = s.layers[il].components[0];
      const ComponentRef& f = s.layers[il].components[1];
      const ComponentRef& o = s.layers[il].components[2];
      const bool local = p.local(il);
      EXPECT_EQ(a.kind, "attention.dense");
      EXPECT_EQ(P(a, "kv_heads").value, ParamValue(std::int64_t{p.kv_heads(il)}));
      EXPECT_EQ(P(a, "key_dim").value, ParamValue(std::int64_t{p.head_dim(il)}));
      EXPECT_EQ(P(a, "rope_dims").value,
                ParamValue(std::int64_t{local ? p.local_rope_dims : p.global_rope_dims}));
      EXPECT_EQ(P(a, "rope_base").value,
                ParamValue(static_cast<double>(local ? p.local_rope_base : p.global_rope_base)));
      EXPECT_EQ(P(a, "window").value, ParamValue(std::int64_t{local ? p.window : 0}));
      EXPECT_EQ(P(a, "kv_tie").value, ParamValue(!local));
      EXPECT_EQ(P(a, "rope_freqs").value, ParamValue(!local));
      EXPECT_EQ(P(a, "scale").value, ParamValue(1.0));
      // A global layer: no V of its own, the shared rotation factors.
      EXPECT_EQ(Tensor(a, "v").empty(), !local);
      EXPECT_EQ(Tensor(a, "rope_freqs"), local ? "" : "rope_freqs.weight");
      EXPECT_EQ(f.kind, p.experts != 0 ? "ffn.moe" : "ffn.glu");
      EXPECT_EQ(P(f, "hidden").value, ParamValue(std::int64_t{p.ffn}));
      if (p.experts != 0) {
        EXPECT_EQ(P(f, "experts").value, ParamValue(std::int64_t{p.experts}));
        EXPECT_EQ(P(f, "used").value, ParamValue(std::int64_t{p.experts_used}));
        EXPECT_EQ(P(f, "expert_hidden").value, ParamValue(std::int64_t{p.expert_ffn}));
        const auto array = std::ranges::find(f.weights, "gate_up_experts", &WeightBinding::role);
        ASSERT_NE(array, f.weights.end());
        EXPECT_TRUE(array->experts);
      }
      EXPECT_EQ(o.kind, "scale.learned");
      EXPECT_EQ(Tensor(o, "weight"), std::format("blk.{}.layer_output_scale.weight", il));
    }
    auto back = FromJson(ToJson(*spec));
    ASSERT_TRUE(back.has_value()) << back.error();
    EXPECT_EQ(*back, *spec);
    // Structural eligibility is shared across envelopes, with
    // owner_padded_reads disabled on measured Gemma 4 26B-A4B C4 decode
    // regression; scheduling limits remain envelope-specific below.
    const auto bounded =
        DefaultPolicy(mappings::Gemma4Mapping(), *values, {.context = 4096, .slots = 2},
                      {.architecture = "gemma4", .container = "gguf"});
    const auto envelope =
        DefaultPolicy(mappings::Gemma4Mapping(), *values, {.context = 8192, .slots = 4},
                      {.architecture = "gemma4", .container = "gguf"});
    const auto outside =
        DefaultPolicy(mappings::Gemma4Mapping(), *values, {.context = 8448, .slots = 2},
                      {.architecture = "gemma4", .container = "gguf"});
    const auto unknown = DefaultPolicy(mappings::Gemma4Mapping(), *values, {},
                                       {.architecture = "gemma4", .container = "gguf"});
    ASSERT_TRUE(bounded && envelope && outside && unknown);
    const std::string_view expected_policy = p.experts != 0 ? "max_decode_rows 16\n"
                                                              "compact_expert_min_rows 64\n"
                                                              "enable owner_solo_prompts\n"
                                                              "disable owner_padded_reads\n"
                                                            : "max_decode_rows 16\n"
                                                              "enable owner_solo_prompts\n"
                                                              "disable owner_padded_reads\n";
    for (const auto& policy : {*bounded, *envelope, *outside, *unknown})
      EXPECT_EQ(policy, expected_policy);
    // How serving composes them: one future planned and none captured
    // (M3's Gemma 4 serving); prompt chunks join, with no joined-step cap
    // (slice J2, docs/experiments/m35-j2-gemma4-joined), and owners join at
    // every context and cohort (slice J3, docs/experiments/m35-j3-gemma4-wide).
    for (const Envelope e :
         {Envelope{.context = 4096, .slots = 2}, Envelope{.context = 8192, .slots = 4},
          Envelope{.context = 8448, .slots = 2}, Envelope{}}) {
      const auto rule = DefaultRule(mappings::Gemma4Mapping(), *values, e,
                                    {.architecture = "gemma4", .container = "gguf"});
      ASSERT_TRUE(rule.has_value() && *rule != nullptr);
      EXPECT_FALSE((*rule)->prompts_alone);
      EXPECT_EQ((*rule)->joined_prompt_rows, 0U);
      EXPECT_FALSE((*rule)->owners_alone);
      EXPECT_EQ((*rule)->prefill_lookahead, 1U);
      EXPECT_FALSE((*rule)->capture_ahead);
    }
  }
}

TEST(MappingTest, Gemma4PerLayerPolicyJoinsOwnersOutsideEnvelope) {
  const std::vector<SourceValue> values = {
      SourceValue{.key = "gemma4.embedding_length_per_layer_input", .value = std::int64_t{256}},
  };
  constexpr std::string_view kExpectedPolicy =
      "max_decode_rows 16\n"
      "enable owner_solo_prompts\n"
      "disable owner_padded_reads\n";
  for (const std::string_view container : {"gguf", "safetensors"}) {
    SCOPED_TRACE(container);
    for (const Envelope e :
         {Envelope{.context = 4096, .slots = 2}, Envelope{.context = 8192, .slots = 4},
          Envelope{.context = 16384, .slots = 4}, Envelope{.context = 8192, .slots = 8},
          Envelope{.context = 32768, .slots = 8}, Envelope{}}) {
      const auto rule = DefaultRule(mappings::Gemma4Mapping(), values, e,
                                    {.architecture = "gemma4", .container = container});
      ASSERT_TRUE(rule.has_value() && *rule != nullptr);
      EXPECT_EQ((*rule)->text, kExpectedPolicy);
      EXPECT_FALSE((*rule)->prompts_alone);
      EXPECT_EQ((*rule)->joined_prompt_rows, 0U);
      EXPECT_FALSE((*rule)->owners_alone);
      EXPECT_EQ((*rule)->prefill_lookahead, 1U);
      EXPECT_FALSE((*rule)->capture_ahead);
      EXPECT_EQ((*rule)->prefill_chunk, 512U);
    }
  }
}

// Slices J1b and J1c (docs/experiments/m35-j1b-qwen35-joined-quality,
// m35-j1c-qwen35-joined-adopt): Qwen3.5's dense mapping and the Clef
// backbone over its tables join prompt chunks, a joined step at most 2,048
// rows (the products' measured efficient width on a GB10); the routed-expert
// GGUF mapping, the MTP drafter and the other generic decoders (Qwen2's
// here) keep the generic policy's solo prompt chunks.
TEST(MappingTest, Qwen35PromptsJoinUnder2048) {
  struct Expected {
    const Mapping* mapping;
    bool joins;
  };
  for (const Expected e : {Expected{&mappings::Qwen35Mapping(), true},
                           Expected{&mappings::ClefBackboneMapping(), true},
                           Expected{&mappings::Qwen35MoeGgufMapping(), false},
                           Expected{&mappings::Qwen35MtpMapping(), false},
                           Expected{&mappings::Qwen35MoeMtpMapping(), false},
                           Expected{&mappings::Qwen2Mapping(), false}}) {
    const Mapping* m = e.mapping;
    const std::vector<SourceValue> none;
    auto rule = DefaultRule(*m, none, {.context = 8192, .slots = 4},
                            {.architecture = m->architecture, .container = "gguf"});
    ASSERT_TRUE(rule.has_value() && *rule != nullptr) << m->architecture;
    EXPECT_EQ((*rule)->prompts_alone, !e.joins) << m->architecture;
    EXPECT_EQ((*rule)->joined_prompt_rows, e.joins ? 2048U : 0U) << m->architecture;
    EXPECT_FALSE((*rule)->owners_alone) << m->architecture;
    EXPECT_EQ((*rule)->text, "max_decode_rows 16\nvector_rows 16\n") << m->architecture;
  }
  // Safetensors (NVFP4/FP8) and MLX (4-bit affine) dense Qwen3.5/Qwen3.8 join
  // up to 4,096 rows (4 x 1K arrivals in one step) while GGUF/EXL3 keep 2,048.
  {
    const std::vector<SourceValue> none;
    for (const std::string_view wide : {"safetensors", "mlx"}) {
      auto st = DefaultRule(mappings::Qwen35Mapping(), none, {.context = 8192, .slots = 4},
                            {.architecture = "qwen35", .container = wide});
      ASSERT_TRUE(st.has_value() && *st != nullptr) << wide;
      EXPECT_FALSE((*st)->prompts_alone) << wide;
      EXPECT_EQ((*st)->joined_prompt_rows, 4096U) << wide;
    }
    for (const std::string_view other : {"gguf", "exl3"}) {
      auto r = DefaultRule(mappings::Qwen35Mapping(), none, {.context = 8192, .slots = 4},
                           {.architecture = "qwen35", .container = other});
      ASSERT_TRUE(r.has_value() && *r != nullptr) << other;
      EXPECT_EQ((*r)->joined_prompt_rows, 2048U) << other;
    }
  }
}

TEST(MappingTest, MuseGlimmerPromptsJoinUnder4096) {
  auto legacy = DefaultRule(mappings::MuseGlimmerMapping(), {}, {.context = 131072, .slots = 12},
                            {.architecture = "muse-glimmer", .container = "gguf"});
  ASSERT_TRUE(legacy && *legacy);
  EXPECT_TRUE((*legacy)->prompts_alone);
  EXPECT_EQ((*legacy)->prefill_chunk, 1024U);
  const std::vector<SourceValue> none;
  for (const std::string_view container : {"gguf", "safetensors", "exl3"}) {
    SCOPED_TRACE(container);
    auto rule = DefaultRule(mappings::MuseGlimmerMapping(), none, {.context = 12288, .slots = 4},
                            {.architecture = "muse-glimmer", .container = container});
    ASSERT_TRUE(rule.has_value() && *rule != nullptr);
    EXPECT_FALSE((*rule)->prompts_alone);
    EXPECT_EQ((*rule)->joined_prompt_rows, 4096U);
    EXPECT_EQ((*rule)->prefill_chunk, 2048U);
    EXPECT_EQ((*rule)->text, "max_decode_rows 16\nvector_rows 16\nenable owner_solo_prompts\n");
  }
}

TEST(MappingTest, Mistral4PromptsJoinUnder4096) {
  const std::vector<SourceValue> none;
  for (const std::string_view container : {"gguf", "safetensors", "exl3"}) {
    SCOPED_TRACE(container);
    auto rule = DefaultRule(mappings::Mistral4Mapping(), none, {.context = 12288, .slots = 4},
                            {.architecture = "mistral4", .container = container});
    ASSERT_TRUE(rule.has_value() && *rule != nullptr);
    EXPECT_FALSE((*rule)->prompts_alone);
    EXPECT_EQ((*rule)->joined_prompt_rows, 4096U);
    EXPECT_FALSE((*rule)->owners_alone);
    EXPECT_EQ((*rule)->text, "max_decode_rows 16\nvector_rows 16\n");
  }
}

TEST(MappingTest, LlamaPromptsJoinUnder4096) {
  const std::vector<SourceValue> none;
  for (const std::string_view container : {"gguf", "safetensors", "exl3"}) {
    SCOPED_TRACE(container);
    auto rule = DefaultRule(mappings::LlamaMapping(), none, {.context = 8192, .slots = 4},
                            {.architecture = "llama", .container = container});
    ASSERT_TRUE(rule.has_value() && *rule != nullptr);
    EXPECT_FALSE((*rule)->prompts_alone);
    EXPECT_EQ((*rule)->joined_prompt_rows, 4096U);
    EXPECT_FALSE((*rule)->owners_alone);
    EXPECT_EQ((*rule)->text, "max_decode_rows 16\nvector_rows 16\n");
  }
  auto mistral = DefaultRule(mappings::MistralMapping(), none, {.context = 8192, .slots = 4},
                             {.architecture = "mistral", .container = "gguf"});
  ASSERT_TRUE(mistral.has_value() && *mistral != nullptr);
  EXPECT_TRUE((*mistral)->prompts_alone);
  EXPECT_EQ((*mistral)->joined_prompt_rows, 0U);
}

TEST(MappingTest, Dsv4PromptsJoinUnder4096) {
  const Mapping& m = mappings::Dsv4Mapping();
  ASSERT_NE(m.serving, nullptr);
  ASSERT_NE(m.serving->serving_rule, nullptr);
  EXPECT_FALSE(m.serving->serving_rule->prompts_alone);
  EXPECT_EQ(m.serving->serving_rule->joined_prompt_rows, 4096U);
  EXPECT_FALSE(m.serving->serving_rule->owners_alone);
  EXPECT_TRUE(m.serving->serving_rule->common_read);
}

TEST(MappingTest, Gemma4MappingRefusesWhatItDoesNotCover) {
  const Mapping& m = mappings::Gemma4Mapping();
  const auto values26 = *fam::Gemma4Values(G4(26));
  const auto values31 = *fam::Gemma4Values(G4(31));
  const auto value = [](std::vector<SourceValue>& v, std::string_view key) -> ParamValue& {
    return std::ranges::find(v, key, &SourceValue::key)->value;
  };
  {
    // A per-layer list of another length.
    auto v = values26;
    std::get<std::vector<std::int64_t>>(value(v, "gemma4.attention.head_count_kv")).pop_back();
    EXPECT_FALSE(Synthesize(m, test_support::Gemma4Source(26), v));
  }
  {
    // A sliding-window pattern other than the mapping's layer types.
    auto v = values26;
    std::get<std::vector<std::int64_t>>(value(v, "gemma4.attention.sliding_window_pattern"))[5] = 1;
    EXPECT_FALSE(Synthesize(m, test_support::Gemma4Source(26), v));
  }
  {
    // A V weight in a global layer: its own V (E2B's and E4B's), not K's.
    Source s = test_support::Gemma4Source(31);
    SourceTensor v = *std::ranges::find(s.tensors, "blk.0.attn_v.weight", &SourceTensor::name);
    v.name = "blk.5.attn_v.weight";
    s.tensors.push_back(v);
    const auto own = Synthesize(m, s, values31);
    ASSERT_TRUE(own.has_value()) << own.error();
    const auto& attention = own->stages[0].layers[5].components[0];
    EXPECT_TRUE(std::ranges::contains(attention.weights, "v", &WeightBinding::role));
    const auto tie = std::ranges::find(attention.params, "kv_tie", &Param::name);
    ASSERT_NE(tie, attention.params.end());
    EXPECT_EQ(tie->value, ParamValue(false));
    // The others' V is still K's.
    const auto& other = own->stages[0].layers[11].components[0];
    EXPECT_EQ(std::ranges::find(other.params, "kv_tie", &Param::name)->value, ParamValue(true));
  }
  {
    // The routed tensors of a checkpoint without experts.
    Source s = test_support::Gemma4Source(31);
    const Source moe = test_support::Gemma4Source(26);
    s.tensors.push_back(
        *std::ranges::find(moe.tensors, "blk.0.ffn_gate_inp.weight", &SourceTensor::name));
    EXPECT_FALSE(Synthesize(m, s, values31));
    // The 26B's tensors with no expert count: its routed tensors match no slot.
    auto v = values26;
    std::erase_if(v, [](const SourceValue& x) { return x.key == "gemma4.expert_count"; });
    EXPECT_FALSE(Synthesize(m, test_support::Gemma4Source(26), v));
  }
  {
    // KV-shared layers: the last four read their type's last owning
    // layer's K and V (59, global: 53's; 56 to 58: 55's).
    auto v = values31;
    v.push_back({.key = "gemma4.attention.shared_kv_layers", .value = std::int64_t{4}});
    const auto shared = Synthesize(m, test_support::Gemma4Source(31), v);
    ASSERT_TRUE(shared.has_value()) << shared.error();
    const auto& layers = shared->stages[0].layers;
    for (std::uint32_t l = 0; l < layers.size(); ++l) {
      const auto& attention = layers[l].components[0];
      const auto kv = std::ranges::find(attention.params, "kv_layer", &Param::name);
      if (l < 56) {
        EXPECT_EQ(kv, attention.params.end()) << l;
      } else {
        ASSERT_NE(kv, attention.params.end()) << l;
        EXPECT_EQ(kv->value, ParamValue(std::int64_t{l == 59 ? 53 : 55})) << l;
      }
    }
    // A count that leaves no owning layer of a type is refused.
    v.back().value = std::int64_t{56};
    EXPECT_FALSE(Synthesize(m, test_support::Gemma4Source(31), v));
  }
  // A drafter's mapping does not synthesize alone.
  const auto assistant = *fam::Gemma4AssistantValues(fam::Gemma4Assistant26(), G4(26));
  EXPECT_FALSE(Synthesize(mappings::Gemma4AssistantMapping(),
                          test_support::Gemma4AssistantSource(26), assistant));
}

// The assistant composed with its target: its stage reads the target's K
// and V and its final-norm tap, binds the target's token table, and each
// layer reads its target's last layer of its type.
TEST(MappingTest, Gemma4AssistantComposesWithItsTarget) {
  for (const std::uint32_t size : {26U, 31U}) {
    SCOPED_TRACE(size);
    const auto& p = G4(size);
    const auto& a = size == 26 ? fam::Gemma4Assistant26() : fam::Gemma4Assistant31();
    const auto target = Synthesize(mappings::Gemma4Mapping(), test_support::Gemma4Source(size),
                                   *fam::Gemma4Values(p));
    ASSERT_TRUE(target.has_value()) << target.error();
    const auto values = fam::Gemma4AssistantValues(a, p);
    ASSERT_TRUE(values.has_value()) << values.error();
    const Source source = test_support::Gemma4AssistantSource(size);
    const auto spec = ComposeDrafter(*target, mappings::Gemma4Mapping(),
                                     mappings::Gemma4AssistantMapping(), source, *values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    const auto from_gguf =
        ComposeDrafter(*target, mappings::Gemma4Mapping(), mappings::Gemma4AssistantMapping(),
                       source, test_support::Gemma4AssistantFixtureValues(size));
    ASSERT_TRUE(from_gguf.has_value()) << from_gguf.error();
    EXPECT_EQ(*from_gguf, *spec);
    ASSERT_EQ(spec->stages.size(), 2U);
    const Stage& t = spec->stages[0];
    const Stage& d = spec->stages[1];
    EXPECT_EQ(d.name, "assistant");
    EXPECT_EQ(d.role, StageRole::kDrafter);
    EXPECT_EQ(d.artifact, 1U);
    EXPECT_EQ(d.stream.width, fam::kGemma4AssistantWidth);
    EXPECT_FALSE(d.heads.softcap.has_value());
    ASSERT_EQ(t.taps.size(), 1U);
    EXPECT_EQ(t.taps[0].name, "features");
    ASSERT_EQ(d.reads.size(), 3U);
    // Its input rows: the target's table, by stage.
    const auto table = std::ranges::find(d.embedding->weights, "table", &WeightBinding::role);
    ASSERT_NE(table, d.embedding->weights.end());
    EXPECT_EQ(table->stage, "target");
    EXPECT_EQ(table->tensor, "token_embd.weight");
    EXPECT_EQ(P(*d.embedding, "scale").value, ParamValue(std::sqrt(static_cast<double>(p.width))));
    ASSERT_EQ(d.layers.size(), fam::kGemma4AssistantLayers);
    for (std::uint32_t il = 0; il < d.layers.size(); ++il) {
      const ComponentRef& at = d.layers[il].components[0];
      EXPECT_EQ(at.kind, "attention.borrowed");
      EXPECT_EQ(P(at, "target_layer").value,
                ParamValue(std::int64_t{il == 3 ? a.global_target_layer : a.local_target_layer}));
      EXPECT_EQ(P(at, "heads").value, ParamValue(std::int64_t{a.heads}));
    }
    EXPECT_EQ(Tensor(*d.heads.output, "projection"), "nextn.post_projection.weight");
    // The drafter's bindings survive the canonical JSON.
    auto back = FromJson(ToJson(*spec));
    ASSERT_TRUE(back.has_value()) << back.error();
    EXPECT_EQ(*back, *spec);
    EXPECT_TRUE(ToJson(*spec).contains(R"("stage":"target")"));
    // Folds are each stage's own artifact's, never merged: a target whose
    // importer folded its norms leaves the drafter's unfolded, and the
    // other way round.
    {
      Source folded_target = test_support::Gemma4Source(size);
      folded_target.folds = {"norm.plus_one"};
      const auto ft = Synthesize(mappings::Gemma4Mapping(), folded_target, *fam::Gemma4Values(p));
      ASSERT_TRUE(ft.has_value()) << ft.error();
      const auto c = ComposeDrafter(*ft, mappings::Gemma4Mapping(),
                                    mappings::Gemma4AssistantMapping(), source, *values);
      ASSERT_TRUE(c.has_value()) << c.error();
      EXPECT_EQ(c->stages[0].folds, std::vector<std::string>{"norm.plus_one"});
      EXPECT_TRUE(c->stages[1].folds.empty());
      EXPECT_NE(c->Digest(), spec->Digest());
      Source folded_drafter = source;
      folded_drafter.folds = {"norm.plus_one"};
      const auto d2 = ComposeDrafter(*target, mappings::Gemma4Mapping(),
                                     mappings::Gemma4AssistantMapping(), folded_drafter, *values);
      ASSERT_TRUE(d2.has_value()) << d2.error();
      EXPECT_TRUE(d2->stages[0].folds.empty());
      EXPECT_EQ(d2->stages[1].folds, std::vector<std::string>{"norm.plus_one"});
      EXPECT_NE(d2->Digest(), c->Digest());
      auto rt = FromJson(ToJson(*d2));
      ASSERT_TRUE(rt.has_value()) << rt.error();
      EXPECT_EQ(*rt, *d2);
    }
    const auto policy = DefaultPolicy(mappings::Gemma4AssistantMapping(), *values);
    ASSERT_TRUE(policy.has_value());
    EXPECT_EQ(*policy,
              "max_decode_rows 16\n"
              "vector_rows 16\n"
              "disable owner_padded_reads\n");
    // A second assistant of the same name is refused, and so is a weight
    // of a stage the spec has not.
    EXPECT_FALSE(ComposeDrafter(*spec, mappings::Gemma4Mapping(),
                                mappings::Gemma4AssistantMapping(), source, *values));
    ModelSpec bad = *spec;
    for (WeightBinding& w : bad.stages[1].embedding->weights) {
      if (!w.stage.empty()) w.stage = "nowhere";
    }
    EXPECT_FALSE(Validate(bad));
    for (WeightBinding& w : bad.stages[1].embedding->weights) {
      if (!w.stage.empty()) w.stage = "assistant";
    }
    EXPECT_FALSE(Validate(bad));
  }
}

TEST(MappingTest, DrafterTargetsNameArchitecturesWithoutCheckpointProfiles) {
  EXPECT_EQ(mappings::Gemma4AssistantMapping().draft->target_architecture, "gemma4");
  EXPECT_EQ(mappings::DsparkMapping().draft->target_architecture, "deepseek4");
}

TEST(MappingTest, VocabularyUsesTheEmittedHeadRowsWithinItsPhysicalWeight) {
  auto source = test_support::Gemma2Source();
  auto values = fam::Gemma2Values(fam::Gemma2_2B());
  ASSERT_TRUE(values);
  auto model = Synthesize(mappings::Gemma2Mapping(), source, *values);
  ASSERT_TRUE(model) << model.error();
  auto full = Vocabulary(*model, source);
  ASSERT_TRUE(full) << full.error();
  auto& head = *model->stages.front().heads.output;
  head.params.push_back({.name = "rows", .value = std::int64_t{123}});
  Canonicalize(*model);
  EXPECT_EQ(*Vocabulary(*model, source), 123U);
  auto selected = std::ranges::find(head.params, "rows", &Param::name);
  ASSERT_NE(selected, head.params.end());
  selected->value = std::int64_t{0};
  EXPECT_EQ(*Vocabulary(*model, source), *full);
  selected->value = std::int64_t{*full} + 1;
  EXPECT_FALSE(Vocabulary(*model, source));
}

Source Qwen2GgufSource(std::uint32_t layers = 1) {
  Source s{.architecture = "qwen2", .container = "gguf"};
  const auto add = [&](std::string name) { s.tensors.push_back({.name = std::move(name)}); };
  add("token_embd.weight");
  add("output_norm.weight");
  for (std::uint32_t il = 0; il < layers; ++il) {
    add(std::format("blk.{}.attn_norm.weight", il));
    add(std::format("blk.{}.attn_q.weight", il));
    add(std::format("blk.{}.attn_k.weight", il));
    add(std::format("blk.{}.attn_v.weight", il));
    add(std::format("blk.{}.attn_q.bias", il));
    add(std::format("blk.{}.attn_k.bias", il));
    add(std::format("blk.{}.attn_v.bias", il));
    add(std::format("blk.{}.attn_output.weight", il));
    add(std::format("blk.{}.ffn_norm.weight", il));
    add(std::format("blk.{}.ffn_gate.weight", il));
    add(std::format("blk.{}.ffn_up.weight", il));
    add(std::format("blk.{}.ffn_down.weight", il));
  }
  return s;
}

TEST(MappingTest, FromOrRatioEvaluatesMissingKeyOnNonHalfBillionQwen) {
  const Source source = Qwen2GgufSource(1);
  const std::vector<SourceValue> values{
      {.key = "qwen2.context_length", .value = std::int64_t{32768}},
      {.key = "qwen2.embedding_length", .value = std::int64_t{1536}},
      {.key = "qwen2.block_count", .value = std::int64_t{1}},
      {.key = "qwen2.feed_forward_length", .value = std::int64_t{4096}},
      {.key = "qwen2.attention.head_count", .value = std::int64_t{12}},
      {.key = "qwen2.attention.head_count_kv", .value = std::int64_t{2}},
      {.key = "qwen2.attention.layer_norm_rms_epsilon", .value = 1e-6},
      {.key = "qwen2.rope.freq_base", .value = 10000.0},
  };
  const auto spec = Synthesize(mappings::Qwen2Mapping(), source, values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const ComponentRef& attn = spec->stages[0].layers[0].components[0];
  EXPECT_EQ(attn.kind, "attention.dense");
  EXPECT_EQ(P(attn, "key_dim").value, ParamValue(std::int64_t{128}));
  EXPECT_EQ(P(attn, "value_dim").value, ParamValue(std::int64_t{128}));
  EXPECT_EQ(P(attn, "rope_dims").value, ParamValue(std::int64_t{128}));
  const double want_scale = 1.0 / std::sqrt(128.0);
  EXPECT_DOUBLE_EQ(std::get<double>(P(attn, "scale").value), want_scale);
}

TEST(MappingTest, GenericDenseDecoderSynthesizesLlamaAndMistralWithRopeFreqsAndYarn) {
  Source llama_source{.architecture = "llama", .container = "gguf"};
  const auto add = [&](Source& s, std::string name) {
    s.tensors.push_back({.name = std::move(name)});
  };
  add(llama_source, "token_embd.weight");
  add(llama_source, "output_norm.weight");
  add(llama_source, "rope_freqs.weight");
  add(llama_source, "blk.0.attn_norm.weight");
  add(llama_source, "blk.0.attn_q.weight");
  add(llama_source, "blk.0.attn_k.weight");
  add(llama_source, "blk.0.attn_v.weight");
  add(llama_source, "blk.0.attn_output.weight");
  add(llama_source, "blk.0.ffn_norm.weight");
  add(llama_source, "blk.0.ffn_gate.weight");
  add(llama_source, "blk.0.ffn_up.weight");
  add(llama_source, "blk.0.ffn_down.weight");

  const std::vector<SourceValue> llama_values{
      {.key = "llama.context_length", .value = std::int64_t{131072}},
      {.key = "llama.embedding_length", .value = std::int64_t{2048}},
      {.key = "llama.block_count", .value = std::int64_t{1}},
      {.key = "llama.feed_forward_length", .value = std::int64_t{8192}},
      {.key = "llama.attention.head_count", .value = std::int64_t{32}},
      {.key = "llama.attention.head_count_kv", .value = std::int64_t{8}},
      {.key = "llama.attention.key_length", .value = std::int64_t{64}},
      {.key = "llama.attention.value_length", .value = std::int64_t{64}},
      {.key = "llama.attention.layer_norm_rms_epsilon", .value = 1e-5},
      {.key = "llama.rope.dimension_count", .value = std::int64_t{64}},
      {.key = "llama.rope.freq_base", .value = 500000.0},
  };
  const auto llama_spec = Synthesize(mappings::LlamaMapping(), llama_source, llama_values);
  ASSERT_TRUE(llama_spec.has_value()) << llama_spec.error();
  const ComponentRef& llama_attn = llama_spec->stages[0].layers[0].components[0];
  EXPECT_EQ(P(llama_attn, "rotation").value, ParamValue(std::string("normal")));
  EXPECT_EQ(P(llama_attn, "qkv_bias").value, ParamValue(false));
  EXPECT_EQ(P(llama_attn, "rope_freqs").value, ParamValue(true));
  EXPECT_EQ(Tensor(llama_attn, "rope_freqs"), "rope_freqs.weight");
  EXPECT_EQ(llama_spec->stages[0].heads.output->weights[0].tensor, "token_embd.weight");

  Source mistral_source = llama_source;
  mistral_source.architecture = "mistral";
  mistral_source.container = "safetensors";
  std::erase_if(mistral_source.tensors,
                [](const SourceTensor& t) { return t.name == "rope_freqs.weight"; });
  add(mistral_source, "output.weight");
  const std::vector<SourceValue> mistral_values{
      {.key = "mistral.context_length", .value = std::int64_t{32768}},
      {.key = "mistral.embedding_length", .value = std::int64_t{4096}},
      {.key = "mistral.block_count", .value = std::int64_t{1}},
      {.key = "mistral.feed_forward_length", .value = std::int64_t{14336}},
      {.key = "mistral.attention.head_count", .value = std::int64_t{32}},
      {.key = "mistral.attention.head_count_kv", .value = std::int64_t{8}},
      {.key = "mistral.attention.sliding_window", .value = std::int64_t{4096}},
      {.key = "mistral.attention.layer_norm_rms_epsilon", .value = 1e-5},
      {.key = "mistral.rope.freq_base", .value = 10000.0},
      {.key = "mistral.rope.scaling.type", .value = std::string("yarn")},
      {.key = "mistral.rope.scaling.factor", .value = 4.0},
      {.key = "mistral.rope.scaling.original_context_length", .value = std::int64_t{8192}},
      {.key = "mistral.rope.scaling.yarn_beta_fast", .value = 32.0},
      {.key = "mistral.rope.scaling.yarn_beta_slow", .value = 1.0},
  };
  const auto mistral_spec = Synthesize(mappings::MistralMapping(), mistral_source, mistral_values);
  ASSERT_TRUE(mistral_spec.has_value()) << mistral_spec.error();
  const ComponentRef& mistral_attn = mistral_spec->stages[0].layers[0].components[0];
  EXPECT_EQ(P(mistral_attn, "rotation").value, ParamValue(std::string("neox")));
  EXPECT_EQ(P(mistral_attn, "window").value, ParamValue(std::int64_t{4096}));
  EXPECT_EQ(P(mistral_attn, "yarn").value, ParamValue(true));
  EXPECT_DOUBLE_EQ(std::get<double>(P(mistral_attn, "rope_factor").value), 4.0);
  EXPECT_EQ(P(mistral_attn, "yarn_context").value, ParamValue(std::int64_t{8192}));
  EXPECT_EQ(mistral_spec->stages[0].heads.output->weights[0].tensor, "output.weight");
}

TEST(MappingTest, Qwen3DenseSynthesizesGgufAndHfWithQkNormAndExplicitHeadDim) {
  Source gguf_source{.architecture = "qwen3", .container = "gguf"};
  const auto add = [&](Source& s, std::string name) {
    s.tensors.push_back({.name = std::move(name)});
  };
  add(gguf_source, "token_embd.weight");
  add(gguf_source, "output_norm.weight");
  add(gguf_source, "blk.0.attn_norm.weight");
  add(gguf_source, "blk.0.attn_q.weight");
  add(gguf_source, "blk.0.attn_k.weight");
  add(gguf_source, "blk.0.attn_v.weight");
  add(gguf_source, "blk.0.attn_q_norm.weight");
  add(gguf_source, "blk.0.attn_k_norm.weight");
  add(gguf_source, "blk.0.attn_output.weight");
  add(gguf_source, "blk.0.ffn_norm.weight");
  add(gguf_source, "blk.0.ffn_gate.weight");
  add(gguf_source, "blk.0.ffn_up.weight");
  add(gguf_source, "blk.0.ffn_down.weight");

  // Qwen3-0.6B geometry: hidden_size=1024, heads=16, head_dim=128 (16*128=2048 != 1024), tied.
  const std::vector<SourceValue> gguf_values{
      {.key = "qwen3.context_length", .value = std::int64_t{40960}},
      {.key = "qwen3.embedding_length", .value = std::int64_t{1024}},
      {.key = "qwen3.block_count", .value = std::int64_t{1}},
      {.key = "qwen3.feed_forward_length", .value = std::int64_t{3072}},
      {.key = "qwen3.attention.head_count", .value = std::int64_t{16}},
      {.key = "qwen3.attention.head_count_kv", .value = std::int64_t{8}},
      {.key = "qwen3.attention.key_length", .value = std::int64_t{128}},
      {.key = "qwen3.attention.value_length", .value = std::int64_t{128}},
      {.key = "qwen3.attention.layer_norm_rms_epsilon", .value = 1e-6},
      {.key = "qwen3.rope.freq_base", .value = 1000000.0},
  };
  const auto gguf_spec = Synthesize(mappings::Qwen3Mapping(), gguf_source, gguf_values);
  ASSERT_TRUE(gguf_spec.has_value()) << gguf_spec.error();
  const ComponentRef& gguf_attn = gguf_spec->stages[0].layers[0].components[0];
  EXPECT_EQ(gguf_attn.kind, "attention.dense");
  EXPECT_EQ(P(gguf_attn, "key_dim").value, ParamValue(std::int64_t{128}));
  EXPECT_EQ(P(gguf_attn, "value_dim").value, ParamValue(std::int64_t{128}));
  EXPECT_EQ(P(gguf_attn, "rope_dims").value, ParamValue(std::int64_t{128}));
  EXPECT_DOUBLE_EQ(std::get<double>(P(gguf_attn, "scale").value), 1.0 / std::sqrt(128.0));
  EXPECT_EQ(P(gguf_attn, "rotation").value, ParamValue(std::string("neox")));
  EXPECT_EQ(P(gguf_attn, "qk_norm").value, ParamValue(true));
  EXPECT_EQ(P(gguf_attn, "qkv_bias").value, ParamValue(false));
  EXPECT_DOUBLE_EQ(std::get<double>(P(gguf_attn, "rope_base").value), 1000000.0);
  EXPECT_DOUBLE_EQ(std::get<double>(P(gguf_attn, "eps").value), 1e-6);
  EXPECT_EQ(Tensor(gguf_attn, "q_norm"), "blk.0.attn_q_norm.weight");
  EXPECT_EQ(Tensor(gguf_attn, "k_norm"), "blk.0.attn_k_norm.weight");
  EXPECT_EQ(gguf_spec->stages[0].heads.output->weights[0].tensor, "token_embd.weight");

  // HF safetensors dialect: untied output head, explicit head_dim (no value_length key).
  Source hf_source = gguf_source;
  hf_source.container = "safetensors";
  add(hf_source, "output.weight");
  std::vector<SourceValue> hf_values{
      {.key = "qwen3.context_length", .value = std::int64_t{40960}},
      {.key = "qwen3.embedding_length", .value = std::int64_t{4096}},
      {.key = "qwen3.block_count", .value = std::int64_t{1}},
      {.key = "qwen3.feed_forward_length", .value = std::int64_t{12288}},
      {.key = "qwen3.attention.head_count", .value = std::int64_t{32}},
      {.key = "qwen3.attention.head_count_kv", .value = std::int64_t{8}},
      {.key = "qwen3.attention.key_length", .value = std::int64_t{128}},
      {.key = "qwen3.attention.layer_norm_rms_epsilon", .value = 1e-6},
      {.key = "qwen3.rope.freq_base", .value = 1000000.0},
      {.key = "hidden_act", .value = std::string("silu")},
      {.key = "attention_bias", .value = false},
      {.key = "use_sliding_window", .value = false},
  };
  const auto hf_spec = Synthesize(mappings::Qwen3Mapping(), hf_source, hf_values);
  ASSERT_TRUE(hf_spec.has_value()) << hf_spec.error();
  const ComponentRef& hf_attn = hf_spec->stages[0].layers[0].components[0];
  EXPECT_EQ(P(hf_attn, "key_dim").value, ParamValue(std::int64_t{128}));
  EXPECT_EQ(P(hf_attn, "value_dim").value, ParamValue(std::int64_t{128}));
  EXPECT_EQ(P(hf_attn, "rotation").value, ParamValue(std::string("neox")));
  EXPECT_EQ(P(hf_attn, "qk_norm").value, ParamValue(true));
  EXPECT_EQ(P(hf_attn, "qkv_bias").value, ParamValue(false));
  EXPECT_EQ(hf_spec->stages[0].heads.output->weights[0].tensor, "output.weight");

  // use_sliding_window=true is refused honestly.
  hf_values.back().value = true;
  EXPECT_FALSE(Synthesize(mappings::Qwen3Mapping(), hf_source, hf_values).has_value());
}

// The dense decoders' rope.scaling.type, on the GGUF and HF (safetensors)
// dialects: absent, none or default leave frequencies unscaled (a factor
// other than 1 beside them is ambiguous and refused); yarn and llama3 select
// their component flags with the factor and original context; linear is a
// frequency scale of 1 / factor and never YaRN; dynamic and every other type
// are refused rather than run as YaRN.
TEST(MappingTest, DenseDecoderRopeScalingTypesMapOrRefuse) {
  struct Case {
    std::string_view type;  // empty: no rope.scaling.type key
    std::optional<double> factor;
    bool context = true;  // carry rope.scaling.original_context_length
    bool ok = true;
    std::string_view flag{};  // "yarn" or "llama3_rope", else neither
    double rope_scale = 1.0;
  };
  const std::array cases{
      Case{.type = {}, .factor = std::nullopt},
      Case{.type = {}, .factor = 1.0},
      Case{.type = {}, .factor = 4.0, .ok = false},
      Case{.type = {}, .factor = 4.0, .context = false, .ok = false},
      Case{.type = "none", .factor = std::nullopt},
      Case{.type = "none", .factor = 4.0, .ok = false},
      Case{.type = "default", .factor = 1.0},
      Case{.type = "default", .factor = 4.0, .ok = false},
      Case{.type = "yarn", .factor = 4.0, .flag = "yarn"},
      Case{.type = "llama3", .factor = 32.0, .flag = "llama3_rope"},
      Case{.type = "linear", .factor = 4.0, .rope_scale = 0.25},
      Case{.type = "linear", .factor = 4.0, .context = false, .rope_scale = 0.25},
      Case{.type = "linear", .factor = std::nullopt},
      Case{.type = "dynamic", .factor = 2.0, .ok = false},
      Case{.type = "dynamic", .factor = 2.0, .context = false, .ok = false},
      Case{.type = "longrope", .factor = 2.0, .ok = false},
  };
  for (const auto container : {"gguf", "safetensors"}) {
    Source source{.architecture = "llama", .container = std::string(container)};
    for (const auto* name :
         {"token_embd.weight", "output_norm.weight", "output.weight", "blk.0.attn_norm.weight",
          "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
          "blk.0.attn_output.weight", "blk.0.ffn_norm.weight", "blk.0.ffn_gate.weight",
          "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"})
      source.tensors.push_back({.name = name});
    const Mapping& mapping = mappings::LlamaMapping();
    for (const Case& c : cases) {
      SCOPED_TRACE(std::format("{} type '{}' factor {} context {}", container, c.type,
                               c.factor.value_or(0.0), c.context));
      std::vector<SourceValue> values{
          {.key = "llama.context_length", .value = std::int64_t{131072}},
          {.key = "llama.embedding_length", .value = std::int64_t{2048}},
          {.key = "llama.block_count", .value = std::int64_t{1}},
          {.key = "llama.feed_forward_length", .value = std::int64_t{8192}},
          {.key = "llama.attention.head_count", .value = std::int64_t{32}},
          {.key = "llama.attention.head_count_kv", .value = std::int64_t{8}},
          {.key = "llama.attention.key_length", .value = std::int64_t{64}},
          {.key = "llama.attention.value_length", .value = std::int64_t{64}},
          {.key = "llama.attention.layer_norm_rms_epsilon", .value = 1e-5},
          {.key = "llama.rope.dimension_count", .value = std::int64_t{64}},
          {.key = "llama.rope.freq_base", .value = 500000.0},
      };
      if (!c.type.empty())
        values.push_back({.key = "llama.rope.scaling.type", .value = std::string(c.type)});
      if (c.factor) values.push_back({.key = "llama.rope.scaling.factor", .value = *c.factor});
      if (c.context)
        values.push_back(
            {.key = "llama.rope.scaling.original_context_length", .value = std::int64_t{8192}});
      if (c.type == "llama3") {
        values.push_back({.key = "llama.rope.scaling.low_freq_factor", .value = 1.0});
        values.push_back({.key = "llama.rope.scaling.high_freq_factor", .value = 4.0});
      }
      if (c.type == "yarn") {
        values.push_back({.key = "llama.rope.scaling.yarn_beta_fast", .value = 32.0});
        values.push_back({.key = "llama.rope.scaling.yarn_beta_slow", .value = 1.0});
      }
      const auto spec = Synthesize(mapping, source, values);
      if (!c.ok) {
        ASSERT_FALSE(spec.has_value());
        EXPECT_NE(spec.error().find("rope.scaling"), std::string::npos) << spec.error();
        continue;
      }
      ASSERT_TRUE(spec.has_value()) << spec.error();
      const ComponentRef& attn = spec->stages[0].layers[0].components[0];
      ASSERT_EQ(attn.kind, "attention.dense");
      const auto flag = [&](std::string_view name) {
        const Param* p = attn.Find(name);
        return p != nullptr && std::get<bool>(p->value);
      };
      EXPECT_EQ(flag("yarn"), c.flag == "yarn");
      EXPECT_EQ(flag("llama3_rope"), c.flag == "llama3_rope");
      EXPECT_DOUBLE_EQ(std::get<double>(P(attn, "rope_scale").value), c.rope_scale);
      const Param* factor = attn.Find("rope_factor");
      if (c.flag.empty()) {
        EXPECT_EQ(factor, nullptr);
        EXPECT_EQ(attn.Find("yarn_context"), nullptr);
      } else {
        ASSERT_NE(factor, nullptr);
        EXPECT_DOUBLE_EQ(std::get<double>(factor->value), *c.factor);
        EXPECT_EQ(P(attn, "yarn_context").value, ParamValue(std::int64_t{8192}));
      }
      if (c.flag == "llama3_rope") {
        EXPECT_DOUBLE_EQ(std::get<double>(P(attn, "high_freq_factor").value), 4.0);
        EXPECT_EQ(attn.Find("beta_fast"), nullptr);
      }
      if (c.flag == "yarn") {
        EXPECT_DOUBLE_EQ(std::get<double>(P(attn, "beta_fast").value), 32.0);
        EXPECT_EQ(attn.Find("high_freq_factor"), nullptr);
        EXPECT_EQ(attn.Find("yarn_truncate"), nullptr);  // rounded, the default
        // truncate: false is honored as the unrounded range, never rounded.
        auto unrounded = values;
        unrounded.push_back({.key = "llama.rope.scaling.truncate", .value = false});
        const auto honored = Synthesize(mapping, source, unrounded);
        ASSERT_TRUE(honored.has_value()) << honored.error();
        EXPECT_FALSE(
            std::get<bool>(P(honored->stages[0].layers[0].components[0], "yarn_truncate").value));
      }
    }
  }
}

// A dialect that respells a source key respells the gates reading it
// (ParamRule::when_key) with the rules themselves: otherwise a gate would
// see the key absent while its rule reads the key present (linear refused
// as a type no flag implements; an absent-type requirement applied).
TEST(MappingTest, DialectKeySpellingRespellsSourceKeyGates) {
  auto canonical = mappings::LlamaMapping();
  auto dialect = canonical.dialects.front();
  ASSERT_EQ(dialect.container, "gguf");
  const std::array keys{SourceKey{"rope.scaling.type", "rope.scaling.kind"}};
  dialect.keys = keys;
  canonical.dialects = std::span(&dialect, 1);
  ASSERT_TRUE(ValidateMapping(canonical)) << ValidateMapping(canonical).error();
  const auto resolved = ResolveSourceMapping(canonical, "llama", "gguf");
  ASSERT_TRUE(resolved) << resolved.error();
  std::size_t gated = 0;
  for (const auto& rule : resolved->mapping.params) {
    EXPECT_NE(rule.when_key, "rope.scaling.type") << rule.slot << "." << rule.param;
    if (!rule.when_key.empty()) {
      EXPECT_EQ(rule.when_key, "rope.scaling.kind");
      ++gated;
    }
  }
  EXPECT_GT(gated, 0U);

  Source source{.architecture = "llama", .container = "gguf"};
  for (const auto* name :
       {"token_embd.weight", "output_norm.weight", "output.weight", "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
        "blk.0.attn_output.weight", "blk.0.ffn_norm.weight", "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"})
    source.tensors.push_back({.name = name});
  const std::vector<SourceValue> values{
      {.key = "llama.context_length", .value = std::int64_t{131072}},
      {.key = "llama.embedding_length", .value = std::int64_t{2048}},
      {.key = "llama.block_count", .value = std::int64_t{1}},
      {.key = "llama.feed_forward_length", .value = std::int64_t{8192}},
      {.key = "llama.attention.head_count", .value = std::int64_t{32}},
      {.key = "llama.attention.head_count_kv", .value = std::int64_t{8}},
      {.key = "llama.attention.key_length", .value = std::int64_t{64}},
      {.key = "llama.attention.value_length", .value = std::int64_t{64}},
      {.key = "llama.attention.layer_norm_rms_epsilon", .value = 1e-5},
      {.key = "llama.rope.dimension_count", .value = std::int64_t{64}},
      {.key = "llama.rope.freq_base", .value = 500000.0},
      {.key = "llama.rope.scaling.kind", .value = std::string("linear")},
      {.key = "llama.rope.scaling.factor", .value = 4.0},
  };
  const auto spec = Synthesize(canonical, source, values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const ComponentRef& attn = spec->stages[0].layers[0].components[0];
  ASSERT_EQ(attn.kind, "attention.dense");
  EXPECT_DOUBLE_EQ(std::get<double>(P(attn, "rope_scale").value), 0.25);
  EXPECT_EQ(attn.Find("rope_factor"), nullptr);
}

TEST(MappingTest, CheckLayerFlagsRefusesFlagWhenScheduleResolvesToAllA) {
  const Mapping& canonical = mappings::Gemma4Mapping();
  const auto source = test_support::Gemma4Source(26);
  auto resolved = ResolveSourceMapping(canonical, source.architecture, source.container);
  ASSERT_TRUE(resolved);
  Mapping& m = resolved->mapping;
  m.layer_flag_type = 'g';
  m.layer_type_key = "explicit_types";
  auto values = *fam::Gemma4Values(fam::Gemma4_26BA4B());
  const auto count = std::ranges::find(values, "gemma4.block_count", &SourceValue::key);
  ASSERT_NE(count, values.end());
  const auto layers = std::get<std::int64_t>(count->value);
  std::string types;
  for (std::int64_t layer = 0; layer < layers; ++layer)
    types.push_back(m.layer_types[static_cast<std::size_t>(layer) % m.layer_types.size()]);
  values.push_back({"gemma4.explicit_types", std::move(types)});
  const auto s = Synthesize(m, source, values);
  ASSERT_FALSE(s.has_value());
  EXPECT_NE(s.error().find("not of the mapping's layer types"), std::string::npos) << s.error();
}

TEST(MappingTest, ContainerLookupIsExactAndUnknownVariantsRefuse) {
  for (const Mapping* mapping : Mappings())
    for (const auto container : mapping->containers)
      EXPECT_EQ(FindMapping(mapping->architecture, container, mapping->version), mapping);
  EXPECT_EQ(FindMapping("gemma2", "safetensors"), &mappings::Gemma2Mapping());
  EXPECT_EQ(FindMapping("gemma3_text", "safetensors"), &mappings::Gemma3Mapping());
  EXPECT_EQ(FindMapping("gemma3", "safetensors"), &mappings::Gemma3Mapping());
  EXPECT_EQ(FindMapping("qwen4exp", "exl3"), &mappings::Qwen38Mapping());
  EXPECT_EQ(FindMapping("qwen4exp-mtp", "exl3"), &mappings::Qwen38MtpNativeMapping());
  EXPECT_EQ(FindMapping("qwen4exp", "unknown-container"), nullptr);
  EXPECT_EQ(FindMapping("qwen4exp", ""), nullptr);
  EXPECT_EQ(FindMapping("qwen4exp-mtp", "gguf"), &mappings::Qwen38MtpMapping());
  EXPECT_EQ(FindMapping("qwen4exp-mtp", "safetensors"), &mappings::Qwen38MtpNativeMapping());
  auto values = fam::Gemma2Values(fam::Gemma2_2B());
  ASSERT_TRUE(values);
  auto source = test_support::Gemma2Source();
  source.container = "safetensors";
  EXPECT_FALSE(Synthesize(mappings::Gemma2Mapping(), source, *values));
}

TEST(MappingTest, ContainerLookupSelectsRegisteredSpatialRecipeAliasesAndRefusesAmbiguity) {
  static constexpr StageRecipe recipe{.name = "transformer", .role = StageRole::kDenoiser};
  static constexpr std::array<std::string_view, 1> aliases{"DiffusionTransformer"};
  static constexpr std::array<std::string_view, 1> containers{"safetensors"};
  static constexpr Mapping denoiser{.architecture = "fixture_denoiser",
                                    .source_architectures = aliases,
                                    .pipeline = PipelineKind::kImage,
                                    .role = StageRole::kDenoiser,
                                    .stage = "transformer",
                                    .stage_recipe = &recipe,
                                    .containers = containers};
  static constexpr std::array<const Mapping*, 1> registry{&denoiser};
  ASSERT_TRUE(ValidateMapping(denoiser));
  EXPECT_EQ(FindMapping(registry, "DiffusionTransformer", "safetensors"), &denoiser);
  EXPECT_EQ(FindMapping(registry, "diffusiontransformer", "safetensors"), nullptr);
  EXPECT_EQ(FindMapping(registry, "fixture_denoiser", "safetensors"), &denoiser);

  static constexpr StageRecipe vae_recipe{.name = "vae", .role = StageRole::kVae};
  static constexpr Mapping vae{.architecture = "fixture_vae",
                               .source_architectures = aliases,
                               .pipeline = PipelineKind::kImage,
                               .role = StageRole::kVae,
                               .stage = "vae",
                               .stage_recipe = &vae_recipe,
                               .containers = containers};
  static constexpr std::array<const Mapping*, 2> ambiguous{&denoiser, &vae};
  EXPECT_EQ(FindMapping(ambiguous, "DiffusionTransformer", "safetensors"), nullptr);
  static constexpr std::array<std::string_view, 1> malformed_aliases{"Diffusion Transformer"};
  auto malformed = denoiser;
  malformed.source_architectures = malformed_aliases;
  EXPECT_FALSE(ValidateMapping(malformed));
  static constexpr std::array<std::string_view, 2> duplicate_aliases{"DiffusionTransformer",
                                                                     "DiffusionTransformer"};
  malformed.source_architectures = duplicate_aliases;
  EXPECT_FALSE(ValidateMapping(malformed));
}

// The mappings' one value language (expr.h): absent values fall through
// kFirst and are refused by a strict read, arithmetic is checked, lists and
// tensors read by index, an environment's names are one namespace.
TEST(ValueLanguageTest, AbsenceArithmeticListsAndTensorsHaveOneMeaning) {
  using ex::At;
  using ex::AtBack;
  using ex::E;
  using ex::First;
  using ex::I;
  using ex::Present;
  using ex::V;
  const std::vector<SourceValue> values{{"a", std::int64_t{6}},
                                        {"list", std::vector<std::int64_t>{1, 2, 3}},
                                        {"real", -0.0},
                                        {"flag", true}};
  const SourceValuesEnv env(values);
  static constexpr auto a = V("a");
  static constexpr auto missing = V("missing");
  static constexpr auto two = I(2);
  static constexpr auto first = First(missing, a);
  EXPECT_EQ(**Evaluate(first, env), ParamValue(std::int64_t{6}));
  EXPECT_FALSE(Evaluate(missing, env));                      // strict: refused
  EXPECT_FALSE(*Evaluate(missing, env, {.strict = false}));  // lenient: absent
  static constexpr auto present = Present(missing);
  EXPECT_EQ(**Evaluate(present, env), ParamValue(false));
  static constexpr auto quotient = E(ExprKind::kDivideExact, a, two);
  EXPECT_EQ(**Evaluate(quotient, env), ParamValue(std::int64_t{3}));
  static constexpr auto four = I(4);
  static constexpr auto inexact = E(ExprKind::kDivideExact, a, four);
  EXPECT_FALSE(Evaluate(inexact, env));
  static constexpr auto big = I(std::numeric_limits<std::int64_t>::max());
  static constexpr auto overflow = E(ExprKind::kAdd, big, a);
  EXPECT_FALSE(Evaluate(overflow, env));
  static constexpr auto list = V("list");
  static constexpr auto second = At(list, 1);
  static constexpr auto last = AtBack(list, 0);
  static constexpr auto past = At(list, 3);
  EXPECT_EQ(**Evaluate(second, env), ParamValue(std::int64_t{2}));
  EXPECT_EQ(**Evaluate(last, env), ParamValue(std::int64_t{3}));
  EXPECT_FALSE(Evaluate(past, env));
  // A ParamRule's real (kFinite) has no negative zero; a transform refuses
  // what is not finite.
  static constexpr auto real = V("real");
  static constexpr auto finite = ex::U(ExprKind::kFinite, real);
  const auto zero = Evaluate(finite, env);
  ASSERT_TRUE(zero && *zero);
  EXPECT_FALSE(std::signbit(std::get<double>(**zero)));
  static constexpr auto reciprocal = ex::U(ExprKind::kReciprocal, real);
  EXPECT_FALSE(Evaluate(reciprocal, env));
  // Structure: an operand missing, or a cycle, is refused.
  Expr cycle{.kind = ExprKind::kAdd, .right = &two};
  cycle.left = &cycle;
  EXPECT_FALSE(CheckExpr(cycle));
  static constexpr Expr incomplete{.kind = ExprKind::kAdd, .left = &two};
  EXPECT_FALSE(CheckExpr(incomplete));
  EXPECT_TRUE(CheckExpr(first));
  EXPECT_TRUE(ReadsEnvironment(first));
  EXPECT_TRUE(ReadsEnvironment(quotient));
  static constexpr auto constant = E(ExprKind::kMultiply, two, four);
  EXPECT_FALSE(ReadsEnvironment(constant));
}

// A requirement lowered into the value language (CheckRequirement, which
// the importer's profile check and Synthesize share) keeps the ParamRule
// meaning it had: typed reads, a gate on another key's text or absence, a
// flag's string alias, a ratio read where its key is absent, and a
// transformed value compared with the untransformed literal.
TEST(ValueLanguageTest, LoweredRequirementsKeepTheirRuleMeaning) {
  using enum RequirementState;
  const Mapping m{};
  const auto state =
      [&](const ParamRule& rule,
          std::vector<SourceValue> values) -> std::expected<RequirementState, std::string> {
    const SourceValuesEnv env(values);
    return CheckRequirement(m, rule, env);
  };
  const auto integer = mappings::RequireInt("a", 6, false);
  EXPECT_EQ(state(integer, {{"a", std::int64_t{6}}}), kHolds);
  EXPECT_EQ(state(integer, {{"a", std::int64_t{7}}}), kDiffers);
  EXPECT_EQ(state(integer, {}), kAbsent);
  EXPECT_EQ(state(mappings::RequireInt("a", 6, true), {}), kNotApplied);
  EXPECT_FALSE(state(integer, {{"a", 6.0}}));  // a real is not an integer
  EXPECT_EQ(state(mappings::RequireReal("r", 2.0, false), {{"r", std::int64_t{2}}}), kHolds);
  const auto text = mappings::Require("act", "silu", false);
  EXPECT_EQ(state(text, {{"act", std::string("silu")}}), kHolds);
  EXPECT_EQ(state(text, {{"act", std::string("gelu")}}), kDiffers);
  EXPECT_FALSE(state(text, {{"act", std::int64_t{3}}}));
  // A flag, or its string alias.
  const ParamRule causal{
      .key = "causal", .type = ValueType::kBool, .value = {.flag = false}, .flag_text = "vision"};
  EXPECT_EQ(state(causal, {{"causal", std::string("vision")}}), kHolds);
  EXPECT_EQ(state(causal, {{"causal", false}}), kHolds);
  EXPECT_EQ(state(causal, {{"causal", true}}), kDiffers);
  EXPECT_FALSE(state(causal, {{"causal", std::string("other")}}));
  // Gated on another key's text, or on its absence.
  const ParamRule gated{.key = "f",
                        .type = ValueType::kInt,
                        .value = {.integer = 2},
                        .when_key = "t",
                        .when_value = "yarn"};
  EXPECT_EQ(state(gated, {{"t", std::string("yarn")}, {"f", std::int64_t{2}}}), kHolds);
  EXPECT_EQ(state(gated, {{"t", std::string("yarn")}, {"f", std::int64_t{3}}}), kDiffers);
  EXPECT_EQ(state(gated, {{"t", std::string("none")}, {"f", std::int64_t{3}}}), kNotApplied);
  EXPECT_EQ(state(gated, {{"t", std::int64_t{5}}}), kNotApplied);
  EXPECT_EQ(state(gated, {{"f", std::int64_t{3}}}), kNotApplied);
  auto unless_present = gated;
  unless_present.when_value = {};
  EXPECT_EQ(state(unless_present, {{"t", std::string("yarn")}}), kNotApplied);
  EXPECT_EQ(state(unless_present, {{"f", std::int64_t{2}}}), kHolds);
  // A ratio where the key is absent; the key itself first.
  const ParamRule ratio{.key = "hd",
                        .numerator_key = "w",
                        .divisor_key = "h",
                        .type = ValueType::kInt,
                        .value = {.integer = 4}};
  EXPECT_EQ(state(ratio, {{"w", std::int64_t{8}}, {"h", std::int64_t{2}}}), kHolds);
  EXPECT_EQ(state(ratio, {{"hd", std::int64_t{5}}, {"w", std::int64_t{8}}, {"h", std::int64_t{2}}}),
            kDiffers);
  EXPECT_FALSE(state(ratio, {{"w", std::int64_t{9}}, {"h", std::int64_t{2}}}));
  EXPECT_EQ(state(ratio, {{"w", std::int64_t{8}}}), kAbsent);
  // The source's value transformed, the literal not.
  const ParamRule reciprocal{.key = "r",
                             .type = ValueType::kReal,
                             .transform = Transform::kReciprocal,
                             .value = {.real = 0.5}};
  EXPECT_EQ(state(reciprocal, {{"r", 2.0}}), kHolds);
  EXPECT_EQ(state(reciprocal, {{"r", 0.5}}), kDiffers);
  EXPECT_FALSE(state(reciprocal, {{"r", 0.0}}));
}

TEST(MappingTest, MingSpatialRecipesUseExactSourceClassesAndRoles) {
  const auto& transformer = mappings::MingTransformerMapping();
  const auto& vae = mappings::QwenImageVaeMapping();
  ASSERT_TRUE(ValidateMapping(transformer));
  ASSERT_TRUE(ValidateMapping(vae));
  EXPECT_EQ(FindMapping("DiffusionTransformer", "safetensors"), &transformer);
  EXPECT_EQ(FindMapping("diffusiontransformer", "safetensors"), nullptr);
  EXPECT_EQ(transformer.architecture, "diffusion_transformer");
  EXPECT_EQ(transformer.stage_recipe->role, StageRole::kDenoiser);
  EXPECT_EQ(FindMapping("AutoencoderKLQwenImage", "safetensors"), &vae);
  EXPECT_EQ(FindMapping("AutoencoderKLQwenImage21", "safetensors"), &vae);
  EXPECT_EQ(vae.architecture, "qwen_image_vae");
  EXPECT_EQ(vae.stage_recipe->role, StageRole::kVae);
}

TEST(MappingTest, GemmaRegistryHasOneArchitectureWithExplicitUnambiguousDialects) {
  EXPECT_EQ(std::ranges::count_if(Mappings(),
                                  [](const auto* m) {
                                    return m->architecture == "gemma2" ||
                                           m->architecture == "gemma3" ||
                                           m->architecture == "gemma3_text";
                                  }),
            2);
  EXPECT_EQ(FindMapping("gemma3_text", "gguf"), nullptr);
  EXPECT_EQ(FindMapping("gemma2", "mlx"), nullptr);
  EXPECT_EQ(FindMapping("gemma3", "safetensors", 2), nullptr);
  auto canonical = mappings::Gemma3Mapping();
  auto selected = ResolveSourceMapping(canonical, "gemma3_text", "safetensors");
  ASSERT_TRUE(selected) << selected.error();
  EXPECT_EQ(selected->mapping.slots.data(), canonical.slots.data());
  EXPECT_EQ(selected->mapping.policies.data(), canonical.policies.data());
  EXPECT_EQ(selected->mapping.serving, canonical.serving);
  EXPECT_EQ(selected->mapping.architecture, "gemma3_text");
  const auto& native = canonical.dialects[1];
  std::array duplicate{native, native};
  canonical.dialects = duplicate;
  EXPECT_FALSE(ValidateMapping(canonical));
  EXPECT_FALSE(SupportsSource(canonical, "gemma3_text", "safetensors"));
  EXPECT_FALSE(ResolveSourceMapping(canonical, "gemma3_text", "safetensors"));
  auto dialect = native;
  canonical.dialects = std::span(&dialect, 1);
  const auto override = native.overrides.front();
  std::array overrides{override, override};
  dialect.overrides = overrides;
  EXPECT_FALSE(ValidateMapping(canonical));
  overrides[1].param = "unknown";
  EXPECT_FALSE(ValidateMapping(canonical));
  dialect = native;
  const std::array bad_key{SourceKey{"unknown", "hidden_size"}};
  dialect.keys = bad_key;
  EXPECT_FALSE(ValidateMapping(canonical));
  dialect = native;
  const std::array duplicate_key{SourceKey{"embedding_length", "hidden_size"},
                                 SourceKey{"embedding_length", "width"}};
  dialect.keys = duplicate_key;
  EXPECT_FALSE(ValidateMapping(canonical));
  dialect = native;
  const std::array bad_part{TensorPartOverride{"attention", "missing"}};
  dialect.parts = bad_part;
  EXPECT_FALSE(ValidateMapping(canonical));
  dialect = native;
  const std::array bad_tensor{
      TensorRule{.pattern = "unknown.weight", .slot = "unknown", .role = "q"}};
  dialect.tensors = bad_tensor;
  EXPECT_FALSE(ValidateMapping(canonical));
  dialect = native;
  std::vector<TensorRule> over_budget(kMaxMappingRules + 1);
  dialect.tensors = over_budget;
  EXPECT_FALSE(ResolveSourceMapping(canonical, dialect.architecture, dialect.container));
  dialect = native;
  std::vector<TensorRule> duplicate_tensors(canonical.tensors.begin(), canonical.tensors.end());
  duplicate_tensors.push_back(duplicate_tensors.front());
  dialect.tensors = duplicate_tensors;
  EXPECT_FALSE(ValidateMapping(canonical));
  dialect = native;
  const std::array bad_alias{TensorAlias{"model.weight", "missing.weight"}};
  dialect.tensor_aliases = bad_alias;
  EXPECT_FALSE(ValidateMapping(canonical));
  dialect = native;
  const std::array bad_fold{FoldRule{.fold = "norm.times_two", .container = "safetensors"}};
  dialect.folds = bad_fold;
  EXPECT_FALSE(ValidateMapping(canonical));
}

TEST(MappingTest, DenseDecoderArchitecturesHaveOneCanonicalRegistryWithWireSpecificTensors) {
  std::vector<const Mapping*> seen;
  for (const auto architecture : {"qwen2", "qwen3", "llama", "mistral"}) {
    const auto count = std::ranges::count_if(
        Mappings(), [&](const Mapping* mapping) { return mapping->architecture == architecture; });
    EXPECT_EQ(count, 1) << architecture;
    const Mapping* canonical = FindMapping(architecture);
    ASSERT_NE(canonical, nullptr);
    EXPECT_FALSE(std::ranges::contains(seen, canonical)) << architecture;
    seen.push_back(canonical);
    EXPECT_EQ(FindMapping(architecture, "gguf"), canonical);
    EXPECT_EQ(FindMapping(architecture, "safetensors"), canonical);
    EXPECT_EQ(FindMapping(architecture, "exl3"), canonical);
    EXPECT_EQ(FindMapping(architecture, "mlx"), nullptr);
    for (const auto container : {"gguf", "safetensors", "exl3"}) {
      auto selected = ResolveSourceMapping(*canonical, architecture, container);
      ASSERT_TRUE(selected) << architecture << "/" << container << ": " << selected.error();
      EXPECT_EQ(selected->mapping.architecture, architecture);
      EXPECT_FALSE(selected->mapping.tensors.empty());
      EXPECT_EQ(selected->mapping.slots.data(), canonical->slots.data());
      EXPECT_EQ(selected->mapping.policies.data(), canonical->policies.data());
      if (std::string_view(container) == "exl3") {
        EXPECT_TRUE(std::ranges::any_of(selected->mapping.tensors, [](const TensorRule& rule) {
          return rule.part != format::PartRole::kData;
        }));
        EXPECT_FALSE(std::ranges::any_of(selected->mapping.tensors, [](const TensorRule& rule) {
          return rule.pattern.starts_with("blk.");
        }));
      } else if (std::string_view(container) == "safetensors") {
        EXPECT_TRUE(std::ranges::any_of(selected->mapping.tensors,
                                        [](const TensorRule& rule) { return rule.any_part; }));
        EXPECT_FALSE(std::ranges::any_of(selected->mapping.tensors, [](const TensorRule& rule) {
          return rule.part != format::PartRole::kData;
        }));
      } else {
        EXPECT_FALSE(std::ranges::any_of(selected->mapping.tensors, [](const TensorRule& rule) {
          return rule.any_part || rule.part != format::PartRole::kData;
        }));
      }
    }
  }
}

TEST(MappingTest, SignedZeroCanonicalizesAndContainerFoldsSuppressRules) {
  auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  values.push_back({.key = "test.zero", .value = -0.0});
  Mapping mapping = mappings::Gemma2Mapping();
  std::vector<ParamRule> params(mapping.params.begin(), mapping.params.end());
  params.push_back(
      {.slot = "embedding", .param = "zero", .key = "test.zero", .type = ValueType::kReal});
  params.push_back({.slot = "embedding",
                    .param = "again",
                    .type = ValueType::kBool,
                    .value = {.flag = true},
                    .unless_fold = "norm.plus_one"});
  mapping.params = params;
  for (const auto transform : {Transform::kNone, Transform::kSqrt}) {
    params[params.size() - 2].transform = transform;
    auto made = Synthesize(mapping, test_support::Gemma2Source(), values);
    ASSERT_TRUE(made) << made.error();
    const auto& embedding = *made->stages.front().embedding;
    ASSERT_NE(embedding.Find("zero"), nullptr);
    EXPECT_FALSE(std::signbit(std::get<double>(embedding.Find("zero")->value)));
    EXPECT_EQ(embedding.Find("again"), nullptr);
  }
}

TEST(MappingTest, FallbackPartsAndUnusedSharedTensorsAreRefused) {
  auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  Mapping mapping = mappings::Gemma2Mapping();
  std::vector<TensorRule> rules(mapping.tensors.begin(), mapping.tensors.end());
  auto output = std::ranges::find(rules, "output", &TensorRule::slot);
  ASSERT_NE(output, rules.end());
  output->part = format::PartRole::kBlockScales;
  mapping.tensors = rules;
  const auto wrong_part = Synthesize(mapping, test_support::Gemma2Source(), values);
  ASSERT_FALSE(wrong_part);
  EXPECT_NE(wrong_part.error().find("fallback tensor"), std::string::npos);

  mapping = mappings::Gemma2Mapping();
  rules.assign(mapping.tensors.begin(), mapping.tensors.end());
  rules.push_back(
      {.pattern = "shared_global", .slot = "attention", .role = "extra", .layer_types = "g"});
  mapping.tensors = rules;
  auto source = test_support::Gemma2Source();
  std::erase_if(source.tensors, [](const SourceTensor& tensor) {
    return tensor.name.starts_with("blk.") && !tensor.name.starts_with("blk.0.");
  });
  source.tensors.push_back({.name = "shared_global"});
  std::ranges::find(values, "gemma2.block_count", &SourceValue::key)->value = std::int64_t{1};
  const auto unused = Synthesize(mapping, source, values);
  ASSERT_FALSE(unused);
  EXPECT_NE(unused.error().find("no component instance"), std::string::npos);
}

// A tensor only a rule's fallback names (Llama 4 NVFP4's stacked gate_up
// scale, read by both the gate's and the up's scale rules) binds through
// the fallback; an unmatched tensor is still refused.
TEST(MappingTest, ATensorOnlyAFallbackNamesBindsThroughIt) {
  auto values = *fam::Gemma2Values(fam::Gemma2_2B());
  std::ranges::find(values, "gemma2.block_count", &SourceValue::key)->value = std::int64_t{1};
  Mapping mapping = mappings::Gemma2Mapping();
  std::vector<TensorRule> rules(mapping.tensors.begin(), mapping.tensors.end());
  for (const std::string_view role : {"extra_a", "extra_b"}) {
    rules.push_back({.pattern = role == "extra_a" ? "blk.{layer}.extra_a" : "blk.{layer}.extra_b",
                     .slot = "attention",
                     .role = role,
                     .optional = true,
                     .fallback = "blk.{layer}.extra_ab"});
  }
  mapping.tensors = rules;
  auto source = test_support::Gemma2Source();
  std::erase_if(source.tensors, [](const SourceTensor& tensor) {
    return tensor.name.starts_with("blk.") && !tensor.name.starts_with("blk.0.");
  });
  source.tensors.push_back({.name = "blk.0.extra_ab"});
  const auto made = Synthesize(mapping, source, values);
  ASSERT_TRUE(made) << made.error();
  int bound = 0;
  for (const auto& component : made->stages[0].layers[0].components) {
    for (const auto& weight : component.weights) {
      if (weight.tensor == "blk.0.extra_ab") ++bound;
    }
  }
  EXPECT_EQ(bound, 2);

  source.tensors.push_back({.name = "blk.0.extra_c"});
  const auto unmatched = Synthesize(mapping, source, values);
  ASSERT_FALSE(unmatched);
  EXPECT_NE(unmatched.error().find("matches none"), std::string::npos);
}

TEST(MappingTest, IntegerListRequirementsCannotEnterAnUnsupportedSchema) {
  Mapping mapping = mappings::Gemma2Mapping();
  std::vector<ParamRule> params(mapping.params.begin(), mapping.params.end());
  params.push_back({.key = "test.list", .type = ValueType::kInts});
  mapping.params = params;
  EXPECT_FALSE(ValidateMapping(mapping));
}

TEST(MappingTest, StringValuedLayerTypeKey) {
  Mapping m = mappings::Gemma2Mapping();
  m.layer_types = "lg";
  m.layer_type_key = "test.layer_types";
  m.layer_type_codes = {};
  ASSERT_TRUE(ValidateMapping(m));

  // Synthesize with 4 layers: "lglg"
  std::vector<SourceValue> values = *fam::Gemma2Values(fam::Gemma2_2B());
  std::ranges::find(values, "gemma2.block_count", &SourceValue::key)->value = std::int64_t{4};
  values.push_back({.key = "test.layer_types", .value = ParamValue(std::string("lglg"))});

  auto source = test_support::Gemma2Source();
  std::erase_if(source.tensors, [](const SourceTensor& t) {
    if (!t.name.starts_with("blk.")) return false;
    for (int i = 0; i < 4; ++i) {
      if (t.name.starts_with(std::format("blk.{}.", i))) return false;
    }
    return true;
  });
  auto spec = Synthesize(m, source, values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  EXPECT_EQ(spec->stages.front().layers.size(), 4U);

  // Too short string is refused
  values.back().value = ParamValue(std::string("lgl"));
  EXPECT_FALSE(Synthesize(m, source, values));

  // Invalid character is refused
  values.back().value = ParamValue(std::string("lglx"));
  EXPECT_FALSE(Synthesize(m, source, values));
}

TEST(MappingTest, DeclarativeCompanionSynthesisViaSynthesize) {
  const std::uint32_t size = 26;
  const auto& p = G4(size);
  const auto& a = fam::Gemma4Assistant26();
  auto target_values = *fam::Gemma4Values(p);
  auto assistant_values = *fam::Gemma4AssistantValues(a, p);

  std::vector<SourceValue> combined_values = target_values;
  for (const auto& v : assistant_values) {
    if (!std::ranges::contains(combined_values, v.key, &SourceValue::key)) {
      combined_values.push_back(v);
    }
  }

  const auto assistant_m = mappings::Gemma4AssistantMapping();
  Mapping drafter_m = assistant_m;
  drafter_m.architecture = "gemma4-drafter";
  drafter_m.dialects = {};
  std::vector<std::string> pattern_strings;
  std::vector<TensorRule> drafter_rules;
  for (const TensorRule& r : assistant_m.tensors) {
    auto rule = r;
    if (!rule.target) {
      pattern_strings.push_back("drafter." + std::string(rule.pattern));
      rule.pattern = pattern_strings.back();
    }
    drafter_rules.push_back(rule);
  }
  drafter_m.tensors = drafter_rules;

  Source combined_source = test_support::Gemma4Source(size);
  Source as_source = test_support::Gemma4AssistantSource(size);
  for (SourceTensor t : as_source.tensors) {
    t.name = "drafter." + t.name;
    combined_source.tensors.push_back(std::move(t));
  }

  Mapping m = mappings::Gemma4Mapping();
  m.companion = &drafter_m;

  auto synthesized = Synthesize(m, combined_source, combined_values);
  ASSERT_TRUE(synthesized.has_value()) << synthesized.error();
  ASSERT_EQ(synthesized->stages.size(), 2U);
  EXPECT_EQ(synthesized->stages[0].name, "target");
  EXPECT_EQ(synthesized->stages[1].name, "assistant");
  EXPECT_EQ(synthesized->stages[1].role, StageRole::kDrafter);
  EXPECT_EQ(synthesized->stages[1].artifact, 0U);
  EXPECT_TRUE(components::ValidateSpec(*synthesized, combined_source.tensors).has_value());
}

TEST(SpecTest, ForwardReadsCyclesAndTargetAfterDrafterAreRefused) {
  auto spec = Fixture();
  spec.stages.front().reads.push_back(
      {.stage = "assistant", .kind = ReadKind::kState, .name = "kv"});
  Canonicalize(spec);
  EXPECT_FALSE(Validate(spec));
  spec = Fixture();
  std::ranges::reverse(spec.stages);
  EXPECT_FALSE(Validate(spec));
}

TEST(SpecTest, DraftingContractIsCanonicalShapeSpecificAndChangesIdentity) {
  auto model = Fixture();
  const auto original = model.Digest();
  for (const StageDrafting& contract :
       {StageDrafting{AnchoredDraft{}}, StageDrafting{BlockDraft{5, 42}},
        StageDrafting{MtpDraft{}}}) {
    model.stages.back().drafting = contract;
    Canonicalize(model);
    ASSERT_TRUE(Validate(model));
    const auto json = ToJson(model);
    const auto parsed = FromJson(json);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ(*parsed, model);
    EXPECT_EQ(ToJson(*parsed), json);
    EXPECT_NE(model.Digest(), original);
    auto target = model;
    target.stages.front().drafting = contract;
    EXPECT_FALSE(Validate(target));
  }
  for (const StageDrafting& contract :
       {StageDrafting{BlockDraft{0, 0}}, StageDrafting{BlockDraft{5, -1}},
        StageDrafting{BlockDraft{UINT32_MAX, 0}}}) {
    model.stages.back().drafting = contract;
    EXPECT_FALSE(Validate(model));
    EXPECT_FALSE(FromJson(ToJson(model)));
  }
  model.stages.back().drafting = AnchoredDraft{};
  const auto good = ToJson(model);
  const std::string needle = "\"drafting\":{\"kind\":\"anchored\"}";
  const auto offset = good.find(needle);
  ASSERT_NE(offset, std::string::npos);
  for (const std::string value :
       {R"({"kind":"unknown"})", R"({"kind":"mtp","depth":3})",
        R"({"kind":"block","max_proposals":5})", R"({"kind":"anchored","depth":3,"fill_token":0})",
        R"({"kind":"mtp","selected_head_ids":null})"}) {
    auto bad = good;
    bad.replace(offset, needle.size(), "\"drafting\":" + value);
    EXPECT_FALSE(FromJson(bad)) << value;
  }
}

TEST(SpecTest, BindStageScalarsRequiresBoundNamesAndAcceptsTheWholeVocabulary) {
  ModelSpec spec{.pipeline = PipelineKind::kImage};
  Stage flow{.name = "flow", .role = StageRole::kDenoiser};
  flow.stream.width = 4;
  flow.layers = {{{{.kind = "spatial.pad", .params = {{"height", std::int64_t{8}}}}}}};
  Stage vae{.name = "vae", .role = StageRole::kVae};
  vae.stream.width = 4;
  vae.layers = {{{{.kind = "spatial.pad", .params = {{"height", std::int64_t{8}}}}}}};
  vae.links = {{0, {}}};
  vae.exports = {1};
  vae.scalar_bindings = {{.component = 1, .parameter = "height", .source = "latent_height"}};
  spec.stages = {std::move(flow), std::move(vae)};
  Canonicalize(spec);
  ASSERT_TRUE(Validate(spec)) << Validate(spec).error();

  // A required scalar that is absent is refused.
  const std::array<StageScalar, 1> unknown{{{.name = "unknown_scalar", .value = 16}}};
  EXPECT_FALSE(BindStageScalars(spec, unknown));

  // Scalars no binding uses are accepted: the runtime supplies the whole
  // vocabulary to every stage (a flow stage binds three, a VAE two).
  const std::array<StageScalar, 2> extra{
      {{.name = "extra_scalar", .value = 32}, {.name = "latent_height", .value = 16}}};
  EXPECT_TRUE(BindStageScalars(spec, extra));
  std::vector<StageScalar> vocabulary;
  for (const auto name : kStageScalarNames) vocabulary.push_back({.name = name, .value = 16});
  EXPECT_TRUE(BindStageScalars(spec, vocabulary));

  // Unsorted or duplicated scalars, and more than kMaxNamed, are refused.
  const std::array<StageScalar, 2> unsorted{
      {{.name = "latent_height", .value = 16}, {.name = "extra_scalar", .value = 32}}};
  EXPECT_FALSE(BindStageScalars(spec, unsorted));
  const std::array<StageScalar, 2> twice{
      {{.name = "latent_height", .value = 16}, {.name = "latent_height", .value = 16}}};
  EXPECT_FALSE(BindStageScalars(spec, twice));
  std::vector<StageScalar> too_many(kMaxNamed + 1,
                                    StageScalar{.name = "latent_height", .value = 16});
  EXPECT_FALSE(BindStageScalars(spec, too_many));

  // Valid scalar binding succeeds and clears scalar_bindings on the bound stage.
  const std::array<StageScalar, 1> valid_scalar{{{.name = "latent_height", .value = 16}}};
  const auto bound = BindStageScalars(spec, valid_scalar);
  ASSERT_TRUE(bound) << bound.error();
  EXPECT_TRUE(bound->stages.back().scalar_bindings.empty());
  EXPECT_EQ(std::get<std::int64_t>(bound->stages.back().layers[0].components[0].params[0].value),
            16);

  // A binding to a name outside the closed vocabulary is refused when the
  // spec is validated (at import and admission), not at a request.
  for (const auto source : {"image_height", "image_rows"}) {
    auto foreign = spec;
    foreign.stages.back().scalar_bindings[0].source = source;
    const auto refused = Validate(foreign);
    ASSERT_FALSE(refused) << source;
    EXPECT_NE(refused.error().find("request scalar"), std::string::npos) << refused.error();
    EXPECT_FALSE(BindStageScalars(foreign, vocabulary)) << source;
  }
  for (const auto name : kStageScalarNames) EXPECT_TRUE(IsStageScalarName(name)) << name;
  EXPECT_FALSE(IsStageScalarName(""));
  EXPECT_FALSE(IsStageScalarName("image_rows"));
}

TEST(MappingTest, SynthesizeAndBuildStepForPhi3CommandRAndCohere2) {
  const auto add_tensor = [](spec::Source& s, std::string name,
                             std::initializer_list<std::uint64_t> ne) {
    s.tensors.push_back(
        {.name = std::move(name), .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne))});
  };

  const auto find_weight = [](const ComponentRef& c,
                              std::string_view role) -> const WeightBinding* {
    for (const auto& w : c.weights) {
      if (w.role == role) return &w;
    }
    return nullptr;
  };

  // 1. Phi3Mapping (short context & long context with LongRoPE)
  {
    spec::Source source{.architecture = "phi3", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "blk.0.attn_norm.weight", {64});
    add_tensor(source, "blk.0.attn_qkv.weight", {64, 192});
    add_tensor(source, "blk.0.attn_output.weight", {64, 64});
    add_tensor(source, "blk.0.ffn_norm.weight", {64});
    add_tensor(source, "blk.0.ffn_up.weight", {64, 256});
    add_tensor(source, "blk.0.ffn_down.weight", {128, 64});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    const std::vector<SourceValue> short_values{
        {.key = "phi3.context_length", .value = std::int64_t{4096}},
        {.key = "phi3.embedding_length", .value = std::int64_t{64}},
        {.key = "phi3.block_count", .value = std::int64_t{1}},
        {.key = "phi3.feed_forward_length", .value = std::int64_t{128}},
        {.key = "phi3.attention.head_count", .value = std::int64_t{4}},
        {.key = "phi3.attention.head_count_kv", .value = std::int64_t{4}},
        {.key = "phi3.attention.key_length", .value = std::int64_t{16}},
        {.key = "phi3.attention.value_length", .value = std::int64_t{16}},
        {.key = "phi3.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "phi3.rope.dimension_count", .value = std::int64_t{16}},
        {.key = "phi3.rope.freq_base", .value = 10000.0},
    };

    const auto short_spec = Synthesize(mappings::Phi3Mapping(), source, short_values);
    ASSERT_TRUE(short_spec.has_value()) << short_spec.error();
    const ComponentRef& short_attn = short_spec->stages[0].layers[0].components[0];
    const ComponentRef& short_ffn = short_spec->stages[0].layers[0].components[1];
    EXPECT_EQ(short_attn.kind, "attention.dense");
    const Param* p_qkv_fused = short_attn.Find("qkv_fused");
    ASSERT_NE(p_qkv_fused, nullptr);
    EXPECT_TRUE(std::get<bool>(p_qkv_fused->value));
    const Param* p_longrope_short = short_attn.Find("longrope");
    EXPECT_TRUE(p_longrope_short == nullptr || !std::get<bool>(p_longrope_short->value));
    EXPECT_EQ(short_ffn.kind, "ffn.glu");
    const Param* p_gated = short_ffn.Find("gated");
    ASSERT_NE(p_gated, nullptr);
    EXPECT_FALSE(std::get<bool>(p_gated->value));

    // StageLayout and BuildStep for short context
    const auto short_layout = components::StageLayout(*short_spec, 0, 4096, 64);
    ASSERT_TRUE(short_layout.has_value()) << short_layout.error();
    const components::Bindings short_bindings{.tensors = source.tensors, .state = &*short_layout};
    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};
    auto short_step = components::BuildStep(*short_spec, 0, shape, short_bindings);
    ASSERT_TRUE(short_step.has_value()) << short_step.error();

    // Now test long context LongRoPE:
    spec::Source long_source = source;
    add_tensor(long_source, "rope_factors_short.weight", {8});
    add_tensor(long_source, "rope_factors_long.weight", {8});
    std::vector<SourceValue> long_values = short_values;
    for (auto& v : long_values) {
      if (v.key == "phi3.context_length") v.value = std::int64_t{16384};
    }
    long_values.push_back({.key = "phi3.rope.scaling.type", .value = std::string("longrope")});
    long_values.push_back({.key = "phi3.rope.scaling.factor", .value = 4.0});
    long_values.push_back(
        {.key = "phi3.rope.scaling.original_context_length", .value = std::int64_t{4096}});

    const auto long_spec = Synthesize(mappings::Phi3Mapping(), long_source, long_values);
    ASSERT_TRUE(long_spec.has_value()) << long_spec.error();
    const ComponentRef& long_attn = long_spec->stages[0].layers[0].components[0];
    const Param* p_longrope = long_attn.Find("longrope");
    ASSERT_NE(p_longrope, nullptr);
    EXPECT_TRUE(std::get<bool>(p_longrope->value));
    const Param* p_factor = long_attn.Find("rope_factor");
    ASSERT_NE(p_factor, nullptr);
    EXPECT_DOUBLE_EQ(std::get<double>(p_factor->value), 4.0);
    const Param* p_yarn_ctx = long_attn.Find("yarn_context");
    ASSERT_NE(p_yarn_ctx, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_yarn_ctx->value), 4096);
    const WeightBinding* w_short = find_weight(long_attn, "rope_freqs_short");
    ASSERT_NE(w_short, nullptr);
    EXPECT_EQ(w_short->tensor, "rope_factors_short.weight");
    const WeightBinding* w_long = find_weight(long_attn, "rope_freqs_long");
    ASSERT_NE(w_long, nullptr);
    EXPECT_EQ(w_long->tensor, "rope_factors_long.weight");

    const auto long_layout = components::StageLayout(*long_spec, 0, 16384, 64);
    ASSERT_TRUE(long_layout.has_value()) << long_layout.error();
    const components::Bindings long_bindings{.tensors = long_source.tensors,
                                             .state = &*long_layout};
    auto long_step = components::BuildStep(*long_spec, 0, shape, long_bindings);
    ASSERT_TRUE(long_step.has_value()) << long_step.error();
  }

  // 2. CommandRMapping
  {
    spec::Source source{.architecture = "command-r", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "blk.0.attn_norm.weight", {64});
    add_tensor(source, "blk.0.attn_q.weight", {64, 64});
    add_tensor(source, "blk.0.attn_k.weight", {64, 32});
    add_tensor(source, "blk.0.attn_v.weight", {64, 32});
    add_tensor(source, "blk.0.attn_q_norm.weight", {16});
    add_tensor(source, "blk.0.attn_k_norm.weight", {16});
    add_tensor(source, "blk.0.attn_output.weight", {64, 64});
    add_tensor(source, "blk.0.ffn_gate.weight", {64, 128});
    add_tensor(source, "blk.0.ffn_up.weight", {64, 128});
    add_tensor(source, "blk.0.ffn_down.weight", {128, 64});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    const std::vector<SourceValue> values{
        {.key = "command-r.context_length", .value = std::int64_t{8192}},
        {.key = "command-r.embedding_length", .value = std::int64_t{64}},
        {.key = "command-r.block_count", .value = std::int64_t{1}},
        {.key = "command-r.feed_forward_length", .value = std::int64_t{128}},
        {.key = "command-r.attention.head_count", .value = std::int64_t{4}},
        {.key = "command-r.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "command-r.attention.key_length", .value = std::int64_t{16}},
        {.key = "command-r.attention.value_length", .value = std::int64_t{16}},
        {.key = "command-r.attention.layer_norm_epsilon", .value = 1e-5},
        {.key = "command-r.rope.dimension_count", .value = std::int64_t{16}},
        {.key = "command-r.rope.freq_base", .value = 10000.0},
        {.key = "command-r.logit_scale", .value = 0.5},
    };

    const auto spec = Synthesize(mappings::CommandRMapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    const ComponentRef& attn = spec->stages[0].layers[0].components[0];
    const ComponentRef& ffn = spec->stages[0].layers[0].components[1];
    const ComponentRef& final_norm = *spec->stages[0].heads.final_norm;
    const ComponentRef& output = *spec->stages[0].heads.output;

    const Param* p_attn_norm = attn.Find("norm");
    ASSERT_NE(p_attn_norm, nullptr);
    EXPECT_EQ(std::get<std::string>(p_attn_norm->value), "layer");
    const Param* p_attn_par = attn.Find("parallel");
    ASSERT_NE(p_attn_par, nullptr);
    EXPECT_TRUE(std::get<bool>(p_attn_par->value));
    const Param* p_attn_qk = attn.Find("qk_norm");
    ASSERT_NE(p_attn_qk, nullptr);
    EXPECT_TRUE(std::get<bool>(p_attn_qk->value));

    const Param* p_ffn_norm = ffn.Find("norm");
    ASSERT_NE(p_ffn_norm, nullptr);
    EXPECT_EQ(std::get<std::string>(p_ffn_norm->value), "layer");
    const Param* p_ffn_par = ffn.Find("parallel");
    ASSERT_NE(p_ffn_par, nullptr);
    EXPECT_TRUE(std::get<bool>(p_ffn_par->value));

    const Param* p_fn_norm = final_norm.Find("norm");
    ASSERT_NE(p_fn_norm, nullptr);
    EXPECT_EQ(std::get<std::string>(p_fn_norm->value), "layer");

    const Param* p_head_scale = output.Find("scale");
    ASSERT_NE(p_head_scale, nullptr);
    EXPECT_DOUBLE_EQ(std::get<double>(p_head_scale->value), 0.5);

    const auto layout = components::StageLayout(*spec, 0, 8192, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const components::Bindings bindings{.tensors = source.tensors, .state = &*layout};
    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};
    auto step = components::BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
  }

  // 3. Cohere2Mapping
  {
    spec::Source source{.architecture = "cohere2", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    for (std::uint32_t il = 0; il < 4; ++il) {
      add_tensor(source, std::format("blk.{}.attn_norm.weight", il), {64});
      add_tensor(source, std::format("blk.{}.attn_q.weight", il), {64, 64});
      add_tensor(source, std::format("blk.{}.attn_k.weight", il), {64, 32});
      add_tensor(source, std::format("blk.{}.attn_v.weight", il), {64, 32});
      add_tensor(source, std::format("blk.{}.attn_output.weight", il), {64, 64});
      add_tensor(source, std::format("blk.{}.ffn_gate.weight", il), {64, 128});
      add_tensor(source, std::format("blk.{}.ffn_up.weight", il), {64, 128});
      add_tensor(source, std::format("blk.{}.ffn_down.weight", il), {128, 64});
    }
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    const std::vector<SourceValue> values{
        {.key = "cohere2.context_length", .value = std::int64_t{8192}},
        {.key = "cohere2.embedding_length", .value = std::int64_t{64}},
        {.key = "cohere2.block_count", .value = std::int64_t{4}},
        {.key = "cohere2.feed_forward_length", .value = std::int64_t{128}},
        {.key = "cohere2.attention.head_count", .value = std::int64_t{4}},
        {.key = "cohere2.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "cohere2.attention.key_length", .value = std::int64_t{16}},
        {.key = "cohere2.attention.value_length", .value = std::int64_t{16}},
        {.key = "cohere2.attention.layer_norm_epsilon", .value = 1e-5},
        {.key = "cohere2.rope.dimension_count", .value = std::int64_t{16}},
        {.key = "cohere2.rope.freq_base", .value = 10000.0},
        {.key = "cohere2.attention.sliding_window", .value = std::int64_t{4096}},
    };

    const auto spec = Synthesize(mappings::Cohere2Mapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 4U);

    for (std::uint32_t il = 0; il < 3; ++il) {
      const ComponentRef& s_attn = spec->stages[0].layers[il].components[0];
      const Param* p_win = s_attn.Find("window");
      ASSERT_NE(p_win, nullptr);
      EXPECT_EQ(std::get<std::int64_t>(p_win->value), 4096);
      const Param* p_rope = s_attn.Find("rope_dims");
      ASSERT_NE(p_rope, nullptr);
      EXPECT_EQ(std::get<std::int64_t>(p_rope->value), 16);
    }

    const ComponentRef& g_attn = spec->stages[0].layers[3].components[0];
    const Param* p_win = g_attn.Find("window");
    ASSERT_NE(p_win, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_win->value), 0);
    const Param* p_rope = g_attn.Find("rope_dims");
    ASSERT_NE(p_rope, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_rope->value), 0);

    const auto layout = components::StageLayout(*spec, 0, 8192, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const components::Bindings bindings{.tensors = source.tensors, .state = &*layout};
    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};
    auto step = components::BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
  }
}

TEST(MappingTest, SynthesizeNemotronHWithMambaAttentionAndMoeLayers) {
  const auto add_tensor = [](spec::Source& s, std::string name,
                             std::initializer_list<std::uint64_t> ne, bool experts = false) {
    s.tensors.push_back({.name = std::move(name),
                         .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                         .experts = experts});
  };

  spec::Source source{.architecture = "nemotron_h", .container = "gguf"};
  add_tensor(source, "token_embd.weight", {64, 256});

  // Layer 0: 'm' (mamba)
  add_tensor(source, "blk.0.attn_norm.weight", {64});
  add_tensor(source, "blk.0.ssm_in.weight", {64, 164});
  add_tensor(source, "blk.0.ssm_conv1d.weight", {4, 96});
  add_tensor(source, "blk.0.ssm_conv1d.bias", {96});
  add_tensor(source, "blk.0.ssm_dt.bias", {4});
  add_tensor(source, "blk.0.ssm_a", {4});
  add_tensor(source, "blk.0.ssm_d", {4});
  add_tensor(source, "blk.0.ssm_norm.weight", {64});
  add_tensor(source, "blk.0.ssm_out.weight", {64, 64});

  // Layer 1: 'a' (attention)
  add_tensor(source, "blk.1.attn_norm.weight", {64});
  add_tensor(source, "blk.1.attn_q.weight", {64, 64});
  add_tensor(source, "blk.1.attn_k.weight", {64, 32});
  add_tensor(source, "blk.1.attn_v.weight", {64, 32});
  add_tensor(source, "blk.1.attn_output.weight", {64, 64});

  // Layer 2: 'e' (moe)
  add_tensor(source, "blk.2.attn_norm.weight", {64});
  add_tensor(source, "blk.2.ffn_gate_inp.weight", {64, 8});
  add_tensor(source, "blk.2.exp_probs_b.bias", {8});
  add_tensor(source, "blk.2.ffn_up_shexp.weight", {64, 128});
  add_tensor(source, "blk.2.ffn_down_shexp.weight", {128, 64});
  add_tensor(source, "blk.2.ffn_up_exps.weight", {64, 128, 8}, true);
  add_tensor(source, "blk.2.ffn_down_exps.weight", {128, 64, 8}, true);

  // final norm and output
  add_tensor(source, "output_norm.weight", {64});
  add_tensor(source, "output.weight", {64, 256});

  const std::vector<SourceValue> values{
      {.key = "nemotron_h.block_count", .value = std::int64_t{3}},
      {.key = "nemotron_h.context_length", .value = std::int64_t{8192}},
      {.key = "nemotron_h.embedding_length", .value = std::int64_t{64}},
      {.key = "nemotron_h.layer_types", .value = std::vector<std::int64_t>{0, 1, 2}},
      {.key = "nemotron_h.attention.layer_norm_rms_epsilon", .value = 1e-5},
      {.key = "nemotron_h.ssm.time_step_rank", .value = std::int64_t{4}},
      {.key = "nemotron_h.ssm.head_dim", .value = std::int64_t{16}},
      {.key = "nemotron_h.ssm.state_size", .value = std::int64_t{16}},
      {.key = "nemotron_h.ssm.group_count", .value = std::int64_t{1}},
      {.key = "nemotron_h.ssm.conv_kernel", .value = std::int64_t{4}},
      {.key = "nemotron_h.attention.head_count", .value = std::int64_t{4}},
      {.key = "nemotron_h.attention.head_count_kv", .value = std::int64_t{2}},
      {.key = "nemotron_h.attention.key_length", .value = std::int64_t{16}},
      {.key = "nemotron_h.attention.value_length", .value = std::int64_t{16}},
      {.key = "nemotron_h.expert_count", .value = std::int64_t{8}},
      {.key = "nemotron_h.expert_used_count", .value = std::int64_t{2}},
      {.key = "nemotron_h.expert_feed_forward_length", .value = std::int64_t{128}},
      {.key = "nemotron_h.expert_shared_feed_forward_length", .value = std::int64_t{128}},
      {.key = "nemotron_h.hidden_act", .value = std::string("relu2")},
      {.key = "nemotron_h.ssm.hidden_act", .value = std::string("silu")},
      {.key = "nemotron_h.mamba_ssm_dtype", .value = std::string("float32")},
      {.key = "nemotron_h.expert_group_count", .value = std::int64_t{1}},
      {.key = "nemotron_h.expert_group_used_count", .value = std::int64_t{1}},
      {.key = "nemotron_h.expert_shared_count", .value = std::int64_t{1}},
      {.key = "nemotron_h.expert_weights_norm", .value = true},
      {.key = "nemotron_h.expert_weights_scale", .value = 1.0},
  };

  const auto spec = Synthesize(mappings::NemotronHMapping(), source, values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  EXPECT_EQ(spec->stages.size(), 1U);
  EXPECT_EQ(spec->stages[0].layers.size(), 3U);

  // Validate the model spec
  const auto valid = Validate(*spec);
  EXPECT_TRUE(valid.has_value()) << (valid ? "" : valid.error());

  // Validate against component catalog
  const auto valid_comp = components::ValidateSpec(*spec, source.tensors);
  EXPECT_TRUE(valid_comp.has_value()) << (valid_comp ? "" : valid_comp.error());

  EXPECT_EQ(spec->stages[0].layers[0].components[0].kind, "attention.mamba2");
  EXPECT_EQ(spec->stages[0].layers[1].components[0].kind, "attention.dense");
  EXPECT_EQ(spec->stages[0].layers[2].components[0].kind, "ffn.moe");

  // Also verify single-char hybrid_override_pattern symbols ("M*E").
  std::vector<SourceValue> pattern_values = values;
  pattern_values[3] = {.key = "nemotron_h.layer_types", .value = std::string("M*E")};
  const auto pattern_spec = Synthesize(mappings::NemotronHMapping(), source, pattern_values);
  ASSERT_TRUE(pattern_spec.has_value()) << pattern_spec.error();
  ASSERT_EQ(pattern_spec->stages[0].layers.size(), 3U);
  EXPECT_EQ(pattern_spec->stages[0].layers[0].components[0].kind, "attention.mamba2");
  EXPECT_EQ(pattern_spec->stages[0].layers[1].components[0].kind, "attention.dense");
  EXPECT_EQ(pattern_spec->stages[0].layers[2].components[0].kind, "ffn.moe");

  // Also verify non-latent MoE with routed_scaling_factor = 2.5 (e.g., Nemotron 3.5 Lightning).
  std::vector<SourceValue> lightning_values = values;
  for (auto& kv : lightning_values) {
    if (kv.key == "nemotron_h.expert_weights_scale") {
      kv.value = 2.5;
    }
  }
  const auto lightning_spec = Synthesize(mappings::NemotronHMapping(), source, lightning_values);
  ASSERT_TRUE(lightning_spec.has_value()) << lightning_spec.error();
  const ComponentRef& moe_comp = lightning_spec->stages[0].layers[2].components[0];
  EXPECT_EQ(moe_comp.kind, "ffn.moe");
  const Param* route_scale = moe_comp.Find("route_scale");
  ASSERT_NE(route_scale, nullptr);
  EXPECT_DOUBLE_EQ(std::get<double>(route_scale->value), 2.5);
  EXPECT_EQ(moe_comp.Find("latent_dim"), nullptr);

  // Also verify Nemotron-H Puzzle per-layer MoE overrides + layer count derived
  // from layer_types when block_count is absent.
  {
    std::vector<SourceValue> puzzle_values;
    for (const auto& v : values) {
      if (v.key == "nemotron_h.block_count" || v.key == "nemotron_h.expert_used_count" ||
          v.key == "nemotron_h.expert_feed_forward_length") {
        continue;
      }
      puzzle_values.push_back(v);
    }
    puzzle_values.push_back({.key = "nemotron_h.block_configs.n_routed_experts",
                             .value = std::vector<std::int64_t>{0, 0, 8}});
    puzzle_values.push_back({.key = "nemotron_h.block_configs.num_experts_per_tok",
                             .value = std::vector<std::int64_t>{0, 0, 2}});
    puzzle_values.push_back({.key = "nemotron_h.block_configs.moe_intermediate_size",
                             .value = std::vector<std::int64_t>{0, 0, 128}});
    const auto puzzle_spec = Synthesize(mappings::NemotronHMapping(), source, puzzle_values);
    ASSERT_TRUE(puzzle_spec.has_value()) << puzzle_spec.error();
    ASSERT_EQ(puzzle_spec->stages[0].layers.size(), 3U);
    EXPECT_EQ(puzzle_spec->stages[0].layers[2].components[0].kind, "ffn.moe");
    const auto valid_puzzle = components::ValidateSpec(*puzzle_spec, source.tensors);
    EXPECT_TRUE(valid_puzzle.has_value()) << (valid_puzzle ? "" : valid_puzzle.error());
  }

  // GGUF per-layer head_count_kv / feed_forward_length arrays, ssm.inner_size ratio,
  // and tensor-inferred layer_types (Nemotron-Nano-9B-v2 GGUF layout).
  {
    spec::Source gguf_src{.architecture = "nemotron_h", .container = "gguf"};
    const auto add_t = [&](std::string name, std::initializer_list<std::uint64_t> ne) {
      gguf_src.tensors.push_back(
          {.name = std::move(name), .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne))});
    };
    add_t("token_embd.weight", {64, 128});
    add_t("blk.0.attn_norm.weight", {64});
    add_t("blk.0.ssm_in.weight", {64, 164});
    add_t("blk.0.ssm_conv1d.weight", {4, 96});
    add_t("blk.0.ssm_dt.bias", {4});
    add_t("blk.0.ssm_a", {4});
    add_t("blk.0.ssm_d", {4});
    add_t("blk.0.ssm_norm.weight", {64});
    add_t("blk.0.ssm_out.weight", {64, 64});
    add_t("blk.1.attn_norm.weight", {64});
    add_t("blk.1.ffn_up.weight", {64, 128});
    add_t("blk.1.ffn_down.weight", {128, 64});
    add_t("blk.2.attn_norm.weight", {64});
    add_t("blk.2.attn_q.weight", {64, 64});
    add_t("blk.2.attn_k.weight", {64, 32});
    add_t("blk.2.attn_v.weight", {64, 32});
    add_t("blk.2.attn_output.weight", {64, 64});
    add_t("output_norm.weight", {64});
    add_t("output.weight", {64, 128});
    const std::vector<SourceValue> gguf_vals{
        {.key = "nemotron_h.block_count", .value = std::int64_t{3}},
        {.key = "nemotron_h.context_length", .value = std::int64_t{8192}},
        {.key = "nemotron_h.embedding_length", .value = std::int64_t{64}},
        {.key = "nemotron_h.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "nemotron_h.ssm.time_step_rank", .value = std::int64_t{4}},
        {.key = "nemotron_h.ssm.inner_size", .value = std::int64_t{64}},
        {.key = "nemotron_h.ssm.state_size", .value = std::int64_t{16}},
        {.key = "nemotron_h.ssm.group_count", .value = std::int64_t{1}},
        {.key = "nemotron_h.ssm.conv_kernel", .value = std::int64_t{4}},
        {.key = "nemotron_h.attention.head_count", .value = std::int64_t{4}},
        {.key = "nemotron_h.attention.head_count_kv", .value = std::vector<std::int64_t>{0, 0, 2}},
        {.key = "nemotron_h.attention.key_length", .value = std::int64_t{16}},
        {.key = "nemotron_h.attention.value_length", .value = std::int64_t{16}},
        {.key = "nemotron_h.feed_forward_length", .value = std::vector<std::int64_t>{0, 128, 0}},
    };
    const auto gguf_spec = Synthesize(mappings::NemotronHMapping(), gguf_src, gguf_vals);
    ASSERT_TRUE(gguf_spec.has_value()) << gguf_spec.error();
    ASSERT_EQ(gguf_spec->stages[0].layers.size(), 3U);
    EXPECT_EQ(gguf_spec->stages[0].layers[0].components[0].kind, "attention.mamba2");
    EXPECT_EQ(gguf_spec->stages[0].layers[1].components[0].kind, "ffn.glu");
    EXPECT_EQ(gguf_spec->stages[0].layers[2].components[0].kind, "attention.dense");
    const auto valid_gguf = components::ValidateSpec(*gguf_spec, gguf_src.tensors);
    EXPECT_TRUE(valid_gguf.has_value()) << (valid_gguf ? "" : valid_gguf.error());
  }

  // Negative cases for LayerTypeCode::symbol: unknown char, short/empty, non-string.
  for (const std::string bad : {"M?E", "M*", ""}) {
    pattern_values[3] = {.key = "nemotron_h.layer_types", .value = bad};
    EXPECT_FALSE(Synthesize(mappings::NemotronHMapping(), source, pattern_values).has_value())
        << "pattern: " << bad;
  }
  pattern_values[3] = {.key = "nemotron_h.layer_types", .value = std::int64_t{0}};
  EXPECT_FALSE(Synthesize(mappings::NemotronHMapping(), source, pattern_values).has_value());

  // ValidateMapping rejects duplicate or colliding LayerTypeCode::symbol values.
  {
    Mapping dup = mappings::NemotronHMapping();
    constexpr std::array kDupSymbols{
        LayerTypeCode{.value = 0, .type = 'm', .label = "mamba", .symbol = 'M'},
        LayerTypeCode{.value = 1, .type = 'a', .label = "attention", .symbol = 'M'},
    };
    dup.layer_type_codes = kDupSymbols;
    EXPECT_FALSE(ValidateMapping(dup).has_value());

    Mapping collide = mappings::NemotronHMapping();
    constexpr std::array kCollideSymbols{
        LayerTypeCode{.value = 0, .type = 'm', .label = "mamba", .symbol = 'a'},
    };
    collide.layer_type_codes = kCollideSymbols;
    EXPECT_FALSE(ValidateMapping(collide).has_value());
  }
}

TEST(MappingTest, SynthesizeNemotron3NanoAndCascade3Config) {
  // Exact 52-layer pattern of Nemotron-3-Nano-30B-A3B and Cascade-3-30B-A3B:
  // 23 mamba ('M'), 6 attention ('*'), 23 moe ('E').
  constexpr std::string_view kPattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
  ASSERT_EQ(kPattern.size(), 52U);
  EXPECT_EQ(std::ranges::count(kPattern, 'M'), 23);
  EXPECT_EQ(std::ranges::count(kPattern, '*'), 6);
  EXPECT_EQ(std::ranges::count(kPattern, 'E'), 23);
  EXPECT_EQ(mappings::NemotronHMapping().layer_types,
            "mememaemememaemememaemememaemememaememememaememememe");

  constexpr std::uint64_t kHidden = 2688;
  constexpr std::uint64_t kVocab = 131072;
  constexpr std::uint64_t kExperts = 128;
  constexpr std::uint64_t kMoeHidden = 1856;
  constexpr std::uint64_t kSharedHidden = 3712;
  constexpr std::uint64_t kMambaHeads = 64;
  constexpr std::uint64_t kMambaHeadDim = 64;
  constexpr std::uint64_t kMambaInner = kMambaHeads * kMambaHeadDim;
  constexpr std::uint64_t kState = 128;
  constexpr std::uint64_t kGroups = 8;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kConvDim = kMambaInner + 2 * kGroups * kState;
  constexpr std::uint64_t kInProjOut = 2 * kMambaInner + 2 * kGroups * kState + kMambaHeads;
  constexpr std::uint64_t kHeads = 32;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kHeadDim = 128;

  Source source{.architecture = "nemotron_h", .container = "safetensors"};
  const auto add_tensor = [&](std::string name, std::initializer_list<std::uint64_t> ne,
                              bool experts = false) {
    source.tensors.push_back({.name = std::move(name),
                              .format = ir::Dense(format::Encoding::kBF16, ir::ShapeOf(ne)),
                              .experts = experts});
  };
  add_tensor("token_embd.weight", {kHidden, kVocab});
  for (std::size_t i = 0; i < kPattern.size(); ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    add_tensor(p + "attn_norm.weight", {kHidden});
    if (kPattern[i] == 'M') {
      add_tensor(p + "ssm_in.weight", {kHidden, kInProjOut});
      add_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim});
      add_tensor(p + "ssm_conv1d.bias", {kConvDim});
      add_tensor(p + "ssm_dt.bias", {kMambaHeads});
      add_tensor(p + "ssm_a", {kMambaHeads});
      add_tensor(p + "ssm_d", {kMambaHeads});
      add_tensor(p + "ssm_norm.weight", {kMambaInner});
      add_tensor(p + "ssm_out.weight", {kMambaInner, kHidden});
    } else if (kPattern[i] == '*') {
      add_tensor(p + "attn_q.weight", {kHidden, kHeads * kHeadDim});
      add_tensor(p + "attn_k.weight", {kHidden, kKvHeads * kHeadDim});
      add_tensor(p + "attn_v.weight", {kHidden, kKvHeads * kHeadDim});
      add_tensor(p + "attn_output.weight", {kHeads * kHeadDim, kHidden});
    } else {
      add_tensor(p + "ffn_gate_inp.weight", {kHidden, kExperts});
      add_tensor(p + "exp_probs_b.bias", {kExperts});
      add_tensor(p + "ffn_up_shexp.weight", {kHidden, kSharedHidden});
      add_tensor(p + "ffn_down_shexp.weight", {kSharedHidden, kHidden});
      add_tensor(p + "ffn_up_exps.weight", {kHidden, kMoeHidden, kExperts}, true);
      add_tensor(p + "ffn_down_exps.weight", {kMoeHidden, kHidden, kExperts}, true);
    }
  }
  add_tensor("output_norm.weight", {kHidden});
  add_tensor("output.weight", {kHidden, kVocab});

  auto make_values = [&](std::int64_t context_length, bool include_ssm_cache_dtype,
                         bool include_layer_types) {
    std::vector<SourceValue> v{
        {.key = "block_count", .value = std::int64_t{52}},
        {.key = "context_length", .value = context_length},
        {.key = "embedding_length", .value = static_cast<std::int64_t>(kHidden)},
        {.key = "attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "ssm.time_step_rank", .value = static_cast<std::int64_t>(kMambaHeads)},
        {.key = "ssm.head_dim", .value = static_cast<std::int64_t>(kMambaHeadDim)},
        {.key = "ssm.state_size", .value = static_cast<std::int64_t>(kState)},
        {.key = "ssm.group_count", .value = static_cast<std::int64_t>(kGroups)},
        {.key = "ssm.conv_kernel", .value = static_cast<std::int64_t>(kConv)},
        {.key = "attention.head_count", .value = static_cast<std::int64_t>(kHeads)},
        {.key = "attention.head_count_kv", .value = static_cast<std::int64_t>(kKvHeads)},
        {.key = "attention.key_length", .value = static_cast<std::int64_t>(kHeadDim)},
        {.key = "expert_count", .value = static_cast<std::int64_t>(kExperts)},
        {.key = "expert_used_count", .value = std::int64_t{6}},
        {.key = "expert_feed_forward_length", .value = static_cast<std::int64_t>(kMoeHidden)},
        {.key = "expert_shared_feed_forward_length",
         .value = static_cast<std::int64_t>(kSharedHidden)},
        {.key = "hidden_act", .value = std::string("relu2")},
        {.key = "ssm.hidden_act", .value = std::string("silu")},
        {.key = "expert_group_count", .value = std::int64_t{1}},
        {.key = "expert_group_used_count", .value = std::int64_t{1}},
        {.key = "expert_shared_count", .value = std::int64_t{1}},
        {.key = "expert_weights_norm", .value = true},
        {.key = "expert_weights_scale", .value = 2.5},
    };
    if (include_layer_types) {
      v.push_back({.key = "layer_types", .value = std::string(kPattern)});
    }
    if (include_ssm_cache_dtype) {
      v.push_back({.key = "mamba_ssm_dtype", .value = std::string("float32")});
    }
    return v;
  };

  // Nemotron-3-Nano: 262144 context, explicit layer_types schedule.
  {
    const auto spec = Synthesize(mappings::NemotronHMapping(), source,
                                 make_values(262144, /*include_ssm_cache_dtype=*/true,
                                             /*include_layer_types=*/true));
    ASSERT_TRUE(spec.has_value()) << spec.error();
    EXPECT_EQ(spec->stages[0].context, 262144U);
    ASSERT_EQ(spec->stages[0].layers.size(), 52U);
    EXPECT_TRUE(Validate(*spec).has_value());
    EXPECT_TRUE(components::ValidateSpec(*spec, source.tensors).has_value());
    for (std::size_t i = 0; i < kPattern.size(); ++i) {
      const std::string_view expected = kPattern[i] == 'M'   ? "attention.mamba2"
                                        : kPattern[i] == '*' ? "attention.dense"
                                                             : "ffn.moe";
      EXPECT_EQ(spec->stages[0].layers[i].components[0].kind, expected) << "layer " << i;
    }
  }

  // Cascade-3: 1M context (1048576), absent mamba_ssm_cache_dtype, and
  // tensor-inferred 52-layer schedule when layer_types is omitted.
  {
    const auto spec = Synthesize(mappings::NemotronHMapping(), source,
                                 make_values(1048576, /*include_ssm_cache_dtype=*/false,
                                             /*include_layer_types=*/false));
    ASSERT_TRUE(spec.has_value()) << spec.error();
    EXPECT_EQ(spec->stages[0].context, 1048576U);
    ASSERT_EQ(spec->stages[0].layers.size(), 52U);
    EXPECT_TRUE(Validate(*spec).has_value());
    EXPECT_TRUE(components::ValidateSpec(*spec, source.tensors).has_value());
    for (std::size_t i = 0; i < kPattern.size(); ++i) {
      const std::string_view expected = kPattern[i] == 'M'   ? "attention.mamba2"
                                        : kPattern[i] == '*' ? "attention.dense"
                                                             : "ffn.moe";
      EXPECT_EQ(spec->stages[0].layers[i].components[0].kind, expected) << "layer " << i;
    }
  }
}

TEST(MappingTest, SynthesizeLfm2MoeAndDense) {
  // Exact LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831 hybrid layout:
  // 24L: 6 GQA at [2, 6, 10, 14, 18, 21], 18 shortconv (l_cache = 3),
  // 2 leading dense FFN + 22 MoE (32 experts, top_k = 4, sigmoid + exp_probs_b.bias),
  // token_embd_norm.weight as final_norm, tied embeddings.
  constexpr std::uint64_t kLayers = 24;
  constexpr std::uint64_t kWidth = 2048;
  constexpr std::uint64_t kFfn = 7168;
  constexpr std::uint64_t kExpFfn = 1792;
  constexpr std::uint64_t kVocab = 128000;
  constexpr std::uint64_t kExperts = 32;
  constexpr std::array<std::int64_t, kLayers> kKvHeads{0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0,
                                                       0, 0, 8, 0, 0, 0, 8, 0, 0, 8, 0, 0};

  const auto add_t = [](Source& s, std::string name, format::Encoding enc,
                        std::initializer_list<std::uint64_t> ne, bool experts = false) {
    const auto layout = (enc == format::Encoding::kF32 || enc == format::Encoding::kF16 ||
                         enc == format::Encoding::kBF16)
                            ? format::Layout::kDense
                            : format::Layout::kGgmlBlocks;
    s.tensors.push_back(
        {.name = std::move(name),
         .format =
             format::TensorFormat{.encoding = enc, .layout = layout, .shape = ir::ShapeOf(ne)},
         .experts = experts});
  };

  Source source{.architecture = "lfm2moe", .container = "gguf"};
  add_t(source, "token_embd.weight", format::Encoding::kQ6_K, {kWidth, kVocab});
  add_t(source, "token_embd_norm.weight", format::Encoding::kF32, {kWidth});
  for (std::uint64_t i = 0; i < kLayers; ++i) {
    const std::string p = std::format("blk.{}.", i);
    add_t(source, p + "attn_norm.weight", format::Encoding::kF32, {kWidth});
    if (kKvHeads[i] > 0) {
      add_t(source, p + "attn_q.weight", format::Encoding::kQ4_K, {kWidth, kWidth});
      add_t(source, p + "attn_k.weight", format::Encoding::kQ4_K, {kWidth, 512});
      add_t(source, p + "attn_v.weight", format::Encoding::kQ4_K, {kWidth, 512});
      add_t(source, p + "attn_output.weight", format::Encoding::kQ4_K, {kWidth, kWidth});
      add_t(source, p + "attn_q_norm.weight", format::Encoding::kF32, {64});
      add_t(source, p + "attn_k_norm.weight", format::Encoding::kF32, {64});
    } else {
      add_t(source, p + "shortconv.in_proj.weight", format::Encoding::kQ4_K, {kWidth, 3 * kWidth});
      add_t(source, p + "shortconv.conv.weight", format::Encoding::kF32, {3, kWidth});
      add_t(source, p + "shortconv.out_proj.weight", format::Encoding::kQ4_K, {kWidth, kWidth});
    }
    add_t(source, p + "ffn_norm.weight", format::Encoding::kF32, {kWidth});
    if (i < 2) {
      add_t(source, p + "ffn_gate.weight", format::Encoding::kQ4_K, {kWidth, kFfn});
      add_t(source, p + "ffn_up.weight", format::Encoding::kQ4_K, {kWidth, kFfn});
      add_t(source, p + "ffn_down.weight", format::Encoding::kQ6_K, {kFfn, kWidth});
    } else {
      add_t(source, p + "ffn_gate_inp.weight", format::Encoding::kF32, {kWidth, kExperts});
      add_t(source, p + "exp_probs_b.bias", format::Encoding::kF32, {kExperts});
      add_t(source, p + "ffn_gate_exps.weight", format::Encoding::kQ4_K,
            {kWidth, kExpFfn, kExperts}, true);
      add_t(source, p + "ffn_up_exps.weight", format::Encoding::kQ4_K, {kWidth, kExpFfn, kExperts},
            true);
      add_t(source, p + "ffn_down_exps.weight", format::Encoding::kQ6_K,
            {kExpFfn, kWidth, kExperts}, true);
    }
  }

  const std::vector<SourceValue> values{
      {.key = "lfm2moe.block_count", .value = std::int64_t{kLayers}},
      {.key = "lfm2moe.context_length", .value = std::int64_t{128000}},
      {.key = "lfm2moe.embedding_length", .value = std::int64_t{kWidth}},
      {.key = "lfm2moe.feed_forward_length", .value = std::int64_t{kFfn}},
      {.key = "lfm2moe.attention.head_count", .value = std::int64_t{32}},
      {.key = "lfm2moe.attention.head_count_kv",
       .value = std::vector<std::int64_t>(kKvHeads.begin(), kKvHeads.end())},
      {.key = "lfm2moe.rope.freq_base", .value = 5000000.0},
      {.key = "lfm2moe.attention.layer_norm_rms_epsilon", .value = 1e-5},
      {.key = "lfm2moe.expert_count", .value = std::int64_t{kExperts}},
      {.key = "lfm2moe.expert_used_count", .value = std::int64_t{4}},
      {.key = "lfm2moe.expert_feed_forward_length", .value = std::int64_t{kExpFfn}},
      {.key = "lfm2moe.leading_dense_block_count", .value = std::int64_t{2}},
      {.key = "lfm2moe.expert_gating_func", .value = std::int64_t{2}},
      {.key = "lfm2moe.vocab_size", .value = std::int64_t{kVocab}},
      {.key = "lfm2moe.shortconv.l_cache", .value = std::int64_t{3}},
  };

  const auto* mapping = FindMapping("lfm2moe", "gguf");
  ASSERT_NE(mapping, nullptr);
  const auto spec = Synthesize(*mapping, source, values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  ASSERT_EQ(spec->stages.size(), 1U);
  ASSERT_EQ(spec->stages[0].layers.size(), kLayers);
  EXPECT_TRUE(Validate(*spec).has_value());
  const auto comp_valid = components::ValidateSpec(*spec, source.tensors);
  EXPECT_TRUE(comp_valid.has_value()) << (comp_valid ? "" : comp_valid.error());

  std::size_t attn_count = 0;
  std::size_t conv_count = 0;
  std::size_t dense_count = 0;
  std::size_t moe_count = 0;
  for (std::uint64_t i = 0; i < kLayers; ++i) {
    const auto& comps = spec->stages[0].layers[i].components;
    ASSERT_EQ(comps.size(), 2U);
    if (kKvHeads[i] > 0) {
      ++attn_count;
      EXPECT_EQ(comps[0].kind, "attention.dense");
      EXPECT_EQ(std::get<std::string>(comps[0].Find("rotation")->value), "neox");
      EXPECT_TRUE(std::get<bool>(comps[0].Find("qk_norm")->value));
    } else {
      ++conv_count;
      EXPECT_EQ(comps[0].kind, "conv.gated_short");
      EXPECT_EQ(std::get<std::int64_t>(comps[0].Find("kernel")->value), 3);
    }
    if (i < 2) {
      ++dense_count;
      EXPECT_EQ(comps[1].kind, "ffn.glu");
    } else {
      ++moe_count;
      EXPECT_EQ(comps[1].kind, "ffn.moe");
      EXPECT_EQ(std::get<std::string>(comps[1].Find("router")->value), "sigmoid_topk");
      EXPECT_TRUE(std::get<bool>(comps[1].Find("router_bias")->value));
    }
  }
  EXPECT_EQ(attn_count, 6U);
  EXPECT_EQ(conv_count, 18U);
  EXPECT_EQ(dense_count, 2U);
  EXPECT_EQ(moe_count, 22U);

  // Dense lfm2 (no experts): 2 layers (1 shortconv + 1 attention), both ffn.glu.
  Source dense_src{.architecture = "lfm2", .container = "gguf"};
  add_t(dense_src, "token_embd.weight", format::Encoding::kF16, {64, 256});
  add_t(dense_src, "token_embd_norm.weight", format::Encoding::kF32, {64});
  add_t(dense_src, "blk.0.attn_norm.weight", format::Encoding::kF32, {64});
  add_t(dense_src, "blk.0.shortconv.in_proj.weight", format::Encoding::kF16, {64, 192});
  add_t(dense_src, "blk.0.shortconv.conv.weight", format::Encoding::kF32, {3, 64});
  add_t(dense_src, "blk.0.shortconv.out_proj.weight", format::Encoding::kF16, {64, 64});
  add_t(dense_src, "blk.0.ffn_norm.weight", format::Encoding::kF32, {64});
  add_t(dense_src, "blk.0.ffn_gate.weight", format::Encoding::kF16, {64, 128});
  add_t(dense_src, "blk.0.ffn_up.weight", format::Encoding::kF16, {64, 128});
  add_t(dense_src, "blk.0.ffn_down.weight", format::Encoding::kF16, {128, 64});
  add_t(dense_src, "blk.1.attn_norm.weight", format::Encoding::kF32, {64});
  add_t(dense_src, "blk.1.attn_q.weight", format::Encoding::kF16, {64, 64});
  add_t(dense_src, "blk.1.attn_k.weight", format::Encoding::kF16, {64, 32});
  add_t(dense_src, "blk.1.attn_v.weight", format::Encoding::kF16, {64, 32});
  add_t(dense_src, "blk.1.attn_output.weight", format::Encoding::kF16, {64, 64});
  add_t(dense_src, "blk.1.attn_q_norm.weight", format::Encoding::kF32, {16});
  add_t(dense_src, "blk.1.attn_k_norm.weight", format::Encoding::kF32, {16});
  add_t(dense_src, "blk.1.ffn_norm.weight", format::Encoding::kF32, {64});
  add_t(dense_src, "blk.1.ffn_gate.weight", format::Encoding::kF16, {64, 128});
  add_t(dense_src, "blk.1.ffn_up.weight", format::Encoding::kF16, {64, 128});
  add_t(dense_src, "blk.1.ffn_down.weight", format::Encoding::kF16, {128, 64});
  const std::vector<SourceValue> dense_vals{
      {.key = "lfm2.block_count", .value = std::int64_t{2}},
      {.key = "lfm2.context_length", .value = std::int64_t{4096}},
      {.key = "lfm2.embedding_length", .value = std::int64_t{64}},
      {.key = "lfm2.feed_forward_length", .value = std::int64_t{128}},
      {.key = "lfm2.attention.head_count", .value = std::int64_t{4}},
      {.key = "lfm2.attention.head_count_kv", .value = std::vector<std::int64_t>{0, 2}},
      {.key = "lfm2.rope.freq_base", .value = 1000000.0},
      {.key = "lfm2.attention.layer_norm_rms_epsilon", .value = 1e-5},
      {.key = "lfm2.shortconv.l_cache", .value = std::int64_t{3}},
  };
  const auto dense_spec = Synthesize(mappings::Lfm2Mapping(), dense_src, dense_vals);
  ASSERT_TRUE(dense_spec.has_value()) << dense_spec.error();
  EXPECT_TRUE(Validate(*dense_spec).has_value());
  const auto dense_comp = components::ValidateSpec(*dense_spec, dense_src.tensors);
  EXPECT_TRUE(dense_comp.has_value()) << (dense_comp ? "" : dense_comp.error());
  EXPECT_EQ(dense_spec->stages[0].layers[0].components[0].kind, "conv.gated_short");
  EXPECT_EQ(dense_spec->stages[0].layers[0].components[1].kind, "ffn.glu");
  EXPECT_EQ(dense_spec->stages[0].layers[1].components[0].kind, "attention.dense");
  EXPECT_EQ(dense_spec->stages[0].layers[1].components[1].kind, "ffn.glu");

  // Hugging Face safetensors checkpoints use model_type "lfm2_moe".
  const auto* hf_moe_mapping = FindMapping("lfm2_moe", "safetensors");
  ASSERT_NE(hf_moe_mapping, nullptr);
  EXPECT_EQ(hf_moe_mapping->architecture, "lfm2moe");
}

TEST(MappingTest, SynthesizeAndValidateKimiLinearDeepSeek2AndMistral4) {
  const auto add_tensor = [](spec::Source& s, std::string name,
                             std::initializer_list<std::uint64_t> ne, bool experts = false) {
    s.tensors.push_back({.name = std::move(name),
                         .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                         .experts = experts});
  };

  // 1. KimiLinearMapping: 3 layers (layer 0, 1: KDA + dense FFN; layer 2: MLA + MoE FFN)
  {
    spec::Source source{.architecture = "kimi-linear", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    for (int l = 0; l <= 1; ++l) {
      const std::string p = std::format("blk.{}.", l);
      add_tensor(source, p + "attn_norm.weight", {64});
      add_tensor(source, p + "attn_q.weight", {64, 64});
      add_tensor(source, p + "attn_k.weight", {64, 64});
      add_tensor(source, p + "attn_v.weight", {64, 64});
      add_tensor(source, p + "ssm_conv1d_q.weight", {4, 64});
      add_tensor(source, p + "ssm_conv1d_k.weight", {4, 64});
      add_tensor(source, p + "ssm_conv1d_v.weight", {4, 64});
      add_tensor(source, p + "ssm_f_a.weight", {64, 16});
      add_tensor(source, p + "ssm_f_b.weight", {16, 64});
      add_tensor(source, p + "ssm_beta.weight", {64, 4});
      add_tensor(source, p + "ssm_a", {4});
      add_tensor(source, p + "ssm_dt.bias", {64});
      add_tensor(source, p + "ssm_g_a.weight", {64, 16});
      add_tensor(source, p + "ssm_g_b.weight", {16, 64});
      add_tensor(source, p + "ssm_norm.weight", {16});
      add_tensor(source, p + "attn_output.weight", {64, 64});

      add_tensor(source, p + "ffn_norm.weight", {64});
      add_tensor(source, p + "ffn_gate.weight", {64, 128});
      add_tensor(source, p + "ffn_up.weight", {64, 128});
      add_tensor(source, p + "ffn_down.weight", {128, 64});
    }

    // Layer 2: MLA + MoE
    add_tensor(source, "blk.2.attn_norm.weight", {64});
    add_tensor(source, "blk.2.attn_q.weight", {64, 128});
    add_tensor(source, "blk.2.attn_kv_a_mqa.weight", {64, 32});
    add_tensor(source, "blk.2.attn_kv_a_norm.weight", {16});
    add_tensor(source, "blk.2.attn_k_b.weight", {16, 16, 4});
    add_tensor(source, "blk.2.attn_v_b.weight", {16, 16, 4});
    add_tensor(source, "blk.2.attn_output.weight", {64, 64});

    add_tensor(source, "blk.2.ffn_norm.weight", {64});
    add_tensor(source, "blk.2.ffn_gate_inp.weight", {64, 8});
    add_tensor(source, "blk.2.exp_probs_b.bias", {8});
    add_tensor(source, "blk.2.ffn_gate_exps.weight", {64, 64, 8}, true);
    add_tensor(source, "blk.2.ffn_up_exps.weight", {64, 64, 8}, true);
    add_tensor(source, "blk.2.ffn_down_exps.weight", {64, 64, 8}, true);
    add_tensor(source, "blk.2.ffn_gate_shexp.weight", {64, 64});
    add_tensor(source, "blk.2.ffn_up_shexp.weight", {64, 64});
    add_tensor(source, "blk.2.ffn_down_shexp.weight", {64, 64});

    const std::vector<SourceValue> values{
        {.key = "kimi-linear.context_length", .value = std::int64_t{4096}},
        {.key = "kimi-linear.embedding_length", .value = std::int64_t{64}},
        {.key = "kimi-linear.block_count", .value = std::int64_t{3}},
        {.key = "kimi-linear.leading_dense_block_count", .value = std::int64_t{2}},
        {.key = "kimi-linear.feed_forward_length", .value = std::int64_t{128}},
        {.key = "kimi-linear.expert_feed_forward_length", .value = std::int64_t{64}},
        {.key = "kimi-linear.expert_count", .value = std::int64_t{8}},
        {.key = "kimi-linear.expert_used_count", .value = std::int64_t{2}},
        {.key = "kimi-linear.expert_weights_scale", .value = 1.0},
        {.key = "kimi-linear.attention.head_count", .value = std::int64_t{4}},
        {.key = "kimi-linear.attention.key_length", .value = std::int64_t{16}},
        {.key = "kimi-linear.attention.kv_lora_rank", .value = std::int64_t{16}},
        {.key = "kimi-linear.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "kimi-linear.ssm.conv_kernel", .value = std::int64_t{4}},
        {.key = "kimi-linear.rope.dimension_count", .value = std::int64_t{16}},
        {.key = "kimi-linear.rope.freq_base", .value = 10000.0},
        {.key = "kimi-linear.attention.head_count_kv", .value = std::vector<std::int64_t>{0, 0, 1}},
    };

    const auto spec = Synthesize(mappings::KimiLinearMapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 3U);
    EXPECT_EQ(spec->stages[0].layers[0].components[0].kind, "attention.kda");
    EXPECT_EQ(spec->stages[0].layers[0].components[1].kind, "ffn.glu");
    EXPECT_EQ(spec->stages[0].layers[2].components[0].kind, "attention.mla");
    EXPECT_EQ(spec->stages[0].layers[2].components[1].kind, "ffn.moe");

    auto valid = components::ValidateSpec(*spec, source.tensors);
    ASSERT_TRUE(valid.has_value()) << valid.error();
  }

  // 2. DeepSeek2Mapping: 2 layers (layer 0: MLA + dense FFN; layer 1: MLA + MoE FFN)
  {
    spec::Source source{.architecture = "deepseek2", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    for (int l = 0; l <= 1; ++l) {
      const std::string p = std::format("blk.{}.", l);
      add_tensor(source, p + "attn_norm.weight", {64});
      add_tensor(source, p + "attn_q_a.weight", {64, 32});
      add_tensor(source, p + "attn_q_a_norm.weight", {32});
      add_tensor(source, p + "attn_q_b.weight", {32, 128});
      add_tensor(source, p + "attn_kv_a_mqa.weight", {64, 32});
      add_tensor(source, p + "attn_kv_a_norm.weight", {16});
      add_tensor(source, p + "attn_k_b.weight", {16, 16, 4});
      add_tensor(source, p + "attn_v_b.weight", {16, 16, 4});
      add_tensor(source, p + "attn_output.weight", {64, 64});
    }

    add_tensor(source, "blk.0.ffn_norm.weight", {64});
    add_tensor(source, "blk.0.ffn_gate.weight", {64, 128});
    add_tensor(source, "blk.0.ffn_up.weight", {64, 128});
    add_tensor(source, "blk.0.ffn_down.weight", {128, 64});

    add_tensor(source, "blk.1.ffn_norm.weight", {64});
    add_tensor(source, "blk.1.ffn_gate_inp.weight", {64, 8});
    add_tensor(source, "blk.1.exp_probs_b.bias", {8});
    add_tensor(source, "blk.1.ffn_gate_exps.weight", {64, 64, 8}, true);
    add_tensor(source, "blk.1.ffn_up_exps.weight", {64, 64, 8}, true);
    add_tensor(source, "blk.1.ffn_down_exps.weight", {64, 64, 8}, true);
    add_tensor(source, "blk.1.ffn_gate_shexp.weight", {64, 64});
    add_tensor(source, "blk.1.ffn_up_shexp.weight", {64, 64});
    add_tensor(source, "blk.1.ffn_down_shexp.weight", {64, 64});

    const std::vector<SourceValue> values{
        {.key = "deepseek2.context_length", .value = std::int64_t{4096}},
        {.key = "deepseek2.embedding_length", .value = std::int64_t{64}},
        {.key = "deepseek2.block_count", .value = std::int64_t{2}},
        {.key = "deepseek2.leading_dense_block_count", .value = std::int64_t{1}},
        {.key = "deepseek2.feed_forward_length", .value = std::int64_t{128}},
        {.key = "deepseek2.expert_feed_forward_length", .value = std::int64_t{64}},
        {.key = "deepseek2.expert_count", .value = std::int64_t{8}},
        {.key = "deepseek2.expert_used_count", .value = std::int64_t{2}},
        {.key = "deepseek2.expert_weights_scale", .value = 1.0},
        {.key = "deepseek2.attention.head_count", .value = std::int64_t{4}},
        {.key = "deepseek2.attention.q_lora_rank", .value = std::int64_t{32}},
        {.key = "deepseek2.attention.kv_lora_rank", .value = std::int64_t{16}},
        {.key = "deepseek2.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "deepseek2.rope.dimension_count", .value = std::int64_t{16}},
        {.key = "deepseek2.rope.freq_base", .value = 10000.0},
    };

    const auto spec = Synthesize(mappings::DeepSeek2Mapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 2U);
    EXPECT_EQ(spec->stages[0].layers[0].components[0].kind, "attention.mla");
    EXPECT_EQ(spec->stages[0].layers[0].components[1].kind, "ffn.glu");
    EXPECT_EQ(spec->stages[0].layers[1].components[0].kind, "attention.mla");
    EXPECT_EQ(spec->stages[0].layers[1].components[1].kind, "ffn.moe");

    auto valid = components::ValidateSpec(*spec, source.tensors);
    ASSERT_TRUE(valid.has_value()) << valid.error();
  }

  // 3. Mistral4Mapping: 1 layer MLA + MoE FFN (stacked = true in GGUF)
  {
    spec::Source source{.architecture = "mistral4", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    add_tensor(source, "blk.0.attn_norm.weight", {64});
    add_tensor(source, "blk.0.attn_q_a.weight", {64, 32});
    add_tensor(source, "blk.0.attn_q_a_norm.weight", {32});
    add_tensor(source, "blk.0.attn_q_b.weight", {32, 128});
    add_tensor(source, "blk.0.attn_kv_a_mqa.weight", {64, 32});
    add_tensor(source, "blk.0.attn_kv_a_norm.weight", {16});
    add_tensor(source, "blk.0.attn_k_b.weight", {16, 16, 4});
    add_tensor(source, "blk.0.attn_v_b.weight", {16, 16, 4});
    add_tensor(source, "blk.0.attn_output.weight", {64, 64});

    add_tensor(source, "blk.0.ffn_norm.weight", {64});
    add_tensor(source, "blk.0.ffn_gate_inp.weight", {64, 8});
    add_tensor(source, "blk.0.ffn_gate_up_exps.weight", {64, 128, 8}, true);
    add_tensor(source, "blk.0.ffn_down_exps.weight", {64, 64, 8}, true);
    add_tensor(source, "blk.0.ffn_gate_shexp.weight", {64, 64});
    add_tensor(source, "blk.0.ffn_up_shexp.weight", {64, 64});
    add_tensor(source, "blk.0.ffn_down_shexp.weight", {64, 64});

    const std::vector<SourceValue> values{
        {.key = "mistral4.context_length", .value = std::int64_t{4096}},
        {.key = "mistral4.embedding_length", .value = std::int64_t{64}},
        {.key = "mistral4.block_count", .value = std::int64_t{1}},
        {.key = "mistral4.expert_feed_forward_length", .value = std::int64_t{64}},
        {.key = "mistral4.expert_count", .value = std::int64_t{8}},
        {.key = "mistral4.expert_used_count", .value = std::int64_t{2}},
        {.key = "mistral4.attention.head_count", .value = std::int64_t{4}},
        {.key = "mistral4.attention.q_lora_rank", .value = std::int64_t{32}},
        {.key = "mistral4.attention.kv_lora_rank", .value = std::int64_t{16}},
        {.key = "mistral4.attention.key_length", .value = std::int64_t{16}},
        {.key = "mistral4.rope.dimension_count", .value = std::int64_t{16}},
        {.key = "mistral4.attention.value_length", .value = std::int64_t{16}},
        {.key = "mistral4.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "mistral4.rope.freq_base", .value = 10000.0},
        {.key = "mistral4.rope.scaling.factor", .value = 8.0},
        {.key = "mistral4.rope.scaling.original_context_length", .value = std::int64_t{2048}},
        {.key = "mistral4.rope.scaling.yarn_log_multiplier", .value = 0.1},
    };

    const auto spec = Synthesize(mappings::Mistral4Mapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 1U);
    EXPECT_EQ(spec->stages[0].layers[0].components[0].kind, "attention.mla");
    EXPECT_EQ(spec->stages[0].layers[0].components[1].kind, "ffn.moe");

    const ComponentRef& attn = spec->stages[0].layers[0].components[0];
    const Param* p_split = attn.Find("split_kv_b");
    ASSERT_NE(p_split, nullptr);
    EXPECT_TRUE(std::get<bool>(p_split->value));

    const ComponentRef& moe = spec->stages[0].layers[0].components[1];
    const Param* p_stacked = moe.Find("stacked");
    ASSERT_NE(p_stacked, nullptr);
    EXPECT_TRUE(std::get<bool>(p_stacked->value));

    auto valid = components::ValidateSpec(*spec, source.tensors);
    ASSERT_TRUE(valid.has_value()) << valid.error();
  }
}

TEST(MappingTest, SynthesizeAndValidateGptOssMimo2Llama4AndMuseGlimmer) {
  const auto add_tensor = [](spec::Source& s, std::string name,
                             std::initializer_list<std::uint64_t> ne, bool expert = false) {
    s.tensors.push_back({.name = std::move(name),
                         .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                         .experts = expert});
  };

  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};

  // 1. gpt-oss
  {
    spec::Source source{.architecture = "gpt-oss", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {256, 1024});
    for (std::uint32_t il = 0; il < 2; ++il) {
      add_tensor(source, std::format("blk.{}.attn_norm.weight", il), {256});
      add_tensor(source, std::format("blk.{}.attn_q.weight", il), {256, 256});
      add_tensor(source, std::format("blk.{}.attn_k.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.attn_v.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.attn_output.weight", il), {256, 256});
      add_tensor(source, std::format("blk.{}.attn_q.bias", il), {256});
      add_tensor(source, std::format("blk.{}.attn_k.bias", il), {128});
      add_tensor(source, std::format("blk.{}.attn_v.bias", il), {128});
      add_tensor(source, std::format("blk.{}.attn_output.bias", il), {256});
      add_tensor(source, std::format("blk.{}.attn_sinks.weight", il), {4});
      add_tensor(source, std::format("blk.{}.ffn_norm.weight", il), {256});
      add_tensor(source, std::format("blk.{}.ffn_gate_inp.weight", il), {256, 4});
      add_tensor(source, std::format("blk.{}.ffn_gate_inp.bias", il), {4});
      add_tensor(source, std::format("blk.{}.ffn_gate_exps.weight", il), {256, 128, 4}, true);
      add_tensor(source, std::format("blk.{}.ffn_gate_exps.bias", il), {128, 4});
      add_tensor(source, std::format("blk.{}.ffn_up_exps.weight", il), {256, 128, 4}, true);
      add_tensor(source, std::format("blk.{}.ffn_up_exps.bias", il), {128, 4});
      add_tensor(source, std::format("blk.{}.ffn_down_exps.weight", il), {128, 256, 4}, true);
      add_tensor(source, std::format("blk.{}.ffn_down_exps.bias", il), {256, 4});
    }
    add_tensor(source, "output_norm.weight", {256});
    add_tensor(source, "output.weight", {256, 1024});

    const std::vector<SourceValue> values{
        {.key = "gpt-oss.context_length", .value = std::int64_t{4096}},
        {.key = "gpt-oss.embedding_length", .value = std::int64_t{256}},
        {.key = "gpt-oss.block_count", .value = std::int64_t{2}},
        {.key = "gpt-oss.attention.head_count", .value = std::int64_t{4}},
        {.key = "gpt-oss.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "gpt-oss.attention.key_length", .value = std::int64_t{64}},
        {.key = "gpt-oss.attention.value_length", .value = std::int64_t{64}},
        {.key = "gpt-oss.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "gpt-oss.rope.freq_base", .value = 150000.0},
        {.key = "gpt-oss.rope.scaling.type", .value = std::string("yarn")},
        {.key = "gpt-oss.rope.scaling.factor", .value = 32.0},
        {.key = "gpt-oss.rope.scaling.original_context_length", .value = std::int64_t{4096}},
        {.key = "gpt-oss.attention.sliding_window", .value = std::int64_t{128}},
        {.key = "gpt-oss.expert_count", .value = std::int64_t{4}},
        {.key = "gpt-oss.expert_used_count", .value = std::int64_t{2}},
        {.key = "gpt-oss.feed_forward_length", .value = std::int64_t{128}},
    };

    const auto spec = Synthesize(mappings::GptOssMapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 2U);

    // Layer 0 is 's' (sliding window 128)
    const ComponentRef& s_attn = spec->stages[0].layers[0].components[0];
    const Param* p_win = s_attn.Find("window");
    ASSERT_NE(p_win, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_win->value), 128);
    const Param* p_sinks = s_attn.Find("sinks");
    ASSERT_NE(p_sinks, nullptr);
    EXPECT_TRUE(std::get<bool>(p_sinks->value));

    // Layer 1 is 'f' (full attention)
    const ComponentRef& f_attn = spec->stages[0].layers[1].components[0];
    const Param* p_fwin = f_attn.Find("window");
    ASSERT_NE(p_fwin, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_fwin->value), 0);

    // Both layers have swiglu_oai and expert_bias in MoE
    for (std::uint32_t il = 0; il < 2; ++il) {
      const ComponentRef& moe = spec->stages[0].layers[il].components[1];
      EXPECT_EQ(moe.kind, "ffn.moe");
      const Param* p_act = moe.Find("activation");
      ASSERT_NE(p_act, nullptr);
      EXPECT_EQ(std::get<std::string>(p_act->value), "swiglu_oai");
      const Param* p_bias = moe.Find("expert_bias");
      ASSERT_NE(p_bias, nullptr);
      EXPECT_TRUE(std::get<bool>(p_bias->value));
      const Param* p_router = moe.Find("router");
      ASSERT_NE(p_router, nullptr);
      EXPECT_EQ(std::get<std::string>(p_router->value), "softmax_topk");
      const Param* p_rbias = moe.Find("router_bias");
      ASSERT_NE(p_rbias, nullptr);
      EXPECT_TRUE(std::get<bool>(p_rbias->value));
    }

    const auto valid_spec = components::ValidateSpec(*spec, source.tensors);
    ASSERT_TRUE(valid_spec.has_value()) << valid_spec.error();

    const auto layout = components::StageLayout(*spec, 0, 4096, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const components::Bindings bindings{.tensors = source.tensors, .state = &*layout};
    auto step = components::BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();

    // YaRN from rope.scaling.type, and the unrounded correction range: the
    // GGUF states no truncation (llama.cpp's converter drops it), so the
    // mapping takes gpt-oss's own (openai/gpt-oss-*'s truncate: false).
    const Param* p_yarn = s_attn.Find("yarn");
    ASSERT_NE(p_yarn, nullptr);
    EXPECT_TRUE(std::get<bool>(p_yarn->value));
    const Param* p_truncate = s_attn.Find("yarn_truncate");
    ASSERT_NE(p_truncate, nullptr);
    EXPECT_FALSE(std::get<bool>(p_truncate->value));
    std::size_t ropes = 0;
    for (const ir::Node& n : step->graph.nodes()) {
      if (n.key != ir::Primitive(ir::Op::kRope)) continue;
      const auto rope = n.Params<ir::RopeParams>();
      EXPECT_TRUE(rope.yarn_unrounded);
      EXPECT_EQ(rope.ext_factor, 1.0F);
      EXPECT_EQ(rope.scale, 1.0F / 32.0F);
      EXPECT_EQ(rope.original_context, 4096U);
      ++ropes;
    }
    EXPECT_EQ(ropes, 4U);  // Q and K of two layers

    // An explicit truncate: true is honored (the rounded range).
    auto truncated_values = values;
    truncated_values.push_back({.key = "gpt-oss.rope.scaling.truncate", .value = true});
    const auto truncated = Synthesize(mappings::GptOssMapping(), source, truncated_values);
    ASSERT_TRUE(truncated.has_value()) << truncated.error();
    const Param* t_truncate = truncated->stages[0].layers[0].components[0].Find("yarn_truncate");
    ASSERT_NE(t_truncate, nullptr);
    EXPECT_TRUE(std::get<bool>(t_truncate->value));

    // Without rope.scaling.type there is no YaRN (and no YaRN defaults); a
    // scaling factor beside no type is refused, as is a type it does not
    // implement.
    std::vector<SourceValue> plain;
    for (const auto& v : values) {
      if (!v.key.starts_with("gpt-oss.rope.scaling.")) plain.push_back(v);
    }
    const auto unscaled = Synthesize(mappings::GptOssMapping(), source, plain);
    ASSERT_TRUE(unscaled.has_value()) << unscaled.error();
    const ComponentRef& u_attn = unscaled->stages[0].layers[0].components[0];
    EXPECT_EQ(u_attn.Find("yarn"), nullptr);
    EXPECT_EQ(u_attn.Find("rope_factor"), nullptr);
    EXPECT_EQ(u_attn.Find("yarn_truncate"), nullptr);
    // The component refuses an unrounded range without YaRN.
    auto unrounded_plain = *unscaled;
    auto& plain_attn = unrounded_plain.stages[0].layers[0].components[0];
    plain_attn.params.push_back({.name = "yarn_truncate", .value = false});
    spec::Canonicalize(unrounded_plain);
    EXPECT_FALSE(components::ValidateSpec(unrounded_plain, source.tensors).has_value());
    auto factor_only = plain;
    factor_only.push_back({.key = "gpt-oss.rope.scaling.factor", .value = 32.0});
    EXPECT_FALSE(Synthesize(mappings::GptOssMapping(), source, factor_only).has_value());
    auto linear = values;
    for (auto& v : linear) {
      if (v.key == "gpt-oss.rope.scaling.type") v.value = std::string("linear");
    }
    EXPECT_FALSE(Synthesize(mappings::GptOssMapping(), source, linear).has_value());
  }

  // 2. mimo2
  {
    spec::Source source{.architecture = "mimo2", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {256, 1024});
    // Layer 0: 'f' full attention + dense FFN
    add_tensor(source, "blk.0.attn_norm.weight", {256});
    add_tensor(source, "blk.0.attn_q.weight", {256, 256});
    add_tensor(source, "blk.0.attn_k.weight", {256, 128});
    add_tensor(source, "blk.0.attn_v.weight", {256, 128});
    add_tensor(source, "blk.0.attn_output.weight", {256, 256});
    add_tensor(source, "blk.0.ffn_norm.weight", {256});
    add_tensor(source, "blk.0.ffn_gate.weight", {256, 128});
    add_tensor(source, "blk.0.ffn_up.weight", {256, 128});
    add_tensor(source, "blk.0.ffn_down.weight", {128, 256});

    // Layer 1: 's' sliding attention + MoE FFN
    add_tensor(source, "blk.1.attn_norm.weight", {256});
    add_tensor(source, "blk.1.attn_q.weight", {256, 256});
    add_tensor(source, "blk.1.attn_k.weight", {256, 256});
    add_tensor(source, "blk.1.attn_v.weight", {256, 256});
    add_tensor(source, "blk.1.attn_output.weight", {256, 256});
    add_tensor(source, "blk.1.attn_sinks.weight", {4});
    add_tensor(source, "blk.1.ffn_norm.weight", {256});
    add_tensor(source, "blk.1.ffn_gate_inp.weight", {256, 4});
    add_tensor(source, "blk.1.ffn_gate_inp.bias", {4});
    add_tensor(source, "blk.1.ffn_gate_exps.weight", {256, 128, 4}, true);
    add_tensor(source, "blk.1.ffn_up_exps.weight", {256, 128, 4}, true);
    add_tensor(source, "blk.1.ffn_down_exps.weight", {128, 256, 4}, true);

    add_tensor(source, "output_norm.weight", {256});
    add_tensor(source, "output.weight", {256, 1024});

    const std::vector<SourceValue> values{
        {.key = "mimo2.context_length", .value = std::int64_t{4096}},
        {.key = "mimo2.embedding_length", .value = std::int64_t{256}},
        {.key = "mimo2.block_count", .value = std::int64_t{2}},
        {.key = "mimo2.hybrid_layer_pattern", .value = std::vector<std::int64_t>{0, 1}},
        {.key = "mimo2.leading_dense_block_count", .value = std::int64_t{1}},
        {.key = "mimo2.attention.head_count", .value = std::int64_t{4}},
        {.key = "mimo2.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "mimo2.attention.head_count_kv_swa", .value = std::int64_t{4}},
        {.key = "mimo2.attention.key_length", .value = std::int64_t{64}},
        {.key = "mimo2.attention.value_length", .value = std::int64_t{64}},
        {.key = "mimo2.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "mimo2.rope.freq_base", .value = 10000000.0},
        {.key = "mimo2.rope.freq_base_swa", .value = 10000.0},
        {.key = "mimo2.attention.sliding_window", .value = std::int64_t{128}},
        {.key = "mimo2.feed_forward_length", .value = std::int64_t{128}},
        {.key = "mimo2.expert_count", .value = std::int64_t{4}},
        {.key = "mimo2.expert_used_count", .value = std::int64_t{2}},
        {.key = "mimo2.expert_feed_forward_length", .value = std::int64_t{128}},
    };

    const auto spec = Synthesize(mappings::Mimo2Mapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 2U);

    // Layer 0 is 'f' with dense FFN
    EXPECT_EQ(spec->stages[0].layers[0].components[0].kind, "attention.dense");
    EXPECT_EQ(spec->stages[0].layers[0].components[1].kind, "ffn.glu");
    const Param* p_l0_kv = spec->stages[0].layers[0].components[0].Find("kv_heads");
    ASSERT_NE(p_l0_kv, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_l0_kv->value), 2);
    const Param* p_l0_vscale = spec->stages[0].layers[0].components[0].Find("value_scale");
    ASSERT_NE(p_l0_vscale, nullptr);
    EXPECT_DOUBLE_EQ(std::get<double>(p_l0_vscale->value), 0.707);

    // Layer 1 is 's' with MoE FFN
    EXPECT_EQ(spec->stages[0].layers[1].components[0].kind, "attention.dense");
    EXPECT_EQ(spec->stages[0].layers[1].components[1].kind, "ffn.moe");
    const Param* p_l1_kv = spec->stages[0].layers[1].components[0].Find("kv_heads");
    ASSERT_NE(p_l1_kv, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_l1_kv->value), 4);
    const Param* p_l1_sinks = spec->stages[0].layers[1].components[0].Find("sinks");
    ASSERT_NE(p_l1_sinks, nullptr);
    EXPECT_TRUE(std::get<bool>(p_l1_sinks->value));

    const ComponentRef& moe = spec->stages[0].layers[1].components[1];
    const Param* p_router = moe.Find("router");
    ASSERT_NE(p_router, nullptr);
    EXPECT_EQ(std::get<std::string>(p_router->value), "sigmoid_topk");
    const Param* p_rbias = moe.Find("router_bias");
    ASSERT_NE(p_rbias, nullptr);
    EXPECT_TRUE(std::get<bool>(p_rbias->value));

    const auto valid_spec = components::ValidateSpec(*spec, source.tensors);
    ASSERT_TRUE(valid_spec.has_value()) << valid_spec.error();

    const auto layout = components::StageLayout(*spec, 0, 4096, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const components::Bindings bindings{.tensors = source.tensors, .state = &*layout};
    auto step = components::BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
  }

  // 3. llama4
  {
    spec::Source source{.architecture = "llama4", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {256, 1024});
    for (std::uint32_t il = 0; il < 4; ++il) {
      add_tensor(source, std::format("blk.{}.attn_norm.weight", il), {256});
      add_tensor(source, std::format("blk.{}.attn_q.weight", il), {256, 256});
      add_tensor(source, std::format("blk.{}.attn_k.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.attn_v.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.attn_output.weight", il), {256, 256});
      add_tensor(source, std::format("blk.{}.ffn_norm.weight", il), {256});
      add_tensor(source, std::format("blk.{}.ffn_gate_inp.weight", il), {256, 4});
      add_tensor(source, std::format("blk.{}.ffn_gate_shexp.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.ffn_up_shexp.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.ffn_down_shexp.weight", il), {128, 256});
      add_tensor(source, std::format("blk.{}.ffn_gate_exps.weight", il), {256, 128, 4}, true);
      add_tensor(source, std::format("blk.{}.ffn_up_exps.weight", il), {256, 128, 4}, true);
      add_tensor(source, std::format("blk.{}.ffn_down_exps.weight", il), {128, 256, 4}, true);
    }
    add_tensor(source, "output_norm.weight", {256});
    add_tensor(source, "output.weight", {256, 1024});

    const std::vector<SourceValue> values{
        {.key = "llama4.context_length", .value = std::int64_t{8192}},
        {.key = "llama4.embedding_length", .value = std::int64_t{256}},
        {.key = "llama4.block_count", .value = std::int64_t{4}},
        {.key = "llama4.layer_types", .value = std::vector<std::int64_t>{0, 0, 0, 1}},
        {.key = "llama4.attention.head_count", .value = std::int64_t{4}},
        {.key = "llama4.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "llama4.attention.key_length", .value = std::int64_t{64}},
        {.key = "llama4.attention.value_length", .value = std::int64_t{64}},
        {.key = "llama4.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "llama4.rope.dimension_count", .value = std::int64_t{64}},
        {.key = "llama4.rope.freq_base", .value = 500000.0},
        {.key = "llama4.attention.sliding_window", .value = std::int64_t{8192}},
        {.key = "llama4.expert_count", .value = std::int64_t{4}},
        {.key = "llama4.expert_used_count", .value = std::int64_t{1}},
        {.key = "llama4.expert_feed_forward_length", .value = std::int64_t{128}},
        {.key = "llama4.expert_shared_feed_forward_length", .value = std::int64_t{128}},
    };

    const auto spec = Synthesize(mappings::Llama4Mapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 4U);

    // Layers 0..2 are 's' (chunked/sliding attention with qk_norm_unweighted)
    for (std::uint32_t il = 0; il < 3; ++il) {
      const ComponentRef& attn = spec->stages[0].layers[il].components[0];
      const Param* p_win = attn.Find("window");
      ASSERT_NE(p_win, nullptr);
      EXPECT_EQ(std::get<std::int64_t>(p_win->value), 8192);
      const Param* p_qknorm = attn.Find("qk_norm_unweighted");
      ASSERT_NE(p_qknorm, nullptr);
      EXPECT_TRUE(std::get<bool>(p_qknorm->value));
      const Param* p_rot = attn.Find("rotation");
      ASSERT_NE(p_rot, nullptr);
      EXPECT_EQ(std::get<std::string>(p_rot->value), "normal");
      const Param* p_rope = attn.Find("rope_dims");
      ASSERT_NE(p_rope, nullptr);
      EXPECT_EQ(std::get<std::int64_t>(p_rope->value), 64);
    }

    // Layer 3 is 'g' (full attention, NoPE)
    const ComponentRef& g_attn = spec->stages[0].layers[3].components[0];
    const Param* p_win = g_attn.Find("window");
    ASSERT_NE(p_win, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_win->value), 0);
    const Param* p_qknorm = g_attn.Find("qk_norm_unweighted");
    ASSERT_NE(p_qknorm, nullptr);
    EXPECT_FALSE(std::get<bool>(p_qknorm->value));
    const Param* p_rot = g_attn.Find("rotation");
    ASSERT_NE(p_rot, nullptr);
    EXPECT_EQ(std::get<std::string>(p_rot->value), "normal");
    const Param* p_rope = g_attn.Find("rope_dims");
    ASSERT_NE(p_rope, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(p_rope->value), 0);

    // All layers have MoE with shared expert and scale_expert_input
    for (std::uint32_t il = 0; il < 4; ++il) {
      const ComponentRef& moe = spec->stages[0].layers[il].components[1];
      EXPECT_EQ(moe.kind, "ffn.moe");
      const Param* p_scale = moe.Find("scale_expert_input");
      ASSERT_NE(p_scale, nullptr);
      EXPECT_TRUE(std::get<bool>(p_scale->value));
      const Param* p_router = moe.Find("router");
      ASSERT_NE(p_router, nullptr);
      EXPECT_EQ(std::get<std::string>(p_router->value), "sigmoid_topk");
      const Param* p_shared = moe.Find("hidden");
      ASSERT_NE(p_shared, nullptr);
      EXPECT_EQ(std::get<std::int64_t>(p_shared->value), 128);
    }

    const auto valid_spec = components::ValidateSpec(*spec, source.tensors);
    ASSERT_TRUE(valid_spec.has_value()) << valid_spec.error();

    const auto layout = components::StageLayout(*spec, 0, 8192, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const components::Bindings bindings{.tensors = source.tensors, .state = &*layout};
    auto step = components::BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
  }

  // 4. muse-glimmer
  {
    spec::Source source{.architecture = "muse-glimmer", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {256, 1024});
    for (std::uint32_t il = 0; il < 4; ++il) {
      add_tensor(source, std::format("blk.{}.attn_norm.weight", il), {256});
      add_tensor(source, std::format("blk.{}.attn_q.weight", il), {256, 256});
      add_tensor(source, std::format("blk.{}.attn_k.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.attn_v.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.attn_output.weight", il), {256, 256});
      add_tensor(source, std::format("blk.{}.attn_gate.weight", il), {256, 256});
      add_tensor(source, std::format("blk.{}.attn_q_norm.weight", il), {64});
      add_tensor(source, std::format("blk.{}.attn_k_norm.weight", il), {64});
      add_tensor(source, std::format("blk.{}.post_attention_norm.weight", il), {256});
      add_tensor(source, std::format("blk.{}.ffn_norm.weight", il), {256});
      add_tensor(source, std::format("blk.{}.ffn_gate.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.ffn_up.weight", il), {256, 128});
      add_tensor(source, std::format("blk.{}.ffn_down.weight", il), {128, 256});
      add_tensor(source, std::format("blk.{}.post_ffw_norm.weight", il), {256});
    }
    add_tensor(source, "output_norm.weight", {256});
    add_tensor(source, "output.weight", {256, 1024});

    const std::vector<SourceValue> values{
        {.key = "muse-glimmer.context_length", .value = std::int64_t{4096}},
        {.key = "muse-glimmer.embedding_length", .value = std::int64_t{256}},
        {.key = "muse-glimmer.block_count", .value = std::int64_t{4}},
        {.key = "muse-glimmer.sliding_window_pattern",
         .value = std::vector<std::int64_t>{1, 1, 1, 0}},
        {.key = "muse-glimmer.attention.head_count", .value = std::int64_t{4}},
        {.key = "muse-glimmer.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "muse-glimmer.attention.key_length", .value = std::int64_t{64}},
        {.key = "muse-glimmer.attention.value_length", .value = std::int64_t{64}},
        {.key = "muse-glimmer.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "muse-glimmer.rope.dimension_count", .value = std::int64_t{64}},
        {.key = "muse-glimmer.rope.freq_base", .value = 500000.0},
        {.key = "muse-glimmer.attention.sliding_window", .value = std::int64_t{2048}},
        {.key = "muse-glimmer.feed_forward_length", .value = std::int64_t{128}},
        {.key = "muse-glimmer.logit_scale", .value = 0.1961161345243454},
        {.key = "muse-glimmer.final_logit_softcapping", .value = 20.0},
    };

    const auto spec = Synthesize(mappings::MuseGlimmerMapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 4U);

    // Sandwich placement and separate output gate on all layers
    for (std::uint32_t il = 0; il < 4; ++il) {
      const ComponentRef& attn = spec->stages[0].layers[il].components[0];
      const ComponentRef& ffn = spec->stages[0].layers[il].components[1];
      const Param* p_aplace = attn.Find("placement");
      ASSERT_NE(p_aplace, nullptr);
      EXPECT_EQ(std::get<std::string>(p_aplace->value), "sandwich");
      const Param* p_fplace = ffn.Find("placement");
      ASSERT_NE(p_fplace, nullptr);
      EXPECT_EQ(std::get<std::string>(p_fplace->value), "sandwich");
      const Param* p_gate = attn.Find("separate_output_gate");
      ASSERT_NE(p_gate, nullptr);
      EXPECT_TRUE(std::get<bool>(p_gate->value));
      const Param* p_qknorm = attn.Find("qk_norm");
      ASSERT_NE(p_qknorm, nullptr);
      EXPECT_TRUE(std::get<bool>(p_qknorm->value));
    }

    // Softcap and scale on heads
    EXPECT_DOUBLE_EQ(*spec->stages[0].heads.softcap, 20.0);
    const Param* p_scale = spec->stages[0].heads.output->Find("scale");
    ASSERT_NE(p_scale, nullptr);
    EXPECT_DOUBLE_EQ(std::get<double>(p_scale->value), 0.1961161345243454);

    const auto valid_spec = components::ValidateSpec(*spec, source.tensors);
    ASSERT_TRUE(valid_spec.has_value()) << valid_spec.error();

    const auto layout = components::StageLayout(*spec, 0, 4096, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const components::Bindings bindings{.tensors = source.tensors, .state = &*layout};
    auto step = components::BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
  }
}

TEST(MappingTest, RealStagedFrontierGgufCheckpointsInspectHeaders) {
  const auto inspect = [](const std::filesystem::path& path, std::string_view expected_arch) {
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::exists(path, ec)) << "Missing checkpoint: " << path;
    std::ifstream f(path, std::ios::binary);
    ASSERT_TRUE(f.is_open()) << "Cannot open: " << path;
    std::vector<std::byte> buf(32ULL << 20);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const std::streamsize bytes_read = f.gcount();
    ASSERT_GT(bytes_read, 0) << path;
    buf.resize(static_cast<std::size_t>(bytes_read));
    auto header = base::gguf::ParseMetadata(buf);
    ASSERT_TRUE(header.has_value()) << path << ": " << header.error().ToString();
    const auto* arch = header->Find("general.architecture");
    ASSERT_NE(arch, nullptr) << path;
    EXPECT_EQ(base::gguf::String(*arch), expected_arch) << path;
  };

  inspect(
      "/mnt/llm/checkpoints/hf/ggml-org/gpt-oss-20b-GGUF@ef9b12f2ff56c69cf32153a02784e7a3c88bf524/"
      "gpt-oss-20b-MXFP4.gguf",
      "gpt-oss");
  inspect(
      "/mnt/llm/checkpoints/hf/ggml-org/gpt-oss-120b-GGUF@238abdd290bb874b90a5da1b4549881b7d05c091/"
      "gpt-oss-120b-MXFP4.gguf",
      "gpt-oss");
  inspect(
      "/mnt/llm/checkpoints/hf/unsloth/"
      "Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f56a66dc13a3a4b6bdc9cf7ee4c364b47/UD-Q4_K_XL/"
      "Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00001-of-00002.gguf",
      "llama4");
  inspect(
      "/mnt/llm/checkpoints/hf/meta-models/"
      "Muse-Glimmer-30B-GGUF@70bf1b61ac09f91b24d39038091b41c582bc5d7a/"
      "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
      "muse-glimmer");

  const std::array real_paths{
      "/mnt/llm/checkpoints/hf/bartowski/"
      "moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe476e5a02091624a19068f4c962caa8a1c5/"
      "moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0/"
      "moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0-00001-of-00002.gguf",
      "/mnt/llm/checkpoints/hf/unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/"
      "GLM-4.7-Flash-Q8_0.gguf",
      "/mnt/llm/checkpoints/hf/unsloth/"
      "Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff/UD-Q4_K_XL/"
      "Mistral-Small-4-119B-2603-UD-Q4_K_XL-00001-of-00003.gguf",
      "/mnt/llm/checkpoints/hf/unsloth/"
      "Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f56a66dc13a3a4b6bdc9cf7ee4c364b47/UD-Q4_K_XL/"
      "Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00001-of-00002.gguf",
      "/mnt/llm/checkpoints/hf/meta-models/"
      "Muse-Glimmer-30B-GGUF@70bf1b61ac09f91b24d39038091b41c582bc5d7a/"
      "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
  };
  for (const auto* p : real_paths) {
    ASSERT_TRUE(std::filesystem::exists(p)) << "Missing checkpoint: " << p;
    auto source = import::ReadGguf(p);
    ASSERT_TRUE(source.has_value()) << p << ": " << source.error().ToString();
    auto plan = import::Normalize(std::move(*source), {4ULL << 30U, 1ULL << 48U});
    ASSERT_TRUE(plan.has_value()) << p << ": " << plan.error().ToString();
    auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
    ASSERT_TRUE(valid.has_value()) << p << ": " << valid.error();
    EXPECT_FALSE(plan->spec().stages.empty());
  }
}

TEST(SpecTest, Mimo2RealConfigSynthesis) {
  const auto add_tensor = [](spec::Source& s, std::string name,
                             std::initializer_list<std::uint64_t> ne, bool expert = false) {
    s.tensors.push_back({.name = std::move(name),
                         .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                         .experts = expert});
  };

  spec::Source source{.architecture = "mimo2", .container = "safetensors"};
  add_tensor(source, "token_embd.weight", {256, 1024});
  // Layer 0: dense
  add_tensor(source, "blk.0.attn_norm.weight", {256});
  add_tensor(source, "blk.0.attn_q.weight", {256, 256});
  add_tensor(source, "blk.0.attn_k.weight", {256, 128});
  add_tensor(source, "blk.0.attn_v.weight", {256, 128});
  add_tensor(source, "blk.0.attn_output.weight", {256, 256});
  add_tensor(source, "blk.0.ffn_norm.weight", {256});
  add_tensor(source, "blk.0.ffn_gate.weight", {256, 128});
  add_tensor(source, "blk.0.ffn_up.weight", {256, 128});
  add_tensor(source, "blk.0.ffn_down.weight", {128, 256});
  // Layer 1: MoE
  add_tensor(source, "blk.1.attn_norm.weight", {256});
  add_tensor(source, "blk.1.attn_q.weight", {256, 256});
  add_tensor(source, "blk.1.attn_k.weight", {256, 128});
  add_tensor(source, "blk.1.attn_v.weight", {256, 128});
  add_tensor(source, "blk.1.attn_output.weight", {256, 256});
  add_tensor(source, "blk.1.attn_sinks.weight", {4});
  add_tensor(source, "blk.1.ffn_norm.weight", {256});
  add_tensor(source, "blk.1.ffn_gate_inp.weight", {256, 256});
  add_tensor(source, "blk.1.ffn_gate_inp.bias", {256});
  add_tensor(source, "blk.1.ffn_gate_exps.weight", {256, 128, 256}, true);
  add_tensor(source, "blk.1.ffn_up_exps.weight", {256, 128, 256}, true);
  add_tensor(source, "blk.1.ffn_down_exps.weight", {128, 256, 256}, true);
  add_tensor(source, "output_norm.weight", {256});
  add_tensor(source, "output.weight", {256, 1024});

  const std::vector<SourceValue> values{
      {.key = "max_position_embeddings", .value = std::int64_t{4096}},
      {.key = "hidden_size", .value = std::int64_t{256}},
      {.key = "num_hidden_layers", .value = std::int64_t{2}},
      {.key = "hybrid_layer_pattern", .value = std::vector<std::int64_t>{0, 1}},
      {.key = "moe_layer_freq", .value = std::vector<std::int64_t>{0, 1}},
      {.key = "num_attention_heads", .value = std::int64_t{4}},
      {.key = "num_key_value_heads", .value = std::int64_t{2}},
      {.key = "swa_num_key_value_heads", .value = std::int64_t{4}},
      {.key = "head_dim", .value = std::int64_t{192}},
      {.key = "v_head_dim", .value = std::int64_t{128}},
      {.key = "layernorm_epsilon", .value = 1e-06},
      {.key = "rope_theta", .value = 10000000.0},
      {.key = "sliding_window", .value = std::int64_t{128}},
      {.key = "intermediate_size", .value = std::int64_t{128}},
      {.key = "n_routed_experts", .value = std::int64_t{256}},
      {.key = "num_experts_per_tok", .value = std::int64_t{8}},
      {.key = "moe_intermediate_size", .value = std::int64_t{128}},
  };

  const auto spec = Synthesize(mappings::Mimo2Mapping(), source, values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  ASSERT_EQ(spec->stages[0].layers.size(), 2U);

  // Layer 0 is full attention with dense FFN
  EXPECT_EQ(spec->stages[0].layers[0].components[0].kind, "attention.dense");
  EXPECT_EQ(spec->stages[0].layers[0].components[1].kind, "ffn.glu");
  const Param* p_val0 = spec->stages[0].layers[0].components[0].Find("value_dim");
  ASSERT_NE(p_val0, nullptr);
  EXPECT_EQ(std::get<std::int64_t>(p_val0->value), 128);
  const Param* p_eps0 = spec->stages[0].layers[0].components[0].Find("eps");
  ASSERT_NE(p_eps0, nullptr);
  EXPECT_NEAR(std::get<double>(p_eps0->value), 1e-06, 1e-9);

  // Layer 1 is SWA attention with MoE FFN
  EXPECT_EQ(spec->stages[0].layers[1].components[0].kind, "attention.dense");
  EXPECT_EQ(spec->stages[0].layers[1].components[1].kind, "ffn.moe");
  const Param* p_exp1 = spec->stages[0].layers[1].components[1].Find("experts");
  ASSERT_NE(p_exp1, nullptr);
  EXPECT_EQ(std::get<std::int64_t>(p_exp1->value), 256);
  const Param* p_used1 = spec->stages[0].layers[1].components[1].Find("used");
  ASSERT_NE(p_used1, nullptr);
  EXPECT_EQ(std::get<std::int64_t>(p_used1->value), 8);
}

TEST(SpecTest, Mimo2RealCheckpointArchiveWhenPresent) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/benthecarman/"
      "MiMo-V2.6-Flash-RL-exl3@5ae87b830eb950c705967aea6130601a8e1f74a5";
  ASSERT_TRUE(std::filesystem::exists(path))
      << "MiMo-V2.6-Flash-RL-exl3 checkpoint not found on /mnt/llm: " << path;
  auto cp = import::ReadCheckpoint(path);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->architecture, "mimo_v2");

  // Verify real config contracts parsed from config.json
  const auto* vhd = cp->FindValue("v_head_dim");
  ASSERT_NE(vhd, nullptr);
  EXPECT_EQ(std::get<std::int64_t>(*vhd), 128);

  const auto* eps = cp->FindValue("layernorm_epsilon");
  ASSERT_NE(eps, nullptr);
  EXPECT_NEAR(std::get<double>(*eps), 1e-06, 1e-9);

  const auto* n_exp = cp->FindValue("n_routed_experts");
  ASSERT_NE(n_exp, nullptr);
  EXPECT_EQ(std::get<std::int64_t>(*n_exp), 256);

  const auto* n_used = cp->FindValue("num_experts_per_tok");
  ASSERT_NE(n_used, nullptr);
  EXPECT_EQ(std::get<std::int64_t>(*n_used), 8);

  const auto* moe_freq = cp->FindValue("moe_layer_freq");
  ASSERT_NE(moe_freq, nullptr);
  const auto& freq = std::get<std::vector<std::int64_t>>(*moe_freq);
  ASSERT_EQ(freq.size(), 48U);
  EXPECT_EQ(freq[0], 0);  // dense layer 0
  for (std::size_t i = 1; i < 48; ++i) {
    EXPECT_EQ(freq[i], 1);  // MoE layers 1..47
  }

  auto cost = import::NormalizationBound(*cp);
  ASSERT_TRUE(cost.has_value()) << cost.error().ToString();
  auto plan = import::Normalize(
      *cp, {.metadata_bytes = cost->metadata_bytes, .work_units = cost->work_units});
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  EXPECT_EQ(plan->mapping_architecture(), "mimo2");
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  ASSERT_EQ(plan->spec().stages[0].layers.size(), 48U);
  const Param* padded_v0 = plan->spec().stages[0].layers[0].components[0].Find("padded_v");
  ASSERT_NE(padded_v0, nullptr);
  EXPECT_TRUE(std::get<bool>(padded_v0->value));
  // ExLlamaV3 folds attention_value_scale (0.707) into o_proj and scales layer 47's
  // routed up_proj by 1/128 (interm_div = 128), compensated by route_scale = 128.
  const Param* val_scale0 = plan->spec().stages[0].layers[0].components[0].Find("value_scale");
  ASSERT_NE(val_scale0, nullptr);
  EXPECT_DOUBLE_EQ(std::get<double>(val_scale0->value), 1.0);
  // Standard partial RoPE: rope_dims = 64 with no Gemma-4-style rope_partial_factor double-scaling.
  const Param* rope_dims0 = plan->spec().stages[0].layers[0].components[0].Find("rope_dims");
  ASSERT_NE(rope_dims0, nullptr);
  EXPECT_EQ(std::get<std::int64_t>(rope_dims0->value), 64);
  EXPECT_EQ(plan->spec().stages[0].layers[0].components[0].Find("rope_partial_factor"), nullptr);
  const Param* route_scale1 = plan->spec().stages[0].layers[1].components[1].Find("route_scale");
  ASSERT_NE(route_scale1, nullptr);
  EXPECT_DOUBLE_EQ(std::get<double>(route_scale1->value), 1.0);
  const Param* route_scale47 = plan->spec().stages[0].layers[47].components[1].Find("route_scale");
  ASSERT_NE(route_scale47, nullptr);
  EXPECT_DOUBLE_EQ(std::get<double>(route_scale47->value), 128.0);
  const auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
  ASSERT_TRUE(valid.has_value()) << valid.error();
}

TEST(SpecTest, Mimo2Exl3DialectOverridesAndWhenLayerValidation) {
  const auto valid_mimo = ValidateMapping(mappings::Mimo2Mapping());
  ASSERT_TRUE(valid_mimo.has_value()) << valid_mimo.error();
  const auto add_tensor = [](spec::Source& s, std::string name,
                             std::initializer_list<std::uint64_t> ne, bool expert = false) {
    s.tensors.push_back({.name = std::move(name),
                         .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                         .experts = expert});
  };
  constexpr std::uint32_t kLayers = 48;
  spec::Source source{.architecture = "mimo2", .container = "exl3"};
  add_tensor(source, "token_embd.weight", {256, 1024});
  add_tensor(source, "output_norm.weight", {256});
  add_tensor(source, "output.weight", {256, 1024});
  std::vector<std::int64_t> hybrid(kLayers, 1);
  hybrid[0] = 0;
  hybrid[47] = 0;
  std::vector<std::int64_t> moe_freq(kLayers, 1);
  moe_freq[0] = 0;
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_tensor(source, p + "attn_norm.weight", {256});
    add_tensor(source, p + "attn_q.weight", {256, 256});
    add_tensor(source, p + "attn_k.weight", {256, 128});
    add_tensor(source, p + "attn_v.weight", {256, 128});
    add_tensor(source, p + "attn_output.weight", {256, 256});
    if (hybrid[l] == 1) add_tensor(source, p + "attn_sinks.weight", {4});
    add_tensor(source, p + "ffn_norm.weight", {256});
    if (moe_freq[l] == 0) {
      add_tensor(source, p + "ffn_gate.weight", {256, 128});
      add_tensor(source, p + "ffn_up.weight", {256, 128});
      add_tensor(source, p + "ffn_down.weight", {128, 256});
    } else {
      add_tensor(source, p + "ffn_gate_inp.weight", {256, 4});
      add_tensor(source, p + "ffn_gate_inp.bias", {4});
      add_tensor(source, p + "ffn_gate_exps.weight", {256, 128, 4}, true);
      add_tensor(source, p + "ffn_up_exps.weight", {256, 128, 4}, true);
      add_tensor(source, p + "ffn_down_exps.weight", {128, 256, 4}, true);
    }
  }
  const std::vector<SourceValue> values{
      {.key = "max_position_embeddings", .value = std::int64_t{4096}},
      {.key = "hidden_size", .value = std::int64_t{256}},
      {.key = "num_hidden_layers", .value = std::int64_t{kLayers}},
      {.key = "hybrid_layer_pattern", .value = hybrid},
      {.key = "moe_layer_freq", .value = moe_freq},
      {.key = "num_attention_heads", .value = std::int64_t{4}},
      {.key = "num_key_value_heads", .value = std::int64_t{2}},
      {.key = "swa_num_key_value_heads", .value = std::int64_t{4}},
      {.key = "head_dim", .value = std::int64_t{192}},
      {.key = "v_head_dim", .value = std::int64_t{128}},
      {.key = "attention_value_scale", .value = 0.707},
      {.key = "layernorm_epsilon", .value = 1e-06},
      {.key = "rope_theta", .value = 10000000.0},
      {.key = "sliding_window", .value = std::int64_t{128}},
      {.key = "intermediate_size", .value = std::int64_t{128}},
      {.key = "n_routed_experts", .value = std::int64_t{4}},
      {.key = "num_experts_per_tok", .value = std::int64_t{2}},
      {.key = "moe_intermediate_size", .value = std::int64_t{128}},
  };
  const auto exl3_spec = Synthesize(mappings::Mimo2Mapping(), source, values);
  ASSERT_TRUE(exl3_spec.has_value()) << exl3_spec.error();
  ASSERT_EQ(exl3_spec->stages[0].layers.size(), kLayers);
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    const Param* vs = exl3_spec->stages[0].layers[l].components[0].Find("value_scale");
    ASSERT_NE(vs, nullptr);
    EXPECT_DOUBLE_EQ(std::get<double>(vs->value), 1.0);
    if (l > 0) {
      const Param* rs = exl3_spec->stages[0].layers[l].components[1].Find("route_scale");
      ASSERT_NE(rs, nullptr);
      EXPECT_DOUBLE_EQ(std::get<double>(rs->value), l == 47 ? 128.0 : 1.0);
    }
  }

  // Non-null routed_scaling_factor scales by 128 on layer 47 and stays unscaled elsewhere.
  auto scaled_values = values;
  scaled_values.push_back({.key = "routed_scaling_factor", .value = 1.5});
  const auto exl3_scaled = Synthesize(mappings::Mimo2Mapping(), source, scaled_values);
  ASSERT_TRUE(exl3_scaled.has_value()) << exl3_scaled.error();
  const Param* scaled_rs1 = exl3_scaled->stages[0].layers[1].components[1].Find("route_scale");
  ASSERT_NE(scaled_rs1, nullptr);
  EXPECT_DOUBLE_EQ(std::get<double>(scaled_rs1->value), 1.5);
  const Param* scaled_rs47 = exl3_scaled->stages[0].layers[47].components[1].Find("route_scale");
  ASSERT_NE(scaled_rs47, nullptr);
  EXPECT_DOUBLE_EQ(std::get<double>(scaled_rs47->value), 192.0);

  // SupportsSource admits MiMoV2ForCausalLM across non-GGUF containers.
  EXPECT_TRUE(SupportsSource(mappings::Mimo2Mapping(), "MiMoV2ForCausalLM", "safetensors"));
  EXPECT_TRUE(SupportsSource(mappings::Mimo2Mapping(), "MiMoV2ForCausalLM", "exl3"));
  EXPECT_TRUE(SupportsSource(mappings::Mimo2Mapping(), "MiMoV2ForCausalLM", "mlx"));

  // Non-EXL3 container retains attention_value_scale = 0.707 and route_scale = 1.0 on layer 47.
  source.container = "safetensors";
  const auto sf_spec = Synthesize(mappings::Mimo2Mapping(), source, values);
  ASSERT_TRUE(sf_spec.has_value()) << sf_spec.error();
  const Param* sf_vs = sf_spec->stages[0].layers[0].components[0].Find("value_scale");
  ASSERT_NE(sf_vs, nullptr);
  EXPECT_DOUBLE_EQ(std::get<double>(sf_vs->value), 0.707);
  const Param* sf_rs47 = sf_spec->stages[0].layers[47].components[1].Find("route_scale");
  ASSERT_NE(sf_rs47, nullptr);
  EXPECT_DOUBLE_EQ(std::get<double>(sf_rs47->value), 1.0);

  // ValidateMapping rejects when_layer on a non-layer slot and on Transform::kIndex rules.
  const std::array slots{
      SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
      SlotRule{.slot = "layer", .site = Site::kLayer, .kind = "norm.rms"},
      SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
      SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
  };
  const std::array bad_params{
      ParamRule{.slot = "final_norm",
                .param = "eps",
                .type = ValueType::kReal,
                .value = {.real = 1e-6},
                .when_layer = 0},
  };
  Mapping bad_mapping{
      .architecture = "bad_when_layer",
      .layer_count_key = "block_count",
      .layer_types = "a",
      .slots = slots,
      .params = bad_params,
  };
  const auto bad = ValidateMapping(bad_mapping);
  EXPECT_FALSE(bad.has_value());

  const std::array bad_index_params{
      ParamRule{.slot = "layer",
                .param = "pass",
                .type = ValueType::kInt,
                .transform = Transform::kIndex,
                .value = {.text = "layer"},
                .when_layer = 0},
  };
  Mapping bad_index_mapping{
      .architecture = "bad_index_when_layer",
      .layer_count_key = "block_count",
      .layer_types = "a",
      .slots = slots,
      .params = bad_index_params,
  };
  EXPECT_FALSE(ValidateMapping(bad_index_mapping).has_value());
}

TEST(SpecTest, Mistral4GgufAndHfNormalizeYarnLogMultiplierToDimensionlessMscale) {
  const auto add_tensor = [](spec::Source& s, std::string name,
                             std::initializer_list<std::uint64_t> ne, bool expert = false) {
    s.tensors.push_back({.name = std::move(name),
                         .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                         .experts = expert});
  };
  spec::Source source{.architecture = "mistral4", .container = "gguf"};
  add_tensor(source, "token_embd.weight", {64, 256});
  add_tensor(source, "output_norm.weight", {64});
  add_tensor(source, "output.weight", {64, 256});
  add_tensor(source, "blk.0.attn_norm.weight", {64});
  add_tensor(source, "blk.0.attn_q_a.weight", {64, 32});
  add_tensor(source, "blk.0.attn_q_a_norm.weight", {32});
  add_tensor(source, "blk.0.attn_q_b.weight", {32, 128});
  add_tensor(source, "blk.0.attn_kv_a_mqa.weight", {64, 32});
  add_tensor(source, "blk.0.attn_kv_a_norm.weight", {16});
  add_tensor(source, "blk.0.attn_k_b.weight", {16, 16, 4});
  add_tensor(source, "blk.0.attn_v_b.weight", {16, 16, 4});
  add_tensor(source, "blk.0.attn_output.weight", {64, 64});
  add_tensor(source, "blk.0.ffn_norm.weight", {64});
  add_tensor(source, "blk.0.ffn_gate_inp.weight", {64, 8});
  add_tensor(source, "blk.0.ffn_gate_up_exps.weight", {64, 128, 8}, true);
  add_tensor(source, "blk.0.ffn_down_exps.weight", {64, 64, 8}, true);
  add_tensor(source, "blk.0.ffn_gate_shexp.weight", {64, 64});
  add_tensor(source, "blk.0.ffn_up_shexp.weight", {64, 64});
  add_tensor(source, "blk.0.ffn_down_shexp.weight", {64, 64});

  std::vector<SourceValue> common_values{
      {.key = "mistral4.context_length", .value = std::int64_t{1048576}},
      {.key = "mistral4.embedding_length", .value = std::int64_t{64}},
      {.key = "mistral4.block_count", .value = std::int64_t{1}},
      {.key = "mistral4.expert_feed_forward_length", .value = std::int64_t{64}},
      {.key = "mistral4.expert_count", .value = std::int64_t{8}},
      {.key = "mistral4.expert_used_count", .value = std::int64_t{2}},
      {.key = "mistral4.attention.head_count", .value = std::int64_t{4}},
      {.key = "mistral4.attention.q_lora_rank", .value = std::int64_t{32}},
      {.key = "mistral4.attention.kv_lora_rank", .value = std::int64_t{16}},
      {.key = "mistral4.attention.key_length", .value = std::int64_t{16}},
      {.key = "mistral4.rope.dimension_count", .value = std::int64_t{16}},
      {.key = "mistral4.attention.value_length", .value = std::int64_t{16}},
      {.key = "mistral4.attention.layer_norm_rms_epsilon", .value = 1e-5},
      {.key = "mistral4.rope.freq_base", .value = 1000000.0},
      {.key = "mistral4.rope.scaling.factor", .value = 128.0},
      {.key = "mistral4.rope.scaling.original_context_length", .value = std::int64_t{8192}},
  };

  // 1. GGUF stores mistral4.rope.scaling.yarn_log_multiplier = 0.1f (already multiplied by 0.1)
  auto gguf_values = common_values;
  gguf_values.push_back(
      {.key = "mistral4.rope.scaling.yarn_log_multiplier", .value = static_cast<double>(0.1f)});
  auto spec_gguf = Synthesize(mappings::Mistral4Mapping(), source, gguf_values);
  ASSERT_TRUE(spec_gguf.has_value()) << spec_gguf.error();

  // 2. HF stores rope_parameters.mscale = 1.0 (mapped to mistral4.rope.scaling.mscale)
  auto hf_values = common_values;
  hf_values.push_back({.key = "mistral4.rope.scaling.mscale", .value = 1.0});
  auto spec_hf = Synthesize(mappings::Mistral4Mapping(), source, hf_values);
  ASSERT_TRUE(spec_hf.has_value()) << spec_hf.error();

  const Param* p_gguf = spec_gguf->stages[0].layers[0].components[0].Find("yarn_log_multiplier");
  const Param* p_hf = spec_hf->stages[0].layers[0].components[0].Find("yarn_log_multiplier");
  ASSERT_NE(p_gguf, nullptr);
  ASSERT_NE(p_hf, nullptr);
  EXPECT_NEAR(std::get<double>(p_gguf->value), 1.0, 1e-6);
  EXPECT_NEAR(std::get<double>(p_hf->value), 1.0, 1e-6);

  // At factor = 128 and yarn_log_multiplier = 1.0, mscale = 0.1 * 1.0 * log(128) + 1.0 ≈ 1.485203,
  // the dimensionless multiplier (never 0.1): the RoPE magnitude cancel; Mistral 4 keeps it out of
  // the softmax (plain_softmax, below).
  const double mscale = 0.1 * std::get<double>(p_gguf->value) * std::log(128.0) + 1.0;
  EXPECT_NEAR(mscale * mscale, 2.205828, 1e-4);

  // The Llama 4 query scale the published GGUFs omit is never invented: without
  // attention.temperature_scale the component carries no scale and the stage's
  // context is the scale's length (the YaRN original context), so longer requests
  // are refused. A GGUF stating it keeps its value and its full context.
  const auto& mla = spec_gguf->stages[0].layers[0].components[0];
  EXPECT_EQ(mla.Find("attn_temp_scale"), nullptr);
  EXPECT_EQ(spec_gguf->stages[0].context, 8192U);
  EXPECT_EQ(std::get<std::string>(mla.Find("cache")->value), "latent");
  EXPECT_EQ(std::get<std::int64_t>(mla.Find("kv_a_width")->value), 32);
  auto stated = gguf_values;
  stated.push_back({.key = "mistral4.attention.temperature_scale", .value = 0.25});
  auto spec_stated = Synthesize(mappings::Mistral4Mapping(), source, stated);
  ASSERT_TRUE(spec_stated.has_value()) << spec_stated.error();
  const auto& mla_stated = spec_stated->stages[0].layers[0].components[0];
  ASSERT_NE(mla_stated.Find("attn_temp_scale"), nullptr);
  EXPECT_NEAR(std::get<double>(mla_stated.Find("attn_temp_scale")->value), 0.25, 1e-12);
  EXPECT_EQ(std::get<std::int64_t>(mla_stated.Find("attn_temp_length")->value), 8192);
  EXPECT_EQ(spec_stated->stages[0].context, 1048576U);
  // The runtime names the cause of the capped context (a context refusal at 8192), and only
  // where the scale is absent.
  const auto cause =
      spec::StageContextCause(mappings::Mistral4Mapping(), "mistral4", "gguf", *spec_gguf);
  ASSERT_TRUE(cause.has_value());
  EXPECT_NE(cause->find("temperature_scale"), std::string_view::npos);
  EXPECT_FALSE(
      spec::StageContextCause(mappings::Mistral4Mapping(), "mistral4", "gguf", *spec_stated)
          .has_value());

  // No mapping default hides a value the checkpoint omits: the GGUF router's normalization is
  // llama.cpp's absent-key reading (expert_weights_norm false), a stated one is kept, and a GGUF
  // stating no rotary width is refused (its kv_a is then wider than kv_lora_rank + 0).
  const auto& moe = spec_gguf->stages[0].layers[0].components[1];
  EXPECT_FALSE(std::get<bool>(moe.Find("normalize")->value));
  auto normed = gguf_values;
  normed.push_back({.key = "mistral4.expert_weights_norm", .value = true});
  auto spec_normed = Synthesize(mappings::Mistral4Mapping(), source, normed);
  ASSERT_TRUE(spec_normed.has_value()) << spec_normed.error();
  EXPECT_TRUE(
      std::get<bool>(spec_normed->stages[0].layers[0].components[1].Find("normalize")->value));
  auto no_rope = gguf_values;
  std::erase_if(no_rope,
                [](const SourceValue& v) { return v.key == "mistral4.rope.dimension_count"; });
  auto spec_no_rope = Synthesize(mappings::Mistral4Mapping(), source, no_rope);
  ASSERT_TRUE(spec_no_rope.has_value()) << spec_no_rope.error();
  EXPECT_EQ(spec_no_rope->stages[0].layers[0].components[0].Find("qk_rope_dim"), nullptr);
  EXPECT_FALSE(components::ValidateSpec(*spec_no_rope, source.tensors).has_value());

  // Mistral 4's softmax scale is plain for every container (its own implementation);
  // the multiplier only cancels the YaRN RoPE magnitude.
  EXPECT_TRUE(std::get<bool>(mla.Find("plain_softmax")->value));
  EXPECT_TRUE(
      std::get<bool>(spec_hf->stages[0].layers[0].components[0].Find("plain_softmax")->value));

  // Neither the GGUF key nor the transformers mscale_all_dim: both upstreams leave
  // YaRN's own RoPE magnitude, and so does the mapping (no multiplier).
  auto spec_none = Synthesize(mappings::Mistral4Mapping(), source, common_values);
  ASSERT_TRUE(spec_none.has_value()) << spec_none.error();
  EXPECT_EQ(spec_none->stages[0].layers[0].components[0].Find("yarn_log_multiplier"), nullptr);
}

// Mistral 4's transformers form (Mistral3ForConditionalGeneration's text config, the EXL3
// exports' wrapper): the Llama 4 query scale comes from rope_parameters.llama_4_scaling_beta and
// its length from original_max_position_embeddings, the softmax is plain, mscale_all_dim gives the
// RoPE multiplier, a padded kv_a keeps its stored width; a config without the beta is refused
// (transformers' get_llama_4_attn_scale has no default), and the widths and the router's
// normalization the config omits are transformers' Mistral4Config defaults.
TEST(SpecTest, Mistral4TransformersFormStatesItsQueryScale) {
  constexpr std::uint64_t kHidden = 64, kHeads = 4, kQLora = 32, kKvLora = 16, kNope = 64,
                          kRope = 64, kV = 128, kExpertHidden = 16, kExperts = 2;
  import::Checkpoint cp{.container = "safetensors",
                        .architecture = "mistral3",
                        .files = {{.name = "model.safetensors", .bytes = 0}}};
  const auto add = [&](std::string name, std::initializer_list<std::uint64_t> ne) {
    const auto f = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne));
    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    const std::uint64_t offset = (cp.files[0].bytes + 31) / 32 * 32;
    const std::uint64_t bytes = (*parts)[0].bytes;
    std::vector<std::uint64_t> dims(ne.begin(), ne.end());
    std::ranges::reverse(dims);
    cp.tensors.push_back({.name = std::move(name),
                          .format = f,
                          .extent = {.file = 0, .offset = offset, .bytes = bytes},
                          .dtype = "F32",
                          .dims = std::move(dims)});
    cp.files[0].bytes = offset + bytes;
  };
  add("language_model.model.embed_tokens.weight", {kHidden, 256});
  add("language_model.model.norm.weight", {kHidden});
  add("language_model.lm_head.weight", {kHidden, 256});
  const std::string l = "language_model.model.layers.0.";
  add(l + "input_layernorm.weight", {kHidden});
  add(l + "self_attn.q_a_proj.weight", {kHidden, kQLora});
  add(l + "self_attn.q_a_layernorm.weight", {kQLora});
  add(l + "self_attn.q_b_proj.weight", {kQLora, kHeads * (kNope + kRope)});
  // kv_lora_rank + qk_rope_dim = 80 outputs padded to 128, as turboderp's exports store them.
  add(l + "self_attn.kv_a_proj_with_mqa.weight", {kHidden, 128});
  add(l + "self_attn.kv_a_layernorm.weight", {kKvLora});
  add(l + "self_attn.kv_b_proj.weight", {kKvLora, kHeads * (kNope + kV)});
  add(l + "self_attn.o_proj.weight", {kHeads * kV, kHidden});
  add(l + "post_attention_layernorm.weight", {kHidden});
  add(l + "mlp.gate.weight", {kHidden, kExperts});
  for (std::uint64_t e = 0; e < kExperts; ++e) {
    const std::string x = std::format("{}mlp.experts.{}.", l, e);
    add(x + "gate_proj.weight", {kHidden, kExpertHidden});
    add(x + "up_proj.weight", {kHidden, kExpertHidden});
    add(x + "down_proj.weight", {kExpertHidden, kHidden});
  }
  add(l + "mlp.shared_experts.gate_proj.weight", {kHidden, kExpertHidden});
  add(l + "mlp.shared_experts.up_proj.weight", {kHidden, kExpertHidden});
  add(l + "mlp.shared_experts.down_proj.weight", {kExpertHidden, kHidden});
  // ExLlamaV3's per-expert compensation for its 1/128 up projections (interm_div).
  add(l + "mlp.None", {kExperts});
  // The widths (qk_nope/qk_rope/v head dims) and norm_topk_prob are left to Mistral4Config's
  // defaults (64, 64, 128, true).
  cp.metadata = {
      {.key = "model_type", .value = std::string{"mistral3"}},
      {.key = "text_config.hidden_act", .value = std::string{"silu"}},
      {.key = "text_config.hidden_size", .value = std::int64_t{kHidden}},
      {.key = "text_config.kv_lora_rank", .value = std::int64_t{kKvLora}},
      {.key = "text_config.max_position_embeddings", .value = std::int64_t{1048576}},
      {.key = "text_config.moe_intermediate_size", .value = std::int64_t{kExpertHidden}},
      {.key = "text_config.n_routed_experts", .value = std::int64_t{kExperts}},
      {.key = "text_config.num_attention_heads", .value = std::int64_t{kHeads}},
      {.key = "text_config.num_experts_per_tok", .value = std::int64_t{1}},
      {.key = "text_config.num_hidden_layers", .value = std::int64_t{1}},
      {.key = "text_config.q_lora_rank", .value = std::int64_t{kQLora}},
      {.key = "text_config.rms_norm_eps", .value = 1e-6},
      {.key = "text_config.rope_parameters.beta_fast", .value = 32.0},
      {.key = "text_config.rope_parameters.beta_slow", .value = 1.0},
      {.key = "text_config.rope_parameters.factor", .value = 128.0},
      {.key = "text_config.rope_parameters.llama_4_scaling_beta", .value = 0.1},
      {.key = "text_config.rope_parameters.mscale", .value = 1.0},
      {.key = "text_config.rope_parameters.mscale_all_dim", .value = 1.0},
      {.key = "text_config.rope_parameters.original_max_position_embeddings",
       .value = std::int64_t{8192}},
      {.key = "text_config.rope_parameters.rope_theta", .value = 10000.0},
      {.key = "text_config.rope_parameters.rope_type", .value = std::string{"yarn"}},
  };
  std::ranges::sort(cp.metadata, {}, &import::MetaEntry::key);
  const auto normalize = [](const import::Checkpoint& c) {
    const auto bound = import::NormalizationBound(c);
    EXPECT_TRUE(bound.has_value()) << (bound ? "" : bound.error().ToString());
    return import::Normalize(c, {.metadata_bytes = bound ? bound->metadata_bytes : 0,
                                 .work_units = bound ? bound->work_units : 0});
  };
  auto plan = normalize(cp);
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  const auto& spec = plan->spec();
  EXPECT_EQ(spec.stages[0].context, 1048576U);
  const auto& mla = spec.stages[0].layers[0].components[0];
  const auto real = [&](std::string_view name) { return std::get<double>(mla.Find(name)->value); };
  const auto integer = [&](std::string_view name) {
    return std::get<std::int64_t>(mla.Find(name)->value);
  };
  EXPECT_NEAR(real("attn_temp_scale"), 0.1, 1e-12);
  EXPECT_EQ(integer("attn_temp_length"), 8192);
  EXPECT_TRUE(std::get<bool>(mla.Find("plain_softmax")->value));
  EXPECT_NEAR(real("yarn_log_multiplier"), 1.0, 1e-12);
  EXPECT_EQ(integer("kv_a_width"), 128);
  EXPECT_EQ(integer("qk_nope_dim"), static_cast<std::int64_t>(kNope));
  EXPECT_EQ(integer("qk_rope_dim"), static_cast<std::int64_t>(kRope));
  EXPECT_EQ(integer("v_dim"), static_cast<std::int64_t>(kV));
  EXPECT_TRUE(std::get<bool>(spec.stages[0].layers[0].components[1].Find("normalize")->value));
  EXPECT_TRUE(std::get<bool>(spec.stages[0].layers[0].components[1].Find("expert_scales")->value));
  EXPECT_FALSE(spec::StageContextCause(mappings::Mistral4Mapping(), "mistral3", "safetensors", spec)
                   .has_value());
  const auto valid = components::ValidateSpec(spec, plan->canonical().tensors);
  EXPECT_TRUE(valid.has_value()) << (valid ? "" : valid.error());

  // Without the beta: refused, never served without (or with an invented) query scale.
  import::Checkpoint silent = cp;
  std::erase_if(silent.metadata, [](const import::MetaEntry& e) {
    return e.key == "text_config.rope_parameters.llama_4_scaling_beta";
  });
  auto refused = normalize(silent);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().ToString().find("attention.attn_temp_scale"), std::string::npos)
      << refused.error().ToString();

  // The transformers form without ExLlamaV3's compensation: no per-expert scale.
  import::Checkpoint unscaled = cp;
  std::erase_if(unscaled.tensors, [&](const auto& t) { return t.name == l + "mlp.None"; });
  auto plain = normalize(unscaled);
  ASSERT_TRUE(plain.has_value()) << plain.error().ToString();
  EXPECT_FALSE(
      std::get<bool>(plain->spec().stages[0].layers[0].components[1].Find("expert_scales")->value));

  // The EXL3 dialect requires the scale (every ExLlamaV3 export pre-scales its routed up
  // projections; the 1.6.6 exporter no longer writes the tensor): stated, it applies; absent,
  // the import is refused rather than served 128x small.
  import::Checkpoint exl3 = cp;
  exl3.container = "exl3";
  auto exl3_plan = normalize(exl3);
  ASSERT_TRUE(exl3_plan.has_value()) << exl3_plan.error().ToString();
  EXPECT_TRUE(std::get<bool>(
      exl3_plan->spec().stages[0].layers[0].components[1].Find("expert_scales")->value));
  unscaled.container = "exl3";
  EXPECT_FALSE(normalize(unscaled).has_value());
}

TEST(SpecTest, Mistral4ConsolidatedParamsJsonAndCompressedNvfp4A16) {
  // Mistral-Small-4-119B-2603-NVFP4 contract: params.json + consolidated
  // tensor names + compressed-tensors NVFP4A16 (group 16, F8_E4M3 scales,
  // .weight_scale_2 reciprocal global scales, ignored .input_global_scale and
  // vision_encoder/patch_merger/vision_language_adapter/pre_mm_projector_norm).
  constexpr std::uint64_t kDim = 256;
  constexpr std::uint64_t kVocab = 512;
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLora = 128;
  constexpr std::uint64_t kKvLora = 64;
  constexpr std::uint64_t kNope = 64;
  constexpr std::uint64_t kRope = 64;
  constexpr std::uint64_t kV = 128;
  constexpr std::uint64_t kExpHidden = 128;
  constexpr std::uint64_t kExperts = 4;

  import::Checkpoint cp;
  cp.container = "safetensors";
  cp.architecture = "mistral4";
  cp.quantization = "compressed-tensors nvfp4-pack-quantized";
  cp.files = {{.name = "consolidated-00001-of-00001.safetensors", .bytes = 1ULL << 30}};
  cp.metadata = {
      {.key = "model_type", .value = std::string("mistral4")},
      {.key = "dim", .value = static_cast<std::int64_t>(kDim)},
      {.key = "head_dim", .value = std::int64_t{128}},
      {.key = "hidden_dim", .value = std::int64_t{512}},
      {.key = "kv_lora_rank", .value = static_cast<std::int64_t>(kKvLora)},
      {.key = "llama_4_scaling.beta", .value = 0.1},
      {.key = "llama_4_scaling.original_max_position_embeddings", .value = std::int64_t{8192}},
      {.key = "max_position_embeddings", .value = std::int64_t{1048576}},
      {.key = "moe.expert_hidden_dim", .value = static_cast<std::int64_t>(kExpHidden)},
      {.key = "moe.expert_model_parallel", .value = std::int64_t{1}},
      {.key = "moe.expert_parallel", .value = std::int64_t{1}},
      {.key = "moe.first_k_dense_replace", .value = std::int64_t{0}},
      {.key = "moe.num_expert_groups", .value = std::int64_t{1}},
      {.key = "moe.num_expert_groups_per_tok", .value = std::int64_t{1}},
      {.key = "moe.num_experts", .value = static_cast<std::int64_t>(kExperts)},
      {.key = "moe.num_experts_per_tok", .value = std::int64_t{2}},
      {.key = "moe.num_shared_experts", .value = std::int64_t{1}},
      {.key = "moe.route_every_n", .value = std::int64_t{1}},
      {.key = "moe.routed_scale", .value = 1.0},
      {.key = "n_heads", .value = static_cast<std::int64_t>(kHeads)},
      {.key = "n_kv_heads", .value = static_cast<std::int64_t>(kHeads)},
      {.key = "n_layers", .value = std::int64_t{1}},
      {.key = "norm_eps", .value = 1e-6},
      {.key = "q_lora_rank", .value = static_cast<std::int64_t>(kQLora)},
      {.key = "qk_nope_head_dim", .value = static_cast<std::int64_t>(kNope)},
      {.key = "qk_rope_head_dim", .value = static_cast<std::int64_t>(kRope)},
      {.key = "rope_theta", .value = 10000.0},
      {.key = "tied_embeddings", .value = false},
      {.key = "v_head_dim", .value = static_cast<std::int64_t>(kV)},
      {.key = "vision_encoder.hidden_size", .value = std::int64_t{1024}},
      {.key = "vocab_size", .value = static_cast<std::int64_t>(kVocab)},
      {.key = "yarn.alpha", .value = std::int64_t{1}},
      {.key = "yarn.apply_scale", .value = false},
      {.key = "yarn.beta", .value = std::int64_t{32}},
      {.key = "yarn.factor", .value = std::int64_t{128}},
      {.key = "yarn.original_max_position_embeddings", .value = std::int64_t{8192}},
  };

  std::uint64_t cursor = 0;
  const auto add_bf16 = [&](std::string name, std::initializer_list<std::uint64_t> py_dims) {
    std::vector<std::uint64_t> dims(py_dims);
    std::vector<std::uint64_t> ne(dims.rbegin(), dims.rend());
    std::uint64_t elems = 1;
    for (const auto d : dims) elems *= d;
    const std::uint64_t bytes = elems * 2;
    cp.tensors.push_back({.name = std::move(name),
                          .format = ir::Dense(format::Encoding::kBF16, *format::ShapeOf(ne)),
                          .extent = {.file = 0, .offset = cursor, .bytes = bytes},
                          .dtype = "BF16",
                          .dims = std::move(dims)});
    cursor += bytes;
  };
  const auto add_f32_scalar = [&](std::string name) {
    cp.tensors.push_back({.name = std::move(name),
                          .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1})),
                          .extent = {.file = 0, .offset = cursor, .bytes = 4},
                          .dtype = "F32",
                          .dims = {1}});
    cursor += 4;
  };
  const auto add_nvfp4 = [&](const std::string& stem, std::uint64_t n, std::uint64_t k) {
    format::TensorFormat f{
        .encoding = format::Encoding::kNvfp4,
        .params = {.tensor_scale = true},
        .layout = format::Layout::kSplit,
        .shape = {.ne = {k, n, 1, 1}, .rank = 2},
    };
    const std::uint64_t code_bytes = n * (k / 2);
    const std::uint64_t scale_bytes = n * (k / 16);
    cp.tensors.push_back({.name = stem + ".weight",
                          .format = f,
                          .part = format::PartRole::kCodes,
                          .extent = {.file = 0, .offset = cursor, .bytes = code_bytes},
                          .dtype = "U8",
                          .dims = {n, k / 2}});
    cursor += code_bytes;
    cp.tensors.push_back({.name = stem + ".weight_scale",
                          .format = f,
                          .part = format::PartRole::kBlockScales,
                          .extent = {.file = 0, .offset = cursor, .bytes = scale_bytes},
                          .dtype = "F8_E4M3",
                          .dims = {n, k / 16}});
    cursor += scale_bytes;
    cp.tensors.push_back({.name = stem + ".weight_scale_2",
                          .format = f,
                          .part = format::PartRole::kTensorScale,
                          .extent = {.file = 0, .offset = cursor, .bytes = 4},
                          .dtype = "F32",
                          .dims = {1},
                          .scalar_storage = format::Encoding::kF32,
                          .scalar_fold = import::ScalarFold::kReciprocal});
    cursor += 4;
    add_f32_scalar(stem + ".input_global_scale");
  };

  add_bf16("tok_embeddings.weight", {kVocab, kDim});
  add_bf16("norm.weight", {kDim});
  add_bf16("output.weight", {kVocab, kDim});
  add_bf16("layers.0.attention_norm.weight", {kDim});
  add_bf16("layers.0.attention.wq_a.weight", {kQLora, kDim});
  add_bf16("layers.0.attention.q_a_norm.weight", {kQLora});
  add_bf16("layers.0.attention.wq_b.weight", {kHeads * (kNope + kRope), kQLora});
  add_bf16("layers.0.attention.wkv_a_with_mqa.weight", {kKvLora + kRope, kDim});
  add_bf16("layers.0.attention.kv_a_norm.weight", {kKvLora});
  add_bf16("layers.0.attention.wkv_b.weight", {kHeads * (kNope + kV), kKvLora});
  add_bf16("layers.0.attention.wo.weight", {kDim, kHeads * kV});
  add_bf16("layers.0.ffn_norm.weight", {kDim});
  add_bf16("layers.0.gate.weight", {kExperts, kDim});
  for (std::uint64_t e = 0; e < kExperts; ++e) {
    const std::string ep = std::format("layers.0.experts.{}", e);
    add_nvfp4(ep + ".w1", kExpHidden, kDim);
    add_nvfp4(ep + ".w3", kExpHidden, kDim);
    add_nvfp4(ep + ".w2", kDim, kExpHidden);
  }
  add_nvfp4("layers.0.shared_experts.w1", kExpHidden, kDim);
  add_nvfp4("layers.0.shared_experts.w3", kExpHidden, kDim);
  add_nvfp4("layers.0.shared_experts.w2", kDim, kExpHidden);
  // Ignored vision & projector tensors.
  add_bf16("vision_encoder.ln_pre.weight", {16});
  add_bf16("vision_language_adapter.w_in.weight", {16, 16});
  add_bf16("patch_merger.merging_layer.weight", {16, 16});
  add_bf16("pre_mm_projector_norm.weight", {16});

  std::ranges::sort(cp.metadata, {}, &import::MetaEntry::key);
  const auto bound = import::NormalizationBound(cp);
  ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
  const auto plan = import::Normalize(
      cp, {.metadata_bytes = bound->metadata_bytes, .work_units = bound->work_units});
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  const auto& spec = plan->spec();
  EXPECT_EQ(spec.stages[0].context, 1048576U);
  const auto& mla = spec.stages[0].layers[0].components[0];
  EXPECT_NEAR(std::get<double>(mla.Find("attn_temp_scale")->value), 0.1, 1e-12);
  EXPECT_EQ(std::get<std::int64_t>(mla.Find("attn_temp_length")->value), 8192);
  EXPECT_NEAR(std::get<double>(mla.Find("rope_factor")->value), 128.0, 1e-12);
  EXPECT_EQ(std::get<std::int64_t>(mla.Find("yarn_context")->value), 8192);
  const auto& moe = spec.stages[0].layers[0].components[1];
  EXPECT_EQ(std::get<std::int64_t>(moe.Find("experts")->value),
            static_cast<std::int64_t>(kExperts));
  EXPECT_EQ(std::get<std::int64_t>(moe.Find("used")->value), 2);
  EXPECT_TRUE(std::get<bool>(moe.Find("gate_scale")->value));
  EXPECT_TRUE(std::get<bool>(moe.Find("up_scale")->value));
  EXPECT_TRUE(std::get<bool>(moe.Find("down_scale")->value));
  const auto valid = components::ValidateSpec(spec, plan->canonical().tensors);
  EXPECT_TRUE(valid.has_value()) << (valid ? "" : valid.error());
}

TEST(SpecTest, NemotronHBoltGgufLatentMoeHeterogeneousPuzzleBlocks) {
  // NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF contract: nemotron_h_moe GGUF,
  // heterogeneous M/E/A/E puzzle blocks without layer_types, per-layer
  // expert_used_count and expert_feed_forward_length arrays, per-layer E
  // inferred from ffn_gate_inp.weight (240 vs 496 while header expert_count=496),
  // ffn_latent_down/up aliases (latent_dim=64), expert_gating_func=2, and
  // GGML_TYPE_NVFP4 ssm_in/ssm_out with paired F32 tensor_scale.
  constexpr std::uint64_t kDim = 128;
  constexpr std::uint64_t kVocab = 256;
  constexpr std::uint64_t kLatent = 64;
  constexpr std::uint64_t kShHidden = 192;
  constexpr std::uint64_t kExpHidden1 = 128;
  constexpr std::uint64_t kExpHidden3 = 256;
  constexpr std::uint64_t kE1 = 240;
  constexpr std::uint64_t kE3 = 496;
  constexpr std::uint64_t kInner = 128;
  constexpr std::uint64_t kState = 16;
  constexpr std::uint64_t kGroups = 2;
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kConvCh = kInner + (2 * kGroups * kState);
  constexpr std::uint64_t kInProjOut = (2 * kInner) + (2 * kGroups * kState) + kHeads;

  import::Checkpoint cp;
  cp.container = "gguf";
  cp.architecture = "nemotron_h_moe";
  cp.files = {{.name = "bolt.gguf", .bytes = 1ULL << 30}};
  cp.metadata = {
      {.key = "general.architecture", .value = std::string("nemotron_h_moe")},
      {.key = "nemotron_h_moe.block_count", .value = std::int64_t{4}},
      {.key = "nemotron_h_moe.context_length", .value = std::int64_t{262144}},
      {.key = "nemotron_h_moe.embedding_length", .value = static_cast<std::int64_t>(kDim)},
      {.key = "nemotron_h_moe.feed_forward_length",
       .value = std::vector<std::int64_t>{0, kExpHidden1, 0, kExpHidden3}},
      {.key = "nemotron_h_moe.attention.head_count", .value = std::int64_t{4}},
      {.key = "nemotron_h_moe.attention.head_count_kv",
       .value = std::vector<std::int64_t>{0, 0, 2, 0}},
      {.key = "nemotron_h_moe.attention.layer_norm_rms_epsilon", .value = 1e-5},
      {.key = "nemotron_h_moe.attention.layer_norm_epsilon", .value = 1e-5},
      {.key = "nemotron_h_moe.attention.key_length", .value = std::int64_t{32}},
      {.key = "nemotron_h_moe.attention.value_length", .value = std::int64_t{32}},
      {.key = "nemotron_h_moe.rope.dimension_count", .value = std::int64_t{32}},
      {.key = "nemotron_h_moe.rope.scaling.finetuned", .value = false},
      {.key = "nemotron_h_moe.vocab_size", .value = static_cast<std::int64_t>(kVocab)},
      {.key = "nemotron_h_moe.ssm.conv_kernel", .value = static_cast<std::int64_t>(kConv)},
      {.key = "nemotron_h_moe.ssm.state_size", .value = static_cast<std::int64_t>(kState)},
      {.key = "nemotron_h_moe.ssm.group_count", .value = static_cast<std::int64_t>(kGroups)},
      {.key = "nemotron_h_moe.ssm.inner_size", .value = static_cast<std::int64_t>(kInner)},
      {.key = "nemotron_h_moe.ssm.time_step_rank", .value = static_cast<std::int64_t>(kHeads)},
      {.key = "nemotron_h_moe.expert_count", .value = static_cast<std::int64_t>(kE3)},
      {.key = "nemotron_h_moe.expert_used_count", .value = std::vector<std::int64_t>{0, 9, 0, 9}},
      {.key = "nemotron_h_moe.expert_feed_forward_length",
       .value = std::vector<std::int64_t>{0, kExpHidden1, 0, kExpHidden3}},
      {.key = "nemotron_h_moe.expert_shared_feed_forward_length",
       .value = static_cast<std::int64_t>(kShHidden)},
      {.key = "nemotron_h_moe.expert_shared_count", .value = std::int64_t{1}},
      {.key = "nemotron_h_moe.expert_group_count", .value = std::int64_t{1}},
      {.key = "nemotron_h_moe.expert_group_used_count", .value = std::int64_t{1}},
      {.key = "nemotron_h_moe.expert_gating_func", .value = std::int64_t{2}},
      {.key = "nemotron_h_moe.expert_weights_norm", .value = true},
      {.key = "nemotron_h_moe.expert_weights_scale", .value = 5.0},
      {.key = "nemotron_h_moe.moe_latent_size", .value = static_cast<std::int64_t>(kLatent)},
  };

  std::uint64_t cursor = 0;
  const auto add_f32 = [&](std::string name, std::initializer_list<std::uint64_t> ne,
                           bool experts = false) {
    std::vector<std::uint64_t> dims(ne);
    std::uint64_t elems = 1;
    for (const auto d : dims) elems *= d;
    const std::uint64_t bytes = elems * 4;
    cp.tensors.push_back({.name = std::move(name),
                          .format = ir::Dense(format::Encoding::kF32, *format::ShapeOf(dims)),
                          .experts = experts,
                          .extent = {.file = 0, .offset = cursor, .bytes = bytes},
                          .dtype = "F32",
                          .dims = dims});
    cursor += bytes;
  };
  const auto add_nvfp4_gguf = [&](const std::string& stem, std::uint64_t k, std::uint64_t n) {
    format::TensorFormat f{
        .encoding = format::Encoding::kNvfp4,
        .params = {.tensor_scale = true},
        .layout = format::Layout::kGgmlNvfp4Blocks,
        .shape = {.ne = {k, n, 1, 1}, .rank = 2},
    };
    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    const std::uint64_t data_bytes = parts->Find(format::PartRole::kData)->bytes;
    cp.tensors.push_back({.name = stem + ".weight",
                          .format = f,
                          .part = format::PartRole::kData,
                          .extent = {.file = 0, .offset = cursor, .bytes = data_bytes},
                          .dtype = "nvfp4",
                          .dims = {k, n}});
    cursor += data_bytes;
    cp.tensors.push_back({.name = stem + ".weight_scale_2",
                          .format = f,
                          .part = format::PartRole::kTensorScale,
                          .extent = {.file = 0, .offset = cursor, .bytes = 4},
                          .dtype = "F32",
                          .dims = {1}});
    cursor += 4;
  };

  add_f32("token_embd.weight", {kDim, kVocab});
  // Layer 0: Mamba2 with GGML_TYPE_NVFP4 ssm_in/ssm_out + paired tensor_scale
  add_f32("blk.0.attn_norm.weight", {kDim});
  add_nvfp4_gguf("blk.0.ssm_in", kDim, kInProjOut);
  add_f32("blk.0.ssm_conv1d.weight", {kConv, kConvCh});
  add_f32("blk.0.ssm_conv1d.bias", {kConvCh});
  add_f32("blk.0.ssm_dt.bias", {kHeads});
  add_f32("blk.0.ssm_a", {1, kHeads});
  add_f32("blk.0.ssm_d", {1, kHeads});
  add_f32("blk.0.ssm_norm.weight", {kInner});
  add_nvfp4_gguf("blk.0.ssm_out", kInner, kDim);
  // Layer 1: Latent MoE with E=240, expert_hidden=128
  add_f32("blk.1.attn_norm.weight", {kDim});
  add_f32("blk.1.ffn_gate_inp.weight", {kDim, kE1});
  add_f32("blk.1.exp_probs_b.bias", {kE1});
  add_f32("blk.1.ffn_latent_down.weight", {kDim, kLatent});
  add_f32("blk.1.ffn_latent_up.weight", {kLatent, kDim});
  add_f32("blk.1.ffn_up_exps.weight", {kLatent, kExpHidden1, kE1}, true);
  add_f32("blk.1.ffn_down_exps.weight", {kExpHidden1, kLatent, kE1}, true);
  add_f32("blk.1.ffn_up_shexp.weight", {kDim, kShHidden});
  add_f32("blk.1.ffn_down_shexp.weight", {kShHidden, kDim});
  // Layer 2: NoPE GQA Attention
  add_f32("blk.2.attn_norm.weight", {kDim});
  add_f32("blk.2.attn_q.weight", {kDim, kDim});
  add_f32("blk.2.attn_k.weight", {kDim, 64});
  add_f32("blk.2.attn_v.weight", {kDim, 64});
  add_f32("blk.2.attn_output.weight", {kDim, kDim});
  // Layer 3: Latent MoE with E=496, expert_hidden=256
  add_f32("blk.3.attn_norm.weight", {kDim});
  add_f32("blk.3.ffn_gate_inp.weight", {kDim, kE3});
  add_f32("blk.3.exp_probs_b.bias", {kE3});
  add_f32("blk.3.ffn_latent_down.weight", {kDim, kLatent});
  add_f32("blk.3.ffn_latent_up.weight", {kLatent, kDim});
  add_f32("blk.3.ffn_up_exps.weight", {kLatent, kExpHidden3, kE3}, true);
  add_f32("blk.3.ffn_down_exps.weight", {kExpHidden3, kLatent, kE3}, true);
  add_f32("blk.3.ffn_up_shexp.weight", {kDim, kShHidden});
  add_f32("blk.3.ffn_down_shexp.weight", {kShHidden, kDim});
  // Head
  add_f32("output_norm.weight", {kDim});
  add_f32("output.weight", {kDim, kVocab});

  std::ranges::sort(cp.metadata, {}, &import::MetaEntry::key);
  const auto bound = import::NormalizationBound(cp);
  ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
  const auto plan = import::Normalize(
      cp, {.metadata_bytes = bound->metadata_bytes, .work_units = bound->work_units});
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  const auto& layers = plan->spec().stages[0].layers;
  ASSERT_EQ(layers.size(), 4U);
  EXPECT_EQ(layers[0].components[0].kind, "attention.mamba2");
  EXPECT_EQ(layers[1].components[0].kind, "ffn.moe");
  EXPECT_EQ(layers[2].components[0].kind, "attention.dense");
  EXPECT_EQ(layers[3].components[0].kind, "ffn.moe");
  EXPECT_EQ(std::get<std::int64_t>(layers[1].components[0].Find("experts")->value),
            static_cast<std::int64_t>(kE1));
  EXPECT_EQ(std::get<std::int64_t>(layers[1].components[0].Find("used")->value), 9);
  EXPECT_EQ(std::get<std::int64_t>(layers[1].components[0].Find("expert_hidden")->value),
            static_cast<std::int64_t>(kExpHidden1));
  EXPECT_EQ(std::get<std::int64_t>(layers[1].components[0].Find("latent_dim")->value),
            static_cast<std::int64_t>(kLatent));
  EXPECT_EQ(std::get<std::int64_t>(layers[3].components[0].Find("experts")->value),
            static_cast<std::int64_t>(kE3));
  EXPECT_EQ(std::get<std::int64_t>(layers[3].components[0].Find("used")->value), 9);
  EXPECT_EQ(std::get<std::int64_t>(layers[3].components[0].Find("expert_hidden")->value),
            static_cast<std::int64_t>(kExpHidden3));
  EXPECT_EQ(std::get<std::int64_t>(layers[3].components[0].Find("latent_dim")->value),
            static_cast<std::int64_t>(kLatent));
  // Regression: GGUF blk.*.ssm_a already stores -exp(A_log), so NemotronHDialect
  // must preserve kNemotronHFolds (ssm.a_neg_exp) and leave mamba.a_log false.
  const auto& stage_folds = plan->spec().stages[0].folds;
  EXPECT_TRUE(std::ranges::contains(stage_folds, "ssm.a_neg_exp"));
  const auto* a_log = layers[0].components[0].Find("a_log");
  EXPECT_TRUE(a_log == nullptr || !std::get<bool>(a_log->value));
  const auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
  EXPECT_TRUE(valid.has_value()) << (valid ? "" : valid.error());
}

// A checkpoint's declared W4A4 is no mapping's: Llama 4 keeps the generic
// decoder policy, and the runtime sets product declared_fp4_inputs from the
// artifact (HoldsDeclaredFp4Matrices).
TEST(SpecTest, Llama4KeepsTheDensePolicy) {
  const auto rules = PolicyRules(mappings::Llama4Mapping());
  ASSERT_TRUE(rules);
  ASSERT_EQ(rules->size(), 1U);
  EXPECT_TRUE((*rules)[0].gate.empty());
  EXPECT_EQ((*rules)[0].text.find("declared_fp4_inputs"), std::string_view::npos);
}

TEST(SpecTest, Llama4SupportsGgufTempTuningAndMaverickInterleavedMoeAndNoRopeLayers) {
  const auto add_tensor = [](spec::Source& s, std::string name,
                             std::initializer_list<std::uint64_t> ne, bool expert = false) {
    s.tensors.push_back({.name = std::move(name),
                         .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                         .experts = expert});
  };

  // 1. R4-N2: Llama 4 GGUF synthesizes attn_temp_tuning = true, floor_scale = 8192, scale = 0.1.
  {
    spec::Source source{.architecture = "llama4", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});
    for (int l = 0; l < 4; ++l) {
      const std::string p = std::format("blk.{}.", l);
      add_tensor(source, p + "attn_norm.weight", {64});
      add_tensor(source, p + "attn_q.weight", {64, 64});
      add_tensor(source, p + "attn_k.weight", {64, 32});
      add_tensor(source, p + "attn_v.weight", {64, 32});
      add_tensor(source, p + "attn_output.weight", {64, 64});
      add_tensor(source, p + "ffn_norm.weight", {64});
      add_tensor(source, p + "ffn_gate_inp.weight", {64, 4});
      add_tensor(source, p + "ffn_gate_exps.weight", {64, 64, 4}, true);
      add_tensor(source, p + "ffn_up_exps.weight", {64, 64, 4}, true);
      add_tensor(source, p + "ffn_down_exps.weight", {64, 64, 4}, true);
      add_tensor(source, p + "ffn_gate_shexp.weight", {64, 64});
      add_tensor(source, p + "ffn_up_shexp.weight", {64, 64});
      add_tensor(source, p + "ffn_down_shexp.weight", {64, 64});
    }
    const std::vector<SourceValue> values{
        {.key = "llama4.context_length", .value = std::int64_t{8192}},
        {.key = "llama4.embedding_length", .value = std::int64_t{64}},
        {.key = "llama4.block_count", .value = std::int64_t{4}},
        {.key = "llama4.feed_forward_length", .value = std::int64_t{64}},
        {.key = "llama4.expert_feed_forward_length", .value = std::int64_t{64}},
        {.key = "llama4.expert_count", .value = std::int64_t{4}},
        {.key = "llama4.expert_used_count", .value = std::int64_t{1}},
        {.key = "llama4.attention.head_count", .value = std::int64_t{4}},
        {.key = "llama4.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "llama4.attention.key_length", .value = std::int64_t{16}},
        {.key = "llama4.attention.value_length", .value = std::int64_t{16}},
        {.key = "llama4.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "llama4.rope.freq_base", .value = 500000.0},
        {.key = "llama4.rope.dimension_count", .value = std::int64_t{16}},
        {.key = "llama4.attention.chunk_size", .value = std::int64_t{1024}},
    };
    auto spec = Synthesize(mappings::Llama4Mapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 4U);
    // Layer 3 is NoPE ('f') with attn_temp_tuning = true
    const ComponentRef& nope_attn = spec->stages[0].layers[3].components[0];
    ASSERT_NE(nope_attn.Find("attn_temp_tuning"), nullptr);
    EXPECT_TRUE(std::get<bool>(nope_attn.Find("attn_temp_tuning")->value));
    EXPECT_NEAR(std::get<double>(nope_attn.Find("attn_temp_floor_scale")->value), 8192.0, 1e-6);
    EXPECT_NEAR(std::get<double>(nope_attn.Find("attn_temp_scale")->value), 0.1, 1e-6);
  }

  // 2. R4-N8: Maverick-style HF config with interleave_moe_layer_step = 2, use_qk_norm = false,
  // and explicit no_rope_layers = [1, 0], using real language_model.model.layers.* tensor names.
  {
    import::Checkpoint cp{.container = "safetensors",
                          .architecture = "Llama4ForConditionalGeneration",
                          .files = {{.name = "model.safetensors", .bytes = 0}}};
    const auto add_cp_tensor = [&](std::string name, std::initializer_list<std::uint64_t> ne,
                                   bool experts = false) {
      const auto f = ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne));
      const auto parts = format::PartsOf(f);
      ASSERT_TRUE(parts.has_value());
      const std::uint64_t offset = (cp.files[0].bytes + 31) / 32 * 32;
      const std::uint64_t bytes = (*parts)[0].bytes;
      std::vector<std::uint64_t> dims(ne.begin(), ne.end());
      std::ranges::reverse(dims);
      cp.tensors.push_back({.name = std::move(name),
                            .format = f,
                            .experts = experts,
                            .extent = {.file = 0, .offset = offset, .bytes = bytes},
                            .dtype = "F32",
                            .dims = std::move(dims)});
      cp.files[0].bytes = offset + bytes;
    };
    add_cp_tensor("language_model.model.embed_tokens.weight", {64, 256});
    add_cp_tensor("language_model.model.norm.weight", {64});
    add_cp_tensor("language_model.lm_head.weight", {64, 256});
    // Layer 0: dense FFN (step 2 -> odd index 1 is MoE, index 0 is dense), RoPE enabled
    {
      const std::string p = "language_model.model.layers.0.";
      add_cp_tensor(p + "input_layernorm.weight", {64});
      add_cp_tensor(p + "self_attn.q_proj.weight", {64, 64});
      add_cp_tensor(p + "self_attn.k_proj.weight", {64, 32});
      add_cp_tensor(p + "self_attn.v_proj.weight", {64, 32});
      add_cp_tensor(p + "self_attn.o_proj.weight", {64, 64});
      add_cp_tensor(p + "post_attention_layernorm.weight", {64});
      add_cp_tensor(p + "feed_forward.gate_proj.weight", {64, 128});
      add_cp_tensor(p + "feed_forward.up_proj.weight", {64, 128});
      add_cp_tensor(p + "feed_forward.down_proj.weight", {128, 64});
    }
    // Layer 1: MoE FFN, NoPE (no_rope_layers[1]=0)
    {
      const std::string p = "language_model.model.layers.1.";
      add_cp_tensor(p + "input_layernorm.weight", {64});
      add_cp_tensor(p + "self_attn.q_proj.weight", {64, 64});
      add_cp_tensor(p + "self_attn.k_proj.weight", {64, 32});
      add_cp_tensor(p + "self_attn.v_proj.weight", {64, 32});
      add_cp_tensor(p + "self_attn.o_proj.weight", {64, 64});
      add_cp_tensor(p + "post_attention_layernorm.weight", {64});
      add_cp_tensor(p + "feed_forward.router.weight", {64, 128});
      add_cp_tensor(p + "feed_forward.experts.gate_up_proj", {64, 128, 128}, true);
      add_cp_tensor(p + "feed_forward.experts.down_proj", {64, 64, 128}, true);
      add_cp_tensor(p + "feed_forward.shared_expert.gate_proj.weight", {64, 64});
      add_cp_tensor(p + "feed_forward.shared_expert.up_proj.weight", {64, 64});
      add_cp_tensor(p + "feed_forward.shared_expert.down_proj.weight", {64, 64});
    }
    cp.metadata = {
        {.key = "model_type", .value = std::string{"Llama4ForConditionalGeneration"}},
        {.key = "text_config.attention_chunk_size", .value = std::int64_t{1024}},
        {.key = "text_config.head_dim", .value = std::int64_t{16}},
        {.key = "text_config.hidden_size", .value = std::int64_t{64}},
        {.key = "text_config.interleave_moe_layer_step", .value = std::int64_t{2}},
        {.key = "text_config.intermediate_size", .value = std::int64_t{64}},
        {.key = "text_config.intermediate_size_mlp", .value = std::int64_t{128}},
        {.key = "text_config.max_position_embeddings", .value = std::int64_t{8192}},
        {.key = "text_config.no_rope_layers", .value = std::vector<std::int64_t>{1, 0}},
        {.key = "text_config.num_attention_heads", .value = std::int64_t{4}},
        {.key = "text_config.num_experts_per_tok", .value = std::int64_t{1}},
        {.key = "text_config.num_hidden_layers", .value = std::int64_t{2}},
        {.key = "text_config.num_key_value_heads", .value = std::int64_t{2}},
        {.key = "text_config.num_local_experts", .value = std::int64_t{128}},
        {.key = "text_config.rms_norm_eps", .value = 1e-5},
        {.key = "text_config.rope_theta", .value = 500000.0},
        {.key = "text_config.use_qk_norm", .value = false},
    };
    std::ranges::sort(cp.metadata, {}, &import::MetaEntry::key);
    const auto bound = import::NormalizationBound(cp);
    ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
    auto plan = import::Normalize(
        cp, {.metadata_bytes = bound->metadata_bytes, .work_units = bound->work_units});
    ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
    const auto& spec = plan->spec();
    ASSERT_EQ(spec.stages[0].layers.size(), 2U);
    EXPECT_EQ(spec.stages[0].layers[0].components[1].kind, "ffn.glu");
    EXPECT_EQ(std::get<std::int64_t>(spec.stages[0].layers[0].components[1].Find("hidden")->value),
              128);
    EXPECT_EQ(spec.stages[0].layers[1].components[1].kind, "ffn.moe");
    EXPECT_TRUE(std::get<bool>(spec.stages[0].layers[1].components[1].Find("stacked")->value));
    EXPECT_EQ(
        std::get<std::int64_t>(spec.stages[0].layers[0].components[0].Find("rope_dims")->value),
        16);
    EXPECT_EQ(
        std::get<std::int64_t>(spec.stages[0].layers[1].components[0].Find("rope_dims")->value), 0);
    EXPECT_FALSE(
        std::get<bool>(spec.stages[0].layers[0].components[0].Find("qk_norm_unweighted")->value));
    const auto valid = components::ValidateSpec(spec, plan->canonical().tensors);
    EXPECT_TRUE(valid.has_value()) << (valid ? "" : valid.error());

    // F7a: the HF text config's training and provenance keys are
    // auxiliary, hidden_act must be SiLU, and ModelOpt's activation and FP8
    // KV-cache scales are ignored (unread: F16 K/V and the matrices' own
    // encodings).
    {
      import::Checkpoint extra = cp;
      for (const auto& [key, value] :
           std::initializer_list<std::pair<std::string, import::MetaValue>>{
               {"text_config.hidden_act", std::string{"silu"}},
               {"text_config.attention_bias", false},
               {"text_config.attention_dropout", 0.0},
               {"text_config.initializer_range", 0.02},
               {"text_config.use_cache", true},
               {"text_config.torch_dtype", std::string{"bfloat16"}},
               {"text_config.bos_token_id", std::int64_t{200000}},
               {"text_config.pad_token_id", std::int64_t{200018}},
               {"text_config.output_router_logits", false},
               {"text_config.router_aux_loss_coef", 0.001},
               {"text_config.router_jitter_noise", 0.0},
               {"text_config.for_llm_compressor", false},
               {"text_config._attn_implementation_autoset", true},
               {"boi_token_index", std::int64_t{200080}},
               {"eoi_token_index", std::int64_t{200081}},
               {"image_token_index", std::int64_t{200092}}})
        extra.metadata.push_back({.key = key, .value = value});
      std::ranges::sort(extra.metadata, {}, &import::MetaEntry::key);
      const auto scale = [&](std::string name) {
        const std::uint64_t offset = (extra.files[0].bytes + 31) / 32 * 32;
        extra.tensors.push_back({.name = std::move(name),
                                 .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1})),
                                 .extent = {.file = 0, .offset = offset, .bytes = 4},
                                 .dtype = "F32",
                                 .dims = {}});  // ModelOpt's scalars: shape []
        extra.files[0].bytes = offset + 4;
      };
      for (const std::string layer : {"0", "1"}) {
        const std::string p = "language_model.model.layers." + layer + ".";
        for (const char* proj : {"q_proj", "k_proj", "v_proj", "o_proj"})
          scale(p + "self_attn." + proj + ".input_scale");
        scale(p + "self_attn.k_proj.k_scale");
        scale(p + "self_attn.v_proj.v_scale");
      }
      const std::string moe = "language_model.model.layers.1.feed_forward.";
      scale(moe + "experts.gate_up_proj_input_scale");
      scale(moe + "experts.down_proj_input_scale");
      for (const char* proj : {"gate_proj", "up_proj", "down_proj"})
        scale(moe + "shared_expert." + proj + ".input_scale");
      // The layers a checkpoint normalizes to, or its refusal.
      const auto normalize =
          [](const import::Checkpoint& c) -> std::expected<std::size_t, std::string> {
        const auto b = import::NormalizationBound(c);
        if (!b) return std::unexpected(b.error().ToString());
        auto normalized = import::Normalize(
            c, {.metadata_bytes = b->metadata_bytes, .work_units = b->work_units});
        if (!normalized) return std::unexpected(normalized.error().ToString());
        return normalized->spec().stages[0].layers.size();
      };
      const auto accepted = normalize(extra);
      ASSERT_TRUE(accepted.has_value()) << accepted.error();
      EXPECT_EQ(*accepted, 2U);
      // A GELU text config is not this architecture's arithmetic.
      for (auto& entry : extra.metadata)
        if (entry.key == "text_config.hidden_act") entry.value = std::string{"gelu"};
      EXPECT_FALSE(normalize(extra).has_value());
      // An unknown training key still refuses (classification stays explicit).
      import::Checkpoint unknown = cp;
      unknown.metadata.push_back({.key = "text_config.not_a_key", .value = std::int64_t{1}});
      std::ranges::sort(unknown.metadata, {}, &import::MetaEntry::key);
      const auto refused = normalize(unknown);
      ASSERT_FALSE(refused.has_value());
      EXPECT_NE(refused.error().find("neither reads nor classifies"), std::string::npos)
          << refused.error();
    }

    // Also verify Maverick GGUF without explicit attention.use_qk_norm sets
    // qk_norm_unweighted=false
    auto gguf_source = plan->canonical();
    gguf_source.container = "gguf";
    const std::vector<SourceValue> gguf_values{
        {.key = "llama4.context_length", .value = std::int64_t{8192}},
        {.key = "llama4.embedding_length", .value = std::int64_t{64}},
        {.key = "llama4.block_count", .value = std::int64_t{2}},
        {.key = "llama4.feed_forward_length", .value = std::int64_t{128}},
        {.key = "llama4.expert_feed_forward_length", .value = std::int64_t{64}},
        {.key = "llama4.expert_count", .value = std::int64_t{128}},
        {.key = "llama4.expert_used_count", .value = std::int64_t{1}},
        {.key = "llama4.interleave_moe_layer_step", .value = std::int64_t{2}},
        {.key = "llama4.attention.head_count", .value = std::int64_t{4}},
        {.key = "llama4.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "llama4.attention.key_length", .value = std::int64_t{16}},
        {.key = "llama4.attention.value_length", .value = std::int64_t{16}},
        {.key = "llama4.attention.layer_norm_rms_epsilon", .value = 1e-5},
    };
    auto gguf_spec = Synthesize(mappings::Llama4Mapping(), gguf_source, gguf_values);
    ASSERT_TRUE(gguf_spec.has_value()) << gguf_spec.error();
    EXPECT_FALSE(std::get<bool>(
        gguf_spec->stages[0].layers[0].components[0].Find("qk_norm_unweighted")->value));
  }

  // 3. G13: DeepSeek2 with three leading dense blocks (leading_dense_block_count = 3)
  // resolves per-layer router_bias on layer 3.
  {
    spec::Source source{.architecture = "deepseek2", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});
    for (int l = 0; l < 4; ++l) {
      const std::string p = std::format("blk.{}.", l);
      add_tensor(source, p + "attn_norm.weight", {64});
      add_tensor(source, p + "attn_q_a.weight", {64, 32});
      add_tensor(source, p + "attn_q_a_norm.weight", {32});
      add_tensor(source, p + "attn_q_b.weight", {32, 128});
      add_tensor(source, p + "attn_kv_a_mqa.weight", {64, 32});
      add_tensor(source, p + "attn_kv_a_norm.weight", {16});
      add_tensor(source, p + "attn_k_b.weight", {16, 16, 4});
      add_tensor(source, p + "attn_v_b.weight", {16, 16, 4});
      add_tensor(source, p + "attn_output.weight", {64, 64});
      add_tensor(source, p + "ffn_norm.weight", {64});
      if (l < 3) {
        add_tensor(source, p + "ffn_gate.weight", {64, 128});
        add_tensor(source, p + "ffn_up.weight", {64, 128});
        add_tensor(source, p + "ffn_down.weight", {128, 64});
      } else {
        add_tensor(source, p + "ffn_gate_inp.weight", {64, 8});
        add_tensor(source, p + "exp_probs_b.bias", {8});
        add_tensor(source, p + "ffn_gate_exps.weight", {64, 64, 8}, true);
        add_tensor(source, p + "ffn_up_exps.weight", {64, 64, 8}, true);
        add_tensor(source, p + "ffn_down_exps.weight", {64, 64, 8}, true);
        add_tensor(source, p + "ffn_gate_shexp.weight", {64, 64});
        add_tensor(source, p + "ffn_up_shexp.weight", {64, 64});
        add_tensor(source, p + "ffn_down_shexp.weight", {64, 64});
      }
    }
    const std::vector<SourceValue> values{
        {.key = "deepseek2.context_length", .value = std::int64_t{4096}},
        {.key = "deepseek2.embedding_length", .value = std::int64_t{64}},
        {.key = "deepseek2.block_count", .value = std::int64_t{4}},
        {.key = "deepseek2.leading_dense_block_count", .value = std::int64_t{3}},
        {.key = "deepseek2.feed_forward_length", .value = std::int64_t{128}},
        {.key = "deepseek2.expert_feed_forward_length", .value = std::int64_t{64}},
        {.key = "deepseek2.expert_count", .value = std::int64_t{8}},
        {.key = "deepseek2.expert_used_count", .value = std::int64_t{2}},
        {.key = "deepseek2.expert_weights_scale", .value = 1.0},
        {.key = "deepseek2.attention.head_count", .value = std::int64_t{4}},
        {.key = "deepseek2.attention.q_lora_rank", .value = std::int64_t{32}},
        {.key = "deepseek2.attention.kv_lora_rank", .value = std::int64_t{16}},
        {.key = "deepseek2.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "deepseek2.rope.dimension_count", .value = std::int64_t{16}},
        {.key = "deepseek2.rope.freq_base", .value = 10000.0},
    };
    auto spec = Synthesize(mappings::DeepSeek2Mapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 4U);
    for (std::size_t l = 0; l < 3; ++l) {
      EXPECT_EQ(spec->stages[0].layers[l].components[1].kind, "ffn.glu");
    }
    const ComponentRef& moe = spec->stages[0].layers[3].components[1];
    EXPECT_EQ(moe.kind, "ffn.moe");
    ASSERT_NE(moe.Find("router_bias"), nullptr);
    EXPECT_TRUE(std::get<bool>(moe.Find("router_bias")->value));
    EXPECT_TRUE(components::ValidateSpec(*spec, source.tensors).has_value());
  }
}

TEST(Spec, MingImageMappingValidatesAndSynthesizes) {
  const ImageMapping* mapping = FindImageMapping("MingImagePipeline");
  ASSERT_NE(mapping, nullptr);
  auto valid = ValidateImageMapping(*mapping);
  ASSERT_TRUE(valid.has_value()) << valid.error();
  ASSERT_EQ(mapping->components.size(), 5U);

  const std::vector<SourceValue> conn_vals{
      {.key = "hidden_act", .value = std::string("silu")},
      {.key = "num_hidden_layers", .value = std::int64_t{28}},
      {.key = "hidden_size", .value = std::int64_t{1536}},
      {.key = "num_attention_heads", .value = std::int64_t{12}},
      {.key = "num_key_value_heads", .value = std::int64_t{2}},
      {.key = "intermediate_size", .value = std::int64_t{8960}},
      {.key = "rms_norm_eps", .value = 1e-6},
      {.key = "rope_theta", .value = 1000000.0},
  };
  const std::vector<SourceValue> mllm_vals{
      {.key = "llm_config.hidden_act", .value = std::string("silu")},
      {.key = "llm_config.first_k_dense_replace", .value = std::int64_t{1}},
      {.key = "llm_config.num_hidden_layers", .value = std::int64_t{20}},
      {.key = "llm_config.hidden_size", .value = std::int64_t{2048}},
      {.key = "llm_config.num_attention_heads", .value = std::int64_t{16}},
      {.key = "llm_config.num_key_value_heads", .value = std::int64_t{4}},
      {.key = "llm_config.head_dim", .value = std::int64_t{128}},
      {.key = "llm_config.intermediate_size", .value = std::int64_t{5120}},
      {.key = "llm_config.vocab_size", .value = std::int64_t{157184}},
      {.key = "llm_config.rms_norm_eps", .value = 1e-6},
      {.key = "llm_config.rope_theta", .value = 600000.0},
      {.key = "llm_config.norm_topk_prob", .value = true},
      {.key = "llm_config.use_expert_bias", .value = true},
      {.key = "llm_config.router_type", .value = std::string("MultiRouter")},
      {.key = "llm_config.rope_scaling.type", .value = std::string("video_rope")},
      {.key = "llm_config.partial_rotary_factor", .value = 0.5},
      {.key = "llm_config.use_qkv_bias", .value = false},
      {.key = "llm_config.use_bias", .value = false},
  };
  const std::vector<SourceValue> mlp_vals{
      {.key = "use_identity_mlp", .value = true},
      {.key = "use_vlm_directvlm_condition", .value = true},
      {.key = "use_learnable_token_condition", .value = true},
      {.key = "text_encoder_norm", .value = false},
      {.key = "connector_norm", .value = false},
      {.key = "diffusion_c_input_dim", .value = std::int64_t{2560}},
      {.key = "diffusion_inner_dim", .value = std::int64_t{3840}},
  };
  const std::vector<SourceValue> flow_vals{
      {.key = "n_layers", .value = std::int64_t{30}},
      {.key = "n_heads", .value = std::int64_t{30}},
      {.key = "dim", .value = std::int64_t{3840}},
      {.key = "in_channels", .value = std::int64_t{16}},
      {.key = "cap_feat_dim", .value = std::int64_t{2560}},
      {.key = "axes_dims", .value = std::vector<std::int64_t>{32, 48, 48}},
      {.key = "rope_theta", .value = 256.0},
      {.key = "norm_eps", .value = 1e-5},
      {.key = "t_scale", .value = 1000.0},
      {.key = "all_patch_size", .value = std::vector<std::int64_t>{2}},
      {.key = "alignment_padding_mode", .value = std::string("zero_masked")},
      {.key = "multi_frame_output", .value = false},
  };
  const std::vector<SourceValue> vae_vals{
      {.key = "z_dim", .value = std::int64_t{16}},
      {.key = "base_dim", .value = std::int64_t{96}},
      {.key = "dim_mult", .value = std::vector<std::int64_t>{1, 2, 4, 4}},
      {.key = "num_res_blocks", .value = std::int64_t{2}},
      {.key = "temperal_downsample", .value = std::vector<std::int64_t>{0, 1, 1}},
      {.key = "input_channels", .value = std::int64_t{4}},
      {.key = "scaling_factor", .value = 8.0064},
  };
  const std::vector<SourceValue> sched_vals{
      {.key = "num_train_timesteps", .value = std::int64_t{1000}},
      {.key = "shift", .value = 6.0},
  };
  const std::array<ImageComponentSource, 5> comps{{
      {.role = "connector", .architecture = "qwen2", .values = conn_vals},
      {.role = "mllm", .architecture = "bailingmm_moe_v2_lite", .values = mllm_vals},
      {.role = "mlp", .architecture = "MingConditionMlp", .values = mlp_vals},
      {.role = "transformer", .architecture = "DiffusionTransformer", .values = flow_vals},
      {.role = "vae", .architecture = "AutoencoderKLQwenImage", .values = vae_vals},
  }};
  const std::array<ImageSource, 1> files{{
      {.name = "scheduler/scheduler_config.json", .values = sched_vals},
  }};
  auto family = SynthesizeImageFamily(*mapping, comps, files);
  ASSERT_TRUE(family.has_value()) << family.error();
  auto profile = ImageProfileOf(*family, *mapping);
  ASSERT_TRUE(profile.has_value()) << profile.error();
  EXPECT_EQ(profile->text.layers, 20U);
  EXPECT_EQ(profile->connector.layers, 28U);
  EXPECT_EQ(profile->mlp.query_tokens, 256U);
  EXPECT_EQ(profile->denoiser.patch_size, 2U);
  EXPECT_EQ(profile->vae.out_channels, 4U);
  EXPECT_FLOAT_EQ(profile->vae.scaling_factor, 8.0064f);
  EXPECT_DOUBLE_EQ(profile->scheduler.base_shift, 6.0);
}

TEST(MappingTest, Qwen4MoeArchitectureAndTrailingNextNGguf) {
  const Mapping& canonical = mappings::Qwen38Mapping();
  const Mapping& mtp = mappings::Qwen38MtpMapping();
  for (const std::string_view arch : {"qwen4_moe", "qwen4_moe_text"}) {
    for (const std::string_view container : {"safetensors", "mlx"}) {
      EXPECT_EQ(FindMapping(arch, container), &canonical) << arch << " " << container;
      const auto resolved = ResolveSourceMapping(canonical, arch, container);
      ASSERT_TRUE(resolved) << arch << " " << container << ": " << resolved.error();
      EXPECT_EQ(resolved->mapping.architecture, "qwen4exp");
      const auto mtp_resolved = ResolveSourceMapping(mtp, arch, container);
      ASSERT_TRUE(mtp_resolved) << arch << " " << container << ": " << mtp_resolved.error();
      EXPECT_EQ(mtp_resolved->mapping.architecture, "qwen4exp-mtp");
    }
  }
  const auto gguf_resolved = ResolveSourceMapping(canonical, "qwen4exp", "gguf");
  ASSERT_TRUE(gguf_resolved) << gguf_resolved.error();
  EXPECT_EQ(gguf_resolved->mapping.trailing_layers_key, "nextn_predict_layers");
}

TEST(SpecTest, TapPointLayerMixedValidationAndRoundTrip) {
  ModelSpec spec = Fixture();
  spec.stages[0].layers[1].components.insert(spec.stages[0].layers[1].components.begin(),
                                             C("hc.mix", {}, {}));
  spec.stages[0].taps.push_back(
      FeatureTap{.name = "mixed", .layer = 1, .point = TapPoint::kLayerMixed});
  Canonicalize(spec);
  EXPECT_TRUE(Validate(spec)) << Validate(spec).error();
  const std::string json = ToJson(spec);
  EXPECT_NE(json.find("\"layer_mixed\""), std::string::npos);
  auto parsed = FromJson(json);
  ASSERT_TRUE(parsed) << parsed.error();
  EXPECT_EQ(*parsed, spec);

  // Layer without hc.mix must be refused.
  ModelSpec no_mix = spec;
  no_mix.stages[0].layers[1].components.erase(no_mix.stages[0].layers[1].components.begin());
  EXPECT_FALSE(Validate(no_mix));

  // Single-stream stage must be refused.
  ModelSpec one_stream = spec;
  one_stream.stages[0].stream.streams = 1;
  one_stream.stages[0].stream.mixing.reset();
  one_stream.stages[0].taps = {
      FeatureTap{.name = "mixed", .layer = 1, .point = TapPoint::kLayerMixed}};
  EXPECT_FALSE(Validate(one_stream));
}

TEST(SpecTest, GraniteMiniCpm5MappingsSynthesizeAndValidate) {
  const auto add_tensor = [](spec::Source& source, std::string name,
                             std::initializer_list<std::uint64_t> dims, bool experts = false) {
    source.tensors.push_back(
        SourceTensor{.name = std::move(name),
                     .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf(dims)),
                     .experts = experts});
  };

  // 1. GraniteMapping (ibm-granite/granite-4.2-8b-GGUF + non-unit uP scales)
  {
    ASSERT_TRUE(ValidateMapping(mappings::GraniteMapping()).has_value());
    EXPECT_EQ(FindMapping("granite", "gguf"), &mappings::GraniteMapping());

    spec::Source source{.architecture = "granite", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "blk.0.attn_norm.weight", {64});
    add_tensor(source, "blk.0.attn_q.weight", {64, 64});
    add_tensor(source, "blk.0.attn_k.weight", {64, 16});
    add_tensor(source, "blk.0.attn_v.weight", {64, 16});
    add_tensor(source, "blk.0.attn_output.weight", {64, 64});
    add_tensor(source, "blk.0.ffn_norm.weight", {64});
    add_tensor(source, "blk.0.ffn_gate.weight", {64, 128});
    add_tensor(source, "blk.0.ffn_up.weight", {64, 128});
    add_tensor(source, "blk.0.ffn_down.weight", {128, 64});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    // Non-unit uP scales verify embedding_scale, residual_scale, attention.scale,
    // and reciprocal logit_scale (logits = logits / logit_scale).
    const std::vector<SourceValue> values{
        {.key = "granite.context_length", .value = std::int64_t{131072}},
        {.key = "granite.embedding_length", .value = std::int64_t{64}},
        {.key = "granite.block_count", .value = std::int64_t{1}},
        {.key = "granite.feed_forward_length", .value = std::int64_t{128}},
        {.key = "granite.attention.head_count", .value = std::int64_t{8}},
        {.key = "granite.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "granite.rope.dimension_count", .value = std::int64_t{8}},
        {.key = "granite.rope.freq_base", .value = 10000000.0},
        {.key = "granite.attention.layer_norm_rms_epsilon", .value = 1e-5},
        {.key = "granite.attention.scale", .value = 0.0078125},
        {.key = "granite.embedding_scale", .value = 12.0},
        {.key = "granite.residual_scale", .value = 0.22},
        {.key = "granite.logit_scale", .value = 16.0},
    };

    const auto spec = Synthesize(mappings::GraniteMapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    const ComponentRef& emb = *spec->stages[0].embedding;
    const ComponentRef& attn = spec->stages[0].layers[0].components[0];
    const ComponentRef& ffn = spec->stages[0].layers[0].components[1];
    const ComponentRef& output = *spec->stages[0].heads.output;

    EXPECT_DOUBLE_EQ(std::get<double>(emb.Find("scale")->value), 12.0);
    EXPECT_DOUBLE_EQ(std::get<double>(attn.Find("scale")->value), 0.0078125);
    EXPECT_DOUBLE_EQ(std::get<double>(attn.Find("residual_scale")->value), 0.22);
    EXPECT_EQ(std::get<std::string>(attn.Find("rotation")->value), "normal");
    EXPECT_DOUBLE_EQ(std::get<double>(ffn.Find("residual_scale")->value), 0.22);
    // granite.cpp: cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_logit_scale).
    EXPECT_DOUBLE_EQ(std::get<double>(output.Find("scale")->value), 1.0 / 16.0);

    const auto layout = components::StageLayout(*spec, 0, 131072, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const components::Bindings bindings{.tensors = source.tensors, .state = &*layout};
    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};
    auto step = components::BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
  }

  // 2. MiniCPM5-2B GGUF (general.architecture = "llama", handled by LlamaMapping)
  {
    spec::Source source{.architecture = "llama", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    add_tensor(source, "blk.0.attn_norm.weight", {64});
    add_tensor(source, "blk.0.attn_q.weight", {64, 64});
    add_tensor(source, "blk.0.attn_k.weight", {64, 8});
    add_tensor(source, "blk.0.attn_v.weight", {64, 8});
    add_tensor(source, "blk.0.attn_output.weight", {64, 64});
    add_tensor(source, "blk.0.ffn_norm.weight", {64});
    add_tensor(source, "blk.0.ffn_gate.weight", {64, 192});
    add_tensor(source, "blk.0.ffn_up.weight", {64, 192});
    add_tensor(source, "blk.0.ffn_down.weight", {192, 64});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    const std::vector<SourceValue> values{
        {.key = "llama.context_length", .value = std::int64_t{131072}},
        {.key = "llama.embedding_length", .value = std::int64_t{64}},
        {.key = "llama.block_count", .value = std::int64_t{1}},
        {.key = "llama.feed_forward_length", .value = std::int64_t{192}},
        {.key = "llama.attention.head_count", .value = std::int64_t{16}},
        {.key = "llama.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "llama.attention.key_length", .value = std::int64_t{4}},
        {.key = "llama.attention.value_length", .value = std::int64_t{4}},
        {.key = "llama.rope.dimension_count", .value = std::int64_t{4}},
        {.key = "llama.rope.freq_base", .value = 5000000.0},
        {.key = "llama.attention.layer_norm_rms_epsilon", .value = 1e-6},
    };

    const auto spec = Synthesize(mappings::LlamaMapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    const ComponentRef& attn = spec->stages[0].layers[0].components[0];
    EXPECT_EQ(std::get<std::string>(attn.Find("rotation")->value), "normal");
    EXPECT_EQ(std::get<std::int64_t>(attn.Find("heads")->value), 16);
    EXPECT_EQ(std::get<std::int64_t>(attn.Find("kv_heads")->value), 2);
  }

  // 3. MiniCpm5MoeMapping (openbmb/MiniCPM5-15B-A2.5B-GGUF)
  {
    ASSERT_TRUE(ValidateMapping(mappings::MiniCpm5MoeMapping()).has_value());
    EXPECT_EQ(FindMapping("minicpm5_moe", "gguf"), &mappings::MiniCpm5MoeMapping());

    spec::Source source{.architecture = "minicpm5_moe", .container = "gguf"};
    add_tensor(source, "token_embd.weight", {64, 256});
    // Layer 0: leading dense block with separate_output_gate (attn_gate)
    add_tensor(source, "blk.0.attn_norm.weight", {64});
    add_tensor(source, "blk.0.attn_q.weight", {64, 128});
    add_tensor(source, "blk.0.attn_k.weight", {64, 8});
    add_tensor(source, "blk.0.attn_v.weight", {64, 8});
    add_tensor(source, "blk.0.attn_gate.weight", {64, 128});
    add_tensor(source, "blk.0.attn_output.weight", {128, 64});
    add_tensor(source, "blk.0.ffn_norm.weight", {64});
    add_tensor(source, "blk.0.ffn_gate.weight", {64, 256});
    add_tensor(source, "blk.0.ffn_up.weight", {64, 256});
    add_tensor(source, "blk.0.ffn_down.weight", {256, 64});
    // Layer 1: MoE block (160 experts, top-16, sigmoid + exp_probs_b.bias + 1 shared expert)
    add_tensor(source, "blk.1.attn_norm.weight", {64});
    add_tensor(source, "blk.1.attn_q.weight", {64, 128});
    add_tensor(source, "blk.1.attn_k.weight", {64, 8});
    add_tensor(source, "blk.1.attn_v.weight", {64, 8});
    add_tensor(source, "blk.1.attn_gate.weight", {64, 128});
    add_tensor(source, "blk.1.attn_output.weight", {128, 64});
    add_tensor(source, "blk.1.ffn_norm.weight", {64});
    add_tensor(source, "blk.1.ffn_gate_inp.weight", {64, 160});
    add_tensor(source, "blk.1.exp_probs_b.bias", {160});
    add_tensor(source, "blk.1.ffn_gate_exps.weight", {64, 32, 160}, true);
    add_tensor(source, "blk.1.ffn_up_exps.weight", {64, 32, 160}, true);
    add_tensor(source, "blk.1.ffn_down_exps.weight", {32, 64, 160}, true);
    add_tensor(source, "blk.1.ffn_gate_shexp.weight", {64, 32});
    add_tensor(source, "blk.1.ffn_up_shexp.weight", {64, 32});
    add_tensor(source, "blk.1.ffn_down_shexp.weight", {32, 64});
    add_tensor(source, "output_norm.weight", {64});
    add_tensor(source, "output.weight", {64, 256});

    const std::vector<SourceValue> values{
        {.key = "minicpm5_moe.context_length", .value = std::int64_t{524288}},
        {.key = "minicpm5_moe.embedding_length", .value = std::int64_t{64}},
        {.key = "minicpm5_moe.block_count", .value = std::int64_t{2}},
        {.key = "minicpm5_moe.leading_dense_block_count", .value = std::int64_t{1}},
        {.key = "minicpm5_moe.feed_forward_length", .value = std::int64_t{256}},
        {.key = "minicpm5_moe.expert_feed_forward_length", .value = std::int64_t{32}},
        {.key = "minicpm5_moe.expert_count", .value = std::int64_t{160}},
        {.key = "minicpm5_moe.expert_used_count", .value = std::int64_t{16}},
        {.key = "minicpm5_moe.expert_shared_count", .value = std::int64_t{1}},
        {.key = "minicpm5_moe.expert_weights_norm", .value = true},
        {.key = "minicpm5_moe.expert_weights_scale", .value = 3.66},
        {.key = "minicpm5_moe.expert_gating_func", .value = std::int64_t{2}},
        {.key = "minicpm5_moe.attention.head_count", .value = std::int64_t{32}},
        {.key = "minicpm5_moe.attention.head_count_kv", .value = std::int64_t{2}},
        {.key = "minicpm5_moe.attention.key_length", .value = std::int64_t{4}},
        {.key = "minicpm5_moe.attention.value_length", .value = std::int64_t{4}},
        {.key = "minicpm5_moe.rope.dimension_count", .value = std::int64_t{4}},
        {.key = "minicpm5_moe.rope.freq_base", .value = 5000000.0},
        {.key = "minicpm5_moe.attention.layer_norm_rms_epsilon", .value = 1e-6},
    };

    const auto spec = Synthesize(mappings::MiniCpm5MoeMapping(), source, values);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    ASSERT_EQ(spec->stages[0].layers.size(), 2U);

    const ComponentRef& attn0 = spec->stages[0].layers[0].components[0];
    const ComponentRef& ffn0 = spec->stages[0].layers[0].components[1];
    EXPECT_EQ(attn0.kind, "attention.dense");
    EXPECT_TRUE(std::get<bool>(attn0.Find("separate_output_gate")->value));
    EXPECT_EQ(std::get<std::string>(attn0.Find("rotation")->value), "neox");
    EXPECT_EQ(ffn0.kind, "ffn.glu");
    EXPECT_EQ(std::get<std::int64_t>(ffn0.Find("hidden")->value), 256);

    const ComponentRef& moe1 = spec->stages[0].layers[1].components[1];
    EXPECT_EQ(moe1.kind, "ffn.moe");
    EXPECT_EQ(std::get<std::int64_t>(moe1.Find("experts")->value), 160);
    EXPECT_EQ(std::get<std::int64_t>(moe1.Find("used")->value), 16);
    EXPECT_EQ(std::get<std::int64_t>(moe1.Find("expert_hidden")->value), 32);
    EXPECT_EQ(std::get<std::int64_t>(moe1.Find("hidden")->value), 32);
    EXPECT_EQ(std::get<std::string>(moe1.Find("router")->value), "sigmoid_topk");
    EXPECT_TRUE(std::get<bool>(moe1.Find("router_bias")->value));
    EXPECT_TRUE(std::get<bool>(moe1.Find("normalize")->value));
    EXPECT_DOUBLE_EQ(std::get<double>(moe1.Find("route_scale")->value), 3.66);

    const auto layout = components::StageLayout(*spec, 0, 524288, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const components::Bindings bindings{.tensors = source.tensors, .state = &*layout};
    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};
    auto step = components::BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
  }
}

TEST(SpecMappingTest, Inkling2MiniGgufBothDialectsSynthesizeValidateAndTapIdentically) {
  constexpr double kEpsF32 = static_cast<double>(1e-6f);
  const auto add_tensor = [](Source& s, std::string name, std::vector<std::uint64_t> dims,
                             format::Encoding enc, format::Layout layout = format::Layout::kDense,
                             bool experts = false) {
    const auto shape = format::ShapeOf(dims);
    ASSERT_TRUE(shape.has_value());
    s.tensors.push_back(SourceTensor{
        .name = std::move(name),
        .format = format::TensorFormat{.encoding = enc, .layout = layout, .shape = *shape},
        .experts = experts});
  };
  const auto populate_common_tensors = [&](Source& s) {
    add_tensor(s, "token_embd.weight", {2304, 201024}, format::Encoding::kBF16);
    add_tensor(s, "token_embd_norm.weight", {2304}, format::Encoding::kF32);
    add_tensor(s, "output_norm.weight", {2304}, format::Encoding::kF32);
    add_tensor(s, "output_res_query.weight", {2304}, format::Encoding::kF32);
    add_tensor(s, "output.weight", {2304, 201024}, format::Encoding::kBF16);
    for (int l = 0; l < 24; ++l) {
      const bool full = (l % 6) == 5;
      const auto n = [&](std::string_view suffix) { return std::format("blk.{}.{}", l, suffix); };
      if (l > 0) {
        add_tensor(s, n("attn_res_query.weight"),
                   full ? std::vector<std::uint64_t>{2304, 3} : std::vector<std::uint64_t>{2304},
                   format::Encoding::kF32);
      }
      add_tensor(s, n("ffn_res_query.weight"), {2304}, format::Encoding::kF32);
      if (full) {
        add_tensor(s, n("attn_q_inp_norm.weight"), {2304}, format::Encoding::kF32);
        add_tensor(s, n("attn_k_inp_norm.weight"), {2304}, format::Encoding::kF32);
        add_tensor(s, n("attn_v_inp_norm.weight"), {2304}, format::Encoding::kF32);
        add_tensor(s, n("attn_k_conv_proj.weight"), {2304, 32}, format::Encoding::kBF16);
        add_tensor(s, n("attn_v_conv_proj.weight"), {2304, 32}, format::Encoding::kBF16);
      } else {
        add_tensor(s, n("attn_norm.weight"), {2304}, format::Encoding::kF32);
      }
      add_tensor(s, n("attn_q.weight"), {2304, 3072}, format::Encoding::kBF16);
      add_tensor(s, n("attn_k.weight"), {2304, 1024}, format::Encoding::kBF16);
      add_tensor(s, n("attn_v.weight"), {2304, 1024}, format::Encoding::kBF16);
      add_tensor(s, n("attn_output.weight"), {3072, 2304}, format::Encoding::kBF16);
      add_tensor(s, n("attn_gate.weight"), {2304, 3072}, format::Encoding::kBF16);
      add_tensor(s, n("attn_q_clip.weight"), {128, 24}, format::Encoding::kF32);
      add_tensor(s, n("attn_k_conv.weight"), {4, 1024}, format::Encoding::kF32);
      add_tensor(s, n("attn_v_conv.weight"), {4, 1024}, format::Encoding::kF32);
      add_tensor(s, n("attn_rel.weight"), {2304, 384}, format::Encoding::kBF16);
      add_tensor(s, n("attn_rel_clip.weight"), {16, 24}, format::Encoding::kF32);
      add_tensor(s, n("attn_rel_bias.weight"), {16, 1024}, format::Encoding::kF32);
      add_tensor(s, n("attn_sink_proj.weight"), {2304, 24}, format::Encoding::kBF16);
      add_tensor(s, n("attn_post_conv.weight"), {4, 2304}, format::Encoding::kF32);
      add_tensor(s, n("ffn_norm.weight"), {2304}, format::Encoding::kF32);
      add_tensor(s, n("ffn_gate_inp.weight"), {2304, 128}, format::Encoding::kF32);
      add_tensor(s, n("exp_probs_b.bias"), {128}, format::Encoding::kF32);
      const bool nvfp4 = l < 20;
      const auto exp_enc = nvfp4 ? format::Encoding::kNvfp4 : format::Encoding::kBF16;
      const auto exp_layout = nvfp4 ? format::Layout::kGgmlNvfp4Blocks : format::Layout::kDense;
      add_tensor(s, n("ffn_gate_up_exps.weight"), {2304, 2304, 128}, exp_enc, exp_layout, true);
      add_tensor(s, n("ffn_down_exps.weight"), {1152, 2304, 128}, exp_enc, exp_layout, true);
      if (nvfp4) {
        add_tensor(s, n("ffn_gate_up_exps.scale"), {128}, format::Encoding::kF32);
        add_tensor(s, n("ffn_down_exps.scale"), {128}, format::Encoding::kF32);
      }
      add_tensor(s, n("ffn_post_conv.weight"), {4, 2304}, format::Encoding::kF32);
    }
  };

  const auto make_common_values = [&](std::string_view prefix, int list_len) {
    const auto k = [&](std::string_view key) { return std::format("{}.{}", prefix, key); };
    std::vector<std::int64_t> heads(static_cast<std::size_t>(list_len), 24);
    std::vector<std::int64_t> kv_heads(static_cast<std::size_t>(list_len), 8);
    std::vector<std::int64_t> swa_pattern;
    swa_pattern.reserve(static_cast<std::size_t>(list_len));
    for (int i = 0; i < list_len; ++i) swa_pattern.push_back((i % 6) != 5 ? 1 : 0);
    return std::vector<SourceValue>{
        {.key = k("block_count"), .value = std::int64_t{list_len}},
        {.key = k("context_length"), .value = std::int64_t{1048576}},
        {.key = k("embedding_length"), .value = std::int64_t{2304}},
        {.key = k("feed_forward_length"), .value = std::int64_t{1152}},
        {.key = k("expert_feed_forward_length"), .value = std::int64_t{1152}},
        {.key = k("attention.head_count"), .value = std::move(heads)},
        {.key = k("attention.head_count_kv"), .value = std::move(kv_heads)},
        {.key = k("attention.layer_norm_rms_epsilon"), .value = kEpsF32},
        {.key = k("expert_count"), .value = std::int64_t{128}},
        {.key = k("expert_used_count"), .value = std::int64_t{8}},
        {.key = k("attention.key_length"), .value = std::int64_t{128}},
        {.key = k("attention.value_length"), .value = std::int64_t{128}},
        {.key = k("attention.key_length_swa"), .value = std::int64_t{128}},
        {.key = k("attention.value_length_swa"), .value = std::int64_t{128}},
        {.key = k("loop.gate_rank"), .value = std::int64_t{64}},
        {.key = k("vocab_size_unpadded"), .value = std::int64_t{200058}},
        {.key = k("rope.dimension_count"), .value = std::int64_t{0}},
        {.key = k("attention.sliding_window"), .value = std::int64_t{1024}},
        {.key = k("attention.sliding_window_pattern"), .value = std::move(swa_pattern)},
        {.key = k("shortconv.l_cache"), .value = std::int64_t{4}},
        {.key = k("expert_weights_scale"), .value = 8.0},
        {.key = k("activation.situ_beta"), .value = 4.0},
        {.key = k("activation.situ_linear_beta"), .value = 25.0},
        {.key = k("attn_res.block_size"), .value = std::int64_t{6}},
        {.key = k("final_logit_softcapping"), .value = 30.0},
        {.key = k("attention.relative_length"), .value = std::int64_t{16}},
        {.key = k("attention.relative_extent"), .value = std::int64_t{1024}},
        {.key = k("attention.qk_clip"), .value = static_cast<double>(22.627416610717773f)},
        {.key = k("attention.relative_clip"), .value = 8.0},
        {.key = k("attention.log_scale_floor"), .value = std::int64_t{8192}},
        {.key = k("attention.log_scale_alpha"), .value = static_cast<double>(0.1f)},
    };
  };

  // 1. @8078d149 (`inkling2_loop`, 24 stored blocks, per-block loop_msg_query).
  Source loop_source{.architecture = "inkling2_loop", .container = "gguf"};
  populate_common_tensors(loop_source);
  for (int l = 6; l < 18; ++l) {
    const auto n = [&](std::string_view suffix) { return std::format("blk.{}.{}", l, suffix); };
    add_tensor(loop_source, n("loop_msg_query.weight"), {2304, 4}, format::Encoding::kF32);
    for (std::string_view g : {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"}) {
      add_tensor(loop_source, n(std::format("{}_down.weight", g)), {4608, 64},
                 format::Encoding::kBF16);
      add_tensor(loop_source, n(std::format("{}_forget.weight", g)), {64, 2304},
                 format::Encoding::kBF16);
      add_tensor(loop_source, n(std::format("{}_gain.weight", g)), {64, 2304},
                 format::Encoding::kBF16);
    }
  }
  auto loop_values = make_common_values("inkling2_loop", 24);
  loop_values.push_back({.key = "inkling2_loop.loop.count", .value = std::int64_t{3}});
  loop_values.push_back({.key = "inkling2_loop.loop.start", .value = std::int64_t{6}});
  loop_values.push_back({.key = "inkling2_loop.loop.end", .value = std::int64_t{18}});
  loop_values.push_back({.key = "inkling2_loop.loop.varying", .value = false});

  const auto loop_resolved =
      ResolveSourceMapping(mappings::InklingMapping(), "inkling2_loop", "gguf");
  ASSERT_TRUE(loop_resolved.has_value()) << loop_resolved.error();
  const auto loop_spec = Synthesize(loop_resolved->mapping, loop_source, loop_values);
  ASSERT_TRUE(loop_spec.has_value()) << loop_spec.error();
  ASSERT_TRUE(components::ValidateSpec(*loop_spec, loop_source.tensors,
                                       components::ValidationPurpose::kImport))
      << components::ValidateSpec(*loop_spec, loop_source.tensors,
                                  components::ValidationPurpose::kImport)
             .error();

  // 2. @ea0c79b2 (`inkling2`, block_count=48 visits over 24 stored blocks).
  Source unrolled_source{.architecture = "inkling2", .container = "gguf"};
  populate_common_tensors(unrolled_source);
  add_tensor(unrolled_source, "loop_res_query.weight", {2304, 24}, format::Encoding::kF32);
  add_tensor(unrolled_source, "loop_kv_res_query.weight", {2304, 24}, format::Encoding::kF32);
  for (int l = 6; l < 18; ++l) {
    const auto n = [&](std::string_view suffix) { return std::format("blk.{}.{}", l, suffix); };
    for (std::string_view g : {"loop_attn", "loop_k", "loop_v", "loop_mlp"}) {
      add_tensor(unrolled_source, n(std::format("{}_down.weight", g)), {4608, 64},
                 format::Encoding::kBF16);
      add_tensor(unrolled_source, n(std::format("{}_forget.weight", g)), {64, 2304},
                 format::Encoding::kBF16);
      add_tensor(unrolled_source, n(std::format("{}_gain.weight", g)), {64, 2304},
                 format::Encoding::kBF16);
    }
  }
  auto unrolled_values = make_common_values("inkling2", 48);
  unrolled_values.push_back({.key = "inkling2.num_loops", .value = std::int64_t{3}});
  unrolled_values.push_back({.key = "inkling2.loop.core_start", .value = std::int64_t{6}});
  unrolled_values.push_back({.key = "inkling2.loop.core_end", .value = std::int64_t{18}});

  const auto unrolled_resolved =
      ResolveSourceMapping(mappings::InklingMapping(), "inkling2", "gguf");
  ASSERT_TRUE(unrolled_resolved.has_value()) << unrolled_resolved.error();
  const auto unrolled_spec =
      Synthesize(unrolled_resolved->mapping, unrolled_source, unrolled_values);
  ASSERT_TRUE(unrolled_spec.has_value()) << unrolled_spec.error();
  ASSERT_TRUE(components::ValidateSpec(*unrolled_spec, unrolled_source.tensors,
                                       components::ValidationPurpose::kImport))
      << components::ValidateSpec(*unrolled_spec, unrolled_source.tensors,
                                  components::ValidationPurpose::kImport)
             .error();

  // Both emit architecture "inkling2_loop" with 48 visits over 24 stored blocks.
  EXPECT_EQ(loop_resolved->mapping.architecture, "inkling2_loop");
  EXPECT_EQ(unrolled_resolved->mapping.architecture, "inkling2_loop");
  ASSERT_EQ(loop_spec->stages[0].layers.size(), 48U);
  ASSERT_EQ(unrolled_spec->stages[0].layers.size(), 48U);

  // Visit 18 is stored layer 6 on pass 1 (has the 4 message gates).
  const auto& loop_v18 = loop_spec->stages[0].layers[18].components;
  const auto& un_v18 = unrolled_spec->stages[0].layers[18].components;
  ASSERT_EQ(loop_v18.size(), un_v18.size());
  for (std::size_t i = 0; i < loop_v18.size(); ++i) {
    EXPECT_EQ(loop_v18[i].kind, un_v18[i].kind);
  }
  // Verify per-layer query_stride=0 offsets [k=1, v=2, q=0, mlp=3] vs stage-level stride=2.
  EXPECT_EQ(std::get<std::int64_t>(loop_v18[1].Find("query_stride")->value), 0);
  EXPECT_EQ(std::get<std::int64_t>(loop_v18[1].Find("query_offset")->value), 1);  // k_gate
  EXPECT_EQ(std::get<std::int64_t>(loop_v18[2].Find("query_offset")->value), 2);  // v_gate
  EXPECT_EQ(std::get<std::int64_t>(loop_v18[3].Find("query_offset")->value), 0);  // q_gate
  EXPECT_EQ(std::get<std::int64_t>(loop_v18[7].Find("query_offset")->value), 3);  // mlp_gate

  EXPECT_EQ(std::get<std::int64_t>(un_v18[1].Find("query_stride")->value), 2);
  EXPECT_EQ(std::get<std::int64_t>(un_v18[1].Find("query_offset")->value), 0);  // k_gate
  EXPECT_EQ(std::get<std::int64_t>(un_v18[2].Find("query_offset")->value), 1);  // v_gate
  EXPECT_EQ(std::get<std::int64_t>(un_v18[3].Find("query_offset")->value), 0);  // q_gate
  EXPECT_EQ(std::get<std::int64_t>(un_v18[7].Find("query_offset")->value), 1);  // mlp_gate

  // Verify DSpark drafter composition resolves target_layers = [5, 23, 41, 48]
  // identically on both looped (@8078d149) and unrolled (@ea0c79b2) targets.
  Source dspark_source{.architecture = "inkling2_dspark", .container = "safetensors"};
  add_tensor(dspark_source, "fuse_weight", {4, 4}, format::Encoding::kBF16);
  add_tensor(dspark_source, "mask_embed", {2304}, format::Encoding::kBF16);
  add_tensor(dspark_source, "norm.weight", {2304}, format::Encoding::kBF16);
  for (int l = 0; l < 3; ++l) {
    const auto n = [&](std::string_view s) { return std::format("layers.{}.{}", l, s); };
    add_tensor(dspark_source, n("dflare_norm.weight"), {2304}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("input_layernorm.weight"), {2304}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("post_attention_layernorm.weight"), {2304},
               format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.q_proj.weight"), {2304, 3072}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.k_proj.weight"), {2304, 1024}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.v_proj.weight"), {2304, 1024}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.o_proj.weight"), {3072, 2304}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.q_norm.weight"), {128}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.k_norm.weight"), {128}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.k_proj_ctx.weight"), {2304, 1024},
               format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.v_proj_ctx.weight"), {2304, 1024},
               format::Encoding::kBF16);
    add_tensor(dspark_source, n("self_attn.k_norm_ctx.weight"), {128}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("mlp.gate_proj.weight"), {2304, 9216}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("mlp.up_proj.weight"), {2304, 9216}, format::Encoding::kBF16);
    add_tensor(dspark_source, n("mlp.down_proj.weight"), {9216, 2304}, format::Encoding::kBF16);
  }
  add_tensor(dspark_source, "markov_head.dflare_norm.weight", {2304}, format::Encoding::kBF16);
  add_tensor(dspark_source, "markov_head.markov_w1.weight", {256, 201024}, format::Encoding::kBF16);
  add_tensor(dspark_source, "markov_head.rnn_proj.weight", {5120, 768}, format::Encoding::kBF16);
  add_tensor(dspark_source, "markov_head.rnn_proj.bias", {768}, format::Encoding::kBF16);
  add_tensor(dspark_source, "markov_head.hidden_out.weight", {256, 2304}, format::Encoding::kBF16);
  add_tensor(dspark_source, "markov_head.hidden_out.bias", {2304}, format::Encoding::kBF16);

  const std::vector<SourceValue> dspark_values{
      {.key = "inkling2_dspark.block_count", .value = std::int64_t{3}},
      {.key = "inkling2_dspark.context_length", .value = std::int64_t{1048576}},
      {.key = "inkling2_dspark.embedding_length", .value = std::int64_t{2304}},
      {.key = "inkling2_dspark.feed_forward_length", .value = std::int64_t{9216}},
      {.key = "inkling2_dspark.attention.layer_norm_rms_epsilon", .value = kEpsF32},
      {.key = "inkling2_dspark.attention.head_count", .value = std::int64_t{24}},
      {.key = "inkling2_dspark.attention.head_count_kv", .value = std::int64_t{8}},
      {.key = "inkling2_dspark.attention.key_length", .value = std::int64_t{128}},
      {.key = "inkling2_dspark.rope.freq_base", .value = 1000000.0},
      {.key = "inkling2_dspark.attention.sliding_window", .value = std::int64_t{1024}},
      {.key = "inkling2_dspark.local_layer_ids", .value = std::vector<std::int64_t>{0, 2}},
      {.key = "inkling2_dspark.dspark.block_size", .value = std::int64_t{8}},
      {.key = "inkling2_dspark.target_layers", .value = std::vector<std::int64_t>{5, 23, 41, 48}},
      {.key = "inkling2_dspark.markov_head_type", .value = std::string("rnn_hidden")},
      {.key = "inkling2_dspark.q_bias", .value = false},
      {.key = "inkling2_dspark.o_bias", .value = false},
  };

  // Remap target embedding/output anchor names to GGUF's token_embd/output for drafter borrow.
  // Check tap resolution directly via ComposeDrafter on a clone of the drafter mapping whose
  // target anchors point at GGUF's token_embd.weight / output.weight.
  const Mapping& base_dspark = mappings::Inkling2DsparkMapping();
  Mapping gguf_dspark = base_dspark;
  std::vector<TensorRule> dspark_tensors(base_dspark.tensors.begin(), base_dspark.tensors.end());
  for (auto& r : dspark_tensors) {
    if (r.target && r.pattern == "embed.weight") r.pattern = "token_embd.weight";
    if (r.target && r.pattern == "embed_norm.weight") r.pattern = "token_embd_norm.weight";
    if (r.target && r.pattern == "unembed.weight") r.pattern = "output.weight";
  }
  gguf_dspark.tensors = dspark_tensors;

  const auto composed_loop =
      ComposeDrafter(*loop_spec, loop_resolved->mapping, gguf_dspark, dspark_source, dspark_values);
  ASSERT_TRUE(composed_loop.has_value()) << composed_loop.error();
  const auto composed_unrolled = ComposeDrafter(*unrolled_spec, unrolled_resolved->mapping,
                                                gguf_dspark, dspark_source, dspark_values);
  ASSERT_TRUE(composed_unrolled.has_value()) << composed_unrolled.error();

  EXPECT_EQ(composed_loop->stages[0].taps, composed_unrolled->stages[0].taps);
  ASSERT_EQ(composed_loop->stages[0].taps.size(), 4U);
  EXPECT_EQ(composed_loop->stages[0].taps[0].layer, 4U);
  EXPECT_EQ(composed_loop->stages[0].taps[0].point, TapPoint::kLayerOut);
  EXPECT_EQ(composed_loop->stages[0].taps[1].layer, 22U);
  EXPECT_EQ(composed_loop->stages[0].taps[1].point, TapPoint::kLayerOut);
  EXPECT_EQ(composed_loop->stages[0].taps[2].layer, 40U);
  EXPECT_EQ(composed_loop->stages[0].taps[2].point, TapPoint::kLayerOut);
  EXPECT_EQ(composed_loop->stages[0].taps[3].layer, 0U);
  EXPECT_EQ(composed_loop->stages[0].taps[3].point, TapPoint::kPostFinalNorm);

  // Adversarial count_is_visits edge cases on the inkling2 unrolled dialect:
  // wrong-typed layer_flags_key (must refuse cleanly, never dereference null),
  // num_loops == 0, block_count < loop_end, and block_count - extra < loop_end.
  {
    auto bad_flags = unrolled_values;
    for (auto& v : bad_flags) {
      if (v.key == "inkling2.attention.sliding_window_pattern") v.value = std::int64_t{1};
    }
    EXPECT_FALSE(Synthesize(unrolled_resolved->mapping, unrolled_source, bad_flags).has_value());
  }
  for (const auto& [key, bad_val] : std::array<std::pair<std::string_view, std::int64_t>, 3>{{
           {"inkling2.num_loops", 0},
           {"inkling2.block_count", 12},
           {"inkling2.block_count", 30},
       }}) {
    auto bad = unrolled_values;
    for (auto& v : bad) {
      if (v.key == key) v.value = bad_val;
    }
    EXPECT_FALSE(Synthesize(unrolled_resolved->mapping, unrolled_source, bad).has_value())
        << key << "=" << bad_val;
  }
}

TEST(MappingTest, Mistral4EagleMappingValidatesAndComposesOntoMistral4) {
  ASSERT_TRUE(ValidateMapping(mappings::Mistral4EagleMapping()).has_value());
  EXPECT_EQ(FindMapping("mistral4_eagle", "safetensors"), &mappings::Mistral4EagleMapping());

  const auto f32 = [](std::initializer_list<std::uint64_t> ne) {
    return ir::Dense(format::Encoding::kF32, *format::ShapeOf(ne));
  };

  // Minimal 2-layer mistral4 target stage.
  ModelSpec target;
  Stage& ts = target.stages.emplace_back();
  ts.name = "target";
  ts.context = 1048576;
  ts.stream.width = 4096;
  ts.embedding = ComponentRef{.kind = "embedding.token",
                              .version = 1,
                              .weights = {{.role = "table", .tensor = "token_embd.weight"}}};
  ts.layers.resize(2);
  ts.heads.final_norm =
      ComponentRef{.kind = "norm.rms",
                   .version = 1,
                   .weights = {{.role = "weight", .tensor = "output_norm.weight"}}};
  ts.heads.output = ComponentRef{.kind = "head.linear",
                                 .version = 1,
                                 .weights = {{.role = "weight", .tensor = "output.weight"}}};

  Source drafter;
  drafter.architecture = "mistral4_eagle";
  drafter.container = "safetensors";
  drafter.tensors = {
      {"eagle_linear.weight", f32({8192, 4096})},
      {"blk.0.attn_norm.weight", f32({4096})},
      {"blk.0.attn_q_a.weight", f32({4096, 1024})},
      {"blk.0.attn_q_a_norm.weight", f32({1024})},
      {"blk.0.attn_q_b.weight", f32({1024, 4096})},
      {"blk.0.attn_kv_a_mqa.weight", f32({4096, 320})},
      {"blk.0.attn_kv_a_norm.weight", f32({256})},
      {"blk.0.attn_kv_b.weight", f32({256, 6144})},
      {"blk.0.attn_output.weight", f32({4096, 4096})},
      {"blk.0.ffn_norm.weight", f32({4096})},
      {"blk.0.ffn_gate.weight", f32({4096, 12288})},
      {"blk.0.ffn_up.weight", f32({4096, 12288})},
      {"blk.0.ffn_down.weight", f32({12288, 4096})},
      {"blk.1.attn_norm.weight", f32({4096})},
      {"blk.1.attn_q_a.weight", f32({4096, 1024})},
      {"blk.1.attn_q_a_norm.weight", f32({1024})},
      {"blk.1.attn_q_b.weight", f32({1024, 4096})},
      {"blk.1.attn_kv_a_mqa.weight", f32({4096, 320})},
      {"blk.1.attn_kv_a_norm.weight", f32({256})},
      {"blk.1.attn_kv_b.weight", f32({256, 6144})},
      {"blk.1.attn_output.weight", f32({4096, 4096})},
      {"blk.1.ffn_norm.weight", f32({4096})},
      {"blk.1.ffn_gate.weight", f32({4096, 12288})},
      {"blk.1.ffn_up.weight", f32({4096, 12288})},
      {"blk.1.ffn_down.weight", f32({12288, 4096})},
      {"output_norm.weight", f32({4096})},
  };
  const std::vector<SourceValue> values = {
      {"block_count", std::int64_t{2}},
      {"context_length", std::int64_t{1048576}},
      {"embedding_length", std::int64_t{4096}},
      {"feed_forward_length", std::int64_t{12288}},
      {"attention.head_count", std::int64_t{32}},
      {"attention.layer_norm_rms_epsilon", 1e-6},
      {"attention.q_lora_rank", std::int64_t{1024}},
      {"attention.kv_lora_rank", std::int64_t{256}},
      {"attention.qk_nope_length", std::int64_t{64}},
      {"rope.dimension_count", std::int64_t{64}},
      {"attention.value_length_mla", std::int64_t{128}},
      {"rope.freq_base", 10000.0},
      {"rope.scaling.factor", 128.0},
      {"rope.scaling.original_context_length", std::int64_t{8192}},
      {"rope.scaling.yarn_beta_fast", 32.0},
      {"rope.scaling.yarn_beta_slow", 1.0},
      {"attention.temperature_scale", 0.1},
      {"attention.temperature_length", std::int64_t{8192}},
      {"tie_word_embeddings", false},
      {"yarn.apply_scale", false},
  };

  auto composed = ComposeDrafter(target, mappings::Mistral4Mapping(),
                                 mappings::Mistral4EagleMapping(), drafter, values);
  ASSERT_TRUE(composed.has_value()) << composed.error();
  ASSERT_EQ(composed->stages.size(), 2U);
  const Stage& ds = composed->stages[1];
  EXPECT_EQ(ds.name, "mistral4_eagle");
  EXPECT_TRUE(ds.drafting.has_value() && std::holds_alternative<MtpDraft>(*ds.drafting));
  ASSERT_TRUE(ds.embedding.has_value());
  EXPECT_EQ(ds.embedding->kind, "embedding.eagle3");
  EXPECT_TRUE(std::get<bool>(ds.embedding->Find("fuse_linear")->value));
  EXPECT_EQ(std::get<std::int64_t>(ds.embedding->Find("taps")->value), 1);
  ASSERT_EQ(ds.layers.size(), 2U);
  const ComponentRef& mla0 = ds.layers[0].components[0];
  EXPECT_EQ(mla0.kind, "attention.mla");
  EXPECT_TRUE(std::get<bool>(mla0.Find("plain_softmax")->value));
  EXPECT_DOUBLE_EQ(std::get<double>(mla0.Find("attn_temp_scale")->value), 0.1);
  EXPECT_EQ(std::get<std::int64_t>(mla0.Find("attn_temp_length")->value), 8192);
  ASSERT_TRUE(ds.heads.final_norm.has_value());
  EXPECT_TRUE(std::get<bool>(ds.heads.final_norm->Find("features")->value));
  EXPECT_FALSE(std::get<bool>(ds.heads.final_norm->Find("pre_norm_features")->value));
  // Target tap must be TapPoint::kPostFinalNorm.
  ASSERT_EQ(composed->stages[0].taps.size(), 1U);
  EXPECT_EQ(composed->stages[0].taps[0].name, "features_0");
  EXPECT_EQ(composed->stages[0].taps[0].point, TapPoint::kPostFinalNorm);
}

TEST(MappingTest, LiLiCorrNativeAndGgufMappingsValidateAndResolveIdenticalTargetTaps) {
  ASSERT_TRUE(ValidateMapping(mappings::LiLiCorrHfMapping()).has_value());
  ASSERT_TRUE(ValidateMapping(mappings::LiLiCorrGgufMapping()).has_value());
  EXPECT_EQ(FindMapping("lilicorr", "safetensors"), &mappings::LiLiCorrHfMapping());
  EXPECT_EQ(FindMapping("lilicorr", "gguf"), &mappings::LiLiCorrGgufMapping());

  const auto f32 = [](std::initializer_list<std::uint64_t> ne) {
    return ir::Dense(format::Encoding::kF32, *format::ShapeOf(ne));
  };

  // 88-layer nemotron_h target stage (matching Nemotron-3.5-Bolt-74B-A9B).
  auto make_target = [] {
    ModelSpec target;
    Stage& ts = target.stages.emplace_back();
    ts.name = "target";
    ts.context = 262144;
    ts.stream.width = 4096;
    ts.embedding = ComponentRef{.kind = "embedding.token",
                                .version = 1,
                                .weights = {{.role = "table", .tensor = "token_embd.weight"}}};
    ts.layers.resize(88);
    ts.heads.final_norm =
        ComponentRef{.kind = "norm.rms",
                     .version = 1,
                     .weights = {{.role = "weight", .tensor = "output_norm.weight"}}};
    ts.heads.output = ComponentRef{.kind = "head.linear",
                                   .version = 1,
                                   .weights = {{.role = "weight", .tensor = "output.weight"}}};
    return target;
  };

  auto add_common_tensors = [&](Source& m, bool pre_attn_bias) {
    m.tensors = {
        {"fc.weight", f32({24576, 4096})},
        {"enc.output_norm.weight", f32({4096})},
        {"output_norm.weight", f32({4096})},
        {"lilicorr.token_proj.weight", f32({4096, 1024})},
        {"lilicorr.token_proj.bias", f32({1024})},
        {"lilicorr.pass_hidden_proj.weight", f32({4096, 1024})},
        {"lilicorr.pass_hidden_proj.bias", f32({1024})},
        {"lilicorr.feature_norm.weight", f32({5})},
        {"lilicorr.feature_norm.bias", f32({5})},
        {"lilicorr.feature_mlp.up_proj.weight", f32({5, 1024})},
        {"lilicorr.feature_mlp.up_proj.bias", f32({1024})},
        {"lilicorr.feature_mlp.down_proj.weight", f32({1024, 1024})},
        {"lilicorr.feature_mlp.down_proj.bias", f32({1024})},
        {"lilicorr.slot_embedding.weight", f32({1024, 7})},
        {"lilicorr.rank_embedding.weight", f32({1024, 8})},
        {"lilicorr.context_proj.weight", f32({4096, 1024})},
        {"lilicorr.context_proj.bias", f32({1024})},
        {"lilicorr.output_norm.weight", f32({1024})},
        {"lilicorr.anchor_norm.weight", f32({1024})},
        {"lilicorr.factor_input_proj.weight", f32({3072, 1024})},
        {"lilicorr.factor_input_proj.bias", f32({1024})},
        {"lilicorr.out_head.weight", f32({1024, 1024})},
        {"lilicorr.out_head.bias", f32({1024})},
        {"lilicorr.in_head.weight", f32({1024, 1024})},
        {"lilicorr.in_head.bias", f32({1024})},
        {"lilicorr.anchor_out_head.weight", f32({1024, 1024})},
        {"lilicorr.anchor_out_head.bias", f32({1024})},
    };
    if (pre_attn_bias) {
      m.tensors.push_back({"lilicorr.attention_bias.bias", f32({56, 56, 8})});
    } else {
      m.tensors.push_back({"lilicorr.relative_slot_bias", f32({15, 8})});
      m.tensors.push_back({"lilicorr.same_slot_bias", f32({8})});
    }
    for (int l = 0; l < 2; ++l) {
      const std::string p = std::format("lilicorr.layers.{}", l);
      m.tensors.push_back({p + ".attn_norm.weight", f32({1024})});
      m.tensors.push_back({p + ".attn.in_proj.weight", f32({1024, 3072})});
      m.tensors.push_back({p + ".attn.in_proj.bias", f32({3072})});
      m.tensors.push_back({p + ".attn.out_proj.weight", f32({1024, 1024})});
      m.tensors.push_back({p + ".attn.out_proj.bias", f32({1024})});
      m.tensors.push_back({p + ".mlp_norm.weight", f32({1024})});
      m.tensors.push_back({p + ".mlp.up_proj.weight", f32({1024, 2048})});
      m.tensors.push_back({p + ".mlp.up_proj.bias", f32({2048})});
      m.tensors.push_back({p + ".mlp.down_proj.weight", f32({2048, 1024})});
      m.tensors.push_back({p + ".mlp.down_proj.bias", f32({1024})});
    }
    for (int i = 0; i < 5; ++i) {
      const std::string b = std::format("blk.{}", i);
      m.tensors.push_back({b + ".attn_norm.weight", f32({4096})});
      m.tensors.push_back({b + ".attn_q.weight", f32({4096, 4096})});
      m.tensors.push_back({b + ".attn_k.weight", f32({4096, 256})});
      m.tensors.push_back({b + ".attn_v.weight", f32({4096, 256})});
      m.tensors.push_back({b + ".attn_output.weight", f32({4096, 4096})});
      m.tensors.push_back({b + ".attn_q_norm.weight", f32({128})});
      m.tensors.push_back({b + ".attn_k_norm.weight", f32({128})});
      m.tensors.push_back({b + ".attn_sinks.weight", f32({32})});
      m.tensors.push_back({b + ".attn_conv_base", f32({4096, 2, 2})});
      m.tensors.push_back({b + ".attn_conv_proj.weight", f32({4096, 1024})});
      m.tensors.push_back({b + ".ffn_norm.weight", f32({4096})});
      m.tensors.push_back({b + ".ffn_gate.weight", f32({4096, 12288})});
      m.tensors.push_back({b + ".ffn_up.weight", f32({4096, 12288})});
      m.tensors.push_back({b + ".ffn_down.weight", f32({12288, 4096})});
      m.tensors.push_back({b + ".ffn_conv_base", f32({4096, 2, 2})});
      m.tensors.push_back({b + ".ffn_conv_proj.weight", f32({4096, 1024})});
    }
  };

  // Native (post-layer target_layer_ids = [1, 18, 35, 51, 68, 85]).
  Source hf_src;
  hf_src.architecture = "qwen3";
  hf_src.container = "safetensors";
  add_common_tensors(hf_src, /*pre_attn_bias=*/false);
  const std::vector<SourceValue> hf_vals = {
      {"block_count", std::int64_t{5}},
      {"context_length", std::int64_t{262144}},
      {"embedding_length", std::int64_t{4096}},
      {"feed_forward_length", std::int64_t{12288}},
      {"attention.head_count", std::int64_t{32}},
      {"attention.head_count_kv", std::int64_t{2}},
      {"attention.key_length", std::int64_t{128}},
      {"attention.layer_norm_rms_epsilon", 1e-6},
      {"rope.freq_base", 10000.0},
      {"attention.sliding_window", std::int64_t{1024}},
      {"attention.causal", false},
      {"attention_sink_bias", true},
      {"use_sliding_window", true},
      {"use_swa", true},
      {"tie_word_embeddings", false},
      {"attention_bias", false},
      {"hidden_act", std::string("silu")},
      {"layer_types", std::vector<std::int64_t>{1, 1, 1, 1, 1}},
      {"dflash.block_size", std::int64_t{8}},
      {"tokenizer.ggml.mask_token_id", std::int64_t{990}},
      {"conv_kernel_size", std::int64_t{2}},
      {"conv_group_size", std::int64_t{16}},
      {"target_layers", std::vector<std::int64_t>{1, 18, 35, 51, 68, 85}},
      {"lilicorr.projector_type", std::string("lilicorr")},
      {"lilicorr.enabled", true},
      {"lilicorr_candidate_topk", std::int64_t{8}},
      {"lilicorr_hidden_size", std::int64_t{1024}},
      {"lilicorr_num_layers", std::int64_t{2}},
      {"lilicorr_num_heads", std::int64_t{8}},
      {"lilicorr_factor_dim", std::int64_t{1024}},
      {"lilicorr_vector_eps", 1e-4},
      {"lilicorr_logit_scale", 8.0},
  };
  auto hf_spec = ComposeDrafter(make_target(), mappings::NemotronHMapping(),
                                mappings::LiLiCorrHfMapping(), hf_src, hf_vals);
  ASSERT_TRUE(hf_spec.has_value()) << hf_spec.error();

  // GGUF (entering dflash.target_layers = [2, 19, 36, 52, 69, 86]).
  Source gguf_src;
  gguf_src.architecture = "dflash";
  gguf_src.container = "gguf";
  add_common_tensors(gguf_src, /*pre_attn_bias=*/true);
  const std::vector<SourceValue> gguf_vals = {
      {"dflash.block_count", std::int64_t{5}},
      {"dflash.context_length", std::int64_t{262144}},
      {"dflash.embedding_length", std::int64_t{4096}},
      {"dflash.feed_forward_length", std::int64_t{12288}},
      {"dflash.attention.head_count", std::int64_t{32}},
      {"dflash.attention.head_count_kv", std::int64_t{2}},
      {"dflash.attention.key_length", std::int64_t{128}},
      {"dflash.attention.value_length", std::int64_t{128}},
      {"dflash.attention.layer_norm_rms_epsilon", 1e-6},
      {"dflash.rope.freq_base", 10000.0},
      {"dflash.attention.sliding_window", std::int64_t{1024}},
      {"dflash.attention.sliding_window_pattern", std::vector<std::int64_t>{1, 1, 1, 1, 1}},
      {"dflash.attention.causal", false},
      {"dflash.block_size", std::int64_t{8}},
      {"tokenizer.ggml.mask_token_id", std::int64_t{990}},
      {"dflash.conv_kernel_size", std::int64_t{2}},
      {"dflash.conv_group_size", std::int64_t{16}},
      {"dflash.selector_rank", std::int64_t{0}},
      {"dflash.selector_top_k", std::int64_t{0}},
      {"dflash.target_layers", std::vector<std::int64_t>{2, 19, 36, 52, 69, 86}},
      {"lilicorr_candidate_topk", std::int64_t{8}},
      {"lilicorr_hidden_size", std::int64_t{1024}},
      {"lilicorr_num_layers", std::int64_t{2}},
      {"lilicorr_num_heads", std::int64_t{8}},
      {"lilicorr_factor_dim", std::int64_t{1024}},
      {"lilicorr_vector_eps", 1e-4},
      {"lilicorr_logit_scale", 8.0},
  };
  auto gguf_spec = ComposeDrafter(make_target(), mappings::NemotronHMapping(),
                                  mappings::LiLiCorrGgufMapping(), gguf_src, gguf_vals);
  ASSERT_TRUE(gguf_spec.has_value()) << gguf_spec.error();

  // Both native and GGUF must resolve to the EXACT same 6 target layer tap indices.
  const std::array<std::uint32_t, 6> kExpectedTaps = {1, 18, 35, 51, 68, 85};
  ASSERT_EQ(hf_spec->stages[0].taps.size(), 6U);
  ASSERT_EQ(gguf_spec->stages[0].taps.size(), 6U);
  for (std::size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(hf_spec->stages[0].taps[i].layer, kExpectedTaps[i]);
    EXPECT_EQ(gguf_spec->stages[0].taps[i].layer, kExpectedTaps[i]);
    EXPECT_EQ(hf_spec->stages[0].taps[i].point, TapPoint::kLayerOut);
    EXPECT_EQ(gguf_spec->stages[0].taps[i].point, TapPoint::kLayerOut);
  }
  EXPECT_FALSE(std::get<bool>(hf_spec->stages[1].heads.output->Find("lilicorr_attn_bias")->value));
  EXPECT_TRUE(std::get<bool>(gguf_spec->stages[1].heads.output->Find("lilicorr_attn_bias")->value));
  EXPECT_TRUE(std::get<bool>(hf_spec->stages[1].layers[0].components[0].Find("sinks")->value));
  EXPECT_TRUE(std::get<bool>(gguf_spec->stages[1].layers[0].components[0].Find("sinks")->value));
}

TEST(SpecTest, Glm5NextExl3MappingProducesValidSpec) {
  ASSERT_TRUE(ValidateMapping(mappings::Glm5NextMapping()).has_value());
  constexpr std::uint64_t kWidth = 256;
  constexpr std::uint64_t kVocab = 512;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kHcMixes = (2 + kHc) * kHc;
  constexpr std::uint64_t kKdaHeads = 4;
  constexpr std::uint64_t kKdaDim = 32;
  constexpr std::uint64_t kKdaHd = kKdaHeads * kKdaDim;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kMlaHeads = 4;
  constexpr std::uint64_t kQLora = 128;
  constexpr std::uint64_t kKvLora = 128;
  constexpr std::uint64_t kQkNope = 32;
  constexpr std::uint64_t kVDim = 32;
  constexpr std::uint64_t kIdxHeads = 4;
  constexpr std::uint64_t kIdxDim = 32;
  constexpr std::uint64_t kIdxKpool = 4;
  constexpr std::uint64_t kDenseHidden = 512;
  constexpr std::uint64_t kMoeHidden = 128;
  constexpr std::uint64_t kExperts = 4;

  import::Checkpoint ckpt;
  ckpt.container = "exl3";
  ckpt.architecture = "glm5_next";
  ckpt.quantization = "exl3";
  ckpt.files.push_back(import::SourceFile{.name = "model.safetensors", .bytes = 1ULL << 40});
  ckpt.metadata = {
      {"model_type", std::string("glm5_next")},
      {"tie_word_embeddings", false},
      {"image_token_id", std::int64_t{154854}},
      {"vision_config.hidden_size", std::int64_t{1024}},
      {"text_config.model_type", std::string("glm5_next_text")},
      {"text_config.dtype", std::string("bfloat16")},
      {"text_config.num_hidden_layers", std::int64_t{2}},
      {"text_config.hidden_size", static_cast<std::int64_t>(kWidth)},
      {"text_config.vocab_size", static_cast<std::int64_t>(kVocab)},
      {"text_config.max_position_embeddings", std::int64_t{1048576}},
      {"text_config.rms_norm_eps", 1e-5},
      {"text_config.first_k_dense_replace", std::int64_t{1}},
      {"text_config.intermediate_size", static_cast<std::int64_t>(kDenseHidden)},
      {"text_config.hidden_act", std::string("silu")},
      {"text_config.attention_bias", false},
      {"text_config.tie_word_embeddings", false},
      {"text_config.mhc", true},
      {"text_config.hc_mult", static_cast<std::int64_t>(kHc)},
      {"text_config.hc_eps", 1e-6},
      {"text_config.hc_sinkhorn_iters", std::int64_t{20}},
      {"text_config.layer_types",
       std::vector<std::string>{"linear_attention", "deepseek_sparse_attention"}},
      {"text_config.mlp_layer_types", std::vector<std::string>{"dense", "sparse"}},
      {"text_config.linear_attn_config.num_heads", static_cast<std::int64_t>(kKdaHeads)},
      {"text_config.linear_attn_config.head_dim", static_cast<std::int64_t>(kKdaDim)},
      {"text_config.linear_attn_config.short_conv_kernel_size", static_cast<std::int64_t>(kConv)},
      {"text_config.linear_attn_config.gate_lower_bound", -5.0},
      {"text_config.num_attention_heads", static_cast<std::int64_t>(kMlaHeads)},
      {"text_config.num_key_value_heads", static_cast<std::int64_t>(kMlaHeads)},
      {"text_config.q_lora_rank", static_cast<std::int64_t>(kQLora)},
      {"text_config.kv_lora_rank", static_cast<std::int64_t>(kKvLora)},
      {"text_config.qk_nope_head_dim", static_cast<std::int64_t>(kQkNope)},
      {"text_config.qk_rope_head_dim", std::int64_t{0}},
      {"text_config.qk_head_dim", static_cast<std::int64_t>(kQkNope)},
      {"text_config.v_head_dim", static_cast<std::int64_t>(kVDim)},
      {"text_config.mla_use_nope", true},
      {"text_config.index_n_heads", static_cast<std::int64_t>(kIdxHeads)},
      {"text_config.index_head_dim", static_cast<std::int64_t>(kIdxDim)},
      {"text_config.index_topk", std::int64_t{2048}},
      {"text_config.index_kpool", static_cast<std::int64_t>(kIdxKpool)},
      {"text_config.index_kpool_compress", true},
      {"text_config.index_kpool_always_select_tail", true},
      {"text_config.n_routed_experts", static_cast<std::int64_t>(kExperts)},
      {"text_config.n_shared_experts", std::int64_t{1}},
      {"text_config.num_experts_per_tok", std::int64_t{2}},
      {"text_config.moe_intermediate_size", static_cast<std::int64_t>(kMoeHidden)},
      {"text_config.norm_topk_prob", true},
      {"text_config.routed_scaling_factor", 2.5},
      {"text_config.scoring_func", std::string("sigmoid")},
      {"text_config.topk_method", std::string("noaux_tc")},
      {"text_config.moe_router_dtype", std::string("float32")},
      {"text_config.n_group", std::int64_t{1}},
      {"text_config.topk_group", std::int64_t{1}},
      {"text_config.swiglu_limit", 10.0},
      {"text_config.num_nextn_predict_layers", std::int64_t{0}},
  };

  std::uint64_t next_offset = 0;
  auto add_dense = [&](std::string name, format::Encoding enc, std::vector<std::uint64_t> ne) {
    format::Shape sh{};
    sh.rank = static_cast<std::uint8_t>(ne.size());
    for (std::size_t i = 0; i < ne.size(); ++i) sh.ne[i] = ne[i];
    format::TensorFormat f{.encoding = enc, .shape = sh};
    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    std::string_view dt = "F32";
    if (enc == format::Encoding::kBF16) dt = "BF16";
    if (enc == format::Encoding::kF16) dt = "F16";
    std::vector<std::uint64_t> dims(ne.rbegin(), ne.rend());
    const std::uint64_t off = next_offset;
    next_offset += (*parts)[0].bytes;
    ckpt.tensors.push_back(import::Tensor{
        .name = std::move(name),
        .format = f,
        .part = format::PartRole::kData,
        .extent = {.file = 0, .offset = off, .bytes = (*parts)[0].bytes},
        .dtype = dt,
        .dims = std::move(dims),
    });
  };
  auto add_exl3 = [&](std::string prefix, std::uint64_t k, std::uint64_t n, std::uint8_t k_bits,
                      bool half_bit) {
    format::TensorFormat f{
        .encoding = format::Encoding::kExl3Trellis,
        .params = {.k_bits = k_bits, .codebook = format::Codebook::kMul1, .half_bit = half_bit},
        .layout = format::Layout::kExl3Tiles,
        .shape = {.ne = {k, n, 1, 1}, .rank = 2}};
    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    auto push = [&](std::string suffix, std::string_view dt, std::vector<std::uint64_t> dims,
                    format::PartRole role) {
      const auto p = parts->Find(role);
      ASSERT_TRUE(p.has_value());
      const std::uint64_t off = next_offset;
      next_offset += p->bytes;
      ckpt.tensors.push_back(import::Tensor{
          .name = prefix + suffix,
          .format = f,
          .part = role,
          .extent = {.file = 0, .offset = off, .bytes = p->bytes},
          .dtype = dt,
          .dims = std::move(dims),
      });
    };
    const std::uint64_t last = (std::uint64_t{k_bits} * 16U) + (half_bit ? 8U : 0U);
    push(".trellis", "I16", {k / 16U, n / 16U, last}, format::PartRole::kCodes);
    push(".suh", "F16", {k}, format::PartRole::kInputSigns);
    push(".svh", "F16", {n}, format::PartRole::kOutputSigns);
    push(".mul1", "I32", {}, format::PartRole::kCodebookMarker);
  };

  // Ignored vision tensor (filtered by ignored_tensor_prefixes)
  add_dense("model.visual.blocks.0.norm1.weight", format::Encoding::kBF16, {1024});

  // Embedding + final norm + 6bpw lm_head
  add_dense("model.language_model.embed_tokens.weight", format::Encoding::kBF16, {kWidth, kVocab});
  add_dense("model.language_model.norm.weight", format::Encoding::kBF16, {kWidth});
  add_exl3("lm_head", kWidth, kVocab, 6, false);

  for (int layer = 0; layer < 2; ++layer) {
    const std::string p = "model.language_model.layers." + std::to_string(layer) + ".";
    add_dense(p + "hc_attn_fn", format::Encoding::kF32, {kWidth * kHc, kHcMixes});
    add_dense(p + "hc_attn_base", format::Encoding::kF32, {kHcMixes});
    add_dense(p + "hc_attn_scale", format::Encoding::kF32, {3});
    add_dense(p + "input_layernorm.weight", format::Encoding::kBF16, {kWidth});
    add_dense(p + "hc_ffn_fn", format::Encoding::kF32, {kWidth * kHc, kHcMixes});
    add_dense(p + "hc_ffn_base", format::Encoding::kF32, {kHcMixes});
    add_dense(p + "hc_ffn_scale", format::Encoding::kF32, {3});
    add_dense(p + "post_attention_layernorm.weight", format::Encoding::kBF16, {kWidth});

    if (layer == 0) {
      // KDA + Dense MLP (5bpw)
      add_exl3(p + "self_attn.qkv_proj", kWidth, 3 * kKdaHd, 5, false);
      add_dense(p + "self_attn.conv1d.weight", format::Encoding::kBF16, {kConv, 1, 3 * kKdaHd});
      add_dense(p + "self_attn.f_a_proj.weight", format::Encoding::kF16, {kWidth, kKdaDim});
      add_dense(p + "self_attn.f_b_proj.weight", format::Encoding::kF16, {kKdaDim, kKdaHd});
      add_dense(p + "self_attn.dt_bias", format::Encoding::kF32, {kKdaHd});
      add_dense(p + "self_attn.A_log", format::Encoding::kF32, {kKdaHeads});
      add_dense(p + "self_attn.b_proj.weight", format::Encoding::kF16, {kWidth, kKdaHeads});
      add_dense(p + "self_attn.g_a_proj.weight", format::Encoding::kF16, {kWidth, kKdaDim});
      add_dense(p + "self_attn.g_b_proj.weight", format::Encoding::kF16, {kKdaDim, kKdaHd});
      add_dense(p + "self_attn.o_norm.weight", format::Encoding::kBF16, {kKdaDim});
      add_exl3(p + "self_attn.o_proj", kKdaHd, kWidth, 5, false);

      add_exl3(p + "mlp.gate_proj", kWidth, kDenseHidden, 5, false);
      add_exl3(p + "mlp.up_proj", kWidth, kDenseHidden, 5, false);
      add_exl3(p + "mlp.down_proj", kDenseHidden, kWidth, 5, false);
    } else {
      // DSA (5bpw + 6bpw indexer.wq_b) + MoE (5bpw shared, 2.5bpw routed experts)
      add_exl3(p + "self_attn.q_a_proj", kWidth, kQLora, 5, false);
      add_dense(p + "self_attn.q_a_layernorm.weight", format::Encoding::kBF16, {kQLora});
      add_exl3(p + "self_attn.q_b_proj", kQLora, kMlaHeads * kQkNope, 5, false);
      add_exl3(p + "self_attn.kv_a_proj_with_mqa", kWidth, kKvLora, 5, false);
      add_dense(p + "self_attn.kv_a_layernorm.weight", format::Encoding::kBF16, {kKvLora});
      add_dense(p + "self_attn.kv_b_proj.weight", format::Encoding::kF16,
                {kKvLora, kMlaHeads * (kQkNope + kVDim)});
      add_exl3(p + "self_attn.o_proj", kMlaHeads * kVDim, kWidth, 5, false);
      add_exl3(p + "self_attn.indexer.wq_b", kQLora, kIdxHeads * kIdxDim, 6, false);
      add_dense(p + "self_attn.indexer.wk.weight", format::Encoding::kF16, {kWidth, kIdxDim});
      add_dense(p + "self_attn.indexer.k_norm.weight", format::Encoding::kF16, {kIdxDim});
      add_dense(p + "self_attn.indexer.k_norm.bias", format::Encoding::kF16, {kIdxDim});
      add_dense(p + "self_attn.indexer.weights_proj.weight", format::Encoding::kF16,
                {kWidth, kIdxHeads});
      add_dense(p + "self_attn.indexer.index_kpool_compress_gate", format::Encoding::kF16,
                {kWidth, kIdxDim});
      add_dense(p + "self_attn.indexer.index_kpool_compress_ape", format::Encoding::kF32,
                {kIdxDim, kIdxKpool});

      add_dense(p + "mlp.gate.weight", format::Encoding::kF16, {kWidth, kExperts});
      add_dense(p + "mlp.gate.e_score_correction_bias", format::Encoding::kF32, {kExperts});
      add_exl3(p + "mlp.shared_experts.gate_proj", kWidth, kMoeHidden, 5, false);
      add_exl3(p + "mlp.shared_experts.up_proj", kWidth, kMoeHidden, 5, false);
      add_exl3(p + "mlp.shared_experts.down_proj", kMoeHidden, kWidth, 5, false);
      for (std::uint64_t e = 0; e < kExperts; ++e) {
        const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
        add_exl3(ep + "gate_proj", kWidth, kMoeHidden, 2, true);
        add_exl3(ep + "up_proj", kWidth, kMoeHidden, 2, true);
        add_exl3(ep + "down_proj", kMoeHidden, kWidth, 2, true);
      }
    }
  }

  std::ranges::sort(ckpt.metadata, {}, &import::MetaEntry::key);
  std::ranges::sort(ckpt.tensors, {}, &import::Tensor::name);
  auto plan = import::Normalize(std::move(ckpt), {4ULL << 30U, 1ULL << 48U});
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
  ASSERT_TRUE(valid.has_value()) << valid.error();
  const Stage& stage = plan->spec().stages.at(0);
  EXPECT_EQ(stage.stream.streams, kHc);
  EXPECT_EQ(stage.layers.size(), 2U);
  EXPECT_EQ(stage.layers[0].components[1].kind, "attention.kda");
  EXPECT_EQ(stage.layers[0].components[4].kind, "ffn.glu");
  EXPECT_EQ(stage.layers[1].components[1].kind, "attention.mla");
  EXPECT_EQ(stage.layers[1].components[4].kind, "ffn.moe");
  EXPECT_TRUE(std::get<bool>(stage.heads.final_norm->Find("head_mean")->value));
}

TEST(SpecTest, Glm5NextRealNasCheckpointNormalizes) {
  const std::filesystem::path kMiaCkpt =
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "GLM-5.3-Flash-EXL3-2.5bpw@f286c77acef9b5bfe7db601b137a4c496afd6bd8";
  if (!std::filesystem::exists(kMiaCkpt)) GTEST_SKIP() << "NAS checkpoint not mounted";
  auto real_ckpt = import::ReadCheckpoint(kMiaCkpt);
  ASSERT_TRUE(real_ckpt.has_value()) << real_ckpt.error().ToString();
  auto real_plan = import::Normalize(std::move(*real_ckpt), {4ULL << 30U, 1ULL << 48U});
  ASSERT_TRUE(real_plan.has_value()) << real_plan.error().ToString();
  auto real_valid = components::ValidateSpec(real_plan->spec(), real_plan->canonical().tensors);
  ASSERT_TRUE(real_valid.has_value()) << real_valid.error();
  ASSERT_EQ(real_plan->spec().stages.size(), 1U);
  EXPECT_EQ(real_plan->spec().stages[0].layers.size(), 45U);
}

void CheckGlm5Mtp(const std::filesystem::path& checkpoint) {
  auto valid = ValidateMapping(mappings::Glm5MtpMapping());
  ASSERT_TRUE(valid) << valid.error();
  if (!std::filesystem::exists(checkpoint)) GTEST_SKIP() << "NAS checkpoint not mounted";
  auto real_ckpt = import::ReadCheckpoint(checkpoint);
  ASSERT_TRUE(real_ckpt.has_value()) << real_ckpt.error().ToString();
  auto real_plan = import::Normalize(*real_ckpt, {4ULL << 30U, 1ULL << 48U});
  ASSERT_TRUE(real_plan.has_value()) << real_plan.error().ToString();
  auto real_valid = components::ValidateSpec(real_plan->spec(), real_plan->canonical().tensors);
  ASSERT_TRUE(real_valid.has_value()) << real_valid.error();
  ASSERT_EQ(real_plan->spec().stages.size(), 1U);
  EXPECT_EQ(real_plan->spec().stages[0].layers.size(), 45U);
  const import::NormalizationTarget target{&mappings::Glm5NextMapping(), real_plan->spec(),
                                           real_plan->canonical()};
  auto draft =
      import::Normalize(*real_ckpt, {4ULL << 30U, 1ULL << 48U}, &target, {.component = "mtp"});
  ASSERT_TRUE(draft) << draft.error().ToString();
  const std::array<std::span<const SourceTensor>, 2> tables{real_plan->canonical().tensors,
                                                            draft->canonical().tensors};
  auto checked =
      components::ValidateSpec(draft->spec(), tables, components::ValidationPurpose::kImport);
  ASSERT_TRUE(checked) << checked.error();
  ASSERT_EQ(draft->spec().stages.size(), 2U);
  EXPECT_EQ(draft->spec().stages.back().layers.size(), 1U);
}
TEST(SpecTest, Glm5NextNvidiaCheckpointNormalizes) {
  const std::filesystem::path checkpoint =
      "/mnt/llm/checkpoints/hf/nvidia/GLM-5.3-Flash-NVFP4@da920bb0b9f4a06727223a349e55468e38352348";
  CheckGlm5Mtp(checkpoint);
}

TEST(SpecTest, Glm5NextCsfCheckpointNormalizes) {
  const std::filesystem::path checkpoint =
      "/mnt/llm/checkpoints/hf/local-inference-lab/"
      "GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd33efa73c3bb7c95b74eee10cad34f9be";
  CheckGlm5Mtp(checkpoint);
}

TEST(SpecTest, Glm5NextDflash2RealNasCheckpointComposesAndValidates) {
  const std::array<std::filesystem::path, 2> kTargetCkpts = {
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "GLM-5.3-Flash-EXL3-2.5bpw@f286c77acef9b5bfe7db601b137a4c496afd6bd8",
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "GLM-5.3-Flash-EXL3-v2-4bpw@d07468e7a82c6e9949cdb6c2a81eae530fa89d74",
  };
  const std::filesystem::path kDrafterCkpt =
      "/mnt/llm/checkpoints/hf/incoai/"
      "GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a";
  if (!std::filesystem::exists(kDrafterCkpt)) {
    GTEST_SKIP() << "NAS GLM-5.3-Flash-DFlash2 checkpoint not mounted";
  }

  const auto& dflash2_hf = mappings::Dflash2HfMapping();
  ASSERT_NE(dflash2_hf.draft, nullptr);
  EXPECT_TRUE(dflash2_hf.draft->SupportsTarget("glm5_next"));

  constexpr import::NormalizationLimits kLimits{4ULL << 30U, 1ULL << 48U};
  auto drafter_ckpt = import::ReadCheckpoint(kDrafterCkpt);
  ASSERT_TRUE(drafter_ckpt.has_value()) << drafter_ckpt.error().ToString();

  std::size_t tested = 0;
  for (const auto& target_path : kTargetCkpts) {
    if (!std::filesystem::exists(target_path)) continue;
    SCOPED_TRACE(target_path.string());
    ++tested;

    auto target_ckpt = import::ReadCheckpoint(target_path);
    ASSERT_TRUE(target_ckpt.has_value()) << target_ckpt.error().ToString();
    auto target_plan = import::Normalize(std::move(*target_ckpt), kLimits);
    ASSERT_TRUE(target_plan.has_value()) << target_plan.error().ToString();
    const auto* target_mapping =
        FindMapping(target_plan->canonical().architecture, target_plan->canonical().container);
    ASSERT_NE(target_mapping, nullptr);
    EXPECT_EQ(target_mapping->architecture, "glm5_next");
    const import::NormalizationTarget target{target_mapping, target_plan->spec(),
                                             target_plan->canonical()};

    auto composed = import::Normalize(*drafter_ckpt, kLimits, &target, {.component = "dflash2"});
    ASSERT_TRUE(composed.has_value()) << composed.error().ToString();

    const std::array<std::span<const SourceTensor>, 2> tables{target_plan->canonical().tensors,
                                                              composed->canonical().tensors};
    auto validated =
        components::ValidateSpec(composed->spec(), tables, components::ValidationPurpose::kImport);
    ASSERT_TRUE(validated.has_value()) << validated.error();

    ASSERT_EQ(composed->spec().stages.size(), 2U);
    const Stage& tgt = composed->spec().stages[0];
    const Stage& dft = composed->spec().stages[1];
    EXPECT_EQ(tgt.role, StageRole::kTarget);
    EXPECT_EQ(dft.role, StageRole::kDrafter);
    EXPECT_EQ(dft.name, "dflash2");
    EXPECT_EQ(dft.layers.size(), 5U);
    EXPECT_EQ(dft.stream.width, 4096U);

    // All 5 target taps must resolve to TapPoint::kStreamMean (unweighted mean
    // across the 4 mHC streams) at 0-based target layers [5, 14, 24, 33, 42].
    ASSERT_EQ(tgt.taps.size(), 5U);
    const std::array<std::uint32_t, 5> want_layers{5, 14, 24, 33, 42};
    for (std::size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(tgt.taps[i].point, TapPoint::kStreamMean);
      EXPECT_EQ(tgt.taps[i].layer, want_layers[i]);
    }

    // Block draft parameters: block_size=8 (max_proposals=7 + anchor_row), mask_token_id=154856.
    ASSERT_TRUE(dft.drafting.has_value());
    const auto* block = std::get_if<BlockDraft>(&*dft.drafting);
    ASSERT_NE(block, nullptr);
    EXPECT_EQ(block->max_proposals, 7U);
    EXPECT_EQ(block->fill_token, 154856);
    EXPECT_TRUE(block->anchor_row);

    // Drafter attention config: sliding_window=2048, ring cells=2304, non-causal, eps=1e-5.
    ASSERT_FALSE(dft.layers[0].components.empty());
    const auto& attn = dft.layers[0].components[0];
    EXPECT_EQ(attn.kind, "attention.dense");
    ASSERT_NE(attn.Find("window"), nullptr);
    EXPECT_EQ(std::get<std::int64_t>(attn.Find("window")->value), 2048);
    ASSERT_NE(attn.Find("cells"), nullptr);
    EXPECT_EQ(std::get<std::int64_t>(attn.Find("cells")->value), 2304);
    ASSERT_NE(attn.Find("injected_causal"), nullptr);
    EXPECT_FALSE(std::get<bool>(attn.Find("injected_causal")->value));
    ASSERT_NE(attn.Find("eps"), nullptr);
    EXPECT_DOUBLE_EQ(std::get<double>(attn.Find("eps")->value), 1e-5);

    // Target embedding & EXL3 6-bpw multi-part lm_head must be borrowed intact
    // alongside the drafter's candidate selector weights.
    ASSERT_TRUE(dft.embedding.has_value());
    bool has_borrowed_embd = false;
    for (const auto& w : dft.embedding->weights) {
      if (w.role == "table" && w.stage == tgt.name && w.tensor == "token_embd.weight") {
        has_borrowed_embd = true;
      }
    }
    EXPECT_TRUE(has_borrowed_embd);

    ASSERT_TRUE(dft.heads.output.has_value());
    std::size_t borrowed_head_parts = 0;
    bool has_codes = false;
    bool has_selector_hidden = false;
    for (const auto& w : dft.heads.output->weights) {
      if (w.role == "weight" && w.stage == tgt.name) {
        ++borrowed_head_parts;
        if (w.part == format::PartRole::kCodes) has_codes = true;
      }
      if (w.role == "selector_hidden" && w.stage.empty()) {
        has_selector_hidden = true;
      }
    }
    EXPECT_EQ(borrowed_head_parts, 4U);  // trellis (codes), suh, svh, mul1
    EXPECT_TRUE(has_codes);
    EXPECT_TRUE(has_selector_hidden);
  }
  if (tested == 0) {
    GTEST_SKIP() << "NAS GLM-5.3-Flash target checkpoints not mounted";
  }
}

}  // namespace
}  // namespace llmp::spec
