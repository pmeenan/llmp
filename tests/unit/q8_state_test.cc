// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for Slice K1: Lossy KV cache encoding (kv_cache_encoding = "q8_0")
// support across migrated LLMs:
// - Head dimension D = 512 support for Q8_0 in attention.dense (Gemma 4 global layers)
// - Q8_0 KV cache support in attention.qsa (Qwen3.8 + MTP)
// - ModelSpec transformations via KvCacheEncodingBytes and ApplyKvCacheEncoding
// - Rejection of specialized MQA (DeepSeek V4)
// - Kernel predicate checks (AcceptsQuantAttention, CheckFlashAttnVecQuant)
// Slice KVQ4 adds kv_cache_encoding = "q4_0": attention.dense (and its
// borrowed reader) at D64/D128/D256 only; every other KV component refuses.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "components/attention_core.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/state_encoding.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/reference/exec.h"
#include "model/state_contract.h"
#include "spec/spec.h"

namespace llmp::components {
namespace {

namespace ref = llmp::kernels::reference;
namespace kg = llmp::kernels::ggml;
using format::Encoding;
using spec::ComponentRef;
using spec::Param;
using spec::ParamValue;

Param P(std::string name, ParamValue value) {
  return Param{.name = std::move(name), .value = std::move(value)};
}
ParamValue I(std::int64_t v) { return ParamValue(v); }
ParamValue R(double v) { return ParamValue(v); }
ParamValue B(bool v) { return ParamValue(v); }
ParamValue N(std::string v) { return ParamValue(std::move(v)); }

const StageFacts kFacts{.width = 256, .context = 4096, .streams = 1};
const StageFacts kFactsQwen38{.width = 256, .context = 4096, .streams = 4};

ComponentRef MakeDenseAttention(std::int64_t head_dim, std::string_view kv_encoding,
                                double softcap = 0.0) {
  std::vector<Param> p{
      P("placement", N("pre")),
      P("eps", R(1e-6)),
      P("heads", I(4)),
      P("kv_heads", I(2)),
      P("key_dim", I(head_dim)),
      P("value_dim", I(head_dim)),
      P("rope_dims", I(head_dim)),
      P("rope_base", R(10000.0)),
      P("rope_scale", R(1.0)),
      P("rotation", N("neox")),
      P("window", I(0)),
      P("softcap", R(softcap)),
      P("scale", R(0.125)),
      P("kv_encoding", N(std::string(kv_encoding))),
  };
  std::ranges::sort(p, {}, &Param::name);
  return ComponentRef{.kind = "attention.dense", .version = 1, .params = std::move(p)};
}

ComponentRef MakeQsaAttention(std::int64_t head_dim, std::string_view kv_encoding) {
  std::vector<Param> p{
      P("norm_zero_centered", B(false)),
      P("eps", R(1e-6)),
      P("heads", I(4)),
      P("kv_heads", I(1)),
      P("head_dim", I(head_dim)),
      P("rope_dims", I(head_dim <= 64 ? head_dim : 64)),
      P("rope_base", R(10000.0)),
      P("rope_sections", ParamValue(std::vector<std::int64_t>{16, 16, 16, 16})),
      P("indexer_heads", I(2)),
      P("indexer_dim", I(64)),
      P("ratio", I(16)),
      P("budget", I(128)),
      P("indexer", N("split")),
      P("kv_encoding", N(std::string(kv_encoding))),
  };
  std::ranges::sort(p, {}, &Param::name);
  return ComponentRef{.kind = "attention.qsa", .version = 1, .params = std::move(p)};
}

ComponentRef MakeMqaAttention(std::int64_t head_dim, std::string_view kv_encoding,
                              bool with_indexer = false) {
  std::vector<Param> p{
      P("eps", R(1e-6)),          P("heads", I(4)),
      P("head_dim", I(head_dim)), P("rope_dims", I(head_dim <= 64 ? head_dim : 64)),
      P("q_rank", I(64)),         P("o_rank", I(64)),
      P("o_groups", I(1)),        P("window", I(64)),
      P("rope_base", R(10000.0)), P("kv_encoding", N(std::string(kv_encoding))),
  };
  if (with_indexer) {
    p.push_back(P("ratio", I(16)));
    p.push_back(P("overlap", B(true)));
    p.push_back(P("indexer", B(true)));
    p.push_back(P("indexer_heads", I(2)));
    p.push_back(P("index_dim", I(64)));
    p.push_back(P("top_k", I(32)));
  }
  std::ranges::sort(p, {}, &Param::name);
  return ComponentRef{.kind = "attention.mqa", .version = 1, .params = std::move(p)};
}

}  // namespace

// ------------------------------------------------------------- D=512 attention.dense

TEST(Q8StateTest, DenseAttentionD512ShapesAndState) {
  // Valid D=512 with Q8_0 and no softcap (Gemma 4 global layers).
  {
    auto comp = MakeDenseAttention(512, "q8_0", 0.0);
    auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    auto state = inst->def->state(*inst);
    ASSERT_EQ(state.tensors.size(), 2U);
    EXPECT_EQ(state.tensors[0].name, "k");
    EXPECT_EQ(state.tensors[0].encoding, Encoding::kQ8_0);
    // 2 KV heads, head_dim 512: (2 * 512 / 32) * 34 = 32 * 34 = 1088 bytes.
    EXPECT_EQ(state.tensors[0].cell_bytes, 1088U);
    EXPECT_EQ(state.tensors[1].name, "v");
    EXPECT_EQ(state.tensors[1].encoding, Encoding::kQ8_0);
    EXPECT_EQ(state.tensors[1].cell_bytes, 1088U);
  }

  // Refused: D=512 with softcap != 0.0 (softcap is only valid at D128/D256).
  {
    auto comp = MakeDenseAttention(512, "q8_0", 50.0);
    auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
    EXPECT_FALSE(inst.has_value());
  }

  // Refused: D=512 with unequal key_dim and value_dim.
  {
    auto comp = MakeDenseAttention(512, "q8_0", 0.0);
    for (auto& p : comp.params) {
      if (p.name == "value_dim") p.value = I(256);
    }
    std::ranges::sort(comp.params, {}, &Param::name);
    auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
    EXPECT_FALSE(inst.has_value());
  }

  // Refused: unsupported head dimension D=192 for Q8_0.
  {
    auto comp = MakeDenseAttention(192, "q8_0", 0.0);
    auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
    EXPECT_FALSE(inst.has_value());
  }
}

TEST(Q8StateTest, DenseAttentionD128StateAndSoftcap) {
  for (const double softcap : {0.0, 30.0}) {
    const auto component = MakeDenseAttention(128, "q8_0", softcap);
    const auto instance = MakeInstance(component, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(instance) << instance.error();
    const auto state = instance->def->state(*instance);
    ASSERT_EQ(state.tensors.size(), 2U);
    for (const auto& tensor : state.tensors) {
      EXPECT_EQ(tensor.encoding, Encoding::kQ8_0);
      EXPECT_EQ(tensor.cell_bytes, 272U);  // Two heads, four 34-byte blocks each.
    }
  }
}

TEST(Q8StateTest, DenseAttentionD512ReferenceRequiresAndUsesStoreRow) {
  auto comp = MakeDenseAttention(512, "q8_0", 0.0);
  auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(inst.has_value()) << inst.error();

  RefIO io{.instance = &*inst};
  io.segments = {{.rows = 1, .past = 0, .read_cells = 1, .outputs = 1}};
  io.stream.assign(kFacts.width, 0.5);
  io.state_cells = {4, 4};
  io.state = {{{std::vector<double>(4 * 1024, 0.0), std::vector<double>(4 * 1024, 0.0)}}};
  // Populate weights for required roles (norm, q, k, v, output).
  const auto shapes = inst->def->shapes(*inst);
  ASSERT_TRUE(shapes.has_value());
  io.weights.resize(inst->def->roles.size());
  for (const auto& s : *shapes) {
    std::uint64_t count = 1;
    for (std::size_t i = 0; i < s.rank; ++i) count *= s.ne[i];
    io.weights[s.role].assign(count, 0.01f);
  }

  // Without store_row, reference fails for Q8_0.
  io.store_row = nullptr;
  EXPECT_FALSE(inst->def->reference(io).has_value());

  // With store_row, reference succeeds and stores state.
  io.store_row = &ref::StoreStateRow;
  auto res = inst->def->reference(io);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(io.stream.size(), kFacts.width);
}

// ------------------------------------------------------------- attention.qsa

TEST(Q8StateTest, QsaQ8ShapesAndState) {
  // Valid Q8_0 at head_dim = 256 (Qwen3.8).
  {
    auto comp = MakeQsaAttention(256, "q8_0");
    auto inst = MakeInstance(comp, kFactsQwen38, Site::kLayer, 0, 1);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    auto state = inst->def->state(*inst);
    ASSERT_EQ(state.tensors.size(), 4U);

    // K and V: Q8_0 with 1 KV head of 256 elements = (256 / 32) * 34 = 272 bytes.
    EXPECT_EQ(state.tensors[0].name, "k");
    EXPECT_EQ(state.tensors[0].kind, model::StateKind::kKv);
    EXPECT_EQ(state.tensors[0].encoding, Encoding::kQ8_0);
    EXPECT_EQ(state.tensors[0].cell_bytes, 272U);

    EXPECT_EQ(state.tensors[1].name, "v");
    EXPECT_EQ(state.tensors[1].kind, model::StateKind::kKv);
    EXPECT_EQ(state.tensors[1].encoding, Encoding::kQ8_0);
    EXPECT_EQ(state.tensors[1].cell_bytes, 272U);

    // indexer_k: F32 with idim = 64 -> 64 * 4 = 256 bytes.
    EXPECT_EQ(state.tensors[2].name, "indexer_k");
    EXPECT_EQ(state.tensors[2].kind, model::StateKind::kIndex);
    EXPECT_EQ(state.tensors[2].encoding, Encoding::kF32);
    EXPECT_EQ(state.tensors[2].cell_bytes, 256U);

    // indexer_blocks: BF16 with idim = 64 -> 64 * 2 = 128 bytes.
    EXPECT_EQ(state.tensors[3].name, "indexer_blocks");
    EXPECT_EQ(state.tensors[3].kind, model::StateKind::kBlockKeys);
    EXPECT_EQ(state.tensors[3].encoding, Encoding::kBF16);
    EXPECT_EQ(state.tensors[3].cell_bytes, 128U);
  }

  // Refused: unsupported head dimension D=128 for Q8_0 in QSA.
  {
    auto comp = MakeQsaAttention(128, "q8_0");
    auto inst = MakeInstance(comp, kFactsQwen38, Site::kLayer, 0, 1);
    EXPECT_FALSE(inst.has_value());
  }

  // F16 default remains unchanged.
  {
    auto comp = MakeQsaAttention(256, "f16");
    auto inst = MakeInstance(comp, kFactsQwen38, Site::kLayer, 0, 1);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    auto state = inst->def->state(*inst);
    EXPECT_EQ(state.tensors[0].encoding, Encoding::kF16);
    EXPECT_EQ(state.tensors[0].cell_bytes, 512U);  // 256 * 2
  }
}

TEST(Q8StateTest, QsaQ8ReferenceRequiresAndUsesStoreRow) {
  auto comp = MakeQsaAttention(256, "q8_0");
  auto inst = MakeInstance(comp, kFactsQwen38, Site::kLayer, 0, 1);
  ASSERT_TRUE(inst.has_value()) << inst.error();

  RefIO io{.instance = &*inst};
  io.segments = {{.rows = 1, .past = 0, .read_cells = 1, .outputs = 1}};
  io.stream.assign(kFactsQwen38.width, 0.25);
  io.state_cells = {64, 64, 64, 16};
  io.state = {{{std::vector<double>(64 * 256, 0.0), std::vector<double>(64 * 256, 0.0),
                std::vector<double>(64 * 64, 0.0), std::vector<double>(16 * 64, 0.0)}}};

  const auto shapes = inst->def->shapes(*inst);
  ASSERT_TRUE(shapes.has_value());
  io.weights.resize(inst->def->roles.size());
  for (const auto& s : *shapes) {
    std::uint64_t count = 1;
    for (std::size_t i = 0; i < s.rank; ++i) count *= s.ne[i];
    io.weights[s.role].assign(count, 0.01f);
  }

  // Without store_row, reference fails.
  io.store_row = nullptr;
  EXPECT_FALSE(inst->def->reference(io).has_value());

  // With store_row, reference succeeds.
  io.store_row = &ref::StoreStateRow;
  auto res = inst->def->reference(io);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(io.stream.size(), kFactsQwen38.width);
}

// ------------------------------------------------------------- ApplyKvCacheEncoding

TEST(Q8StateTest, ApplyKvCacheEncodingGemma4MultiLayer) {
  // Construct a model spec mimicking Gemma 4 + assistant drafter:
  // Target:
  //   Layer 0: SWA attention.dense (D=256)
  //   Layer 1: Global attention.dense (D=512, softcap=0.0)
  // Drafter:
  //   embedding.projected + Layer 0: attention.borrowed (D=512, target_layer=1)
  auto borrowed = MakeDenseAttention(512, "f16", 0.0);
  borrowed.kind = "attention.borrowed";
  borrowed.params.push_back(P("target_layer", I(1)));
  std::ranges::sort(borrowed.params, {}, &Param::name);
  std::vector<Param> proj_params{P("eps", R(1e-6)), P("target_width", I(256)), P("vocab", I(1024))};
  std::ranges::sort(proj_params, {}, &Param::name);

  spec::ModelSpec model{
      .pipeline = spec::PipelineKind::kLlm,
      .stages =
          {
              spec::Stage{
                  .name = "gemma4",
                  .role = spec::StageRole::kTarget,
                  .context = 4096,
                  .stream = {.streams = 1, .width = 256},
                  .layers =
                      {
                          spec::Layer{.components = {MakeDenseAttention(256, "f16", 0.0)}},
                          spec::Layer{.components = {MakeDenseAttention(512, "f16", 0.0)}},
                      },
                  .taps = {{.name = "features", .layer = 1, .point = spec::TapPoint::kStreams}},
              },
              spec::Stage{
                  .name = "assistant",
                  .role = spec::StageRole::kDrafter,
                  .context = 4096,
                  .embedding =
                      ComponentRef{
                          .kind = "embedding.projected", .version = 1, .params = proj_params},
                  .stream = {.streams = 1, .width = 256},
                  .layers =
                      {
                          spec::Layer{.components = {borrowed}},
                      },
                  .reads = {{.stage = "gemma4", .kind = spec::ReadKind::kTap, .name = "features"},
                            {.stage = "gemma4", .kind = spec::ReadKind::kState, .name = "k"},
                            {.stage = "gemma4", .kind = spec::ReadKind::kState, .name = "v"}},
              },
          },
  };

  const auto old_digest = model.Digest();
  auto bytes = KvCacheEncodingBytes(model, Encoding::kQ8_0);
  ASSERT_TRUE(bytes.has_value()) << bytes.error();
  ASSERT_GT(*bytes, 0U);

  // Insufficient bytes rejected.
  EXPECT_FALSE(ApplyKvCacheEncoding(model, Encoding::kQ8_0, *bytes - 1).has_value());
  EXPECT_EQ(model.Digest(), old_digest);

  // Sufficient bytes admitted: both D=256 and D=512 layers (plus borrowed) quantized.
  ASSERT_TRUE(ApplyKvCacheEncoding(model, Encoding::kQ8_0, *bytes).has_value());
  EXPECT_NE(model.Digest(), old_digest);

  for (const auto& stage : model.stages) {
    for (const auto& layer : stage.layers) {
      for (const auto& comp : layer.components) {
        const auto* p = comp.Find("kv_encoding");
        ASSERT_NE(p, nullptr);
        EXPECT_EQ(p->value, ParamValue(std::string("q8_0")));
      }
    }
  }
}

// Q35-C8: an alias's recurrent_state_encoding sets attention.gdn's
// state_encoding (the recurrent state's contract encoding and cell bytes),
// the component's default removes it again, and the admitted source is the
// spec without it.
TEST(Q8StateTest, RecurrentStateEncodingSetsTheGdnStateContract) {
  std::vector<Param> params{P("a_log", B(true)),  P("conv", I(4)),    P("eps", R(1e-6)),
                            P("head_dim", I(16)), P("k_heads", I(2)), P("v_heads", I(4))};
  spec::ModelSpec model{
      .pipeline = spec::PipelineKind::kLlm,
      .stages = {spec::Stage{
          .name = "qwen",
          .role = spec::StageRole::kTarget,
          .context = 4096,
          .stream = {.streams = 1, .width = 256},
          .layers = {spec::Layer{.components = {ComponentRef{
                                     .kind = "attention.gdn", .version = 1, .params = params}}}},
      }},
  };
  const auto source = model;
  EXPECT_EQ(RecurrentStateEncodingOf("f16"), Encoding::kF16);
  EXPECT_EQ(RecurrentStateEncodingOf("f32"), Encoding::kF32);
  EXPECT_EQ(RecurrentStateEncodingOf("q16_0"), Encoding::kQ16_0);
  EXPECT_FALSE(RecurrentStateEncodingOf("bf16").has_value());
  const auto bytes = RecurrentStateEncodingBytes(model);
  ASSERT_TRUE(bytes.has_value()) << bytes.error();
  EXPECT_GT(*bytes, 0U);
  const auto recurrent = [&]() {
    const auto inst =
        MakeInstance(model.stages[0].layers[0].components[0], kFacts, Site::kLayer, 0, 1);
    EXPECT_TRUE(inst.has_value()) << inst.error();
    const model::StateContract contract = inst->def->state(*inst);
    EXPECT_EQ(contract.tensors.size(), 2U);
    return contract.tensors.at(1);
  };
  // Unset on head_dim=16 falls back to F32; explicit f32 keeps the digest unchanged,
  // and explicit q16_0 is refused cleanly.
  EXPECT_EQ(recurrent().encoding, Encoding::kF32);
  EXPECT_EQ(recurrent().cell_bytes, 16U * 16U * 4U * 4U);
  ASSERT_TRUE(ApplyRecurrentStateEncoding(model, Encoding::kF32).has_value());
  EXPECT_EQ(model.Digest(), source.Digest());
  EXPECT_EQ(recurrent().encoding, Encoding::kF32);
  EXPECT_EQ(recurrent().cell_bytes, 16U * 16U * 4U * 4U);
  EXPECT_FALSE(ApplyRecurrentStateEncoding(model, Encoding::kQ16_0).has_value());
  ASSERT_TRUE(ApplyRecurrentStateEncoding(model, Encoding::kF16).has_value());
  EXPECT_NE(model.Digest(), source.Digest());
  const auto* p = model.stages[0].layers[0].components[0].Find("state_encoding");
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(p->value, ParamValue(std::string("f16")));
  EXPECT_TRUE(
      std::ranges::is_sorted(model.stages[0].layers[0].components[0].params, {}, &Param::name));
  EXPECT_EQ(recurrent().encoding, Encoding::kF16);
  EXPECT_EQ(recurrent().cell_bytes, 16U * 16U * 4U * 2U);  // half the F32 state
  EXPECT_EQ(WithoutKvCacheEncoding(model), source);
  // Another encoding than the component keeps refuses; the effective default (f32) removes it.
  EXPECT_FALSE(ApplyRecurrentStateEncoding(model, Encoding::kBF16).has_value());
  ASSERT_TRUE(ApplyRecurrentStateEncoding(model, Encoding::kF32).has_value());
  EXPECT_EQ(model, source);

  // Q16_0 (128-element per-column scaled INT16 blocks, 260 B/block) is the default for
  // head_dim % 128 == 0; explicit f32 overrides it.
  std::vector<Param> gdn128{P("a_log", B(true)),   P("conv", I(4)),    P("eps", R(1e-6)),
                            P("head_dim", I(128)), P("k_heads", I(2)), P("v_heads", I(4))};
  spec::ModelSpec model128 = source;
  model128.stages[0].layers[0].components[0].params = gdn128;
  const auto source128 = model128;
  ASSERT_TRUE(ApplyRecurrentStateEncoding(model128, Encoding::kQ16_0).has_value());
  EXPECT_EQ(model128.Digest(), source128.Digest());
  const auto inst128 =
      MakeInstance(model128.stages[0].layers[0].components[0], kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(inst128.has_value()) << inst128.error();
  const auto contract128 = inst128->def->state(*inst128);
  const auto& rec128 = contract128.tensors.at(1);
  EXPECT_EQ(rec128.encoding, Encoding::kQ16_0);
  EXPECT_EQ(rec128.cell_bytes, 128U * 4U * 260U);
  ASSERT_TRUE(ApplyRecurrentStateEncoding(model128, Encoding::kF32).has_value());
  EXPECT_EQ(WithoutKvCacheEncoding(model128), source128);
  const auto inst128_f32 =
      MakeInstance(model128.stages[0].layers[0].components[0], kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(inst128_f32.has_value()) << inst128_f32.error();
  const auto contract128_f32 = inst128_f32->def->state(*inst128_f32);
  EXPECT_EQ(contract128_f32.tensors.at(1).encoding, Encoding::kF32);
}

TEST(Q8StateTest, ApplyKvCacheEncodingQwen38WithMtpAndExemptComponents) {
  // Construct a model spec mimicking Qwen3.8:
  // Target stage (4 streams):
  //   Layer 0: attention.gdn (recurrent, unquantized)
  //   Layer 1: attention.qsa (D=256, full attention with indexer)
  // Drafter stage (MTP, 1 stream):
  //   embedding.mtp + Layer 0: attention.qsa (D=256)
  std::vector<Param> gdn_params{
      P("head_dim", I(128)),
      P("heads", I(2)),
      P("width", I(256)),
  };
  std::ranges::sort(gdn_params, {}, &Param::name);
  std::vector<Param> mtp_emb_params{
      P("eps", R(1e-6)),
      P("norm_zero_centered", B(true)),
      P("vocab", I(1024)),
  };
  std::ranges::sort(mtp_emb_params, {}, &Param::name);

  spec::ModelSpec model{
      .pipeline = spec::PipelineKind::kLlm,
      .stages =
          {
              spec::Stage{
                  .name = "qwen38",
                  .role = spec::StageRole::kTarget,
                  .context = 4096,
                  .stream = {.streams = 4, .width = 256},
                  .layers =
                      {
                          spec::Layer{
                              .components =
                                  {
                                      ComponentRef{.kind = "attention.gdn",
                                                   .version = 1,
                                                   .params = gdn_params},
                                      MakeQsaAttention(256, "f16"),
                                  },
                          },
                      },
                  .taps = {{.name = "streams", .layer = 0, .point = spec::TapPoint::kStreams}},
              },
              spec::Stage{
                  .name = "mtp",
                  .role = spec::StageRole::kDrafter,
                  .context = 4096,
                  .embedding =
                      ComponentRef{.kind = "embedding.mtp", .version = 1, .params = mtp_emb_params},
                  .stream = {.streams = 1, .width = 256},
                  .layers =
                      {
                          spec::Layer{
                              .components = {MakeQsaAttention(256, "f16")},
                          },
                      },
                  .reads = {{.stage = "qwen38", .kind = spec::ReadKind::kTap, .name = "streams"}},
              },
          },
  };

  const auto old_digest = model.Digest();
  auto bytes = KvCacheEncodingBytes(model, Encoding::kQ8_0);
  ASSERT_TRUE(bytes.has_value()) << bytes.error();
  ASSERT_GT(*bytes, 0U);

  ASSERT_TRUE(ApplyKvCacheEncoding(model, Encoding::kQ8_0, *bytes).has_value());
  EXPECT_NE(model.Digest(), old_digest);

  // Target stage checks:
  // attention.gdn remains unquantized (no kv_encoding param).
  EXPECT_EQ(model.stages[0].layers[0].components[0].Find("kv_encoding"), nullptr);
  // attention.qsa is quantized to q8_0.
  const auto* target_qsa_p = model.stages[0].layers[0].components[1].Find("kv_encoding");
  ASSERT_NE(target_qsa_p, nullptr);
  EXPECT_EQ(target_qsa_p->value, ParamValue(std::string("q8_0")));

  // Drafter stage checks:
  // attention.qsa is quantized to q8_0.
  const auto* mtp_qsa_p = model.stages[1].layers[0].components[0].Find("kv_encoding");
  ASSERT_NE(mtp_qsa_p, nullptr);
  EXPECT_EQ(mtp_qsa_p->value, ParamValue(std::string("q8_0")));
}

TEST(Q8StateTest, ApplyKvCacheEncodingSupportsMqa) {
  std::vector<Param> inject_params{
      P("eps", R(1e-6)),
      P("taps", I(1)),
      P("target_width", I(256)),
      P("vocab", I(1024)),
  };
  std::ranges::sort(inject_params, {}, &Param::name);
  spec::ModelSpec model{
      .pipeline = spec::PipelineKind::kLlm,
      .stages =
          {
              spec::Stage{
                  .name = "dsv4",
                  .role = spec::StageRole::kTarget,
                  .context = 4096,
                  .stream = {.streams = 1, .width = 256},
                  .layers =
                      {
                          spec::Layer{
                              .components =
                                  {
                                      MakeMqaAttention(512, "f16", true),
                                  },
                          },
                      },
                  .taps = {{.name = "tap0", .layer = 0, .point = spec::TapPoint::kStreams}},
              },
              spec::Stage{
                  .name = "dflash",
                  .role = spec::StageRole::kDrafter,
                  .context = 4096,
                  .embedding =
                      ComponentRef{
                          .kind = "embedding.inject", .version = 1, .params = inject_params},
                  .stream = {.streams = 1, .width = 256},
                  .layers =
                      {
                          spec::Layer{
                              .components =
                                  {
                                      MakeMqaAttention(256, "f16", false),
                                  },
                          },
                      },
                  .reads = {{.stage = "dsv4", .kind = spec::ReadKind::kTap, .name = "tap0"}},
              },
          },
  };

  auto bytes = KvCacheEncodingBytes(model, Encoding::kQ8_0);
  ASSERT_TRUE(bytes.has_value()) << bytes.error();
  EXPECT_GT(*bytes, 0U);
  auto applied = ApplyKvCacheEncoding(model, Encoding::kQ8_0, *bytes);
  ASSERT_TRUE(applied.has_value()) << applied.error();
  const auto* mqa_p = model.stages[0].layers[0].components[0].Find("kv_encoding");
  ASSERT_NE(mqa_p, nullptr);
  EXPECT_EQ(mqa_p->value, ParamValue(std::string("q8_0")));
  const auto* dflash_p = model.stages[1].layers[0].components[0].Find("kv_encoding");
  ASSERT_NE(dflash_p, nullptr);
  EXPECT_EQ(dflash_p->value, ParamValue(std::string("q8_0")));
}

TEST(Q8StateTest, MqaAttentionD512AndD256ShapesAndState) {
  // DeepSeek V4 D=512 with indexer:
  {
    auto comp = MakeMqaAttention(512, "q8_0", true);
    auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    auto state = inst->def->state(*inst);
    ASSERT_GE(state.tensors.size(), 5U);
    EXPECT_EQ(state.tensors[0].name, "kv");
    EXPECT_EQ(state.tensors[0].encoding, Encoding::kQ8_0);
    // 1 KV head, head_dim 512: (512 / 32) * 34 = 544 bytes.
    EXPECT_EQ(state.tensors[0].cell_bytes, 544U);

    EXPECT_EQ(state.tensors[1].name, "compressed");
    EXPECT_EQ(state.tensors[1].encoding, Encoding::kQ8_0);
    EXPECT_EQ(state.tensors[1].cell_bytes, 544U);

    EXPECT_EQ(state.tensors[2].name, "compressed_kv");
    EXPECT_EQ(state.tensors[2].encoding, Encoding::kF32);

    EXPECT_EQ(state.tensors[3].name, "compressed_score");
    EXPECT_EQ(state.tensors[3].encoding, Encoding::kF32);

    EXPECT_EQ(state.tensors[4].name, "index");
    EXPECT_EQ(state.tensors[4].encoding, Encoding::kF16);
    EXPECT_EQ(state.tensors[4].cell_bytes, 64U * 2U);
  }

  // DSpark D=256:
  {
    auto comp = MakeMqaAttention(256, "q8_0", false);
    auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    auto state = inst->def->state(*inst);
    ASSERT_EQ(state.tensors.size(), 1U);
    EXPECT_EQ(state.tensors[0].name, "kv");
    EXPECT_EQ(state.tensors[0].encoding, Encoding::kQ8_0);
    // 1 KV head, head_dim 256: (256 / 32) * 34 = 272 bytes.
    EXPECT_EQ(state.tensors[0].cell_bytes, 272U);
  }

  // D=128 rejected for Q8_0:
  {
    auto comp = MakeMqaAttention(128, "q8_0", false);
    auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
    EXPECT_FALSE(inst.has_value());
  }
}

TEST(Q8StateTest, MqaAttentionReferenceQ8RequiresStoreRow) {
  auto comp = MakeMqaAttention(256, "q8_0", false);
  auto inst = MakeInstance(comp, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(inst.has_value()) << inst.error();

  RefIO io;
  io.instance = &*inst;
  io.segments = {{.rows = 1, .past = 0, .read_cells = 1}};
  io.stream = std::vector<double>(256, 1.0);
  io.weights.resize(inst->def->roles.size());
  io.weights[0] = std::vector<float>(256 * 64, 0.1f);      // q_a
  io.weights[1] = std::vector<float>(64, 1.0f);            // q_norm
  io.weights[2] = std::vector<float>(64 * 4 * 256, 0.1f);  // q_b
  io.weights[3] = std::vector<float>(256 * 256, 0.1f);     // kv
  io.weights[4] = std::vector<float>(256, 1.0f);           // kv_norm
  io.weights[5] = std::vector<float>(4, 0.0f);             // sinks
  io.weights[6] = std::vector<float>(4 * 256 * 64, 0.1f);  // out_a
  io.weights[7] = std::vector<float>(64 * 256, 0.1f);      // out_b
  io.state = {{std::vector<double>(64 * 256, 0.0)}};
  io.state_cells = {64};

  // Without store_row -> Refused.
  EXPECT_FALSE(inst->def->reference(io).has_value());

  // With store_row -> Accepted.
  io.store_row = [](Encoding enc, std::span<const double> src,
                    std::span<double> dst) -> std::expected<void, std::string> {
    EXPECT_EQ(enc, Encoding::kQ8_0);
    EXPECT_EQ(src.size(), dst.size());
    std::ranges::copy(src, dst.begin());
    return {};
  };
  EXPECT_TRUE(inst->def->reference(io).has_value());
}

// ------------------------------------------------------------- Kernel Checks

TEST(Q8StateTest, AcceptsQuantAttentionPredicate) {
  const auto* cap = kg::CapabilityOf(kg::kFlashAttnVecQ8Name);
  ASSERT_NE(cap, nullptr);
  ASSERT_NE(cap->accepts, nullptr);

  // Accepted head dimensions: 64, 128, 256, 512.
  for (const std::uint64_t head : {64U, 128U, 256U, 512U}) {
    execution::CapabilityQuery q{
        .k = head,
        .n = head,
        .arch = 121,
    };
    EXPECT_TRUE(cap->accepts(q)) << "head dim: " << head;
  }

  // Rejected uncompiled head dimension 192.
  {
    execution::CapabilityQuery q{
        .k = 192,
        .n = 192,
        .arch = 121,
    };
    EXPECT_FALSE(cap->accepts(q));
  }

  // Accepted when F32 dense sinks operand is present (operand index 4).
  {
    std::array<execution::OperandFormat, 5> ops{};
    ops[4] = execution::OperandFormat{
        .operand = 4, .encoding = Encoding::kF32, .layout = format::Layout::kDense};
    execution::CapabilityQuery q{
        .operands = ops,
        .k = 256,
        .n = 256,
        .arch = 121,
    };
    EXPECT_TRUE(cap->accepts(q));
  }

  // Rejected when sinks operand is not F32.
  {
    std::array<execution::OperandFormat, 5> ops{};
    ops[4] = execution::OperandFormat{
        .operand = 4, .encoding = Encoding::kF16, .layout = format::Layout::kDense};
    execution::CapabilityQuery q{
        .operands = ops,
        .k = 256,
        .n = 256,
        .arch = 121,
    };
    EXPECT_FALSE(cap->accepts(q));
  }
}

TEST(Q8StateTest, CheckFlashAttnVecQuantHead512) {
  struct Context {
    ggml_context* ctx = nullptr;
    std::vector<std::uint8_t> buffer;
    Context() : buffer(4 * 1024 * 1024) {
      struct ggml_init_params params{
          .mem_size = buffer.size(),
          .mem_buffer = buffer.data(),
          .no_alloc = false,
      };
      ctx = ggml_init(params);
    }
    ~Context() {
      if (ctx) ggml_free(ctx);
    }
  };

  Context c;
  alignas(64) std::vector<std::uint8_t> storage(16 * 1024 * 1024, 0);
  std::size_t offset = 0;
  const auto bind = [&](ggml_tensor* t) {
    constexpr std::size_t kAlign = 64;
    offset = (offset + kAlign - 1) & ~(kAlign - 1);
    t->data = storage.data() + offset;
    offset += ggml_nbytes(t);
    return t;
  };

  const auto make_attention = [&](ggml_type k_type, ggml_type v_type, std::int64_t d,
                                  std::int64_t cells, float softcap, ggml_tensor* sinks = nullptr) {
    auto* q = bind(ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, d, 1, 4));
    auto* k = bind(ggml_new_tensor_3d(c.ctx, k_type, d, cells, 2));
    auto* v = bind(ggml_new_tensor_3d(c.ctx, v_type, d, cells, 2));
    auto* m = bind(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, cells, 1));
    auto* node = ggml_flash_attn_ext(c.ctx, q, k, v, m, 0.125f, 0.0f, softcap);
    if (sinks) node->src[4] = sinks;
    bind(node);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    return node;
  };

  // D=512, Q8_0, softcap = 0.0 -> Accepted!
  EXPECT_TRUE(
      kg::CheckFlashAttnVecQuant(make_attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 512, 256, 0.0f))
          .has_value());

  // D=512, Q4_0 -> Rejected (Q4_0 is only compiled at 64, 128 and 256).
  EXPECT_FALSE(
      kg::CheckFlashAttnVecQuant(make_attention(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 512, 256, 0.0f))
          .has_value());

  // D=512, softcap = 5.0 -> Rejected (softcap is only valid at D128/D256).
  EXPECT_FALSE(
      kg::CheckFlashAttnVecQuant(make_attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 512, 256, 5.0f))
          .has_value());

  // D=256, Q8_0, softcap = 5.0 -> Accepted.
  EXPECT_TRUE(
      kg::CheckFlashAttnVecQuant(make_attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, 5.0f))
          .has_value());

  // With F32 sinks (4 query heads) -> Accepted!
  auto* sinks = bind(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 4));
  EXPECT_TRUE(kg::CheckFlashAttnVecQuant(
                  make_attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, 0.0f, sinks))
                  .has_value());

  // With mismatched sinks count (8 instead of 4) -> Rejected.
  auto* bad_sinks = bind(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 8));
  EXPECT_FALSE(kg::CheckFlashAttnVecQuant(
                   make_attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, 0.0f, bad_sinks))
                   .has_value());
}

// ------------------------------------------------------------- Q4_0 (KVQ4)

TEST(Q4StateTest, EncodingNamesRoundTrip) {
  for (const auto e :
       {Encoding::kF16, Encoding::kQ8_0, Encoding::kQ4_0, Encoding::kQ4_1, Encoding::kNvfp4}) {
    const auto name = KvCacheEncodingName(e);
    ASSERT_FALSE(name.empty());
    EXPECT_EQ(KvCacheEncodingOf(name), e);
  }
  for (const auto bad : {"q5_1", "Q4_0", "bf16", "", "auto"})
    EXPECT_FALSE(KvCacheEncodingOf(bad).has_value()) << bad;
  EXPECT_TRUE(KvCacheEncodingName(Encoding::kQ5_1).empty());
}

TEST(Q4StateTest, DenseAttentionQ4StateAtSupportedHeads) {
  for (const std::int64_t head : {64, 128, 256}) {
    for (const double softcap : {0.0, 30.0}) {
      const auto instance =
          MakeInstance(MakeDenseAttention(head, "q4_0", softcap), kFacts, Site::kLayer, 0, 1);
      if (head == 64 && softcap != 0.0) {
        EXPECT_FALSE(instance) << "D64 softcap";
        continue;
      }
      if (head == 256) {
        // KVQ4-2 gated D64 and D128; D256 refuses until its gate runs.
        ASSERT_FALSE(instance) << "D256 ungated";
        EXPECT_NE(instance.error().find("head size 256"), std::string::npos) << instance.error();
        continue;
      }
      ASSERT_TRUE(instance) << head << ": " << instance.error();
      const auto state = instance->def->state(*instance);
      ASSERT_EQ(state.tensors.size(), 2U);
      for (const auto& tensor : state.tensors) {
        EXPECT_EQ(tensor.encoding, Encoding::kQ4_0);
        // Two KV heads of head / 32 blocks of 18 bytes (block_q4_0).
        EXPECT_EQ(tensor.cell_bytes, static_cast<std::uint64_t>(2 * (head / 32) * 18));
      }
    }
  }
  // GGML compiles no Q4_0 vector kernel at D512; D192 has none in any encoding.
  for (const std::int64_t head : {512, 192})
    EXPECT_FALSE(MakeInstance(MakeDenseAttention(head, "q4_0"), kFacts, Site::kLayer, 0, 1));
  // Unequal K/V refuses.
  auto unequal = MakeDenseAttention(128, "q4_0");
  for (auto& p : unequal.params)
    if (p.name == "value_dim") p.value = I(64);
  EXPECT_FALSE(MakeInstance(unequal, kFacts, Site::kLayer, 0, 1));
}

TEST(Q4StateTest, QsaAndMqaRefuseQ4) {
  EXPECT_FALSE(MakeInstance(MakeQsaAttention(256, "q4_0"), kFactsQwen38, Site::kLayer, 0, 1));
  EXPECT_FALSE(MakeInstance(MakeMqaAttention(256, "q4_0"), kFacts, Site::kLayer, 0, 1));
}

// The reference cache row is GGML's own Q4_0 round trip: compare with the
// pinned ggml-quants.c reference quantizer and dequantizer directly.
TEST(Q4StateTest, ReferenceStoreRowMatchesGgmlQ4Roundtrip) {
  std::vector<double> source(128);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = std::sin(0.37 * static_cast<double>(i)) * (1.0 + 0.01 * static_cast<double>(i));
  std::vector<double> stored(source.size());
  ASSERT_TRUE(ref::StoreStateRow(Encoding::kQ4_0, source, stored));
  const ggml_type_traits* traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
  ASSERT_NE(traits, nullptr);
  std::vector<float> f(source.begin(), source.end());
  std::vector<std::uint8_t> blocks(source.size() / 32 * 18);
  traits->from_float_ref(f.data(), blocks.data(), static_cast<std::int64_t>(f.size()));
  std::vector<float> back(f.size());
  traits->to_float(blocks.data(), back.data(), static_cast<std::int64_t>(back.size()));
  double max_error = 0.0;
  for (std::size_t i = 0; i < source.size(); ++i) {
    EXPECT_EQ(stored[i], static_cast<double>(back[i])) << i;
    max_error = std::max(max_error, std::abs(stored[i] - source[i]));
  }
  EXPECT_GT(max_error, 0.0);  // Lossy: not F16's identity.
  std::vector<double> q8(source.size());
  ASSERT_TRUE(ref::StoreStateRow(Encoding::kQ8_0, source, q8));
  EXPECT_NE(q8, stored);
  // Partial blocks and other encodings refuse.
  std::vector<double> partial(48, 1.0);
  std::vector<double> partial_out(48);
  EXPECT_FALSE(ref::StoreStateRow(Encoding::kQ4_0, partial, partial_out));
  EXPECT_FALSE(ref::StoreStateRow(Encoding::kQ5_1, source, stored));
}

// The reference rotation is the orthonormal Hadamard matrix the lowering
// multiplies by (step.h HadamardValues): an involution preserving the norm.
TEST(Q4StateTest, HadamardRowsRefMatchesHadamardValues) {
  for (const std::uint64_t n : {64ULL, 128ULL, 256ULL}) {
    const std::vector<float> h = HadamardValues(n);
    ASSERT_EQ(h.size(), n * n);
    std::vector<double> x(2 * n);
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = std::cos(0.731 * static_cast<double>(i)) + (i % 37 == 0 ? 25.0 : 0.0);  // outliers
    std::vector<double> y = x;
    defs::HadamardRowsRef(y, n);
    for (std::size_t block = 0; block < 2; ++block) {
      for (std::uint64_t i = 0; i < n; ++i) {
        double want = 0.0;
        for (std::uint64_t j = 0; j < n; ++j)
          want += static_cast<double>(h[(i * n) + j]) * x[(block * n) + j];
        // HadamardValues holds F32 entries (1/sqrt(n) rounded once); the
        // reference transform is double.
        EXPECT_NEAR(y[(block * n) + i], want, 1e-6 * (1.0 + std::abs(want)))
            << n << " " << block << " " << i;
      }
    }
    // Norm preserved, and H·H = I.
    double nx = 0.0;
    double ny = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      nx += x[i] * x[i];
      ny += y[i] * y[i];
    }
    EXPECT_NEAR(nx, ny, 1e-9 * nx);
    defs::HadamardRowsRef(y, n);
    for (std::size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(y[i], x[i], 1e-9) << i;
    // The outlier spreads: the rotated block's peak-to-RMS ratio is lower.
    const auto peak_ratio = [&](const std::vector<double>& v) {
      double peak = 0.0;
      double rms = 0.0;
      for (std::uint64_t i = 0; i < n; ++i) {
        peak = std::max(peak, std::abs(v[i]));
        rms += v[i] * v[i];
      }
      return peak / std::sqrt(rms / static_cast<double>(n));
    };
    std::vector<double> r = x;
    defs::HadamardRowsRef(r, n);
    EXPECT_LT(peak_ratio(r), peak_ratio(x));
  }
}

TEST(Q4StateTest, DenseAttentionReferenceRequiresAndUsesStoreRow) {
  auto inst = MakeInstance(MakeDenseAttention(128, "q4_0"), kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(inst) << inst.error();
  RefIO io{.instance = &*inst};
  io.segments = {{.rows = 1, .past = 0, .read_cells = 1, .outputs = 1}};
  io.stream.assign(kFacts.width, 0.5);
  io.state_cells = {4, 4};
  io.state = {{{std::vector<double>(4 * 256, 0.0), std::vector<double>(4 * 256, 0.0)}}};
  const auto shapes = inst->def->shapes(*inst);
  ASSERT_TRUE(shapes);
  io.weights.resize(inst->def->roles.size());
  for (const auto& s : *shapes) {
    std::uint64_t count = 1;
    for (std::size_t i = 0; i < s.rank; ++i) count *= s.ne[i];
    for (std::uint64_t i = 0; i < count; ++i)
      io.weights[s.role].push_back((0.01F * static_cast<float>((i * 7) % 13)) - 0.05F);
  }
  io.store_row = nullptr;
  EXPECT_FALSE(inst->def->reference(io));
  io.store_row = &ref::StoreStateRow;
  auto res = inst->def->reference(io);
  ASSERT_TRUE(res) << res.error();
  // Stored K cells are exactly representable in Q4_0: re-storing is a fixed point.
  const auto& k = io.state[0][0];
  std::vector<double> again(256);
  ASSERT_TRUE(ref::StoreStateRow(Encoding::kQ4_0, std::span(k).first(256), again));
  for (std::size_t i = 0; i < again.size(); ++i) EXPECT_EQ(again[i], k[i]) << i;
}

spec::ModelSpec DenseModel(std::int64_t global_head) {
  return spec::ModelSpec{
      .pipeline = spec::PipelineKind::kLlm,
      .stages = {spec::Stage{
          .name = "dense",
          .role = spec::StageRole::kTarget,
          .context = 4096,
          .stream = {.streams = 1, .width = 256},
          .layers =
              {
                  spec::Layer{.components = {MakeDenseAttention(128, "f16")}},
                  spec::Layer{.components = {MakeDenseAttention(global_head, "f16")}},
              },
      }},
  };
}

TEST(Q4StateTest, ApplyKvCacheEncodingQ4AndRecoverSource) {
  auto model = DenseModel(128);
  const auto source = model;
  auto bytes = KvCacheEncodingBytes(model, Encoding::kQ4_0);
  ASSERT_TRUE(bytes) << bytes.error();
  EXPECT_FALSE(ApplyKvCacheEncoding(model, Encoding::kQ4_0, *bytes - 1));
  EXPECT_EQ(model, source);
  ASSERT_TRUE(ApplyKvCacheEncoding(model, Encoding::kQ4_0, *bytes));
  for (const auto& layer : model.stages[0].layers) {
    const auto* p = layer.components[0].Find("kv_encoding");
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(p->value, ParamValue(std::string("q4_0")));
  }
  // Distinct identities per encoding; the admitted source is recoverable.
  auto q8 = source;
  ASSERT_TRUE(
      ApplyKvCacheEncoding(q8, Encoding::kQ8_0, *KvCacheEncodingBytes(q8, Encoding::kQ8_0)));
  EXPECT_NE(model.Digest(), source.Digest());
  EXPECT_NE(model.Digest(), q8.Digest());
  EXPECT_EQ(WithoutKvCacheEncoding(model).Digest(), WithoutKvCacheEncoding(q8).Digest());
  // The stored-spec "f16" parameters remain; only the quantized choice is removed.
  auto stripped = WithoutKvCacheEncoding(model);
  for (const auto& layer : stripped.stages[0].layers)
    EXPECT_EQ(layer.components[0].Find("kv_encoding"), nullptr);
  // Re-applying F16 to a Q4_0 spec refuses (another encoding cannot be adopted).
  EXPECT_FALSE(ApplyKvCacheEncoding(model, Encoding::kF16, 0));
}

TEST(Q4StateTest, ApplyKvCacheEncodingQ4RefusesWholeModelOnOneUnsupportedLayer) {
  // A D512 global layer (Gemma 4) has no Q4_0 kernel: the whole alias refuses
  // and the spec is unchanged (no per-layer fallback to F16).
  auto model = DenseModel(512);
  const auto source = model;
  auto bytes = KvCacheEncodingBytes(model, Encoding::kQ4_0);
  ASSERT_TRUE(bytes) << bytes.error();
  EXPECT_FALSE(ApplyKvCacheEncoding(model, Encoding::kQ4_0, *bytes));
  EXPECT_EQ(model, source);
  // Q8_0 takes D512.
  EXPECT_TRUE(
      ApplyKvCacheEncoding(model, Encoding::kQ8_0, *KvCacheEncodingBytes(model, Encoding::kQ8_0)));
  // Unsupported encodings refuse before any inspection.
  EXPECT_FALSE(KvCacheEncodingBytes(source, Encoding::kQ5_1));
}

TEST(Q8StateTest, ApplyKvCacheEncodingFp8WithDflash2AndStatelessAttention) {
  // Composed glm5_next-like target (attention.kda + attention.mla) + dflash2
  // drafter (embedding.inject + attention.dense with cache="injected") plus a
  // stateless attention.dense component: FP8 KV applies to the target's
  // stateful MLA layers while skipping injected/stateless attention.
  std::vector<Param> kda_params{
      P("conv", I(4)),         P("eps", R(1e-6)),         P("f_rank", I(128)),
      P("fused_qkv", B(true)), P("g_rank", I(128)),       P("head_dim", I(128)),
      P("heads", I(2)),        P("placement", N("none")), P("qk_eps", R(1e-6)),
  };
  std::ranges::sort(kda_params, {}, &Param::name);

  std::vector<Param> mla_params{
      P("cache", N("latent")),   P("eps", R(1e-6)),       P("heads", I(4)),
      P("kv_lora_rank", I(512)), P("nope", B(true)),      P("placement", N("none")),
      P("q_lora_rank", I(64)),   P("qk_nope_dim", I(64)), P("qk_rope_dim", I(0)),
      P("split_kv_b", B(false)), P("v_dim", I(64)),
  };
  std::ranges::sort(mla_params, {}, &Param::name);

  std::vector<Param> inject_params{
      P("cells", I(512)), P("eps", R(1e-6)),         P("tap", N("features")),
      P("taps", I(1)),    P("target_width", I(256)), P("vocab", I(1024)),
  };
  std::ranges::sort(inject_params, {}, &Param::name);

  std::vector<Param> dflash2_attn_params{
      P("cache", N("injected")), P("cells", I(512)),      P("eps", R(1e-6)),
      P("heads", I(4)),          P("key_dim", I(64)),     P("kv_heads", I(2)),
      P("placement", N("pre")),  P("qk_norm", B(true)),   P("rope_base", R(10000.0)),
      P("rope_dims", I(64)),     P("rope_scale", R(1.0)), P("rotation", N("neox")),
      P("scale", R(0.125)),      P("value_dim", I(64)),   P("window", I(256)),
  };
  std::ranges::sort(dflash2_attn_params, {}, &Param::name);

  std::vector<Param> stateless_attn_params{
      P("eps", R(1e-6)),     P("heads", I(4)),         P("key_dim", I(64)),
      P("kv_heads", I(2)),   P("placement", N("pre")), P("rope_base", R(10000.0)),
      P("rope_dims", I(64)), P("rope_scale", R(1.0)),  P("rotation", N("neox")),
      P("scale", R(0.125)),  P("stateless", B(true)),  P("value_dim", I(64)),
      P("window", I(0)),
  };
  std::ranges::sort(stateless_attn_params, {}, &Param::name);

  spec::ModelSpec model{
      .pipeline = spec::PipelineKind::kLlm,
      .stages =
          {
              spec::Stage{
                  .name = "glm5_next",
                  .role = spec::StageRole::kTarget,
                  .context = 4096,
                  .stream = {.streams = 1, .width = 256},
                  .layers =
                      {
                          spec::Layer{
                              .components =
                                  {
                                      ComponentRef{.kind = "attention.kda",
                                                   .version = 1,
                                                   .params = kda_params},
                                      ComponentRef{.kind = "attention.mla",
                                                   .version = 1,
                                                   .params = mla_params},
                                      ComponentRef{.kind = "attention.dense",
                                                   .version = 1,
                                                   .params = stateless_attn_params},
                                  },
                          },
                      },
                  .taps = {{.name = "features", .layer = 0, .point = spec::TapPoint::kStreams}},
              },
              spec::Stage{
                  .name = "dflash2",
                  .role = spec::StageRole::kDrafter,
                  .context = 4096,
                  .embedding =
                      ComponentRef{
                          .kind = "embedding.inject", .version = 1, .params = inject_params},
                  .stream = {.streams = 1, .width = 256},
                  .layers =
                      {
                          spec::Layer{
                              .components =
                                  {
                                      ComponentRef{.kind = "attention.dense",
                                                   .version = 1,
                                                   .params = dflash2_attn_params},
                                  },
                          },
                      },
                  .reads =
                      {{.stage = "glm5_next", .kind = spec::ReadKind::kTap, .name = "features"}},
              },
          },
  };

  const auto source_digest = model.Digest();
  auto bytes = KvCacheEncodingBytes(model, Encoding::kF8E4M3);
  ASSERT_TRUE(bytes.has_value()) << bytes.error();
  ASSERT_GT(*bytes, 0U);

  auto applied = ApplyKvCacheEncoding(model, Encoding::kF8E4M3, *bytes);
  ASSERT_TRUE(applied.has_value()) << applied.error();
  EXPECT_NE(model.Digest(), source_digest);

  // Target KDA stays unquantized; target MLA gets fp8; stateless attention stays untouched.
  EXPECT_EQ(model.stages[0].layers[0].components[0].Find("kv_encoding"), nullptr);
  const auto* mla_kv = model.stages[0].layers[0].components[1].Find("kv_encoding");
  ASSERT_NE(mla_kv, nullptr);
  EXPECT_EQ(mla_kv->value, ParamValue(std::string("fp8")));
  EXPECT_EQ(model.stages[0].layers[0].components[2].Find("kv_encoding"), nullptr);

  // DFlash2 injected cross-attention stays untouched (F16 ring).
  EXPECT_EQ(model.stages[1].layers[0].components[0].Find("kv_encoding"), nullptr);

  // Recovering the source spec round-trips cleanly.
  EXPECT_EQ(WithoutKvCacheEncoding(model).Digest(), source_digest);

  // Unsupported stateful attention layers are still rejected.
  auto bad = DenseModel(96);
  auto bad_bytes = KvCacheEncodingBytes(bad, Encoding::kF8E4M3);
  ASSERT_TRUE(bad_bytes.has_value()) << bad_bytes.error();
  EXPECT_FALSE(ApplyKvCacheEncoding(bad, Encoding::kF8E4M3, *bad_bytes).has_value());
}

TEST(Q8StateTest, ApplyKvCacheEncodingHybridGlobal4BitMultiStage) {
  // Muse Glimmer 1.5 topology: [vision (encoder), target (SWA + global), dflash2 (drafter)].
  auto set_param = [](ComponentRef& comp, std::string_view key, ParamValue val) {
    for (auto& p : comp.params) {
      if (p.name == key) {
        p.value = std::move(val);
        return;
      }
    }
    comp.params.push_back(P(std::string(key), std::move(val)));
    std::ranges::sort(comp.params, {}, &Param::name);
  };
  auto erase_param = [](ComponentRef& comp, std::string_view key) {
    std::erase_if(comp.params, [&](const Param& p) { return p.name == key; });
  };
  auto swa = MakeDenseAttention(128, "f16", 0.0);
  erase_param(swa, "kv_encoding");
  set_param(swa, "window", I(2048));
  auto global = MakeDenseAttention(128, "f16", 0.0);
  erase_param(global, "kv_encoding");

  auto dflash_attn = MakeDenseAttention(128, "f16", 0.0);
  erase_param(dflash_attn, "kv_encoding");
  set_param(dflash_attn, "cache", std::string("injected"));
  set_param(dflash_attn, "cells", I(2304));
  set_param(dflash_attn, "window", I(2048));

  std::vector<Param> inject_params{P("cells", I(2304)), P("eps", R(1e-5)), P("taps", I(1)),
                                   P("vocab", I(1024))};
  std::ranges::sort(inject_params, {}, &Param::name);

  spec::ModelSpec base_model{
      .pipeline = spec::PipelineKind::kLlm,
      .stages =
          {
              spec::Stage{
                  .name = "vision",
                  .role = spec::StageRole::kEncoder,
                  .context = 1024,
                  .stream = {.streams = 1, .width = 128},
                  .layers = {spec::Layer{.components = {}}},
              },
              spec::Stage{
                  .name = "muse_glimmer",
                  .role = spec::StageRole::kTarget,
                  .context = 4096,
                  .stream = {.streams = 1, .width = 256},
                  .layers =
                      {
                          spec::Layer{.components = {swa}},
                          spec::Layer{.components = {global}},
                      },
                  .taps = {{.name = "features", .layer = 1, .point = spec::TapPoint::kStreams}},
              },
              spec::Stage{
                  .name = "dflash2",
                  .role = spec::StageRole::kDrafter,
                  .context = 4096,
                  .embedding =
                      ComponentRef{
                          .kind = "embedding.inject", .version = 1, .params = inject_params},
                  .stream = {.streams = 1, .width = 256},
                  .layers = {spec::Layer{.components = {dflash_attn}}},
                  .reads =
                      {{.stage = "muse_glimmer", .kind = spec::ReadKind::kTap, .name = "features"}},
              },
          },
  };
  const auto source_digest = base_model.Digest();

  for (const auto enc : {Encoding::kNvfp4, Encoding::kQ4_1}) {
    auto model = base_model;
    const auto name = std::string(KvCacheEncodingName(enc));
    EXPECT_EQ(KvCacheEncodingOf(name), enc);
    auto bytes = KvCacheEncodingBytes(model, enc);
    ASSERT_TRUE(bytes.has_value()) << bytes.error();
    auto applied = ApplyKvCacheEncoding(model, enc, *bytes);
    ASSERT_TRUE(applied.has_value()) << applied.error();

    // SWA layer stays unquantized (default f16); global layer gets 4-bit encoding.
    EXPECT_EQ(model.stages[1].layers[0].components[0].Find("kv_encoding"), nullptr);
    const auto* gkv = model.stages[1].layers[1].components[0].Find("kv_encoding");
    ASSERT_NE(gkv, nullptr);
    EXPECT_EQ(gkv->value, ParamValue(name));
    // Drafter ring stays untouched.
    EXPECT_EQ(model.stages[2].layers[0].components[0].Find("kv_encoding"), nullptr);

    // Instance validation confirms kv_rotate is false and CellBytes match block layouts.
    auto inst = MakeInstance(model.stages[1].layers[1].components[0], kFacts, Site::kLayer, 1, 0);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    const auto contract = inst->def->state(*inst);
    ASSERT_EQ(contract.tensors.size(), 2U);
    EXPECT_EQ(contract.tensors[0].encoding, enc);
    EXPECT_EQ(contract.tensors[0].cell_bytes, enc == Encoding::kNvfp4 ? 144U : 160U);

    // Round-trip WithoutKvCacheEncoding recovers the exact source digest.
    EXPECT_EQ(WithoutKvCacheEncoding(model).Digest(), source_digest);
  }

  // SWA-only target must refuse global-only 4-bit encodings honestly.
  auto swa_only = base_model;
  swa_only.stages[1].layers = {spec::Layer{.components = {swa}}};
  swa_only.stages[1].taps[0].layer = 0;
  EXPECT_FALSE(KvCacheEncodingBytes(swa_only, Encoding::kNvfp4).has_value());
  EXPECT_FALSE(KvCacheEncodingBytes(swa_only, Encoding::kQ4_1).has_value());
  (void)source_digest;
}

TEST(Q8StateTest, Hybrid4BitKvBuildStepDecodePrefillAndVerify) {
  constexpr std::uint64_t kWidth = 256;
  constexpr std::uint64_t kKvWidth = 256;  // 2 KV heads * 128 head_dim
  constexpr std::uint64_t kQWidth = 2048;  // 16 Q heads * 128 head_dim (gqa = 8)
  auto attn_matrix = [](std::string_view name, std::uint64_t k, std::uint64_t n) {
    return spec::SourceTensor{.name = std::string(name),
                              .format = ir::Dense(Encoding::kF32, ir::ShapeOf({k, n}))};
  };
  for (const auto enc : {Encoding::kNvfp4, Encoding::kQ4_1}) {
    const std::string enc_name(KvCacheEncodingName(enc));
    SCOPED_TRACE(enc_name);
    auto attn = MakeDenseAttention(128, enc_name, 0.0);
    for (auto& pm : attn.params) {
      if (pm.name == "heads") pm.value = I(16);
    }
    attn.weights = {
        {.role = "k", .tensor = "k"},      {.role = "norm", .tensor = "norm"},
        {.role = "output", .tensor = "o"}, {.role = "q", .tensor = "q"},
        {.role = "v", .tensor = "v"},
    };
    const spec::ModelSpec model_spec{
        .pipeline = spec::PipelineKind::kLlm,
        .stages = {spec::Stage{
            .name = "hybrid",
            .role = spec::StageRole::kTarget,
            .context = 65536,
            .embedding = ComponentRef{.kind = "embedding.token",
                                      .version = 1,
                                      .weights = {{.role = "table", .tensor = "emb"}}},
            .stream = {.streams = 1, .width = kWidth},
            .layers = {spec::Layer{.components = {attn}}},
            .heads = {.output = ComponentRef{.kind = "head.linear",
                                             .version = 1,
                                             .weights = {{.role = "weight", .tensor = "emb"}}}},
        }},
    };
    const std::vector<spec::SourceTensor> tensors{
        attn_matrix("emb", kWidth, 16),
        attn_matrix("k", kWidth, kKvWidth),
        {.name = "norm", .format = ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth}))},
        attn_matrix("o", kQWidth, kWidth),
        attn_matrix("q", kWidth, kQWidth),
        attn_matrix("v", kWidth, kKvWidth),
    };
    const std::array<std::span<const spec::SourceTensor>, 1> tables{tensors};
    ASSERT_TRUE(ValidateSpec(model_spec, tables));
    const auto layout = StageLayout(model_spec, 0, 65536, 4);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const auto want_layout =
        enc == Encoding::kNvfp4 ? format::Layout::kGgmlNvfp4Blocks : format::Layout::kGgmlBlocks;
    // Cover both sides of the measured GB10 crossover (read <= 5120 uses F16
    // decode; read > 5120 uses native 4-bit FA) for single-row decode and
    // row-invariant verify (D-092), non-row-invariant multi-row verify
    // (< 32768 F16 decode vs >= 32768 QuantVerifyGqaKernel), plus multi-row
    // prefill (including 2..16-row prefill tails and mixed-wave prefill-origin
    // segments at 32K, which always stay on F16 decode).
    struct Case {
      planner::StepShape shape;
      bool want_f16_decode;
      std::int64_t want_attn_count;
      const char* label;
    };
    const std::array cases{
        Case{.shape =
                 {.segments = {{.slot = 0, .rows = 1, .past = 8, .read_cells = 32, .outputs = 1}}},
             .want_f16_decode = true,
             .want_attn_count = 1,
             .label = "decode short (32)"},
        Case{.shape = {.segments =
                           {{.slot = 0, .rows = 1, .past = 8, .read_cells = 5120, .outputs = 1}}},
             .want_f16_decode = true,
             .want_attn_count = 1,
             .label = "decode boundary (5120)"},
        Case{.shape = {.segments =
                           {{.slot = 0, .rows = 1, .past = 8, .read_cells = 5121, .outputs = 1}}},
             .want_f16_decode = false,
             .want_attn_count = 1,
             .label = "decode long (5121)"},
        Case{.shape = {.segments =
                           {{.slot = 0, .rows = 4, .past = 0, .read_cells = 8192, .outputs = 1}}},
             .want_f16_decode = true,
             .want_attn_count = 1,
             .label = "prefill long (8192)"},
        Case{.shape =
                 {.phase = execution::Phase::kPrefill,
                  .segments =
                      {{.slot = 0, .rows = 16, .past = 32752, .read_cells = 32768, .outputs = 1}}},
             .want_f16_decode = true,
             .want_attn_count = 1,
             .label = "prefill 16-row tail at 32K stays f16 decode"},
        Case{.shape =
                 {.phase = execution::Phase::kPrefill,
                  .segments =
                      {{.slot = 0, .rows = 16, .past = 32752, .read_cells = 32768, .outputs = 1},
                       {.slot = 1,
                        .rows = 16,
                        .past = 32752,
                        .read_cells = 32768,
                        .outputs = 16,
                        .want_head = true,
                        .origin_phase = execution::Phase::kVerify}},
                  .row_invariant = false},
             .want_f16_decode = true,
             .want_attn_count = 2,
             .label = "mixed-wave prefill 16-row segment stays f16 decode while verify uses 4-bit"},
        Case{.shape = {.segments =
                           {{.slot = 0, .rows = 32, .past = 0, .read_cells = 32768, .outputs = 1}}},
             .want_f16_decode = true,
             .want_attn_count = 1,
             .label = "prefill 32 rows at 32K stays f16 decode"},
        Case{.shape =
                 {.phase = execution::Phase::kVerify,
                  .segments =
                      {{.slot = 0, .rows = 16, .past = 16368, .read_cells = 16384, .outputs = 16}},
                  .row_invariant = false},
             .want_f16_decode = true,
             .want_attn_count = 1,
             .label = "non-exact verify 16 rows at 16K uses f16 decode"},
        Case{.shape =
                 {.phase = execution::Phase::kVerify,
                  .segments =
                      {{.slot = 0, .rows = 16, .past = 32752, .read_cells = 32768, .outputs = 16}},
                  .row_invariant = false},
             .want_f16_decode = false,
             .want_attn_count = 1,
             .label = "non-exact verify 16 rows at 32K routes to QuantVerifyGqaKernel"},
        Case{.shape =
                 {.phase = execution::Phase::kVerify,
                  .segments = {{.slot = 0, .rows = 4, .past = 8, .read_cells = 32, .outputs = 4}},
                  .row_invariant = true},
             .want_f16_decode = true,
             .want_attn_count = 4,
             .label = "verify short (32)"},
        Case{.shape =
                 {.phase = execution::Phase::kVerify,
                  .segments = {{.slot = 0, .rows = 4, .past = 8, .read_cells = 5120, .outputs = 4}},
                  .row_invariant = true},
             .want_f16_decode = true,
             .want_attn_count = 4,
             .label = "verify boundary (5120)"},
        Case{.shape =
                 {.phase = execution::Phase::kVerify,
                  .segments = {{.slot = 0, .rows = 4, .past = 8, .read_cells = 5121, .outputs = 4}},
                  .row_invariant = true},
             .want_f16_decode = false,
             .want_attn_count = 4,
             .label = "verify long (5121)"},
    };
    for (const auto& tc : cases) {
      SCOPED_TRACE(tc.label);
      auto step = BuildStep(model_spec, 0, tc.shape, {.tensors = tensors, .state = &*layout});
      ASSERT_TRUE(step.has_value()) << step.error();
      ASSERT_EQ(step->state.size(), 2U * tc.shape.segments.size());
      for (const auto& st : step->state) {
        const auto& fmt = step->graph.tensor(st.tensor).format;
        EXPECT_EQ(fmt.encoding, enc);
        EXPECT_EQ(fmt.layout, want_layout);
      }
      const auto f16_converts = std::ranges::count_if(step->graph.nodes(), [&](const ir::Node& n) {
        return n.key == ir::Primitive(ir::Op::kConvert) &&
               step->graph.tensor(n.out[0]).format.encoding == Encoding::kF16 &&
               step->graph.tensor(n.src[0]).format.encoding == enc;
      });
      const auto attn_count = std::ranges::count_if(step->graph.nodes(), [&](const ir::Node& n) {
        return n.key == ir::Primitive(ir::Op::kAttention);
      });
      EXPECT_EQ(f16_converts, tc.want_f16_decode ? 2 : 0);
      EXPECT_EQ(attn_count, tc.want_attn_count);
    }
  }
}

}  // namespace llmp::components
