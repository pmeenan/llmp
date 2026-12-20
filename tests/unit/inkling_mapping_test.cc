// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Inkling 2 loop mapping (spec/mappings/inkling.cc, slice INK-4b) over
// a header-only fixture of thinkingmachines/Inkling-2-Mini@ed40e7da: its
// config.json as published, its hf_quant_config.json's parameter groups and
// its one shard's tensor table (every name, dtype and shape; the data a
// sparse file of zeros but the NVFP4 experts' denominators, which planning
// reads). The importer's planning (ReadCheckpoint, Normalize) makes the
// spec: 48 visits in the PR's slot order over shared stored tensors.

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "components/step.h"
#include "expected_error.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/safetensors.h"
#include "spec/mapping.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/inkling.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

// config.json as published (ed40e7da).
constexpr std::string_view kConfig = R"({
  "dtype": "bfloat16",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "model_type": "inkling2_loop",
  "eos_token_id": 200006,
  "text_config": {
    "model_type": "inkling2_loop_text", "model_max_length": 1048576, "torch_dtype": "bfloat16",
    "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024,
    "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16,
    "rel_extent": 1024, "q_bias": false, "o_bias": false, "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06, "use_value_norm_no_gamma": true,
    "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
    "sconv_kernel_size": 4, "unpadded_vocab_size": 200058, "final_logit_softcapping": 30.0,
    "swa_head_dim": 128, "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8,
    "sliding_window_size": 1024, "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true, "n_routed_experts": 128, "num_experts_per_tok": 8,
    "n_shared_experts": 0, "intermediate_size": 1152, "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0, "route_scale": 8.0, "use_gate_bias": true,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64,
                    "is_varloop": false}
  },
  "vision_config": {
    "model_type": "inkling2_vision", "text_hidden_size": 2304, "temporal_patch_size": 2,
    "native_patch_size": 20, "adapter_merge_size": 2, "projection_hidden_dim": 4096,
    "projector_bias": false, "hidden_size": 1024, "num_hidden_layers": 23,
    "num_attention_heads": 16, "mlp_ratio": 4.0, "posemb_grid_size": 32, "layer_norm_eps": 1e-05
  },
  "mtp_config": {
    "hidden_size": 2304, "num_hidden_layers": 3, "num_attention_heads": 24,
    "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 9216,
    "max_position_embeddings": 1048576, "torch_dtype": "bfloat16", "q_bias": false,
    "o_bias": false, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "local_layer_ids": [0, 2],
    "sliding_window_size": 1024, "block_size": 8, "markov_rank": 256,
    "markov_head_type": "rnn_hidden", "target_layer_ids": [5, 23, 41, 48]
  },
  "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
})";

struct Entry {
  std::string name, dtype;
  std::vector<std::uint64_t> shape;
  int group = -1;  // its hf_quant_config parameter group; -1: a part none lists
};
enum Group { kF32Cast, kBf16Cast, kNvfp4, kMxfp8, kHead };

// The shard's tensor table (model-00001-of-00001.safetensors, 1,244 tensors).
std::vector<Entry> Tensors() {
  std::vector<Entry> t;
  const auto add = [&](std::string name, std::string dtype, std::vector<std::uint64_t> shape,
                       int group) {
    t.push_back({"model.llm." + name, std::move(dtype), std::move(shape), group});
  };
  for (int i = 0; i < 23; ++i)
    add(std::format("attn_res.attn_queries.{}", i), "F32",
        i % 6 == 4 ? std::vector<std::uint64_t>{3, 2304} : std::vector<std::uint64_t>{2304},
        kF32Cast);
  for (int i = 0; i < 24; ++i)
    add(std::format("attn_res.mlp_queries.{}", i), "F32", {2304}, kF32Cast);
  add("attn_res.output_query", "F32", {2304}, kF32Cast);
  add("middle_cycle_cross_pass_queries", "F32", {24, 2304}, kF32Cast);
  add("middle_cycle_cross_pass_kv_queries", "F32", {24, 2304}, kF32Cast);
  add("embed.weight", "BF16", {201024, 2304}, kBf16Cast);
  add("embed_norm.weight", "BF16", {2304}, kBf16Cast);
  add("norm.weight", "BF16", {2304}, kBf16Cast);
  add("unembed.weight", "BF16", {201024, 2304}, kHead);
  for (int l = 0; l < 24; ++l) {
    const auto at = [&](std::string_view rest, std::string dtype, std::vector<std::uint64_t> shape,
                        int group = kBf16Cast) {
      add(std::format("layers.{}.{}", l, rest), std::move(dtype), std::move(shape), group);
    };
    at("attn.attn_sink_proj.weight", "BF16", {24, 2304});
    at("attn.gate_attn.weight", "BF16", {3072, 2304});
    at("attn.q_l2_clip.scale", "BF16", {24, 128});
    at("attn.rel_l2_clip.scale", "BF16", {24, 16});
    at("attn.rel_logits_proj.proj", "BF16", {16, 1024});
    at("attn.wk_dv.weight", "BF16", {1024, 2304});
    at("attn.wo_ud.weight", "BF16", {2304, 3072});
    at("attn.wq_du.weight", "BF16", {3072, 2304});
    at("attn.wr_du.weight", "BF16", {384, 2304});
    at("attn.wv_dv.weight", "BF16", {1024, 2304});
    at("attn_sconv.weight", "BF16", {2304, 1, 4});
    at("mlp_sconv.weight", "BF16", {2304, 1, 4});
    at("mlp_norm.weight", "BF16", {2304});
    at("mlp.gate.bias", "F32", {128}, kF32Cast);
    at("mlp.gate.weight", "BF16", {128, 2304});
    if (l % 6 == 5) {
      for (const char* kv : {"k", "v"}) {
        at(std::format("attn.{}_sconv.static_w", kv), "BF16", {4, 1024});
        at(std::format("attn.{}_sconv.weight_proj", kv), "BF16", {32, 2304});
      }
      for (const char* n : {"q", "k", "v"})
        at(std::format("{}_input_norm.weight", n), "BF16", {2304});
    } else {
      at("attn.k_sconv.weight", "BF16", {1024, 1, 4});
      at("attn.v_sconv.weight", "BF16", {1024, 1, 4});
      at("attn_norm.weight", "BF16", {2304});
    }
    for (const auto& [p, n, k] : {std::tuple{"w13", 2304ULL, 2304ULL}, {"w2", 2304ULL, 1152ULL}}) {
      const std::string w = std::format("mlp.experts.{}_weight", p);
      if (l < 20) {
        at(w, "U8", {128, n, k / 2}, kNvfp4);
        at(w + "_scale", "F8_E4M3", {128, n, k / 16}, -1);
        at(w + "_amax", "F32", {128}, -1);
        at(w + "_outer_scale_denominator", "F32", {1}, -1);
      } else {
        at(w, "F8_E4M3", {128, n, k}, kMxfp8);
        at(w + "_scale", "U8", {128, n, k / 32}, -1);
      }
    }
    if (l >= 6 && l < 18)
      for (const char* c : {"attn", "k", "v", "mlp"}) {
        at(std::format("controllers.{}.down_weight", c), "BF16", {64, 4608});
        at(std::format("controllers.{}.forget_weight", c), "BF16", {2304, 64});
        at(std::format("controllers.{}.gain_weight", c), "BF16", {2304, 64});
      }
  }
  // The vision tower (ignored by this target).
  const auto vis = [&](std::string name, std::vector<std::uint64_t> shape) {
    t.push_back({"model.visual." + name, "BF16", std::move(shape), kBf16Cast});
  };
  vis("backbone.embeddings.class_embedding", {1024});
  vis("backbone.embeddings.cls_position_embedding", {1024});
  vis("backbone.embeddings.patch_embedding.weight", {1024, 1200});
  vis("backbone.embeddings.position_embedding", {1024, 1024});
  vis("backbone.ln_pre.bias", {1024});
  vis("backbone.ln_pre.weight", {1024});
  vis("proj_in.weight", {4096, 4096});
  vis("proj_out.weight", {2304, 4096});
  for (int l = 0; l < 23; ++l) {
    const auto v = [&](std::string_view rest, std::vector<std::uint64_t> shape) {
      vis(std::format("backbone.layers.{}.{}", l, rest), std::move(shape));
    };
    for (const char* n : {"ln_1", "ln_2"}) {
      v(std::format("{}.bias", n), {1024});
      v(std::format("{}.weight", n), {1024});
    }
    v("ls_1.gamma", {1024});
    v("ls_2.gamma", {1024});
    v("mlp.c_fc.bias", {4096});
    v("mlp.c_fc.weight", {4096, 1024});
    v("mlp.c_proj.bias", {1024});
    v("mlp.c_proj.weight", {1024, 4096});
    for (const char* p : {"k_proj", "out_proj", "q_proj", "v_proj"}) {
      v(std::format("self_attn.{}.bias", p), {1024});
      v(std::format("self_attn.{}.weight", p), {1024, 1024});
    }
  }
  return t;
}

std::uint64_t Bytes(const Entry& e) {
  std::uint64_t n = e.dtype == "F32" ? 4 : e.dtype == "BF16" ? 2 : 1;
  for (const auto d : e.shape) n *= d;
  return n;
}

std::string HfQuantConfig(const std::vector<Entry>& tensors) {
  std::vector<std::string> lists(5);
  for (const auto& e : tensors)
    if (e.group >= 0)
      lists[static_cast<std::size_t>(e.group)] += std::format(
          "{}\"{}\"", lists[static_cast<std::size_t>(e.group)].empty() ? "" : ",", e.name);
  return std::format(
      R"({{"quant_method":"inkling2","model":{{"parameter_groups":[)"
      R"({{"compute_dtype":"float32","output_dtype":"float32","required_activation_quantization":null,"weight_block_shape":[],"weight_transform":"cast","tensors":[{}]}},)"
      R"({{"compute_dtype":"bfloat16","output_dtype":"bfloat16","required_activation_quantization":null,"weight_block_shape":[],"weight_transform":"cast","tensors":[{}]}},)"
      R"({{"compute_dtype":"nvfp4","output_dtype":"uint8","required_activation_quantization":{{"amax_type":"per_token","block_size":16,"format":"nvfp4_e2m1","rounding":"nearest","scale_dtype":"float8_e4m3fn","scale_selection_rule":"fouroversix_mae"}},"weight_block_shape":[1,16],"weight_scale_format":"amax_denominator","weight_transform":"nvfp4_nearest","tensors":[{}]}},)"
      R"({{"compute_dtype":"mxfp8","output_dtype":"float8_e4m3fn","required_activation_quantization":{{"block_size":32,"format":"mxfp8_e4m3","rounding":"nearest","scale_dtype":"ue8m0"}},"weight_block_shape":[32,32],"weight_transform":"mxfp8_nearest","tensors":[{}]}},)"
      R"({{"compute_dtype":"bfloat16","fwd_output_dtype":"float32","output_dtype":"bfloat16","required_activation_quantization":null,"weight_block_shape":[],"weight_transform":"cast","tensors":[{}]}}]}},)"
      R"("mtp":{{"parameter_groups":[{{"compute_dtype":"bfloat16","output_dtype":"bfloat16","required_activation_quantization":null,"weight_block_shape":[],"weight_transform":"cast","tensors":["fuse_weight"]}}]}}}})",
      lists[0], lists[1], lists[2], lists[3], lists[4]);
}

void WriteText(const std::filesystem::path& path, std::string_view text) {
  std::ofstream out(path, std::ios::binary);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

// The checkpoint directory: configs, the index and a sparse shard.
std::filesystem::path WriteFixture() {
  const auto dir =
      std::filesystem::temp_directory_path() / std::format("llmp-inkling-mapping-{}", ::getpid());
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto tensors = Tensors();
  WriteText(dir / "config.json", kConfig);
  WriteText(dir / "hf_quant_config.json", HfQuantConfig(tensors));
  constexpr std::string_view kShard = "model-00001-of-00001.safetensors";
  std::string header = R"({"__metadata__":{"format":"pt"})";
  std::string map;
  std::uint64_t at = 0;
  std::vector<std::uint64_t> denominators;
  for (const auto& e : tensors) {
    std::string shape;
    for (const auto d : e.shape) shape += std::format("{}{}", shape.empty() ? "" : ",", d);
    header += std::format(R"(,"{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{},{}]}})", e.name,
                          e.dtype, shape, at, at + Bytes(e));
    map += std::format(R"({}"{}":"{}")", map.empty() ? "" : ",", e.name, kShard);
    if (e.name.ends_with("_outer_scale_denominator")) denominators.push_back(at);
    at += Bytes(e);
  }
  header += "}";
  WriteText(dir / "model.safetensors.index.json",
            std::format(R"({{"metadata":{{"total_size":{}}},"weight_map":{{{}}}}})", at, map));
  std::ofstream out(dir / kShard, std::ios::binary);
  const std::uint64_t n = header.size();
  for (int i = 0; i < 8; ++i) out.put(static_cast<char>((n >> (8 * i)) & 0xFFU));
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  const auto base = static_cast<std::streamoff>(8 + n);
  // ModelOpt's 6 x 448 (an NVFP4 tensor scale's denominator), little-endian F32.
  const float denominator = 2688.0F;
  char bytes[4];
  std::memcpy(bytes, &denominator, 4);
  for (const auto offset : denominators) {
    out.seekp(base + static_cast<std::streamoff>(offset));
    out.write(bytes, 4);
  }
  out.close();
  std::filesystem::resize_file(dir / kShard, static_cast<std::uintmax_t>(base) + at);
  return dir;
}

std::string Tensor(const spec::ComponentRef& c, std::string_view role) {
  for (const auto& w : c.weights)
    if (w.role == role) return w.tensor;
  return {};
}
std::int64_t IntOf(const spec::ComponentRef& c, std::string_view name) {
  const auto* p = c.Find(name);
  return p != nullptr ? std::get<std::int64_t>(p->value) : -1;
}
std::string NameOf(const spec::ComponentRef& c, std::string_view name) {
  const auto* p = c.Find(name);
  return p != nullptr ? std::get<std::string>(p->value) : std::string{};
}

// The mapping and its safetensors dialect validate as data.
TEST(InklingMappingDataTest, MappingAndDialectValidate) {
  const auto& m = spec::mappings::InklingMapping();
  const auto valid = spec::ValidateMapping(m);
  ASSERT_TRUE(valid) << valid.error();
  auto resolved = spec::ResolveSourceMapping(m, "inkling2_loop", "safetensors");
  ASSERT_TRUE(resolved) << resolved.error();
  const auto dialect = spec::ValidateMapping(resolved->mapping);
  ASSERT_TRUE(dialect) << dialect.error();
}

class InklingMappingTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    dir_ = new std::filesystem::path(WriteFixture());
    auto checkpoint = ReadCheckpoint(*dir_);
    ASSERT_TRUE(checkpoint) << test_support::Failed(checkpoint, &Error::ToString).value_or("");
    const auto bound = NormalizationBound(*checkpoint);
    ASSERT_TRUE(bound) << test_support::Failed(bound, &Error::ToString).value_or("");
    auto plan = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
    plan_ = new NormalizedPlan(std::move(*plan));
  }
  static void TearDownTestSuite() {
    delete plan_;
    plan_ = nullptr;
    if (dir_ != nullptr) std::filesystem::remove_all(*dir_);
    delete dir_;
  }
  void SetUp() override { ASSERT_NE(plan_, nullptr); }
  static std::filesystem::path* dir_;
  static NormalizedPlan* plan_;
};
std::filesystem::path* InklingMappingTest::dir_ = nullptr;
NormalizedPlan* InklingMappingTest::plan_ = nullptr;

// Visit v's stored layer and pass (6 + 3 x 12 + 6).
std::pair<std::uint32_t, std::uint32_t> StoredOf(std::uint32_t v) {
  if (v < 6) return {v, 0};
  if (v < 42) return {6 + (v - 6) % 12, (v - 6) / 12};
  return {v - 24, 0};
}

TEST_F(InklingMappingTest, FortyEightVisitsInThePrsSlotOrder) {
  const auto& spec = plan_->spec();
  ASSERT_EQ(spec.stages.size(), 1U);
  const auto& stage = spec.stages.front();
  ASSERT_EQ(stage.layers.size(), 48U);
  EXPECT_EQ(stage.stream.width, 2304U);
  EXPECT_EQ(stage.stream.streams, 7U);
  ASSERT_TRUE(stage.stream.mixing);
  EXPECT_EQ(stage.stream.mixing->kind, "residual.blocks");
  const std::vector<std::string> plain{"block.mix", "attention.dense", "conv.short", "block.mix",
                                       "ffn.moe",   "conv.short",      "block.mix"};
  const std::vector<std::string> gated{
      "block.mix", "gate.message", "gate.message", "gate.message", "attention.dense", "conv.short",
      "block.mix", "gate.message", "ffn.moe",      "conv.short",   "block.mix"};
  for (std::uint32_t v = 0; v < 48; ++v) {
    const auto [stored, pass] = StoredOf(v);
    const auto& layer = stage.layers[v];
    std::vector<std::string> kinds;
    for (const auto& c : layer.components) kinds.push_back(c.kind);
    EXPECT_EQ(kinds, pass >= 1 ? gated : plain) << "visit " << v;
    if (kinds.size() != (pass >= 1 ? gated : plain).size()) continue;
    // The mixes' points and stored layer.
    const std::size_t g = pass >= 1 ? 1 : 0;
    const auto& attn_mix = layer.components[0];
    const auto& mlp_mix = layer.components[3 + 3 * g];
    const auto& add = layer.components.back();
    EXPECT_EQ(NameOf(attn_mix, "point"), "attention");
    EXPECT_EQ(NameOf(mlp_mix, "point"), "mlp");
    EXPECT_EQ(NameOf(add, "point"), "add");
    for (const auto* c : {&attn_mix, &mlp_mix, &add}) {
      EXPECT_EQ(IntOf(*c, "layer"), stored) << v;
      EXPECT_EQ(IntOf(*c, "blocks"), 4) << v;
      EXPECT_EQ(IntOf(*c, "block_layers"), 6) << v;
    }
    EXPECT_EQ(IntOf(attn_mix, "pass"), pass) << v;
    const bool full = stored % 6 == 5;
    EXPECT_EQ(IntOf(attn_mix, "queries"), full ? 3 : 1) << v;
    EXPECT_EQ(Tensor(attn_mix, "query"),
              stored == 0 ? std::string{} : std::format("attn_res.attn_queries.{}", stored - 1))
        << v;
    EXPECT_EQ(Tensor(mlp_mix, "query"), std::format("attn_res.mlp_queries.{}", stored)) << v;
    // The attention: its norm by type, its window, its relayouts.
    const auto& attention = layer.components[1 + 3 * g];
    EXPECT_EQ(NameOf(attention, "placement"), "normed");
    EXPECT_EQ(IntOf(attention, "window"), full ? 0 : 1024) << v;
    EXPECT_EQ(Tensor(attention, "norm"),
              std::format("layers.{}.{}.weight", stored, full ? "q_input_norm" : "attn_norm"));
    EXPECT_EQ(Tensor(attention, "k_conv"),
              std::format("layers.{}.attn.k_sconv.{}", stored, full ? "static_w" : "weight"));
    EXPECT_EQ(Tensor(attention, "rel_proj"),
              std::format("layers.{}.attn.rel_logits_proj.proj", stored));
    EXPECT_EQ(attention.Find("kv_input_norms") != nullptr, full) << v;
    if (pass == 0) continue;
    // The gates: K's (carry), V's (carry2), Q's (stream), then the MLP's.
    const std::vector<std::tuple<std::size_t, std::string, std::string, std::int64_t, std::string>>
        gates{{1, "carry", "k", 0, "middle_cycle_cross_pass_kv_queries"},
              {2, "carry2", "v", 1, "middle_cycle_cross_pass_kv_queries"},
              {3, "stream", "attn", 0, "middle_cycle_cross_pass_queries"},
              {7, "stream", "mlp", 1, "middle_cycle_cross_pass_queries"}};
    for (const auto& [at, input, controller, offset, table] : gates) {
      const auto& gate = layer.components[at];
      EXPECT_EQ(NameOf(gate, "input"), input) << v;
      EXPECT_EQ(NameOf(gate, "output"), input) << v;
      EXPECT_EQ(IntOf(gate, "query_offset"), offset) << v;
      EXPECT_EQ(IntOf(gate, "query_stride"), 2) << v;
      EXPECT_EQ(IntOf(gate, "layer"), stored) << v;
      EXPECT_EQ(IntOf(gate, "loop_start"), 6) << v;
      EXPECT_EQ(Tensor(gate, "queries"), table) << v;
      EXPECT_EQ(Tensor(gate, "down"),
                std::format("layers.{}.controllers.{}.down_weight", stored, controller))
          << v;
    }
  }
  // The experts: NVFP4 (stored layers 0-19) with their tensor-scale
  // vectors, the stacked w13's scaling its gate and up rows; MXFP8 none.
  for (std::uint32_t stored = 0; stored < 24; ++stored) {
    const auto& layer = stage.layers[stored < 6 ? stored : stored + 24];
    const auto moe = std::ranges::find(layer.components, "ffn.moe", &spec::ComponentRef::kind);
    ASSERT_NE(moe, layer.components.end());
    const bool nvfp4 = stored < 20;
    const std::string w13 = std::format("layers.{}.mlp.experts.w13.weight_scale_2", stored);
    EXPECT_EQ(Tensor(*moe, "gate_scale"), nvfp4 ? w13 : "") << stored;
    EXPECT_EQ(Tensor(*moe, "up_scale"), nvfp4 ? w13 : "") << stored;
    EXPECT_EQ(Tensor(*moe, "down_scale"),
              nvfp4 ? std::format("layers.{}.mlp.experts.w2.weight_scale_2", stored) : "")
        << stored;
    EXPECT_EQ(Tensor(*moe, "gate_up_experts"),
              std::format("layers.{}.mlp.experts.w13.weight", stored));
    EXPECT_EQ(NameOf(*moe, "placement"), "normed");
  }
  ASSERT_TRUE(stage.heads.final_norm);
  EXPECT_EQ(stage.heads.final_norm->kind, "block.mix");
  EXPECT_EQ(NameOf(*stage.heads.final_norm, "point"), "output");
  EXPECT_EQ(IntOf(*stage.heads.final_norm, "layers"), 24);
  ASSERT_TRUE(stage.heads.output);
  EXPECT_EQ(IntOf(*stage.heads.output, "rows"), 200058);
}

// A stored layer's tensors bind once: every visit of a loop layer binds the
// same names, and the message queries every loop visit's gates share.
TEST_F(InklingMappingTest, VisitsShareTheirStoredLayersTensors) {
  const auto& layers = plan_->spec().stages.front().layers;
  for (std::uint32_t stored = 6; stored < 18; ++stored) {
    const auto& first = layers[stored];
    for (std::uint32_t pass = 1; pass < 3; ++pass) {
      const auto& later = layers[stored + 12 * pass];
      // The same components and bindings; the attention input's mix
      // differs only by its pass (a restart's, at stored layer 6).
      for (const auto& c : first.components) {
        const auto same = std::ranges::find_if(later.components, [&](const auto& l) {
          return l.kind == c.kind && l.weights == c.weights;
        });
        ASSERT_NE(same, later.components.end()) << stored << " pass " << pass << " " << c.kind;
        if (NameOf(c, "point") == "attention") {
          EXPECT_EQ(IntOf(*same, "pass"), pass);
          auto params = same->params;
          std::erase_if(params, [](const spec::Param& q) { return q.name == "pass"; });
          auto base = c.params;
          std::erase_if(base, [](const spec::Param& q) { return q.name == "pass"; });
          EXPECT_EQ(params, base) << stored;
        } else {
          EXPECT_EQ(*same, c) << stored << " pass " << pass << " " << c.kind;
        }
      }
    }
  }
}

// The two small relayouts: rel_logits_proj.proj [16, 1024] transposed into
// rel_proj's F32 [rel_dim, rel_extent] rows; static_w [4, 1024] lag-major,
// reversed and transposed into k_conv's F32 {taps, channels}.
TEST_F(InklingMappingTest, SmallDenseRelayoutsWidenAndTranspose) {
  const auto& tensors = plan_->canonical().tensors;
  const auto find = [&](std::string_view name) {
    return std::ranges::find(tensors, name, &spec::SourceTensor::name);
  };
  for (const auto& [name, ne0, ne1] :
       {std::tuple{std::string("layers.5.attn.k_sconv.static_w"), 4ULL, 1024ULL},
        {std::string("layers.5.attn.v_sconv.static_w"), 4ULL, 1024ULL},
        {std::string("layers.0.attn.rel_logits_proj.proj"), 16ULL, 1024ULL}}) {
    const auto t = find(name);
    ASSERT_NE(t, tensors.end()) << name;
    EXPECT_EQ(t->format.encoding, format::Encoding::kF32) << name;
    EXPECT_EQ(t->format.shape.ne[0], ne0) << name;
    EXPECT_EQ(t->format.shape.ne[1], ne1) << name;
  }
  // The rules declare them, and the mapping refuses one on an expert rule.
  const auto& m = spec::mappings::InklingMapping();
  ASSERT_TRUE(spec::ValidateMapping(m)) << spec::ValidateMapping(m).error();
  std::size_t relaid = 0;
  for (const auto& r : m.tensors) relaid += r.relayout != spec::SourceRelayout::kNone ? 1 : 0;
  EXPECT_EQ(relaid, 3U);
  std::vector<spec::TensorRule> rules(m.tensors.begin(), m.tensors.end());
  for (auto& r : rules)
    if (r.experts) r.relayout = spec::SourceRelayout::kTranspose;
  auto bad = m;
  bad.tensors = rules;
  EXPECT_FALSE(spec::ValidateMapping(bad));
  // A relayout never meets a fallback (either way it would bind the other
  // rule's tensor as stored), and the two slots naming one shared table
  // declare one relayout.
  const auto refused = [&](auto edit) {
    std::vector<spec::TensorRule> edited(m.tensors.begin(), m.tensors.end());
    edit(edited);
    auto mapping = m;
    mapping.tensors = edited;
    return !spec::ValidateMapping(mapping).has_value();
  };
  constexpr std::string_view kRelProj = "layers.{layer}.attn.rel_logits_proj.proj";
  EXPECT_TRUE(refused([&](auto& edited) {
    for (auto& r : edited)
      if (r.pattern == kRelProj) r.fallback = "layers.{layer}.attn.wr_du.weight";
  }));
  EXPECT_TRUE(refused([&](auto& edited) {
    for (auto& r : edited)
      if (r.pattern == "layers.{layer}.attn.attn_sink_proj.weight") r.fallback = kRelProj;
  }));
  EXPECT_TRUE(refused([](auto& edited) {
    for (auto& r : edited)
      if (r.pattern == "middle_cycle_cross_pass_queries" && r.slot == "q_gate")
        r.relayout = spec::SourceRelayout::kTranspose;
  }));
  EXPECT_FALSE(refused([](auto&) {}));
}

// The layer types are the config's local_layer_ids exactly, and the spec
// validates against the canonical tensors (every tensor bound).
TEST_F(InklingMappingTest, SpecValidatesAgainstItsTensors) {
  const auto& spec = plan_->spec();
  ASSERT_TRUE(components::ValidateSpec(spec, plan_->canonical().tensors,
                                       components::ValidationPurpose::kImport))
      << components::ValidateSpec(spec, plan_->canonical().tensors,
                                  components::ValidationPurpose::kImport)
             .error();
  // No vision tensor is the target's.
  EXPECT_TRUE(std::ranges::none_of(plan_->canonical().tensors, [](const spec::SourceTensor& t) {
    return t.name.contains("visual");
  }));
}

// The DSpark drafter (`mtp.safetensors` + `config.json` `mtp_config`) reads via
// ReadSafetensorsSidecar, composes onto the 48-visit Inkling 2 target with taps
// at visits 5, 23, 41 (entering -> layers 4, 22, 40) and 48 (post-final-norm),
// validates against the component catalog, and refuses altered metadata.
TEST_F(InklingMappingTest, DsparkDrafterComposesAndValidates) {
  std::vector<Entry> mtp;
  const auto add = [&](std::string name, std::vector<std::uint64_t> shape) {
    mtp.push_back({std::move(name), "BF16", std::move(shape), -1});
  };
  add("fuse_weight", {4, 4});
  add("mask_embed", {2304});
  add("norm.weight", {2304});
  for (int l = 0; l < 3; ++l) {
    const auto at = [&](std::string_view rest, std::vector<std::uint64_t> shape) {
      add(std::format("layers.{}.{}", l, rest), std::move(shape));
    };
    at("dflare_norm.weight", {2304});
    at("input_layernorm.weight", {2304});
    at("post_attention_layernorm.weight", {2304});
    at("self_attn.q_proj.weight", {3072, 2304});
    at("self_attn.k_proj.weight", {1024, 2304});
    at("self_attn.v_proj.weight", {1024, 2304});
    at("self_attn.o_proj.weight", {2304, 3072});
    at("self_attn.q_norm.weight", {128});
    at("self_attn.k_norm.weight", {128});
    at("self_attn.k_proj_ctx.weight", {1024, 2304});
    at("self_attn.v_proj_ctx.weight", {1024, 2304});
    at("self_attn.k_norm_ctx.weight", {128});
    at("mlp.gate_proj.weight", {9216, 2304});
    at("mlp.up_proj.weight", {9216, 2304});
    at("mlp.down_proj.weight", {2304, 9216});
  }
  add("markov_head.dflare_norm.weight", {2304});
  add("markov_head.markov_w1.weight", {201024, 256});
  add("markov_head.rnn_proj.weight", {768, 5120});
  add("markov_head.rnn_proj.bias", {768});
  add("markov_head.hidden_out.weight", {2304, 256});
  add("markov_head.hidden_out.bias", {2304});

  std::string header = R"({"__metadata__":{"format":"pt"})";
  std::uint64_t at = 0;
  for (const auto& e : mtp) {
    std::string shape;
    for (const auto d : e.shape) shape += std::format("{}{}", shape.empty() ? "" : ",", d);
    header += std::format(R"(,"{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{},{}]}})", e.name,
                          e.dtype, shape, at, at + Bytes(e));
    at += Bytes(e);
  }
  header += "}";
  {
    std::ofstream out(*dir_ / "mtp.safetensors", std::ios::binary);
    const std::uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(static_cast<char>((n >> (8 * i)) & 0xFFU));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.seekp(static_cast<std::streamoff>(8 + n + at - 1));
    out.put(0);
  }

  auto sidecar = ReadSafetensorsSidecar(*dir_, "mtp.safetensors", "config.json", "inkling2_loop");
  ASSERT_TRUE(sidecar) << sidecar.error().reason << ": " << sidecar.error().detail.view();

  const NormalizationTarget target{
      .mapping = &spec::mappings::InklingMapping(),
      .model = plan_->spec(),
      .source = plan_->canonical(),
  };
  const NormalizeOptions opts{.component = "dspark"};
  auto bound = NormalizationBound(*sidecar, {opts.component});
  ASSERT_TRUE(bound) << bound.error().reason << ": " << bound.error().detail.view();
  auto draft_plan = Normalize(*sidecar, {bound->metadata_bytes, bound->work_units}, &target, opts);
  ASSERT_TRUE(draft_plan) << draft_plan.error().reason << ": " << draft_plan.error().detail.view();

  const spec::ModelSpec& composed = draft_plan->spec();
  ASSERT_EQ(composed.stages.size(), 2U);
  const spec::Stage& tgt = composed.stages[0];
  const spec::Stage& drf = composed.stages[1];
  EXPECT_EQ(drf.name, "dspark");
  EXPECT_EQ(drf.role, spec::StageRole::kDrafter);
  EXPECT_EQ(drf.layers.size(), 3U);
  ASSERT_TRUE(drf.drafting.has_value());
  const auto* block = std::get_if<spec::BlockDraft>(&*drf.drafting);
  ASSERT_NE(block, nullptr);
  EXPECT_EQ(block->max_proposals, 7U);
  EXPECT_TRUE(block->anchor_row);

  // Target taps: visits 5, 23, 41 entering (layers 4, 22, 40) + visit 48 post-final-norm.
  ASSERT_EQ(tgt.taps.size(), 4U);
  EXPECT_EQ(tgt.taps[0].name, "features_0");
  EXPECT_EQ(tgt.taps[0].layer, 4U);
  EXPECT_EQ(tgt.taps[0].point, spec::TapPoint::kLayerOut);
  EXPECT_EQ(tgt.taps[1].name, "features_1");
  EXPECT_EQ(tgt.taps[1].layer, 22U);
  EXPECT_EQ(tgt.taps[1].point, spec::TapPoint::kLayerOut);
  EXPECT_EQ(tgt.taps[2].name, "features_2");
  EXPECT_EQ(tgt.taps[2].layer, 40U);
  EXPECT_EQ(tgt.taps[2].point, spec::TapPoint::kLayerOut);
  EXPECT_EQ(tgt.taps[3].name, "features_3");
  EXPECT_EQ(tgt.taps[3].layer, 0U);
  EXPECT_EQ(tgt.taps[3].point, spec::TapPoint::kPostFinalNorm);

  // Validate composed spec against both stages' tensor tables.
  const std::array<std::span<const spec::SourceTensor>, 2> tables{plan_->canonical().tensors,
                                                                  draft_plan->canonical().tensors};
  auto valid = components::ValidateSpec(composed, tables, components::ValidationPurpose::kImport);
  ASSERT_TRUE(valid) << valid.error();

  // Refusal: wrong target_layer_ids last entry (47 != 48) must be refused.
  auto bad = *sidecar;
  for (auto& m : bad.metadata) {
    if (m.key == "mtp_config.target_layer_ids") {
      m.value = std::vector<std::int64_t>{5, 23, 41, 47};
    }
  }
  auto bad_plan = Normalize(bad, {bound->metadata_bytes, bound->work_units}, &target, opts);
  EXPECT_FALSE(bad_plan.has_value());
}

}  // namespace
}  // namespace llmp::import
