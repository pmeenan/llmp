// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Independent declarative StageRecipe and tensor-mapping specification for
// Kokoro-82M (slice P6c; architecture topology, shapes and tensor names as
// data targeting hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987;
// incorporates no upstream code).

#include "spec/mappings/kokoro.h"

#include <array>
#include <cstdint>
#include <deque>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::array<std::string_view, 1> kContainers{"pytorch_zip"};
constexpr std::array<std::string_view, 1> kSourceArchitectures{"kokoro"};

using ex::B;
using ex::I;
using ex::R;
using ex::S;

// Arena-backed dynamic recipe builder so repeated StyleTTS2 / ISTFTNet blocks
// are constructed once at static init without copy-pasting hundreds of nodes.
struct RecipeArena {
  std::deque<std::string> strings;
  std::deque<std::vector<RecipeParam>> param_lists;
  std::deque<std::vector<RecipeWeight>> weight_lists;
  std::deque<RecipeNode> nodes;
  std::deque<std::vector<RecipeStep>> step_lists;
  std::deque<RecipeRepeat> repeats;
  std::vector<RecipeStep> steps;
  std::vector<RecipeSpatialOperand> ports;
  std::vector<RecipeSpatialShape> outputs;

  std::string_view Str(std::string s) {
    strings.push_back(std::move(s));
    return strings.back();
  }
  static RecipeParam P(std::string_view name, RecipeValue val) {
    return {.name = name, .value = std::move(val)};
  }
  RecipeWeight W(std::string_view role, std::string tensor) {
    return {.role = role, .tensor = Str(std::move(tensor))};
  }
  static RecipeRef Link(std::string_view name) {
    return {.kind = RecipeRefKind::kNamedValue, .name = name};
  }
  static RecipeRef Input() { return {.kind = RecipeRefKind::kStageInput}; }
  static RecipeRef Port(std::uint16_t port) {
    return {.kind = RecipeRefKind::kHostPort, .port = port};
  }

  std::string_view AddNode(std::string name, std::string_view kind, std::vector<RecipeParam> params,
                           std::vector<RecipeWeight> weights, RecipeRef input,
                           std::optional<RecipeRef> aux = std::nullopt) {
    param_lists.push_back(std::move(params));
    weight_lists.push_back(std::move(weights));
    const std::string_view nv = Str(std::move(name));
    RecipeNode node{
        .name = nv,
        .component_kind = kind,
        .params = param_lists.back(),
        .weights = weight_lists.back(),
        .input = input,
        .has_auxiliary = aux.has_value(),
    };
    if (aux) node.auxiliary = *aux;
    nodes.push_back(node);
    steps.push_back({.kind = RecipeStep::Kind::kNode, .node = &nodes.back()});
    return nv;
  }

  // AdainResBlk1d(in_c, out_c, upsample) with style on `s_port`.
  std::string_view AddAdainResBlk1d(const std::string& prefix, const std::string& weight_prefix,
                                    std::string_view x, std::uint16_t s_port, std::int64_t in_c,
                                    std::int64_t out_c, bool upsample) {
    const auto n1 = AddNode(prefix + ".n1", "norm.adain",
                            {P("channels", I(in_c)), P("style_dim", I(128)),
                             P("mode", S("instance")), P("eps", R(1e-5))},
                            {W("weight", weight_prefix + ".norm1.fc.weight"),
                             W("bias", weight_prefix + ".norm1.fc.bias")},
                            Link(x), Port(s_port));
    const auto a1 =
        AddNode(prefix + ".a1", "activation.elementwise",
                {P("activation", S("leaky_relu")), P("negative_slope", R(0.2))}, {}, Link(n1));
    std::string_view h = a1;
    if (upsample) {
      h = AddNode(
          prefix + ".pool", "conv.transpose",
          {P("in_channels", I(in_c)), P("out_channels", I(in_c)), P("kernel", I(3)),
           P("stride", I(2)), P("padding", I(1)), P("output_padding", I(1)), P("groups", I(in_c)),
           P("bias", B(true)), P("weight_norm", B(true))},
          {W("kernel", weight_prefix + ".pool.weight_v"), W("bias", weight_prefix + ".pool.bias"),
           W("weight_g", weight_prefix + ".pool.weight_g")},
          Link(h));
    }
    const auto c1 = AddNode(
        prefix + ".c1", "conv.sequence",
        {P("in_channels", I(in_c)), P("out_channels", I(out_c)), P("kernel", I(3)),
         P("stride", I(1)), P("padding", I(1)), P("bias", B(true)), P("weight_norm", B(true))},
        {W("kernel", weight_prefix + ".conv1.weight_v"), W("bias", weight_prefix + ".conv1.bias"),
         W("weight_g", weight_prefix + ".conv1.weight_g")},
        Link(h));
    const auto n2 = AddNode(prefix + ".n2", "norm.adain",
                            {P("channels", I(out_c)), P("style_dim", I(128)),
                             P("mode", S("instance")), P("eps", R(1e-5))},
                            {W("weight", weight_prefix + ".norm2.fc.weight"),
                             W("bias", weight_prefix + ".norm2.fc.bias")},
                            Link(c1), Port(s_port));
    const auto a2 =
        AddNode(prefix + ".a2", "activation.elementwise",
                {P("activation", S("leaky_relu")), P("negative_slope", R(0.2))}, {}, Link(n2));
    const auto c2 = AddNode(
        prefix + ".c2", "conv.sequence",
        {P("in_channels", I(out_c)), P("out_channels", I(out_c)), P("kernel", I(3)),
         P("stride", I(1)), P("padding", I(1)), P("bias", B(true)), P("weight_norm", B(true))},
        {W("kernel", weight_prefix + ".conv2.weight_v"), W("bias", weight_prefix + ".conv2.bias"),
         W("weight_g", weight_prefix + ".conv2.weight_g")},
        Link(a2));

    std::string_view sc = x;
    if (upsample) {
      sc = AddNode(prefix + ".up", "upsample.sequence", {P("factor", I(2))}, {}, Link(sc));
    }
    if (in_c != out_c) {
      sc = AddNode(
          prefix + ".sc", "conv.sequence",
          {P("in_channels", I(in_c)), P("out_channels", I(out_c)), P("kernel", I(1)),
           P("stride", I(1)), P("padding", I(0)), P("bias", B(false)), P("weight_norm", B(true))},
          {W("kernel", weight_prefix + ".conv1x1.weight_v"),
           W("weight_g", weight_prefix + ".conv1x1.weight_g")},
          Link(sc));
    }
    const auto sum = AddNode(prefix + ".sum", "residual.spatial", {}, {}, Link(c2), Link(sc));
    return AddNode(prefix + ".out", "affine.scalar",
                   {P("scale", R(0.7071067811865475244)), P("bias", R(0.0))}, {}, Link(sum));
  }

  // AdaINResBlock1(ch, kernel, dilations=(1,3,5)) with style on `s_port`.
  std::string_view AddAdaINResBlock1(std::string prefix, std::string weight_prefix,
                                     std::string_view x, std::uint16_t s_port, std::int64_t ch,
                                     std::int64_t k) {
    constexpr std::array<std::int64_t, 3> kDilations{1, 3, 5};
    std::string_view cur = x;
    for (std::size_t j = 0; j < 3; ++j) {
      const std::int64_t d = kDilations[j];
      const std::int64_t p1 = ((k * d) - d) / 2;
      const std::int64_t p2 = (k - 1) / 2;
      const std::string sub = std::format("{}.{}", prefix, j);
      const std::string js = std::to_string(j);
      const auto n1 =
          AddNode(sub + ".n1", "norm.adain",
                  {P("channels", I(ch)), P("style_dim", I(128)), P("mode", S("instance")),
                   P("eps", R(1e-5))},
                  {W("weight", std::format("{}.adain1.{}.fc.weight", weight_prefix, js)),
                   W("bias", std::format("{}.adain1.{}.fc.bias", weight_prefix, js))},
                  Link(cur), Port(s_port));
      const auto a1 =
          AddNode(sub + ".a1", "snake.alpha", {P("channels", I(ch))},
                  {W("alpha", std::format("{}.alpha1.{}", weight_prefix, js))}, Link(n1));
      const auto c1 = AddNode(
          sub + ".c1", "conv.sequence",
          {P("in_channels", I(ch)), P("out_channels", I(ch)), P("kernel", I(k)), P("stride", I(1)),
           P("padding", I(p1)), P("dilation", I(d)), P("bias", B(true)), P("weight_norm", B(true))},
          {W("kernel", std::format("{}.convs1.{}.weight_v", weight_prefix, js)),
           W("bias", std::format("{}.convs1.{}.bias", weight_prefix, js)),
           W("weight_g", std::format("{}.convs1.{}.weight_g", weight_prefix, js))},
          Link(a1));
      const auto n2 =
          AddNode(sub + ".n2", "norm.adain",
                  {P("channels", I(ch)), P("style_dim", I(128)), P("mode", S("instance")),
                   P("eps", R(1e-5))},
                  {W("weight", std::format("{}.adain2.{}.fc.weight", weight_prefix, js)),
                   W("bias", std::format("{}.adain2.{}.fc.bias", weight_prefix, js))},
                  Link(c1), Port(s_port));
      const auto a2 =
          AddNode(sub + ".a2", "snake.alpha", {P("channels", I(ch))},
                  {W("alpha", std::format("{}.alpha2.{}", weight_prefix, js))}, Link(n2));
      const auto c2 = AddNode(
          sub + ".c2", "conv.sequence",
          {P("in_channels", I(ch)), P("out_channels", I(ch)), P("kernel", I(k)), P("stride", I(1)),
           P("padding", I(p2)), P("dilation", I(1)), P("bias", B(true)), P("weight_norm", B(true))},
          {W("kernel", std::format("{}.convs2.{}.weight_v", weight_prefix, js)),
           W("bias", std::format("{}.convs2.{}.bias", weight_prefix, js)),
           W("weight_g", std::format("{}.convs2.{}.weight_g", weight_prefix, js))},
          Link(a2));
      cur = AddNode(sub + ".res", "residual.spatial", {}, {}, Link(c2), Link(cur));
    }
    return cur;
  }
};

// Config keys present in Kokoro-82M config.json (flattened by ReadKokoroDirectory).
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"dim_in", "kokoro style/encoder input dim"},
    AuxiliaryNamespace{"dropout", "training dropout rate"},
    AuxiliaryNamespace{"hidden_dim", "kokoro hidden dimension"},
    AuxiliaryNamespace{"max_conv_dim", "kokoro max conv channels"},
    AuxiliaryNamespace{"max_dur", "kokoro max duration bins"},
    AuxiliaryNamespace{"multispeaker", "kokoro multispeaker flag"},
    AuxiliaryNamespace{"n_layer", "kokoro text/duration encoder layers"},
    AuxiliaryNamespace{"n_mels", "kokoro mel bins"},
    AuxiliaryNamespace{"n_token", "kokoro phoneme vocab size"},
    AuxiliaryNamespace{"style_dim", "kokoro style embedding dimension"},
    AuxiliaryNamespace{"text_encoder_kernel_size", "kokoro text encoder conv kernel"},
    AuxiliaryNamespace{"plbert.hidden_size", "plbert hidden width"},
    AuxiliaryNamespace{"plbert.num_attention_heads", "plbert attention heads"},
    AuxiliaryNamespace{"plbert.intermediate_size", "plbert ffn width"},
    AuxiliaryNamespace{"plbert.max_position_embeddings", "plbert max phoneme sequence length"},
    AuxiliaryNamespace{"plbert.num_hidden_layers", "plbert shared layer count"},
    AuxiliaryNamespace{"plbert.dropout", "training dropout rate"},
    AuxiliaryNamespace{"istftnet.upsample_kernel_sizes", "istftnet upsample kernels"},
    AuxiliaryNamespace{"istftnet.upsample_rates", "istftnet upsample rates"},
    AuxiliaryNamespace{"istftnet.gen_istft_hop_size", "istftnet hop size"},
    AuxiliaryNamespace{"istftnet.gen_istft_n_fft", "istftnet fft size"},
    AuxiliaryNamespace{"istftnet.resblock_kernel_sizes", "istftnet resblock kernels"},
    AuxiliaryNamespace{"istftnet.upsample_initial_channel", "istftnet initial channel"},
};

constexpr std::array<std::int64_t, 2> kIstftUpsampleRates{10, 6};
constexpr std::array<std::int64_t, 2> kIstftUpsampleKernels{20, 12};
constexpr std::array<std::int64_t, 3> kIstftResblockKernels{3, 7, 11};
constexpr std::array kKokoroChecks{
    RecipeCheck{.key = "dim_in", .kind = RecipeCheck::Kind::kInt, .integer = 64},
    RecipeCheck{.key = "hidden_dim", .kind = RecipeCheck::Kind::kInt, .integer = 512},
    RecipeCheck{.key = "max_dur", .kind = RecipeCheck::Kind::kInt, .integer = 50},
    RecipeCheck{.key = "n_layer", .kind = RecipeCheck::Kind::kInt, .integer = 3},
    RecipeCheck{.key = "n_token", .kind = RecipeCheck::Kind::kInt, .integer = 178},
    RecipeCheck{.key = "style_dim", .kind = RecipeCheck::Kind::kInt, .integer = 128},
    RecipeCheck{.key = "text_encoder_kernel_size", .kind = RecipeCheck::Kind::kInt, .integer = 5},
    RecipeCheck{.key = "plbert.hidden_size", .kind = RecipeCheck::Kind::kInt, .integer = 768},
    RecipeCheck{
        .key = "plbert.num_attention_heads", .kind = RecipeCheck::Kind::kInt, .integer = 12},
    RecipeCheck{
        .key = "plbert.intermediate_size", .kind = RecipeCheck::Kind::kInt, .integer = 2048},
    RecipeCheck{
        .key = "plbert.max_position_embeddings", .kind = RecipeCheck::Kind::kInt, .integer = 512},
    RecipeCheck{.key = "plbert.num_hidden_layers", .kind = RecipeCheck::Kind::kInt, .integer = 12},
    RecipeCheck{
        .key = "istftnet.gen_istft_hop_size", .kind = RecipeCheck::Kind::kInt, .integer = 5},
    RecipeCheck{.key = "istftnet.gen_istft_n_fft", .kind = RecipeCheck::Kind::kInt, .integer = 20},
    RecipeCheck{.key = "istftnet.upsample_initial_channel",
                .kind = RecipeCheck::Kind::kInt,
                .integer = 512},
    RecipeCheck{.key = "istftnet.upsample_rates",
                .kind = RecipeCheck::Kind::kInts,
                .ints = kIstftUpsampleRates},
    RecipeCheck{.key = "istftnet.upsample_kernel_sizes",
                .kind = RecipeCheck::Kind::kInts,
                .ints = kIstftUpsampleKernels},
    RecipeCheck{.key = "istftnet.resblock_kernel_sizes",
                .kind = RecipeCheck::Kind::kInts,
                .ints = kIstftResblockKernels},
};

// ============================================================ Stage 0: Predictor

const Mapping& BuildPredictor() {
  static RecipeArena a;
  const auto word = a.AddNode("bert.word", "lookup.codebook",
                              {RecipeArena::P("codebooks", I(1)), RecipeArena::P("index", I(0)),
                               RecipeArena::P("entries", I(178)), RecipeArena::P("dim", I(128))},
                              {a.W("table", "bert.module.embeddings.word_embeddings.weight")},
                              RecipeArena::Input());
  const auto pos = a.AddNode(
      "bert.pos", "embedding.position",
      {RecipeArena::P("channels", I(128)), RecipeArena::P("positions", I(512)),
       RecipeArena::P("slice", B(true))},
      {a.W("table", "bert.module.embeddings.position_embeddings.weight")}, RecipeArena::Link(word));
  const auto ttype =
      a.AddNode("bert.ttype", "embedding.position",
                {RecipeArena::P("channels", I(128)), RecipeArena::P("positions", I(2)),
                 RecipeArena::P("constant_first", B(true))},
                {a.W("table", "bert.module.embeddings.token_type_embeddings.weight")},
                RecipeArena::Link(pos));
  const auto emb_ln = a.AddNode("bert.emb_ln", "norm.layer",
                                {RecipeArena::P("width", I(128)), RecipeArena::P("eps", R(1e-12)),
                                 RecipeArena::P("planes", B(true))},
                                {a.W("weight", "bert.module.embeddings.LayerNorm.weight"),
                                 a.W("bias", "bert.module.embeddings.LayerNorm.bias")},
                                RecipeArena::Link(ttype));
  std::string_view bert_cur =
      a.AddNode("bert.in_proj", "projection.spatial",
                {RecipeArena::P("in_channels", I(128)), RecipeArena::P("out_channels", I(768)),
                 RecipeArena::P("bias", B(true))},
                {a.W("weight", "bert.module.encoder.embedding_hidden_mapping_in.weight"),
                 a.W("bias", "bert.module.encoder.embedding_hidden_mapping_in.bias")},
                RecipeArena::Link(emb_ln));

  // 12 shared ALBERT layers (albert_layer_groups.0.albert_layers.0.*).
  const std::string base = "bert.module.encoder.albert_layer_groups.0.albert_layers.0";
  for (int layer = 0; layer < 12; ++layer) {
    const std::string p = std::format("bert.l{}", layer);
    const auto q =
        a.AddNode(p + ".q", "projection.spatial",
                  {RecipeArena::P("in_channels", I(768)), RecipeArena::P("out_channels", I(768)),
                   RecipeArena::P("bias", B(true))},
                  {a.W("weight", base + ".attention.query.weight"),
                   a.W("bias", base + ".attention.query.bias")},
                  RecipeArena::Link(bert_cur));
    const auto k = a.AddNode(
        p + ".k", "projection.spatial",
        {RecipeArena::P("in_channels", I(768)), RecipeArena::P("out_channels", I(768)),
         RecipeArena::P("bias", B(true))},
        {a.W("weight", base + ".attention.key.weight"), a.W("bias", base + ".attention.key.bias")},
        RecipeArena::Link(bert_cur));
    const auto v =
        a.AddNode(p + ".v", "projection.spatial",
                  {RecipeArena::P("in_channels", I(768)), RecipeArena::P("out_channels", I(768)),
                   RecipeArena::P("bias", B(true))},
                  {a.W("weight", base + ".attention.value.weight"),
                   a.W("bias", base + ".attention.value.bias")},
                  RecipeArena::Link(bert_cur));
    const auto qk = a.AddNode(p + ".qk", "concat.spatial", {RecipeArena::P("axis", I(2))}, {},
                              RecipeArena::Link(q), RecipeArena::Link(k));
    const auto qkv = a.AddNode(p + ".qkv", "concat.spatial", {RecipeArena::P("axis", I(2))}, {},
                               RecipeArena::Link(qk), RecipeArena::Link(v));
    const auto attn = a.AddNode(p + ".attn", "attention.spatial", {RecipeArena::P("heads", I(12))},
                                {}, RecipeArena::Link(qkv));
    const auto dense =
        a.AddNode(p + ".dense", "projection.spatial",
                  {RecipeArena::P("in_channels", I(768)), RecipeArena::P("out_channels", I(768)),
                   RecipeArena::P("bias", B(true))},
                  {a.W("weight", base + ".attention.dense.weight"),
                   a.W("bias", base + ".attention.dense.bias")},
                  RecipeArena::Link(attn));
    const auto r1 = a.AddNode(p + ".r1", "residual.spatial", {}, {}, RecipeArena::Link(bert_cur),
                              RecipeArena::Link(dense));
    const auto ln1 = a.AddNode(p + ".ln1", "norm.layer",
                               {RecipeArena::P("width", I(768)), RecipeArena::P("eps", R(1e-12)),
                                RecipeArena::P("planes", B(true))},
                               {a.W("weight", base + ".attention.LayerNorm.weight"),
                                a.W("bias", base + ".attention.LayerNorm.bias")},
                               RecipeArena::Link(r1));
    const auto ff1 =
        a.AddNode(p + ".ff1", "projection.spatial",
                  {RecipeArena::P("in_channels", I(768)), RecipeArena::P("out_channels", I(2048)),
                   RecipeArena::P("bias", B(true))},
                  {a.W("weight", base + ".ffn.weight"), a.W("bias", base + ".ffn.bias")},
                  RecipeArena::Link(ln1));
    const auto act =
        a.AddNode(p + ".act", "activation.elementwise",
                  {RecipeArena::P("activation", S("gelu_tanh"))}, {}, RecipeArena::Link(ff1));
    const auto ff2 = a.AddNode(
        p + ".ff2", "projection.spatial",
        {RecipeArena::P("in_channels", I(2048)), RecipeArena::P("out_channels", I(768)),
         RecipeArena::P("bias", B(true))},
        {a.W("weight", base + ".ffn_output.weight"), a.W("bias", base + ".ffn_output.bias")},
        RecipeArena::Link(act));
    const auto r2 = a.AddNode(p + ".r2", "residual.spatial", {}, {}, RecipeArena::Link(ln1),
                              RecipeArena::Link(ff2));
    bert_cur = a.AddNode(p + ".ln2", "norm.layer",
                         {RecipeArena::P("width", I(768)), RecipeArena::P("eps", R(1e-12)),
                          RecipeArena::P("planes", B(true))},
                         {a.W("weight", base + ".full_layer_layer_norm.weight"),
                          a.W("bias", base + ".full_layer_layer_norm.bias")},
                         RecipeArena::Link(r2));
  }

  const auto d_en = a.AddNode(
      "bert_enc", "projection.spatial",
      {RecipeArena::P("in_channels", I(768)), RecipeArena::P("out_channels", I(512)),
       RecipeArena::P("bias", B(true))},
      {a.W("weight", "bert_encoder.module.weight"), a.W("bias", "bert_encoder.module.bias")},
      RecipeArena::Link(bert_cur));
  const auto s_rep = a.AddNode("s_rep", "broadcast.sequence", {}, {}, RecipeArena::Port(0),
                               RecipeArena::Link(d_en));
  std::string_view d_cur = a.AddNode("dur.in", "concat.spatial", {RecipeArena::P("axis", I(2))}, {},
                                     RecipeArena::Link(d_en), RecipeArena::Link(s_rep));
  for (int i = 0; i < 3; ++i) {
    const std::string lwp = std::format("predictor.module.text_encoder.lstms.{}", 2 * i);
    const std::string awp = std::format("predictor.module.text_encoder.lstms.{}", (2 * i) + 1);
    const auto h =
        a.AddNode(std::format("dur.lstm{}", i), "lstm.sequence",
                  {RecipeArena::P("in_channels", I(640)), RecipeArena::P("hidden", I(256)),
                   RecipeArena::P("bidirectional", B(true))},
                  {a.W("weight_ih", lwp + ".weight_ih_l0"), a.W("weight_hh", lwp + ".weight_hh_l0"),
                   a.W("bias_ih", lwp + ".bias_ih_l0"), a.W("bias_hh", lwp + ".bias_hh_l0"),
                   a.W("weight_ih_reverse", lwp + ".weight_ih_l0_reverse"),
                   a.W("weight_hh_reverse", lwp + ".weight_hh_l0_reverse"),
                   a.W("bias_ih_reverse", lwp + ".bias_ih_l0_reverse"),
                   a.W("bias_hh_reverse", lwp + ".bias_hh_l0_reverse")},
                  RecipeArena::Link(d_cur));
    const auto ada =
        a.AddNode(std::format("dur.ada{}", i), "norm.adain",
                  {RecipeArena::P("channels", I(512)), RecipeArena::P("style_dim", I(128)),
                   RecipeArena::P("mode", S("layer")), RecipeArena::P("eps", R(1e-5))},
                  {a.W("weight", awp + ".fc.weight"), a.W("bias", awp + ".fc.bias")},
                  RecipeArena::Link(h), RecipeArena::Port(0));
    d_cur = a.AddNode(std::format("dur.cat{}", i), "concat.spatial", {RecipeArena::P("axis", I(2))},
                      {}, RecipeArena::Link(ada), RecipeArena::Link(s_rep));
  }

  const auto dur_lstm =
      a.AddNode("pred.lstm", "lstm.sequence",
                {RecipeArena::P("in_channels", I(640)), RecipeArena::P("hidden", I(256)),
                 RecipeArena::P("bidirectional", B(true))},
                {a.W("weight_ih", "predictor.module.lstm.weight_ih_l0"),
                 a.W("weight_hh", "predictor.module.lstm.weight_hh_l0"),
                 a.W("bias_ih", "predictor.module.lstm.bias_ih_l0"),
                 a.W("bias_hh", "predictor.module.lstm.bias_hh_l0"),
                 a.W("weight_ih_reverse", "predictor.module.lstm.weight_ih_l0_reverse"),
                 a.W("weight_hh_reverse", "predictor.module.lstm.weight_hh_l0_reverse"),
                 a.W("bias_ih_reverse", "predictor.module.lstm.bias_ih_l0_reverse"),
                 a.W("bias_hh_reverse", "predictor.module.lstm.bias_hh_l0_reverse")},
                RecipeArena::Link(d_cur));
  const auto dur_logits =
      a.AddNode("pred.dur", "projection.spatial",
                {RecipeArena::P("in_channels", I(512)), RecipeArena::P("out_channels", I(50)),
                 RecipeArena::P("bias", B(true))},
                {a.W("weight", "predictor.module.duration_proj.linear_layer.weight"),
                 a.W("bias", "predictor.module.duration_proj.linear_layer.bias")},
                RecipeArena::Link(dur_lstm));

  // Parallel TextEncoder branch.
  std::string_view te_cur =
      a.AddNode("te.emb", "lookup.codebook",
                {RecipeArena::P("codebooks", I(1)), RecipeArena::P("index", I(0)),
                 RecipeArena::P("entries", I(178)), RecipeArena::P("dim", I(512))},
                {a.W("table", "text_encoder.module.embedding.weight")}, RecipeArena::Input());
  for (int i = 0; i < 3; ++i) {
    const std::string cwp = std::format("text_encoder.module.cnn.{}.0", i);
    const std::string nwp = std::format("text_encoder.module.cnn.{}.1", i);
    const auto conv =
        a.AddNode(std::format("te.conv{}", i), "conv.sequence",
                  {RecipeArena::P("in_channels", I(512)), RecipeArena::P("out_channels", I(512)),
                   RecipeArena::P("kernel", I(5)), RecipeArena::P("stride", I(1)),
                   RecipeArena::P("padding", I(2)), RecipeArena::P("bias", B(true)),
                   RecipeArena::P("weight_norm", B(true))},
                  {a.W("kernel", cwp + ".weight_v"), a.W("bias", cwp + ".bias"),
                   a.W("weight_g", cwp + ".weight_g")},
                  RecipeArena::Link(te_cur));
    const auto ln = a.AddNode(std::format("te.ln{}", i), "norm.layer",
                              {RecipeArena::P("width", I(512)), RecipeArena::P("eps", R(1e-5)),
                               RecipeArena::P("planes", B(true))},
                              {a.W("weight", nwp + ".gamma"), a.W("bias", nwp + ".beta")},
                              RecipeArena::Link(conv));
    te_cur = a.AddNode(
        std::format("te.act{}", i), "activation.elementwise",
        {RecipeArena::P("activation", S("leaky_relu")), RecipeArena::P("negative_slope", R(0.2))},
        {}, RecipeArena::Link(ln));
  }
  const auto t_en =
      a.AddNode("te.lstm", "lstm.sequence",
                {RecipeArena::P("in_channels", I(512)), RecipeArena::P("hidden", I(256)),
                 RecipeArena::P("bidirectional", B(true))},
                {a.W("weight_ih", "text_encoder.module.lstm.weight_ih_l0"),
                 a.W("weight_hh", "text_encoder.module.lstm.weight_hh_l0"),
                 a.W("bias_ih", "text_encoder.module.lstm.bias_ih_l0"),
                 a.W("bias_hh", "text_encoder.module.lstm.bias_hh_l0"),
                 a.W("weight_ih_reverse", "text_encoder.module.lstm.weight_ih_l0_reverse"),
                 a.W("weight_hh_reverse", "text_encoder.module.lstm.weight_hh_l0_reverse"),
                 a.W("bias_ih_reverse", "text_encoder.module.lstm.bias_ih_l0_reverse"),
                 a.W("bias_hh_reverse", "text_encoder.module.lstm.bias_hh_l0_reverse")},
                RecipeArena::Link(te_cur));

  const auto dt = a.AddNode("out.dt", "concat.spatial", {RecipeArena::P("axis", I(2))}, {},
                            RecipeArena::Link(d_cur), RecipeArena::Link(t_en));
  a.AddNode("out.all", "concat.spatial", {RecipeArena::P("axis", I(2))}, {}, RecipeArena::Link(dt),
            RecipeArena::Link(dur_logits));

  a.ports = {RecipeSpatialOperand{
      .shape = {.width = I(1), .height = I(1), .channels = I(128), .images = I(1)},
      .encoding = format::Encoding::kF32}};
  a.outputs = {
      RecipeSpatialShape{.width = I(16), .height = I(1), .channels = I(1202), .images = I(1)}};
  static const RecipeSpatialOperand kPrimary{
      .shape = {.width = I(1), .height = I(16), .channels = I(1), .images = I(1)},
      .encoding = format::Encoding::kI32};
  static const StageRecipe kRecipe{.name = "predictor",
                                   .role = StageRole::kEncoder,
                                   .artifact = 0,
                                   .stream_width = I(1),
                                   .primary_input = kPrimary,
                                   .host_ports = a.ports,
                                   .steps = a.steps,
                                   .expected_outputs = a.outputs,
                                   .checks = kKokoroChecks};
  static constexpr std::array<std::string_view, 2> kIgnoredTensors{"bert.module.pooler.weight",
                                                                   "bert.module.pooler.bias"};
  static constexpr std::array<std::string_view, 7> kIgnoredPrefixes{
      "decoder.",
      "predictor.module.shared.",
      "predictor.module.F0.",
      "predictor.module.N.",
      "predictor.module.F0_proj.",
      "predictor.module.N_proj.",
      "voices.",
  };
  static const Mapping kMapping{.architecture = "kokoro_predictor",
                                .source_architectures = kSourceArchitectures,
                                .version = 1,
                                .pipeline = PipelineKind::kImage,
                                .role = StageRole::kEncoder,
                                .stage = "predictor",
                                .stage_recipe = &kRecipe,
                                .containers = kContainers,
                                .auxiliary = kAuxiliary,
                                .ignored_tensors = kIgnoredTensors,
                                .ignored_tensor_prefixes = kIgnoredPrefixes};
  return kMapping;
}

// ============================================================ Stage 1: Acoustic

const Mapping& BuildAcoustic() {
  static RecipeArena a;
  const auto en = a.AddNode(
      "en", "slice.spatial",
      {RecipeArena::P("axis", I(2)), RecipeArena::P("start", I(0)), RecipeArena::P("rows", I(640))},
      {}, RecipeArena::Input());
  const auto asr = a.AddNode("asr", "slice.spatial",
                             {RecipeArena::P("axis", I(2)), RecipeArena::P("start", I(640)),
                              RecipeArena::P("rows", I(512))},
                             {}, RecipeArena::Input());
  const auto shared =
      a.AddNode("shared", "lstm.sequence",
                {RecipeArena::P("in_channels", I(640)), RecipeArena::P("hidden", I(256)),
                 RecipeArena::P("bidirectional", B(true))},
                {a.W("weight_ih", "predictor.module.shared.weight_ih_l0"),
                 a.W("weight_hh", "predictor.module.shared.weight_hh_l0"),
                 a.W("bias_ih", "predictor.module.shared.bias_ih_l0"),
                 a.W("bias_hh", "predictor.module.shared.bias_hh_l0"),
                 a.W("weight_ih_reverse", "predictor.module.shared.weight_ih_l0_reverse"),
                 a.W("weight_hh_reverse", "predictor.module.shared.weight_hh_l0_reverse"),
                 a.W("bias_ih_reverse", "predictor.module.shared.bias_ih_l0_reverse"),
                 a.W("bias_hh_reverse", "predictor.module.shared.bias_hh_l0_reverse")},
                RecipeArena::Link(en));

  auto f0 = a.AddAdainResBlk1d("f0.0", "predictor.module.F0.0", shared, 0, 512, 512, false);
  f0 = a.AddAdainResBlk1d("f0.1", "predictor.module.F0.1", f0, 0, 512, 256, true);
  f0 = a.AddAdainResBlk1d("f0.2", "predictor.module.F0.2", f0, 0, 256, 256, false);
  const auto f0_pred =
      a.AddNode("f0.proj", "conv.sequence",
                {RecipeArena::P("in_channels", I(256)), RecipeArena::P("out_channels", I(1)),
                 RecipeArena::P("kernel", I(1)), RecipeArena::P("stride", I(1)),
                 RecipeArena::P("padding", I(0)), RecipeArena::P("bias", B(true))},
                {a.W("kernel", "predictor.module.F0_proj.weight"),
                 a.W("bias", "predictor.module.F0_proj.bias")},
                RecipeArena::Link(f0));

  auto nv = a.AddAdainResBlk1d("n.0", "predictor.module.N.0", shared, 0, 512, 512, false);
  nv = a.AddAdainResBlk1d("n.1", "predictor.module.N.1", nv, 0, 512, 256, true);
  nv = a.AddAdainResBlk1d("n.2", "predictor.module.N.2", nv, 0, 256, 256, false);
  const auto n_pred =
      a.AddNode("n.proj", "conv.sequence",
                {RecipeArena::P("in_channels", I(256)), RecipeArena::P("out_channels", I(1)),
                 RecipeArena::P("kernel", I(1)), RecipeArena::P("stride", I(1)),
                 RecipeArena::P("padding", I(0)), RecipeArena::P("bias", B(true))},
                {a.W("kernel", "predictor.module.N_proj.weight"),
                 a.W("bias", "predictor.module.N_proj.bias")},
                RecipeArena::Link(nv));

  const auto f0_ds = a.AddNode(
      "dec.f0_conv", "conv.sequence",
      {RecipeArena::P("in_channels", I(1)), RecipeArena::P("out_channels", I(1)),
       RecipeArena::P("kernel", I(3)), RecipeArena::P("stride", I(2)),
       RecipeArena::P("padding", I(1)), RecipeArena::P("bias", B(true)),
       RecipeArena::P("weight_norm", B(true))},
      {a.W("kernel", "decoder.module.F0_conv.weight_v"), a.W("bias", "decoder.module.F0_conv.bias"),
       a.W("weight_g", "decoder.module.F0_conv.weight_g")},
      RecipeArena::Link(f0_pred));
  const auto n_ds = a.AddNode(
      "dec.n_conv", "conv.sequence",
      {RecipeArena::P("in_channels", I(1)), RecipeArena::P("out_channels", I(1)),
       RecipeArena::P("kernel", I(3)), RecipeArena::P("stride", I(2)),
       RecipeArena::P("padding", I(1)), RecipeArena::P("bias", B(true)),
       RecipeArena::P("weight_norm", B(true))},
      {a.W("kernel", "decoder.module.N_conv.weight_v"), a.W("bias", "decoder.module.N_conv.bias"),
       a.W("weight_g", "decoder.module.N_conv.weight_g")},
      RecipeArena::Link(n_pred));
  const auto f0n = a.AddNode("dec.f0n", "concat.spatial", {RecipeArena::P("axis", I(2))}, {},
                             RecipeArena::Link(f0_ds), RecipeArena::Link(n_ds));
  const auto enc_in = a.AddNode("dec.enc_in", "concat.spatial", {RecipeArena::P("axis", I(2))}, {},
                                RecipeArena::Link(asr), RecipeArena::Link(f0n));
  auto x = a.AddAdainResBlk1d("dec.enc", "decoder.module.encode", enc_in, 1, 514, 1024, false);
  const auto asr_res =
      a.AddNode("dec.asr_res", "conv.sequence",
                {RecipeArena::P("in_channels", I(512)), RecipeArena::P("out_channels", I(64)),
                 RecipeArena::P("kernel", I(1)), RecipeArena::P("stride", I(1)),
                 RecipeArena::P("padding", I(0)), RecipeArena::P("bias", B(true)),
                 RecipeArena::P("weight_norm", B(true))},
                {a.W("kernel", "decoder.module.asr_res.0.weight_v"),
                 a.W("bias", "decoder.module.asr_res.0.bias"),
                 a.W("weight_g", "decoder.module.asr_res.0.weight_g")},
                RecipeArena::Link(asr));
  const auto skip = a.AddNode("dec.skip", "concat.spatial", {RecipeArena::P("axis", I(2))}, {},
                              RecipeArena::Link(asr_res), RecipeArena::Link(f0n));
  for (int i = 0; i < 4; ++i) {
    const auto cat =
        a.AddNode(std::format("dec.cat{}", i), "concat.spatial", {RecipeArena::P("axis", I(2))}, {},
                  RecipeArena::Link(x), RecipeArena::Link(skip));
    x = a.AddAdainResBlk1d(std::format("dec.d{}", i), std::format("decoder.module.decode.{}", i),
                           cat, 1, 1090, i == 3 ? 512 : 1024, i == 3);
  }
  a.AddNode("out.all", "concat.spatial", {RecipeArena::P("axis", I(2))}, {}, RecipeArena::Link(x),
            RecipeArena::Link(f0_pred));

  a.ports = {
      RecipeSpatialOperand{
          .shape = {.width = I(1), .height = I(1), .channels = I(128), .images = I(1)},
          .encoding = format::Encoding::kF32},
      RecipeSpatialOperand{
          .shape = {.width = I(1), .height = I(1), .channels = I(128), .images = I(1)},
          .encoding = format::Encoding::kF32},
  };
  a.outputs = {
      RecipeSpatialShape{.width = I(16), .height = I(1), .channels = I(513), .images = I(1)}};
  static const RecipeSpatialOperand kPrimary{
      .shape = {.width = I(8), .height = I(1), .channels = I(1152), .images = I(1)},
      .encoding = format::Encoding::kF32};
  static const StageRecipe kRecipe{.name = "acoustic",
                                   .role = StageRole::kEncoder,
                                   .artifact = 0,
                                   .stream_width = I(1152),
                                   .primary_input = kPrimary,
                                   .host_ports = a.ports,
                                   .steps = a.steps,
                                   .expected_outputs = a.outputs,
                                   .checks = kKokoroChecks};
  static constexpr std::array<std::string_view, 8> kIgnoredPrefixes{
      "bert.",
      "bert_encoder.",
      "text_encoder.",
      "predictor.module.text_encoder.",
      "predictor.module.lstm.",
      "predictor.module.duration_proj.",
      "decoder.module.generator.",
      "voices.",
  };
  static const Mapping kMapping{.architecture = "kokoro_acoustic",
                                .source_architectures = kSourceArchitectures,
                                .version = 1,
                                .pipeline = PipelineKind::kImage,
                                .role = StageRole::kEncoder,
                                .stage = "acoustic",
                                .stage_recipe = &kRecipe,
                                .containers = kContainers,
                                .auxiliary = kAuxiliary,
                                .ignored_tensor_prefixes = kIgnoredPrefixes};
  return kMapping;
}

// ============================================================ Stage 2: Source

const Mapping& BuildSource() {
  static RecipeArena a;
  const auto lin =
      a.AddNode("src.lin", "projection.spatial",
                {RecipeArena::P("in_channels", I(9)), RecipeArena::P("out_channels", I(1)),
                 RecipeArena::P("bias", B(true))},
                {a.W("weight", "decoder.module.generator.m_source.l_linear.weight"),
                 a.W("bias", "decoder.module.generator.m_source.l_linear.bias")},
                RecipeArena::Input());
  a.AddNode("src.tanh", "activation.elementwise", {RecipeArena::P("activation", S("tanh"))}, {},
            RecipeArena::Link(lin));

  a.outputs = {
      RecipeSpatialShape{.width = I(600), .height = I(1), .channels = I(1), .images = I(1)}};
  static const RecipeSpatialOperand kPrimary{
      .shape = {.width = I(600), .height = I(1), .channels = I(9), .images = I(1)},
      .encoding = format::Encoding::kF32};
  static const StageRecipe kRecipe{.name = "source",
                                   .role = StageRole::kEncoder,
                                   .artifact = 0,
                                   .stream_width = I(9),
                                   .primary_input = kPrimary,
                                   .steps = a.steps,
                                   .expected_outputs = a.outputs,
                                   .checks = kKokoroChecks};
  static constexpr std::array<std::string_view, 14> kIgnoredPrefixes{
      "bert.",
      "bert_encoder.",
      "text_encoder.",
      "predictor.",
      "decoder.module.decode.",
      "decoder.module.encode.",
      "decoder.module.F0_conv.",
      "decoder.module.N_conv.",
      "decoder.module.asr_res.",
      "decoder.module.generator.noise_convs.",
      "decoder.module.generator.noise_res.",
      "decoder.module.generator.ups.",
      "decoder.module.generator.resblocks.",
      "voices.",
  };
  static constexpr std::array<std::string_view, 3> kIgnoredTensors{
      "decoder.module.generator.conv_post.bias",
      "decoder.module.generator.conv_post.weight_g",
      "decoder.module.generator.conv_post.weight_v",
  };
  static const Mapping kMapping{.architecture = "kokoro_source",
                                .source_architectures = kSourceArchitectures,
                                .version = 1,
                                .pipeline = PipelineKind::kImage,
                                .role = StageRole::kEncoder,
                                .stage = "source",
                                .stage_recipe = &kRecipe,
                                .containers = kContainers,
                                .auxiliary = kAuxiliary,
                                .ignored_tensors = kIgnoredTensors,
                                .ignored_tensor_prefixes = kIgnoredPrefixes};
  return kMapping;
}

// ============================================================ Stage 3: Generator

const Mapping& BuildGenerator() {
  static RecipeArena a;
  // Upsample stage 0: rate=10, k=20, pad=5, 512 -> 256.
  const auto lr0 = a.AddNode(
      "g.lr0", "activation.elementwise",
      {RecipeArena::P("activation", S("leaky_relu")), RecipeArena::P("negative_slope", R(0.1))}, {},
      RecipeArena::Input());
  const auto nc0 =
      a.AddNode("g.nc0", "conv.sequence",
                {RecipeArena::P("in_channels", I(22)), RecipeArena::P("out_channels", I(256)),
                 RecipeArena::P("kernel", I(12)), RecipeArena::P("stride", I(6)),
                 RecipeArena::P("padding", I(3)), RecipeArena::P("bias", B(true))},
                {a.W("kernel", "decoder.module.generator.noise_convs.0.weight"),
                 a.W("bias", "decoder.module.generator.noise_convs.0.bias")},
                RecipeArena::Port(1));
  const auto nr0 =
      a.AddAdaINResBlock1("g.nr0", "decoder.module.generator.noise_res.0", nc0, 0, 256, 7);
  const auto up0 =
      a.AddNode("g.up0", "conv.transpose",
                {RecipeArena::P("in_channels", I(512)), RecipeArena::P("out_channels", I(256)),
                 RecipeArena::P("kernel", I(20)), RecipeArena::P("stride", I(10)),
                 RecipeArena::P("padding", I(5)), RecipeArena::P("bias", B(true)),
                 RecipeArena::P("weight_norm", B(true))},
                {a.W("kernel", "decoder.module.generator.ups.0.weight_v"),
                 a.W("bias", "decoder.module.generator.ups.0.bias"),
                 a.W("weight_g", "decoder.module.generator.ups.0.weight_g")},
                RecipeArena::Link(lr0));
  const auto x0 =
      a.AddNode("g.x0", "residual.spatial", {}, {}, RecipeArena::Link(up0), RecipeArena::Link(nr0));
  const auto rb0 =
      a.AddAdaINResBlock1("g.rb0", "decoder.module.generator.resblocks.0", x0, 0, 256, 3);
  const auto rb1 =
      a.AddAdaINResBlock1("g.rb1", "decoder.module.generator.resblocks.1", x0, 0, 256, 7);
  const auto rb2 =
      a.AddAdaINResBlock1("g.rb2", "decoder.module.generator.resblocks.2", x0, 0, 256, 11);
  const auto s01 = a.AddNode("g.s01", "residual.spatial", {}, {}, RecipeArena::Link(rb0),
                             RecipeArena::Link(rb1));
  const auto s02 = a.AddNode("g.s02", "residual.spatial", {}, {}, RecipeArena::Link(s01),
                             RecipeArena::Link(rb2));
  const auto avg0 =
      a.AddNode("g.avg0", "affine.scalar",
                {RecipeArena::P("scale", R(1.0 / 3.0)), RecipeArena::P("bias", R(0.0))}, {},
                RecipeArena::Link(s02));

  // Upsample stage 1: rate=6, k=12, pad=3, 256 -> 128, then ReflectionPad1d((1, 0)).
  const auto lr1 = a.AddNode(
      "g.lr1", "activation.elementwise",
      {RecipeArena::P("activation", S("leaky_relu")), RecipeArena::P("negative_slope", R(0.1))}, {},
      RecipeArena::Link(avg0));
  const auto nc1 =
      a.AddNode("g.nc1", "conv.sequence",
                {RecipeArena::P("in_channels", I(22)), RecipeArena::P("out_channels", I(128)),
                 RecipeArena::P("kernel", I(1)), RecipeArena::P("stride", I(1)),
                 RecipeArena::P("padding", I(0)), RecipeArena::P("bias", B(true))},
                {a.W("kernel", "decoder.module.generator.noise_convs.1.weight"),
                 a.W("bias", "decoder.module.generator.noise_convs.1.bias")},
                RecipeArena::Port(1));
  const auto nr1 =
      a.AddAdaINResBlock1("g.nr1", "decoder.module.generator.noise_res.1", nc1, 0, 128, 11);
  const auto up1 =
      a.AddNode("g.up1", "conv.transpose",
                {RecipeArena::P("in_channels", I(256)), RecipeArena::P("out_channels", I(128)),
                 RecipeArena::P("kernel", I(12)), RecipeArena::P("stride", I(6)),
                 RecipeArena::P("padding", I(3)), RecipeArena::P("bias", B(true)),
                 RecipeArena::P("weight_norm", B(true))},
                {a.W("kernel", "decoder.module.generator.ups.1.weight_v"),
                 a.W("bias", "decoder.module.generator.ups.1.bias"),
                 a.W("weight_g", "decoder.module.generator.ups.1.weight_g")},
                RecipeArena::Link(lr1));
  const auto pad1 = a.AddNode("g.pad1", "pad.sequence",
                              {RecipeArena::P("left", I(1)), RecipeArena::P("right", I(0)),
                               RecipeArena::P("mode", S("reflect"))},
                              {}, RecipeArena::Link(up1));
  const auto x1 = a.AddNode("g.x1", "residual.spatial", {}, {}, RecipeArena::Link(pad1),
                            RecipeArena::Link(nr1));
  const auto rb3 =
      a.AddAdaINResBlock1("g.rb3", "decoder.module.generator.resblocks.3", x1, 0, 128, 3);
  const auto rb4 =
      a.AddAdaINResBlock1("g.rb4", "decoder.module.generator.resblocks.4", x1, 0, 128, 7);
  const auto rb5 =
      a.AddAdaINResBlock1("g.rb5", "decoder.module.generator.resblocks.5", x1, 0, 128, 11);
  const auto s11 = a.AddNode("g.s11", "residual.spatial", {}, {}, RecipeArena::Link(rb3),
                             RecipeArena::Link(rb4));
  const auto s12 = a.AddNode("g.s12", "residual.spatial", {}, {}, RecipeArena::Link(s11),
                             RecipeArena::Link(rb5));
  const auto avg1 =
      a.AddNode("g.avg1", "affine.scalar",
                {RecipeArena::P("scale", R(1.0 / 3.0)), RecipeArena::P("bias", R(0.0))}, {},
                RecipeArena::Link(s12));

  // Final leaky_relu(0.01) -> conv_post -> signal.istft.
  const auto lr_post = a.AddNode(
      "g.lr_post", "activation.elementwise",
      {RecipeArena::P("activation", S("leaky_relu")), RecipeArena::P("negative_slope", R(0.01))},
      {}, RecipeArena::Link(avg1));
  const auto post =
      a.AddNode("g.post", "conv.sequence",
                {RecipeArena::P("in_channels", I(128)), RecipeArena::P("out_channels", I(22)),
                 RecipeArena::P("kernel", I(7)), RecipeArena::P("stride", I(1)),
                 RecipeArena::P("padding", I(3)), RecipeArena::P("bias", B(true)),
                 RecipeArena::P("weight_norm", B(true))},
                {a.W("kernel", "decoder.module.generator.conv_post.weight_v"),
                 a.W("bias", "decoder.module.generator.conv_post.bias"),
                 a.W("weight_g", "decoder.module.generator.conv_post.weight_g")},
                RecipeArena::Link(lr_post));
  a.AddNode("g.istft", "signal.istft",
            {RecipeArena::P("n_fft", I(20)), RecipeArena::P("hop", I(5)),
             RecipeArena::P("mode", S("exp_sin"))},
            {}, RecipeArena::Link(post), RecipeArena::Port(2));

  // Nominal F = 1 -> 2F = 2, 120F + 1 = 121, 600F = 600, istft packed = 440 + 400 + 600 = 1440.
  a.ports = {
      RecipeSpatialOperand{
          .shape = {.width = I(1), .height = I(1), .channels = I(128), .images = I(1)},
          .encoding = format::Encoding::kF32},
      RecipeSpatialOperand{
          .shape = {.width = I(121), .height = I(1), .channels = I(22), .images = I(1)},
          .encoding = format::Encoding::kF32},
      RecipeSpatialOperand{
          .shape = {.width = I(1440), .height = I(1), .channels = I(1), .images = I(1)},
          .encoding = format::Encoding::kF32},
  };
  a.outputs = {
      RecipeSpatialShape{.width = I(600), .height = I(1), .channels = I(1), .images = I(1)}};
  static const RecipeSpatialOperand kPrimary{
      .shape = {.width = I(2), .height = I(1), .channels = I(512), .images = I(1)},
      .encoding = format::Encoding::kF32};
  static const StageRecipe kRecipe{.name = "generator",
                                   .role = StageRole::kEncoder,
                                   .artifact = 0,
                                   .stream_width = I(512),
                                   .primary_input = kPrimary,
                                   .host_ports = a.ports,
                                   .steps = a.steps,
                                   .expected_outputs = a.outputs,
                                   .checks = kKokoroChecks};
  static constexpr std::array<std::string_view, 11> kIgnoredPrefixes{
      "bert.",
      "bert_encoder.",
      "text_encoder.",
      "predictor.",
      "decoder.module.decode.",
      "decoder.module.encode.",
      "decoder.module.F0_conv.",
      "decoder.module.N_conv.",
      "decoder.module.asr_res.",
      "decoder.module.generator.m_source.",
      "voices.",
  };
  static const Mapping kMapping{.architecture = "kokoro_generator",
                                .source_architectures = kSourceArchitectures,
                                .version = 1,
                                .pipeline = PipelineKind::kImage,
                                .role = StageRole::kEncoder,
                                .stage = "generator",
                                .stage_recipe = &kRecipe,
                                .containers = kContainers,
                                .auxiliary = kAuxiliary,
                                .ignored_tensor_prefixes = kIgnoredPrefixes};
  return kMapping;
}

}  // namespace

const Mapping& KokoroPredictorMapping() { return BuildPredictor(); }
const Mapping& KokoroAcousticMapping() { return BuildAcoustic(); }
const Mapping& KokoroSourceMapping() { return BuildSource(); }
const Mapping& KokoroGeneratorMapping() { return BuildGenerator(); }

}  // namespace llmp::spec::mappings
