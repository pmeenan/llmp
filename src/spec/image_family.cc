// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/image_family.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "spec/expr.h"
#include "spec/mappings/flux2_klein.h"
#include "spec/mappings/ideogram4.h"
#include "spec/mappings/ltx25.h"
#include "spec/mappings/ming_image.h"
#include "spec/mappings/minimax_h3.h"
#include "spec/mappings/qwen_image.h"

namespace llmp::spec {
namespace {

std::unexpected<std::string> Refused(std::string why) {
  return std::unexpected("image family: " + std::move(why));
}

// ------------------------------------------------------------------ schema

enum class Type : std::uint8_t { kInt, kReal, kInts, kReals };

// A family parameter: its kind, name and type; a number's (and each list
// member's) range, and a list's length range.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them triggers -Werror=missing-field-initializers
// in designated initializers.
struct Schema {
  std::string_view kind{};
  std::string_view param{};
  Type type = Type::kInt;
  double least = 0.0;
  double most = 0.0;
  std::size_t shortest = 0;
  std::size_t longest = 0;
  bool positive = false;  // a real above 0 (`least` 0)
  bool optional = false;
};
// NOLINTEND(readability-redundant-member-init)

constexpr double kBig = 1e12;
constexpr double kWide = static_cast<double>(std::uint32_t{1} << 24U);

constexpr std::array kSchema{
    // The text encoder's transformer.
    Schema{kImageTextKind, "layers", Type::kInt, 1, 4096},
    Schema{kImageTextKind, "width", Type::kInt, 1, kWide},
    Schema{kImageTextKind, "heads", Type::kInt, 1, 4096},
    Schema{kImageTextKind, "kv_heads", Type::kInt, 1, 4096},
    Schema{kImageTextKind, "head_dim", Type::kInt, 2, 4096},
    Schema{kImageTextKind, "ffn", Type::kInt, 1, kWide},
    Schema{kImageTextKind, "vocab", Type::kInt, 1, kWide},
    Schema{kImageTextKind, "rms_eps", Type::kReal, 0, 1, 0, 0, true},
    Schema{kImageTextKind, "rope_theta", Type::kReal, 1, kBig},
    Schema{kImageTextKind, "max_sequence_length", Type::kInt, 0, 65536, 0, 0, false, true},
    Schema{kImageTextKind, "pad_token_id", Type::kInt, 0, kWide, 0, 0, false, true},
    Schema{kImageTextKind, "hidden_layer_stride", Type::kInt, 1, 4096, 0, 0, false, true},
    Schema{kImageTextKind, "hidden_layer_count", Type::kInt, 1, 64, 0, 0, false, true},
    Schema{kImageTextKind, "hidden_layer_first", Type::kInt, 1, 4096, 0, 0, false, true},
    Schema{kImageTextKind, "hidden_layer_last", Type::kInt, 1, 4096, 0, 0, false, true},
    Schema{kImageTextKind, "hidden_layer_interleave", Type::kInt, 0, 1, 0, 0, false, true},
    // Optional connector transformer (e.g., Ming-Image's Qwen2 connector).
    Schema{kImageConnectorKind, "layers", Type::kInt, 1, 4096},
    Schema{kImageConnectorKind, "width", Type::kInt, 1, kWide},
    Schema{kImageConnectorKind, "heads", Type::kInt, 1, 4096},
    Schema{kImageConnectorKind, "kv_heads", Type::kInt, 1, 4096},
    Schema{kImageConnectorKind, "head_dim", Type::kInt, 2, 4096},
    Schema{kImageConnectorKind, "ffn", Type::kInt, 1, kWide},
    Schema{kImageConnectorKind, "rms_eps", Type::kReal, 0, 1, 0, 0, true},
    Schema{kImageConnectorKind, "rope_theta", Type::kReal, 1, kBig},
    // Optional conditioning MLP (e.g., Ming-Image's query tokens + directvlm/connector MLPs).
    Schema{kImageMlpKind, "query_tokens", Type::kInt, 1, 65536},
    Schema{kImageMlpKind, "diffusion_c_input_dim", Type::kInt, 1, kWide},
    Schema{kImageMlpKind, "diffusion_inner_dim", Type::kInt, 1, kWide},
    // The flow transformer.
    Schema{kImageFlowKind, "blocks", Type::kInt, 1, 4096},
    Schema{kImageFlowKind, "single_blocks", Type::kInt, 0, 4096, 0, 0, false, true},
    Schema{kImageFlowKind, "heads", Type::kInt, 1, 4096},
    Schema{kImageFlowKind, "head_dim", Type::kInt, 2, 4096},
    Schema{kImageFlowKind, "mlp_ratio", Type::kInt, 1, 64, 0, 0, false, true},
    Schema{kImageFlowKind, "mlp_width", Type::kInt, 1, kWide, 0, 0, false, true},
    Schema{kImageFlowKind, "adaln_dim", Type::kInt, 1, 65536, 0, 0, false, true},
    Schema{kImageFlowKind, "in_channels", Type::kInt, 1, 65536},
    Schema{kImageFlowKind, "out_channels", Type::kInt, 1, 65536},
    Schema{kImageFlowKind, "context", Type::kInt, 1, kWide},
    Schema{kImageFlowKind, "timestep_dim", Type::kInt, 2, 65536},
    Schema{kImageFlowKind, "rope_axes", Type::kInts, 2, 4096, 3, 4},
    Schema{kImageFlowKind, "rope_theta", Type::kReal, 1, kBig},
    Schema{kImageFlowKind, "eps", Type::kReal, 0, 1, 0, 0, true},
    Schema{kImageFlowKind, "timestep_divisor", Type::kReal, 1, kBig},
    Schema{kImageFlowKind, "timestep_scale", Type::kReal, 1, kBig},
    Schema{kImageFlowKind, "timestep_period", Type::kReal, 2, kBig},
    Schema{kImageFlowKind, "patch_size", Type::kInt, 1, 64, 0, 0, false, true},
    Schema{kImageFlowKind, "hidden_size", Type::kInt, 1, kWide, 0, 0, false, true},
    Schema{kImageFlowKind, "ffn_dim", Type::kInt, 1, kWide, 0, 0, false, true},
    Schema{kImageFlowKind, "refiner_layers", Type::kInt, 0, 64, 0, 0, false, true},
    Schema{kImageFlowKind, "audio_in_channels", Type::kInt, 0, 65536, 0, 0, false, true},
    Schema{kImageFlowKind, "time_embed_dim", Type::kInt, 1, 65536, 0, 0, false, true},
    // Optional unconditional flow transformer (asymmetric CFG, e.g. Ideogram 4).
    Schema{kImageUncondFlowKind, "blocks", Type::kInt, 1, 4096},
    // The flow-matching schedule.
    Schema{kImageScheduleKind, "train_timesteps", Type::kInt, 1, kWide},
    Schema{kImageScheduleKind, "base_image_seq_len", Type::kInt, 1, kWide},
    Schema{kImageScheduleKind, "max_image_seq_len", Type::kInt, 1, kWide},
    Schema{kImageScheduleKind, "base_shift", Type::kReal, -1024, 1024},
    Schema{kImageScheduleKind, "max_shift", Type::kReal, -1024, 1024},
    Schema{kImageScheduleKind, "shift_terminal", Type::kReal, 0, 1, 0, 0, false, true},
    Schema{kImageScheduleKind, "empirical_mu", Type::kInt, 0, 1, 0, 0, false, true},
    Schema{kImageScheduleKind, "audio_shift", Type::kReal, -1024, 1024, 0, 0, false, true},
    // The VAE's decoder.
    Schema{kImageVaeKind, "z_dim", Type::kInt, 1, 65536},
    Schema{kImageVaeKind, "base", Type::kInt, 1, 65536, 0, 0, false, true},
    Schema{kImageVaeKind, "dim_mult", Type::kInts, 1, 64, 2, 16, false, true},
    Schema{kImageVaeKind, "block_out_channels", Type::kInts, 1, 65536, 2, 16, false, true},
    Schema{kImageVaeKind, "res_blocks", Type::kInt, 0, 64},
    Schema{kImageVaeKind, "temporal_upsample", Type::kInts, 0, 1, 1, 16, false, true},
    Schema{kImageVaeKind, "out_channels", Type::kInt, 1, 64},
    Schema{kImageVaeKind, "spatial_factor", Type::kInt, 1, 1024},
    Schema{kImageVaeKind, "patch_size", Type::kInt, 1, 16, 0, 0, false, true},
    Schema{kImageVaeKind, "norm_groups", Type::kInt, 1, 4096, 0, 0, false, true},
    Schema{kImageVaeKind, "batch_norm_eps", Type::kReal, 0, 1, 0, 0, true, true},
    Schema{kImageVaeKind, "latents_mean", Type::kReals, -kBig, kBig, 1, 65536, false, true},
    Schema{kImageVaeKind, "latents_std", Type::kReals, 0, kBig, 1, 65536, true, true},
    Schema{kImageVaeKind, "scaling_factor", Type::kReal, 0, kBig, 0, 0, true, true},
    Schema{kImageVaeKind, "decoder_num_layers", Type::kInt, 1, 256, 0, 0, false, true},
    Schema{kImageVaeKind, "decoder_num_heads", Type::kInt, 1, 4096, 0, 0, false, true},
    Schema{kImageVaeKind, "decoder_head_dim", Type::kInt, 2, 4096, 0, 0, false, true},
    Schema{kImageVaeKind, "decoder_register_tokens", Type::kInt, 0, 256, 0, 0, false, true},
    Schema{kImageVaeKind, "decoder_ffn_mult", Type::kInt, 1, 64, 0, 0, false, true},
    Schema{kImageVaeKind, "decoder_rope_theta", Type::kReal, 1, kBig, 0, 0, false, true},
    Schema{kImageVaeKind, "decoder_rope_dim_ratio", Type::kReal, 0, 1, 0, 0, true, true},
    Schema{kImageVaeKind, "decoder_norm_eps", Type::kReal, 0, 1, 0, 0, true, true},
    Schema{kImageVaeKind, "temporal_factor", Type::kInt, 1, 64, 0, 0, false, true},
    Schema{kImageVaeKind, "clip_length", Type::kInt, 1, 1024, 0, 0, false, true},
    Schema{kImageVaeKind, "token_drop", Type::kInt, 0, 256, 0, 0, false, true},
};

bool KnownKind(std::string_view kind) {
  return std::ranges::contains(kSchema, kind, &Schema::kind);
}

// A number within the schema's range.
bool InRange(const Schema& s, double v) {
  return std::isfinite(v) && v >= s.least && v <= s.most && (!s.positive || v > 0);
}

// A value read as the schema's type, checked; nullopt where it is not.
std::optional<ParamValue> Typed(const Schema& s, const ParamValue& v) {
  switch (s.type) {
    case Type::kInt: {
      double d = 0;
      if (const auto* i = std::get_if<std::int64_t>(&v))
        d = static_cast<double>(*i);
      else if (const auto* r = std::get_if<double>(&v); r && std::trunc(*r) == *r)
        d = *r;
      else
        return std::nullopt;
      if (!InRange(s, d)) return std::nullopt;
      return ParamValue(static_cast<std::int64_t>(d));
    }
    case Type::kReal: {
      double d = 0;
      if (const auto* i = std::get_if<std::int64_t>(&v))
        d = static_cast<double>(*i);
      else if (const auto* r = std::get_if<double>(&v))
        d = *r;
      else
        return std::nullopt;
      if (!InRange(s, d)) return std::nullopt;
      return ParamValue(d);
    }
    case Type::kInts: {
      const auto* list = std::get_if<std::vector<std::int64_t>>(&v);
      if (!list || list->size() < s.shortest || list->size() > s.longest) return std::nullopt;
      std::vector<std::int64_t> out = *list;
      for (const auto i : out)
        if (!InRange(s, static_cast<double>(i))) return std::nullopt;
      return ParamValue(std::move(out));
    }
    case Type::kReals: {
      std::vector<double> out;
      if (const auto* reals = std::get_if<std::vector<double>>(&v))
        out = *reals;
      else if (const auto* ints = std::get_if<std::vector<std::int64_t>>(&v))
        for (const auto i : *ints) out.push_back(static_cast<double>(i));
      else
        return std::nullopt;
      if (out.size() < s.shortest || out.size() > s.longest) return std::nullopt;
      for (const auto d : out)
        if (!InRange(s, d)) return std::nullopt;
      return ParamValue(std::move(out));
    }
  }
  return std::nullopt;
}

const ParamValue* ValueOf(std::span<const SourceValue> values, std::string_view key) {
  const auto found = std::ranges::find(values, key, &SourceValue::key);
  return found == values.end() ? nullptr : &found->value;
}

// A real as the float its shortest decimal names (what a compiled float
// literal of that decimal is), not the double rounded again.
float ToFloat(double d) {
  std::array<char, 64> text{};
  const auto written = std::to_chars(text.data(), text.data() + text.size(), d);
  float out = 0.0f;
  const auto read = std::from_chars(text.data(), written.ptr, out);
  return read.ec == std::errc() ? out : static_cast<float>(d);
}

// A stage's stream width: its family's (the first kind's).
std::uint64_t WidthOf(const Stage& stage, const model::ImageProfile& p) {
  const auto& kind = stage.layers.front().components.front().kind;
  if (kind == kImageTextKind) return p.text.width;
  if (kind == kImageConnectorKind) return p.connector.width;
  if (kind == kImageMlpKind) return p.text.width;
  if (kind == kImageFlowKind || kind == kImageUncondFlowKind) return p.denoiser.width;
  return p.vae.PackedChannels();
}

std::string_view WhereOf(const ImageParamRule& r) {
  if (!r.role.empty()) return r.role;
  if (!r.file.empty()) return r.file;
  return "a constant";
}

// The first source key a rule's value reads (for a refusal's text).
std::string_view FirstKey(const Expr& value) {
  std::string_view key;
  [[maybe_unused]] const auto visited =
      VisitExpr(value, [&](const Expr& e) -> std::expected<void, std::string> {
        if (key.empty() && e.kind == ExprKind::kValue) key = e.name;
        return {};
      });
  return key;
}

// An environment without values (a constant's).
class NoValues final : public Env {
 public:
  std::expected<Datum, std::string> Value(std::string_view /*name*/) const override {
    return Datum();
  }
};

std::expected<model::ImageProfile, std::string> ProfileOf(const ModelSpec& spec,
                                                          const ImageMapping& mapping, bool widths);

}  // namespace

// ----------------------------------------------------------------- mappings

std::span<const ImageMapping* const> ImageMappings() {
  static const std::array<const ImageMapping*, 6> kAll{
      &mappings::QwenImage21Mapping(), &mappings::MingImageMapping(),
      &mappings::Flux2KleinMapping(),  &mappings::Ideogram4Mapping(),
      &mappings::Ltx25Mapping(),       &mappings::MiniMaxH3Mapping(),
  };
  return kAll;
}

const ImageMapping* FindImageMapping(std::string_view architecture) {
  for (const ImageMapping* m : ImageMappings())
    if (m->architecture == architecture) return m;
  return nullptr;
}

ComponentImport ImportOf(const ImageComponentRule& rule) {
  if (rule.mapping == nullptr)
    return {.recipe = rule.recipe,
            .ignored_tensors = rule.ignored_tensors,
            .ignored_tensor_prefixes = rule.ignored_tensor_prefixes,
            .auxiliary = rule.auxiliary,
            .null_keys = rule.null_keys};
  const Mapping& m = rule.mapping();
  return {.recipe = m.stage_recipe,
          .ignored_tensors = m.ignored_tensors,
          .ignored_tensor_prefixes = m.ignored_tensor_prefixes,
          .auxiliary = m.auxiliary,
          .null_keys = m.null_semantics};
}

std::expected<void, std::string> ValidateImageMapping(const ImageMapping& m) {
  if (m.architecture.empty() || m.components.empty() || m.components.size() > kMaxStages)
    return Refused("an architecture and one to sixteen components");
  for (std::size_t i = 0; i < m.components.size(); ++i) {
    const auto& c = m.components[i];
    if (c.role.empty() || !IsSourceKey(c.role) || c.stage.empty() || c.kinds.empty() ||
        c.architectures.empty() || c.containers.empty() ||
        (i > 0 && !(m.components[i - 1].role < c.role)))
      return Refused(
          std::format("component {}: a role, a stage, kinds, architectures and containers, "
                      "sorted by role",
                      i));
    for (std::size_t j = 0; j < c.containers.size(); ++j)
      if (c.containers[j].empty() || std::ranges::find(c.containers, c.containers[j]) !=
                                         c.containers.begin() + static_cast<std::ptrdiff_t>(j))
        return Refused(std::format("{}: nonempty unique component containers", c.role));
    for (const auto kind : c.kinds)
      if (!KnownKind(kind)) return Refused(std::format("{}: an unknown kind {}", c.role, kind));
    if (c.mapping != nullptr) {
      // A configured component mapping's import: its own rules, none here.
      const Mapping& component = c.mapping();
      if (c.recipe != nullptr || !c.ignored_tensors.empty() || !c.ignored_tensor_prefixes.empty() ||
          !c.auxiliary.empty() || !c.null_keys.empty() || component.stage_recipe == nullptr ||
          component.stage_recipe->role != c.stage_role ||
          component.pipeline != PipelineKind::kImage)
        return Refused(
            std::format("{}: a configured component mapping and rules of its own", c.role));
      if (auto valid = ValidateMapping(component); !valid)
        return Refused(std::format("{}: {}", c.role, valid.error()));
    }
    for (const auto ignored : c.ignored_tensors) {
      // At most one "{layer}", with a source key around it.
      std::string text(ignored);
      if (const auto at = text.find(kLayerField); at != std::string::npos)
        text.replace(at, kLayerField.size(), "0");
      if (ignored.empty() || text.contains('{') || !IsSourceKey(text))
        return Refused(std::format("{}: an ignored tensor name that is not a source key", c.role));
    }
    for (const auto prefix : c.ignored_tensor_prefixes)
      if (!IsSourceKey(prefix) || !prefix.ends_with('.'))
        return Refused(std::format("{}: an ignored tensor prefix that is not a key's", c.role));
    for (const auto& aux : c.auxiliary)
      if (!IsSourceKey(aux.prefix) || aux.reason.empty() || !aux.equals_tensor.empty())
        return Refused(std::format("{}: an invalid configuration key classification", c.role));
    for (const auto key : c.null_keys)
      if (!IsSourceKey(key)) return Refused(std::format("{}: an invalid null key", c.role));
  }
  if (m.host_inputs.empty()) return Refused("declared image host inputs");
  for (std::size_t i = 0; i < m.host_inputs.size(); ++i) {
    const auto& input = m.host_inputs[i];
    if (input.stage >= m.components.size() ||
        static_cast<unsigned>(input.value) >
            static_cast<unsigned>(ImageInputValue::kEulerDeltaUncond))
      return Refused("an image host input's stage or semantic value");
    for (std::size_t j = 0; j < i; ++j)
      if (m.host_inputs[j].stage == input.stage && m.host_inputs[j].slot == input.slot)
        return Refused("unique image host input ports");
  }
  // Every schema parameter of a used kind: one rule (or zero when optional).
  for (const auto& s : kSchema) {
    const bool used = std::ranges::any_of(
        m.components, [&](const auto& c) { return std::ranges::contains(c.kinds, s.kind); });
    const auto rules = std::ranges::count_if(
        m.params, [&](const auto& r) { return r.kind == s.kind && r.param == s.param; });
    bool ok = (rules == 0);
    if (used) ok = s.optional ? (rules == 0 || rules == 1) : (rules == 1);
    if (!ok)
      return Refused(
          std::format("{}.{}: one rule exactly where its kind is used", s.kind, s.param));
  }
  for (const auto& r : m.params) {
    const auto* const schema = std::ranges::find_if(
        kSchema, [&](const auto& s) { return s.kind == r.kind && s.param == r.param; });
    if (schema == kSchema.end()) return Refused(std::format("{}.{}: unknown", r.kind, r.param));
    if (auto shaped = CheckExpr(r.value); !shaped)
      return Refused(std::format("{}.{}: {}", r.kind, r.param, shaped.error()));
    const bool keyed = ReadsEnvironment(r.value);
    if ((keyed && r.role.empty() == r.file.empty()) ||
        (!keyed && (!r.role.empty() || !r.file.empty())))
      return Refused(
          std::format("{}.{}: a key of one role or file, or a constant", r.kind, r.param));
    std::string_view bad_key;
    [[maybe_unused]] const auto visited =
        VisitExpr(r.value, [&](const Expr& e) -> std::expected<void, std::string> {
          if (e.kind == ExprKind::kValue && !IsSourceKey(e.name) && bad_key.empty())
            bad_key = e.name;
          return {};
        });
    if (!bad_key.empty()) return Refused(std::format("{}: not a source key", bad_key));
    if (!r.role.empty() && !std::ranges::contains(m.components, r.role, &ImageComponentRule::role))
      return Refused(std::format("{}.{}: no component {}", r.kind, r.param, r.role));
    if (!keyed) {
      const auto constant = Evaluate(r.value, NoValues{});
      if (!constant || !*constant || !Typed(*schema, **constant))
        return Refused(std::format("{}.{}: a constant out of range", r.kind, r.param));
    }
  }
  for (const auto& q : m.requirements) {
    if (static_cast<unsigned>(q.type) > static_cast<unsigned>(ValueType::kString) ||
        q.key.empty() || !IsSourceKey(q.key) || q.role.empty() == q.file.empty() ||
        (!q.role.empty() &&
         !std::ranges::contains(m.components, q.role, &ImageComponentRule::role)))
      return Refused(std::format("requirement {}: a key of one role or file", q.key));
  }
  const bool needs_legacy_names = std::ranges::any_of(
      m.components, [](const ImageComponentRule& c) { return ImportOf(c).recipe == nullptr; });
  if (needs_legacy_names) {
    const auto& n = m.names;
    const auto present = [](std::string_view v) { return !v.empty(); };
    const auto field = [](std::string_view v) { return v.contains("{layer}"); };
    const bool has_denoiser_recipe = std::ranges::any_of(m.components, [](const auto& c) {
      return c.stage_role == StageRole::kDenoiser && (c.recipe != nullptr || c.mapping != nullptr);
    });
    const bool has_vae_recipe = std::ranges::any_of(m.components, [](const auto& c) {
      return c.stage_role == StageRole::kVae && (c.recipe != nullptr || c.mapping != nullptr);
    });
    const bool check_denoiser_names = !has_denoiser_recipe ||
                                      std::ranges::any_of(n.denoiser.globals, present) ||
                                      std::ranges::any_of(n.denoiser.block, present);
    const bool check_vae_names =
        !has_vae_recipe ||
        std::ranges::any_of(
            std::array{n.vae.post_quant_conv, n.vae.conv_in, n.vae.mid_attention, n.vae.upsampler,
                       n.vae.norm_out, n.vae.conv_out, n.vae.shortcut, n.vae.norm1, n.vae.conv1,
                       n.vae.norm2, n.vae.conv2, n.vae.attention_norm, n.vae.attention_qkv,
                       n.vae.attention_proj, n.vae.weight, n.vae.bias, n.vae.mid_resnet,
                       n.vae.up_block, n.vae.up_resnet},
            present);
    if (!present(n.text.embedding) || !std::ranges::all_of(n.text.layer, field) ||
        (check_denoiser_names && (!std::ranges::all_of(n.denoiser.globals, present) ||
                                  !std::ranges::all_of(n.denoiser.block, field))) ||
        (check_vae_names &&
         (!std::ranges::all_of(
              std::array{n.vae.post_quant_conv, n.vae.conv_in, n.vae.mid_attention, n.vae.upsampler,
                         n.vae.norm_out, n.vae.conv_out, n.vae.shortcut, n.vae.norm1, n.vae.conv1,
                         n.vae.norm2, n.vae.conv2, n.vae.attention_norm, n.vae.attention_qkv,
                         n.vae.attention_proj, n.vae.weight, n.vae.bias},
              present) ||
          !field(n.vae.mid_resnet) || !field(n.vae.up_block) || !field(n.vae.up_resnet))))
      return Refused("every tensor name, a layer's and a block's with {layer}");
    // Every tensor its names make distinct from every other (two layers, two
    // blocks, two up blocks of a small family: each pattern and suffix
    // instantiated), so that no role binds another's tensor.
    {
      const model::ImageTextProfile text{
          .layers = 2, .width = 2, .heads = 1, .kv_heads = 1, .head_dim = 2, .ffn = 2, .vocab = 2};
      std::vector<std::vector<model::ImageTensor>> lists;
      lists.push_back(model::TextEncoderTensors(text, n.text));
      if (check_denoiser_names) {
        model::ImageDenoiserProfile flow;
        flow.blocks = 2;
        flow.heads = 1;
        flow.head_dim = 2;
        flow.width = 2;
        flow.mlp = 2;
        flow.in_channels = flow.out_channels = 2;
        flow.context = 2;
        flow.timestep_dim = 2;
        lists.push_back(model::DenoiserTensors(flow, n.denoiser));
      }
      if (check_vae_names) {
        model::ImageVaeProfile vae;
        vae.z_dim = 1;
        vae.base = 1;
        vae.dim_mult = {1, 2, 2};
        vae.res_blocks = 1;
        vae.temporal_upsample = {false, false};
        vae.out_channels = 1;
        vae.spatial_factor = 4;
        vae.latents_mean = {0.0F};
        vae.latents_std = {1.0F};
        lists.push_back(model::VaeDecoderTensors(vae, n.vae));
      }
      for (const auto& list : lists) {
        std::vector<std::string_view> names;
        names.reserve(list.size());
        for (const auto& t : list) names.push_back(t.name);
        std::ranges::sort(names);
        if (std::ranges::adjacent_find(names) != names.end())
          return Refused(
              std::format("two tensors are named {}", *std::ranges::adjacent_find(names)));
      }
    }
  }
  if (m.serving == nullptr || m.tokenizer.empty() || m.prompt.empty())
    return Refused("a serving recipe, a tokenizer and a prompt renderer");
  const PolicyRule* rule = m.serving->serving_rule;
  if (rule == nullptr || rule->text.empty() || rule->text.size() > kMaxPolicyText ||
      rule->text.back() != '\n')
    return Refused("a serving rule's planning policy of printable lines");
  // Canonical policy text opens with max_decode_rows (planner::ParsePolicy).
  if (rule->text.contains("\nproduct fp4_indexer\n"))
    return Refused("FP4 index scoring requires an alias opt-in");
  if (rule->text.contains("\nproduct fp4_activations\n"))
    return Refused("a serving rule enabling the lossy FP4 activations (D-130)");
  if (rule->text.contains("\nproduct declared_fp8_inputs\n"))
    return Refused("a serving rule enabling declared FP8 inputs (FP8P)");
  if (rule->text.contains("\nproduct mxfp8_activations\n"))
    return Refused("a serving rule enabling MXFP8 activations (G6a)");
  if (rule->text.contains("\nproduct nvfp4_int8_activations\n"))
    return Refused("a serving rule enabling NVFP4 int8 activations (XM8c)");
  if (rule->text.contains("\nproduct declared_fp4_decode\n"))
    return Refused("a serving rule enabling declared FP4 decode (XM8c)");
  return {};
}

// ---------------------------------------------------------------- synthesis

std::expected<ModelSpec, std::string> SynthesizeImageFamily(
    const ImageMapping& mapping, std::span<const ImageComponentSource> components,
    std::span<const ImageSource> files) {
  if (auto valid = ValidateImageMapping(mapping); !valid) return std::unexpected(valid.error());
  const auto values_of = [&](std::string_view role,
                             std::string_view file) -> std::optional<std::span<const SourceValue>> {
    if (!role.empty()) {
      const auto c = std::ranges::find(components, role, &ImageComponentSource::role);
      if (c == components.end()) return std::nullopt;
      return c->values;
    }
    const auto f = std::ranges::find(files, file, &ImageSource::name);
    if (f == files.end()) return std::nullopt;
    return f->values;
  };
  for (const auto& q : mapping.requirements) {
    const auto values = values_of(q.role, q.file);
    if (!values) return Refused(std::format("no {}{} for requirement {}", q.role, q.file, q.key));
    const ParamValue* v = ValueOf(*values, q.key);
    bool holds = v == nullptr && q.optional;
    if (v != nullptr) switch (q.type) {
        case ValueType::kInt: {
          const auto* i = std::get_if<std::int64_t>(v);
          holds = i && *i == q.value.integer;
          break;
        }
        case ValueType::kReal: {
          const auto* r = std::get_if<double>(v);
          const auto* i = std::get_if<std::int64_t>(v);
          holds = (r && *r == q.value.real) || (i && static_cast<double>(*i) == q.value.real);
          break;
        }
        case ValueType::kBool: {
          const auto* b = std::get_if<bool>(v);
          holds = b && *b == q.value.flag;
          break;
        }
        case ValueType::kString: {
          const auto* t = std::get_if<std::string>(v);
          holds = t && *t == q.value.text;
          break;
        }
        case ValueType::kInts:
          break;
      }
    if (!holds)
      return Refused(
          std::format("{}{} does not hold {} as its mapping requires", q.role, q.file, q.key));
  }
  ModelSpec spec{.pipeline = PipelineKind::kImage};
  for (std::size_t i = 0; i < mapping.components.size(); ++i) {
    const auto& rule = mapping.components[i];
    const auto source = std::ranges::find(components, rule.role, &ImageComponentSource::role);
    if (source == components.end()) return Refused(std::format("no {} component", rule.role));
    if (!std::ranges::contains(rule.architectures, source->architecture))
      return Refused(std::format("{} is a {}, not an architecture its mapping accepts", rule.role,
                                 source->architecture));
    Stage stage{.name = std::string(rule.stage),
                .role = rule.stage_role,
                .artifact = static_cast<std::uint32_t>(i)};
    Layer layer;
    for (const auto kind : rule.kinds) {
      ComponentRef ref{.kind = std::string(kind), .version = 1};
      for (const auto& s : kSchema) {
        if (s.kind != kind) continue;
        const auto r = std::ranges::find_if(
            mapping.params, [&](const auto& p) { return p.kind == kind && p.param == s.param; });
        if (r == mapping.params.end()) continue;
        // Its value over its role's or file's values (a constant's, none).
        std::optional<std::span<const SourceValue>> values;
        if (!r->role.empty() || !r->file.empty()) {
          values = values_of(r->role, r->file);
          if (!values) return Refused(std::format("{}.{}: no {}", kind, s.param, WhereOf(*r)));
        }
        const SourceValuesEnv env(values ? *values : std::span<const SourceValue>{});
        const auto value = Evaluate(r->value, env, {.strict = false});
        const auto key = FirstKey(r->value);
        if (!value)
          return Refused(std::format("{}.{}: {}: {}", kind, s.param, WhereOf(*r), value.error()));
        if (!*value)
          return Refused(std::format("{}.{}: {} has no {}", kind, s.param, WhereOf(*r), key));
        std::optional<ParamValue> typed = Typed(s, **value);
        if (!typed)
          return Refused(std::format("{}.{}: {} of another type or out of range", kind, s.param,
                                     key.empty() ? std::string_view("its constant") : key));
        ref.params.push_back({.name = std::string(s.param), .value = std::move(*typed)});
      }
      layer.components.push_back(std::move(ref));
    }
    stage.layers.push_back(std::move(layer));
    spec.stages.push_back(std::move(stage));
  }
  Canonicalize(spec);
  // The stream widths the profile derives.
  auto profile = ProfileOf(spec, mapping, false);
  if (!profile) return std::unexpected(profile.error());
  for (auto& stage : spec.stages) stage.stream.width = WidthOf(stage, *profile);
  if (auto valid = Validate(spec); !valid) return std::unexpected(valid.error());
  return spec;
}

// ------------------------------------------------------------------ reading

namespace {
std::expected<model::ImageProfile, std::string> ProfileOf(const ModelSpec& spec,
                                                          const ImageMapping& mapping,
                                                          bool widths) {
  if (spec.pipeline != PipelineKind::kImage || spec.stages.size() != mapping.components.size())
    return Refused("the stored spec is not the mapping's pipeline");
  model::ImageProfile p;
  // A component's parameters by name, checked against the schema exactly.
  const auto read = [&](const ComponentRef& ref) -> std::expected<std::vector<Param>, std::string> {
    std::vector<Param> out;
    for (const auto& s : kSchema) {
      if (s.kind != ref.kind) continue;
      const Param* given = ref.Find(s.param);
      if (given == nullptr) {
        if (s.optional) continue;
        return Refused(std::format("{} has no {}", ref.kind, s.param));
      }
      auto typed = Typed(s, given->value);
      if (!typed || *typed != given->value)
        return Refused(std::format("{}.{} of another type or out of range", ref.kind, s.param));
      out.push_back(*given);
    }
    if (out.size() != ref.params.size() || !ref.weights.empty() || ref.version != 1)
      return Refused(std::format("{} has parameters or weights its schema does not", ref.kind));
    return out;
  };
  const auto integer = [](const ComponentRef& ref, std::string_view name) {
    return static_cast<std::uint32_t>(std::get<std::int64_t>(ref.Find(name)->value));
  };
  const auto real = [](const ComponentRef& ref, std::string_view name) {
    return std::get<double>(ref.Find(name)->value);
  };
  const auto ints = [](const ComponentRef& ref, std::string_view name) {
    return std::get<std::vector<std::int64_t>>(ref.Find(name)->value);
  };
  const auto reals = [](const ComponentRef& ref, std::string_view name) {
    return std::get<std::vector<double>>(ref.Find(name)->value);
  };
  bool text = false;
  bool flow = false;
  bool schedule = false;
  bool vae = false;
  std::optional<std::uint32_t> uncond_blocks;
  for (std::size_t i = 0; i < spec.stages.size(); ++i) {
    const Stage& stage = spec.stages[i];
    const auto& rule = mapping.components[i];
    if (stage.name != rule.stage || stage.role != rule.stage_role || stage.artifact != i ||
        stage.layers.size() != 1 || stage.layers.front().components.size() != rule.kinds.size() ||
        stage.embedding || stage.stream.streams != 1 || !stage.side.empty() ||
        !stage.taps.empty() || !stage.reads.empty() || !stage.folds.empty() ||
        !stage.links.empty() || !stage.exports.empty() || stage.heads != Heads{})
      return Refused(std::format("stage {} is not the mapping's {}", i, rule.stage));
    for (std::size_t k = 0; k < rule.kinds.size(); ++k) {
      const ComponentRef& ref = stage.layers.front().components[k];
      if (ref.kind != rule.kinds[k]) return Refused(std::format("stage {}: another kind", i));
      if (auto ok = read(ref); !ok) return std::unexpected(ok.error());
      if (ref.kind == kImageTextKind) {
        text = true;
        p.text = {.layers = integer(ref, "layers"),
                  .width = integer(ref, "width"),
                  .heads = integer(ref, "heads"),
                  .kv_heads = integer(ref, "kv_heads"),
                  .head_dim = integer(ref, "head_dim"),
                  .ffn = integer(ref, "ffn"),
                  .vocab = integer(ref, "vocab"),
                  .rms_eps = ToFloat(real(ref, "rms_eps")),
                  .rope_theta = ToFloat(real(ref, "rope_theta"))};
        if (ref.Find("max_sequence_length"))
          p.text.max_sequence_length = integer(ref, "max_sequence_length");
        if (ref.Find("pad_token_id")) p.text.pad_token_id = integer(ref, "pad_token_id");
        const bool has_stride = ref.Find("hidden_layer_stride") != nullptr;
        const bool has_count = ref.Find("hidden_layer_count") != nullptr;
        if (has_stride != has_count)
          return Refused("text hidden_layer_stride and hidden_layer_count must appear together");
        if (has_stride) {
          const auto stride = integer(ref, "hidden_layer_stride");
          const auto count = integer(ref, "hidden_layer_count");
          const auto first =
              ref.Find("hidden_layer_first") ? integer(ref, "hidden_layer_first") : stride;
          const bool has_last = ref.Find("hidden_layer_last") != nullptr;
          const auto last = has_last ? integer(ref, "hidden_layer_last") : 0U;
          for (std::uint32_t t = 0; t < count; ++t) {
            const std::uint32_t layer_id =
                (has_last && t + 1 == count) ? last : first + (t * stride);
            if (layer_id == 0 || layer_id > p.text.layers)
              return Refused("text hidden_layer taps exceed layer count");
            p.text.hidden_layers.push_back(layer_id);
          }
        }
        if (ref.Find("hidden_layer_interleave"))
          p.text.hidden_layer_interleave = integer(ref, "hidden_layer_interleave") != 0;
      } else if (ref.kind == kImageConnectorKind) {
        p.connector = {.layers = integer(ref, "layers"),
                       .width = integer(ref, "width"),
                       .heads = integer(ref, "heads"),
                       .kv_heads = integer(ref, "kv_heads"),
                       .head_dim = integer(ref, "head_dim"),
                       .ffn = integer(ref, "ffn"),
                       .rms_eps = ToFloat(real(ref, "rms_eps")),
                       .rope_theta = ToFloat(real(ref, "rope_theta"))};
      } else if (ref.kind == kImageMlpKind) {
        p.mlp = {.query_tokens = integer(ref, "query_tokens"),
                 .diffusion_c_input_dim = integer(ref, "diffusion_c_input_dim"),
                 .diffusion_inner_dim = integer(ref, "diffusion_inner_dim")};
      } else if (ref.kind == kImageFlowKind) {
        flow = true;
        auto& d = p.denoiser;
        d.blocks = integer(ref, "blocks");
        if (ref.Find("single_blocks")) d.single_blocks = integer(ref, "single_blocks");
        d.heads = integer(ref, "heads");
        d.head_dim = integer(ref, "head_dim");
        const std::uint64_t width = ref.Find("hidden_size")
                                        ? std::uint64_t{integer(ref, "hidden_size")}
                                        : std::uint64_t{d.heads} * d.head_dim;
        const bool has_ratio = ref.Find("mlp_ratio") != nullptr;
        const bool has_mlp_w = ref.Find("mlp_width") != nullptr;
        const bool has_ffn_dim = ref.Find("ffn_dim") != nullptr;
        if (!has_ratio && !has_mlp_w && !has_ffn_dim)
          return Refused("the flow transformer requires one of mlp_ratio, mlp_width, or ffn_dim");
        std::uint64_t mlp = 0;
        if (has_ffn_dim) {
          mlp = std::uint64_t{integer(ref, "ffn_dim")};
        } else if (has_mlp_w) {
          mlp = std::uint64_t{integer(ref, "mlp_width")};
        } else {
          mlp = width * integer(ref, "mlp_ratio");
        }
        constexpr std::uint64_t kMostWidth = std::uint64_t{1} << 24U;
        if (width > kMostWidth || mlp > kMostWidth)
          return Refused("the flow transformer's width overflows");
        d.width = static_cast<std::uint32_t>(width);
        d.mlp = static_cast<std::uint32_t>(mlp);
        if (ref.Find("adaln_dim")) d.adaln_dim = integer(ref, "adaln_dim");
        d.in_channels = integer(ref, "in_channels");
        d.out_channels = integer(ref, "out_channels");
        d.context = integer(ref, "context");
        d.timestep_dim = integer(ref, "timestep_dim");
        const auto axes = ints(ref, "rope_axes");
        d.rope_axis_count = static_cast<std::uint32_t>(axes.size());
        for (std::size_t a = 0; a < axes.size(); ++a)
          d.rope_axes[a] = static_cast<std::uint32_t>(axes[a]);
        d.rope_theta = ToFloat(real(ref, "rope_theta"));
        d.eps = ToFloat(real(ref, "eps"));
        d.timestep_divisor = ToFloat(real(ref, "timestep_divisor"));
        d.timestep_scale = ToFloat(real(ref, "timestep_scale"));
        d.timestep_period = real(ref, "timestep_period");
        if (ref.Find("patch_size") != nullptr) d.patch_size = integer(ref, "patch_size");
        if (ref.Find("refiner_layers") != nullptr)
          d.refiner_layers = integer(ref, "refiner_layers");
        if (ref.Find("audio_in_channels") != nullptr)
          d.audio_in_channels = integer(ref, "audio_in_channels");
        if (ref.Find("time_embed_dim") != nullptr)
          d.time_embed_dim = integer(ref, "time_embed_dim");
      } else if (ref.kind == kImageUncondFlowKind) {
        const auto blocks = integer(ref, "blocks");
        if (uncond_blocks && *uncond_blocks != blocks)
          return Refused("unconditional flow transformer blocks disagree");
        uncond_blocks = blocks;
      } else if (ref.kind == kImageScheduleKind) {
        schedule = true;
        p.scheduler = {
            .train_timesteps = integer(ref, "train_timesteps"),
            .base_image_seq_len = integer(ref, "base_image_seq_len"),
            .max_image_seq_len = integer(ref, "max_image_seq_len"),
            .base_shift = real(ref, "base_shift"),
            .max_shift = real(ref, "max_shift"),
            .shift_terminal = ref.Find("shift_terminal") ? real(ref, "shift_terminal") : 0.0,
            .empirical_mu = ref.Find("empirical_mu") && integer(ref, "empirical_mu") != 0,
            .audio_shift = ref.Find("audio_shift") ? real(ref, "audio_shift") : 0.0};
      } else if (ref.kind == kImageVaeKind) {
        vae = true;
        auto& v = p.vae;
        v.z_dim = integer(ref, "z_dim");
        if (ref.Find("base")) v.base = integer(ref, "base");
        if (ref.Find("dim_mult")) {
          for (const auto m : ints(ref, "dim_mult"))
            v.dim_mult.push_back(static_cast<std::uint32_t>(m));
        }
        v.res_blocks = integer(ref, "res_blocks");
        if (ref.Find("temporal_upsample")) {
          for (const auto t : ints(ref, "temporal_upsample")) v.temporal_upsample.push_back(t != 0);
        }
        v.out_channels = integer(ref, "out_channels");
        v.spatial_factor = integer(ref, "spatial_factor");
        if (ref.Find("patch_size")) v.patch_size = integer(ref, "patch_size");
        if (ref.Find("decoder_num_layers"))
          v.decoder_num_layers = integer(ref, "decoder_num_layers");
        if (ref.Find("decoder_num_heads")) v.decoder_num_heads = integer(ref, "decoder_num_heads");
        if (ref.Find("decoder_head_dim")) v.decoder_head_dim = integer(ref, "decoder_head_dim");
        if (ref.Find("decoder_register_tokens"))
          v.decoder_register_tokens = integer(ref, "decoder_register_tokens");
        if (ref.Find("decoder_ffn_mult")) v.decoder_ffn_mult = integer(ref, "decoder_ffn_mult");
        if (ref.Find("decoder_rope_theta"))
          v.decoder_rope_theta = ToFloat(real(ref, "decoder_rope_theta"));
        if (ref.Find("decoder_rope_dim_ratio"))
          v.decoder_rope_dim_ratio = ToFloat(real(ref, "decoder_rope_dim_ratio"));
        if (ref.Find("decoder_norm_eps"))
          v.decoder_norm_eps = ToFloat(real(ref, "decoder_norm_eps"));
        if (ref.Find("temporal_factor")) v.temporal_factor = integer(ref, "temporal_factor");
        if (ref.Find("clip_length")) v.clip_length = integer(ref, "clip_length");
        if (ref.Find("token_drop")) v.token_drop = integer(ref, "token_drop");
        const bool has_mean = ref.Find("latents_mean") != nullptr;
        const bool has_std = ref.Find("latents_std") != nullptr;
        const bool has_scale = ref.Find("scaling_factor") != nullptr;
        if (has_mean != has_std)
          return Refused("VAE latents_mean and latents_std must appear together");
        if (has_mean) {
          for (const auto m : reals(ref, "latents_mean")) v.latents_mean.push_back(ToFloat(m));
          for (const auto s : reals(ref, "latents_std")) v.latents_std.push_back(ToFloat(s));
        }
        if (has_scale) v.scaling_factor = ToFloat(real(ref, "scaling_factor"));
        if ((!v.latents_mean.empty() && v.latents_mean.size() != v.z_dim) ||
            (!v.latents_std.empty() && v.latents_std.size() != v.z_dim) ||
            (!v.dim_mult.empty() && v.temporal_upsample.size() + 1 < v.dim_mult.size()))
          return Refused("the VAE's latent statistics or temporal steps do not match its shape");
      }
    }
  }
  if (!text || !flow || !schedule || !vae) return Refused("a family kind is missing");
  if (uncond_blocks && *uncond_blocks != p.denoiser.blocks)
    return Refused("unconditional flow transformer blocks differ from conditional");
  for (const Stage& stage : spec.stages)
    if (widths && stage.stream.width != WidthOf(stage, p))
      return Refused(std::format("stage {}'s width is not its family's", stage.name));
  return p;
}
}  // namespace

std::expected<model::ImageProfile, std::string> ImageProfileOf(const ModelSpec& spec,
                                                               const ImageMapping& mapping) {
  return ProfileOf(spec, mapping, true);
}

}  // namespace llmp::spec
