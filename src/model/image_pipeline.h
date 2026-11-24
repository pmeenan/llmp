// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The image pipeline adapter (M3; docs/plan.md, "Model graphs and
// state"; docs/experiments/qwen-image-native): the three components'
// hyperparameters and tensor names as the model's data gives them (no
// family is compiled in); the binding of each component's artifact (one per
// component, joined by a composition, D-089) to the tensors it reads; and
// the host-side arithmetic the pipeline does outside
// its kernels, each written to reproduce the pinned diffusers 8b3c707e and
// transformers 5.17 code: the flow-matching schedule, the rotary tables of
// both transformers, the timestep's sinusoid, the latents' packing and the
// image's postprocessing.
//
// The model layer holds no vendor or kernel-module types; the operations run
// on the shared engine.

#ifndef LLMP_MODEL_IMAGE_PIPELINE_H_
#define LLMP_MODEL_IMAGE_PIPELINE_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "format/tensor_format.h"

namespace llmp::artifact {
class Artifact;
}

namespace llmp::model {

// ---------------------------------------------------------------- profiles

// A family's hyperparameters, read from the data its model carries (the
// composition's stored spec, spec/image_family.h: its components' configs
// as its mapping reads them, spec/mappings/qwen_image.h). No profile is
// compiled in: a default-constructed one is all zeros.

// The text encoder's transformer (a decoder-only text path).
struct ImageTextProfile {
  std::uint32_t layers = 0;
  std::uint32_t width = 0;
  std::uint32_t heads = 0;
  std::uint32_t kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t ffn = 0;
  std::uint32_t vocab = 0;
  float rms_eps = 0.0f;
  float rope_theta = 0.0f;
  // Optional fixed-length right-padding (0 = unpadded; Flux2Klein = 512).
  std::uint32_t max_sequence_length = 0;
  std::uint32_t pad_token_id = 0;
  // Optional 1-based intermediate hidden-state layers to concatenate along channels
  // (empty = final layer only; Flux2Klein = {9, 18, 27}; Ideogram 4 = {1,4,...,36}).
  // NOLINTNEXTLINE(readability-redundant-member-init): kept for designated-initializer includers
  std::vector<std::uint32_t> hidden_layers{};
  // When true, interleave tapped layers inside each channel (channel h*T + t),
  // matching torch.stack(taps, 0).permute(1, 2, 3, 0).reshape(B, L, H*T).
  bool hidden_layer_interleave = false;

  std::uint32_t ActiveLayers() const {
    if (hidden_layers.empty()) return layers;
    std::uint32_t top = 0;
    for (const auto k : hidden_layers) top = std::max(k, top);
    return top;
  }
  std::uint32_t OutputWidth() const {
    return hidden_layers.empty() ? width : width * static_cast<std::uint32_t>(hidden_layers.size());
  }
};

// The flow transformer (the denoiser).
struct ImageDenoiserProfile {
  std::uint32_t blocks = 0;
  std::uint32_t single_blocks = 0;  // Flux2 single-stream blocks (0 for unified DiTs)
  std::uint32_t width = 0;          // heads x head_dim
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t mlp = 0;
  std::uint32_t in_channels = 0;
  std::uint32_t out_channels = 0;
  std::uint32_t context = 0;  // the text features' width
  std::uint32_t timestep_dim = 0;
  std::array<std::uint32_t, 4> rope_axes{};
  std::uint32_t rope_axis_count = 3;
  float rope_theta = 0.0f;
  float eps = 0.0f;
  // The timestep's sinusoid: the pipeline divides the scheduler's timestep
  // by `timestep_divisor` (in BF16), the embedding scales it back by
  // `timestep_scale` over frequencies of period up to `timestep_period`.
  float timestep_divisor = 0.0f;
  float timestep_scale = 0.0f;
  double timestep_period = 0.0;
  std::uint32_t patch_size = 1;
  std::uint32_t adaln_dim = 0;  // Optional AdaLN bottleneck width (512 for Ideogram 4)
  // Optional video-DiT parameters (e.g. MiniMaxH3Transformer3DModel).
  std::uint32_t refiner_layers = 0;
  std::uint32_t audio_in_channels = 0;
  std::uint32_t time_embed_dim = 0;
};

// The VAE's decoder.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct ImageVaeProfile {
  std::uint32_t z_dim = 0;
  std::uint32_t base = 0;  // the decoder's base width
  std::vector<std::uint32_t> dim_mult{};
  std::uint32_t res_blocks = 0;
  // The encoder's temporal downsampling reversed: the decoder's up blocks'.
  std::vector<bool> temporal_upsample{};
  std::uint32_t out_channels = 0;
  std::uint32_t spatial_factor = 0;
  std::uint32_t patch_size = 1;       // 2 for AutoencoderKLFlux2 (128 packed = 32 * 2 * 2)
  std::vector<float> latents_mean{};  // z_dim each (empty when weight-backed BN denorm)
  std::vector<float> latents_std{};
  float scaling_factor = 1.0f;
  // Optional ViT3D video VAE decoder parameters (e.g. AutoencoderKLMiniMaxH3).
  std::uint32_t decoder_num_layers = 0;
  std::uint32_t decoder_num_heads = 0;
  std::uint32_t decoder_head_dim = 0;
  std::uint32_t decoder_register_tokens = 0;
  std::uint32_t decoder_ffn_mult = 0;
  float decoder_rope_theta = 0.0f;
  float decoder_rope_dim_ratio = 0.0f;
  float decoder_norm_eps = 0.0f;
  std::uint32_t temporal_factor = 1;
  std::uint32_t clip_length = 0;
  std::uint32_t token_drop = 0;

  std::uint32_t PackedChannels() const { return z_dim * patch_size * patch_size; }
};
// NOLINTEND(readability-redundant-member-init)

// The flow-matching scheduler.
struct ImageSchedulerProfile {
  std::uint32_t train_timesteps = 0;
  std::uint32_t base_image_seq_len = 0;
  std::uint32_t max_image_seq_len = 0;
  // Python floats in the pipeline, so F64 here.
  double base_shift = 0.0;
  double max_shift = 0.0;
  double shift_terminal = 0.0;  // 0.0 = no terminal stretch
  bool empirical_mu = false;    // true = Flux2 compute_empirical_mu
  double audio_shift = 0.0;     // 0.0 = no companion audio schedule
};

struct ImageConnectorProfile {
  std::uint32_t layers = 0;
  std::uint32_t width = 0;
  std::uint32_t heads = 0;
  std::uint32_t kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t ffn = 0;
  float rms_eps = 0.0f;
  float rope_theta = 0.0f;
};

struct ImageMlpProfile {
  std::uint32_t query_tokens = 0;
  std::uint32_t diffusion_c_input_dim = 0;
  std::uint32_t diffusion_inner_dim = 0;
};

struct ImageProfile {
  ImageTextProfile text;
  ImageDenoiserProfile denoiser;
  ImageVaeProfile vae;
  ImageSchedulerProfile scheduler;
  ImageConnectorProfile connector{};
  ImageMlpProfile mlp{};
};

// The checkpoint's tensor names, by structural role: its mapping's data
// (spec/mappings/qwen_image.h). A layer's or a block's pattern holds
// "{layer}" once, its index; a VAE name is a prefix (a block's, a
// convolution's) and a suffix.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct ImageTextNames {
  std::string_view embedding{};
  std::array<std::string_view, 11> layer{};  // in TextTensor order
};
struct ImageDenoiserNames {
  std::array<std::string_view, 9> globals{};  // in DenoiserGlobal order
  std::array<std::string_view, 9> block{};    // in BlockTensor order, with {layer}
};
struct ImageVaeNames {
  std::string_view post_quant_conv{};
  std::string_view conv_in{};
  std::string_view mid_resnet{};     // with {layer}: 0, 1
  std::string_view mid_attention{};  // the mid block's attention
  std::string_view up_block{};       // with {layer}
  std::string_view up_resnet{};      // after an up block's prefix, with {layer}
  std::string_view upsampler{};      // after an up block's prefix: the 2-D resample convolution
  std::string_view norm_out{};       // a gamma's full name
  std::string_view conv_out{};
  // Within a residual block.
  std::string_view shortcut{};
  std::string_view norm1{};
  std::string_view conv1{};
  std::string_view norm2{};
  std::string_view conv2{};
  // Within the attention block.
  std::string_view attention_norm{};
  std::string_view attention_qkv{};
  std::string_view attention_proj{};
  // A convolution's parts.
  std::string_view weight{};
  std::string_view bias{};
};
// NOLINTEND(readability-redundant-member-init)
struct ImageNames {
  ImageTextNames text;
  ImageDenoiserNames denoiser;
  ImageVaeNames vae;
};

// ---------------------------------------------------------------- binding

// A tensor a component reads, as its artifact must hold it: the resource of
// that name (roles are the checkpoint's tensor names), plain family, this
// dtype and shape.
struct ImageTensor {
  std::string name;
  std::string_view dtype;  // Legacy request-side hint; artifact binding uses its stored format.
  std::vector<std::uint64_t> shape;
  format::PartRole part = format::PartRole::kData;
};

// The components that compose an image pipeline.
enum class ImageComponent : std::uint8_t { kText = 0, kDenoiser = 1, kVae = 2, kCount = 3 };

// The text encoder's tensors outside its layers.
enum class TextGlobal : std::uint8_t { kEmbedding = 0, kCount = 1 };

// Per text-encoder layer, in this order.
enum class TextTensor : std::uint8_t {
  kInputNorm,
  kQ,
  kK,
  kV,
  kO,
  kQNorm,
  kKNorm,
  kPostNorm,
  kGate,
  kUp,
  kDown,
  kCount
};
// Per denoiser block, in this order.
enum class BlockTensor : std::uint8_t {
  kQ,
  kK,
  kV,
  kOut,
  kQNorm,
  kKNorm,
  kGate,
  kProj,
  kMlpOut,
  kCount
};
// The denoiser's tensors outside its blocks, in this order.
enum class DenoiserGlobal : std::uint8_t {
  kImgIn = 0,
  kModulation = 1,
  kTime1 = 2,
  kTime2 = 3,
  kTxtNorm = 4,
  kTxtIn = 5,
  kTxtOut = 6,
  kNormOut = 7,
  kProjOut = 8,
  kCount = 9,

  // Semantic role aliases
  kImgInWeight = kImgIn,
  kImgInBias = kImgIn,
  kTimeLinear1Weight = kTime1,
  kTimeLinear1Bias = kTime1,
  kTimeLinear2Weight = kTime2,
  kTimeLinear2Bias = kTime2,
  kTxtNormWeight = kTxtNorm,
  kTxtInWeight = kTxtIn,
  kTxtInBias = kTxtIn,
  kNormOutWeight = kNormOut,
  kNormOutBias = kNormOut,
  kProjOutWeight = kProjOut,
  kProjOutBias = kProjOut,
};

// The component's tensor list: the text encoder's embedding table, then
// each layer's TextTensor list; the denoiser's globals, then each block's
// BlockTensor list; the VAE decoder's tensors in VaeDecoderPlan's order;
// the VAE encoder's tensors (AutoencoderKLQwenImage21); and the Qwen3-VL
// vision tower's tensors (model.visual.*).
std::vector<ImageTensor> TextEncoderTensors(const ImageTextProfile& p, const ImageTextNames& names);
std::vector<ImageTensor> DenoiserTensors(const ImageDenoiserProfile& p,
                                         const ImageDenoiserNames& names);
std::vector<ImageTensor> VaeDecoderTensors(const ImageVaeProfile& p, const ImageVaeNames& names);

struct ImageVaeEncoderProfile {
  std::uint32_t in_channels = 4;
  std::uint32_t base = 96;
  std::uint32_t z_dim = 64;
  std::vector<std::uint32_t> dim_mult{1, 2, 4, 8, 8};
  std::uint32_t res_blocks = 2;
  std::vector<bool> temporal_downsample{false, true, true, true};
};
std::vector<ImageTensor> VaeEncoderTensors(const ImageVaeEncoderProfile& p);

struct ImageVisionTowerProfile {
  std::uint32_t depth = 27;
  std::uint32_t width = 1152;
  std::uint32_t heads = 16;
  std::uint32_t ffn = 4304;
  std::uint32_t in_channels = 3;
  std::uint32_t patch_size = 16;
  std::uint32_t spatial_merge = 2;
  std::uint32_t temporal_patch = 2;
  std::uint32_t positions = 2304;
  std::uint32_t out_width = 4096;
  std::vector<std::uint32_t> deepstack_layers{8, 16, 24};
};
std::vector<ImageTensor> VisionTowerTensors(const ImageVisionTowerProfile& p);

// A resource as the binder sees it.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct ImageResource {
  std::vector<std::string> roles;
  std::string_view family;  // Legacy caller-side hint when actual_format is absent.
  std::string_view dtype;
  std::vector<std::uint64_t> shape;
  std::optional<format::TensorFormat> actual_format{};  // Artifact's source encoding and layout.
  format::PartRole part = format::PartRole::kData;
};
// NOLINTEND(readability-redundant-member-init)

// The resource index for each tensor, in the list's order; refused, naming
// the tensor, if one is missing or its stored format, part or shape differs,
// or if `architecture` is not `want`.
std::expected<std::vector<std::uint32_t>, std::string> BindImageComponent(
    std::span<const ImageTensor> tensors, std::string_view want, std::string_view architecture,
    std::span<const ImageResource> resources);
std::expected<std::vector<std::uint32_t>, std::string> BindImageComponent(
    std::span<const ImageTensor> tensors, std::string_view want,
    const artifact::Artifact& artifact);

// ---------------------------------------------------------------- the VAE decoder

// One step of the decoder, over channels-first [C, H, W] activations. The
// decoder's structure (QwenImage21Decoder3d with is_residual, at one frame:
// every causal convolution a 2-D one, the temporal convolution of each
// upsample3d skipped on the first chunk, DupUp3D keeping its last frame).
struct VaeStep {
  enum class Kind : std::uint8_t {
    kConv3x3,    // out = conv3x3(in) + bias; tensors: weight, bias
    kConv1x1,    // out = conv1x1(in) + bias
    kNormSilu,   // out = silu(rms_norm(in)); tensor (weight): gamma
    kNorm,       // out = rms_norm(in) (the attention block's)
    kAdd,        // out = in + aux, out_channels channels
    kCopy,       // out = in (an up block's input, kept for its shortcut)
    kUpsample,   // out = nearest 2x (in)
    kAttention,  // out = single-head attention; in holds q, k, v ([3C, pixels])
    kAddDupUp,   // out += DupUp3D(aux) at the last frame; aux is [in_channels, H, W]
  };
  Kind kind = Kind::kConv3x3;
  std::uint8_t in = 0;
  std::uint8_t out = 0;
  std::uint8_t aux = 0;
  std::uint32_t in_channels = 0;
  std::uint32_t out_channels = 0;
  std::uint32_t height = 0;  // the input's (kAddDupUp: aux's)
  std::uint32_t width = 0;
  std::uint32_t factor_t = 1;  // kAddDupUp
  std::int32_t weight = -1;    // index into VaeDecoderTensors
  std::int32_t bias = -1;
};
// The plan's buffers, each [channels, pixels] up to the decoder's largest
// activation: x (the running activation, which holds the latent first and
// the decoded image last), h, t (the residual branch), s (a 1x1 shortcut),
// b (an up block's input) and q (the attention's q, k and v).
inline constexpr std::uint8_t kVaeX = 0;
inline constexpr std::uint8_t kVaeH = 1;
inline constexpr std::uint8_t kVaeT = 2;
inline constexpr std::uint8_t kVaeS = 3;
inline constexpr std::uint8_t kVaeB = 4;
inline constexpr std::uint8_t kVaeQ = 5;
inline constexpr std::uint8_t kVaeBuffers = 6;

// The decoder's steps for a latent of `height` x `width` (the image's /16),
// after post_quant_conv (the first step) and before the clamp; tensor
// indices into VaeDecoderTensors(p).
std::vector<VaeStep> VaeDecoderPlan(const ImageVaeProfile& p, std::uint32_t height,
                                    std::uint32_t width);

// ---------------------------------------------------------------- host arithmetic

// The scheduler's sigmas (steps + 1, the terminal 0 appended) and
// timesteps (steps), as QwenImage21Pipeline sets them for `image_tokens`
// latent tokens: sigmas = linspace(1, 1/steps, steps) as NumPy computes it,
// mu = calculate_shift(image_tokens, ...), the exponential time shift and
// the stretch to shift_terminal in F32, timesteps = sigmas * train_timesteps.
// One step is the explicit Euler interval 1 -> 0; the terminal stretch requires
// multiple samples. The caller prepays vector storage for its requested count.
struct ImageSchedule {
  double mu = 0;
  std::vector<float> sigmas;
  std::vector<float> timesteps;
};
std::expected<ImageSchedule, std::string> ImageSchedulerSigmas(const ImageSchedulerProfile& p,
                                                               std::uint32_t steps,
                                                               std::uint32_t image_tokens);

// The step's timestep as the denoiser sees it: t rounded to BF16
// (t.to(latents.dtype)), divided by 1000 in BF16, then its sinusoid for the
// two modulation rows [t, 0]: row-major BF16 bits [2, timestep_dim], cos
// then sin, as QwenImage21TemporalTimesteps computes them in F32.
std::vector<std::uint16_t> ImageTimestepSinusoid(const ImageDenoiserProfile& p, float t);

// Ming-Image FlowMatchEulerDiscreteScheduler sigmas (steps + 1, terminal 0)
// and timesteps (steps) with dynamic shifting (sigma_min = 0, no terminal
// stretch): u_t = (1 - sigma) * t_scale.
std::expected<ImageSchedule, std::string> MingSchedulerSigmas(const ImageSchedulerProfile& p,
                                                              std::uint32_t steps,
                                                              std::uint32_t image_tokens);

// Ming-Image TimestepEmbedder sinusoid: F32 [timestep_dim], cos then sin,
// evaluated at t = (1 - sigma) * timestep_scale, then rounded to BF16 and
// returned as F32 values (matching TimestepEmbedder.forward's weight_dtype cast).
std::vector<float> MingTimestepSinusoid(const ImageDenoiserProfile& p, float sigma);

// Ming-Image BailingMM2 3D M-RoPE positions [L_total, 4] (t, h, w, 0) for
// L_text prompt tokens + [image_start, Q query tokens, image_end].
std::vector<std::array<std::int32_t, 4>> MingMllmPositions(std::uint32_t text_rows,
                                                           std::uint32_t query_tokens);

// Ideogram 4 resolution-aware logit-normal schedule:
// sigmas[k] = t_k (k = 0..steps) descending from ~1 to ~0, with
// mean = mu + 0.5 * log((H * W) / (512 * 512)), logsnr in [-15, 18].
std::expected<ImageSchedule, std::string> Ideogram4SchedulerSigmas(std::uint32_t height,
                                                                   std::uint32_t width,
                                                                   std::uint32_t steps,
                                                                   double mu = 0.0,
                                                                   double std_dev = 1.75);

// Ideogram 4 per-step guidance weights (in execution order, step 0 = first step):
// V4_QUALITY_48 (45x7 + 3x3), V4_DEFAULT_20 (18x7 + 2x3), V4_TURBO_12 (11x7 + 1x3),
// or constant guidance_scale for other step counts.
std::vector<float> Ideogram4GuidanceSchedule(std::uint32_t steps, float guidance_scale = 7.0f);

// Ideogram 4 scalar timestep sinusoid: scaled = 1e4 * t, half = dim / 2,
// freq[i] = exp(-i * log(1e4) / (half - 1)), [sin, cos], BF16-rounded to F32.
std::vector<float> Ideogram4TimestepSinusoid(std::uint32_t dim, float t);

// Ideogram 4 interleaved M-RoPE 4-plane positions [t, h, w, t]:
// text tokens 0..text_rows-1 at (i, i, i, i); image tokens at (65536, 65536+h, 65536+w, 65536).
std::vector<std::array<std::int32_t, 4>> Ideogram4Positions(std::uint32_t text_rows,
                                                            std::uint32_t grid_h,
                                                            std::uint32_t grid_w,
                                                            bool include_text);

// Ideogram 4 128-channel packed latent denormalization constants (z * scale + shift).
std::span<const float, 128> Ideogram4LatentShift();
std::span<const float, 128> Ideogram4LatentScale();

// The text encoder's rotary tables for positions 0..rows-1 (all three
// M-RoPE sections equal for text): BF16 bits [rows, head_dim] of cos and of
// sin, cat(freqs, freqs) of pos * inv_freq, as Qwen3VLTextRotaryEmbedding.
struct RotaryTables {
  std::vector<std::uint16_t> cos;
  std::vector<std::uint16_t> sin;
};
RotaryTables ImageTextRotary(const ImageTextProfile& p, std::uint32_t rows);

// Source coordinates for a previously checked joint row. Callers validate
// nonzero width/height, row < text_rows + width*height, and signed32 coordinates.
// Odd axes use -ceil(extent/2), independently for height and width.
std::array<std::int32_t, 3> ImageDenoiserPosition(std::uint32_t text_rows, std::uint32_t height,
                                                  std::uint32_t width, std::uint32_t row);

// 4-axis [T, H, W, L] coordinates for Flux2 joint sequences:
// text row r < text_rows -> (0, 0, 0, r); image row i -> (0, i / width, i % width, 0).
std::array<std::int32_t, 4> ImageDenoiserPosition4D(std::uint32_t text_rows, std::uint32_t height,
                                                    std::uint32_t width, std::uint32_t row);

// One condition image's placement in an edit prompt (QwenImage21Pipeline):
// `text_slot_start` is the first <|image_pad|> token index (post-drop for
// denoiser helpers, pre-drop for text encoder M-RoPE helpers), `merged_tokens`
// is (latent_height / 2) * (latent_width / 2), and `latent_height`/`latent_width`
// are the VAE-encoded latent grid dimensions (input_pixels / 16).
struct ConditionImageLayout {
  std::uint32_t text_slot_start = 0;
  std::uint32_t merged_tokens = 0;
  std::uint32_t latent_height = 0;
  std::uint32_t latent_width = 0;
};

// diffusers' calculate_dimensions(target_area, src_width / src_height):
// returns (width, height) rounded to multiples of 32 (at least 32 each).
std::pair<std::uint32_t, std::uint32_t> CalculateQwenImageDimensions(std::uint64_t target_area,
                                                                     std::uint32_t src_width,
                                                                     std::uint32_t src_height);

// QwenImage21Rope 3-axis [frame, height, width] coordinates for a joint
// edit sequence with `conds` interleaved into `text_rows` (each merged token
// expanded to 4 latent tokens) and a `target_height x target_width` target
// image appended. When `conds` is empty, matches ImageDenoiserPosition.
std::vector<std::array<std::int32_t, 3>> ImageDenoiserEditPositions(
    std::uint32_t text_rows, std::span<const ConditionImageLayout> conds,
    std::uint32_t target_height, std::uint32_t target_width);

// Block-causal F32 attention mask [joint, joint] (row-major [q * joint + k])
// for QwenImage21Transformer2DModel: 0.0f where (q >= k) or q and k lie in
// the same image block, -INFINITY elsewhere.
std::vector<float> ImageDenoiserEditMask(std::uint32_t text_rows,
                                         std::span<const ConditionImageLayout> conds,
                                         std::uint32_t target_height, std::uint32_t target_width);

// Qwen3-VL 4-section [t, h, w, 0] interleaved M-RoPE coordinates for a
// prompt of `prompt_rows` tokens containing `pre_drop_conds` vision spans.
std::vector<std::array<std::int32_t, 4>> ImageTextEditMRoPEPositions(
    std::uint32_t prompt_rows, std::span<const ConditionImageLayout> pre_drop_conds);

// Complex rotary frequencies for a joint sequence of `text_rows` text
// tokens then a rectangular `height x width` latent grid, using the
// profile's 3-axis rope_axes (e.g. 16/56/56 for Qwen-Image, 32/48/48 for
// Ming-Image) and rope_theta: F32 [rows, head_dim / 2, 2] (cos, sin).
std::vector<float> ImageDenoiserRotaryRect(const ImageDenoiserProfile& p, std::uint32_t text_rows,
                                           std::uint32_t height, std::uint32_t width);

// The denoiser's complex rotary frequencies for a joint sequence of
// `text_rows` text tokens then a grid x grid target image, as
// QwenImage21Rope computes them: F32 [rows, head_dim / 2, 2] (cos, sin),
// the frame axis' 8 pairs, then height's 28, then width's 28.
std::vector<float> ImageDenoiserRotary(const ImageDenoiserProfile& p, std::uint32_t text_rows,
                                       std::uint32_t grid);

// BF16 bits of float values (round to nearest even), and back.
std::uint16_t ToBf16(float value);
float FromBf16(std::uint16_t bits);

// The VAE's decoded tensor (BF16 [channels, H, W], channels 3 or 4) to the
// image's interleaved 8-bit pixels, as VaeImageProcessor.postprocess and
// numpy_to_pil do: clamp(-1, 1) (the decoder's), (x * 0.5 + 0.5).clamp(0, 1)
// in BF16, then F32 * 255, rounded half to even.
std::vector<std::uint8_t> ImagePixels(std::span<const std::uint16_t> decoded,
                                      std::uint32_t channels, std::uint32_t height,
                                      std::uint32_t width);

// ---------------------------------------------------------------- size adjustment

struct ImageSizeLimits {
  std::uint32_t granule = 16;
  std::uint32_t max_side = 8192;
  std::uint32_t max_pixels = 4194304;
  std::uint32_t default_width = 1024;
  std::uint32_t default_height = 1024;
};

struct AdjustedImageSize {
  std::uint32_t requested_width = 0;
  std::uint32_t requested_height = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  bool adjusted = false;
  std::string log_message;
};

// Adjusts requested dimensions (or defaults if both are 0) to comply with
// model granule and maximum bounds (scaling preserving aspect ratio, then
// rounding down to a granule multiple, at least one granule).
std::expected<AdjustedImageSize, std::string> AdjustImageSize(std::uint32_t requested_width,
                                                              std::uint32_t requested_height,
                                                              const ImageSizeLimits& limits = {});

// Parses "WxH" (case-insensitive 'x') or an empty string (using defaults),
// refusing malformed, non-positive or non-integral values, and adjusts.
std::expected<AdjustedImageSize, std::string> ParseAndAdjustImageSize(
    std::string_view size_str, const ImageSizeLimits& limits = {});

// ---------------------------------------------------------------- media encoding & intake

// Encodes raw interleaved 8-bit pixels into a valid PNG byte stream (RGB
// channels == 3, color type 2; RGBA channels == 4, color type 6) using RFC
// 1950/1951 uncompressed deflate blocks, Adler-32, and CRC-32.
std::expected<std::vector<std::uint8_t>, std::string> EncodePng(
    std::span<const std::uint8_t> pixels, std::uint32_t channels, std::uint32_t height,
    std::uint32_t width);

struct ImageHeaderInfo {
  std::string_view format;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t channels = 0;
  std::uint64_t pixels() const { return std::uint64_t{width} * height; }
};

// Inspects image header metadata without decoding pixel payloads, supporting
// PNG (IHDR), JPEG (SOF0/SOF1/SOF2 markers 0xFFC0..0xFFC2), and WebP (RIFF
// with VP8 /VP8L/VP8X chunks), refusing inputs past max_bytes or max_pixels,
// zero dimensions, or truncated/corrupt headers before any decode.
std::expected<ImageHeaderInfo, std::string> InspectImageHeader(std::span<const std::uint8_t> bytes,
                                                               std::uint64_t max_bytes = 0,
                                                               std::uint64_t max_pixels = 0);

}  // namespace llmp::model

#endif  // LLMP_MODEL_IMAGE_PIPELINE_H_
