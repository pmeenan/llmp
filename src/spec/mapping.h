// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Architecture mappings (D-109; docs/engine-components.md#the-importer): an
// architecture as declarative data, from which a model spec (spec.h) is
// made for a checkpoint of it. A mapping names
//
//   - its slots: the components a model of the architecture has, where
//     (the embedding, every layer or the layers of some types, the final
//     norm, the output head), of which kind and version;
//   - tensor rules: name patterns ("blk.{layer}.attn_q.weight") to a slot's
//     weight role and part, optional ones, and a fallback a tied tensor
//     binds instead (an output head reading the embedding);
//   - parameter rules: source keys (GGUF metadata, config.json) to a
//     slot's parameters, typed, with a transform from a fixed set, per
//     layer type, or a constant (llama.cpp's built-in defaults); several
//     rules for one parameter are tried in order. A rule without a slot is a
//     requirement on the source (a rotation scaling kind the components
//     implement). Each rule is table data that lowers into the mappings' one
//     value language (expr.h) and is evaluated by its one evaluator;
//   - its layer types, one letter a layer repeating from layer 0 (Gemma 2's
//     local and global layers, "lg"), and optionally the source key that
//     lists them as a flag a layer (Gemma 4's sliding-window pattern),
//     which must agree;
//   - the folds (spec.h's catalog) a source container's converter
//     applied, which with the source's own (a v1 artifact's importer's) are
//     the stage's folds;
//   - its default planning policies (planner/policy.h's canonical text),
//     each gated by a source key as a slot is: the patterns and bounds a
//     model of the architecture is planned with, the first migrations'
//     recipes as data (an alias's settings may replace it). The spec
//     module does not parse them; the step source does;
//   - for a drafter's architecture (an assistant), its stage's role and
//     name and what it reads of its target (its KV state, a feature tap):
//     ComposeDrafter makes a two-stage spec of the target's and the
//     drafter's checkpoints, the drafter's tensor rules may bind its
//     target's tensors (the target's token table), and its parameters may
//     read the target's facts (kTargetLastLayer).
//
// Slots may be gated by a source key (a routed-expert block in a
// checkpoint that has experts, a dense one in one that has none); a
// parameter may read a key that lists one value a layer (per_layer:
// Gemma 4's KV head counts); a tensor rule of a layer slot may name a
// tensor without a layer, which every layer of its types binds (a shared
// rotation-factor table), and may apply to some layer types only.
//
// Mappings are compiled in as data and validated like untrusted input
// (ValidateMapping): their slot, tensor, parameter, fold and policy rules
// run no code. Recipes and retained-metadata extraction are declarative
// data interpreted centrally. Synthesize applies one to a
// source: every tensor of the source matches exactly one rule, every
// required role is bound, every parameter resolves. The native importer
// applies them to checkpoints (import/normalize.h) and stores the spec in
// the v1 artifact it writes (D-113); serving reads that stored spec
// (spec/stored.h) and synthesizes none (D-118).

#ifndef LLMP_SPEC_MAPPING_H_
#define LLMP_SPEC_MAPPING_H_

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

#include "format/encoding.h"
#include "format/tensor_format.h"
#include "spec/expr.h"
#include "spec/spec.h"

namespace llmp::spec {

inline constexpr std::size_t kMaxMappingRules = 1024;
inline constexpr std::size_t kMaxLayerTypes = 256;  // a layer-type pattern's letters
// A source's bounds, as untrusted input: tensors (a ModelOpt checkpoint
// keeps every expert's matrices and scales as tensors of their own:
// Qwen3.8's has 301,730; the GGUF reader's own bound is 2^20) and values
// (a config.json flattened, a GGUF's metadata).
inline constexpr std::size_t kMaxSourceTensors = std::size_t{1} << 20U;
inline constexpr std::size_t kMaxSourceValues = std::size_t{1} << 16U;

// The pseudo-slots parameter rules may name besides a mapping's slots: the
// stage (context), its stream (width, streams) and its heads (softcap).
inline constexpr std::string_view kStageSlot = "stage";
inline constexpr std::string_view kStreamSlot = "stream";
inline constexpr std::string_view kHeadsSlot = "heads";
// The layer, expert and shard numbers in a tensor pattern.
inline constexpr std::string_view kLayerField = "{layer}";
inline constexpr std::string_view kExpertField = "{expert}";
inline constexpr std::string_view kShardField = "{shard}";

// kSide: a side input's source (spec.h SideInput, named by its slot), at
// the layers its layers_key names; kMixing: a stage of several streams'
// mixing (spec.h ResidualStream).
enum class Site : std::uint8_t { kEmbedding, kLayer, kFinalNorm, kOutput, kSide, kMixing };

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them triggers -Werror=missing-field-initializers
// in designated initializers.
// The mapping tables' designated initializers fix the field order.
// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
struct SlotRule {
  std::string_view slot{};  // a name, unique in the mapping
  Site site = Site::kLayer;
  std::string_view kind{};  // the component kind
  std::uint16_t version = 1;
  std::string_view layer_types{};  // kLayer: the layer types that have it; empty: every layer
  // A slot some checkpoints of the architecture have: present when the
  // source key `gate` holds an integer above zero, or (gate_absent) only
  // when it is absent or zero. Empty: always present.
  std::string_view gate{};
  bool gate_absent = false;
  // kLayer: present only at the layers the source key names (an integer,
  // or a list of integers: Qwen3.8's n-gram layer); kSide: the layers that
  // read the side input. Empty: every layer of its types (kLayer).
  std::string_view layers_key{};
  // kLayer, kSide: present only at the layers below the count the source
  // key holds (an integer; absent: 0), or (count_above) only at the others
  // (DeepSeek V4's hash-routed first layers). At most one of layers_key
  // and count_key.
  std::string_view count_key{};
  bool count_above = false;
  // count_key counts the stage's last layers instead of its first (Gemma
  // 4's KV-shared layers): the slot is at the layers before them, or
  // (count_above) at them.
  bool count_from_end = false;
  // kLayer, kSide: per-layer 0/nonzero frequency table of length `layers`
  // (MiMo-V2's `moe_layer_freq`). May appear beside `count_key` as an
  // alternative dialect spelling; a source providing both is refused as
  // conflicting. With `count_above == false`, selects entries == 0; with
  // `count_above == true`, selects entries != 0.
  std::string_view freq_key{};
  // When true, `count_key` is a 1-based periodic cadence step
  // (`(layer + 1) % step == 0`, default step 1 when absent; Llama 4's
  // `interleave_moe_layer_step`) rather than a leading/trailing count.
  // `count_above == true` selects layers matching the cadence; false selects
  // the others. If `step_layers_key` is also set and present in the source,
  // its explicit 0-based layer list selects the cadence set.
  bool count_is_step = false;
  std::string_view step_layers_key{};
  // kSide: a side input a layer it is at, named "<slot>_<layer>", its
  // tensor rules' {layer} that layer's, read by that layer alone (a table
  // each layer has of its own: DeepSeek V4's token-hash routing).
  bool per_layer = false;
  // An alternate source spelling for the selector, with its numeric index
  // base (0 or 1). The primary selector always uses zero-based indices.
  std::string_view layers_alias{};
  std::uint8_t alias_index_base = 0;
  // kLayer, under a layer schedule (LayerSchedule): present at a visit only
  // from this pass of its stored layer on (a looped layer's message gates,
  // which read the previous pass and so are absent from its first).
  std::uint16_t from_pass = 0;
};

// A small dense tensor's stored convention, relaid out at import into its
// role's (import/normalize.cc Assemble, import/route.h DenseTranspose). The
// source is one rank-2 dense BF16, F16 or F32 tensor stored [R, C]
// (safetensors order, outermost first: element (r, c) at r * C + c; our ne
// {C, R}); the output is its exact F32 widening (ScalarFold::kIdentity's
// contract), our ne {R, C}:
//   kTranspose:         out[c * R + r] = src[r * C + c]
//   kTransposeReversed: out[c * R + r] = src[(R - 1 - r) * C + c] (the rows
//                       reversed, then transposed: a lag-major [lag, channel]
//                       table as convolution taps, tap j = lag R - 1 - j).
// At most 1 MiB as F32 (262,144 elements). Anything else (quantized, several
// parts, a rank other than 2, stacked, larger; an expert or unbound rule;
// a container the importer does not assemble) is refused, never copied as
// stored; every rule naming the tensor declares the same relayout, and a
// target rule (never matched against the drafter's source) none.
enum class SourceRelayout : std::uint8_t { kNone, kTranspose, kTransposeReversed };

struct TensorRule {
  // kLayerField at most once, and only in a kLayer slot's: a kLayer slot's
  // pattern without it names one tensor that every layer of the rule's
  // types binds (a table the layers share).
  std::string_view pattern{};
  std::string_view slot{};
  std::string_view role{};
  format::PartRole part = format::PartRole::kData;
  bool experts = false;   // an expert array
  bool optional = false;  // may be absent
  // Bound instead when the pattern's tensor is absent (a pattern of its
  // own, with the layer where the rule's has one); an optional rule binds
  // nothing when both are absent.
  std::string_view fallback{};
  // kLayer slots: the layer types whose layers bind it (a layer of another
  // type that has the tensor is refused); empty: every type the slot has.
  std::string_view layer_types{};
  // A drafter's anchor tensor in its target's logical weight role. Composition
  // borrows that role's complete binding, preserving every part and holder
  // stage; never matched against the drafter's own source.
  bool target = false;
  // The tensor binds with the part it holds, whatever it is (a matrix one
  // container keeps whole, kData, and another as its codes beside its
  // scales, kCodes: the scales a rule of their own).
  bool any_part = false;
  // A tensor the spec does not bind (its role empty): its values are the
  // slot's parameters (the n-gram hash's constants, which a GGUF keeps in
  // its metadata and the ModelOpt import as tensors too).
  bool unbound = false;
  // A kLayer slot's layered pattern numbers its tensors from another
  // origin: the tensor of stored layer L is the pattern's at L + offset
  // (Inkling 2's attn_res.attn_queries.<i>, the attention input of stored
  // layer i + 1: offset -1). A layer whose number falls outside the
  // pattern's binds none (an optional rule's).
  std::int8_t layer_offset = 0;
  // The pattern's tensor's stored convention (SourceRelayout); kNone: the
  // role's own.
  SourceRelayout relayout = SourceRelayout::kNone;
  // A drafter tensor that binds the drafter's own tensor when present in the
  // drafter's source, and otherwise borrows from its target stage (using
  // `fallback` if non-empty, else `pattern`).
  bool target_fallback = false;
};

// kInts: a list of integers (from a key only: a GGUF array, the n-gram
// hash's constants).
enum class ValueType : std::uint8_t { kInt, kReal, kBool, kString, kInts };
// Applied to a real value: 1 / x, sqrt(x), 1 / sqrt(x), float32, a product of two keys, or x / 0.1.
enum class Transform : std::uint8_t {
  kNone,
  kReciprocal,
  kSqrt,
  kRsqrt,
  kFloat32,
  kProduct,
  kDivideTenth,
  // A real key's value multiplied by the rule's `value.real` (checked finite).
  kScale,
  // A ratio's real quotient of the numerator key by the square root of the
  // divisor key (Muse Glimmer's query scale: qk_scale_factor / sqrt(head_dim)).
  kQuotientRoot,
  // An integer key's value plus the rule's `value.integer` (checked): a
  // size the source states less a fixed part.
  kPlus,
  // An integer key's value plus the rule's positive `value.integer`, rounded
  // up to a multiple of `value.integer` (a block drafter's injected ring:
  // its window and a 256-cell step of block rows, aligned to CausalMask's
  // 256-cell requirement).
  kPlusRoundUp,
  // An integer key's value K: the last layer below `layers - K` of the
  // layer's own type (a KV-shared layer's source: Gemma 4's
  // num_kv_shared_layers, llama.cpp's n_layer_kv_from_start).
  kLastOfTypeBefore,
  // No key, kInt, a layer slot's: the index `value.text` names of the
  // layer the parameter is read at (kScheduleIndices: the stored layer, the
  // visit, its pass and their counts), a looped layer's pass as data.
  kIndex,
  // A boolean key's logical negation (`!x`).
  kNot,
  // An integer list key's element count as kInt (`list.size()`).
  kListSize,
};

// A rule's constant (when it has no key) or a requirement's value.
struct Literal {
  std::int64_t integer = 0;
  double real = 0.0;
  bool flag = false;
  std::string_view text{};
};

struct ParamRule {
  std::string_view slot{};  // a slot, a pseudo-slot, or empty: a requirement
  std::string_view param{};
  // A layer slot's constant name may hold kLayerField once, which is the
  // layer's number (the per-layer side input a layer reads: "hash_{layer}").
  // kLayer slots: the layer types the rule applies to; empty: every type.
  std::string_view layer_types{};
  std::string_view key{};  // the source key; empty: `value` is the parameter
  std::string_view numerator_key{};
  std::string_view divisor_key{};
  std::string_view
      tensor{};  // an optional kBool parameter set true when this source tensor is present
  std::int32_t tensor_axis = -1;
  bool tensor_absent = false;  // with `tensor`, kBool: set true where the tensor is absent
  ValueType type = ValueType::kInt;
  Transform transform = Transform::kNone;
  Literal value{};
  // A boolean requirement may accept this source string as its literal flag
  // value as well (e.g. a text-only causal setting named "vision").
  std::string_view flag_text{};
  // When no rule resolves, leave the parameter out; a requirement may be absent.
  bool optional = false;
  // kLayer slots, kInt or kReal: the key's value is a list with an entry a
  // layer, the layer's being the value, or one value for every layer
  // (llama.cpp's get_key_or_arr).
  bool per_layer = false;
  // A slot rule that does not apply to a source carrying this fold (spec.h's
  // catalog): a convention the importer's fold already applied to the bytes
  // (a zero-centered norm's flag beside norm.plus_one; D-108 as amended).
  std::string_view unless_fold{};
  // A rule (a requirement too) that applies only when the source key
  // `when_key` holds the string `when_value`, or, with `when_value` empty,
  // only when `when_key` is absent: one key's value selecting what another
  // means (rope.scaling.type selecting what rope.scaling.factor scales). A
  // string-matched flag rule on `when_key` admits these values as ones the
  // mapping implements. A dialect's key spellings respell `when_key` as they
  // respell `key`, and the importer selects it as text.
  std::string_view when_key{};
  std::string_view when_value{};
  std::optional<std::int64_t> when_int{};
  // A rule that applies only at the named stored layer index (kLayer slots).
  std::optional<std::uint32_t> when_layer{};
};

// The indices a layer slot's parameter may read (Transform::kIndex, the
// value language's "layer"/"layers"): the stored layer and the stored
// layers' count, the visit (the stage layer) and the visits' count, the
// visit's pass (how many earlier visits read its stored layer) and its
// stored layer's visits' count.
inline constexpr std::array<std::string_view, 6> kScheduleIndices{"layer",  "layers", "visit",
                                                                  "visits", "pass",   "passes"};

// A stage whose layers visit the stored layers by a schedule (D-141): a
// looped transformer's stored layers [start, end) run `passes` times
// (Inkling 2's loop_config core_start, core_end, num_passes), or a source
// list names each visit's stored layer. Each visit is a stage layer of its
// own (its own state: StateRef by stage layer) whose components bind its
// stored layer's tensors (the same resources every visit: WeightRef names
// a tensor, the catalog charges an extent once); its patterns and
// per-layer values read the stored layer. A source stating none of the
// keys has the identity schedule. Every stored layer is visited; a schedule
// past kMaxLayers visits, or outside the stored layers, is refused.
struct LayerSchedule {
  std::string_view loop_start_key{};  // the loop's first stored layer
  std::string_view loop_end_key{};    // the stored layer past its last
  std::string_view passes_key{};      // its passes (at least 1)
  // Or a list of each visit's stored layer (exclusive with the loop's keys).
  std::string_view visits_key{};
  // When true, Mapping::layer_count_key states the visited layer count
  // (stored + (passes - 1) * (loop_end - loop_start)), not the stored count.
  bool count_is_visits = false;
  bool Empty() const {
    return loop_start_key.empty() && loop_end_key.empty() && passes_key.empty() &&
           visits_key.empty();
  }
};

struct FoldRule {
  std::string_view fold{};       // spec.h's catalog
  std::string_view container{};  // the source container
  bool imported = false;         // an allowed importer fold, never asserted automatically
};

// The planner's default policy for some checkpoints of the architecture,
// in its canonical text (planner/policy.h validates it; here, printable
// lines), gated by a source key as a slot is (SlotRule::gate; empty: every
// checkpoint).
// A rule may hold only within a serving envelope (a family's qualified
// recipe bounded by context and owners: Gemma 4's): a stage context of at
// most `max_context` and at most `max_slots` owners (0: no bound).
// With the policy, how serving composes the recipe's steps where it
// differs from the engine's defaults (engine/wave_composer.h,
// engine/prefill.h): prompt chunks each step alone (no joined prompt
// rows), every step one owner (no joined rows at all), how many of a
// prompt's next chunks are planned ahead (0 to 2) and whether their
// recordings are captured ahead of their runs (Gemma 4's recipe plans one
// future chunk and captures none, and outside its envelope steps each owner
// alone, as its M3 serving did; inside it, since slice J2, its prompts join).
// `prefill_chunk` is the rows of a prompt chunk the recipe was qualified
// at, which serving takes where no setting overrides it (0: the family's
// default): Gemma 4's recipes, by profile.
struct PolicyRule {
  std::string_view container{};
  std::string_view gate{};
  bool gate_absent = false;
  std::uint32_t max_context = 0;
  std::uint32_t max_slots = 0;
  std::string_view text{};
  bool prompts_alone = false;
  // Joined prompt chunks fill a step only up to so many rows (0: no bound;
  // model::Batching::max_prompt_step_rows): the products' measured
  // efficient step width on the qualified device: Qwen3.5's dense and
  // Clef rules, 2,048 on a GB10 (slices J1b and J1c).
  std::uint32_t joined_prompt_rows = 0;
  bool owners_alone = false;
  // The admitted composition's joined read semantics, independent of which
  // backend mechanisms serving selects. Numerical grants remain separate.
  bool common_read = false;
  std::uint8_t prefill_lookahead = 2;
  bool capture_ahead = true;
  std::uint32_t prefill_chunk = 0;
};

// What a drafter's stage reads of its target (spec.h Read): its state by
// its components' contract name, or a feature tap, which the composition
// gives the target (at `point`, layer 0) unless it has one of the name.
// A tap at a layer's output or streams is its target's last layer's (the
// streams before the head's mix: an MTP drafter's).
struct ReadRule {
  ReadKind kind = ReadKind::kState;
  std::string_view name{};
  TapPoint point = TapPoint::kPostFinalNorm;
  // A layer tap at a layer the drafter's source names (rather than its
  // target's last layer): entry `index` of the list `layers_key` holds; with
  // `entering`, the streams entering that layer (the tap after the layer
  // before it; the target's layer count names those leaving its last:
  // DSpark's dflash.target_layers).
  std::string_view layers_key{};
  std::uint32_t index = 0;
  bool entering = false;
  // When true, expands every entry i in 0..list.size()-1 of `layers_key` as
  // `<name>_<i>` (dynamic tap count for unified DSpark drafters).
  bool all_layers = false;
};

struct Mapping;
struct Source;
struct SourceValue;
struct StageRecipe;

// How serving runs a target architecture's models where the engine's
// defaults differ: the architecture's serving recipe as data (D-109: "the
// approved list is data, not a profile in code"), which the runtime's
// settings (runtime/model_settings.cc) and component build
// (runtime/component_build.cc) read instead of naming architectures. What one
// checkpoint is approved for (its envelope, its policy gates) is the
// approval table's (runtime/approvals.h), not this.
//
// An unqualified LLM target mapping (`Mapping::serving == nullptr`) receives
// `kDefaultServingRecipe` via `ServingRecipeOf(mapping)`: batching on
// (the mapping's own `policies` govern `max_decode_rows` and step composition),
// shared route, drafters allowed when configured, `default_draft_rows = 3`,
// `default_wave_read_align = 256`, `default_wave_read_buckets = 0`,
// `chat_thinking = true`, `chat_tools = true`,
// and `frozen_host_masks = true`.
//
// When adding a new family, consider overriding `Mapping::serving` only when:
// - `bounded`, `prefill_rows`, `deep_context` / `deep_prefill_rows`, or
//   `default_context`: the family has a measured context/chunking envelope or
//   attention mask memory bound (e.g., Gemma 3/4, Qwen 3.8, DeepSeek V4).
// - `drafters`, `draft_rows`, `block_drafts`, `mtp_waves`, and the
//   `default_*` drafting priors: the family uses built-in MTP or block
//   speculative drafting. Whether a wave speculates is never a family's: the
//   speed policy chooses it by measured cost (execution/adaptive_wave_mode.h).
// - `chat_thinking`, `chat_tools`, `chat_stops`, `default_thinking`: the
//   family's chat template requires extra stop openers or a non-default
//   thinking channel policy.
// - `serving_rule`: serving uses a step-composition policy distinct from the
//   mapping's admitted default `policies`.
struct TokenRowRecipe {
  std::string_view prefix;
  std::string_view augmentation_token;
  std::uint32_t repetitions;
  std::string_view document_prefix{};
  std::string_view image_pad{};
  std::string_view document_suffix{};
};

struct ServingRecipe {
  // Late interaction retains the normalized projection at every query position.
  const TokenRowRecipe* token_rows = nullptr;
  // Settings. `family` and `name` name its bounded envelope in the
  // settings' bases and refusals ("Gemma", "Gemma3").
  std::string_view family{};
  std::string_view name{};
  // Profile defaults may depend on the admitted envelope. Settings remain
  // preferences; actual component/backend and paid capacity bound execution.
  bool bounded = false;
  // Fallback prompt chunk when no stored ModelSpec is available (0: the
  // engine's default, kDefaultServingRecipe's, D2f-2d). When a stored spec is
  // present, runtime::DerivePrefillChunk derives the chunk dynamically from
  // MoE saturation, 32-bit plane limits, and free workspace budget; a bounded
  // qualified envelope's policy rule names its own (PolicyRule::prefill_chunk).
  std::uint32_t prefill_rows = 0;
  // Above this context, `deep_prefill_rows` (the mask's memory; 0: none).
  std::uint32_t deep_context = 0;
  std::uint32_t deep_prefill_rows = 0;
  // A bounded default context, wider ones an explicit opt-in (0: none).
  std::uint32_t default_context = 0;
  // Whether a drafter may be configured at all.
  bool drafters = true;
  // draft_rows applies without a drafter; within a block drafter's block
  // (block_drafts), else an MTP block's two or three passes.
  bool draft_rows = false;
  bool block_drafts = false;
  // The MTP wave keys apply (draft_vocab, depth_cost_ratio,
  // shared_wave_depth, draft_wave_max, wave_lanes, wave_read_align).
  bool mtp_waves = false;
  // The measured defaults of the drafting and wave settings (their
  // fallbacks under calibration and overrides, runtime/model_settings.h;
  // each measured on a GB10 by the family that sets it; the others keep
  // these, which their serving never reads but draft_rows): drafts a step
  // at most (a block drafter's, at most its block; an MTP block's two or
  // three passes); the draft head's rows a pass reads (0: all); a three-draft
  // step's time over a two-draft step's (execution/draft_schedule.h; 0:
  // its own prior); a request's drafts in a wave of several; how many
  // requests draft in one joined wave (0: no bound); the state a joined
  // wave reads, rounded up to this; and the read classes per doubling of
  // a step's reads (execution::ReadCellsFor; 0: every alignment, since
  // no lone decode attention kernel skips masked cells yet).
  std::uint32_t default_draft_rows = 3;
  // Whether a multi-row verify of this family's target is qualified for
  // speculation without a drafter, which `history_rows` needs: its output's
  // quality measured against an independent reference within that
  // reference's own batch sensitivity (docs/experiments/
  // m35-history-copy-drafts). A recipe that does not mark it refuses the
  // setting.
  bool multirow_verify_qualified = false;
  // ...and only for models whose every attention head size is listed (the
  // verify's attention kernel classes; the qualification holds for what was
  // measured). Empty: any.
  std::span<const std::uint32_t> multirow_verify_head_dims{};
  // Whether D-092's exact verify (the exact_verify setting) is proved for
  // this family: every verify row's logits equal its one-row decode's bit
  // for bit (docs/experiments/m35-vq-verify-equivalence). A recipe that does
  // not mark it refuses the setting.
  bool exact_verify_qualified = false;
  // ...and only for models whose every attention head size is listed (empty:
  // any). Kept separate from multirow_verify_head_dims because multi-row
  // verify equivalence holds across all head sizes while bit-for-bit D-092
  // exact_verify is proved only on the measured Gemma 3/4 GGUF head sizes.
  std::span<const std::uint32_t> exact_verify_head_dims{};
  std::uint32_t default_draft_vocab = 0;
  double default_depth_cost_ratio = 0;
  std::uint32_t default_shared_wave_depth = 0;
  std::uint32_t default_draft_wave_max = 0;
  bool default_wave_lanes = false;
  std::uint32_t default_wave_read_align = 256;
  std::uint32_t default_wave_read_buckets = 0;
  // What of its chat template the chat route serves (its qualified slice,
  // whatever template the model renders: a native match or an owner's
  // override never widens it): thought-channel output allowed and tool
  // declarations accepted, control tokens that end a chat reply beside the
  // template's own stops (Gemma 4's channel and tool-call openers, which no
  // parser here reads), and a request's thinking when it names none
  // (DeepSeek V4's on, as llama-server's /apply-template rendered its
  // references' prompts; unset, the template's own default).
  bool chat_thinking = true;
  bool chat_tools = true;
  std::span<const std::string_view> chat_stops{};
  std::optional<bool> default_thinking{};
  // The runner stages a frozen read's host mask.
  bool frozen_host_masks = true;
  // The serving composition in place of the admitted one (its policy
  // text and how it composes steps); null: the admitted one.
  const PolicyRule* serving_rule = nullptr;
  std::uint32_t wide_context = 0;
};

// The default serving recipe an unqualified target LLM mapping gets when
// `Mapping::serving` is null: batching on (governed by the mapping's own
// `policies`), shared route, and measured defaults (4,096 prefill rows,
// `docs/runtime-serving.md#model-settings`).
inline constexpr ServingRecipe kDefaultServingRecipe{
    .family = "generic",
    .name = "default",
    .prefill_rows = 4096,
    .multirow_verify_qualified = true,
};

// How missing drafter metadata is extracted from the actual target spec and
// the drafter's own tensor inventory. No checkpoint dimensions live here.
enum class ValueOrigin : std::uint8_t {
  kLiteral,
  kContext,
  kWidth,
  kStreams,
  kVocabulary,
  kComponent,
  kTensor,
  kLayerCount,
  kTensorPresent  // a flag: whether any of the drafter's own tensors matches `tensor`
};
struct ValueRule {
  std::string_view key{};
  ValueOrigin origin = ValueOrigin::kLiteral;
  std::string_view kind{}, param{}, tensor{};
  std::uint8_t dimension = 0;
  Literal value{};
  ValueType type = ValueType::kInt;
  bool optional = false;
  bool list = false;          // a scalar component parameter as a one-entry integer list
  std::uint32_t at_most = 0;  // an integer policy default clamped to the actual value
};
struct GateRule {
  std::string_view key{}, kind{}, param{}, container{};
};

// How a drafter architecture's stage drafts (the component build's
// decoding mode): anchored on its target's tapped features and borrowing
// its state (an assistant, a fixed `depth` a unit), a block of proposals
// (at most as many drafts as the drafter's metadata under `depth_key`
// says, filled with the token under `fill_key`), or autoregressive MTP
// passes with catch-up and shared waves.
struct DraftRecipe {
  enum class Shape : std::uint8_t { kAnchored, kBlock, kMtp };
  Shape shape = Shape::kAnchored;
  std::uint32_t depth = 0;
  std::string_view depth_key{};
  std::string_view fill_key{};
  // A block whose first row is its anchor (BlockDraft::anchor_row): depth_key
  // names the block's rows, its proposals one fewer.
  bool anchor_row = false;
  // Optional boolean source key (`sample_from_anchor`): when present,
  // `anchor_row = !sample_from_anchor`; when absent, falls back to `anchor_row`.
  std::string_view sample_from_anchor_key{};
  std::string_view target_architecture{};
  // Additional target architectures this drafter may compose onto (e.g.
  // DFlash2 targets both qwen35 and qwen4exp).
  std::span<const std::string_view> target_architectures{};
  constexpr bool SupportsTarget(std::string_view arch) const {
    if (arch.empty()) return false;
    return arch == target_architecture ||
           std::ranges::find(target_architectures, arch) != target_architectures.end();
  }
  // Only used when the stored drafter carries no kept metadata (old native
  // artifacts). New imports use the same target-spec extraction rules.
  std::span<const ValueRule> values{};
  // A selected draft head's token map (I32 [1, rows], strictly ascending
  // target token IDs; empty: no selected head), and the value that names the
  // draft vocabulary's rows, which serving bounds by draft_vocab and the
  // head's rows (else the target's vocabulary).
  std::string_view head_ids{};
  std::string_view vocab_key{};
  double default_depth_cost = 1.16;
  std::uint32_t small_chunk_rows = 4;
  std::uint32_t small_chunk_max_depth = 2;
};

// A layer type by a source key's value (Mapping::layer_type_key).
struct LayerTypeCode {
  std::int64_t value = 0;
  char type = 0;
  std::string_view label{};
  char symbol = 0;  // optional single-char pattern symbol (e.g. 'M', '*', 'E', '-')
};

// A per-layer list a source states beside its layer types (Muse Glimmer's
// `layer_rope_theta`): entry i is 0 exactly where layer i is of type
// `zero_type`, and every other entry equals the scalar `equals_key`. With
// `confirms_types`, a source stating neither this list nor the mapping's
// `layer_type_key` is refused: the mapping's repeating pattern is not assumed.
struct LayerValueRequirement {
  std::string_view key{};
  char zero_type = 0;
  std::string_view equals_key{};
  bool confirms_types = false;
};

struct SemanticTensorRule {
  std::string_view tensor{};
  std::string_view key{};
  // Zero takes the bounded I64 vector length from its validated source shape.
  std::size_t size = 0;
};

struct TensorAlias {
  std::string_view source{};
  std::string_view canonical{};  // an existing TensorRule pattern
  // The canonical pattern is layered and the source names no layer: the
  // source is layer 0's (a one-layer drafter's "midlayer.*").
  bool layer_zero = false;
  // The canonical pattern names no layer and the source names the stage's
  // one layer (its stage-level tensors stored under it: a GGUF NextN block's
  // `blk.<n>.nextn.enorm.weight`, Mapping::source_layers_key). A stage of
  // more than one layer has no such tensor.
  bool stage_layer = false;
};
struct KeyAlias {
  std::string_view source{};
  std::string_view canonical{};  // an existing selected source key
  // This source dialect fallback applies only when the named primary source key is absent.
  std::string_view unless_present{};
};
struct ScalarRequirement {
  // Refuse this integer by default; require_equal instead admits only it.
  std::string_view key{};
  std::int64_t reject_equal = 0;
  bool require_equal = false;
  std::string_view equals_key{};  // require equality with another selected scalar
  bool positive = false;
  // A legacy ambiguity refusal is waived only by this explicit semantic key.
  std::string_view unless_present{};
  bool optional = false;
  bool boolean = false;  // validate a flag whose two values are both supported
  // A boolean must equal whether this integer source scalar is positive;
  // an absent related scalar is zero (a disabled optional component).
  std::string_view flag_of_positive{};
};
struct TensorPresenceRequirement {
  std::string_view flag{}, tensor{};
  bool when = false;
  // The stated flag must equal the tensor's presence either way (a flag that
  // says whether a weight is applied: the weight absent where it says true,
  // or present where it says false, is refused), not only when it is `when`;
  // `when` is then unused and must stay false.
  bool exact = false;
};
struct ListRequirement {
  std::string_view key{};
  std::size_t size = 0;
  std::span<const std::int64_t> exact{};  // absent: retain the source values
  // Nonzero: the list may hold from `min_size` to `size` entries (trailing
  // entries describe layers the source does not hold), equal to `exact`'s
  // first entries where it is given.
  std::size_t min_size = 0;
  // The key may be absent (the mapping resolves its parameter otherwise).
  bool optional = false;
  bool per_layer = false;
  std::string_view extra_layers_key{};
  // Some converters append type labels for unimported layers without a depth key.
  bool allow_unstated_extra = false;
  // Nonempty: the entries are widths in pairs (rotary sections) of this
  // selected integer key's value, which twice their sum must equal.
  std::string_view sections_of{};
  std::string_view sections_multiplier_key{};
};
struct TensorShapeRequirement {
  std::string_view name{};
  std::span<const std::uint64_t> shape{};
};
struct RowIndexRequirement {
  std::string_view offsets{}, counts{}, tensor{};
  bool operator==(const RowIndexRequirement&) const = default;
};
struct AuxiliaryNamespace {
  std::string_view prefix{};  // literal: dot-terminated, or one whole key; metadata only
  std::string_view reason{};
  // A whole key's integer that must equal a source tensor's extent along
  // `equals_dim` (a vocabulary size its token table states): an inconsistent
  // source is refused. Empty: unchecked.
  std::string_view equals_tensor{};
  std::uint8_t equals_dim = 0;
  // A prefix namespace only: one whole key under it that a parameter rule
  // reads, so it is selected (Classify tries rules first), never auxiliary
  // (Gemma 4's GGUF tokenizer.ggml.padding_token_id under "tokenizer.").
  std::string_view mapped{};
};

// Source spellings and conventions overlay one architecture's component rules.
// Keys rename canonical inputs; parameter overrides replace a selected source
// resolution chain, never the slots or component kinds. Empty optional selectors
// mean all rules for the parameter; an engaged empty key selects a constant.
// A tensor table override changes only the container's source spellings/parts;
// each listed rule still binds a role in the canonical architecture table.
struct SourceKey {
  std::string_view canonical{}, source{};
};
struct ParamOverride {
  std::string_view slot{}, param{};
  std::optional<std::string_view> layer_types{}, key{};
  ParamRule rule{};
};
struct TensorPartOverride {
  std::string_view slot{}, role{};
  bool any_part = true;
};
// Why a dialect's stage context sits below the checkpoint's declared one: a
// source that does not state what a component needs past some position (its
// `param` absent from every `kind` component of the stored stage, while
// `present`, the position, is stated) is served only below it. The runtime
// names `text` in a context refusal.
struct ContextCause {
  std::string_view kind{}, param{}, present{}, text{};
};
// NOLINTBEGIN(clang-analyzer-optin.performance.Padding)
// Field order matches designated initializers across mappings/*.cc (-Werror=reorder-init-list).
struct SourceDialect {
  std::string_view architecture{}, container{};
  // Optional execution-name translation for source subarchitectures. The
  // checkpoint spelling remains in Source; this is the component vocabulary.
  std::string_view execution_architecture{};
  std::span<const std::string_view> source_architectures{};
  std::string_view key_prefix{};
  bool unprefixed_keys = false;
  std::string_view tensor_prefix{}, source_key_prefix{};
  std::string_view layer_count_key{}, source_layers_key{}, trailing_layers_key{}, context_key{},
      softcap_key{}, layer_types{};
  std::string_view layer_type_key{}, layer_type_interval_key{}, layer_flags_key{};
  char layer_flag_type = 0;
  std::span<const LayerTypeCode> layer_type_codes{};
  std::span<const LayerValueRequirement> layer_values{};
  bool explicit_layer_rules = false;
  std::span<const SourceKey> keys{};
  // Replaces the full source parameter chain. This is separate from params,
  // which append source-only rules to the canonical chain.
  bool complete_params = false;
  std::span<const ParamOverride> overrides{};
  std::span<const ParamRule> params{}, defaults{};
  // Optional container-specific tensor spellings/parts. Roles must already
  // exist in the canonical mapping; this only selects the source wire table.
  std::span<const TensorRule> tensors{};
  std::span<const TensorPartOverride> parts{};
  struct SlotSourceOverride {
    std::string_view slot{};
    std::optional<std::string_view> gate{}, layers_key{}, count_key{}, freq_key{},
        step_layers_key{}, layers_alias{};
    std::optional<bool> gate_absent{}, count_above{}, count_is_step{};
    std::optional<std::uint8_t> alias_index_base{};
  };
  std::span<const SlotSourceOverride> slots{};
  std::span<const FoldRule> folds{};
  std::span<const TensorAlias> tensor_aliases{};
  std::span<const KeyAlias> key_aliases{};
  std::span<const AuxiliaryNamespace> auxiliary{};
  std::span<const ScalarRequirement> requirements{};
  std::span<const std::string_view> semantic{}, ignored_tensors{}, null_semantics{};
  std::span<const std::string_view> trailing_ignored_tensors{};
  std::string_view trailing_ignored_key{};
  std::span<const std::string_view> ignored_tensor_prefixes{};
  std::span<const TensorPresenceRequirement> tensor_presence{};
  std::span<const PolicyRule> policies{};
  std::span<const GateRule> gates{};
  std::span<const ListRequirement> lists{};
  std::span<const format::Encoding> encodings{};
  std::optional<bool> extended_components{};
  bool explicit_source_semantics = false;
  std::span<const TensorShapeRequirement> shapes{};
  std::span<const RowIndexRequirement> row_indices{};
  std::span<const SemanticTensorRule> semantic_tensors{};
  std::span<const ValueRule> draft_values{};
  std::span<const ContextCause> context_causes{};
  bool layer_count_is_visits = false;
};
// NOLINTEND(clang-analyzer-optin.performance.Padding)

struct Mapping {
  std::string_view architecture{};  // the checkpoint's (GGUF general.architecture)
  std::span<const std::string_view> source_architectures{};
  std::uint16_t version = 1;  // the mapping's own, for provenance
  PipelineKind pipeline = PipelineKind::kLlm;
  // Optional boolean source key whose `false` value promotes a single-stage
  // mapping to PipelineKind::kDecision (e.g. ministral3's NemotronForDecision
  // with `is_causal: false`, while causal Ministral3ForCausalLM stays kLlm).
  std::string_view decision_when_false_key{};
  // Prefix prepended to unprefixed source keys in layer_count_key,
  // context_key, softcap_key, layer_type_key, layer_flags_key,
  // SlotRule::{gate,layers_key,count_key},
  // ParamRule::{key,numerator_key,divisor_key}, ReadRule::layers_key, and
  // PolicyRule::gate; when empty and !unprefixed_keys, `architecture` is
  // used ("gemma2.block_count" from "block_count").
  std::string_view key_prefix{};
  bool unprefixed_keys = false;
  // Optional prefix stripped from source tensor names before matching
  // TensorRule patterns or TensorAlias source patterns ("language_model.").
  std::string_view tensor_prefix{};
  // Container metadata may nest the same semantic dialect (HF text_config).
  std::string_view source_key_prefix{};
  std::string_view layer_count_key{};
  // Optional: HF counts trunk layers only, so the first NextN layer uses
  // that source index. GGUF states a total layer count, of which the stage's layers
  // (layer_count_key's) are the last, each named by its source index: a
  // GGUF's MTP heads, stored after its trunk (llama.cpp's `blk.<n_layer + i>`
  // with `nextn_predict_layers` of them). The importer names them from 0
  // (canonical `blk.<i>`); a source layer before them maps to nothing.
  std::string_view source_layers_key{};
  // Optional: a source key counting trailing layers of `layer_count_key`'s
  // total that this stage does not hold (a GGUF target that stores its MTP
  // head after the trunk: llama.cpp's `nextn_predict_layers`). The stage's
  // layers are the total less this count; a source layer `blk.<n>` at or past
  // them is not the stage's and is left out (another stage's, or none).
  // In HF sources layer_count_key counts the trunk alone; trailing
  // model.layers.<n> blocks follow it without reducing the count.
  std::string_view trailing_layers_key{};
  std::string_view context_key{};
  std::string_view softcap_key{};
  std::string_view layer_types{};  // one letter a layer, repeating
  // Or each layer's type by a source key listing an integer a layer (its
  // first `layers` entries; entries past them unread: a GGUF's MTP heads'),
  // each value's letter in `layer_type_codes` (DeepSeek V4's compression
  // ratios); `layer_types` then lists the letters. Required when set.
  std::string_view layer_type_key{};
  // Optional positive interval: the first layer_types letter between every
  // Nth layer, its last letter on every Nth. Explicit layer types must agree.
  std::string_view layer_type_interval_key{};
  std::span<const LayerTypeCode> layer_type_codes{};
  std::span<const LayerValueRequirement> layer_values{};
  std::span<const SlotRule> slots{};
  std::span<const TensorRule> tensors{};
  std::span<const ParamRule> params{};
  std::span<const FoldRule> folds{};
  // A source key listing a flag a layer (1 or true where the layer is of
  // type `layer_flag_type`): when the source has it, it must agree with
  // layer_types layer for layer.
  std::string_view layer_flags_key{};
  char layer_flag_type = 0;
  // A drafter's stage name (role kDrafter, see ComposeDrafter), or the
  // explicit CLI selector for a configured spatial component mapping.
  StageRole role = StageRole::kTarget;
  std::string_view stage{};
  // An import-only configured spatial-component topology. Its ordinary
  // Stage is expanded before publication; serving reads only the stored graph.
  const StageRecipe* stage_recipe = nullptr;
  // Independent second encoder sharing the same source and tensor table.
  const StageRecipe* paired_encoder = nullptr;
  std::span<const ReadRule> reads{};
  // The default planning policy: the first rule whose gate holds (each
  // text at most kMaxPolicyText bytes of printable lines, each ending in
  // '\n'); none: the planner's default policy (every pattern).
  std::span<const PolicyRule> policies{};
  // How serving runs its models (a target's) or drafts (a drafter's);
  // when `serving` is null on a target LLM mapping, `ServingRecipeOf`
  // supplies `kDefaultServingRecipe`.
  const ServingRecipe* serving = nullptr;
  const DraftRecipe* draft = nullptr;
  const Mapping* companion = nullptr;
  // Empty only for the container-neutral synthesis fixture; serving always
  // selects an explicit architecture/container/version entry.
  std::span<const std::string_view> containers{};
  std::span<const GateRule> gates{};
  // Source normalization rules for checkpoints of `containers`.
  std::span<const TensorAlias> tensor_aliases{};
  std::span<const KeyAlias> key_aliases{};
  std::span<const AuxiliaryNamespace> auxiliary{};
  std::span<const ScalarRequirement> requirements{};
  std::span<const ListRequirement> lists{};
  std::span<const format::Encoding> encodings{};
  bool extended_components = false;
  std::span<const TensorShapeRequirement> shapes{};
  std::span<const RowIndexRequirement> row_indices{};
  std::span<const std::string_view> semantic{};
  std::span<const std::string_view> ignored_tensors{};
  // Tensors of these source patterns at the stage's last N layers, N the
  // integer of `trailing_ignored_key` (absent: 0): a converter's tensors no
  // component reads there (Gemma 4's KV-shared layers' own K, V and K norm),
  // accounted for and not imported.
  std::span<const std::string_view> trailing_ignored_tensors{};
  std::string_view trailing_ignored_key{};
  std::span<const std::string_view> null_semantics{};
  std::span<const std::string_view> ignored_tensor_prefixes{};
  std::span<const TensorPresenceRequirement> tensor_presence{};
  std::span<const SemanticTensorRule> semantic_tensors{};
  std::span<const SourceDialect> dialects{};
  // The stage's layer schedule over its stored layers (identity when empty).
  LayerSchedule schedule{};
};

// Invocation-local interpretation. It owns only the resolved rule arrays;
// registry entries and serving keep the canonical Mapping. Moving preserves
// the arrays' addresses; copying could leave spans pointing into another owner.
struct ResolvedMapping {
  explicit ResolvedMapping(const Mapping& canonical) : mapping(canonical) {}
  ~ResolvedMapping() = default;
  ResolvedMapping(ResolvedMapping&&) = default;
  ResolvedMapping& operator=(ResolvedMapping&&) = default;
  ResolvedMapping(const ResolvedMapping&) = delete;
  ResolvedMapping& operator=(const ResolvedMapping&) = delete;
  Mapping mapping;
  std::vector<ParamRule> params;
  std::vector<TensorRule> tensors;
  std::vector<SlotRule> slots;
  std::vector<DraftRecipe> drafts;
};
const SourceDialect* FindSourceDialect(const Mapping& mapping, std::string_view architecture,
                                       std::string_view container);
bool SupportsSource(const Mapping& mapping, std::string_view architecture,
                    std::string_view container);
// The dialect's account of a stored target stage's capped context
// (ContextCause), if one applies to `model`.
std::optional<std::string_view> StageContextCause(const Mapping& mapping,
                                                  std::string_view source_architecture,
                                                  std::string_view container,
                                                  const ModelSpec& model);
std::expected<ResolvedMapping, std::string> ResolveSourceMapping(const Mapping& canonical,
                                                                 std::string_view architecture,
                                                                 std::string_view container);
std::span<const FoldRule> SourceFolds(const Mapping& mapping, std::string_view architecture,
                                      std::string_view container);

constexpr std::string_view KeyPrefix(const Mapping& mapping) {
  if (mapping.unprefixed_keys) return {};
  return mapping.key_prefix.empty() ? mapping.architecture : mapping.key_prefix;
}

constexpr std::string_view UnprefixedKey(const Mapping& mapping, std::string_view key) {
  const std::string_view prefix = KeyPrefix(mapping);
  if (!prefix.empty() && key.size() > prefix.size() && key.starts_with(prefix) &&
      key[prefix.size()] == '.') {
    return key.substr(prefix.size() + 1);
  }
  return key;
}

inline std::string CanonicalKey(const Mapping& mapping, std::string_view key) {
  const std::string_view prefix = KeyPrefix(mapping);
  if (key.empty() || prefix.empty() || key.starts_with("llmp.") || key.starts_with("tokenizer.") ||
      key.starts_with("general.") || key.starts_with("split.") ||
      (key.size() > prefix.size() && key.starts_with(prefix) && key[prefix.size()] == '.')) {
    return std::string(key);
  }
  std::string out;
  out.reserve(prefix.size() + 1 + key.size());
  out.append(prefix);
  out.push_back('.');
  out.append(key);
  return out;
}

constexpr bool IsCanonicalKey(const Mapping& mapping, std::string_view rule_key,
                              std::string_view candidate_key) {
  if (rule_key.empty() || candidate_key.empty()) return false;
  const std::string_view prefix = KeyPrefix(mapping);
  if (prefix.empty() || rule_key.starts_with("llmp.") || rule_key.starts_with("tokenizer.") ||
      rule_key.starts_with("general.") || rule_key.starts_with("split.") ||
      (rule_key.size() > prefix.size() && rule_key.starts_with(prefix) &&
       rule_key[prefix.size()] == '.')) {
    return candidate_key == rule_key;
  }
  return candidate_key.size() == prefix.size() + 1 + rule_key.size() &&
         candidate_key.starts_with(prefix) && candidate_key[prefix.size()] == '.' &&
         candidate_key.substr(prefix.size() + 1) == rule_key;
}

constexpr bool MatchesCanonicalKey(const Mapping& mapping, std::string_view rule_key,
                                   std::string_view candidate_key) {
  if (rule_key.empty() || candidate_key.empty()) return false;
  return UnprefixedKey(mapping, rule_key) == UnprefixedKey(mapping, candidate_key);
}

constexpr std::string_view StripSourceTensorPrefix(const Mapping& mapping, std::string_view name) {
  if (!mapping.tensor_prefix.empty() || mapping.source_key_prefix.empty()) return name;
  if (name.starts_with("language_model.")) return name.substr(15);
  if (name.starts_with("model.language_model.lm_head.")) return name.substr(21);
  if (name.starts_with("model.language_model.")) return name.substr(15);
  return name;
}

// The effective serving recipe for `mapping`: its explicit `serving` recipe
// when set, or `kDefaultServingRecipe` for any target component-engine mapping.
constexpr const ServingRecipe* ServingRecipeOf(const Mapping& mapping) {
  if (mapping.serving != nullptr) return mapping.serving;
  if (mapping.role == StageRole::kTarget &&
      (mapping.pipeline == PipelineKind::kLlm || mapping.pipeline == PipelineKind::kEmbedding)) {
    return &kDefaultServingRecipe;
  }
  return nullptr;
}
inline constexpr std::size_t kMaxPolicyText = 4096;

// The target's facts a drafter mapping's parameters may read, as source
// keys ComposeDrafter adds: kTargetLastLayer followed by a layer-type
// letter of the target's mapping is the target's last layer of that type
// (a target whose layer types a key gives, layer_type_key, gives none).
inline constexpr std::string_view kTargetLastLayer = "llmp.target.last_layer.";

// Keys of a transformers (MLX, EXL3) config that never change the math of
// the model a mapping imports: provenance, framework and training options,
// tokenizer and media token ids, generation defaults. A key of such a
// source that its mapping neither reads nor classifies is accepted only as
// one of these, and otherwise refused, so no math-bearing key is dropped
// silently (D-125 as amended). Each entry is one whole key, or a prefix
// ending in '.'.
std::span<const AuxiliaryNamespace> HfProvenanceKeys();
// The same for a diffusers component's config.json: its own provenance
// keys (`_class_name`, `_diffusers_version`, ...) besides the HF ones.
std::span<const AuxiliaryNamespace> DiffusersProvenanceKeys();
// The index in `keys` of the entry `key` is: the key itself, or the key
// under its model sub-configs (each leading "text_config.",
// "vision_config." or "audio_config." segment stripped:
// "text_config.use_cache" is "use_cache"; "router_config.top_k" is not
// "top_k").
std::optional<std::size_t> ProvenanceIndex(std::span<const AuxiliaryNamespace> keys,
                                           std::string_view key);

// The compiled mappings, and the one for an architecture.
std::span<const Mapping* const> Mappings();
const Mapping* FindMapping(std::span<const Mapping* const> mappings, std::string_view architecture,
                           std::string_view container, std::uint16_t version = 1);
// Without a container: the first version-1 mapping of the architecture in
// Mappings()' order (several containers' mappings may share one, as qwen2,
// gemma4, muse-glimmer and dflash2 do; they are one canonical model, so the
// properties its callers read, a serving recipe or a draft recipe, agree).
// A caller that needs the container's own mapping passes the container.
const Mapping* FindMapping(std::string_view architecture);
const Mapping* FindMapping(std::string_view architecture, std::string_view container,
                           std::uint16_t version = 1);
std::expected<void, std::string> ValidateMapping(const Mapping& mapping);

// Every source key the mapping reads (its layer, slot, parameter, read and
// policy keys), each once: what a stored drafter's kept metadata is read
// for (its values are the source's, as the importer read them).
std::vector<std::string> SourceKeys(const Mapping& mapping);

// A source's metadata value: an integer, a real, a flag or a string.
struct SourceValue {
  std::string key{};
  ParamValue value{};
  bool operator==(const SourceValue&) const = default;
};

// An environment of a source's values (expr.h), by key, the first match.
class SourceValuesEnv final : public Env {
 public:
  explicit SourceValuesEnv(std::span<const SourceValue> values) : values_(values) {}
  std::expected<Datum, std::string> Value(std::string_view name) const override;

 private:
  std::span<const SourceValue> values_;
};

// A requirement (a ParamRule without a slot) over a source's values, as
// the importer checks it before synthesis and Synthesize again: it does not
// apply (its gate does not hold, or it is optional and the key absent), it
// holds, the key is absent, or its value is not the one the mapping's
// components implement.
enum class RequirementState : std::uint8_t { kNotApplied, kHolds, kAbsent, kDiffers };
std::expected<RequirementState, std::string> CheckRequirement(const Mapping& mapping,
                                                              const ParamRule& rule,
                                                              const Env& env);

// Whether `key` can name a source value (and a mapping's tensor name):
// 1 to kMaxText bytes of printable ASCII without space, quotes, backslash
// or braces. Synthesize refuses values under any other key.
bool IsSourceKey(std::string_view key);

// A source's tensors as the mapping sees them.
struct FoldReceipt {
  std::string name{};
  std::vector<std::string> tensors{};
  bool source = false;  // Already present in the checkpoint, not applied by this importer.
};
struct SourceTensor {
  std::string name{};
  format::TensorFormat format{};
  format::PartRole part = format::PartRole::kData;
  bool experts = false;
  // Artifact resource identity for tied aliases; empty means name itself.
  std::string storage{};
};
struct Source {
  std::string architecture{};
  std::string container{};  // a checkpoint's ("gguf", "safetensors"); a v1 artifact's manifest's
  std::vector<SourceTensor> tensors{};
  // Folds the tensors carry beyond the container converter's (the mapping's
  // FoldRules): a v1 artifact's importer's (spec/stored.h SourceOf). The
  // stage made of the source lists them, so that no component applies one
  // again.
  std::vector<std::string> folds{};
  // Complete authenticated artifact preprocessing; absent for a raw checkpoint.
  std::vector<FoldReceipt> preprocessing{};
};

// The actual target head's rows (its stored tensor geometry).
std::expected<std::uint32_t, std::string> Vocabulary(const ModelSpec& model, const Source& source);

struct PolicyContext {
  std::string_view architecture{}, container{};
};
// NOLINTEND(readability-redundant-member-init)

// Retained policy facts derive from components, never architecture names.
std::vector<SourceValue> PolicyGates(const Mapping& mapping, const ModelSpec& model,
                                     std::string_view container,
                                     std::string_view architecture = {});
std::expected<std::span<const PolicyRule>, std::string> PolicyRules(const Mapping& mapping,
                                                                    PolicyContext context = {});
std::expected<std::vector<SourceValue>, std::string> ExtractValues(const Mapping& mapping,
                                                                   const ModelSpec& target,
                                                                   const Source& target_source,
                                                                   const Source& source);

// The serving envelope a policy is chosen for: the stage's context and the
// owners it serves (0: unknown; an envelope-bounded rule then never holds).
struct Envelope {
  std::uint32_t context = 0;
  std::uint32_t slots = 0;
};

// The default policy rule `mapping` gives a source with `values` (its
// first policy rule whose gate and envelope hold; null when none does),
// and its text (empty when none does).
std::expected<const PolicyRule*, std::string> DefaultRule(const Mapping& mapping,
                                                          std::span<const SourceValue> values,
                                                          const Envelope& envelope = {},
                                                          PolicyContext context = {});
std::expected<std::string_view, std::string> DefaultPolicy(const Mapping& mapping,
                                                           std::span<const SourceValue> values,
                                                           const Envelope& envelope = {},
                                                           PolicyContext context = {});

// The spec `mapping` makes of `source` with `values`: one target stage
// bound to artifact 0, validated. A drafter's mapping is refused (it
// composes with its target: ComposeDrafter).
std::expected<ModelSpec, std::string> Synthesize(const Mapping& mapping, const Source& source,
                                                 std::span<const SourceValue> values);

// `target` (a spec whose first stage is its target, made by
// `target_mapping`) with a drafter stage the drafter's mapping makes of
// its source and values, bound to the next artifact index: the drafter's
// reads of the target, its target-tensor bindings (WeightBinding::stage),
// its own source's folds (never the target's), and the target's taps it
// reads added to the target stage. The values gain the target's facts
// (kTargetLastLayer). Validated.
std::expected<ModelSpec, std::string> ComposeDrafter(const ModelSpec& target,
                                                     const Mapping& target_mapping,
                                                     const Mapping& drafter, const Source& source,
                                                     std::span<const SourceValue> values);

}  // namespace llmp::spec

#endif  // LLMP_SPEC_MAPPING_H_
