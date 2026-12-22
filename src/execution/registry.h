// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The implementation registry and plans (D-053;
// docs/backend-proof.md#dispatch-and-implementations-d-053), as small as
// backend-proof P1 needs them: the operation contract, and with it this
// interface, is settled at P6.
//
// A kernel module declares each implementation it compiles, and a program
// builds the registry from those declarations; the execution layer never
// includes a kernel module (docs/architecture.md#layers-and-dependency-rules).
// An implementation absent from a build, because its module or the device
// code is not compiled in, is never declared, so the registry never sees it.
//
// A plan names one implementation for each of its operations, with the
// identity that implementation had when the plan was made, and the plan's
// identity is a digest of those identities in order: changing any
// operation's implementation, or an implementation's identity, changes the
// plan's. Resolving a plan against a registry binds every operation to the
// implementation it names, or rejects the whole plan with the first
// operation that does not bind: an implementation this build lacks is
// unsupported (BP-S4), one whose identity has changed is stale (BP-S2),
// and neither is ever replaced by another implementation of the operation.
//
// An implementation may also declare its capability (D-108): the IR
// operation it computes, the operand encodings and layouts, devices and
// shapes it takes, and its rung on the format ladder. Candidates() lists
// those that compute a node, measured speed first and the ladder's order
// after, for a planner to choose from; the plan names one typed IR operation.

#ifndef LLMP_EXECUTION_REGISTRY_H_
#define LLMP_EXECUTION_REGISTRY_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "execution/rank_data.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ir/op.h"

namespace llmp::execution {

// The operations the implementations cover (kernels/ggml/ops.h,
// kernels/exl3/linear.h and launch.h).
// Compatibility values produced by an owned backend under the qualified
// build/install boundary. Values alone do not authenticate their producer.
// recipe: implementation/source/launch provenance; build: qualified build;
// selection: actual immutable device/library/math configuration.
struct BackendDeclaration {
  base::Sha256Digest recipe{};
  base::Sha256Digest build{};
  base::Sha256Digest selection{};
  bool operator==(const BackendDeclaration&) const = default;
};

// ---------------------------------------------------------------- capabilities

// What an implementation computes, for selection (D-053, D-108): its
// operation, the operand encodings and layouts it takes, the devices and
// shapes it runs on, and where it sits on the format ladder. A planner
// asks Candidates() for the implementations that compute a node, measured
// first, then in the ladder's order; a plan still names exactly one.
//
// The ladder's runtime rungs; rungs 3 and 4 (a lossless relayout, an
// opt-in lossy transcode) are import's, and give a tensor another format
// rather than an implementation another rung.
enum class Rung : std::uint8_t {
  kNative = 1,        // a kernel for the encoding on this device
  kOnChipDecode = 2,  // decode in registers and shared memory to a supported matrix path
  kBf16Decode = 5,    // decode on chip to BF16, slower
  kPrimitive = 6,     // the fused kind's primitive decomposition
};

// Whether an implementation expands a weight into device memory while it
// runs (D-052's bounded reconstruction into funded workspace, GGML's cuBLAS
// path). Never for a decode-shaped product (D-108).
enum class Expansion : std::uint8_t {
  kNone,
  kTransientWorkspace,
  // Float product groups may widen F16/BF16 weights when F32 precision is
  // explicitly requested. Default-precision and F32 weights do not widen,
  // nor does a state operand (OperandSource::kState: a K/V cache read
  // widened as a prefill's product widens it, not a weight).
  kDenseF32Accumulation,
};

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke
// -Werror,-Wmissing-designated-field-initializers in includers. The formats one operand may have
// (an empty list: any).
struct OperandRule {
  std::uint8_t operand = 0;  // its position among the node's sources
  std::span<const format::Encoding> encodings{};
  std::span<const format::Layout> layouts{};
};

// Device facts an implementation needs or forbids, as the device's provider
// reports them. Portable across GPU backends (CUDA, Metal, Vulkan, HIP).
enum DeviceFeature : std::uint32_t {
  kBf16Mma = 1U << 0U,
  kInt8Mma = 1U << 1U,
  kFp8Mma = 1U << 2U,
  kHwFp8 = kFp8Mma,
  kFp4Mma = 1U << 3U,
  kHwFp4 = kFp4Mma,
  kBlockScaledMma = 1U << 4U,
  kF16Mma = 1U << 5U,
  kClusters = 1U << 6U,
  kPdl = 1U << 7U,
  kTma = 1U << 8U,
  kDp4a = 1U << 9U,
};
using Feature = DeviceFeature;

// Standard portable capability flags for a CUDA compute capability
// (major * 10 + minor; 0 for non-CUDA / unknown devices).
constexpr std::uint32_t FeaturesForArch(std::uint32_t arch) {
  std::uint32_t features = 0U;
  if (arch >= 70U) features |= kDp4a;
  if (arch >= 75U) features |= kInt8Mma;
  if (arch >= 80U) features |= kF16Mma | kBf16Mma;
  if (arch >= 89U) features |= kHwFp8;
  if (arch >= 90U) features |= kClusters | kPdl | kTma;
  if (arch >= 100U) features |= kHwFp4 | kBlockScaledMma;
  return features;
}

// Whether a device is of the profile the GB10-measured fast paths and
// tunings stand for, from queried facts only: every feature the probe reports
// for its architecture (block-scaled, FP4, FP8, F16/BF16/INT8 MMA, PDL, TMA,
// clusters) and memory shared with the host (the provider's integrated
// attribute, CUDA's cudaDevAttrIntegrated). The decisive fact at most sites
// is memory bandwidth (upstream GGML measured its MMVQ prefetch as a loss on
// the discrete, higher-bandwidth parts); integration is the queried fact
// that separates the measured case today. Another integrated device of the
// class (Jetson Thor) inherits them, untested; discrete parts and devices
// without the features keep the generic default. Each site names what
// decides it.
constexpr bool IntegratedBlockScaledProfile(std::uint32_t arch, bool integrated) {
  constexpr std::uint32_t kMeasured =
      kInt8Mma | kF16Mma | kBf16Mma | kHwFp8 | kClusters | kPdl | kTma | kHwFp4 | kBlockScaledMma;
  return integrated && (FeaturesForArch(arch) & kMeasured) == kMeasured;
}

// The device architectures (the provider's number: CUDA's major · 10 +
// minor) and features an implementation runs on.
struct DeviceRange {
  std::uint32_t min_arch = 0;
  std::uint32_t max_arch = 0xFFFFFFFFU;
  std::uint32_t needs = 0;    // DeviceFeature bits, all required
  std::uint32_t forbids = 0;  // DeviceFeature bits, none permitted
};

// The product shapes it takes: rows (tokens) in range, K and N multiples.
struct ShapeRule {
  std::uint64_t min_rows = 1;
  std::uint64_t max_rows = ~std::uint64_t{0};
  std::uint64_t k_multiple = 1;
  std::uint64_t n_multiple = 1;
};

struct CapabilityQuery;

// Its text and lists point into the declaring module's static tables.
// Designated initializers across src/ and tests/ rely on the declaration order.
// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
struct Capability {
  ir::OpKey op{};
  std::span<const OperandRule> operands{};
  DeviceRange device{};
  ShapeRule shape{};
  Rung rung = Rung::kNative;
  Expansion expansion = Expansion::kNone;
  // Its results differ from the encoding's definition beyond the
  // operation's accepted arithmetic (an opt-in quality trade, per alias).
  bool lossy = false;
  bool row_invariant = false;  // usable in D-092 verify plans
  bool capturable = true;      // recordable for replay
  // The implementation group its module resolves inside, such as
  // "ggml.mul_mat" (upstream's routing); empty when it stands alone.
  std::string_view group{};
  std::uint16_t priority = 0;  // higher first, until a measured rank decides
  // It runs only with explicit tuning/algorithm qualification. Ordinary
  // tuples pin the exact shape (EXL3's cuBLASLt algorithms per GEMM); an
  // explicitly qualified row class can cover positive rows with exact K/N.
  bool needs_tuning = false;
  // The most consecutive nodes of its operation it runs as one launch (a
  // planner's batch, planner/pattern.h: grouped KV stores); 0, one node.
  std::uint16_t batch = 0;
  // An exact host predicate beyond the rules above (upstream's routing and
  // the like); the variant names what it checks.
  bool (*accepts)(const CapabilityQuery&) = nullptr;
  // The module's own steps a node it computes launches, where they are
  // others' than its name (a sequence of kernels, or a member of a family
  // its module names otherwise): what its lowering compares its launches
  // against. Empty: its name's.
  std::span<const std::string_view> launches{};
  // Its typed operation's state operands require a proven contiguous
  // span. A shape-only query has no such fact. Other implementations of
  // the same formula can omit this requirement and compute its copies.
  bool needs_state_span = false;
  // The implementation (by name) this one is a split form of: its
  // first-stage and second-stage operations compute the same values as that
  // one's single operation (XM1: prepared_fp8_gemm splits fp8_gemm at its
  // input quantization). A planner rewrite that substitutes the split form
  // for an incumbent checks the incumbent is this one. Empty: none.
  std::string_view splits{};
  // A group may contain paths that do not expand. Its module can prove
  // whether the concrete query uses the declared expansion; null means
  // every matching query expands. The variant/source identity covers it.
  bool (*expands)(const CapabilityQuery&) = nullptr;
  // A newly available fused implementation needs measured preference before
  // an automatic rewrite elides incumbent primitive operations. Direct typed
  // operations and explicit rank selections remain available.
  bool fusion_needs_measurement = false;
  // A shared scalar implementation may have native-copy and decode paths.
  // The declared rung is its conservative default; concrete operand facts
  // choose the actual path without adding implementation aliases.
  Rung (*rung_for)(const CapabilityQuery&) = nullptr;
  // Actual conversion/accumulation recipe, including a group's resolved path.
  // Absent or unspecified facts cannot justify input-preparation sharing.
  // The module's variant identifies the concrete numerical definition.
  ir::ProductArithmetic (*product_arithmetic)(const CapabilityQuery&) = nullptr;
  // Its output 0 holds source 0's rows' pitch (source 0's ne[0] elements a
  // row) rather than its own ne[0]: a selected routing whose ids are a view
  // of the whole sort (GGML's fused top-k). Readers that address its bytes
  // (views, reshapes, permutes) and values the step returns or keeps then
  // read a compact copy, which the planner makes.
  bool pitched_output = false;
  // Performance preference among legal schedules; never changes admission.
  // Explicit and device measured ranks take precedence. The implementation
  // variant/source identity covers the policy, as for accepts/rung_for.
  std::uint16_t (*priority_for)(const CapabilityQuery&) = nullptr;
};

// An output's format in a capability query: the operand at this index
// plus the output's (its rules and predicates may constrain the result's
// encoding and layout; a source's index is below it).
inline constexpr std::uint8_t kOutputOperand = 128;

// One operand's format, as a node has it. The encoding's parameters (an
// EXL3 trellis's rate and codebook) and the operand's logical extents
// (ne[0] innermost; 0 where the asker gives none) are for a capability's
// predicate, whose kernel takes only some (GGML's owner attention: its
// heads, cells and each owner's cache): the rules match encodings and
// layouts only.
// Optional concrete descriptor information; query-owned values, never
// borrowed spans. Root alignment is an explicit allocator/binding guarantee,
// not inferred from a logical offset. Zero means no such guarantee.
struct OperandMemory {
  std::array<std::uint64_t, 4> nb{};
  std::uint64_t view_offset = 0;
  // Real allocations cannot require an alignment at or above 2^55. Packing
  // the alias facts here keeps this frequently copied inventory at 48 bytes.
  std::uint64_t root_alignment : 55 = 0;
  // Which sources share storage: 1 + the index of the first source whose
  // storage root is this operand's (its own where no earlier one shares it),
  // where the asker selects over a graph's node; 0 where it does not know
  // (descriptors alone), and that node's own selection decides.
  std::uint64_t root_group : 8 = 0;
  std::uint64_t is_view : 1 = 0;
};

// What an operand's bytes are, where the asker knows: a selection over a
// graph's node says (planner/select.h BindingOf); a query of descriptors
// alone (a matcher's node that does not exist yet) leaves it unknown, and
// the selection of the node it makes, over its graph, decides.
enum class OperandSource : std::uint8_t {
  kUnknown,
  // Computed in the step, an input or a constant, state, or part of a
  // weight.
  kOther,
  // A bound weight's bytes, whole and unchanged: the weight itself, or a
  // reshape of all of it (a stored table regrouped).
  kWholeWeight,
  // A request's state or a view of it (a K/V cache read): never a weight's
  // bytes, so D-108's read-each-weight-once rule does not govern it.
  kState,
};
// A whole weight as it is stored (kWholeWeight's): its rank and matrices.
// Four bytes, in OperandFormat's padding; its extents are the operand's
// (a reshape keeps the bytes and the element count).
struct StoredWeight {
  std::uint8_t rank = 0;
  std::uint8_t stacked = 1;
  bool expert_array = false;  // all experts as one tensor along ne[2]
};
struct OperandBinding {
  OperandSource source = OperandSource::kUnknown;
  StoredWeight stored{};
};
static_assert(sizeof(OperandBinding) == 4);

struct OperandFormat {
  std::uint8_t operand = 0;
  // Matrices joined along ne[1], each with its own optional tensor scale.
  std::uint8_t stacked = 1;
  format::Encoding encoding = format::Encoding::kF32;
  format::Layout layout = format::Layout::kDense;
  std::optional<std::uint8_t> rank{};  // exact logical rank when a graph supplies it
  format::EncodingParams params{};
  OperandBinding binding{};
  std::array<std::uint64_t, 4> ne{};
  std::optional<OperandMemory> memory{};
};

// The planner option a stage's policy lists where its checkpoint declared
// W4A4 (planner/policy.h ProductPolicy::declared_fp4_inputs; D-130's
// carve-out): FP4 products of FP4 activations are then the checkpoint's own
// arithmetic, which an implementation may take only on this option.
inline constexpr std::string_view kDeclaredFp4Inputs = "declared_fp4_inputs";
// Likewise where its checkpoint declared FP8 activations (ProductPolicy::
// declared_fp8_inputs; FP8P): block-FP8 products of such weights may quantize
// their input to FP8 (W8A8), the checkpoint's own arithmetic.
inline constexpr std::string_view kDeclaredFp8Inputs = "declared_fp8_inputs";
// Where the alias opted into int8 activations for NVFP4 weights' decode
// products (ProductPolicy::nvfp4_int8_activations; XM8c's lossy mode, D-108,
// set by no setting or mapping, only by an experiment's diagnostic policy):
// the dp4a W4A8 products may quantize their input to int8 per 16-value block.
inline constexpr std::string_view kNvfp4Int8Inputs = "nvfp4_int8_inputs";
// Where the stage's policy lets a declared-W4A4 checkpoint's verify-plan
// decode products take its FP4 input (ProductPolicy::declared_fp4_decode,
// XM8c; with kDeclaredFp4Inputs): the checkpoint's own arithmetic, off by
// default until its end-to-end cell is measured faster.
inline constexpr std::string_view kDeclaredFp4Decode = "declared_fp4_decode";

struct SelectionPolicy {
  // Products of at most this many rows are decode-shaped: never a
  // transient expansion (D-108).
  std::uint64_t max_decode_rows = 16;
  // Lossy implementations are candidates only by the alias's opt-in.
  bool allow_lossy = false;
  // The most rows a row-at-a-time form (a vector product, the selected
  // routing) takes, where the policy bounds them below their kernels' own
  // limits (planner/policy.h vector_rows); zero: no such bound.
  std::uint64_t vector_rows = 0;
  // Known generic planner options, when a planner supplied a policy. Absent
  // means a direct typed query; it does not invent or replace a policy.
  std::optional<std::span<const std::string_view>> options{};
};

// A measured order among implementations (lower first), where one exists;
// it ranks across rungs, and what it ranks precedes what it does not.
struct MeasuredRank {
  std::string_view implementation{};
  std::uint32_t rank = 0;
};

// A shape or explicitly declared row class qualified on this device (a pinned
// algorithm, a measured launch configuration): what a capability that
// needs_tuning requires of the query. The name points into the tuning
// record, which outlives the query.
struct TunedShape {
  std::string_view implementation{};
  std::uint32_t rows = 0;
  std::uint32_t k = 0;
  std::uint32_t n = 0;
  // Some algorithms are pinned separately for F16 and F32 output (EXL3
  // reconstruction). When present, a query must name that exact first
  // output operand; an omitted output is not evidence for the pin.
  std::optional<format::Encoding> output_encoding{};
  // Exact EXL3 packed pin rate; zero keeps the format-independent contract.
  std::uint8_t weight_bits = 0;
  // Qualification of the algorithm across positive row counts. The canonical
  // key has rows==1; K/N, output type, rate and capability limits stay exact.
  // This is a correctness/eligibility class, not a measured speed rank.
  bool all_rows = false;
  // Codebook-based weights require an exact codebook qualification; absence
  // qualifies only weights whose format uses no codebook.
  std::optional<format::Codebook> weight_codebook{};
  // Optional weight encoding match (e.g. quantized block formats sharing K/N).
  std::optional<format::Encoding> weight_encoding{};
  // True when a live device micro-benchmark proved this implementation beats
  // the analytical default for this shape; promotes it above static heuristics.
  bool measured_winner = false;
  // Optional operation key (e.g. kMatMul vs kMatMulGlu vs kMatMulId vs kAttention).
  // When present, MatchesTunedShape requires query.op == *op so distinct ops
  // with identical (rows, k, n, encodings) never overwrite or alias each other.
  std::optional<ir::OpKey> op{};
  // Optional attention head counts (Q ne[2], K ne[2]) and KV length (K ne[1])
  // when op is kAttention.
  std::uint16_t heads = 0;
  std::uint16_t kv_heads = 0;
  std::uint32_t kv_len = 0;
  // Optional MoE expert counts (W ne[2], ids ne[0]) when op is kMatMulId.
  std::uint16_t experts = 0;
  std::uint16_t active_experts = 0;
  // Optional GLU activation kind when op is kMatMulGlu.
  std::optional<ir::GluKind> glu_kind{};
  bool operator==(const TunedShape&) const = default;
};
static_assert(sizeof(TunedShape) <= 64);

struct CapabilityQuery {
  ir::OpKey op{};
  std::span<const OperandFormat> operands{};
  std::uint64_t rows = 1;  // a product's rows (tokens); attention's query rows; rows stored
  // A product's K and N (0: not a product); attention's Q and K head size
  // and V's; a cache store's values a row.
  std::uint64_t k = 0;
  std::uint64_t n = 0;
  std::uint32_t arch = 0;
  std::uint32_t features = 0;  // DeviceFeature bits
  bool row_invariant = false;  // required
  bool capturable = false;     // required
  SelectionPolicy policy{};
  std::span<const MeasuredRank> measured{};
  // The device's tuning data (TunedShape); an implementation that
  // needs_tuning is a candidate only for a shape listed for it here.
  std::span<const TunedShape> tuned{};
  // The node's parameters as the op set lays them out (ir/op.h, the
  // node's params; empty where the asker has none), for a predicate whose
  // kernel takes only some of them: a rotation's mode and dimensions, an
  // attention's softcap. The rules above never read them.
  std::span<const std::byte> params{};
  // Derived from actual immutable state layout and binding identity by
  // the planner. Never inferred from operand shapes or adjacent numbers.
  bool state_span = false;
  // Actual immutable provider facts qualify the checked-in measurement table.
  std::string_view device_class{};
  std::string_view device_model{};
  std::uint32_t multiprocessors = 0;
  std::uint32_t max_blocks_per_sm = 0;
  std::uint64_t l2_cache_bytes = 0;
  float peak_bw_gbps = 0.0f;
  float peak_bf16_tops = 0.0f;
  float peak_fp8_tops = 0.0f;
  float peak_int8_tops = 0.0f;
  float peak_fp4_tops = 0.0f;
  bool automatic_fusion = false;
  std::span<const std::string> preferred{};
};

// Whether a TunedShape entry matches `implementation` and `query`.
bool MatchesTunedShape(const TunedShape& t, std::string_view implementation,
                       const CapabilityQuery& query);
// Whether `query.tuned` contains a live-measured winner for `implementation`.
bool HasMeasuredWinner(const CapabilityQuery& query, std::string_view implementation);

// One compiled implementation of an operation, as its module declares it.
// Its identity is every field (D-053: source, revision, build flags,
// variant, launch configuration and tuning data).
struct Implementation {
  // Unique in a build and the same across builds, such as
  // "ggml.rms_norm_mul.fused": lower-case letters, digits, '.' and '_'.
  std::string name;
  llmp::ir::OpKey operation = llmp::ir::Primitive(llmp::ir::Op::kRmsNorm);
  // The kernel source, such as "ggml".
  std::string source;
  // The source's exact bytes, such as its prepared tree's digest (D-057).
  std::string revision;
  // How it was compiled: toolchain, target and device architectures.
  std::string build;
  // What it launches: kernels, fusion, launch configuration and tuning.
  std::string variant;
  // Its kernel version, which its author bumps when a change to what it
  // launches could move its measured speed: a measured rank or fusion row
  // (rank_data.h) names the version it was measured at and is inert for any
  // other (tests/unit/fusion_ranks_test.cc fails on such a row).
  std::uint32_t version = 1;
  // What it computes, where its module declares it (part of its identity
  // then, all but the predicate, which the variant names).
  std::optional<Capability> capability{};
};
// NOLINTEND(readability-redundant-member-init)

// SHA-256 over every field, each length-prefixed.
base::Sha256Digest IdentityOf(const Implementation& implementation);

// Why a registry or a plan was refused.
enum class PlanError : std::uint8_t {
  kInvalid,         // malformed: a bad or duplicate name, empty, too large
  kUnsupported,     // this build has no implementation of that name
  kStale,           // it has one of that name, with another identity
  kWrongOperation,  // the named implementation is of another operation
};

struct PlanRejection {
  PlanError error = PlanError::kInvalid;
  // The plan position of the operation that did not bind, where one did.
  std::size_t operation = 0;
  std::string detail;
};

// The implementations a build compiled. Immutable once created.
class Registry {
 public:
  // Per-registry implementation cap, a bound on the registry's host memory
  // (the serving and runner proofs' static accounting pins it). A GGML
  // backend's registry holds the GGML module's declarations (about 155)
  // and the complete decode and EXL3 sources, so the
  // cap leaves room for the families to come.
  static constexpr std::size_t kMaxImplementations = 1024;
  static constexpr std::size_t kMaxName = 128;

  static std::expected<Registry, PlanRejection> Create(std::vector<Implementation> implementations,
                                                       RankData ranks = {});

  // Moving keeps every declaration where it is, so a bound plan follows
  // the registry; nothing replaces a registry's declarations in place.
  Registry(Registry&&) = default;
  Registry(const Registry&) = delete;
  Registry& operator=(const Registry&) = delete;
  Registry& operator=(Registry&&) = delete;
  ~Registry() = default;

  // The index of the implementation of that name.
  std::optional<std::size_t> Find(std::string_view name) const;
  std::size_t size() const { return implementations_.size(); }
  const Implementation& at(std::size_t index) const;
  // IdentityOf(at(index)), computed once.
  const base::Sha256Digest& identity(std::size_t index) const;
  // Canonical implementation set and backend rank data, independent of declaration order.
  const base::Sha256Digest& Digest() const { return digest_; }
  const RankData& ranks() const { return ranks_; }
  const base::Sha256Digest& RankDigest() const { return rank_digest_; }
  // The indices of the implementations whose capability computes `op`, in
  // index order: what a candidate query scans.
  std::span<const std::size_t> Capable(ir::OpKey op) const;

 private:
  Registry(std::vector<Implementation> implementations, std::vector<base::Sha256Digest> identities,
           std::vector<std::size_t> by_name, RankData ranks);

  base::Sha256Digest digest_{};
  base::Sha256Digest rank_digest_{};
  RankData ranks_;
  std::vector<Implementation> implementations_;
  std::vector<base::Sha256Digest> identities_;  // parallel to implementations_
  std::vector<std::size_t> by_name_;            // indices, sorted by name
  // Those with a capability, by its operation, then index (Capable).
  std::vector<std::size_t> by_op_;
};

// A planner's choice for one operation.
struct Choice {
  llmp::ir::OpKey operation = llmp::ir::Primitive(llmp::ir::Op::kRmsNorm);
  std::string implementation;
};

// Operations in launch order, each naming the implementation chosen for it
// and recording that implementation's identity at the time.
class Plan {
 public:
  static constexpr std::size_t kMaxOperations = std::size_t{1} << 16;

  struct Step {
    llmp::ir::OpKey operation = llmp::ir::Primitive(llmp::ir::Op::kRmsNorm);
    std::string implementation;
    base::Sha256Digest identity{};
  };

  // Each choice must name an implementation of its operation in `registry`.
  static std::expected<Plan, PlanRejection> Build(const Registry& registry,
                                                  std::span<const Choice> choices);

  const base::Sha256Digest& identity() const { return identity_; }
  std::span<const Step> steps() const { return steps_; }

 private:
  Plan(std::vector<Step> steps, base::Sha256Digest identity)
      : steps_(std::move(steps)), identity_(identity) {}

  std::vector<Step> steps_;
  base::Sha256Digest identity_;
};

// A plan with every operation bound to an implementation in one registry,
// which must outlive it (moving the registry keeps it bound).
class BoundPlan {
 public:
  const base::Sha256Digest& identity() const { return identity_; }
  std::size_t size() const { return bound_.size(); }
  const Implementation& at(std::size_t operation) const;

 private:
  friend std::expected<BoundPlan, PlanRejection> Resolve(const Registry& registry,
                                                         const Plan& plan);
  BoundPlan(std::vector<const Implementation*> bound, base::Sha256Digest identity)
      : bound_(std::move(bound)), identity_(identity) {}

  std::vector<const Implementation*> bound_;
  base::Sha256Digest identity_;
};

// Binds every step of `plan` to the implementation it names in `registry`,
// with the identity it recorded, or rejects the plan.
std::expected<BoundPlan, PlanRejection> Resolve(const Registry& registry, const Plan& plan);

// The registry indices of the implementations that compute the queried
// node: declared capabilities only, filtered by operation, operand formats
// (each operand a rule constrains must be in the query), device, shape and
// the query's requirements; a transient expansion never for a
// decode-shaped product, nothing lossy without the policy's opt-in, and
// nothing that needs tuning data the query's device lacks for the shape.
// Ordered as D-053 selects, correctness then measured speed: by measured
// rank (unranked last), so that a measurement may prefer any rung (D-108:
// the crossover between on-chip decode and a transient expansion, a BF16
// decode that measures faster); then by the ladder's rung, priority
// (higher first) and name, the static order until something is measured.
// Whether this exact selected numerical query expands into transient storage;
// the same rule used by decode admission, including conditional expansion.
bool Expands(const Capability& capability, const CapabilityQuery& query);
std::vector<std::size_t> Candidates(const Registry& registry, const CapabilityQuery& query);
// The first ranked candidate, without allocating the ranked/result vectors.
std::optional<std::size_t> BestCandidate(const Registry& registry, const CapabilityQuery& query);
std::optional<std::size_t> NextCandidate(const Registry& registry, const CapabilityQuery& query,
                                         std::optional<std::size_t> after);
bool IsCandidate(const Registry& registry, const CapabilityQuery& query, std::size_t index);
// Whether any implementation passes the same eligibility filters as
// Candidates(), without allocating or sorting a ranked result list.
bool HasCandidate(const Registry& registry, const CapabilityQuery& query);

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_REGISTRY_H_
