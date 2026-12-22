// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_STAGE_RECIPE_H_
#define LLMP_SPEC_STAGE_RECIPE_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "spec/expr.h"
#include "spec/spec.h"

namespace llmp::spec {

// Import-time, mapping-owned instructions for expanding one stage into the
// ordinary stored graph. Recipes are static data, never serialized or run by
// serving. A recipe's values are expressions of the mappings' one value
// language (spec/expr.h): typed references to the environment's values (the
// source's config keys and, in a pipeline, its family's parameters), bounded
// indices, and checked arithmetic.
using RecipeValue = Expr;
using RecipeValueKind = ExprKind;

// Import-only, mapping-owned geometry contracts for spatial graph ports.
// These expressions are evaluated before Stage publication and never stored.
struct RecipeSpatialShape {
  RecipeValue width{}, height{}, channels{}, images{};
};
struct RecipeSpatialOperand {
  RecipeSpatialShape shape{};
  format::Encoding encoding = format::Encoding::kF32;
};

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them triggers -Werror=missing-field-initializers
// in designated initializers.
struct RecipeParam {
  std::string_view name{};
  RecipeValue value{};
  // A checked request integer binding. Non-empty source emits a
  // StageScalarBinding for the expanded component using the value as default.
  std::string_view request_scalar{};
  // A parameter only some sources' stages have: emitted where this flag holds.
  const RecipeValue* when = nullptr;
  // A parameter that is a source tensor's one value (a template: a GGUF
  // mmproj's ClippableLinear bounds, `a.blk.{block}.attn_q.input_min`),
  // read at import as a real (F32, F16 or BF16; slice P4). Non-empty: `value`
  // is only its metadata estimate (a real literal), the tensor is consumed
  // (RecipeExpansion::value_tensors) and never stored; an absent tensor leaves the parameter out.
  std::string_view tensor_value{};
  // A tensor value's open side: +1, a value of +inf or at least FLT_MAX means
  // no bound (the parameter is left out: HF's unclipped ClippableLinear
  // buffers); -1, likewise -inf or at most -FLT_MAX. Any other non-finite
  // value (NaN, the other side's infinity) is refused.
  std::int8_t open = 0;
};

struct RecipeWeight {
  std::string_view role{};
  std::string_view tensor{};  // substitutions use `{index-name}`
  format::PartRole part = format::PartRole::kData;
  bool experts = false;
  std::string_view stage{};  // empty means this recipe's stage
  // Optional exact dimensions in source-container order. This import-only
  // assertion preserves raw header semantics alongside the folded role shape;
  // with `source_dims_when`, only where that flag holds.
  std::span<const RecipeValue> source_dims{};
  const RecipeValue* source_dims_when = nullptr;
};

enum class RecipeGroupKind : std::uint8_t { kWhole, kTable, kLayer };

enum class RecipeRefKind : std::uint8_t { kNamedValue, kStageInput, kHostPort };
struct RecipeRef {
  RecipeRefKind kind = RecipeRefKind::kNamedValue;
  std::string_view name{};
  std::uint16_t port = 0;
};

struct RecipeNode {
  std::string_view name{};  // stable symbolic output name, may be templated
  std::string_view component_kind{};
  std::uint16_t version = 1;
  std::span<const RecipeParam> params{};
  std::span<const RecipeWeight> weights{};
  RecipeRef input{};
  RecipeRef auxiliary{};
  RecipeRef carry{};
  bool has_auxiliary = false;
  bool has_carry = false;
  RecipeGroupKind group = RecipeGroupKind::kWhole;
  RecipeValue group_index{};
};

struct RecipeStep;
struct RecipeRepeat {
  std::string_view index{};
  RecipeValue count{};  // non-negative integer, checked before expansion
  RecipeValue start{};  // optional non-negative start index (default 0)
  std::span<const RecipeStep> body{};
  RecipeRef input{};
  std::string_view input_name{};
  std::string_view body_yield{};
  std::string_view yield{};
  // An optional second value threaded through the iterations beside the
  // first (an unrolled loop's accumulated outputs beside its state, P6a-2h):
  // `also_input` defines `also_name` in iteration 0, each iteration's
  // `also_body_yield` defines it in the next, and the last defines
  // `also_yield`. All four or none.
  RecipeRef also_input{};
  std::string_view also_name{};
  std::string_view also_body_yield{};
  std::string_view also_yield{};
};

struct RecipeIf {
  RecipeValue condition{};  // bool, checked at import
  std::span<const RecipeStep> then_steps{};
  std::span<const RecipeStep> else_steps{};
  RecipeRef input{};
  std::string_view then_yield{};
  std::string_view else_yield{};
  std::string_view yield{};
  std::string_view input_name{};
};

struct RecipeStep {
  enum class Kind : std::uint8_t { kNode, kRepeat, kIf };
  Kind kind = Kind::kNode;
  const RecipeNode* node = nullptr;
  const RecipeRepeat* repeat = nullptr;
  const RecipeIf* branch = nullptr;
};

// An optional config-key constant check evaluated at stage-recipe preflight:
// when `key` is present in source metadata, its value must match the recipe's
// hard-coded constant; otherwise import refuses cleanly.
struct RecipeCheck {
  enum class Kind : std::uint8_t {
    kInt,
    kReal,
    kBool,
    kString,
    kInts,
    kStrings,
    kStringsIn,
    kRepeatingStrings,
    kIntProduct,
  };
  std::string_view key{};
  Kind kind = Kind::kInt;
  std::int64_t integer = 0;
  double real = 0.0;
  bool flag = false;
  std::string_view text{};
  std::span<const std::int64_t> ints{};
  std::span<const std::string_view> strings{};
  bool optional = true;
};

struct StageRecipe {
  std::string_view name{};
  StageRole role = StageRole::kVae;
  std::uint32_t artifact = 0;
  RecipeValue stream_width{};
  RecipeSpatialOperand primary_input{};
  std::span<const RecipeSpatialOperand> host_ports{};
  std::span<const RecipeStep> steps{};
  std::span<const RecipeRef> exports{};
  // If exports are empty, this describes the final component output.
  std::span<const RecipeSpatialShape> expected_outputs{};
  std::span<const RecipeCheck> checks{};
};
// NOLINTEND(readability-redundant-member-init)

struct RecipeExpansion {
  Stage stage;
  // Expected tensors and their role-derived shapes, in first-use order.
  // A physical source tensor may be consumed by several graph components;
  // import accounting deduplicates those consumers by source identity.
  struct Tensor {
    std::string name;
    std::vector<std::uint64_t> shape;
    RecipeGroupKind group = RecipeGroupKind::kWhole;
    std::uint32_t layer = 0;
    format::PartRole part = format::PartRole::kData;
    std::vector<std::uint64_t> source_dims;
    bool experts = false;
    std::string stage;
  };
  std::vector<Tensor> tensors;
  // Source tensors read as parameter values (RecipeParam::tensor_value): the
  // recipe consumed them, and the artifact does not store them.
  std::vector<std::string> value_tensors;
};

}  // namespace llmp::spec

#endif  // LLMP_SPEC_STAGE_RECIPE_H_
