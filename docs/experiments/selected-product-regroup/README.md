<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Whole-Weight Regrouping with Physical-Part Authority

This U7a slice enables whole-weight reshaped 2D row-addressable weights (`[K, N * G]` -> `[K, N, G2, G3]`, such as Qwen2.5/Qwen3.8 `attention.mqa`'s `out_a`) to execute directly from their stored physical parts without fictional part views or grouped copies across all row-addressable decoders in shared selected products (`llmp.decode.{vector,matrix,matrix_fma,vector_glu}.*`), matching the CPU reference executor.

## Design and Semantics

1. **`ir::RowAddressable` and `ir::InferReshape`:**
   - `RowAddressable(const format::TensorFormat& format)` determines whether a 2D format's non-tensor-scale parts are all row-addressable (`RowBytes(format, part.role) != 0` for all non-tensor-scale parts).
   - `InferReshape` admits whole-weight row regrouping when `UnitBytes(a.format) == 0 && !a.is_view() && a.view_offset == 0 && RowAddressable(a.format) && r->ne(0) == a.ne(0)`, preserving `unit == 0` without synthesizing invalid sub-tensor views or stride tables.

2. **Planner Authority (`planner::BindingOf`):**
   - For an `is_view()` operand produced by `Op::kReshape`, `BindingOf` authenticates whether the root tensor is an `Op::kWeight` leaf with `RowAddressable(root.format)` and matching `ne(0)`.
   - When authenticated, it returns `OperandSource::kWholeWeight` (`stored.rank = root.format.shape.rank`, `stacked = root.format.stacked`), ensuring capability selection treats it as an authorized whole-weight operand rather than an unsupported arbitrary view.

3. **GGML Lowering & Selected Descriptors (`SelectedWeightRegroup`):**
   - `WholeWeightReshape` checks whether a tensor is a whole-weight regrouping of a row-addressable `Op::kWeight`.
   - `Lowering::MakeNode` skips emitting any runtime reshape/copy node for authenticated multipart whole-weight reshapes.
   - `Lowering::MakeSelected` populates `SelectedOperand::regrouped_weight` with `SelectedWeightRegroup{.stored_format = root.format, .stored_tensor = Ref(whole_made), .logical_matrices = ...}`.

4. **Shared Decoder Binding & Launch (`WeightGeometry` and `BoundCall::Run`):**
   - `decode::WeightReadable` admits multipart operands when `regrouped_weight` is present and its `stored_format` is row-addressable.
   - `decode::detail::WeightOf` validates geometry compatibility and binds `stored_format` and `regrouped`.
   - `BindWeightParts` binds device memory using `stored_format`, matching the physical allocations.
   - `BoundCall::Run` maps logical matrix `m` to physical matrix 0 and row range `[m * rows, (m + 1) * rows)` via `WeightGeometry::Range(m)`.

5. **Reference Executor Parity (`reference::Executor::Load`):**
   - When loading an `is_view()` tensor with `unit == 0`, `Load` verifies `root_desc.format` is row-addressable, validates row partitions, and decodes each logical matrix `m` from physical matrix 0 at row offset `m * rows` and row count `rows`.

6. **Negative Controls:**
   - Unauthenticated multipart views (`regrouped_weight` absent on `is_view == true`) are refused.
   - Non-row-addressable formats (`kNvfp4Atoms`, `kMxfp8Atoms`, `kMxfp4Atoms`, `kFp8ScaledSplit` with `block_rows == 128`) are refused by `RowAddressable` and `WeightReadable`.
   - Mismatched row ranges in `regrouped_weight->logical_matrices` are refused by `WeightOf`.
   - `InferReshape` rejects non-row-addressable or mismatched `ne(0)` reshapes at graph construction time.

## Verification

- Prospective protocol registered before measurement at `/tmp/protocol-u7a-weight-regroup.md`
  (SHA-256 `5ccdc187a2411dddf9f75f12771bba279b5589e319c3984aa32e7e76c2ab7f36`).
- Host: `spark-b` (`spark-56f5`, NVIDIA GB10 `sm_121`, driver 580.178.04, CUDA 13.4, AArch64 SDK
  `aarch64-8486b6bf58a61039`).
- Verification suites:
  - `decode_selected_products_test`: Whole-weight regrouped products lowering and binding across all row-addressable decoders (`vector`, `matrix`, `matrix_fma`, `vector_glu`) plus negative controls.
  - `decode_gpu_test`: `SharedLoweringExecutesWholeWeightRegroupedProducts` end-to-end IR build, plan, lower, GPU execution and reference executor validation.
  - `ir_test`: `WholeWeightRowAddressableRegroupingReshapesDirectly` and refusal controls.
  - `planner_test`: `OperandBindingsNameWholeWeightsOnly`.
  - Touched regression suites: `components_dsv4_test`, `ggml_lower_dsv4_test`, `ggml_lower_dsv4_gpu_test`.
