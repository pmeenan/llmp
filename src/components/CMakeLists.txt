# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# The component catalog (D-107; docs/engine-components.md#components): each
# component's parameters, weight roles, state contract, batching, splits,
# patterns, IR fragment and scalar CPU reference (component.h), and from a
# model spec the validated instances, state layout and a step's primitive
# graph (step.h). Model layer, after spec: no planner library, kernel,
# engine or vendor type (the planner's step shape is a header-only type).
add_library(llmp_components STATIC numerics.cc params.cc catalog.cc step.cc state_encoding.cc attention_core.cc rotation_reference.cc dynamic_conv.cc attention.cc dsa.cc ffn.cc moe.cc
                                   blocks.cc lilicorr_head.cc image_blocks.cc conditioning_blocks.cc spatial.cc spatial_blocks.cc hc.cc wide.cc block_residuals.cc gdn.cc short_conv.cc kda.cc mamba2.cc mla.cc qsa.cc ple.cc per_layer.cc mqa.cc inject.cc decision_head.cc
                                   vision_blocks.cc audio_blocks.cc
                                   codec_blocks.cc summed_embedding.cc)
target_include_directories(llmp_components PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_components PUBLIC llmp_spec llmp_ir llmp_model llmp_format llmp_base
                                      PRIVATE llmp_sampling llmp_warnings)
llmp_add_std_pch(llmp_components)
