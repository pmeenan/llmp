# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# The prepared-artifact reader (docs/artifact-format.md; D-056, D-113):
# a strict parser of the manifest and index, their validation as untrusted
# input, and the groups, chunks, placements and direct-read plans of a
# validated artifact; compositions of artifacts (D-089). The model layer
# (docs/architecture.md#layers-and-dependency-rules): it needs only base,
# format and platform, and no vendor SDK.
add_library(llmp_artifact STATIC artifact.cc composition.cc engram_map.cc error.cc external_table.cc format_json.cc
                                   identity.cc gguf_metadata.cc json.cc layout.cc verify.cc)
target_include_directories(llmp_artifact PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_artifact PUBLIC llmp_base llmp_format PRIVATE llmp_gguf llmp_platform llmp_warnings)

# Standalone deep artifact verifier (/usr/libexec/llmp/llmp-verify; D-009, D-056).
add_executable(llmp-verify llmp_verify.cc)
target_link_libraries(llmp-verify PRIVATE llmp_artifact llmp_platform llmp_warnings)
