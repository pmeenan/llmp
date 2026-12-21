# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Native Hugging Face Hub client and model archive writer (D-114, D-115; slice M5-09).
# Linked ONLY into the `llmp` CLI and install job — NEVER into `llmp-runtime`!
add_library(llmp_install STATIC
  archive_writer.cc
  hf_cache.cc
  hf_client.cc
  token.cc)
target_include_directories(llmp_install PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_install
  PUBLIC llmp_base llmp_config llmp_import llmp_platform
  PRIVATE llmp_curl llmp_json llmp_warnings)
