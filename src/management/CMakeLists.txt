# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Local management API (D-064), confined job runner, durable job store, and
# quiescence-gated artifact removal (D-041, D-054, D-063; slice M5-09), and the
# trace capture's routes (D-147).
# NEVER links libcurl (D-114).
add_library(llmp_management STATIC
  jobs.cc
  server.cc
  trace.cc)
target_include_directories(llmp_management PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_management
  PUBLIC llmp_artifact llmp_base llmp_config llmp_platform
  PRIVATE llmp_import llmp_json llmp_warnings)
