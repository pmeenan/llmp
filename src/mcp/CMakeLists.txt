# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Shared client configuration snippet and SKILL.md generators (M3.11 Step 7).
# Zero network dependencies; safe to link into llmp CLI and llmp-mcp.
add_library(llmp_client_docs STATIC
  client_snippets.cc
  skill_doc.cc)
target_include_directories(llmp_client_docs PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_client_docs
  PUBLIC llmp_base llmp_json
  PRIVATE llmp_warnings)

# Separate-process Streamable HTTP /mcp server (D-005; M3.11 Step 7).
# NEVER linked into llmp-runtime (keeps llmp-runtime curl-free per D-005/D-114).
add_library(llmp_mcp_lib STATIC
  artifact_handles.cc
  mcp_server.cc
  mcp_tools.cc)
target_include_directories(llmp_mcp_lib PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_mcp_lib
  PUBLIC llmp_client_docs llmp_base llmp_json llmp_platform
  PRIVATE llmp_curl llmp_warnings)

add_executable(llmp-mcp main.cc)
target_link_libraries(llmp-mcp
  PRIVATE llmp_mcp_lib llmp_build_info llmp_warnings)
