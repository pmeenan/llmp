# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# The `llmp` command (/usr/bin/llmp once packaged, D-063).
add_library(llmp_cli STATIC auth.cc catalog.cc cli.cc config_cmd.cc doctor.cc import.cc install.cc management.cc mcp_media.cc store.cc tls.cc verify.cc)
target_include_directories(llmp_cli PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_cli PUBLIC llmp_build_info llmp_report llmp_json
                      PRIVATE llmp_import llmp_install llmp_management llmp_config llmp_tls llmp_curl llmp_platform llmp_device_probe llmp_warnings)

add_executable(llmp main.cc)
target_link_libraries(llmp PRIVATE llmp_cli llmp_warnings)
# The command decodes no media: FFmpeg's libraries, which the importer's
# chat dependency names (MediaIn), are dropped unless a symbol is used.
target_link_options(llmp PRIVATE "LINKER:--as-needed")
