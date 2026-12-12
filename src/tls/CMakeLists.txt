# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Front-door TLS (D-065): OpenSSL 3.5 LTS integration, certificate validation
# and hot-reload, SNI selection, and the local name-constrained CA.
add_library(llmp_tls STATIC local_ca.cc store.cc context.cc)
target_include_directories(llmp_tls PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_tls
  PUBLIC llmp_config llmp_report
  PRIVATE llmp_openssl llmp_warnings)
