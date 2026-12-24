# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Constrained-output grammar engine (slice M5-07a):
# - Documented JSON Schema subset validator and canonicalizer
# - Tokenizer vocabulary adapter
# - Async background compiler with byte-bounded LRU compile cache
# - Trigger-sequence matcher, compact bitmask buffer, and logit masking
add_library(llmp_grammar STATIC
  compiler.cc
  checked_ebnf.cc
  matcher.cc
  schema_validator.cc
  tokenizer_adapter.cc
)
target_include_directories(llmp_grammar PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_grammar
  PUBLIC llmp_base llmp_json llmp_tokenizer
  PRIVATE llmp_xgrammar llmp_warnings
)
