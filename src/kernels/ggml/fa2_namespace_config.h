// SPDX-FileCopyrightText: 2022 the FlashAttention contributors (AUTHORS: Tri Dao)
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
//
// From vllm-project/flash-attention 9cd61de38763d712bb6ce56e2a02cc2bf718c89f (the FA2 vLLM
// 0.33 builds as _vllm_fa2_C), csrc/flash_attn/src/namespace_config.h (fa2_source.json). Unchanged.
#pragma once

#ifndef FLASH_NAMESPACE_CONFIG_H
#define FLASH_NAMESPACE_CONFIG_H

// Set default namespace to flash
#ifndef FLASH_NAMESPACE
#define FLASH_NAMESPACE flash
#endif

#define FLASH_NAMESPACE_ALIAS(name) FLASH_NAMESPACE::name

#define FLASH_NAMESPACE_SCOPE(content)                                         \
  namespace FLASH_NAMESPACE {                                                  \
  content                                                                      \
  }

#endif // FLASH_NAMESPACE_CONFIG_H
