// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_RUNTIME_MODERATION_VERDICT_H_
#define LLMP_RUNTIME_MODERATION_VERDICT_H_

#include <map>
#include <string>

namespace llmp::runtime::api {
struct ModerationCategory {
  bool flagged;
  float score;
};
struct ModerationVerdict {
  bool flagged;
  std::map<std::string, ModerationCategory> categories;
};
}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_MODERATION_VERDICT_H_
