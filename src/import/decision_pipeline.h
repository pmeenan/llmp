// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A decision pipeline's import (D-101; spec/mappings/clef.h): a Clef
// release directory's joint head (joint_head.safetensors with
// joint_head_config.json, read as a sidecar of the checkpoint) becomes one
// component artifact of exactly the head stage's tensors, in their source
// encoding, and the decision composition (a published backbone artifact,
// the Qwen3.5/Qwen3.8 target its own import made, plus that head) carries
// the decision spec. The head borrows the backbone's output-head rows.
#ifndef LLMP_IMPORT_DECISION_PIPELINE_H_
#define LLMP_IMPORT_DECISION_PIPELINE_H_

#include <expected>
#include <filesystem>
#include <utility>

#include "artifact/artifact.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/writer.h"
#include "spec/spec.h"

namespace llmp::import {

// Whether `directory` holds a decision head beside its checkpoint.
bool HasDecisionHead(const std::filesystem::path& directory);
std::expected<Checkpoint, Error> ReadDecisionHead(const std::filesystem::path& directory);

// The head's component plan (borrowing `head`'s storage) and the
// composition's spec over `backbone` (component 0) and the head (1).
struct DecisionPlan {
  ComponentPlan head;
  spec::ModelSpec composition;
};
std::expected<DecisionPlan, Error> PlanDecisionPipeline(const Checkpoint& head,
                                                        const artifact::Artifact& backbone);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_DECISION_PIPELINE_H_
