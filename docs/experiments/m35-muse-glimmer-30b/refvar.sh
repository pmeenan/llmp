#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The reference's own geometry sweep (README.md section 2): llama.cpp's
# full-vocabulary dumps of the short and depth prompts at five geometries
# (gate.sh reference), run BEFORE any native run so the bounds come from the
# reference's variance. One phase per `spark-job --gpu` job (each is a few
# minutes; the depth phase's five dumps are the long ones).
#
#   refvar.sh PHASE
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
p="${1:?PHASE}"
"$here/gate.sh" reference "$p"
"$here/gate.sh" reference "$p" b8 --n-batch 8 --n-ubatch 8 --flash-attn on
"$here/gate.sh" reference "$p" b64 --n-batch 64 --n-ubatch 64 --flash-attn on
"$here/gate.sh" reference "$p" b2048 --n-batch 2048 --n-ubatch 2048 --flash-attn on
"$here/gate.sh" reference "$p" faoff --n-batch 512 --n-ubatch 512 --flash-attn off
