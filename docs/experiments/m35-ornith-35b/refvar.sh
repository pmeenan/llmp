#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The reference's own geometry sweep (README.md section 2): llama.cpp's
# full-vocabulary dumps of the short and depth prompts at five geometries
# (512-row batches with flash attention on is the default, qgate.sh's), run
# BEFORE any native run so the bounds come from the reference's variance.
#
#   refvar.sh OUT [PHASE...]      (default: short depth)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:?OUT}"; shift
phases=("$@"); [[ ${#phases[@]} -gt 0 ]] || phases=(short depth)
for p in "${phases[@]}"; do
  "$here/qgate.sh" reference "$out" "$p"
  "$here/qgate.sh" reference "$out" "$p" b8 --n-batch 8 --n-ubatch 8 --flash-attn on
  "$here/qgate.sh" reference "$out" "$p" b64 --n-batch 64 --n-ubatch 64 --flash-attn on
  "$here/qgate.sh" reference "$out" "$p" b2048 --n-batch 2048 --n-ubatch 2048 --flash-attn on
  "$here/qgate.sh" reference "$out" "$p" fa0 --n-batch 512 --n-ubatch 512 --flash-attn off
done
