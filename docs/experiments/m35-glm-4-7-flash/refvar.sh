#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The reference's own geometry sweep (README.md section 2): llama.cpp's
# full-vocabulary dumps of one phase at one geometry, run BEFORE any native
# run so the bounds come from the reference's variance (prereg.json). The
# default geometry (512-row batches, flash attention on) is gate.sh's.
#
#   refvar.sh PHASE GEOMETRY      GEOMETRY: 512 | b8 | b64 | b2048 | faoff
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
phase="${1:?PHASE}" geo="${2:?GEOMETRY}"
case "$geo" in
  512) exec "$here/gate.sh" reference "$phase" ;;
  b8) exec "$here/gate.sh" reference "$phase" b8 --n-batch 8 --n-ubatch 8 --flash-attn on ;;
  b64) exec "$here/gate.sh" reference "$phase" b64 --n-batch 64 --n-ubatch 64 --flash-attn on ;;
  b2048) exec "$here/gate.sh" reference "$phase" b2048 --n-batch 2048 --n-ubatch 2048 --flash-attn on ;;
  faoff) exec "$here/gate.sh" reference "$phase" faoff --n-batch 512 --n-ubatch 512 --flash-attn off ;;
  *) echo "unknown geometry $geo" >&2; exit 2 ;;
esac
