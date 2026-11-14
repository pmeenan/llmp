#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G4's operator-level verify gate (../prereg-verify.json, amendment 2): the verify and
# decode kernels' shapes at Gemma 4 31B's heads against FP64, for one harness binary
# (one arm). Prints one tagged JSON line per shape and data.
#
#   opgate.sh HARNESS ARM
set -euo pipefail
h="${1:?HARNESS}" arm="${2:?ARM}"
run() {  # tag, then harness arguments
  local tag="$1"; shift
  "$h" precision --data flat,sharp,coherent "$@" | sed "s/^{/{\"arm\":\"$arm\",\"shape\":\"$tag\",/"
}
for hide in 0 100; do
  run "d256-verify-below-h$hide" --cases g31-d256-sliding --cells 512 --rows 4 --sample 4 --hide $hide
  run "d256-verify-across-h$hide" --cases g31-d256-sliding --cells 1280 --rows 4 --sample 4 --window 1024 --hide $hide
  for cells in 1024 2048; do
    run "d512-verify-c$cells-h$hide" --cases g31-d512-global --cells $cells --rows 4 --sample 4 --hide $hide
    run "d512-decode-c$cells-h$hide" --cases g31-d512-global --cells $cells --rows 1 --sample 1 --hide $hide
  done
done
