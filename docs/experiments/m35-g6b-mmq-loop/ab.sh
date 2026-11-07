#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# G6b's product A/B (prereg-product.json): llmp_fp4_activation_bench from
# main (OLD) and with GGML patch 0016 (NEW), old/new/old/new, every shape at
# 512-8,192 rows. On spark-b under `spark-job --gpu`. Prints the
# pre-registration's and both binaries' SHA-256 first.
#   ab.sh OLD_BINARY NEW_BINARY
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
old="$1"; new="$2"
sha256sum "$here/prereg-product.json" "$old" "$new"
for bin in "$old" "$new" "$old" "$new"; do
  echo "== $(sha256sum "$bin" | cut -c1-12)"
  "$bin" --rows 512,1024,2048,4096,8192 --samples 9 | grep -v '^#'
done
