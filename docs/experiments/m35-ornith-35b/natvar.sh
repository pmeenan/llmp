#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The native side's own variance across prefill chunk sizes (README.md section 2), for
# information: the depth prompt at 64-, 256-, 1,024- and 4,096-row chunks, each compared with
# every reference geometry under bounds-depth.json (which it does not govern), then every
# pair of native dumps (variance.py --all-pairs, with the 512-row governing dump).
#
#   natvar.sh OUT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:?OUT}"
for c in 64 256 1024 4096; do
  "$here/qgate.sh" native "$out" depth "$c"
  "$here/qgate.sh" compare "$out" depth "-c$c" || true
done
python3 -I -B "$here/variance.py" --all-pairs --json "$out/variance-native-depth.json" \
  "$out/native-depth-final.jsonl" "$out"/native-depth-c{64,256,1024,4096}.jsonl
