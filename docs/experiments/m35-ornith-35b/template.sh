#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The chat-template check (README.md): llama-server (`--jinja`, the pinned
# image) renders the Qwen3.8 fixture's cases from the GGUF's own template,
# compared with the fixture by apply_template.py; then chat_test's Qwen38
# cases hold the native renderer to the same fixture.
#
#   template.sh OUT
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="${1:?OUT}" port=18929
"$here/run.sh" server "$out" "$port" -m /model/Ornith-1.5-35B-Q4_K_M.gguf -ngl 999 -fa on \
  -c 8192 -np 1 --jinja &
server=$!
trap 'sudo -n docker rm -f "llmp-f2-$(basename "$out")" > /dev/null 2>&1 || true; wait $server || true' EXIT
for _ in $(seq 600); do
  curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
  kill -0 $server 2> /dev/null || { echo "server exited" >&2; exit 1; }
  sleep 1
done
status=0
python3 -I -B "$here/apply_template.py" --base "http://127.0.0.1:$port" \
  --fixture "$repo/tests/unit/data/chat/qwen3.8.json" --out "$out/apply-template.json" || status=$?
(cd "$repo" && ~/.local/bin/mise run build -- spark-native --target chat_test > /dev/null &&
  LLMP_TEST_DATA="$repo/tests/unit/data" build/spark-native/tests/unit/chat_test \
    --gtest_filter='Qwen38*') || status=$?
exit $status
