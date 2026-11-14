#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# DocIn-2b's PDF text gate: poppler's pdftotext in the pinned pdf reference
# image (no network, read-only root, the fixtures mounted read-only) against
# llmp-pdf on every fixture in tests/unit/data/pdf, scored by pdf_golden.py
# under the bounds of docs/experiments/m35-docin2b/prereg.json (written before
# the first run). On a Spark under `spark-job --shared`.
#
#   pdf_golden.sh LLMP_PDF OUT [DATA]
#
# LLMP_PDF is the built `llmp-pdf` (build/spark-native/src/pdf/llmp-pdf); OUT
# receives report.json and README.md (copy them to docs/experiments/m35-docin2b);
# DATA defaults to tests/unit/data/pdf. Exit 0 only if every fixture passes.
set -euo pipefail
umask 077
IMAGE_TAG="llmp-pdf-reference:20261114"
IMAGE_ID="sha256:3dc678097ccb4775415418a7f86abd44f8df16164d541b683b1239a30dbd68ef"
bin="$(realpath "${1:?LLMP_PDF}")" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="$(realpath "${3:-$here/../../tests/unit/data/pdf}")"
prereg="$(realpath "${PREREG:-$here/../../docs/experiments/m35-docin2b/prereg.json}")"
id="$(sudo -n docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "pdf_golden.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi
mkdir -p "$out"
LLMP_REFERENCE_HOST="$(hostname -s)" exec python3 -I -B "$here/pdf_golden.py" \
  --llmp-pdf "$bin" --data "$data" --prereg "$prereg" --out-dir "$out" \
  --container "$IMAGE_TAG@$IMAGE_ID"
