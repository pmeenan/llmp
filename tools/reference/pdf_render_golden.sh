#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# DocIn-2c's PDF page-image gate: llmp-pdf's drawn pages against poppler's
# pdftoppm (Splash) and pdftocairo (Cairo) in the pinned pdf reference image
# (no network, read-only root, the fixtures mounted read-only), scored by
# pdf_render_golden.py under the bounds of
# docs/experiments/m35-docin2c/prereg.json (written before the first run).
# On a Spark under `spark-job --shared`.
#
#   pdf_render_golden.sh LLMP_PDF OUT [DATA]
#
# OUT receives render-report.json, render-README.md and reference/
# (pdftoppm's pages as PNG, NAME-N.png, which the served check feeds the
# model as the reference arm); DATA defaults to tests/unit/data/pdf.
set -euo pipefail
umask 077
IMAGE_TAG="llmp-pdf-reference:20261114"
IMAGE_ID="sha256:3dc678097ccb4775415418a7f86abd44f8df16164d541b683b1239a30dbd68ef"
bin="$(realpath "${1:?LLMP_PDF}")" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="$(realpath "${3:-$here/../../tests/unit/data/pdf}")"
prereg="$(realpath "${PREREG:-$here/../../docs/experiments/m35-docin2c/prereg.json}")"
id="$(sudo -n docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "pdf_render_golden.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi
mkdir -p "$out"
LLMP_REFERENCE_HOST="$(hostname -s)" exec python3 -I -B "$here/pdf_render_golden.py" \
  --llmp-pdf "$bin" --data "$data" --prereg "$prereg" --out-dir "$out" \
  --container "$IMAGE_TAG@$IMAGE_ID"
