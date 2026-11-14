#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# MediaIn's reference fixtures and goldens (media_golden.py) in the pinned
# media reference image, on a Spark under `spark-job`: no network, a read-only
# root; the only writable mount is the output directory, outside the repository.
#
#   media_golden.sh inputs OUT   the inputs: OUT/inputs/{images,audio,video}, inputs.json
#   media_golden.sh golden OUT   the references' decodes of OUT/inputs: OUT/golden/
#
# Copy OUT/inputs and OUT/golden into tests/unit/data/media/.
set -euo pipefail
umask 077
IMAGE_TAG="llmp-media-reference:20261114"
IMAGE_ID="sha256:4b16784e573375e787c5b1aa1cb5aa17e465ca23ed0a3eeb84fa9cda2a527102"
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
id="$(sudo -n docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
if [[ "$id" != "$IMAGE_ID" ]]; then
  echo "media_golden.sh: $IMAGE_TAG is $id, not the registered $IMAGE_ID" >&2
  exit 1
fi
run() {
  sudo -n docker run --rm --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e LLMP_REFERENCE_HOST="$(hostname -s)" \
    -v "$here:/gen:ro" "$@"
}
case "$mode" in
  inputs)
    mkdir -p "$out/inputs"
    run -v "$out/inputs:/out" --entrypoint python3 "$IMAGE_ID" \
      -I -B /gen/media_golden.py inputs --out-dir /out
    ;;
  golden)
    mkdir -p "$out/golden"
    run -v "$out/inputs:/inputs:ro" -v "$out/golden:/out" --entrypoint python3 "$IMAGE_ID" \
      -I -B /gen/media_golden.py golden --inputs /inputs --out-dir /out \
      --container "$IMAGE_TAG@$IMAGE_ID" --command "tools/reference/media_golden.sh golden OUT"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
