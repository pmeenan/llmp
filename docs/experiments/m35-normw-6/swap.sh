#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NORMW-6: replace an old artifact in this host's shared store by its re-import (same stable ID),
# and optionally push the new directory to the other Spark over the direct link and replace the old
# there. Run as a `spark-job --shared` step after identity and speed passed.
#
#   swap.sh PREFIX [PEER_IP]      PREFIX: leading hex of the stable ID
# NEW store: ~/.local/share/llmp/normw6/new; replaced old copies move to ~/.local/share/llmp/normw6/trash
# (deleted with the slice's scratch).
set -euo pipefail
pfx="${1:?PREFIX}" peer="${2:-}"
store="$HOME/.local/share/llmp/artifacts" new="$HOME/.local/share/llmp/normw6/new" trash="$HOME/.local/share/llmp/normw6/trash"
id="$(basename "$(ls -d "$new/$pfx"*)")"
mkdir -p "$trash"
if [[ -d $store/$id ]]; then rm -rf "${trash:?}/$id"; mv "$store/$id" "$trash/$id"; fi
cp -al "$new/$id" "$store/$id"   # hard links: the new store keeps no second copy of the payload
echo "replaced $id here: $(cut -c1-12 "$store/$id/content.sha256")"
if [[ -n $peer ]]; then
  rsync -rlc "$new/$id/" "$peer:.local/share/llmp/artifacts/$id.n6tmp/"
  ssh "$peer" "set -e; s=\$HOME/.local/share/llmp/artifacts; t=\$HOME/.local/share/llmp/normw6/trash; mkdir -p \$t; if [ -d \$s/$id ]; then rm -rf \$t/$id; mv \$s/$id \$t/$id; fi; mv \$s/$id.n6tmp \$s/$id; echo replaced $id on $peer: \$(cut -c1-12 \$s/$id/content.sha256)"
fi
