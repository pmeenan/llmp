# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Inputs of slice GLM-MX's scripts (README.md): GLM-4.7-Flash's GGUF quant QUANT (default MXFP4_MOE)
# served from the standing store on spark, the IDs and speed method of GLM-F5 (../m35-glm-f5).
QUANT="${QUANT:-MXFP4_MOE}"
case "$QUANT" in
  MXFP4_MOE) art=7553a485a352007ae435fce22103aefef499f33e2653949811b38a9ece1f8d86 ;;
  Q8_0) art=090a892668098932e4159e3fd34795cf25e689d16bc57c4a153714ef9cd7fcbf ;;
  Q4_K_M) art=9e694681c83c3e3cf0e86f1c2d951a34362947f1c9b47119ec64ad3330fac5ba ;;
  *) echo "unknown QUANT $QUANT" >&2; exit 2 ;;
esac
export LLMP_QG_ARTIFACT="${LLMP_QG_ARTIFACT:-$art}"
export LLMP_QG_DATA="${LLMP_QG_DATA:-$HOME/.local/share/llmp/m35-glmmx}"
# The IDs of GLM-F5's corpus (../m35-glm-4-7-flash, `ids2/ids.i32`), copied here per host.
export LLMP_QG_IDS="$LLMP_QG_DATA/ids2/ids.i32"
export LLMP_QG_MODELS="$HOME/.local/share/llmp/models/unsloth/GLM-4.7-Flash-GGUF@0d32489e"
export LLMP_QG_MODEL_FILE="GLM-4.7-Flash-$QUANT.gguf"
export LLMP_QG_ALIAS=glm47
export LLMP_QG_PREFIX=llmp-glmmx
export LLMP_QG_STORE="$HOME/.local/share/llmp/artifacts"
# run.sh server checks the file it serves by size and SHA-256.
# (only the llama arms read the file; native runs serve the artifact, so a host without the staged
# file skips this).
if [[ -e "$LLMP_QG_MODELS/$LLMP_QG_MODEL_FILE" ]]; then
  export LLMP_QG_MODEL_SIZE="$(stat -c %s "$LLMP_QG_MODELS/$LLMP_QG_MODEL_FILE")"
  export LLMP_QG_MODEL_SHA="${LLMP_QG_MODEL_SHA:-$(sha256sum "$LLMP_QG_MODELS/$LLMP_QG_MODEL_FILE" | cut -d' ' -f1)}"
fi
