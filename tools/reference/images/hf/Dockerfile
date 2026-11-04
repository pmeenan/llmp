# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-hf-reference: NGC PyTorch 26.07 (its own torch, triton and numpy kept,
# as constraints) plus pinned transformers, diffusers, accelerate, gguf and
# sentencepiece. Dependencies are resolved once at build; the resolved set is
# images/hf/resolved.txt (images/build.py records it).
# Build context: tools/reference (images/build.py).
FROM nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
COPY images/hf/requirements.txt /tmp/llmp-requirements.txt
# pip check must report exactly what it reports on the base (NGC's own
# triton-kernels lacks pytest): nothing this layer installs may add a conflict.
RUN pip freeze | grep -i -E '^(torch|torchvision|triton|numpy|flash[_-]attn)==' > /tmp/llmp-base-constraints.txt \
    && (pip check > /tmp/llmp-check-base.txt || true) \
    && pip install --no-cache-dir -c /tmp/llmp-base-constraints.txt -r /tmp/llmp-requirements.txt \
    && (pip check > /tmp/llmp-check.txt || true) && diff /tmp/llmp-check-base.txt /tmp/llmp-check.txt \
    && mkdir -p /opt/llmp-reference && pip freeze > /opt/llmp-reference/resolved.txt
COPY logits.py logits_hf.py golden.py /opt/llmp-reference/
LABEL org.llmp.reference="hf"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
ENTRYPOINT []
