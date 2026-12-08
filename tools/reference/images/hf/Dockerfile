# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-hf-reference: NGC PyTorch 26.11 (its own torch, triton and numpy kept,
# as constraints) plus pinned transformers, diffusers, accelerate, gguf and
# sentencepiece. Dependencies are resolved once at build; the resolved set is
# images/hf/resolved.txt (images/build.py records it).
# Build context: tools/reference (images/build.py).
FROM nvcr.io/nvidia/pytorch@sha256:9c6022a1664ec57bb15950aea3c5084bee9b303731401e552af4b4e7fb134cd1
COPY images/hf/requirements.txt /tmp/llmp-requirements.txt
# pip check must report exactly what it reports on the base (NGC's own
# triton-kernels lacks pytest): nothing this layer installs may add a conflict.
RUN pip freeze | grep -i -E '^(torch|torchvision|triton|numpy|flash[_-]attn)==' > /tmp/llmp-base-constraints.txt \
    && pip uninstall -y torchtitan \
    && (pip check > /tmp/llmp-check-base.txt || true) \
    && pip install --no-cache-dir -c /tmp/llmp-base-constraints.txt -r /tmp/llmp-requirements.txt \
    && (pip check > /tmp/llmp-check.txt || true) && diff /tmp/llmp-check-base.txt /tmp/llmp-check.txt \
    && mkdir -p /opt/llmp-reference && pip freeze > /opt/llmp-reference/resolved.txt
COPY logits.py logits_hf.py golden.py /opt/llmp-reference/
LABEL org.llmp.reference="hf"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
ENTRYPOINT []
