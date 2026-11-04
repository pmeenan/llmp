# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-vllm-reference: the official vLLM v0.33.0 release image for arm64
# (vllm/vllm-openai:v0.33.0-aarch64, published 2026-11-02), unchanged but for
# llmpalooza's drivers and the feature probe (images/vllm/probe.py), which
# records what this release registers for the M3.5 comparisons.
# Build context: tools/reference (images/build.py).
FROM vllm/vllm-openai@sha256:e3481489818d3e563cae517b84ab959cc8b69f85a9fbb771c189140131ffc65c
COPY logits.py golden.py images/vllm/probe.py /opt/llmp-reference/
RUN python3 -m pip freeze --all > /opt/llmp-reference/resolved.txt
LABEL org.llmp.reference="vllm"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
ENTRYPOINT []
