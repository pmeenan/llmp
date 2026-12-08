# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-vllm-qwen4-reference: official vLLM Qwen4 arm64 cu132 image
# (vllm/vllm-openai:qwen4-arm64-cu132, 0.1.dev26393+gf247de72b, torch
# 2.14.0+cu132), unchanged but for llmpalooza's drivers and feature probe.
# Build context: tools/reference (images/build.py).
FROM vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
COPY logits.py golden.py images/vllm/probe.py /opt/llmp-reference/
RUN python3 -m pip freeze --all > /opt/llmp-reference/resolved.txt
LABEL org.llmp.reference="vllm-qwen4"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
ENTRYPOINT []
