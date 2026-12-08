# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-vllm-reference: the official vLLM nightly arm64 release image
# (vllm/vllm-openai:nightly-aarch64, 0.35.0rc1.dev376+g899943466, torch
# 2.14.0+cu130, published 2026-12-07), unchanged but for llmpalooza's drivers
# and feature probe (images/vllm/probe.py).
# Build context: tools/reference (images/build.py).
FROM vllm/vllm-openai@sha256:c8f186a295a1b32d7b7a7fd0ce5848961e9a3bcab4b1e47a2f840a66450920d6
COPY logits.py golden.py images/vllm/probe.py /opt/llmp-reference/
RUN python3 -m pip freeze --all > /opt/llmp-reference/resolved.txt
LABEL org.llmp.reference="vllm"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
ENTRYPOINT []
