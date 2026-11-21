# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-vllm-ink-reference: the official Inkling 2 Mini vLLM image for arm64
# (vllm/vllm-openai:inkling-2-mini-arm64-7cb5dae, published 2026-11-20; the
# recipe at recipes.vllm.ai/thinkingmachines/Inkling-2-Mini needs vLLM >= 0.35.0
# and names this image), unchanged but for llmpalooza's drivers and the
# feature probe. Build context: tools/reference (images/build.py).
FROM vllm/vllm-openai@sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648
COPY logits.py golden.py images/vllm/probe.py /opt/llmp-reference/
RUN python3 -m pip freeze --all > /opt/llmp-reference/resolved.txt
LABEL org.llmp.reference="vllm-ink"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
ENTRYPOINT []
