# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-sglang-reference: official lmsysorg/sglang:dev-cu13 arm64 image
# (nightly-dev-cu13-20261207-11249fb5, 2026-12-07, Qwen4 + DFlash2),
# unchanged but for llmpalooza's offline env and resolved package list.
# Build context: tools/reference (images/build.py).
FROM lmsysorg/sglang@sha256:ee4f190a2fc264ad9dc9f5823d1b00870fe64272c0ab3bbcf0a5c16e023ef3ed
COPY golden.py /opt/llmp-reference/
RUN mkdir -p /opt/llmp-reference && python3 -m pip freeze --all > /opt/llmp-reference/resolved.txt
LABEL org.llmp.reference="sglang"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENTRYPOINT []
