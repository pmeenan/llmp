# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-media-reference: the independent reference for llmpalooza's
# FFmpeg-based media decoders. Pillow (its wheel's libwebp, libavif, libtiff,
# openjpeg), pillow-heif (libheif) and soundfile (libsndfile) are the decode
# references; PyAV's bundled FFmpeg is ONLY used to encode test fixtures
# (media_golden.py inputs) and is never the reference decoder for outputs our
# FFmpeg decodes. Dependencies are resolved once at build; the resolved set is
# images/media/receipt.json (images/build.py records it).
# Build context: tools/reference (images/build.py).
FROM python@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
COPY images/media/requirements.txt /tmp/llmp-requirements.txt
RUN pip install --no-cache-dir -r /tmp/llmp-requirements.txt \
    && pip check \
    && mkdir -p /opt/llmp-reference && pip freeze > /opt/llmp-reference/resolved.txt
LABEL org.llmp.reference="media"
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT []
