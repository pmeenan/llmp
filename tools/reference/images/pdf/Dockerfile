# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-pdf-reference: the independent reference for llmp-pdf, the PDFium-based
# text extractor (M3.5 DocIn-2b). poppler's pdftotext is the reference engine:
# it shares no code with PDFium. poppler-utils is taken from the base's Debian
# archive at build, once; the resolved dpkg versions are written to
# /opt/llmp-reference/resolved.txt and recorded in images/pdf/receipt.json
# (images/build.py). Every later run is offline.
# Build context: tools/reference (images/build.py).
FROM python@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/llmp-reference \
    && dpkg-query -W poppler-utils 'libpoppler*' > /opt/llmp-reference/resolved.txt \
    && pdftotext -v 2> /opt/llmp-reference/pdftotext-version.txt
LABEL org.llmp.reference="pdf"
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT []
