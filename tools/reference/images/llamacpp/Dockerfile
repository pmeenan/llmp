# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-llamacpp-reference: the pinned llama.cpp full-cuda arm64 image
# (b13043, 1.1.1-dev, commit 6606b17dd, 2026-12-07) plus llamacpp_logits,
# the teacher-forced logit dumper of tools/reference/logits.py, compiled
# against that commit's own llama.h from its authenticated source archive.
# Build context: tools/reference (images/build.py).
FROM ghcr.io/ggml-org/llama.cpp@sha256:5580745c230d8c184b9d8a12ecec6a728dde1ccc602f8c7357a1ac3236899d09
ARG LLAMA_COMMIT=6606b17dd38199a6320ea788536ab14007ebe60c
ADD --checksum=sha256:ab53b854c9eb6a066eef635cc4996708b58f5e189be42943b11396e7a1ea96a3 \
    https://codeload.github.com/ggml-org/llama.cpp/tar.gz/6606b17dd38199a6320ea788536ab14007ebe60c \
    /tmp/llama.cpp.tar.gz
COPY llamacpp_logits.cc logits.py golden.py /opt/llmp-reference/
RUN mkdir -p /opt/llama-src \
    && tar -xzf /tmp/llama.cpp.tar.gz -C /opt/llama-src --strip-components=1 \
         "llama.cpp-${LLAMA_COMMIT}/include" "llama.cpp-${LLAMA_COMMIT}/ggml/include" \
    && rm /tmp/llama.cpp.tar.gz \
    && g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -Werror -Wno-deprecated-declarations \
         -I/opt/llama-src/include -I/opt/llama-src/ggml/include \
         /opt/llmp-reference/llamacpp_logits.cc -L/app -Wl,-rpath,/app \
         -lllama -lggml -lggml-base -o /opt/llmp-reference/llamacpp_logits \
    && /app/llama-server --version 2>&1 | grep -q 6606b17dd
LABEL org.llmp.reference="llamacpp" org.llmp.llama-cpp.commit="${LLAMA_COMMIT}"
ENTRYPOINT []
