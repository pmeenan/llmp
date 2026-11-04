# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-llamacpp-reference: the pinned llama.cpp release image
# (docs/experiments/llama-reference-refresh/pins.json) plus llamacpp_logits,
# the teacher-forced logit dumper of tools/reference/logits.py, compiled
# against that release's own llama.h from its authenticated source archive.
# Build context: tools/reference (images/build.py).
FROM ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db
ARG LLAMA_COMMIT=d81235049384534c167caea52b85a694f6103d14
ADD --checksum=sha256:6b58785f0a82898f4c3442417ff962e2d4b231b1bee5d033902ad90b27901e14 \
    https://codeload.github.com/ggml-org/llama.cpp/tar.gz/d81235049384534c167caea52b85a694f6103d14 \
    /tmp/llama.cpp.tar.gz
COPY llamacpp_logits.cc logits.py golden.py /opt/llmp-reference/
RUN mkdir -p /opt/llama-src \
    && tar -xzf /tmp/llama.cpp.tar.gz -C /opt/llama-src --strip-components=1 \
         "llama.cpp-${LLAMA_COMMIT}/include" "llama.cpp-${LLAMA_COMMIT}/ggml/include" \
    && rm /tmp/llama.cpp.tar.gz \
    && g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -Werror \
         -I/opt/llama-src/include -I/opt/llama-src/ggml/include \
         /opt/llmp-reference/llamacpp_logits.cc -L/app -Wl,-rpath,/app \
         -lllama -lggml -lggml-base -o /opt/llmp-reference/llamacpp_logits \
    && /app/llama-server --version 2>&1 | grep -q d812350
LABEL org.llmp.reference="llamacpp" org.llmp.llama-cpp.commit="${LLAMA_COMMIT}"
ENTRYPOINT []
