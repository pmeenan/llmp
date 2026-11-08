# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-llamacpp-reference-v090: llama.cpp v0.9.0 (cd959bae, image build
# b12110), the release GGML is pinned to since D3a, plus llamacpp_logits
# compiled against that release's own llama.h from its authenticated source
# archive (the same archive third_party/sources.lock.json pins for GGML).
# Its MMQ and MMVQ build the Q8_1 activation sums from the quantized values
# (upstream 8fc037672), as llmpalooza's GGML kernels now do; the v0.6.0
# image (../llamacpp) stays for the goldens recorded against it.
# Build context: tools/reference (images/build.py).
FROM ghcr.io/ggml-org/llama.cpp@sha256:9576e95b5e070efa17d8e4989da4aa5581b791ccf65c678100649289f09da020
ARG LLAMA_COMMIT=cd959bae99ff4bed22bef2604f45241c09bbb8c8
ADD --checksum=sha256:fbe74146a3cdc00f706773eb233bc4aedb7d8c3c7e2122440e492a99c1ec5a76 \
    https://codeload.github.com/ggml-org/llama.cpp/tar.gz/cd959bae99ff4bed22bef2604f45241c09bbb8c8 \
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
    && /app/llama-server --version 2>&1 | grep -q cd959ba
LABEL org.llmp.reference="llamacpp" org.llmp.llama-cpp.commit="${LLAMA_COMMIT}"
ENTRYPOINT []
