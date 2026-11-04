# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-prism-reference: PrismML's llama.cpp fork at tag prism-b12128-d7b2896
# (commit d7b28968306207fd176e7ff10796ccb6be607865, 2026-10-31) from its
# GitHub source archive (SHA-256 checked), its GGML built CPU-only, and
# prism_dequant, which reads a GGUF tensor with the fork's gguf reader and
# dequantizes rows with the fork's own type traits (PQ2_0, and the fork's
# Q2_0 and every other GGML type). Build context: tools/reference (images/build.py).
FROM nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
ADD --checksum=sha256:bae7bf2ca96cc81a7b5e916e6a9dfbfc48b8c4949b41f1c1d1a44f61db760afd \
    https://github.com/PrismML-Eng/llama.cpp/archive/d7b28968306207fd176e7ff10796ccb6be607865.tar.gz \
    /tmp/prism.tar.gz
COPY images/prism/prism_dequant.cpp /tmp/prism_dequant.cpp
RUN pip install --no-cache-dir cmake==3.31.6 \
    && mkdir -p /opt/prism && tar -xzf /tmp/prism.tar.gz -C /opt/prism --strip-components=1 \
    && rm /tmp/prism.tar.gz \
    && cmake -S /opt/prism -B /opt/prism/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF \
       -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF \
       -DLLAMA_BUILD_COMMON=OFF -DLLAMA_CURL=OFF \
    && cmake --build /opt/prism/build --target ggml ggml-base ggml-cpu \
    && find /opt/prism/build -name 'libggml*.a' \
    && g++ -O2 -std=c++17 -I/opt/prism/ggml/include -o /usr/local/bin/prism_dequant /tmp/prism_dequant.cpp \
       -Wl,--start-group $(find /opt/prism/build -name 'libggml*.a') -Wl,--end-group -lpthread -lgomp -ldl -lm \
    && rm /tmp/prism_dequant.cpp
LABEL org.llmp.reference="prism" org.llmp.llamacpp.commit="d7b28968306207fd176e7ff10796ccb6be607865"
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT []
