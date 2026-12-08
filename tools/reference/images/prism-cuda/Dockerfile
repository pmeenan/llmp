# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-prism-cuda-reference: PrismML's llama.cpp fork at tag v0.0.2-prism
# (commit bc8122e43a6876b340c0b9e419d8c6276275cb50) from its GitHub source
# archive (SHA-256 checked), built with CUDA for sm_121 (GB10), providing
# /app/llama-server, /app/llama-bench, /app/llama-cli, and
# /opt/llmp-reference/llamacpp_logits. Build context: tools/reference (images/build.py).
FROM nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
ARG PRISM_COMMIT=bc8122e43a6876b340c0b9e419d8c6276275cb50
ADD --checksum=sha256:8367014a02eefea291b07119b8e809f4b4fdaab029d20639e2410c358c279019 \
    https://codeload.github.com/PrismML-Eng/llama.cpp/tar.gz/bc8122e43a6876b340c0b9e419d8c6276275cb50 \
    /tmp/prism.tar.gz
COPY llamacpp_logits.cc logits.py golden.py /opt/llmp-reference/
RUN pip install --no-cache-dir cmake==3.31.6 \
    && mkdir -p /opt/prism /app \
    && tar -xzf /tmp/prism.tar.gz -C /opt/prism --strip-components=1 \
    && rm /tmp/prism.tar.gz \
    && cmake -S /opt/prism -B /opt/prism/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DGGML_NATIVE=OFF \
       -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
       -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_CURL=OFF \
       -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    && cmake --build /opt/prism/build --target llama-server llama-bench llama-cli \
    && cp -a /opt/prism/build/bin/* /app/ \
    && rm -rf /opt/prism/build
RUN g++ -std=c++20 -O2 -march=armv8-a -Wall -Wextra -Werror -Wno-deprecated-declarations \
      -I/opt/prism/include -I/opt/prism/ggml/include \
      /opt/llmp-reference/llamacpp_logits.cc -L/app -Wl,-rpath,/app \
      -Wl,--allow-shlib-undefined -lllama -lggml -lggml-base \
      -o /opt/llmp-reference/llamacpp_logits
LABEL org.llmp.reference="prism-cuda" org.llmp.llamacpp.commit="${PRISM_COMMIT}"
ENV LD_LIBRARY_PATH="/app:${LD_LIBRARY_PATH}"
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT []
