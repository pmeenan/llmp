# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-tensorfold-reference: official signed Zig TensorFold native release
# (ashhart/TensorFold v1.4.0, published 2026-12-07) verified by SHA-256 and
# Ed25519 release signature (runtime-trust.json), on CUDA 13.0.2 base.
# Build context: tools/reference (images/build.py).
FROM ubuntu@sha256:0441d7a15b4d567b3e581c598cea45bd2f38cb2834c3b706550c8bebf075064f AS fetch
ARG TENSORFOLD_VERSION=1.4.0
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl openssl \
    && rm -rf /var/lib/apt/lists/*
COPY images/tensorfold/runtime-trust.json /fetch/trust.json
WORKDIR /fetch
ADD --checksum=sha256:66e37cec32bf0968ab400b068d61e4126a6875e958faffeb46d52319f3f8fb52 \
    https://github.com/ashhart/TensorFold/releases/download/v1.4.0/tensorfold-1.4.0-linux-aarch64.tar.gz \
    /fetch/tensorfold-1.4.0-linux-aarch64.tar.gz
RUN set -eu; \
    a="tensorfold-${TENSORFOLD_VERSION}-linux-aarch64.tar.gz"; \
    u="https://github.com/ashhart/TensorFold/releases/download/v${TENSORFOLD_VERSION}"; \
    curl -fsSLO "$u/$a.sha256" -fsSLO "$u/$a.sha256.sig"; \
    sha256sum -c "$a.sha256"; \
    sed -n 's/.*"ed25519PublicKey": *"\([^"]*\)".*/\1/p' trust.json | sed 's/\\n/\n/g' > release.pem; \
    { printf 'tensorfold-native-checksum-v1\n'; cat "$a.sha256"; } > signed; \
    openssl pkeyutl -verify -pubin -inkey release.pem -rawin -in signed -sigfile "$a.sha256.sig"; \
    mkdir /opt/tensorfold; \
    tar -xzf "$a" -C /opt/tensorfold --strip-components=1; \
    cd /opt/tensorfold && sha256sum --quiet -c SHA256SUMS

FROM nvidia/cuda@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libcublas-13-0=13.0.2.14-1 libnccl2=2.30.7-1+cuda13.3 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o ubuntu -g ubuntu /huggingface
COPY --from=fetch /opt/tensorfold /opt/tensorfold
RUN /opt/tensorfold/bin/tensorfold-native --version
LABEL org.llmp.reference="tensorfold" org.llmp.tensorfold.version="1.4.0"
ENV PATH=/opt/tensorfold/bin:$PATH \
    HF_HOME=/huggingface \
    HF_HUB_OFFLINE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 8080
ENTRYPOINT []
