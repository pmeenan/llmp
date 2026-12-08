# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-ferrite-qwen4-reference: Ferrite-Qwen4 v6 (deathbyorderfill/Qwen4_SD_RUST_Engine,
# commit 8c8eba41, 2026-12-06) — zero-dependency Rust + custom Blackwell sm_121a
# CUDA engine for Qwen4-35B-A3B-NVFP4 + DFlash2/MTP on GB10.
# Build context: tools/reference (images/build.py).
FROM nvidia/cuda@sha256:450d11555d20ac8ebbbc13ebf17589c2bd42869171a90179ce7098b4a5e64c6a AS build
ARG FERRITE_COMMIT=8c8eba417ee9c2031f0c27dc790a8c1716cabea9
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl build-essential cargo rustc \
    && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:6a2a20bb3532fbf69bba63e3bb2e6f1ed4c61d317bede65de82921f10a2391be \
    https://codeload.github.com/deathbyorderfill/Qwen4_SD_RUST_Engine/tar.gz/8c8eba417ee9c2031f0c27dc790a8c1716cabea9 \
    /tmp/ferrite.tar.gz
RUN mkdir -p /src/ferrite \
    && tar -xzf /tmp/ferrite.tar.gz -C /src/ferrite --strip-components=1 \
    && rm /tmp/ferrite.tar.gz \
    && cd /src/ferrite \
    && rm -f Cargo.lock \
    && cargo build --release \
    && ls -la target/release/ferrite-qwen4

FROM nvidia/cuda@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libcublas-13-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/ferrite/target/release/ferrite-qwen4 /usr/local/bin/ferrite-qwen4
LABEL org.llmp.reference="ferrite-qwen4" org.llmp.ferrite.commit="8c8eba417ee9c2031f0c27dc790a8c1716cabea9"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 30000
ENTRYPOINT []
