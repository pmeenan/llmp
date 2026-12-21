# syntax=docker/dockerfile:1.26.0@sha256:ecfaec9ed6d810b56388c508f4121597bfbba70d41a6dfeee4d8cad5f295fc32
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Multi-arch OCI image (linux/arm64 + linux/amd64) built directly from the
# production Debian package per D-098, so binaries, notices, copyright, SBOM,
# and layout match the .deb byte-for-byte.
#
# Build context must contain debs/llmp_<version>_<arch>.deb:
#   docker buildx build --platform linux/arm64,linux/amd64 \
#     -f packaging/oci/Dockerfile -t ghcr.io/pmeenan/llmp:beta oci-ctx/
#
# Documented run flags (D-098; never use seccomp=unconfined):
#   docker run --rm --gpus all \
#     --ulimit memlock=-1:-1 \
#     --security-opt seccomp=./packaging/oci/llmp-seccomp.json \
#     --network host \
#     -v /var/lib/llmp:/var/lib/llmp \
#     -v /etc/llmp:/etc/llmp:ro \
#     ghcr.io/pmeenan/llmp:beta

FROM docker.io/library/ubuntu:24.04@sha256:008173c23f95b170204355c12626cb5a965d779a7e1283b09e9cffbb1bf33ca3

ARG TARGETARCH
ARG LLMP_VERSION=dev

LABEL org.opencontainers.image.title="llmpalooza" \
      org.opencontainers.image.description="just-in-time LLM inference engine with SSD paging" \
      org.opencontainers.image.source="https://github.com/pmeenan/llmp" \
      org.opencontainers.image.url="https://github.com/pmeenan/llmp" \
      org.opencontainers.image.version="${LLMP_VERSION}" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY debs/ /tmp/debs/

# The host supplies libcuda.so.1 via NVIDIA Container Toolkit (--gpus all).
# Install a dummy libcuda.so.1 virtual package satisfy-check? No: unpack with
# dpkg + apt-get -f if needed, or better, register only the host driver note.
# Here we check that the matching architecture .deb exists and install it with
# dpkg (ignoring only the host-injected libcuda.so.1 dependency) after
# installing all other dependencies (libc6, libgcc-s1, systemd, util-linux).
RUN set -eu \
 && deb=$(ls /tmp/debs/llmp_*_"${TARGETARCH}".deb) \
 && apt-get update \
 && apt-get install -y --no-install-recommends libgcc-s1 systemd util-linux ca-certificates \
 && dpkg --ignore-depends=libcuda.so.1 -i "$deb" \
 && rm -rf /tmp/debs /var/lib/apt/lists/*

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

USER llmp
WORKDIR /var/lib/llmp

# Data roles must be bind-mounted from a local ext4/XFS/Btrfs host filesystem
# (direct I/O and role checks refuse overlayfs; D-073, D-098).
VOLUME ["/var/lib/llmp"]

EXPOSE 8114 8115

ENTRYPOINT ["/usr/libexec/llmp/llmp-runtime"]
