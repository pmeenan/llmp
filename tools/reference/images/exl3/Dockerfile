# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-exl3-reference (re-pin): ExLlamaV3 v1.6.6 (bd1f5191, 2026-10-31; the
# owner-approved re-pin past v1.5.2, docs/m35-families.md) from its
# authenticated source archive, its CUDA extension compiled at build for
# sm_121 only, on NGC PyTorch 26.07 (torch, triton and numpy kept as
# constraints). It needs no ARM patch: v1.6.6 guards its x86 CPU probes and
# spin waits (upstream #393). The previous pin, llmp-exl3-reference:20260922
# (6b84a21b with docs/experiments/exl3-reference/arm-reference.patch), stays
# the parity anchor. The extension compile resumes from a BuildKit cache
# mount, so a build interrupted by its job's time limit continues where it
# stopped. Build context: tools/reference (images/build.py).
FROM nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
ARG EXL3_COMMIT=bd1f519172406a9560bd5c90e61000691bb69a07
ADD --checksum=sha256:20e6670c4947e1d8165e0b72ff9ee8bfe3cf42306c692b21ef81044a245d402c \
    https://codeload.github.com/turboderp-org/exllamav3/tar.gz/bd1f519172406a9560bd5c90e61000691bb69a07 \
    /tmp/exllamav3.tar.gz
COPY images/exl3/requirements.txt /tmp/llmp-requirements.txt
# pip check must report exactly what it reports on the base (NGC's own
# triton-kernels lacks pytest): nothing this layer installs may add a conflict.
RUN pip freeze | grep -i -E '^(torch|torchvision|triton|numpy|flash[_-]attn)==' > /tmp/llmp-base-constraints.txt \
    && (pip check > /tmp/llmp-check-base.txt || true) \
    && pip install --no-cache-dir -c /tmp/llmp-base-constraints.txt -r /tmp/llmp-requirements.txt \
    && (pip check > /tmp/llmp-check.txt || true) && diff /tmp/llmp-check-base.txt /tmp/llmp-check.txt \
    && mkdir -p /opt/exllamav3 \
    && tar -xzf /tmp/exllamav3.tar.gz -C /opt/exllamav3 --strip-components=1 \
    && rm /tmp/exllamav3.tar.gz \
    && grep -q '__version__ = "1.6.6"' /opt/exllamav3/exllamav3/version.py
ENV TORCH_CUDA_ARCH_LIST=12.1 MAX_JOBS=16 CUDA_DISABLE_PTX_JIT=1
RUN --mount=type=cache,id=llmp-exl3-bd1f5191-sm121,target=/cache \
    cd /opt/exllamav3 \
    && python setup.py build_ext --inplace --build-temp /cache/build \
    && ls exllamav3_ext*.so \
    && EXLLAMA_NOCOMPILE=1 pip install --no-deps --no-build-isolation --no-cache-dir . \
    && cp exllamav3_ext*.so "$(python -c 'import site; print(site.getsitepackages()[0])')/" \
    && cd / && python -c "import exllamav3, exllamav3_ext; from exllamav3.version import __version__ as v; assert v == '1.6.6', v; print(exllamav3.__file__, v)" \
    && mkdir -p /opt/llmp-reference && pip freeze > /opt/llmp-reference/resolved.txt
COPY logits.py logits_exl3.py golden.py /opt/llmp-reference/
LABEL org.llmp.reference="exl3" org.llmp.exllamav3.commit="${EXL3_COMMIT}"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
ENTRYPOINT []
