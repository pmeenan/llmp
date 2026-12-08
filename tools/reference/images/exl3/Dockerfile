# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-exl3-reference (re-pin): ExLlamaV3 v1.7.1 (0ae901ba, 2026-12-07)
# from its authenticated source archive, its CUDA extension compiled at build
# for sm_121 only, on NGC PyTorch 26.11 (torch, triton and numpy kept as
# constraints). Build context: tools/reference (images/build.py).
FROM nvcr.io/nvidia/pytorch@sha256:9c6022a1664ec57bb15950aea3c5084bee9b303731401e552af4b4e7fb134cd1
ARG EXL3_COMMIT=0ae901ba08387d3b5d4237af0bd2d798ad75d22c
ADD --checksum=sha256:165ca6367cb916404abaf83c31cce599cde8ff11e240fdc60345665b00c450c1 \
    https://codeload.github.com/turboderp-org/exllamav3/tar.gz/0ae901ba08387d3b5d4237af0bd2d798ad75d22c \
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
    && grep -q '__version__ = "1.7.1"' /opt/exllamav3/exllamav3/version.py
ENV TORCH_CUDA_ARCH_LIST=12.1 MAX_JOBS=16 CUDA_DISABLE_PTX_JIT=1
RUN --mount=type=cache,id=llmp-exl3-0ae901ba-sm121,target=/cache \
    cd /opt/exllamav3 \
    && python setup.py build_ext --inplace --build-temp /cache/build \
    && ls exllamav3_ext*.so \
    && EXLLAMA_NOCOMPILE=1 pip install --no-deps --no-build-isolation --no-cache-dir . \
    && cp exllamav3_ext*.so "$(python -c 'import site; print(site.getsitepackages()[0])')/" \
    && cd / && python -c "import exllamav3, exllamav3_ext; from exllamav3.version import __version__ as v; assert v == '1.7.1', v; print(exllamav3.__file__, v)" \
    && mkdir -p /opt/llmp-reference && pip freeze > /opt/llmp-reference/resolved.txt
COPY logits.py logits_exl3.py golden.py /opt/llmp-reference/
LABEL org.llmp.reference="exl3" org.llmp.exllamav3.commit="${EXL3_COMMIT}"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
ENTRYPOINT []
