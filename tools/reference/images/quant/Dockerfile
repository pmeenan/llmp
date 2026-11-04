# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-quant-reference: the independent dequantizers of the quantization
# formats the engine decodes (C9): AutoAWQ 0.2.9's dequantize_gemm (awq/utils/
# packing_utils.py), GPTQModel 7.8.0's TorchLinear.dequantize_weight,
# compressed-tensors 0.20.1's unpack/dequantize and MLX 0.32.4's mx.dequantize
# (CPU wheel), on NGC PyTorch 26.07 (torch, triton and numpy kept as
# constraints). AutoAWQ and GPTQModel are used from their source archives
# (SHA-256 checked below), imported by path, never installed (their builds
# compile CUDA extensions the comparison does not use).
# Build context: tools/reference (images/build.py).
FROM nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
COPY images/quant/requirements.txt /tmp/llmp-requirements.txt
RUN pip freeze | grep -i -E '^(torch|torchvision|triton|numpy|flash[_-]attn)==' > /tmp/llmp-base-constraints.txt \
    && pip install --no-cache-dir -c /tmp/llmp-base-constraints.txt -r /tmp/llmp-requirements.txt \
    && mkdir -p /opt/quant /tmp/src \
    && pip download --no-deps --no-binary :all: -d /tmp/src gptqmodel==7.8.0 autoawq==0.2.9 \
    && printf '%s\n' \
       'cf08b96b0dc492f7358a9f50604e9ff8d81f97426246bd928b30fc738cd05ac8  /tmp/src/gptqmodel-7.8.0.tar.gz' \
       'f3397687118c7d23c769de0de05ff1dca8950a2644acbe1b6eb1399c691fe7ee  /tmp/src/autoawq-0.2.9.tar.gz' \
       | sha256sum -c - \
    && tar -xzf /tmp/src/gptqmodel-7.8.0.tar.gz -C /opt/quant \
    && tar -xzf /tmp/src/autoawq-0.2.9.tar.gz -C /opt/quant \
    && rm -rf /tmp/src \
    && mkdir -p /opt/llmp-reference && pip freeze > /opt/llmp-reference/resolved.txt
COPY golden.py /opt/llmp-reference/
LABEL org.llmp.reference="quant"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
ENTRYPOINT []
