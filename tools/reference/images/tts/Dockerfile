# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# llmp-tts-reference: the upstream speech references on NGC PyTorch 26.07
# (torch, triton and numpy kept as constraints): qwen-tts 0.1.1 (Qwen3-TTS,
# with the transformers 4.57.3 it pins), kokoro 0.9.4 with misaki[en] 0.9.4
# and spaCy's en_core_web_sm 3.8.0 (misaki would otherwise download it at
# run time), and the Breeze-TTS-2 inference code at daa6cb2e from its
# authenticated source archive (/opt/breeze-tts, on PYTHONPATH). Upstream
# Breeze pins torch 2.9.1; this image runs it on the base's torch 2.13.
# Build context: tools/reference (images/build.py).
FROM nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
ADD --checksum=sha256:f5b739daec6291cd27d5e5a18539c33df2c8b101faf5aa7e0207a32bf3141463 \
    https://codeload.github.com/breezeblue-ai/breeze-tts/tar.gz/daa6cb2efe5471f09369229f322d20bb956cb3c3 \
    /tmp/breeze-tts.tar.gz
ADD --checksum=sha256:1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85 \
    https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl \
    /tmp/en_core_web_sm-3.8.0-py3-none-any.whl
COPY images/tts/requirements.txt /tmp/llmp-requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends sox libsox-dev espeak-ng \
    && rm -rf /var/lib/apt/lists/* \
    && pip freeze | grep -i -E '^(torch|torchvision|triton|numpy|flash[_-]attn)==' > /tmp/llmp-base-constraints.txt \
    && (pip check > /tmp/llmp-check-base.txt || true) \
    && pip install --no-cache-dir -c /tmp/llmp-base-constraints.txt -r /tmp/llmp-requirements.txt \
         /tmp/en_core_web_sm-3.8.0-py3-none-any.whl \
    && (pip check > /tmp/llmp-check.txt || true) && (diff /tmp/llmp-check-base.txt /tmp/llmp-check.txt || true) \
    && mkdir -p /opt/breeze-tts \
    && tar -xzf /tmp/breeze-tts.tar.gz -C /opt/breeze-tts --strip-components=1 \
    && rm /tmp/breeze-tts.tar.gz /tmp/en_core_web_sm-3.8.0-py3-none-any.whl \
    && python -c "import qwen_tts, kokoro, misaki.en, torchaudio, spacy; spacy.load('en_core_web_sm')" \
    && mkdir -p /opt/llmp-reference && pip freeze > /opt/llmp-reference/resolved.txt \
    && (pip check > /opt/llmp-reference/pip-check.txt || true)
COPY tts_smoke.py golden.py /opt/llmp-reference/
LABEL org.llmp.reference="tts" org.llmp.breeze-tts.commit="daa6cb2efe5471f09369229f322d20bb956cb3c3"
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/opt/breeze-tts
ENTRYPOINT []
