<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Silero VAD frame probabilities

The [generator](../../../tools/reference/silero_vad.py) runs the authenticated
v5.1.2 ONNX graph on CPU. It supplies 64 samples of context and carries the
recurrent state across 512-sample frames. The [test](../../../tests/unit/silero_vad_test.cc)
runs the native implementation on the same 16 kHz fixture. Both readers verify
the GitHub model digest directly. The provenance records that file under
`inputs` because it has no Hugging Face revision manifest.

The x86-64 reference image uses `llmp-reference:check` (image ID
`sha256:0aac18c3f00724d8f5561f7b83e5e2eb1129ea856335d89f5782981b3a829272`)
with uv's standalone CPython 3.13.15 at `/opt/python` and `PYTHONPATH=/opt/deps`
containing onnxruntime 1.32.0, numpy 2.5.5, flatbuffers 26.12.11,
packaging 26.4 and protobuf 7.37.1. Run from the source root with the
GitHub archive mounted read-only and only the output directory writable.

```sh
hostlock shared --label "llmp: Silero reference" -- docker run --rm --network none \
  --user "$(id -u):$(id -g)" -e LLMP_REFERENCE_HOST="$(hostname)" \
  -v "$PWD:/src:ro" -v "$PWD/docs/experiments/silero-vad/golden:/src/docs/experiments/silero-vad/golden" \
  -v /mnt/llm/checkpoints/github/snakers4:/mnt/llm/checkpoints/github/snakers4:ro \
  -w /src llmp-silero-reference:f4 tools/reference/silero_vad.py
```
