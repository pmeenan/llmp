# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate lights probabilities with the official Silero v5.1.2 ONNX graph."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from golden import sha256_file, write_provenance

revision = "6478567951ae5c9979ad7b234185b5515f4be7a1"
model = Path("/mnt/llm/checkpoints/github/snakers4/silero-vad") / revision / "silero_vad.onnx"
clip = Path("docs/experiments/m35-p4-audio/inputs/lights.wav")
out = Path("docs/experiments/silero-vad/golden")
assert sha256_file(model) == "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"
options = ort.SessionOptions()
options.inter_op_num_threads = options.intra_op_num_threads = 1
session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
samples = np.fromfile(clip, dtype="<i2", offset=44).astype(np.float32) / 32768
frames = np.pad(samples, (16 * 512, 32 * 512 + (-len(samples) % 512))).reshape(-1, 512)
state = np.zeros((2, 1, 128), np.float32)
context = np.zeros(64, np.float32)
values = []
for frame in frames:
    audio = np.concatenate((context, frame))[None, :]
    result, state = session.run(None, {"input": audio, "state": state, "sr": np.array(16000)})
    values.append(result.item())
    context = frame[-64:]
out.mkdir(parents=True, exist_ok=True)
(out / "lights.json").write_text(json.dumps(values, indent=1) + "\n")
image = json.loads(Path("tools/reference/images/images.json").read_text())["silero"]
# The GitHub archive has no Hugging Face manifest. Both loaders verify the model digest.
write_provenance(
    out, generator="tools/reference/silero_vad.py",
    command="/opt/python/bin/python3 -B tools/reference/silero_vad.py",
    image=image["tag"] + "@" + image["image_id"],
    source_pin=f"snakers4/silero-vad@{revision}, onnxruntime=={ort.__version__}",
    checkpoints=[], outputs=["lights.json"],
    inputs={str(path): sha256_file(path) for path in (model, clip)},
)
