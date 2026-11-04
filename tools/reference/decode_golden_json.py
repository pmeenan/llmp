# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Small JSON goldens for the C9 decode comparisons (stdlib only).

Two kinds, both text, both tiny enough for Git:

* ``hashed_case``: for a comparison that must be bit-equal. The golden keeps the
  SHA-256 of upstream's exact F32 output bytes (little-endian, row-major) and
  ``SAMPLES`` sampled values, so a failing test can show where it differs.
  Sample positions follow a seeded rule: ``random.Random("llmp-c9/<case name>")``
  draws ``SAMPLES`` indices with ``randrange(count)`` (sorted, duplicates kept
  out); ``SAMPLE_RULE`` records it in every golden.
* ``f16_hex``: for a tolerance comparison. Upstream's F16 values, four hex digits
  per value (the F16 bit pattern, big-endian digits), concatenated; lossless where
  upstream's output is F16.
"""

import hashlib
import random
import struct

SAMPLES = 16
SAMPLE_RULE = ('random.Random("llmp-c9/" + case_name).randrange(count) drawn until 16 distinct '
               'indices (or all of them if count < 16), sorted')


def sample_indices(name, count):
    rng = random.Random("llmp-c9/" + name)
    want = min(SAMPLES, count)
    chosen = set()
    while len(chosen) < want:
        chosen.add(rng.randrange(count))
    return sorted(chosen)


def hashed_case(name, f32_le_bytes):
    """sha256, element count and sampled values of upstream's F32 output bytes."""
    count = len(f32_le_bytes) // 4
    assert len(f32_le_bytes) == count * 4
    samples = []
    for i in sample_indices(name, count):
        (value,) = struct.unpack_from("<f", f32_le_bytes, 4 * i)
        samples.append({"i": i, "v": value})
    return {"sha256": hashlib.sha256(f32_le_bytes).hexdigest(), "count": count,
            "samples": samples}


def f16_hex(f16_words):
    """Concatenated four-digit hex of the F16 bit patterns (iterable of ints)."""
    return "".join(f"{w:04x}" for w in f16_words)
