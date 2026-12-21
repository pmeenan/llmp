#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The two original Gemma launchers remain pinned and compiled with GGML flags."""
import hashlib
import json
import pathlib
import shlex
import sys

build = pathlib.Path(sys.argv[1])
receipt = json.loads((build / 'llmp-receipt.json').read_text())
ggml = next(c for c in receipt['components'] if c['id'] == 'ggml')
root = pathlib.Path(ggml['source']) / 'ggml/src/ggml-cuda'
expected = {
    'topk-moe.cu': '6573ee98a35757858a75ff11ef2a3a18eef825e666e0f43e6e8cd4d2a7db8b51',  # b13581
    'topk-moe.cuh': 'd9dde2384d4fc297dc526e45636db4211c9dd426d49aa6d9083a469065954518',
    'moe-weighted-reduction.cu': 'e4f4a40357edc0188ac7e5f3dab07de01f6de7773cde3195ecf6186aeb7524bf',
    'moe-weighted-reduction.cuh': '63ac4f0137d39e0624cf257f165df543e6ad0d739a095b8988e2f740498f6afb',
}
for name, digest in expected.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
assert ggml['version'] == 'b13581' and ggml['license'] == 'MIT' and not ggml['modified']
commands = json.loads((build / 'compile_commands.json').read_text())
for name in ('topk-moe.cu', 'moe-weighted-reduction.cu'):
    actual = [c for c in commands if pathlib.Path(c['file']).resolve() == (root / name).resolve()]
    assert len(actual) == int(receipt['cuda']), (name, len(actual))
    for command in actual:
        flags = shlex.split(command['command'])
        assert '-use_fast_math' in flags and '-extended-lambda' in flags, name
        assert 'GGML_LLMP' in command['command'], name
print('Gemma MoE pinned original source and compile inventory: PASS')
