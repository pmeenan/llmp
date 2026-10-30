#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded U7e workload using the production speed-gate client and lifecycle."""
import dataclasses
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'tools'))
import speed_gate as gate

gate.FAMILIES['qwen25'] = dataclasses.replace(
    gate.FAMILIES['qwen25'], prompt_chars=2048, max_tokens=32,
    repeats=2, cells=(1, 2, 4))
if __name__ == '__main__':
    if '--heldout' in sys.argv:
        sys.argv.remove('--heldout')
        original_passage = gate.passage
        gate.passage = lambda corpus, index, chars: original_passage(
            corpus, 100004 if index == 100003 else index, chars)
    sys.exit(gate.main())
