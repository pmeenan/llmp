#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D2: m35-u7e-qwen2/native_screen.py's workload, accepting the 21-token chat header the
runtime now reuses from its prefix cache in both arms alike (bounds.json serving_speed)."""
import dataclasses
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'm35-u7e-qwen2'))
import native_screen as u7e  # noqa: E402

gate = u7e.gate
gate.FAMILIES['qwen25'] = dataclasses.replace(gate.FAMILIES['qwen25'], template_prefix_tokens=21)
if __name__ == '__main__':
    sys.exit(gate.main())
