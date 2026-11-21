#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Whether two logits.py dumps have the same records (every line after the header, which names the runtime).
records_equal.py A B"""
import sys
a, b = (open(p).read().splitlines()[1:] for p in sys.argv[1:3])
same = a == b
print(f"{sys.argv[1].rsplit('/', 1)[-1]} vs {sys.argv[2].rsplit('/', 1)[-1]}: {len(a)} / {len(b)} records, "
      + ("equal" if same else f"DIFFER (first at record {next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))})"))
sys.exit(0 if same else 1)
