# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""G6b: per speed run (run.sh speed's bench.json files, named
speed-<old|new>-<arm>-<time>) the median prefill and decode tok/s of the
valid repeats at each depth (prereg-model.json: a repeat is invalid if its
decode is negative or its prefill below 60% of the arm's other repeats)."""
import json
import pathlib
import statistics
import sys

rows = {}
for path in sys.argv[1:]:
    name = pathlib.Path(path).parent.name.split('-')  # speed, which, arm..., time
    which, arm = name[1], '-'.join(name[2:-1])
    result = json.load(open(path))['result']
    for depth in sorted({r['depth'] for r in result}):
        reps = [r for r in result if r['depth'] == depth]
        valid, invalid = [], []
        for r in reps:
            others = [o['prefill_tok_s'] for o in reps if o is not r]
            low = others and r['prefill_tok_s'] < 0.6 * statistics.median(others)
            (invalid if r['decode_tok_s'] < 0 or low else valid).append(r)
        rows[(arm, depth, which)] = (statistics.median(r['prefill_tok_s'] for r in valid),
                                     statistics.median(r['decode_tok_s'] for r in valid),
                                     len(valid), len(invalid))
print('| Arm | Depth | Old prefill | New prefill | New/old | Old decode | New decode | Valid repeats (old/new) |')
print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
for arm, depth in sorted({(a, d) for a, d, _ in rows}):
    o, n = rows.get((arm, depth, 'old')), rows.get((arm, depth, 'new'))
    if not o or not n:
        continue
    print(f'| {arm} | {depth:,} | {o[0]:,.1f} | {n[0]:,.1f} | {n[0] / o[0] - 1:+.1%} | '
          f'{o[1]:.2f} | {n[1]:.2f} | {o[2]}/{n[2]} |')
