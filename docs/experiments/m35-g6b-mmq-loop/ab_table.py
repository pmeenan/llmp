# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""G6b: tabulate ab.sh's log (prereg-product.json's rule): per row the mean
of each binary's two medians, new/old, and the rule's verdict."""
import sys

runs = []  # [(sha, {key: ms})]
for line in open(sys.argv[1]):
    line = line.strip()
    if line.startswith('== '):
        runs.append((line[3:], {}))
        continue
    p = line.split(',')
    if len(p) < 9 or p[0] == 'model' or not runs:
        continue
    runs[-1][1][(p[0], p[1], int(p[6]), p[7])] = float(p[8])
if len(runs) != 4:
    sys.exit(f'expected 4 runs, found {len(runs)}')
old = [runs[0][1], runs[2][1]]
new = [runs[1][1], runs[3][1]]
ok = True
print('| Shape | M | Arm | Old ms | New ms | New/old |')
print('| --- | ---: | --- | ---: | ---: | ---: |')
for key in runs[0][1]:
    o = sum(r[key] for r in old) / 2
    n = sum(r[key] for r in new) / 2
    ratio = n / o
    model, role, m, arm = key
    expert = role not in ('dense', 'q4_k-up', 'q8_0-up')
    note = ''
    if expert and ratio > 1.05:
        ok = False
        note = ' (fails: > 1.05)'
    if expert and model in ('gpt-oss-120b', 'dsv4-flash') and m == 4096 and ratio > 0.95:
        ok = False
        note = ' (fails: > 0.95 at 4,096)'
    if not expert and not 0.95 <= ratio <= 1.05:
        note = ' (control outside 0.95-1.05)'
    print(f'| {model} {role} | {m:,} | {arm} | {o:.3f} | {n:.3f} | {ratio:.3f}{note} |')
print('rule met' if ok else 'rule NOT met')
