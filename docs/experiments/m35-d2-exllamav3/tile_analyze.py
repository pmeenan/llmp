#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Analyse llmp_exl3_tile_screen output (slice D2).

    tile_analyze.py v1-calibrate LOG            the first screen's cost grid (d2-tile1)
    tile_analyze.py v1-gate LOG BOUNDS.json     the first screen's gate (d2-tile2)
    tile_analyze.py calibrate LOG               v2: the A/A per-case bound and a cost grid
    tile_analyze.py gate LOG BOUNDS.json        v2: the registered gate

v1 lines: case,codebook,bits,k,n,rows,shape,tile_m,blocks,us,us_min,us_max,max_abs,selected.
v2 lines: case,kind,codebook,bits,half,output,k,n,rows,arm,shape,tile_m,blocks,concurrency,us,
us_min,us_max,rel_rms_vs_shape1,selected,old. "old" marks the plan without row tiles; the "aa"
arm times that plan a second time, interleaved, as the same-plan noise.
"""
import collections
import csv
import json
import math
import sys

TM = [0, 16, 16, 16, 16, 32, 48, 64]
TK = [0, 16, 32, 32, 16, 32, 32, 32]
TN = [0, 128, 128, 256, 512, 128, 128, 128]


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def rows_of(path, fields):
    return [r for r in csv.reader(l for l in open(path) if l[:1].isdigit() and l.count(',') >= fields - 1)]


def v1_cases(path):
    cases = collections.defaultdict(list)
    for r in rows_of(path, 14):
        cases[int(r[0])].append(dict(rows=int(r[5]), k=int(r[3]), n=int(r[4]), shape=int(r[6]),
                                     blocks=int(r[8]), us=float(r[9]), lo=float(r[10]),
                                     hi=float(r[11]), sel=int(r[13])))
    return cases


def v1_pick(arms, cost):
    best, work = None, None
    for a in sorted(arms, key=lambda a: a['shape']):
        s, rows = a['shape'], a['rows']
        if cost is None and s > 4:
            continue
        if TM[s] > 16 and rows <= TM[s] // 2:
            continue
        slices = (a['k'] // TK[s]) * (a['n'] // TN[s])
        passes = 1 if cost is None else -(-rows // TM[s])
        w = passes * (-(-slices // a['blocks'])) * TK[s] * TN[s] * (1000 if cost is None else cost[TM[s]])
        if work is None or w < work:
            best, work = a, w
    return best


def v2_cases(path):
    cases = collections.defaultdict(list)
    for r in rows_of(path, 20):
        cases[int(r[0])].append(dict(kind=r[1], cb=int(r[2]), bits=int(r[3]), half=int(r[4]),
                                     out=r[5], k=int(r[6]), n=int(r[7]), rows=int(r[8]),
                                     aa=r[9] == 'aa', shape=int(r[10]), blocks=int(r[12]),
                                     us=float(r[14]), rel=float(r[17]), sel=int(r[18]),
                                     old=int(r[19])))
    return cases


def v2_parts(arms):
    timed = [a for a in arms if not a['aa']]
    sel = [a for a in timed if a['sel']]
    old = [a for a in timed if a['old']]
    aa = [a for a in arms if a['aa']]
    assert len(sel) == 1 and len(old) == 1 and len(aa) == 1, arms[0]
    return sel[0], old[0], aa[0], timed


def main():
    mode, path = sys.argv[1], sys.argv[2]
    if mode == 'v1-calibrate':
        cases = v1_cases(path)
        best = None
        for c32 in range(1000, 2001, 50):
            for c48 in range(c32, 3001, 100):
                for c64 in range(c48, 4001, 100):
                    cost = {16: 1000, 32: c32, 48: c48, 64: c64}
                    g = geo([v1_pick(a, cost)['us'] / v1_pick(a, None)['us'] for a in cases.values()
                             if a[0]['rows'] >= 17])
                    if best is None or g < best[0]:
                        best = (g, cost)
        spreads = sorted((a['hi'] - a['lo']) / a['us'] for arms in cases.values() for a in arms)
        p95 = spreads[int(0.95 * (len(spreads) - 1))]
        print(json.dumps({'cases': len(cases), 'best_geomean_selected_over_old': best[0],
                          'cost': best[1], 'p95_batch_spread': p95,
                          'per_case_bound': 1 + max(0.01, 2 * p95)}, indent=1))
    elif mode == 'v1-gate':
        cases = v1_cases(path)
        bound = json.load(open(sys.argv[3]))['tile_screen']['per_case_bound']
        ratios, over, changed = [], [], 0
        for arms in cases.values():
            sel = [a for a in arms if a['sel']][0]
            old = v1_pick(arms, None)
            if arms[0]['rows'] <= 16:
                changed += sel['shape'] != old['shape']
                continue
            r = sel['us'] / old['us']
            ratios.append(r)
            if r > bound:
                over.append(r)
        print(json.dumps({'cases_rows_ge_17': len(ratios), 'geomean': geo(ratios), 'max': max(ratios),
                          'over_bound': over, 'rows_le_16_changes': changed}, indent=1))
    elif mode == 'calibrate':
        cases = v2_cases(path)
        noise = sorted(abs(v2_parts(a)[2]['us'] / v2_parts(a)[1]['us'] - 1) for a in cases.values())
        p95 = noise[int(0.95 * (len(noise) - 1))]
        # How a fitted per-tile cost would do, against counting passes alike (RowTileCost 1000).
        def pick(timed, cost):
            best, work = None, None
            for a in sorted(timed, key=lambda a: a['shape']):
                s, rows = a['shape'], a['rows']
                if TM[s] > 16 and rows <= TM[s] // 2:
                    continue
                slices = (a['k'] // TK[s]) * (a['n'] // TN[s])
                w = -(-rows // TM[s]) * (-(-slices // a['blocks'])) * TK[s] * TN[s] * cost[TM[s]]
                if work is None or w < work:
                    best, work = a, w
            return best
        def score(cost):
            return geo([pick(v2_parts(a)[3], cost)['us'] / v2_parts(a)[1]['us']
                        for a in cases.values() if a[0]['rows'] >= 17])
        equal = score({16: 1000, 32: 1000, 48: 1000, 64: 1000})
        best = None
        for c32 in range(500, 2001, 250):
            for c48 in range(500, 3001, 250):
                for c64 in range(500, 4001, 250):
                    g = score({16: 1000, 32: c32, 48: c48, 64: c64})
                    if best is None or g < best[0]:
                        best = (g, {32: c32, 48: c48, 64: c64})
        print(json.dumps({'cases': len(cases), 'aa_p95_abs_ratio': p95,
                          'per_case_bound': 1 + max(0.01, 2 * p95),
                          'equal_cost_geomean_selected_over_old': equal,
                          'best_cost': best[1], 'best_cost_geomean': best[0]}, indent=1))
    elif mode == 'gate':
        cases = v2_cases(path)
        bound = json.load(open(sys.argv[3]))['tile_screen_v2']['per_case_bound']
        by = collections.defaultdict(list)
        over, changed, ratios = [], 0, collections.defaultdict(list)
        worst_rel = max(a['rel'] for arms in cases.values() for a in arms)
        for arms in cases.values():
            sel, old, aa, timed = v2_parts(arms)
            a0 = arms[0]
            if a0['rows'] <= 16:
                changed += sel['shape'] != old['shape']
                continue
            r = sel['us'] / old['us']
            ratios[a0['kind']].append(r)
            cls = f"{a0['kind']} cb{a0['cb']} K{a0['bits']}{'.5' if a0['half'] else ''} {a0['out']}"
            by[cls].append(r)
            if r > bound:
                over.append((round(r, 4), cls, a0['k'], a0['n'], a0['rows'], sel['shape'], old['shape']))
        by_rows = collections.defaultdict(list)
        for arms in cases.values():
            if arms[0]['rows'] >= 17:
                sel, old, _, _ = v2_parts(arms)
                by_rows[(arms[0]['kind'], arms[0]['rows'])].append(sel['us'] / old['us'])
        out = {'per_case_bound': bound, 'worst_rel_rms_vs_shape1': worst_rel,
               'rows_le_16_selection_changes': changed, 'cases_over_bound': over,
               'kinds': {k: {'cases': len(v), 'geomean': geo(v), 'min': min(v), 'max': max(v),
                             'pass': geo(v) <= 1.0} for k, v in ratios.items()},
               'by_class_geomean': {k: round(geo(v), 4) for k, v in sorted(by.items())},
               'by_rows_geomean': {f'{k[0]} {k[1]}': round(geo(v), 4) for k, v in sorted(by_rows.items())}}
        out['pass'] = (not over and changed == 0 and all(v['pass'] for v in out['kinds'].values()))
        print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
