# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# Summarizes llmp_decode_templates --case nvfp4_w4a8 logs: production / w4a8 per cell
# (int8 input; 'fp4' rows: the declared-W4A4 input).
import json,sys,collections
cells=collections.OrderedDict(); rms={}
for line in open(sys.argv[1]):
    i=line.find('{')
    if i<0: continue
    try: d=json.loads(line[i:])
    except: continue
    if 'candidate' in d:
        cells.setdefault((d.get('template',''),d['shape'],d['rows']),[]).append(d)
    elif d.get('kind')=='correctness':
        rms[(d['template'],d['rows'])]=d['relative_rms']
print(f"{'shape':40s} rows  prod_us  w4a8_us  ratio  disjoint")
for (tm,sh,r),v in cells.items():
    sh=sh+(' fp4' if tm.endswith('fp4') else '')
    if len(v)<2: continue
    a,b=v[0],v[1]
    print(f"{sh:40s} {r:4d} {a['us']:8.1f} {b['us']:8.1f} {a['us']/b['us']:6.3f}  {'Y' if b['high']<a['low'] else ('N' if a['high']>=b['low'] else 'slow')}")
print("max rel rms", max(rms.values()) if rms else None)
