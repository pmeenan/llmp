# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
by={}
for r in rows: by[(r['arm'],r['sequences'],r['data'],r['index'])]=r
r1=r2=0; fails=[]
for (arm,seqs,data,i),r in sorted(by.items()):
    if arm!='g4b': continue
    m=by[('g4b-main',seqs,data,i)]
    for a,x in (('0022',r),('main',m)):
        for k in ('batched','reversed'):
            if not x[k]['bits_equal_solo']: fails.append(f'R1 {a} {seqs} {data} #{i} {k} diff {x[k]["max_diff_solo"]}')
    for k in ('solo','batched','reversed'):
        if r[k]['rel_rms']>m[k]['rel_rms']: fails.append(f'R2 {seqs} {data} #{i} {k} {r[k]["rel_rms"]:.3e}>{m[k]["rel_rms"]:.3e}')
    print(f'{seqs:16s} {data:9s} rows {r["rows"]:4d} cells {r["cells"]:4d}  0022 {r["solo"]["rel_rms"]:.3e}/{r["solo"]["worst"]:.2e}  main {m["solo"]["rel_rms"]:.3e}/{m["solo"]["worst"]:.2e}  floor {r["f16_operand_floor"]["rel_rms"]:.3e}  bits {r["batched"]["bits_equal_solo"]},{r["reversed"]["bits_equal_solo"]}/{m["batched"]["bits_equal_solo"]},{m["reversed"]["bits_equal_solo"]}  {r["implementation"]}')
print('FAILS' if fails else 'R1 and R2 pass', *fails, sep='\n')
