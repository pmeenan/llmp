# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""G6b: summarize ncu.sh's raw CSV pages (README section 1). Per profiled
kernel: duration (ms), registers, warps active, SM/tensor/issue/LSU
utilization, shared wavefronts and bank conflicts, L2 hit rate, the top
stall reasons (cycles per issue), and the L2 read sectors and L2 read misses
(DRAM reads) in MB.
  python3 ncu_summary.py <name>.raw.csv ..."""
import csv
import re
import sys

METRICS = {
    'ms': 'gpu__time_duration.sum',
    'regs': 'launch__registers_per_thread',
    'warps%': 'sm__warps_active.avg.pct_of_peak_sustained_active',
    'sm%': 'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'tensor%': 'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active',
    'issue%': 'smsp__issue_active.avg.pct_of_peak_sustained_active',
    'lsu%': 'sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active',
    'shm_wavefronts': 'l1tex__data_pipe_lsu_wavefronts_mem_shared.sum',
    'shm_conflicts': 'l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum',
    'l2hit%': 'lts__t_sector_hit_rate.pct',
    'smem_kb': 'launch__shared_mem_per_block_dynamic',
}
SECTORS = {
    'l2_read_mb': 'lts__t_sectors_srcunit_tex_op_read.sum',
    'dram_read_mb': 'lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum',
}
STALL = re.compile(r'^smsp__average_warps_issue_stalled_(\w+)_per_issue_active\.ratio$')


def number(text):
    return float(text.replace(',', ''))


for path in sys.argv[1:]:
    rows = list(csv.reader(open(path)))
    header = rows[0]
    index = {h: i for i, h in enumerate(header)}
    stalls = [(STALL.match(h).group(1), i) for h, i in index.items() if STALL.match(h)]
    print('##', path)
    for row in rows[2:]:
        if not row or not row[0].isdigit():
            continue
        template = re.search(r'<([^>]*)>', row[index['Kernel Name']])
        fields = [f'{n}={row[index[m]]}' for n, m in METRICS.items() if m in index]
        fields += [f'{n}={number(row[index[m]]) * 32 / 1e6:.0f}' for n, m in SECTORS.items() if m in index]
        ranked = sorted(((number(row[i]), n) for n, i in stalls if row[i]), reverse=True)
        print(row[0], template.group(1) if template else '', row[index['Grid Size']], ' '.join(fields))
        print('   stalls:', ' '.join(f'{n}={v:.2f}' for v, n in ranked[:6]))
