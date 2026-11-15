#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""prereg.json quality.qwen: native arms' held-out scores against ExLlamaV3's.

    qwen_compare.py REF.json MAIN512.json D2F1_512.json D2F1_1024.json

REF is ../m35-d2-exllamav3/ref_score.py's output; the others are native_screen.py quality's
*-score.json. Per d2f1 arm: |mean NLL - reference| <= 0.01; paired mean |d2f1 - ref| <=
1.10 x main's + 0.001 (or d2f1 closer to the truth); max |d2f1 - ref| <= 0.5.
"""
import json
import sys


def native(path):
    lp = json.load(open(path))['choices'][0]['logprobs']
    return [int(t.split(':', 1)[1]) for t in lp['tokens']], lp['token_logprobs'][1:]


ref = json.load(open(sys.argv[1]))
truth = ref['target_logprobs']
arms = {}
for name, path in zip(('main512', 'd2f1_512', 'd2f1_1024'), sys.argv[2:5]):
    ids, lp = native(path)
    assert len(lp) == len(truth) == ref['ids'] - 1
    arms[name] = (ids, lp)
assert arms['main512'][0] == arms['d2f1_512'][0] == arms['d2f1_1024'][0]


def dist(a):
    d = [abs(x - y) for x, y in zip(a, truth)]
    return {'mean_nll': -sum(a) / len(a), 'paired_mean_abs': sum(d) / len(d), 'max_abs': max(d)}


out = {'targets': len(truth), 'reference_mean_nll': -sum(truth) / len(truth)}
for name in arms:
    out[name] = dist(arms[name][1])
for name in ('d2f1_512', 'd2f1_1024'):
    r = out[name]
    m = out['main512']
    r['mean_nll_diff'] = abs(r['mean_nll'] - out['reference_mean_nll'])
    r['pass_mean'] = r['mean_nll_diff'] <= 0.01
    r['paired_bound'] = 1.10 * m['paired_mean_abs'] + 0.001
    r['pass_paired'] = r['paired_mean_abs'] <= r['paired_bound'] or r['paired_mean_abs'] < m['paired_mean_abs']
    r['pass_max'] = r['max_abs'] <= 0.5
    r['pass'] = r['pass_mean'] and r['pass_paired'] and r['pass_max']
print(json.dumps(out, indent=1))
