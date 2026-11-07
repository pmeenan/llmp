#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D2: native held-out target log-likelihoods against ExLlamaV3 v1.6.6's on the same token IDs.

    quality_vs_reference.py REF.json PRE_SCORE.json D2_SCORE.json

REF is ref_score.py's output; the scores are native_screen.py quality's *-score.json. Prints each
arm's mean NLL and its paired distance to the reference, and bounds-r2.json's reference_quality
verdict.
"""
import json
import sys


def native(path):
    lp = json.load(open(path))['choices'][0]['logprobs']
    return [int(t.split(':', 1)[1]) for t in lp['tokens']], lp['token_logprobs'][1:]


ref = json.load(open(sys.argv[1]))
ids_pre, pre = native(sys.argv[2])
ids_d2, d2 = native(sys.argv[3])
truth = ref['target_logprobs']
assert ids_pre == ids_d2 and len(pre) == len(d2) == len(truth) == ref['ids'] - 1


def dist(a):
    d = [abs(x - y) for x, y in zip(a, truth)]
    return {'mean_nll': -sum(a) / len(a), 'paired_mean_abs': sum(d) / len(d), 'max_abs': max(d)}


out = {'targets': len(truth), 'reference_mean_nll': -sum(truth) / len(truth), 'pre_d2': dist(pre),
       'd2': dist(d2)}
out['pass'] = (abs(out['d2']['mean_nll'] - out['reference_mean_nll']) <= 0.01 and
               out['d2']['paired_mean_abs'] <= 1.10 * out['pre_d2']['paired_mean_abs'] + 0.001 and
               out['d2']['max_abs'] <= 0.5)
print(json.dumps(out, indent=1))
