#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Reads llmp_history_reach analyze outputs (JSON, counts only) and prints
prereg.json's metrics. Usage: summarize.py NAME=analysis.json ..."""

import json
import sys

SCOPES = ("window4096", "whole_all", "whole_recent8", "cross_recent8")


def metrics(scope, depth, positions):
    out = {"solo_R7": positions / scope["solo_steps7"], "solo_R3": positions / scope["solo_steps3"],
           "coverage": scope["proposing"] / positions,
           "long_share": sum(scope["accepted_hist"][4:]) / positions}
    for policy in (0, 1):
        s_dr = scope["beside_drafter_steps"][policy]
        s_h = scope["beside_history_steps"][policy]
        t_h = scope["beside_history_tokens"][policy]
        c_h = scope["beside_history_cost"][policy]
        base = s_dr + t_h / (depth + 1)
        out[f"p{policy}"] = {"gain_cost": base / (s_dr + c_h), "gain_steps": base / (s_dr + s_h),
                             "history_token_share": t_h / positions,
                             "tokens_per_history_step": t_h / s_h if s_h else 0.0,
                             "failed_share": scope["beside_failed"][policy] / s_h if s_h else 0.0}
    reach = scope["reach_accepted"]
    out["reach_accepted_share"] = [r / max(1, sum(reach)) for r in reach]
    return out


def main():
    result = {}
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        data = json.load(open(path))
        entry = {"positions": data["positions"], "over_262144": data["over_262144"],
                 "drafter": [data["drafter_depth"], data["drafter_tokens_per_step"], data["row_cost"]]}
        for population, scopes in data["populations"].items():
            n = data["positions"] if population == "all" else data["positions"] - data["over_262144"]
            entry[population] = {s: metrics(scopes[s], data["drafter_depth"], n) for s in SCOPES}
        result[name] = entry
    json.dump(result, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
