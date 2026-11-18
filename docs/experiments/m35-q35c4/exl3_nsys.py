# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Runs ../m35-d2f2-moe-experts/exl3_speed.py (argv passed through) under nsys, then synchronizes
the device and stops the profiler so CUPTI retrieves every kernel's timestamps before the
process exits (without it nsys dropped ~48k incomplete graph-node kernel records).

    exl3_nsys.py /exp/exl3_speed.py --model ... (inside the reference image, under nsys)
"""
import runpy, sys, time

import torch

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
torch.cuda.synchronize()
time.sleep(1)
torch.cuda.cudart().cudaProfilerStop()
