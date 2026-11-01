#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

"""Runs the complete M3.5 Qwen3.8 selected draft-head re-measurement suite.

Executes:
1. Kernel microbenchmark (llmp.vecq vs ggml.mul_mat.mmvq at 2560x47172, rows 1, 2, 4).
2. Workload 1: Production cohort benchmark (llmp_model_layout_bench) at C1, C2, C4.
3. Workload 2: Long-prompt speculative benchmark (llmp_qwen38_draft_head_bench) at C1, C2, C4.
4. Generates results.json and formatted Markdown comparison tables.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path("/home/pmeenan/llmp")
STORE_DIR = Path("/home/pmeenan/scratch/m35-qwen38-q4-head-store")
TARGET_ID = "02354af162f30b6ec6a117d5311da7d642c5be3128867750be55eeb7b6cd38b9"
BF16_DRAFTER_ID = "bb49b7da7edb78202a64f1f9ab049412a10f2a9f73eb4eef66608e81b011f263"
Q4_DRAFTER_ID = "6d3985eea2efb9436169ccb6eb206fb2905e39cb138aaf3998b012a872ba3b52"
ASSETS_DIR = Path(
    f"/home/pmeenan/.local/share/llmp/artifacts/{BF16_DRAFTER_ID}/meta"
)
PROMPT_1536 = Path(
    "/home/pmeenan/.local/share/llmp/references/qwen-device-masks/inputs/prompt.json"
)
WAVE_PROMPTS = Path(
    "/home/pmeenan/.local/share/llmp/references/qwen-device-masks/inputs/wave-prompts.json"
)

BUILD_DIR = BASE_DIR / "build" / "spark-native" / "benchmarks"
VECQ_BENCH = BUILD_DIR / "llmp_vecq_bench"
LAYOUT_BENCH = BUILD_DIR / "llmp_model_layout_bench"
DRAFT_HEAD_BENCH = BUILD_DIR / "llmp_qwen38_draft_head_bench"

OUT_DIR = BASE_DIR / "docs" / "experiments" / "m35-qwen38-selected-draft-head-remeasure"
SCRATCH_ROOT = Path("/home/pmeenan/scratch/m35-remeasure-runs")


def run_cmd(cmd, desc=""):
    print(f"=== Running {desc}: {' '.join(str(c) for c in cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAILED (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        sys.exit(1)
    return res.stdout


def parse_samples(output: str):
    """Parses sample outputs from benchmark run."""
    samples = []
    # e.g.: sample=1 warm=false owners=1 prefill_seconds=0.123456 decode_seconds=1.234567 (optional: total_seconds=...)
    pattern = re.compile(
        r"sample=(\d+)\s+warm=(\w+)\s+owners=(\d+)\s+prefill_seconds=([\d\.]+)\s+decode_seconds=([\d\.]+)(?:\s+total_seconds=([\d\.]+))?"
    )
    for line in output.splitlines():
        m = pattern.search(line)
        if m:
            s_idx = int(m.group(1))
            warm = m.group(2) == "true"
            owners = int(m.group(3))
            prefill = float(m.group(4))
            decode = float(m.group(5))
            total = float(m.group(6)) if m.group(6) else (prefill + decode)
            samples.append(
                {
                    "sample": s_idx,
                    "warm": warm,
                    "owners": owners,
                    "prefill_s": prefill,
                    "decode_s": decode,
                    "total_s": total,
                }
            )

    # Median from output if printed
    med_pat = re.compile(
        r"median\s+owners=(\d+)\s+prefill_seconds=([\d\.]+)\s+decode_seconds=([\d\.]+)(?:\s+total_seconds=([\d\.]+))?"
    )
    median = None
    for line in output.splitlines():
        m = med_pat.search(line)
        if m:
            prefill = float(m.group(2))
            decode = float(m.group(3))
            total = float(m.group(4)) if m.group(4) else (prefill + decode)
            median = {
                "owners": int(m.group(1)),
                "prefill_s": prefill,
                "decode_s": decode,
                "total_s": total,
            }

    counts_pat = re.compile(
        r"counts phase=(\w+)\s+joined_prefill_steps=(\d+)\s+joined_prefill_rows=(\d+)\s+joined_waves=(\d+)\s+joined_units=(\d+)\s+speculative_units=(\d+)\s+drafted=(\d+)\s+accepted=(\d+)\s+discarded=(\d+)\s+greedy_tokens=(\d+)\s+head_rows=(\d+)"
    )
    counts = {}
    for line in output.splitlines():
        m = counts_pat.search(line)
        if m:
            phase = m.group(1)
            counts[phase] = {
                "joined_prefill_steps": int(m.group(2)),
                "joined_prefill_rows": int(m.group(3)),
                "joined_waves": int(m.group(4)),
                "joined_units": int(m.group(5)),
                "speculative_units": int(m.group(6)),
                "drafted": int(m.group(7)),
                "accepted": int(m.group(8)),
                "discarded": int(m.group(9)),
                "greedy_tokens": int(m.group(10)),
                "head_rows": int(m.group(11)),
            }

    memory_pat = re.compile(
        r"memory phase=(\w+)\s+required_activation=(\d+)\s+required_pool=(\d+)\s+rounded_activation=(\d+)\s+rounded_pool=(\d+)\s+weight_extent_bytes=(\d+)\s+resident_weight_bytes=(\d+)"
    )
    memory = {}
    for line in output.splitlines():
        m = memory_pat.search(line)
        if m:
            phase = m.group(1)
            memory[phase] = {
                "weight_extent_bytes": int(m.group(6)),
                "resident_weight_bytes": int(m.group(7)),
            }

    # Extract engine info
    engine_line = ""
    for line in output.splitlines():
        if line.startswith("engine="):
            engine_line = line[7:]

    return {
        "samples": samples,
        "median": median,
        "counts": counts,
        "memory": memory,
        "engine": engine_line,
        "raw_stdout": output,
    }


def main():
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    all_results = {}

    # 1. Kernel screening
    print("=== Step 1: Kernel Screening (2560x47172 Q4_1) ===")
    vecq_out = run_cmd(
        [
            str(VECQ_BENCH),
            "--sweep",
            "1",
            "--shapes",
            "2560x47172",
            "--types",
            "q4_1",
        ],
        desc="vecq sweep",
    )
    kernel_rows = {}
    for line in vecq_out.splitlines():
        if line.startswith("sweep q4_1 2560x47172"):
            parts = line.split()
            cols = int(parts[3])
            vecq_us = float(parts[4])
            mmvq_us = float(parts[5])
            kernel_rows[cols] = {"vecq_us": vecq_us, "mmvq_us": mmvq_us}
    all_results["kernel_screening"] = kernel_rows
    print("Kernel results:", kernel_rows)

    # Helper for running ABBA
    def run_abba(bench_bin, name, c_slots, prompt_file=None):
        runs = {}
        # ABBA: BF16_1, Q4_1, Q4_2, BF16_2
        arm_order = [
            ("BF16_1", BF16_DRAFTER_ID),
            ("Q4_1", Q4_DRAFTER_ID),
            ("Q4_2", Q4_DRAFTER_ID),
            ("BF16_2", BF16_DRAFTER_ID),
        ]
        for arm_name, drafter_id in arm_order:
            scratch = SCRATCH_ROOT / f"{name}_{arm_name}"
            if scratch.exists():
                shutil.rmtree(scratch)
            cmd = [
                str(bench_bin),
                str(STORE_DIR),
                TARGET_ID,
                drafter_id,
                str(scratch),
                str(ASSETS_DIR),
                str(c_slots),
            ]
            if prompt_file:
                cmd.append(str(prompt_file))
            cmd.append("paid")
            out = run_cmd(cmd, desc=f"{name} {arm_name}")
            parsed = parse_samples(out)
            runs[arm_name] = parsed
            shutil.rmtree(scratch, ignore_errors=True)

        # Control run: one BF16 and one Q4
        control_runs = {}
        for c_arm, d_id in [("BF16", BF16_DRAFTER_ID), ("Q4_1", Q4_DRAFTER_ID)]:
            scratch = SCRATCH_ROOT / f"{name}_control_{c_arm}"
            if scratch.exists():
                shutil.rmtree(scratch)
            cmd = [
                str(bench_bin),
                str(STORE_DIR),
                TARGET_ID,
                d_id,
                str(scratch),
                str(ASSETS_DIR),
                str(c_slots),
            ]
            if prompt_file:
                cmd.append(str(prompt_file))
            cmd.append("control")
            out = run_cmd(cmd, desc=f"{name} control {c_arm}")
            control_runs[c_arm] = parse_samples(out)
            shutil.rmtree(scratch, ignore_errors=True)

        return {"paid_abba": runs, "control": control_runs}

    # 2. Workload 1: Production Cohort Benchmark (llmp_model_layout_bench)
    print("\n=== Step 2: Workload 1 (llmp_model_layout_bench) ===")
    layout_results = {}
    for c in [1, 2, 4]:
        print(f"--- Running Workload 1 C{c} ---")
        res = run_abba(LAYOUT_BENCH, f"layout_C{c}", c)
        layout_results[f"C{c}"] = res
    all_results["workload_1_cohort"] = layout_results

    # 3. Workload 2: Long-Prompt Speculative Benchmark (llmp_qwen38_draft_head_bench)
    print("\n=== Step 3: Workload 2 (llmp_qwen38_draft_head_bench) ===")
    long_results = {}
    for c in [1, 2, 4]:
        pfile = WAVE_PROMPTS if c == 2 else PROMPT_1536
        print(f"--- Running Workload 2 C{c} with {pfile.name} ---")
        res = run_abba(DRAFT_HEAD_BENCH, f"long_prompt_C{c}", c, pfile)
        long_results[f"C{c}"] = res
    all_results["workload_2_long_prompt"] = long_results

    # Save results.json
    res_path = OUT_DIR / "results.json"
    with open(res_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved raw results to {res_path}")

    # Print summary tables
    print("\n================ SUMMARY TABLES ================")
    print("## Kernel Screening (2560x47172 Q4_1)")
    print("| Columns | llmp.vecq (us) | ggml.mul_mat.mmvq (us) | Faster |")
    print("|---|---:|---:|---|")
    for cols in [1, 2, 4]:
        if cols in kernel_rows:
            vq = kernel_rows[cols]["vecq_us"]
            mq = kernel_rows[cols]["mmvq_us"]
            winner = "llmp.vecq" if vq <= mq else "ggml.mul_mat.mmvq"
            diff = ((vq - mq) / mq) * 100.0
            print(f"| {cols} | {vq:.2f} | {mq:.2f} | {winner} ({abs(diff):.1f}%) |")

    def print_workload_table(w_data, title, is_long=False):
        print(f"\n## {title}")
        print(
            "| Cohort | Metric | BF16 (1) | Q4_1 (1) | Q4_1 (2) | BF16 (2) | BF16 Mean | Q4_1 Mean | Delta % | Bookend Move |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in ["C1", "C2", "C4"]:
            arm_data = w_data[c]["paid_abba"]
            for metric, mkey in [
                ("Generation (s)", "total_s"),
                ("Decode (s)", "decode_s"),
                ("Prefill (s)", "prefill_s"),
            ]:
                b1 = arm_data["BF16_1"]["median"][mkey]
                q1 = arm_data["Q4_1"]["median"][mkey]
                q2 = arm_data["Q4_2"]["median"][mkey]
                b2 = arm_data["BF16_2"]["median"][mkey]
                b_mean = (b1 + b2) / 2.0
                q_mean = (q1 + q2) / 2.0
                delta_pct = ((q_mean - b_mean) / b_mean) * 100.0
                bookend_move = ((b2 - b1) / b1) * 100.0
                print(
                    f"| {c} | {metric} | {b1:.6f} | {q1:.6f} | {q2:.6f} | {b2:.6f} | {b_mean:.6f} | {q_mean:.6f} | {delta_pct:+.2f}% | {bookend_move:+.2f}% |"
                )

    print_workload_table(
        layout_results, "Workload 1: Production Cohort Benchmark (64-token prompt)"
    )
    print_workload_table(
        long_results, "Workload 2: Long-Prompt Speculative Benchmark (1536/1280-token prompt)", is_long=True
    )

    print("\n### TensorFold C1 Comparison")
    tf_c1_gen = 1.791231
    tf_c1_dec = 0.6084
    q4_c1_med = long_results["C1"]["paid_abba"]["Q4_1"]["median"]
    q4_c1_gen = q4_c1_med["total_s"]
    q4_c1_dec = q4_c1_med["decode_s"]
    print(f"TensorFold Reference: {tf_c1_gen:.6f} s gen / {tf_c1_dec:.6f} s dec")
    print(f"Llmpalooza Q4_1 C1:   {q4_c1_gen:.6f} s gen / {q4_c1_dec:.6f} s dec")
    print(
        f"Versus TensorFold:    {((q4_c1_gen - tf_c1_gen)/tf_c1_gen)*100.0:+.2f}% gen / {((q4_c1_dec - tf_c1_dec)/tf_c1_dec)*100.0:+.2f}% dec"
    )


if __name__ == "__main__":
    main()
