#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""NORMW-7: one image_bench request (prompt 0, seed 42), its PNG saved: grab.py RUNTIME SHARE SIZE STEPS OUT.png"""
import base64, json, pathlib, shutil, sys, http.client
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
import image_bench as ib  # noqa: E402
import speed_gate as sg  # noqa: E402

runtime, share, size, steps, out = sys.argv[1:6]
root = pathlib.Path(__file__).resolve().parents[3]
run_dir = pathlib.Path(out).with_suffix(".work")
shutil.rmtree(run_dir, ignore_errors=True)
run_dir.mkdir(parents=True, mode=0o700)
template = ('schema_version = 2\n[storage]\ndata_dir = "{data}"\n'
            f'installed = "{{share}}/{sg.V1_STORE}"\n[client]\nbind = ["loopback"]\nport = {{port}}\n'
            + (root / "docs/experiments/m35-image-batching/models.toml").read_text())
config = run_dir / "node.toml"
config.write_text(sg.render_config(template, pathlib.Path(share), run_dir / "data", 18094))
service = sg.Service(pathlib.Path(runtime).resolve(), config, run_dir, 18094, {})
try:
    service.wait_ready()
    body = {"model": "image", "prompt": ib.PROMPTS[0], "n": 1, "size": size,
            "num_inference_steps": int(steps), "seed": 42, "response_format": "b64_json"}
    conn = http.client.HTTPConnection("127.0.0.1", 18094, timeout=3600)
    conn.request("POST", "/v1/images/generations", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    if resp.status != 200:
        sys.exit(f"status {resp.status}: {data[:300]!r}")
    pathlib.Path(out).write_bytes(base64.b64decode(json.loads(data)["data"][0]["b64_json"]))
finally:
    service.stop()
    shutil.rmtree(run_dir, ignore_errors=True)
