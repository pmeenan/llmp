#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the matching streamed HTTP screen on the pinned llama.cpp image."""
import argparse
import json
import pathlib
import subprocess
import time
import urllib.request

from native_screen import gate

IMAGE = 'ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db'
p = argparse.ArgumentParser()
p.add_argument('--out', type=pathlib.Path, required=True)
p.add_argument('--model', type=pathlib.Path, required=True)
p.add_argument('--corpus', type=pathlib.Path, required=True)
p.add_argument('--port', type=int, default=18729)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
name = 'llmp-u7e-llama'
cmd = ['docker', 'run', '--rm', '--name', name, '--network', 'host', '--gpus', 'all', '--stop-signal', 'SIGINT',
       '--memory', '16g', '--memory-swap', '16g',
       '-v', f'{a.model.resolve().parent}:/models:ro', '--entrypoint', '/app/llama-server',
       IMAGE, '-m', '/models/' + a.model.name, '-ngl', '99', '-c', '32768', '-np', '4',
       '-b', '4096', '-ub', '4096', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16',
       '--port', str(a.port), '--host', '127.0.0.1', '--alias', 'qwen25']
record = {'command': cmd, 'model_sha256': gate.sha256_file(a.model), 'passes': []}
original = gate.stream_chat

def fresh(port, body, barrier=None, **kwargs):
    return original(port, dict(body, cache_prompt=False), barrier, **kwargs)

gate.stream_chat = fresh
try:
    with (a.out / 'server.log').open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        start = time.monotonic()
        while True:
            if proc.poll() is not None or time.monotonic() - start > 120:
                raise RuntimeError('reference did not start')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2) as health:
                    if health.status == 200:
                        break
            except OSError:
                pass
            time.sleep(.2)
        corpus = gate.load_corpus(a.corpus)
        index = 0
        for repeat in range(3):
            cells = {}
            for count in (1, 2, 4):
                cells[f'C{count}'] = gate.run_cell(a.port, gate.FAMILIES['qwen25'], corpus, index, count)
                index += count
            record['passes'].append({'warmup': repeat == 0, 'cells': cells})
except Exception as exc:
    record['error'] = str(exc)
finally:
    subprocess.run(['docker', 'stop', '-t', '10', name], capture_output=True, timeout=30)
    if 'proc' in globals():
        record['returncode'] = proc.wait(timeout=30)
    record['retired'] = subprocess.run(['docker', 'inspect', name], capture_output=True).returncode != 0
    (a.out / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
if record.get('error') or not record['retired'] or any(
        c['problems'] for p in record['passes'] for c in p['cells'].values()):
    raise SystemExit(1)
