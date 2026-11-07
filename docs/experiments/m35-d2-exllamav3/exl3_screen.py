#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D2: m35-u7e-qwen2/exl3_screen.py on the v1.6.6 reference image, which holds no transformers.

The chat prompt is rendered with jinja2 from the checkpoint's tokenizer_config.json chat_template
(the same template, cd8e9439...) and encoded with ExLlamaV3's tokenizer, special tokens parsed, in
place of Tokenizer.hf_chat_template (which imports transformers). Everything else is u7e's screen.
"""
import argparse
import hashlib
import json
import pathlib
import time

import torch
import sys
sys.path.insert(0, '/w/docs/experiments/m35-u7e-qwen2')
from native_screen import gate
import jinja2
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job, TopPSampler
from exllamav3.ext import exllamav3_ext as ext

p = argparse.ArgumentParser()
p.add_argument('--model', type=pathlib.Path, required=True)
p.add_argument('--corpus', type=pathlib.Path, required=True)
p.add_argument('--out', type=pathlib.Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
# Stock Generator always reuses partial common chat headers. Disable only that
# host-side matcher for this paid-work control; kernel dispatch is unchanged.
ext.count_match_tensor = lambda *args: 0
config = Config.from_directory(str(a.model))
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=32768, max_batch_size=4)
model.load(device='cuda:0')
tokenizer = Tokenizer.from_config(config)
generator = Generator(model, cache, tokenizer, max_batch_size=4, max_chunk_size=4096)
corpus = gate.load_corpus(a.corpus)
template_text = json.loads((a.model / 'tokenizer_config.json').read_text())['chat_template']
template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(template_text)


def render(messages):
    text = template.render(messages=messages, add_generation_prompt=True)
    return tokenizer.encode(text, add_bos=False, encode_special_tokens=True)
record = {'model_sha256': gate.sha256_file(a.model / 'model.safetensors'),
          'torch': torch.__version__, 'cuda': torch.version.cuda,
          'template_sha256': hashlib.sha256(template_text.encode()).hexdigest(),
          'partial_prefix_reuse': 'disabled: ext.count_match_tensor returns zero',
          'cache_tokens': 32768, 'max_batch_size': 4, 'max_chunk_size': 4096,
          'passes': []}
index = 0
with torch.inference_mode():
    for repeat in range(3):
        cells = {}
        for count in (1, 2, 4):
            ids = [render([{'role': 'user', 'content': gate.prompt(corpus, index + i, 2048)}])
                   for i in range(count)]
            # Cancel pending work; unique prefixes below are checked for zero cache reuse.
            generator.clear_queue()
            jobs = [Job(input_ids=tokens, max_new_tokens=32,
                        stop_conditions=config.eos_token_id_list,
                        sampler=TopPSampler(top_p=0, temperature=0), identifier=i)
                    for i, tokens in enumerate(ids)]
            events = [[] for _ in jobs]
            final = [None for _ in jobs]
            torch.cuda.synchronize()
            began = time.perf_counter()
            for job in jobs:
                generator.enqueue(job)
            while generator.num_remaining_jobs():
                for event in generator.iterate():
                    i = event['identifier']
                    if event['stage'] == 'streaming' and 'token_ids' in event:
                        tokens = event['token_ids'].reshape(-1).tolist()
                        events[i].extend([(time.perf_counter() - began, t) for t in tokens])
                    if event['eos']:
                        final[i] = {k: event.get(k) for k in
                                    ('new_tokens', 'time_prefill', 'time_generate', 'eos_reason',
                                     'cached_pages', 'cached_tokens')}
                        final[i]['reply_sha256'] = hashlib.sha256(
                            event['full_completion'].encode()).hexdigest()
            if any(r is None or r['new_tokens'] != 32 or r['cached_tokens'] != 0
                   for r in final):
                raise RuntimeError(f'incomplete generation or cached input: {final}')
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - began
            cells[f'C{count}'] = {'prompt_tokens': [t.numel() for t in ids],
                                 'input_sha256': [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in ids],
                                 'wall_s': elapsed, 'final': final, 'events': events,
                                 'wall_tok_s': sum(r['new_tokens'] for r in final) / elapsed}
            index += count
        record['passes'].append({'warmup': repeat == 0, 'cells': cells})
        (a.out / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
