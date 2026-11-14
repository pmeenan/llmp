#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""logits_hf.py over a GGUF, with the llama3 RoPE scaling transformers' GGUF reader drops.

Run like logits_hf.py inside llmp-hf-reference, with tools/reference mounted at /llmp. When
the GGUF holds `rope_freqs.weight` (llama.cpp's per-dimension frequency divisors), transformers'
own llama3 inverse frequencies (LlamaRotaryEmbedding with rope_type llama3 and LLAMA3_ROPE's
parameters, the checkpoint's published config) replace the default ones, after checking that
they equal the GGUF's default frequencies divided by rope_freqs to 1e-5. Without the tensor
the model runs as transformers loads it.
"""
import copy, json, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, "/llmp")
import logits_hf  # noqa: E402

_load = logits_hf.load


def load(args):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer, model = _load(args)
    if model is None:
        return tokenizer, model
    import gguf
    import numpy as np
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    reader = gguf.GGUFReader(os.path.join(args.model, args.gguf))
    found = [t for t in reader.tensors if t.name == "rope_freqs.weight"]
    if not found:
        print("truth_gguf: no rope_freqs.weight; transformers' default RoPE", file=sys.stderr)
        return tokenizer, model
    factors = torch.tensor(np.array(found[0].data, dtype=np.float32).reshape(-1))
    rotary = model.model.rotary_emb
    assert rotary.rope_type == "default", rotary.rope_type
    config = copy.deepcopy(model.config)
    config.rope_parameters = dict(config.rope_parameters, rope_type="llama3",
                                  **json.loads(os.environ["LLAMA3_ROPE"]))
    scaled = LlamaRotaryEmbedding(config)
    assert scaled.attention_scaling == 1.0, scaled.attention_scaling
    want = rotary.inv_freq.detach().cpu().double() / factors.double()
    rel = ((scaled.inv_freq.double() - want).abs() / want).max().item()
    print(f"truth_gguf: llama3 inv_freq against the GGUF's rope_freqs: max relative {rel:.3e}",
          file=sys.stderr)
    assert rel < 1e-5, rel
    with torch.no_grad():
        rotary.inv_freq.copy_(scaled.inv_freq.to(rotary.inv_freq.device))
        rotary.original_inv_freq.copy_(scaled.inv_freq.to(rotary.inv_freq.device))
    return tokenizer, model


logits_hf.load = load
sys.exit(logits_hf.main())
