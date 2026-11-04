#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""What a vLLM image registers that the M3.5 comparisons need, read offline.

Prints JSON: the vLLM, torch and CUDA versions, torch's compiled GPU
architectures, whether each needed model architecture, quantization method
and speculative method is registered, and the device's compute capability
when a GPU is visible. Registration is not proof the path runs on sm_121;
that takes a smoke inference.
"""
import json
import os
import re

import torch
import vllm

NEEDED_ARCHITECTURES = ["NemotronHForCausalLM", "Eagle3LlamaForCausalLM", "Qwen2ForCausalLM",
                        "Gemma3ForCausalLM", "Gemma4ForCausalLM", "Gemma4ForConditionalGeneration",
                        "LlamaForCausalLM"]
NEEDED_QUANT = ["modelopt_fp4", "modelopt", "awq", "awq_marlin", "gptq_marlin", "fp8",
                "compressed-tensors", "gguf"]
NEEDED_SPECULATIVE = ["eagle3", "dflash", "dflash2", "lilicorr", "mtp"]


def main():
    root = os.path.dirname(vllm.__file__)
    from vllm.model_executor.models import ModelRegistry
    archs = set(ModelRegistry.get_supported_archs())
    from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
    speculative_text = open(os.path.join(root, "config", "speculative.py")).read()
    methods = set(re.findall(r'"([a-z0-9_]+)"', speculative_text))
    drafter_archs = sorted(a for a in archs if re.search(r"(?i)dflash|eagle|lilicorr|mtp", a))
    out = {
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_arch_list": torch.cuda.get_arch_list(),
        "device_capability": (list(torch.cuda.get_device_capability())
                              if torch.cuda.is_available() else None),
        "architectures": {a: a in archs for a in NEEDED_ARCHITECTURES},
        "drafter_architectures": drafter_archs,
        "quantization": {q: q in QUANTIZATION_METHODS for q in NEEDED_QUANT},
        "speculative_methods": {m: m in methods for m in NEEDED_SPECULATIVE},
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
