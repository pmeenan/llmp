# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""INK-4b diagnosis: the full Inkling 2 Mini model of transformers PR #51050 (6173a2f6).

Loads `Inkling2LoopForConditionalGeneration` from the PR tree (`--pr-src`, never the image's own
transformers) over the checkpoint with the PR's own loader (dequantized experts, unpadded
unembedding), BF16 with the PR's `_keep_in_fp32_modules_strict` parts in F32, eager attention, and
writes a teacher-forced llmp-logits/1 dump of the prompts (tools/reference/logits.py's format; log
softmax in float64). `--hidden N` also saves every decoder-layer visit's output (48) and the final
normed stream of the first N rows (F32, OUT_hidden/visit-XX.f32, row-major [N, 2304]).

  python3 -I -B truth.py --pr-src /pr/src --ckpt /ckpt --prompts P.json --logits /llmp/logits.py --out D.jsonl
"""
import argparse
import importlib.util
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--pr-src", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--logits", required=True, help="tools/reference/logits.py (DumpWriter)")
p.add_argument("--out", required=True)
p.add_argument("--hidden", type=int, default=0)
p.add_argument("--rows", type=int, default=256)
args = p.parse_args()
sys.path.insert(0, args.pr_src)
spec = importlib.util.spec_from_file_location("logits", args.logits)
logits = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logits)

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers.models.inkling2_loop import modeling_inkling2_loop as M  # noqa: E402

assert os.path.realpath(transformers.__file__).startswith(os.path.realpath(args.pr_src)), transformers.__file__
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = M.Inkling2LoopForConditionalGeneration.from_pretrained(
    args.ckpt, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager",
    experts_implementation="eager").eval()
print("loaded", type(model).__name__, torch.cuda.memory_allocated() / 2**30, "GiB", flush=True)

prompts, prompts_sha = logits.load_prompts(args.prompts)
writer = logits.DumpWriter(
    args.out, engine="transformers-pr51050", engine_pin=f"transformers PR #51050 @ 6173a2f6 "
    f"({transformers.__version__}), torch=={torch.__version__}",
    checkpoint="thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7", image=None,
    top_k=20, prompts_sha256=prompts_sha,
    settings={"dtype": "bfloat16 (keep_in_fp32_modules_strict in float32)", "attn": "eager",
              "experts": "eager", "tf32": False, "log_softmax": "float64"},
    drivers=[__file__])
try:
    with torch.no_grad():
        for d, doc in enumerate(prompts["documents"]):
            ids = torch.tensor([doc["ids"]], dtype=torch.long, device="cuda")
            out = model(input_ids=ids, use_cache=False, output_hidden_states=bool(args.hidden))
            if args.hidden:
                hd = args.out + "_hidden"
                os.makedirs(hd, exist_ok=True)
                hs = out.hidden_states
                for i, h in enumerate(hs):
                    h[0, :args.hidden].float().contiguous().cpu().numpy().tofile(os.path.join(hd, f"visit-{i:02d}.f32"))
                json.dump({"count": len(hs), "rows": args.hidden, "width": int(hs[0].shape[-1]),
                           "note": "hidden_states as the PR's capture_outputs records them"},
                          open(os.path.join(hd, "manifest.json"), "w"))
            lg = out.logits[0]
            n = ids.shape[1]
            for start in range(0, n - 1, args.rows):
                end = min(n - 1, start + args.rows)
                lp = torch.log_softmax(lg[start:end].double(), dim=-1)
                targets = ids[0, start + 1:end + 1]
                target_lp = lp.gather(1, targets[:, None])[:, 0].tolist()
                values, indices = lp.topk(20, dim=-1)
                values, indices = values.tolist(), indices.tolist()
                for j in range(end - start):
                    writer.row(d, start + j + 1, int(targets[j]), target_lp[j], list(zip(indices[j], values[j])))
            del out, lg
finally:
    writer.close()
print("peak", torch.cuda.max_memory_allocated() / 2**30, "GiB")
