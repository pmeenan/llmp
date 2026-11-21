# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image-2.1 BF16 in diffusers: what it runs a denoising step (slice IMGB's census).

Inside the image-reference container, as diffusers_batch.py. One warm call of
C prompts (image_bench.py's PROMPTS) at SIZE and STEPS, then one call under
torch.profiler (CUDA activity); prints each phase's wall time (CUDA events
around the text encoder, the transformer calls and the VAE decode) and the
CUDA kernels of the profiled call, summed per name, with their counts.

    diffusers_profile.py MODEL OUT.txt SIZE STEPS [C]
"""
import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from image_bench import PROMPTS  # noqa: E402


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    width, height = map(int, sys.argv[3].split("x"))
    steps = int(sys.argv[4])
    concurrency = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    import torch
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(str(model), torch_dtype=torch.bfloat16,
                                               local_files_only=True, use_safetensors=True)
    pipe.to("cuda")
    phases = collections.defaultdict(float)

    def timed(name, module):
        forward = module.forward

        def wrapped(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = forward(*args, **kwargs)
            end.record()
            end.synchronize()
            phases[name] += start.elapsed_time(end)
            phases[name + " calls"] += 1
            return result
        module.forward = wrapped

    timed("text_encoder", pipe.text_encoder)
    timed("transformer", pipe.transformer)
    timed("vae_decode", pipe.vae.decoder)

    def call():
        torch.cuda.synchronize()
        start = time.time()
        pipe(prompt=PROMPTS[:concurrency], width=width, height=height, output_resolution=width,
             num_inference_steps=steps, true_cfg_scale=1.0, use_kv_cache=True,
             generator=torch.Generator("cuda").manual_seed(42))
        torch.cuda.synchronize()
        return time.time() - start

    call()
    phases.clear()
    wall = call()
    lines = [f"size {sys.argv[3]} steps {steps} prompts {concurrency} wall {wall:.3f} s "
             f"torch {torch.__version__}"]
    lines += [f"{k}: {v:.1f}" + ("" if k.endswith("calls") else " ms") for k, v in sorted(phases.items())]
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        call()
    kernels = collections.defaultdict(lambda: [0, 0.0])
    for e in prof.events():
        if e.device_type.name == "CUDA":
            kernels[e.name][0] += 1
            kernels[e.name][1] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
    total = sum(v[1] for v in kernels.values())
    lines.append(f"profiled kernels total {total / 1e3:.1f} ms (inflated vs unprofiled; read shares)")
    for name, (count, us) in sorted(kernels.items(), key=lambda kv: -kv[1][1])[:50]:
        lines.append(f"{us / 1e3:10.1f} ms {100 * us / total:5.1f}% {count:7d}  {name[:140]}")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
