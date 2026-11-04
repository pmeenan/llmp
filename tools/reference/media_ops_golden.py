#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden values for the IR's media operations from upstream PyTorch.

Each case runs the upstream definition the IR op cites (ir/op.h,
op_traits.inc): ``torch.sin``/``torch.cos``, ``torch.nn.functional.pad``,
``conv1d`` and ``conv_transpose1d``, ``torch.nn.LSTM``, ``torch.istft`` (the
iSTFT built from primitives, ir/signal.h, Kokoro's ISTFTNet inverse), and
Hugging Face transformers' own Gemma 4 and Qwen3-VL vision rotary embeddings
(the 2-D RoPE the IR expresses with kRope). It writes the outputs that
``tests/unit/ir_media_ops_test.cc`` (reference executor) and
``tests/unit/media_ops_gpu_test.cc`` (GGML lowering) compare against.

The inputs are synthetic but exactly reproducible: every value is an integer
hash scaled by a power of two (exact in float32), so the C++ tests build
bit-identical float32 inputs from the recipe recorded beside each case. All
shapes are written in GGML's order (ne[0] innermost); a value list is the
tensor in that logical order, which is PyTorch's row-major order of the
reversed shape. The reference runs in float64 on the CPU (the HF rotary
embeddings form their angles in float32, as upstream does).

It writes ``media_ops_golden.json`` and its ``provenance.json`` (the golden
convention, golden.py; no checkpoint is read) into OUT_DIR, which is copied
into ``docs/experiments/m35-media-ops/golden/``. Run only through
``media_ops_golden.sh`` (the pinned hf reference image, no network). Usage:

  media_ops_golden.py --out-dir OUT_DIR --container IMAGE@DIGEST --command CMD
"""

import argparse
import json
import math
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))  # golden.py (python -I drops it)

import golden  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers  # noqa: E402
from transformers.models.gemma4 import modeling_gemma4  # noqa: E402
from transformers.models.qwen3_vl import modeling_qwen3_vl  # noqa: E402

HASH_MULTIPLIER = 2654435761


def hashed(count, seed, scale_log2):
    """value(i) = (((i * K + seed) mod 2^32) >> 8) - 2^23, times 2^(scale_log2 - 23)."""
    index = torch.arange(count, dtype=torch.int64)
    h = (index * HASH_MULTIPLIER + seed) & 0xFFFFFFFF
    centred = (h >> 8) - (1 << 23)
    return centred.to(torch.float64) * math.ldexp(1.0, scale_log2 - 23)


class Case:
    def __init__(self, name, op, params):
        self.doc = {"name": name, "op": op, "params": params, "inputs": {}, "outputs": {}}
        self.seed = sum(map(ord, name)) * 977  # stable across runs, unlike hash()

    def input(self, key, ggml_shape, scale_log2=0):
        """A hashed input of GGML shape `ggml_shape`, as a torch tensor of the reversed shape."""
        seed = (self.seed + 7919 * (len(self.doc["inputs"]) + 1)) & 0xFFFFFFFF
        count = math.prod(ggml_shape)
        self.doc["inputs"][key] = {"ne": list(ggml_shape), "seed": seed, "scale_log2": scale_log2}
        return hashed(count, seed, scale_log2).reshape(list(reversed(ggml_shape)))

    def ints(self, key, values):
        self.doc["inputs"][key] = {"ne": [len(values)], "ints": list(values)}

    def output(self, key, tensor, ggml_shape):
        flat = tensor.detach().to(torch.float64).contiguous().reshape(-1)
        assert flat.numel() == math.prod(ggml_shape), (key, tensor.shape, ggml_shape)
        self.doc["outputs"][key] = {"ne": list(ggml_shape), "values": [float(v) for v in flat]}


def unary_cases():
    out = []
    for fn in ("sin", "cos"):
        c = Case(f"unary_{fn}", "unary", {"fn": fn})
        x = c.input("x", [37, 3], scale_log2=4)  # values in [-16, 16)
        c.output("y", getattr(torch, fn)(x), [37, 3])
        out.append(c)
    return out


def pad_cases():
    out = []
    # (name, ggml shape, mode, value, lo[4], hi[4])
    specs = [
        ("pad_constant", [5, 3, 2], "constant", 0.5, [2, 1, 0, 0], [3, 2, 0, 0]),
        ("pad_zero_axis0", [6, 4], "constant", 0.0, [3, 0, 0, 0], [0, 0, 0, 0]),
        ("pad_reflect_axis0", [7, 3, 2], "reflect", 0.0, [3, 0, 0, 0], [2, 0, 0, 0]),
        ("pad_reflect_two_axes", [6, 4, 2, 1], "reflect", 0.0, [2, 1, 0, 0], [1, 3, 0, 0]),
    ]
    for name, ne, mode, value, lo, hi in specs:
        c = Case(name, "pad", {"mode": mode, "value": value, "lo": lo, "hi": hi})
        x = c.input("x", ne)
        pad = []
        for axis in range(len(ne)):  # F.pad lists the last torch axis (GGML's 0) first
            pad += [lo[axis], hi[axis]]
        while pad and pad[-1] == 0 and pad[-2] == 0:
            pad = pad[:-2]
        y = F.pad(x, pad, mode="constant", value=value) if mode == "constant" else F.pad(
            x, pad, mode="reflect")
        out_ne = [n + lo[a] + hi[a] for a, n in enumerate(ne)]
        c.output("y", y, out_ne)
        out.append(c)
    return out


def conv1d_cases():
    out = []
    # (name, T, IC, OC, N, K, stride, padding, dilation, groups, bias)
    specs = [
        ("conv1d_dense", 11, 4, 6, 2, 3, 2, 1, 1, 1, True),
        ("conv1d_grouped_dilated", 9, 6, 4, 1, 3, 1, 2, 2, 2, False),
        ("conv1d_depthwise", 16, 8, 8, 1, 7, 1, 3, 1, 8, True),
        ("conv1d_depthwise_multiplier", 13, 4, 8, 2, 5, 2, 0, 1, 4, True),
        ("conv1d_pointwise", 10, 12, 5, 1, 1, 1, 0, 1, 1, True),
    ]
    for name, t, ic, oc, n, k, s, p, d, g, has_bias in specs:
        c = Case(name, "conv1d", {"stride": s, "padding": p, "dilation": d, "groups": g})
        w = c.input("kernel", [k, ic // g, oc], scale_log2=-1)
        x = c.input("x", [t, ic, n])
        b = c.input("bias", [oc], scale_log2=-2) if has_bias else None
        y = F.conv1d(x, w, b, stride=s, padding=p, dilation=d, groups=g)
        c.output("y", y, list(reversed(y.shape)))
        out.append(c)
    return out


def conv_transpose1d_cases():
    out = []
    # (name, T, IC, OC, N, K, stride, padding, output_padding, dilation, groups, bias)
    specs = [
        ("conv_transpose1d_dense", 7, 4, 3, 2, 4, 2, 1, 1, 1, 1, True),
        ("conv_transpose1d_upsample", 3, 6, 4, 1, 16, 8, 0, 0, 1, 1, False),
        ("conv_transpose1d_depthwise", 5, 6, 6, 1, 3, 2, 1, 1, 1, 6, True),
        ("conv_transpose1d_grouped_dilated", 4, 4, 6, 1, 3, 3, 2, 1, 2, 2, True),
    ]
    for name, t, ic, oc, n, k, s, p, op, d, g, has_bias in specs:
        c = Case(name, "conv_transpose1d",
                 {"stride": s, "padding": p, "output_padding": op, "dilation": d, "groups": g})
        w = c.input("kernel", [k, oc // g, ic], scale_log2=-1)
        x = c.input("x", [t, ic, n])
        b = c.input("bias", [oc], scale_log2=-2) if has_bias else None
        y = F.conv_transpose1d(x, w, b, stride=s, padding=p, output_padding=op, groups=g,
                               dilation=d)
        c.output("y", y, list(reversed(y.shape)))
        out.append(c)
    return out


def lstm_cases():
    out = []
    # Bidirectional from zero state (Kokoro's text encoder and predictor).
    t, b, i, h = 7, 2, 5, 6
    c = Case("lstm_bidirectional", "lstm", {"hidden": h, "bidirectional": True})
    lstm = torch.nn.LSTM(i, h, batch_first=True, bidirectional=True).double()
    with torch.no_grad():
        for suffix in ("", "_reverse"):
            getattr(lstm, "weight_ih_l0" + suffix).copy_(
                c.input("w_ih" + suffix, [i, 4 * h], scale_log2=-1))
            getattr(lstm, "weight_hh_l0" + suffix).copy_(
                c.input("w_hh" + suffix, [h, 4 * h], scale_log2=-1))
            getattr(lstm, "bias_ih_l0" + suffix).copy_(
                c.input("b_ih" + suffix, [4 * h], scale_log2=-2))
            getattr(lstm, "bias_hh_l0" + suffix).copy_(
                c.input("b_hh" + suffix, [4 * h], scale_log2=-2))
        x = c.input("x", [i, t, b])
        y, _ = lstm(x)
    c.output("y", y, [2 * h, t, b])
    out.append(c)
    # One direction from a given state (a streamed continuation).
    c = Case("lstm_initial_state", "lstm", {"hidden": h, "bidirectional": False})
    lstm = torch.nn.LSTM(i, h, batch_first=True).double()
    with torch.no_grad():
        lstm.weight_ih_l0.copy_(c.input("w_ih", [i, 4 * h], scale_log2=-1))
        lstm.weight_hh_l0.copy_(c.input("w_hh", [h, 4 * h], scale_log2=-1))
        lstm.bias_ih_l0.copy_(c.input("b_ih", [4 * h], scale_log2=-2))
        lstm.bias_hh_l0.copy_(c.input("b_hh", [4 * h], scale_log2=-2))
        x = c.input("x", [i, t, b])
        h0 = c.input("h0", [h, b], scale_log2=-1).unsqueeze(0)
        c0 = c.input("c0", [h, b], scale_log2=0).unsqueeze(0)
        y, _ = lstm(x, (h0, c0))
    c.output("y", y, [h, t, b])
    out.append(c)
    return out


def istft_cases():
    # Kokoro's ISTFTNet inverse (istftnet.py TorchSTFT.inverse): torch.istft of
    # magnitude · exp(i · phase), n_fft 20, hop 5, a periodic Hann window, centred.
    n_fft, hop, frames = 20, 5, 9
    bins = n_fft // 2 + 1
    c = Case("istft_kokoro", "istft", {"n_fft": n_fft, "hop": hop, "window": "hann_periodic"})
    mag = c.input("magnitude", [bins, frames], scale_log2=0).T.contiguous()  # [F, T]
    phase = c.input("phase", [bins, frames], scale_log2=2).T.contiguous()
    window = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
    y = torch.istft(mag * torch.exp(phase * 1j), n_fft, hop, n_fft, window=window, center=True)
    c.output("y", y, [y.numel()])
    return [c]


def rope_cases():
    out = []
    # Gemma 4's vision tower: HF's axial rotary embedding and its
    # apply_multidimensional_rope over [B, L, heads, D] (unsqueeze_dim 2).
    d, heads, gx, gy, theta = 16, 3, 4, 3, 100.0
    c = Case("rope_gemma4_vision", "rope_gemma4_vision", {"head_dim": d, "theta": theta})
    config = types.SimpleNamespace(rope_parameters={"rope_type": "axial", "rope_theta": theta},
                                   head_dim=d)
    rotary = modeling_gemma4.Gemma4VisionRotaryEmbedding(config)
    xs = [(p % gx) * 5 for p in range(gx * gy)]
    ys = [(p // gx) * 7 for p in range(gx * gy)]
    c.ints("pos_x", xs)
    c.ints("pos_y", ys)
    x = c.input("x", [d, heads, gx * gy, 1])  # torch [1, L, heads, D]
    position_ids = torch.tensor([[xs, ys]], dtype=torch.int64).transpose(1, 2)  # [1, L, 2]
    cos, sin = rotary(x, position_ids)
    y = modeling_gemma4.apply_multidimensional_rope(x, cos, sin, position_ids)
    c.output("y", y, [d, heads, gx * gy, 1])
    out.append(c)
    # Qwen3-VL's vision tower: HF's axial rotary embedding (rows h, w) and
    # apply_rotary_pos_emb_vision over [L, heads, D].
    d, heads, theta = 16, 2, 10000.0
    c = Case("rope_qwen3_vl_vision", "rope_qwen3_vl_vision", {"head_dim": d, "theta": theta})
    config = types.SimpleNamespace(rope_parameters={"rope_type": "axial", "rope_theta": theta},
                                   head_dim=d)
    rotary = modeling_qwen3_vl.Qwen3VLVisionRotaryEmbedding(config)
    hs = [(p // 4) * 3 for p in range(12)]
    ws = [(p % 4) * 11 for p in range(12)]
    c.ints("pos_h", hs)
    c.ints("pos_w", ws)
    q = c.input("q", [d, heads, 12])  # torch [L, heads, D]
    cos, sin = rotary(q, torch.tensor([hs, ws], dtype=torch.int64).T)
    y, _ = modeling_qwen3_vl.apply_rotary_pos_emb_vision(q, q, cos, sin)
    c.output("y", y, [d, heads, 12])
    out.append(c)
    return out


OUTPUT = "media_ops_golden.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    cases = (unary_cases() + pad_cases() + conv1d_cases() + conv_transpose1d_cases() +
             lstm_cases() + istft_cases() + rope_cases())
    inputs = {
        "hash_multiplier": HASH_MULTIPLIER,
        "recipe": "value(i) = (((i * K + seed) mod 2^32) >> 8) - 2^23, "
                  "times 2^(scale_log2 - 23); each case's inputs name their seed",
    }
    out = Path(args.out_dir)
    with open(out / OUTPUT, "w", encoding="utf-8") as f:
        json.dump({"inputs": inputs, "cases": [c.doc for c in cases]}, f, indent=1)
        f.write("\n")
    golden.write_provenance(
        out,
        generator="tools/reference/media_ops_golden.py",
        command=args.command,
        image=args.container,
        source_pin=f"torch {torch.__version__} (torch.nn.functional conv1d, conv_transpose1d, "
                   f"pad; torch.nn.LSTM; torch.istft), transformers {transformers.__version__} "
                   "(modeling_gemma4 Gemma4VisionRotaryEmbedding, apply_multidimensional_rope; "
                   "modeling_qwen3_vl Qwen3VLVisionRotaryEmbedding, apply_rotary_pos_emb_vision)",
        checkpoints=[],
        outputs=[OUTPUT],
        inputs=inputs)


if __name__ == "__main__":
    main()
