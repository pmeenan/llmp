# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""INK-3 single-op golden dumps for Inkling 2 Mini from the independent reference.

The reference is transformers PR #51050 at 6173a2f679ff4ed393afc499aefc569da7e68bc1
(`inkling2_loop`, generated `modeling_inkling2_loop.py`), imported from `--pr-src`
(the PR tree's `src/`), never the image's own transformers. Each op is the PR's own
module class built from the checkpoint's config, loaded with the real checkpoint
tensors (every parameter mapped and shape-checked), run with cache=None over the whole
sequence from position 0, in FP32 (truth; TF32 off) and again in BF16 (module and
inputs cast as `from_pretrained(dtype=bfloat16)` would, keeping the PR's
`_keep_in_fp32_modules_strict` modules in FP32) to measure the reference's own
precision spread.

Output: OUT/<case>/manifest.json plus raw little-endian `<name>.f32` / `<name>.i32`
files in PyTorch row-major order; OUT/weights/<checkpoint name>.f32 with
OUT/weights/manifest.json; OUT/summary.json (provenance and BF16-vs-FP32 distances).

Run inside the reference image (docs/experiments/m35-ink3/run.sh), e.g.
  python3 -I -B golden.py --pr-src /pr/src --ckpt /ckpt --prompts /prompts.json --out /out
"""

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time

PR_COMMIT = "6173a2f679ff4ed393afc499aefc569da7e68bc1"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pr-src", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", default="attn0,attn5,attn5far,sconv0,moe0,embed,head")
    p.add_argument("--chunk", type=int, default=512, help="query rows per chunk in the long case")
    return p.parse_args()


ARGS = parse_args()
sys.path.insert(0, ARGS.pr_src)
# The PR's short convolution prefers an installed `causal_conv1d` package over its torch
# path (integrations/hub_kernels.py use_kernel_func_from_hub_with_fallback); record which.
CAUSAL_CONV1D_INSTALLED = importlib.util.find_spec("causal_conv1d") is not None

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from safetensors import safe_open  # noqa: E402

import transformers  # noqa: E402
from transformers import AutoConfig  # noqa: E402
from transformers.core_model_loading import (  # noqa: E402
    Inkling2LoopDequantizeExperts,
    Inkling2UnpadVocab,
    Interleave,
)
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask  # noqa: E402
from transformers.models.inkling2_loop import modeling_inkling2_loop as M  # noqa: E402

assert os.path.realpath(transformers.__file__).startswith(os.path.realpath(ARGS.pr_src)), transformers.__file__
for name in ("Inkling2LoopLogScale", "Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention",
             "Inkling2LoopShortConvolution", "Inkling2LoopSparseMoeBlock", "Inkling2LoopNormedEmbedding"):
    assert hasattr(M, name), name

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
DEV = torch.device("cuda")
OUT = ARGS.out
WEIGHTS = os.path.join(OUT, "weights")
os.makedirs(WEIGHTS, exist_ok=True)

CKPT_FILE = os.path.join(ARGS.ckpt, "model-00001-of-00001.safetensors")
CK = safe_open(CKPT_FILE, framework="pt", device="cpu")

CFG = AutoConfig.from_pretrained(ARGS.ckpt)
TC = CFG.text_config
TC._attn_implementation = "eager"
TC._experts_implementation = "eager"
assert TC.layer_types[0] == "hybrid_sliding" and TC.layer_types[5] == "hybrid", TC.layer_types
KEEP_FP32 = list(M.Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict)

SUMMARY = {
    "reference": f"transformers PR #51050 @ {PR_COMMIT} (models/inkling2_loop/modeling_inkling2_loop.py)",
    "transformers_file": transformers.__file__,
    "transformers_version": transformers.__version__,
    "torch": torch.__version__,
    "device": torch.cuda.get_device_name(0),
    "tf32": False,
    "causal_conv1d_package_installed": CAUSAL_CONV1D_INSTALLED,
    "causal_conv1d_fn_impl": f"{M.causal_conv1d_fn.__module__}.{getattr(M.causal_conv1d_fn, '__qualname__', '?')}",
    "checkpoint": "thinkingmachines/Inkling-2-Mini@ed40e7da",
    "keep_in_fp32_modules_strict": KEEP_FP32,
    "cases": {},
}
print(json.dumps({k: v for k, v in SUMMARY.items() if k != "cases"}, indent=1), flush=True)
if os.path.exists(os.path.join(OUT, "summary.json")):  # keep cases of earlier runs with other --cases
    SUMMARY["cases"] = json.load(open(os.path.join(OUT, "summary.json"))).get("cases", {})

with open(ARGS.prompts) as f:
    PROMPTS = json.load(f)
IDS = PROMPTS["documents"][0]["ids"]
SUMMARY["prompts"] = {"id": PROMPTS["documents"][0]["id"], "tokens": len(IDS), "source": PROMPTS.get("source")}

# ---------------------------------------------------------------------------- I/O

WEIGHT_MANIFEST_PATH = os.path.join(WEIGHTS, "manifest.json")
WEIGHT_MANIFEST = json.load(open(WEIGHT_MANIFEST_PATH)) if os.path.exists(WEIGHT_MANIFEST_PATH) else {}


def write_raw(path, t):
    t = t.detach().contiguous().cpu()
    with open(path, "wb") as f:
        f.write(t.numpy().tobytes())


def ck(name):
    return CK.get_tensor(name)


def dump_weight(name, t, note=None):
    """F32 copy of a weight a case reads, under its checkpoint name (BF16 -> F32 is exact)."""
    if name not in WEIGHT_MANIFEST:
        write_raw(os.path.join(WEIGHTS, name + ".f32"), t.float())
        entry = {"shape": list(t.shape), "file": name + ".f32", "source_dtype": str(t.dtype).replace("torch.", "")}
        if note:
            entry["note"] = note
        WEIGHT_MANIFEST[name] = entry
        with open(WEIGHT_MANIFEST_PATH, "w") as f:
            json.dump(WEIGHT_MANIFEST, f, indent=1)


class Case:
    def __init__(self, name, layer, rows, past, notes):
        self.name, self.dir = name, os.path.join(OUT, name)
        os.makedirs(self.dir, exist_ok=True)
        self.manifest = {"case": name, "layer": layer, "past": past, "rows": rows, "positions_first": 0,
                         "dtype_truth": "float32", "tensors": {}, "notes": notes, "bf16_vs_f32": {}}

    def put(self, name, t):
        if t.dtype in (torch.int32, torch.int64):
            t, ext, dt = t.to(torch.int32), "i32", "int32"
        else:
            t, ext, dt = t.float(), "f32", "float32"
        write_raw(os.path.join(self.dir, f"{name}.{ext}"), t)
        self.manifest["tensors"][name] = {"shape": list(t.shape), "file": f"{name}.{ext}", "dtype": dt}
        return t

    def pair(self, name, a, b):
        """Writes `name` (FP32 truth) and `name_bf16`, and records their distance."""
        a = self.put(name, a)
        b = self.put(name + "_bf16", b)
        self.manifest["bf16_vs_f32"][name] = distance(a, b)

    def close(self):
        with open(os.path.join(self.dir, "manifest.json"), "w") as f:
            json.dump(self.manifest, f, indent=1)
        SUMMARY["cases"][self.name] = {"bf16_vs_f32": self.manifest["bf16_vs_f32"],
                                       "checks": self.manifest.get("checks", {})}
        print(f"== {self.name}: " + json.dumps(self.manifest["bf16_vs_f32"]), flush=True)


def distance(a, b):
    a, b = a.double().to(DEV), b.double().to(DEV)
    d = a - b
    maxa = a.abs().max().item()
    rmsa = a.square().mean().sqrt().item()
    return {"max_abs": d.abs().max().item(), "max_abs_over_max": d.abs().max().item() / maxa if maxa else None,
            "rms_rel": d.square().mean().sqrt().item() / rmsa if rmsa else None, "max_abs_ref": maxa}


# ---------------------------------------------------------------------------- module loading


def load(module, mapping):
    """Loads every parameter and buffer of `module` from the checkpoint (F32), shape-checked."""
    names = [n for n, _ in module.named_parameters()] + [n for n, _ in module.named_buffers()]
    missing = [n for n in names if n not in mapping]
    extra = [n for n in mapping if n not in names]
    assert not missing and not extra, f"{type(module).__name__}: missing {missing} extra {extra}"
    state = {}
    for pname, src in mapping.items():
        t = src if torch.is_tensor(src) else ck(src)
        state[pname] = t.float()
    cur = dict(module.named_parameters()) | dict(module.named_buffers())
    for pname, t in state.items():
        assert tuple(cur[pname].shape) == tuple(t.shape), (pname, cur[pname].shape, t.shape)
        with torch.no_grad():
            cur[pname].data = t.to(DEV)
    print(f"-- {type(module).__name__}:", flush=True)
    for pname, src in mapping.items():
        print(f"   {pname:48s} <- {src if isinstance(src, str) else 'derived ' + str(tuple(src.shape))}"
              f" {tuple(state[pname].shape)}", flush=True)
    return module.to(DEV).eval()


def keep_fp32(full_name):
    return any(pattern in full_name for pattern in KEEP_FP32)


def to_bf16(module, prefix):
    """BF16 copy, with the PR's `_keep_in_fp32_modules_strict` parameters left in FP32. `prefix` is
    the module's path in Inkling2LoopForConditionalGeneration (the patterns match full names)."""
    out = copy.deepcopy(module).to(torch.bfloat16)
    src = dict(module.named_parameters()) | dict(module.named_buffers())
    kept = []
    for pname, t in list(out.named_parameters()) + list(out.named_buffers()):
        if keep_fp32(f"{prefix}.{pname}"):
            t.data = src[pname].data.float().clone()
            kept.append(pname)
    print(f"   bf16 copy of {prefix}: FP32 kept {kept}", flush=True)
    return out, kept


def rmsnorm(weight_name):
    norm = M.Inkling2LoopRMSNorm(TC.hidden_size, eps=TC.rms_norm_eps)
    return load(norm, {"weight": weight_name})


def attention_mapping(layer, full):
    p = f"model.llm.layers.{layer}.attn."
    m = {
        "q_proj.linear.weight": p + "wq_du.weight",
        "q_proj.norm.scale": p + "q_l2_clip.scale",
        "k_proj.linear.weight": p + "wk_dv.weight",
        "v_proj.linear.weight": p + "wv_dv.weight",
        "o_proj.gate_proj.weight": p + "gate_attn.weight",
        "o_proj.linear.weight": p + "wo_ud.weight",
        "sink_proj.weight": p + "attn_sink_proj.weight",
        "relative_position_bias.linear.weight": p + "wr_du.weight",
        "relative_position_bias.norm.scale": p + "rel_l2_clip.scale",
        "relative_position_bias.proj": p + "rel_logits_proj.proj",
    }
    if full:
        for kv in ("k", "v"):
            m[f"{kv}_proj.sconv.static_weight"] = p + f"{kv}_sconv.static_w"
            m[f"{kv}_proj.sconv.weight_proj.weight"] = p + f"{kv}_sconv.weight_proj"
    else:
        for kv in ("k", "v"):
            m[f"{kv}_proj.sconv.conv1d.weight"] = p + f"{kv}_sconv.weight"
    return m


_EMBED = {}


def embedding():
    if "m" not in _EMBED:
        emb = M.Inkling2LoopNormedEmbedding(TC.vocab_size, TC.hidden_size, TC.pad_token_id, TC.rms_norm_eps)
        _EMBED["m"] = load(emb, {"weight": "model.llm.embed.weight", "embed_norm.weight": "model.llm.embed_norm.weight"})
    return _EMBED["m"]


@torch.no_grad()
def embed_stream(rows):
    ids = torch.tensor(IDS[:rows], dtype=torch.long, device=DEV)[None]
    return ids[0], embedding()(ids)[0]


# ---------------------------------------------------------------------------- attention


class Capture:
    """Forward hooks on the attention's submodules (outputs, concatenated over chunked calls)."""

    def __init__(self, attn, full):
        self.data, self.handles = {}, []
        targets = {"q": attn.q_proj, "k_lin": attn.k_proj.linear, "v_lin": attn.v_proj.linear,
                   "k": attn.k_proj, "v": attn.v_proj, "rel_states": attn.relative_position_bias.norm,
                   "sinks": attn.sink_proj, "gate_logit": attn.o_proj.gate_proj}
        if full:
            targets["dyn_k"] = attn.k_proj.sconv.weight_proj
            targets["dyn_v"] = attn.v_proj.sconv.weight_proj
        for key, mod in targets.items():
            self.handles.append(mod.register_forward_hook(self._hook(key)))
        self.handles.append(attn.o_proj.register_forward_pre_hook(self._pre))

    def _hook(self, key):
        def fn(_mod, _inp, out):
            self.data.setdefault(key, []).append(out.detach())
        return fn

    def _pre(self, _mod, args):
        self.data.setdefault("attn_pre_gate", []).append(args[0].detach())

    def get(self):
        out = {}
        for key, parts in self.data.items():
            # q/k/v come out [1, heads, T, d]: rows are dim 2; the rest are [1, T, ...]
            dim = 2 if key in ("q", "k", "v") else 1
            t = torch.cat(parts, dim=dim)[0]
            if key in ("q", "k", "v"):
                t = t.transpose(0, 1)  # [T, heads, d]
            out[key] = t
        out["gate"] = torch.sigmoid(out.pop("gate_logit").float())
        return out

    def remove(self):
        for h in self.handles:
            h.remove()


def masks(x, full):
    pos = torch.arange(x.shape[1], device=DEV)[None]
    kw = {"config": TC, "inputs_embeds": x, "attention_mask": None, "cache": None, "position_ids": pos}
    mask = create_causal_mask(**kw) if full else create_sliding_window_causal_mask(**kw)
    assert torch.is_tensor(mask) and mask.dim() == 4, type(mask)
    rd = M.get_relative_distance(x, None, is_sliding=not full)
    return pos, mask, rd


@torch.no_grad()
def attn_forward(attn, full, xq, xk, xv, chunk=None):
    """The PR's attention forward (cache=None). With `chunk`, the same body with the query rows
    of the bias, sinks and eager attention split into chunks (rows are independent)."""
    pos, mask, rd = masks(xq, full)
    if chunk is None:
        if full:
            out, _ = attn(hidden_states=xq, key_hidden_states=xk, value_hidden_states=xv, attention_mask=mask,
                          relative_distance=rd, position_ids=pos)
        else:
            out, _ = attn(hidden_states=xq, attention_mask=mask, relative_distance=rd, position_ids=pos)
        return out
    # Replica of Inkling2Loop{Sliding,Full}Attention.forward (modeling_inkling2_loop.py) for cache=None.
    q = attn.q_proj(xq, pos)
    k = attn.k_proj(xk)
    v = attn.v_proj(xv)
    parts = []
    T = xq.shape[1]
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        bias = attn.relative_position_bias(xq[:, a:b], rd[a:b], pos[:, a:b])
        sinks = attn.sink_proj(xq[:, a:b]).transpose(1, 2).unsqueeze(-1)
        o, _ = M.eager_attention_forward(attn, q[:, :, a:b], k, v, mask[:, :, a:b], dropout=0.0,
                                         scaling=attn.scaling, sliding_window=attn.sliding_window,
                                         position_bias=bias, sinks=sinks)
        parts.append(o)
    o = torch.cat(parts, dim=1)
    o = o.reshape(*xq.shape[:-1], -1).contiguous()
    return attn.o_proj(o, xq)


def run_attention(name, layer, T, P, far):
    full = TC.layer_types[layer] == "hybrid"
    notes = [
        f"Layer {layer} ({'full: dynamic K/V short conv, log scaling' if full else 'sliding window 1024'}) "
        f"attention alone, cache=None, prefill of {T} rows from position 0; prior state is rows 0..{P - 1}, "
        f"the step is rows {P}..{T - 1}.",
        "Input stream h_in = embed + embed_norm of the first T token ids of prompts-depth.json (Inkling2LoopNormedEmbedding); "
        "the layer's true input would need the whole model before it (block attention residuals), so this is a "
        "realistic stream, not layer {}'s real input.".format(layer),
        "out = attention output after the gated o_proj (Inkling2LoopGatedOutputProjection), before post_attention_convolution.",
        "k/k_cache: K after its short conv and L2 clip (as attention reads it); v/v_cache: V after its short conv and "
        "unweighted RMS norm; k_hist/v_hist: k/v linear outputs (the short conv's input history) of rows P-3..P-1.",
        "q: after scale, L2 clip" + (" and log scaling" if full else "") + "; rel_states after its scale, L2 clip"
        + (" and log scaling" if full else "") + "; sinks = sink_proj logits; gate = sigmoid(gate_proj(x)) in F32; "
        "attn_pre_gate = attention output before the gate.",
        "BF16 run: the F32 normed input(s) cast to BF16 into a BF16 copy of the module (the PR keeps "
        "`sconv.conv1d` in F32); x_norm_bf16 is the BF16 norm of h_in cast to BF16.",
    ]
    if full:
        notes.append("Full layer: q, k, v inputs are the same h_in normed by q_input_norm, k_input_norm, v_input_norm "
                     "(x_norm_q/x_norm_k/x_norm_v; x_norm = x_norm_q, the attention's hidden_states). dyn_k/dyn_v are the "
                     "weight_proj outputs (dynamic conv taps per row, from x_norm_k / x_norm_v).")
    if far:
        notes.append(f"Long case: query rows chunked by {ARGS.chunk} through a replica of the attention forward "
                     "(same ops in the same order; checked against the module forward in attn5). Only the step rows' "
                     "outputs and the state at P are dumped (plus all of h_in).")
    case = Case(name, layer, T, P, notes)
    ids, h = embed_stream(T)
    case.put("ids", ids)
    pre = f"model.llm.layers.{layer}."
    if full:
        norms = {kv: rmsnorm(pre + f"{kv}_input_norm.weight") for kv in "qkv"}
        for kv in "qkv":
            dump_weight(pre + f"{kv}_input_norm.weight", ck(pre + f"{kv}_input_norm.weight"))
    else:
        norms = {"q": rmsnorm(pre + "attn_norm.weight")}
        dump_weight(pre + "attn_norm.weight", ck(pre + "attn_norm.weight"))
    with torch.no_grad():
        xs = {kv: norms[kv](h[None]) for kv in norms}
        xs_bf16 = {kv: copy.deepcopy(norms[kv]).to(torch.bfloat16)(h[None].to(torch.bfloat16)) for kv in norms}
    xq = xs["q"]
    xk, xv = (xs["k"], xs["v"]) if full else (xq, xq)

    cls = M.Inkling2LoopFullAttention if full else M.Inkling2LoopSlidingAttention
    mapping = attention_mapping(layer, full)
    attn = load(cls(TC, layer), mapping)
    for src in mapping.values():
        dump_weight(src, ck(src))
    prefix = f"model.language_model.layers.{layer}.self_attn"
    attn_b, kept = to_bf16(attn, prefix)

    cap = Capture(attn, full)
    out = attn_forward(attn, full, xq, xk, xv, chunk=ARGS.chunk if far else None)[0]
    st = cap.get()
    cap.remove()
    capb = Capture(attn_b, full)
    bf = lambda t: t.to(torch.bfloat16)  # noqa: E731
    out_b = attn_forward(attn_b, full, bf(xq), bf(xk), bf(xv), chunk=ARGS.chunk if far else None)[0]
    stb = capb.get()
    capb.remove()
    case.manifest["bf16_fp32_kept"] = kept

    if not far:
        # The chunked replica used by the long case, against the module's own forward.
        rep = attn_forward(attn, full, xq, xk, xv, chunk=256)[0]
        case.manifest.setdefault("checks", {})["chunked_replica_vs_module_forward"] = distance(out, rep)

    case.put("h_in", h)
    if far:
        case.put("h_in_tail", h[P:])
        case.put("h_in_hist", h[P - 3:P])
        case.pair("out_tail", out[P:], out_b[P:])
        for kv in xs:
            nm = "x_norm" if not full else f"x_norm_{kv}"
            case.pair(nm + "_tail", xs[kv][0, P:], xs_bf16[kv][0, P:])
        case.pair("q_tail", st["q"][P:], stb["q"][P:])
        case.pair("rel_states_tail", st["rel_states"][P:], stb["rel_states"][P:])
        case.pair("sinks_tail", st["sinks"][P:], stb["sinks"][P:])
        case.pair("gate_tail", st["gate"][P:], stb["gate"][P:])
        case.pair("attn_pre_gate_tail", st["attn_pre_gate"][P:], stb["attn_pre_gate"][P:])
        case.pair("k_tail", st["k"][P:], stb["k"][P:])
        case.pair("v_tail", st["v"][P:], stb["v"][P:])
        if full:
            case.pair("dyn_k", st["dyn_k"], stb["dyn_k"])
            case.pair("dyn_v", st["dyn_v"], stb["dyn_v"])
    else:
        if full:
            for kv in "qkv":
                case.pair(f"x_norm_{kv}", xs[kv][0], xs_bf16[kv][0])
            case.put("x_norm", xs["q"][0])
        else:
            case.pair("x_norm", xs["q"][0], xs_bf16["q"][0])
        case.pair("out", out, out_b)
        for key in ("q", "k_lin", "v_lin", "k", "v", "rel_states", "sinks", "gate", "attn_pre_gate"):
            case.pair(key, st[key], stb[key])
        if full:
            case.pair("dyn_k", st["dyn_k"], stb["dyn_k"])
            case.pair("dyn_v", st["dyn_v"], stb["dyn_v"])
    case.pair("k_cache", st["k"][:P], stb["k"][:P])
    case.pair("v_cache", st["v"][:P], stb["v"][:P])
    case.pair("k_hist", st["k_lin"][P - 3:P], stb["k_lin"][P - 3:P])
    case.pair("v_hist", st["v_lin"][P - 3:P], stb["v_lin"][P - 3:P])
    case.close()
    result = {"h_in": h, "x_norm": xq[0], "out": out}
    del attn, attn_b, st, stb
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------- other ops

_RESULTS = {}


def attn0_results():
    if "attn0" not in _RESULTS:
        d = os.path.join(OUT, "attn0")
        man = json.load(open(os.path.join(d, "manifest.json")))
        get = lambda n: torch.frombuffer(bytearray(open(os.path.join(d, n + ".f32"), "rb").read()),  # noqa: E731
                                         dtype=torch.float32).reshape(man["tensors"][n]["shape"]).to(DEV)
        _RESULTS["attn0"] = {"h_in": get("h_in"), "x_norm": get("x_norm"), "out": get("out")}
    return _RESULTS["attn0"]


@torch.no_grad()
def run_sconv0():
    r = attn0_results()
    case = Case("sconv0", 0, 64, 60, [
        "Layer 0 post_attention_convolution (attn_sconv; Inkling2LoopShortConvolution over 2304 channels, conv_idx 2), "
        "cache=None, on x = attn0's F32 `out` rows 0..63; hist = x rows 57..59 (the conv's input history at P=60).",
        "y = (causal depthwise conv(x) + x) / sqrt(kernel + 1), the PR's output scale.",
        "BF16 run: x cast to BF16; the PR keeps post_attention_convolution in F32 (_keep_in_fp32_modules_strict), "
        "so the weights stay F32 and only the input/output are BF16.",
    ])
    conv = M.Inkling2LoopShortConvolution(TC.hidden_size, TC.conv_kernel_size, layer_idx=0, conv_idx=2)
    conv = load(conv, {"conv1d.weight": "model.llm.layers.0.attn_sconv.weight"})
    dump_weight("model.llm.layers.0.attn_sconv.weight", ck("model.llm.layers.0.attn_sconv.weight"))
    conv_b, kept = to_bf16(conv, "model.language_model.layers.0.post_attention_convolution")
    case.manifest["bf16_fp32_kept"] = kept
    x = r["out"][:64]
    y = conv(x[None])[0]
    y_b = conv_b(x[None].to(torch.bfloat16))[0]
    case.put("x", x)
    case.put("hist", x[57:60])
    case.pair("y", y, y_b)
    case.close()


def dequant_vllm_style(w, s, amax, denom, e):
    """Independent NVFP4 decode of expert `e` as vLLM's Inkling 2 code forms it: E2M1 codes, even
    element in the low nibble (ops/nvfp4.py _e2m1_pair), times the F8E4M3 block scale per 16 values,
    times the per-expert global scale amax / outer_scale_denominator (nvidia/moe.py process_weights_after_loading)."""
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=DEV)
    b = w[e].to(DEV).to(torch.int32)
    lo, hi = b & 0xF, (b >> 4) & 0xF
    dec = lambda c: torch.where(c >= 8, -table[c & 7], table[c & 7])  # noqa: E731
    vals = torch.stack([dec(lo), dec(hi)], dim=-1).reshape(b.shape[0], -1)  # [rows, 2*bytes]
    scale = s[e].to(DEV).float().repeat_interleave(16, dim=-1)
    return vals * scale * (amax[e].float().to(DEV) / denom.float().to(DEV)[0])


@torch.no_grad()
def run_moe0():
    r = attn0_results()
    pre = "model.llm.layers.0."
    case = Case("moe0", 0, 64, 0, [
        "Layer 0 MLP block alone (Inkling2LoopSparseMoeBlock: Inkling2LoopTopKRouter + Inkling2LoopExperts with the "
        "softcapped SwiGLU), cache=None, 64 rows.",
        "h = attn0's F32 h_in rows 0..63 + attn0's F32 out rows 0..63 (a realistic stream; the real layer 0 MLP input "
        "is the block attention residual over [h_in, post_attention_convolution(out)], since layer 0 is a block boundary); "
        "x = mlp_norm(h) (post_attention_layernorm); y = MoE output before post_mlp_convolution.",
        "router_logits = F32 gate logits; selected ids/weights sorted by expert id per row (the PR's topk is "
        "sorted=False, so its order is arbitrary); weights are normalized sigmoid scores times route_scale 8. "
        "Selection uses sigmoid(logits) + gate.bias (e_score_correction_bias); weights use the scores without the bias.",
        "Experts: the checkpoint's ModelOpt NVFP4 experts dequantized by the PR's own loader op "
        "(core_model_loading.Inkling2LoopDequantizeExperts, then Interleave(dim=1) for w13), in F32 for the truth run. "
        "weights/...gate_up_proj.f32 is [128, 2304 (gate rows 0..1151 then up rows 1152..2303), 2304]; the checkpoint "
        "w13 rows are interleaved (gate0, up0, gate1, up1, ...). weights/...down_proj.f32 is [128, 2304, 1152].",
        "BF16 run: x cast to BF16; experts BF16 (the PR's dequant op casts to the param dtype); the router weight and "
        "e_score_correction_bias stay F32 (_keep_in_fp32_modules_strict: mlp.gate.weight, e_score_correction_bias).",
    ])
    norm = rmsnorm(pre + "mlp_norm.weight")
    dump_weight(pre + "mlp_norm.weight", ck(pre + "mlp_norm.weight"))
    moe = M.Inkling2LoopSparseMoeBlock(TC).to(DEV)
    deq = Inkling2LoopDequantizeExperts()
    pats = {}
    raw = {}
    for proj, target in (("w13", "experts.gate_up_proj"), ("w2", "experts.down_proj")):
        names = [pre + f"mlp.experts.{proj}_weight", pre + f"mlp.experts.{proj}_weight_scale",
                 pre + f"mlp.experts.{proj}_weight_amax", pre + f"mlp.experts.{proj}_weight_outer_scale_denominator"]
        src_patterns = [rf"mlp\.experts\.{proj}_weight", rf"mlp\.experts\.{proj}_weight_scale",
                        rf"mlp\.experts\.{proj}_weight_amax", rf"mlp\.experts\.{proj}_weight_outer_scale_denominator"]
        tensors = [ck(n) for n in names]
        raw[proj] = tensors
        assert dict(moe.named_parameters())[target].dtype == torch.float32
        out = deq.convert({p: t.to(DEV) for p, t in zip(src_patterns, tensors)}, src_patterns,
                          [f"mlp.{target}"], model=moe, full_layer_name=target)
        t = next(iter(out.values()))
        assert t.dtype == torch.float32
        if proj == "w13":
            pre_interleave = t
            t = next(iter(Interleave(dim=1).convert({"x": t}, None, [f"mlp.{target}"]).values()))
        else:
            pre_interleave = t
        # Cross-check two experts against the independent vLLM-style decode.
        chk = {}
        for e in (0, 77):
            ref = dequant_vllm_style(*tensors, e)
            chk[f"expert{e}_max_abs_diff"] = (ref - pre_interleave[e]).abs().max().item()
        chk["amax_expert0"] = tensors[2][0].item()
        chk["outer_scale_denominator"] = tensors[3][0].item()
        case.manifest.setdefault("checks", {})[f"{proj}_dequant_pr_vs_vllm_style"] = chk
        pats[target] = t
        del pre_interleave
    mapping = {"gate.weight": pre + "mlp.gate.weight", "gate.e_score_correction_bias": pre + "mlp.gate.bias",
               "experts.gate_up_proj": pats["experts.gate_up_proj"], "experts.down_proj": pats["experts.down_proj"]}
    moe = load(moe, mapping)
    dump_weight(pre + "mlp.gate.weight", ck(pre + "mlp.gate.weight"))
    dump_weight(pre + "mlp.gate.bias", ck(pre + "mlp.gate.bias"))
    dump_weight(pre + "mlp.experts.gate_up_proj", pats["experts.gate_up_proj"],
                note="PR-dequantized w13 (Inkling2LoopDequantizeExperts + Interleave(dim=1)): [expert, gate rows then up rows, hidden]")
    dump_weight(pre + "mlp.experts.down_proj", pats["experts.down_proj"],
                note="PR-dequantized w2 (Inkling2LoopDequantizeExperts): [expert, hidden, intermediate]")
    del pats, raw
    torch.cuda.empty_cache()
    moe_b, kept = to_bf16(moe, "model.language_model.layers.0.mlp")
    case.manifest["bf16_fp32_kept"] = kept

    h = r["h_in"][:64] + r["out"][:64]
    x = norm(h[None])
    x_b = copy.deepcopy(norm).to(torch.bfloat16)(h[None].to(torch.bfloat16))

    def run(block, inp):
        got = {}
        hk = block.gate.register_forward_hook(lambda _m, _i, o: got.update(logits=o[0], weights=o[1], ids=o[2]))
        y = block(inp)[0]
        hk.remove()
        order = got["ids"].argsort(dim=-1)
        return y, got["logits"], got["ids"].gather(-1, order), got["weights"].gather(-1, order)

    y, logits, ids, w = run(moe, x)
    y_b, logits_b, ids_b, w_b = run(moe_b, x.to(torch.bfloat16))
    case.put("h", h)
    case.pair("x", x[0], x_b[0])
    case.pair("y", y, y_b)
    case.pair("router_logits", logits, logits_b)
    case.put("selected_ids", ids)
    case.put("selected_ids_bf16", ids_b)
    case.pair("selected_weights", w, w_b)
    case.manifest.setdefault("checks", {})["bf16_selection_rows_identical"] = int((ids == ids_b).all(-1).sum().item())
    case.close()
    del moe, moe_b
    torch.cuda.empty_cache()


@torch.no_grad()
def run_embed():
    case = Case("embed", None, 64, 0, [
        "embed + embed_norm (Inkling2LoopNormedEmbedding) of the first 64 token ids of prompts-depth.json: "
        "y = embed_norm.weight * (e * rsqrt(mean(e^2) + 1e-6)) computed in F32 (Inkling2LoopRMSNorm).",
        "BF16 run: BF16 embedding table and norm weight; the norm computes in F32 and casts its output to BF16.",
    ])
    ids = torch.tensor(IDS[:64], dtype=torch.long, device=DEV)
    emb = embedding()
    y = emb(ids[None])[0]
    y_b = copy.deepcopy(emb).to(torch.bfloat16)(ids[None])[0]
    dump_weight("model.llm.embed.weight", ck("model.llm.embed.weight"))
    dump_weight("model.llm.embed_norm.weight", ck("model.llm.embed_norm.weight"))
    case.put("ids", ids)
    case.pair("y", y, y_b)
    case.close()


@torch.no_grad()
def run_head():
    r = attn0_results()
    case = Case("head", None, 4, 0, [
        "Final norm + lm_head + logit softcap 30 (Inkling2LoopForCausalLM.forward): x_pre = attn0's F32 x_norm rows 0..3; "
        "x = model.llm.norm(x_pre) (the input to the unembedding); logits = 30 * tanh(lm_head(x).float() / 30).",
        f"The PR drops the padded unembedding rows on load (core_model_loading.Inkling2UnpadVocab keeps the first "
        f"unpadded_vocab_size={TC.unpadded_vocab_size} rows; lm_head is nn.Linear(hidden, unpadded_vocab_size)), so "
        f"logits have {TC.unpadded_vocab_size} columns, not vocab_size={TC.vocab_size}. weights/model.llm.unembed.weight.f32 "
        "is the full padded checkpoint tensor.",
        "BF16 run: x cast to BF16, BF16 lm_head, logits cast to F32 before the softcap (as the PR does).",
    ])
    norm = rmsnorm("model.llm.norm.weight")
    dump_weight("model.llm.norm.weight", ck("model.llm.norm.weight"))
    full = ck("model.llm.unembed.weight")
    dump_weight("model.llm.unembed.weight", full)
    pad = full[TC.unpadded_vocab_size:].float()
    case.manifest.setdefault("checks", {})["padded_rows_max_abs"] = pad.abs().max().item() if pad.numel() else None
    w = next(iter(Inkling2UnpadVocab().convert({"x": full}, None, ["lm_head.weight"], config=CFG).values()))
    head = load(nn.Linear(TC.hidden_size, TC.unpadded_vocab_size, bias=False), {"weight": w})
    softcap = M.Inkling2LoopSoftcap(TC.final_logit_softcapping)
    x_pre = r["x_norm"][:4]
    x = norm(x_pre[None])[0]
    logits = softcap(head(x).float())
    logits_b = softcap(copy.deepcopy(head).to(torch.bfloat16)(x.to(torch.bfloat16)).float())
    case.put("x_pre", x_pre)
    case.put("x", x)
    case.pair("logits", logits, logits_b)
    case.manifest.setdefault("checks", {})["argmax_equal_rows"] = int((logits.argmax(-1) == logits_b.argmax(-1)).sum().item())
    case.close()


def main():
    t0 = time.time()
    cases = ARGS.cases.split(",")
    for c in cases:
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        if c == "attn0":
            _RESULTS["attn0"] = run_attention("attn0", 0, 1104, 1100, far=False)
        elif c == "attn5":
            run_attention("attn5", 5, 1104, 1100, far=False)
        elif c == "attn5far":
            run_attention("attn5far", 5, 9004, 9000, far=True)
        elif c == "sconv0":
            run_sconv0()
        elif c == "moe0":
            run_moe0()
        elif c == "embed":
            run_embed()
        elif c == "head":
            run_head()
        else:
            raise SystemExit(f"unknown case {c}")
        peak = torch.cuda.max_memory_allocated() / 2**30
        SUMMARY["cases"].setdefault(c, {})["seconds"] = round(time.time() - t, 1)
        SUMMARY["cases"][c]["cuda_peak_allocated_gib"] = round(peak, 2)
        print(f"   {c}: {time.time() - t:.1f} s, CUDA peak allocated {peak:.2f} GiB", flush=True)
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump(SUMMARY, f, indent=1)
    print(f"done in {time.time() - t0:.1f} s", flush=True)


main()
