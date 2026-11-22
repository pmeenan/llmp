# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""INK-4b diagnosis: which perturbation of the PR's model (transformers PR #51050 @ 6173a2f6)
reproduces the native dump? Loads the PR's full model once (BF16, as truth.py), runs the prompt
under each variant (a hypothesised mapping or decode mistake) and prints, for each, its PPL and
its mean |dNLL| to the native dump and to the unperturbed model. A variant whose distance to the
native dump is far below the baseline's names the native's deviation.

  python3 -I -B diag.py --pr-src /pr/src --ckpt /ckpt --prompts P.json --native N.jsonl [--variants a,b]
"""
import argparse
import json
import math
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--pr-src", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--native", required=True)
p.add_argument("--variants", default="")
p.add_argument("--tokens", type=int, default=1024)
p.add_argument("--f32", action="store_true", help="every parameter but the experts' tables in F32, the experts computed in F32 over their BF16 dequantization")
p.add_argument("--dump", help="also write the first variant's llmp-logits/1 dump here (with --logits)")
p.add_argument("--logits", help="tools/reference/logits.py")
args = p.parse_args()
sys.path.insert(0, args.pr_src)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers  # noqa: E402
from transformers.models.inkling2_loop import modeling_inkling2_loop as M  # noqa: E402

assert os.path.realpath(transformers.__file__).startswith(os.path.realpath(args.pr_src))
torch.backends.cuda.matmul.allow_tf32 = False
model = M.Inkling2LoopForConditionalGeneration.from_pretrained(
    args.ckpt, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager",
    experts_implementation="eager").eval()
text = next(m for m in model.modules() if isinstance(m, M.Inkling2LoopTextModel))
if args.f32:
    for mod in model.modules():
        for name, prm in list(mod.named_parameters(recurse=False)):
            if not (isinstance(mod, M.Inkling2LoopExperts) and name in ("gate_up_proj", "down_proj")):
                prm.data = prm.data.float()
        for name, buf in list(mod.named_buffers(recurse=False)):
            if buf.is_floating_point():
                setattr(mod, name, buf.float())

    def experts_f32(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        for e in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero():
            e = e[0]
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            h = self._apply_gate(F.linear(hidden_states[tok].float(), self.gate_up_proj[e].float()))
            h = F.linear(h.float(), self.down_proj[e].float()) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, h.float())
        return out.to(hidden_states.dtype)
    M.Inkling2LoopExperts.forward = experts_f32
    print("f32: parameters", sum(p.numel() for p in model.parameters() if p.dtype == torch.float32), flush=True)
ids = json.load(open(args.prompts))["documents"][0]["ids"][:args.tokens]
native = {}
for i, line in enumerate(open(args.native)):
    if i:
        r = json.loads(line)
        native[r["position"]] = r["nll"]
x = torch.tensor([ids], device="cuda")
tgt = x[0, 1:]


def nlls(dump=None):
    with torch.no_grad():
        lg = model(input_ids=x, use_cache=False).logits[0, :-1].double()
        lp = torch.log_softmax(lg, -1)
        if dump is not None:
            import importlib.util
            spec = importlib.util.spec_from_file_location("logits", args.logits)
            lm = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(lm)
            _, sha = lm.load_prompts(args.prompts)
            w = lm.DumpWriter(dump, engine="transformers-pr51050", engine_pin="transformers PR #51050 @ 6173a2f6, "
                              f"torch=={torch.__version__}", checkpoint="thinkingmachines/Inkling-2-Mini@"
                              "ed40e7da625f594fc9c4990f5f66be24873c22d7", image=None, top_k=20, prompts_sha256=sha,
                              settings={"dtype": "float32 (experts: their BF16 dequantization, F32 products)"
                                        if args.f32 else "bfloat16", "attn": "eager", "tf32": False}, drivers=[__file__])
            v, i = lp.topk(20, -1)
            t = lp.gather(1, tgt[:, None])[:, 0].tolist()
            for j, (vv, ii) in enumerate(zip(v.tolist(), i.tolist())):
                w.row(0, j + 1, int(tgt[j]), t[j], list(zip(ii, vv)))
            w.close()
        return (-lp.gather(1, tgt[:, None])[:, 0]).tolist()


def stacked_to_interleaved(t):  # [E, 2I, H] stacked gate;up -> the stored interleaved rows
    e, r, h = t.shape
    return t.view(e, 2, r // 2, h).transpose(1, 2).reshape(e, r, h)


def experts(layers):
    return [text.layers[i].mlp.experts for i in layers]


class Patch:
    """Applies a variant's change on enter, restores it on exit."""

    def __init__(self, apply):
        self.apply = apply

    def __enter__(self):
        self.undo = self.apply()

    def __exit__(self, *a):
        for u in reversed(self.undo):
            u()


def set_param(mod, name, value):
    old = getattr(mod, name).data
    getattr(mod, name).data = value
    return lambda: setattr(getattr(mod, name), "data", old)


def set_attr(obj, name, value):
    old = obj.__dict__.get(name, None)
    had = name in obj.__dict__
    setattr(obj, name, value)
    return lambda: setattr(obj, name, old) if had else delattr(obj, name)


def v_swap_gate_up(layers):
    def f():
        return [set_param(e, "gate_up_proj", torch.cat(e.gate_up_proj.data.chunk(2, dim=1)[::-1], 1))
                for e in experts(layers)]
    return f


def v_no_deinterleave(layers):
    def f():
        return [set_param(e, "gate_up_proj", stacked_to_interleaved(e.gate_up_proj.data)) for e in experts(layers)]
    return f


def v_scale_down(layers, s):
    def f():
        return [set_param(e, "down_proj", e.down_proj.data * s) for e in experts(layers)]
    return f


def v_gates(kind):
    def f():
        undo = []
        for layer in text.layers:
            for g in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                if not hasattr(layer, g):
                    continue
                gate = getattr(layer, g)
                if kind == "none":
                    undo.append(set_attr(gate, "forward", lambda h, m: h.float()))
                elif kind == "swap_fg":
                    def fwd(h, m, gate=gate):
                        h, m = h.float(), m.float()
                        d = gate.down_proj(torch.cat([gate.norm(h), gate.norm(m)], -1).to(gate.down_proj.weight.dtype)).float()
                        return (1 - torch.tanh(gate.message_gate_proj(d))) * h + torch.tanh(gate.forget_gate_proj(d)) * m
                    undo.append(set_attr(gate, "forward", fwd))
        return undo
    return f


def v_messages(order):
    def f():
        mi = text.message_input
        orig = type(mi).forward
        return [set_attr(mi, "forward", lambda bs, ph, j: orig(mi, bs, ph, j)[..., order, :])]
    return f


def v_router_nobias():
    def f():
        undo = []
        for layer in text.layers:
            g = layer.mlp.gate
            old = g.e_score_correction_bias.data
            g.e_score_correction_bias.data = torch.zeros_like(old)
            undo.append(lambda g=g, old=old: setattr(g.e_score_correction_bias, "data", old))
        return undo
    return f


def v_passes(n):
    def f():
        old = text.config.loop_num_passes
        text.config.loop_num_passes = n
        return [lambda: setattr(text.config, "loop_num_passes", old)]
    return f


def v_final_nomix():
    def f():
        return [set_attr(text.final_input, "forward", lambda bs, h: (h,))]
    return f


def v_full_mix_order(order):
    def f():
        undo = []
        for layer in text.layers:
            ai = getattr(layer, "attention_input", None)
            if ai is None or ai.query.dim() != 2:
                continue
            orig = type(ai).forward
            undo.append(set_attr(ai, "forward", lambda bs, h, ai=ai, orig=orig: tuple(orig(ai, bs, h)[i] for i in order)))
        return undo
    return f


def v_messages_on(order, full):
    def f():
        mi = text.message_input
        orig = type(mi).forward
        full_loop = {j for j, l in enumerate(text.layers[6:18]) if l.attention_type == "full_attention"}
        def fwd(bs, ph, j):
            out = orig(mi, bs, ph, j)
            return out[..., order, :] if (j in full_loop) == full else out
        return [set_attr(mi, "forward", fwd)]
    return f


VARIANTS = {
    "full_mix_q_v_k": v_full_mix_order([0, 2, 1]),
    "full_mix_k_q_v": v_full_mix_order([1, 0, 2]),
    "full_mix_v_k_q": v_full_mix_order([2, 1, 0]),
    "full_mix_k_v_q": v_full_mix_order([1, 2, 0]),
    "full_mix_v_q_k": v_full_mix_order([2, 0, 1]),
    "messages_swap_k_v_full_only": v_messages_on([0, 2, 1, 3], True),
    "messages_swap_k_v_sliding_only": v_messages_on([0, 2, 1, 3], False),
    "baseline": lambda: [],
    "swap_gate_up_20_23": v_swap_gate_up(range(20, 24)),
    "no_deinterleave_20_23": v_no_deinterleave(range(20, 24)),
    "no_deinterleave_all": v_no_deinterleave(range(24)),
    "down_x0.5_20_23": v_scale_down(range(20, 24), 0.5),
    "down_x2_20_23": v_scale_down(range(20, 24), 2.0),
    "down_x0.5_0_19": v_scale_down(range(20), 0.5),
    "no_gates": v_gates("none"),
    "gates_swap_forget_gain": v_gates("swap_fg"),
    "messages_swap_k_v": v_messages([0, 2, 1, 3]),
    "messages_swap_q_mlp": v_messages([3, 1, 2, 0]),
    "router_no_bias": v_router_nobias(),
    "passes_2": v_passes(2),
    "final_no_mix": v_final_nomix(),
}
names = [n for n in (args.variants.split(",") if args.variants else VARIANTS)]
base = None
for name in names:
    with Patch(VARIANTS[name]):
        n = nlls(args.dump if base is None and args.dump else None)
    if base is None:
        base = n
    pos = range(1, len(n) + 1)
    d_nat = sum(abs(n[k - 1] - native[k]) for k in pos) / len(n)
    d_base = sum(abs(n[k - 1] - base[k - 1]) for k in pos) / len(n)
    d0 = abs(n[0] - native[1])
    ppl = math.exp(sum(n) / len(n))
    print(json.dumps({"variant": name, "ppl": round(ppl, 5), "mean_abs_dnll_to_native": round(d_nat, 5),
                      "mean_abs_dnll_to_baseline": round(d_base, 5), "row0_to_native": round(d0, 5)}), flush=True)
