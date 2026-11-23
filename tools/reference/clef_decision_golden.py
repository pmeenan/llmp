#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden decisions of a Clef release from upstream PyTorch (slice P1).

Runs the archived revision's own ``joint_schema_model.py`` (encode_record,
collate_records, ClefModel, JointSchemaHead) over transformers'
``Qwen3_5ForConditionalGeneration`` on the revision's real weights, on the
Jev/SystemOne requests below (text only), and records for every request its
encoded prompt (token IDs and spans, what the native encoder must equal)
and each question's per-option logits and probabilities, under several
numerics, which are the reference's own variance:

  bf16          the release as upstream loads it (load_release_model: BF16
                backbone and head), each request alone
  bf16_batched  the same, every request in one collate_records batch
                (right padding, attention mask)
  bf16_order    the same batch in reverse order (geometry and position)
  fp32          backbone and head in float32 (BF16 weights widened
                exactly), each request alone; skipped with --no-fp32 (a
                model whose float32 copy does not fit)

Run only through ``clef_decision_golden.sh`` (the pinned llmp-hf-reference
image, GPU, no network, archive read-only). Usage:

  clef_decision_golden.py --hf-root ROOT --repo REPO@REVISION --out-dir OUT
      --image IMAGE --command CMD [--no-fp32] [--images DIR]

With ``--images DIR`` (slice P1c) it runs IMAGE_REQUESTS instead, each
record's images from DIR through the revision's own processor
(``encode_record(..., processor=...)``: its placeholders after the system
turn's STATE line, the image rows the processor's grid), and records each
case's media offset and grids beside its tokens.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import golden  # noqa: E402

OUTPUT = "clef_decision_golden.json"

LEDGER = [{"date": f"2026-10-{d:02d}", "amount": round(13.5 * d + (d % 7) * 2.25, 2),
           "merchant": ["grocer", "fuel", "pharmacy", "airline", "cafe"][d % 5],
           "flag": d % 9 == 0} for d in range(1, 31)]

REQUESTS = [
    {"model": "clef", "state": "Customer: my order #4411 arrived broken and I need a "
                               "replacement before Friday's event or I will cancel.",
     "questions": {"urgent": {"type": "noul",
                              "instructions": "Does the customer need a response today?"}}},
    {"model": "clef", "state": "The battery lasts two days and the screen is gorgeous, but "
                               "at this price I expected a charger in the box.",
     "questions": {
         "sentiment": {"type": "choice", "instructions": "Overall sentiment of the review.",
                       "criteria": {"positive": "Mostly favourable.",
                                    "negative": "Mostly unfavourable.",
                                    "mixed": "Clearly both favourable and unfavourable."}},
         "mentions_price": {"type": "noul", "instructions": "Does the review mention price?"}}},
    {"model": "clef",
     "state": {"question": "What is the boiling point of water at sea level?",
               "answer": "It boils at 100 degrees Celsius, which is 212 Fahrenheit.",
               "grader": {"strict": True, "version": 2.5}},
     "questions": {"quality": {"type": "score", "instructions": "How correct is the answer?",
                               "criteria": ["wrong", "mostly wrong", "partly right",
                                            "mostly right", "fully correct"]}}},
    {"model": "clef", "state": {"ticket": {"id": 9021, "subject": "VPN drops every hour",
                                           "body": "Since the update the VPN disconnects "
                                                   "hourly; reconnecting works.",
                                           "tier": "enterprise"}},
     "questions": {
         "category": {"type": "choice",
                      "criteria": {"network": "Connectivity, VPN, Wi-Fi or DNS.",
                                   "billing": "Invoices, payments or refunds.",
                                   "account": "Logins, passwords or permissions.",
                                   "hardware": "Physical devices and peripherals."}},
         "priority": {"type": "score", "instructions": "Operational priority.",
                      "criteria": ["low", "normal", "high"]},
         "regression": {"type": "noul",
                        "instructions": "Did the problem start after a change?",
                        "criteria": {"true": "It began after an update or change.",
                                     "false": "No change preceded it."}},
         "escalate": {"type": "noul"}}},
    {"model": "clef", "state": {"ledger": LEDGER, "owner": "household"},
     "questions": {
         "anomaly": {"type": "noul",
                     "instructions": "Is any single transaction far above the others?"},
         "top_category": {"type": "choice", "instructions": "Where is most money spent?",
                          "criteria": {"grocer": "Groceries.", "fuel": "Fuel.",
                                       "pharmacy": "Pharmacy.", "airline": "Air travel.",
                                       "cafe": "Cafes."}},
         "budget": {"type": "score", "instructions": "How disciplined is the spending?",
                    "criteria": ["poor", "fair", "good", "excellent"]}}},
    {"model": "clef", "state": "ok", "questions": {"is_greeting": {"type": "noul"}}},
]

# Slice P1c: records with images (upstream's `images`, each a file of
# docs/experiments/m35-p3b1-tower/inputs/: crops to the 32-pixel cell, which
# transformers' smart_resize, llama.cpp mtmd's fit and the native fit all
# leave unchanged, so every reference encodes the same pixels). Each
# request's "images" name files; the generators pass them as upstream's
# processor takes them (PIL images) or as Jev's data URLs (llama.cpp and
# the native route). The last request is the first one's text alone: the
# control (the image must move its answers by more than the bounds).
IMAGE_REQUESTS = [
    {"model": "clef", "images": ["shapes-a.png"],
     "state": "Three coloured shapes on a white background.",
     "questions": {
         "leftmost": {"type": "choice", "instructions": "Which shape is furthest to the left?",
                      "criteria": {"circle": "A round shape.", "square": "A shape with four "
                                   "equal sides.", "triangle": "A shape with three sides."}},
         "has_green": {"type": "noul", "instructions": "Is any of the shapes green?"}}},
    {"model": "clef", "images": ["shapes-a.png", "tall-a.png"],
     "state": {"task": "compare the two images", "source": "test card"},
     "questions": {
         "count": {"type": "score",
                   "instructions": "How many coloured shapes does the first image show?",
                   "criteria": ["none", "one", "two", "three", "four or more"]},
         "same": {"type": "noul", "instructions": "Are the two images identical?"}}},
    {"model": "clef", "images": ["photo-a.png"], "state": "A display test pattern.",
     "questions": {
         "pattern": {"type": "choice", "instructions": "What does the pattern consist of?",
                     "criteria": {"rings": "Concentric rings.", "stripes": "Parallel stripes.",
                                  "text": "Printed text.", "faces": "Human faces."}},
         "colourful": {"type": "noul", "instructions": "Does it use many colours?"}}},
    {"model": "clef", "images": ["wide-a.png"], "state": "ok",
     "questions": {"blank": {"type": "noul", "instructions": "Is the image blank?"},
                   "quality": {"type": "score", "instructions": "How sharp is the image?",
                               "criteria": ["blurry", "soft", "sharp"]}}},
    {"model": "clef", "state": "Three coloured shapes on a white background.",
     "questions": {
         "leftmost": {"type": "choice", "instructions": "Which shape is furthest to the left?",
                      "criteria": {"circle": "A round shape.", "square": "A shape with four "
                                   "equal sides.", "triangle": "A shape with three sides."}},
         "has_green": {"type": "noul", "instructions": "Is any of the shapes green?"}}},
]


def load_upstream(directory: Path):
    name = "clef_joint_schema_model_" + hashlib.sha256(str(directory).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, directory / "joint_schema_model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--no-fp32", action="store_true")
    parser.add_argument("--fp32-tower", action="store_true",
                        help="slice P1c's tower check: the bf16 modes with the visual tower in "
                             "float32 (its rows cast to the backbone's BF16 where they enter "
                             "it), the truth for the BF16 image arm (with --no-tf32)")
    parser.add_argument("--no-tf32", action="store_true",
                        help="TF32 off for every float32 product (the pinned image enables it "
                             "by default; the wrapper also clears its overrides)")
    parser.add_argument("--images", default="",
                        help="IMAGE_REQUESTS (slice P1c), their files read from this directory "
                             "and passed through the revision's own processor, in place of "
                             "REQUESTS")
    args = parser.parse_args()

    import torch
    import transformers
    from safetensors.torch import load_file

    torch.manual_seed(0)
    if args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    directory = Path(args.hf_root) / args.repo
    upstream = load_upstream(directory)
    tokenizer = transformers.AutoTokenizer.from_pretrained(directory, local_files_only=True)
    requests, processor = REQUESTS, None
    if args.images:
        from PIL import Image
        requests = IMAGE_REQUESTS
        processor = transformers.AutoProcessor.from_pretrained(directory, local_files_only=True)

        def opened(request):
            out = dict(request)
            if "images" in request:
                out["images"] = [Image.open(Path(args.images) / name).convert("RGB")
                                 for name in request["images"]]
            return out
        records = [upstream.encode_record(tokenizer, opened(r), processor=processor)
                   for r in requests]
    else:
        records = [upstream.encode_record(tokenizer, r) for r in requests]
    head_config = json.loads((directory / "joint_head_config.json").read_text())
    head_state = load_file(directory / "joint_head.safetensors")

    def build(dtype):
        cfg = json.loads((directory / "config.json").read_text())
        if cfg.get("model_type") == "qwen3_omni_moe":
            model, _ = upstream.load_release_model(
                directory, device="cuda", dtype=dtype, local_files_only=True
            )
            return model
        backbone = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            directory, dtype=dtype, device_map={"": "cuda"}, local_files_only=True)
        backbone.config.use_cache = False
        if args.fp32_tower:
            visual = backbone.model.visual.to(torch.float32)

            def narrowed(module, inputs, out):
                out.pooler_output = out.pooler_output.to(dtype)
                return out
            visual.register_forward_hook(narrowed)
        head = upstream.JointSchemaHead(**head_config)
        head.load_state_dict({k: v.to(dtype) for k, v in head_state.items()}, strict=True)
        head = head.to(device="cuda", dtype=dtype)
        return upstream.ClefModel(backbone, head).eval()

    def run(model, batch):
        with torch.inference_mode():
            logits = model(upstream.collate_records(batch, tokenizer.pad_token_id,
                                                    torch.device("cuda")))
        return [[q.float().cpu().double().tolist() for q in record] for record in logits]

    def solo(model):
        out, seconds = [], []
        for record in records:
            torch.cuda.synchronize()
            start = time.perf_counter()
            out.append(run(model, [record])[0])
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - start)
        return out, seconds

    modes, timing = {}, {}
    model = build(torch.bfloat16)
    solo(model)  # warm
    modes["bf16"], timing["bf16_solo_seconds"] = solo(model)
    modes["bf16_batched"] = run(model, records)
    modes["bf16_order"] = list(reversed(run(model, list(reversed(records)))))
    del model
    torch.cuda.empty_cache()
    if not args.no_fp32:
        model = build(torch.float32)
        modes["fp32"], timing["fp32_solo_seconds"] = solo(model)
        del model

    def probs(logits):
        return torch.softmax(torch.tensor(logits, dtype=torch.float64), dim=0).tolist()

    truth = "fp32" if "fp32" in modes else "bf16"
    variance = {}
    for mode in modes:
        if mode == truth:
            continue
        worst = 0.0
        for r, record in enumerate(records):
            for q in range(len(record.questions)):
                a, b = probs(modes[mode][r][q]), probs(modes[truth][r][q])
                worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
        variance[f"{mode}_vs_{truth}"] = worst
    worst = 0.0
    for r, record in enumerate(records):
        for q in range(len(record.questions)):
            for other in ("bf16_batched", "bf16_order"):
                a, b = probs(modes[other][r][q]), probs(modes["bf16"][r][q])
                worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
    variance["bf16_batched_or_order_vs_bf16"] = worst

    cases = []
    for r, (request, record) in enumerate(zip(requests, records)):
        questions = []
        for q, question in enumerate(record.questions):
            entry = {"question_id": question.question_id, "type": question.question_type,
                     "question_span": list(question.question_span),
                     "option_spans": [list(s) for s in question.option_spans],
                     "option_ids": list(question.option_ids)}
            for mode in modes:
                entry[f"logits_{mode}"] = modes[mode][r][q]
                entry[f"probabilities_{mode}"] = probs(modes[mode][r][q])
            questions.append(entry)
        case = {"request": request, "input_ids": list(record.input_ids),
                "questions": questions}
        if record.media:
            # Where the media's tokens start and each image's grid (t, h, w
            # in patches): what the native record and fit must equal.
            case["media_offset"] = record.media["token_offset"]
            case["image_grid_thw"] = record.media["image_grid_thw"].tolist()
        cases.append(case)
    out_dir = Path(args.out_dir)
    output = {"generator": "tools/reference/clef_decision_golden.py", "repo": args.repo,
              "tower": "float32" if args.fp32_tower else "as the backbone",
              "tf32": "off" if args.no_tf32 else "the image's default (on)",
              "truth": truth, "variance": variance, "timing": timing,
              "transformers": transformers.__version__, "torch": torch.__version__,
              "cases": cases}
    (out_dir / OUTPUT).write_text(json.dumps(output, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"variance": variance, "timing": timing}, indent=1, sort_keys=True))
    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "joint_head.safetensors",
             "joint_head_config.json", "joint_schema_model.py"]
    if args.images:
        files.append("processor_config.json")
    golden.write_provenance(
        out_dir, generator="tools/reference/clef_decision_golden.py", command=args.command,
        image=args.image,
        source_pin=f"upstream joint_schema_model.py of the revision; transformers=="
                   f"{transformers.__version__}, torch {torch.__version__}",
        checkpoints=[golden.archive_files(args.hf_root, args.repo, files,
                                          verify_bytes=("joint_schema_model.py",
                                                        "joint_head_config.json"))],
        outputs=[OUTPUT], inputs={"requests": requests, **(
            {"images": {name: golden.sha256_file(Path(args.images) / name)
                        for name in sorted({n for r in requests for n in r.get("images", [])})}}
            if args.images else {})})


if __name__ == "__main__":
    main()
