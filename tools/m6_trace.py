#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The M6 acceptance trace (docs/retention-policy.md "Trace"): a frozen,
message-level transcript, pure and deterministic.

The text is synthetic notebook records, as the M0 reference cycle's
(docs/experiments/reference-aba/). Its sizes are record counts chosen once by
`fit` against a token counter (the pinned llama.cpp tokenizer, through
tools/m6_reference.py) and then frozen in the trace record with the hash of
the messages they produce. Every request is a complete message list that each
model renders with its own template and tokenizer; the assistant turns are
fixed synthetic replies, so every arm and engine sees identical token arrays.

Requests (C is the pair's smaller M5-validated context):
  A1, A2, A3  history, untimed: prompts about 40%, 55% and 70% of C
  B           outward switch, timed: B's own system prompt and a task of about 10% of C
  R           return, timed: A's history, the fixed reply to turn 3 and a new
              user message, each about 2% of C
  S           A's system message alone: the declared shared-prefix boundary

A token array's hash is SHA-256 over its JSON text with no spaces
(`[1,2,3]`), so any engine's array can be checked against the record.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Callable, Mapping, Sequence

FORMAT = "llmp-m6-trace/1"
CONTEXT = 8192  # C: both models' M5-approved max_context (src/runtime/approvals.cc)
CAPS = {"A": 128, "B": 64}  # output caps; prompts ask for more, so every response ends at its cap
SEED = 42  # decoding is greedy; the seed is pinned for engines that take one
TARGETS = {  # fractions of C
    "A1": 0.40, "A2": 0.55, "A3": 0.70, "B": 0.10, "reply": 0.02, "new": 0.02,
}
TOLERANCE = 0.01  # each fitted length is within 1% of C of its target
REQUESTS = ("A1", "A2", "A3", "B", "R")

# A's system prompt is long enough that its end, the declared shared-prefix
# boundary, sits past the pinned minimum shared-prefix length (`L_prefix`,
# docs/retention-policy.md "Bounds and defaults") on both tokenizers, so the
# history creates a shared-prefix entry: 256 is a whole number of prefix blocks
# (src/runtime/prefix_key.h, 64 tokens), so aligning the boundary down keeps it.
SHARED_PREFIX_MIN = 256
SYSTEM_A = (
    "You keep a technical notebook for a fleet of services. The user adds notebook "
    "records and asks about them; answer from the notebook alone, in full, without "
    "skipping or summarizing records.\n"
    "Each record names one service, the shard it runs on, its planned timeout in "
    "milliseconds and its status, which is healthy, degraded or draining. Records are "
    "numbered in the order the user gave them; a later record about the same service "
    "does not replace an earlier one, because the notebook keeps the history of every "
    "service rather than only its latest state.\n"
    "When the user asks you to restate records, restate each one exactly as it was "
    "written, with its number, on its own line, and keep the original order. Do not "
    "merge records, round numbers, translate statuses or invent records that the user "
    "never gave. If the user asks about a service that has no records, say that the "
    "notebook has none rather than guessing.\n"
    "After the records, add the notes the user asks for. A note on a service names its "
    "shards, the range of its planned timeouts and every status it has had, in the order "
    "the records show them. Write plain text without tables, headings or code blocks, "
    "and never shorten the answer to save space: the user relies on the notebook being "
    "complete.")
SYSTEM_B = ("You review incident reports for an operations team. For every incident, write a "
            "detailed review: what happened, the likely cause, and three concrete follow-up "
            "checks, each explained in at least two sentences.")
ASK_A = ("\nNow restate every notebook record so far in full, one per line, in the original "
         "order, followed by a one-sentence note on each service.")


def record(i: int) -> str:
    return (f"Record {i:04d}: service svc-{i % 17} uses shard {i % 11}; planned timeout "
            f"{20 + i % 80} milliseconds. Status is {('healthy', 'degraded', 'draining')[i % 3]}.\n")


def records(start: int, count: int) -> str:
    return "".join(record(i) for i in range(start, start + count))


def incident(i: int) -> str:
    return (f"Incident {i:03d}: svc-{(7 * i) % 17} returned errors for {3 + i % 9} minutes after "
            f"a deploy to shard {i % 11}; retries rose {2 + i % 5}x and the queue backed up.\n")


@dataclasses.dataclass(frozen=True)
class Sizes:
    """Record counts: user turns u1..u3, synthetic replies (records restated), the
    new return message, and B's incidents."""
    u1: int
    u2: int
    u3: int
    reply: int
    new: int
    incidents: int

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def messages(sizes: Sizes) -> dict[str, list[dict]]:
    """Every request's message list, and S (the shared-prefix boundary)."""
    s = sizes
    starts = (0, s.u1, s.u1 + s.u2)
    turns = [("Keep these notebook records for later questions.\n" + records(starts[0], s.u1) + ASK_A),
             ("More notebook records.\n" + records(starts[1], s.u2) + ASK_A),
             ("More notebook records.\n" + records(starts[2], s.u3) + ASK_A)]
    # Fixed synthetic replies: each restates the first records of the notebook.
    replies = [records(0, s.reply).rstrip("\n") for _ in range(3)]
    new = ("A few late records.\n" + records(s.u1 + s.u2 + s.u3, s.new) + ASK_A)
    system_a = {"role": "system", "content": SYSTEM_A}
    history: list[dict] = [system_a]
    out: dict[str, list[dict]] = {"S": [system_a]}
    for k in range(3):
        history = history + [{"role": "user", "content": turns[k]}]
        out[f"A{k + 1}"] = history
        history = history + [{"role": "assistant", "content": replies[k]}]
    out["R"] = history + [{"role": "user", "content": new}]
    out["B"] = [{"role": "system", "content": SYSTEM_B},
                {"role": "user", "content": "Incident reports:\n" + "".join(
                    incident(i) for i in range(s.incidents)) + "\nReview every incident above."}]
    return out


def conversations(sizes: Sizes) -> list[dict]:
    """The render list tools take (benchmarks/chat_render.cc's input)."""
    return [{"name": name, "messages": msgs, "add_generation_prompt": name != "S"}
            for name, msgs in messages(sizes).items()]


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def messages_sha256(sizes: Sizes) -> str:
    return hashlib.sha256(canonical(messages(sizes))).hexdigest()


def ids_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps([int(i) for i in ids], separators=(",", ":")).encode()).hexdigest()


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


Counter = Callable[[Sizes], Mapping[str, int]]  # rendered token count per request name


def lengths(n: Mapping[str, int]) -> dict[str, float]:
    """The fitted quantities: A1..A3 and B as rendered; reply and new as halves
    of what R adds to A3 (the fixed reply 3 and the new message, both records)."""
    extra = (n["R"] - n["A3"]) / 2
    return {"A1": n["A1"], "A2": n["A2"], "A3": n["A3"], "B": n["B"], "reply": extra, "new": extra}


def fit(count: Counter, context: int = CONTEXT, rounds: int = 8) -> Sizes:
    """Record counts whose renderings meet TARGETS within TOLERANCE under `count`.

    The quantities are increments that each grow with one count (A1 with u1,
    A2-A1 with u2, A3-A2 with u3, R-A3 with reply and new, B with incidents),
    so a secant step on each increment's per-record cost converges in a few
    rounds; deterministic for a deterministic counter. Raises if it does not
    converge (a new identity, never a loosened bound)."""
    goal = {k: v * context for k, v in TARGETS.items()}
    sizes = Sizes(u1=64, u2=16, u3=16, reply=4, new=4, incidents=16)
    for _ in range(rounds):
        n = count(sizes)
        got = lengths(n)
        if all(abs(got[k] - goal[k]) <= TOLERANCE * context for k in goal):
            return sizes

        def step(current: int, have: float, want: float, base: float = 0.0) -> int:
            per = max(1.0, (have - base) / current)  # tokens a record in this increment
            return max(1, round(current + (want - have) / per))

        sizes = Sizes(
            u1=step(sizes.u1, n["A1"], goal["A1"], base=n["S"]),
            u2=step(sizes.u2, n["A2"] - n["A1"], goal["A2"] - goal["A1"]),
            u3=step(sizes.u3, n["A3"] - n["A2"], goal["A3"] - goal["A2"]),
            reply=step(sizes.reply, got["reply"], goal["reply"]),
            new=step(sizes.new, got["new"], goal["new"]),
            incidents=step(sizes.incidents, n["B"], goal["B"]))
    raise ValueError(f"trace sizes did not converge within {rounds} rounds: {sizes}")


def record_model(name: str, renders: Mapping[str, Sequence[int]]) -> dict:
    """One model's pinned token arrays: hashes, lengths and the shared-prefix boundary."""
    missing = sorted((set(REQUESTS) | {"S"}) - set(renders))
    if missing:
        raise ValueError(f"{name}: missing renders {missing}")
    s = list(renders["S"])
    boundary = min(common_prefix(s, renders[r]) for r in ("A1", "A2", "A3", "R"))
    if boundary != len(s):
        raise ValueError(f"{name}: the rendered system message is not a prefix of every A "
                         f"request ({boundary} of {len(s)} tokens shared)")
    return {
        "requests": {r: {"tokens": len(renders[r]), "ids_sha256": ids_sha256(renders[r])}
                     for r in REQUESTS},
        # The rendered system message, as far as every A request shares it.
        "shared_prefix_tokens": boundary,
        # What a hit on A's continuation entry can reuse at the return (before the
        # engine's own generated tail, which the fixed replies never credit).
        "history_prefix_tokens": common_prefix(renders["A3"], renders["R"]),
    }


def build_record(sizes: Sizes, models: Mapping[str, dict], how: Mapping[str, str]) -> dict:
    return {
        "format": FORMAT,
        "context": CONTEXT,
        "targets": TARGETS,
        "tolerance": TOLERANCE,
        "caps": CAPS,
        "decoding": {"mode": "greedy", "seed": SEED},
        "sizes": sizes.as_dict(),
        "messages_sha256": messages_sha256(sizes),
        "models": dict(models),
        "how": dict(how),
    }


def check_record(record: dict) -> Sizes:
    """The record's sizes, after checking that this module still produces its messages."""
    if record.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} record")
    sizes = Sizes(**record["sizes"])
    if messages_sha256(sizes) != record["messages_sha256"]:
        raise ValueError("this tools/m6_trace.py does not produce the frozen messages: "
                         "a changed trace needs a new identity, not an edited pin")
    pinned = {"context": CONTEXT, "caps": CAPS, "targets": TARGETS, "tolerance": TOLERANCE,
              "decoding": {"mode": "greedy", "seed": SEED}}
    for key, value in pinned.items():
        if record.get(key) != value:
            raise ValueError(f"{key} differs from the frozen record")
    for name, model in record["models"].items():
        if model["shared_prefix_tokens"] < SHARED_PREFIX_MIN:
            raise ValueError(f"{name}: shared prefix {model['shared_prefix_tokens']} tokens, "
                             f"under the {SHARED_PREFIX_MIN}-token minimum")
    return sizes
