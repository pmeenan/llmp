#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Builds corpus.json: multi-turn coding-agent transcripts (README.md here).

    make_corpus.py REPO_DIR OUT.json

Every file the transcripts quote is this repository's own Apache-2.0 source,
read with `git show <PIN>:<path>`, so the corpus is committed, licensed and
reproducible; no user prompt or log is used. A transcript is a system prompt,
a user task, tool calls (read_file, grep, run_tests) with their real or
file-derived results, and a final user instruction. The categories separate
tasks whose answer repeats the context (edit, diff, quote, port) from tasks
whose answer is mostly new prose (explain, review), so the measurement does
not rest on the favorable half alone.
"""
import json
import re
import subprocess
import sys

PIN = "1cfe37a2"
SYSTEM = ("You are a coding agent working in a C++23 repository (an LLM inference runtime). "
          "Use the tools to inspect files and run commands. Prefer small, correct changes "
          "and write complete code.")

FILES = [
    "src/base/work_pulse.h", "src/execution/rank_data.h", "src/base/bounded_queue.h",
    "src/execution/acceptance_profile.h", "src/execution/confidence_budget.h",
    "src/base/json_stream.h", "src/base/wake.h", "src/execution/adaptive_depth.h",
    "src/base/json.h", "src/base/ids.h", "src/execution/adaptive_wave_mode.h",
    "src/base/gguf.h", "src/execution/step_shape.h", "src/execution/history_drafts.cc",
    "src/execution/history_drafts.h",
]

# (category, instruction template). {f} is the file, {n} a symbol picked from it.
TASKS = [
    ("edit", "Add a short doc comment above every declaration in {f} that lacks one, and "
             "output the complete updated file."),
    ("edit", "Rename `{n}` to `{n}Value` everywhere in {f} and output the complete updated "
             "file."),
    ("diff", "Make `{n}` in {f} noexcept where that is safe and show the change as a unified "
             "diff with three lines of context."),
    ("quote", "Quote every declaration in {f} that mentions `{n}`, exactly as written, then "
              "say what each does in one sentence."),
    ("port", "Port the declarations of {f} to Rust, keeping the names and the comments."),
    ("tests", "Write GoogleTest unit tests for {f}. Reuse its types and function names "
              "exactly."),
    ("explain", "Explain how {f} works to a new contributor, in prose, without quoting more "
                "than a line of it."),
    ("review", "Review {f} for correctness bugs and list them, with the line you mean."),
]


def git_show(repo, path):
    return subprocess.run(["git", "-C", repo, "show", f"{PIN}:{path}"], check=True,
                          capture_output=True, text=True).stdout


def pick_symbol(text):
    names = re.findall(r"\b([A-Z][A-Za-z0-9]{5,})\b", text)
    seen = {}
    for n in names:
        seen[n] = seen.get(n, 0) + 1
    ranked = sorted(seen, key=lambda n: (-seen[n], n))
    return ranked[0] if ranked else "Value"


def grep_result(path, text, sym):
    lines = [f"{path}:{i + 1}:{l}" for i, l in enumerate(text.splitlines()) if sym in l]
    return "\n".join(lines[:14]) or "(no matches)"


def test_log(path, text):
    tests = re.findall(r"\bTEST(?:_F)?\((\w+),\s*(\w+)\)", text) or [("Suite", "Case")]
    out = ["[==========] Running tests from the build tree", f"[----------] Global test environment set-up."]
    for suite, case in tests[:4]:
        out += [f"[ RUN      ] {suite}.{case}", f"[       OK ] {suite}.{case} (3 ms)"]
    out.append(f"[  FAILED  ] 0 tests; the touched file was {path}")
    return "\n".join(out)


def build(repo):
    prompts = []
    for fi, path in enumerate(FILES):
        text = git_show(repo, path)
        sym = pick_symbol(text)
        # Every file gets four of the eight tasks, rotating, so each category recurs.
        for k in range(4):
            cat, tpl = TASKS[(fi * 3 + k * 2) % len(TASKS)]
            ask = tpl.format(f=path, n=sym)
            msgs = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": ask},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_0", "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}]},
                {"role": "tool", "tool_call_id": "call_0", "content": text},
            ]
            if cat in ("quote", "review", "diff"):
                msgs += [
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "grep", "arguments": json.dumps(
                            {"pattern": sym, "path": path})}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": grep_result(path, text, sym)},
                ]
            if cat == "tests":
                msgs += [
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "run_tests", "arguments": json.dumps({"filter": "*"})}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": test_log(path, text)},
                ]
            # The agent has what it needs: the turn that follows is the answer itself.
            msgs.append({"role": "user", "content": "Everything you need is in the tool "
                         "results above. Answer now, in this reply, without calling a tool."})
            prompts.append({"id": f"{cat}-{fi:02d}-{k}", "category": cat, "messages": msgs})
    return prompts


if __name__ == "__main__":
    repo, out = sys.argv[1], sys.argv[2]
    data = {"id": "m35-history-copy-agentic-v1",
            "note": f"Generated by make_corpus.py from this repository's Apache-2.0 sources at {PIN}.",
            "prompts": build(repo)}
    with open(out, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    print(len(data["prompts"]), "prompts")
