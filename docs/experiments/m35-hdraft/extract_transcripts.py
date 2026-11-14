#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Turns Claude Code session transcripts into chat conversations for
llmp_history_reach (M3.5 slice HDraft-a).

The transcripts are the owner's own (`~/.claude/projects/*/*.jsonl` and their
subagents' files). They stay on the workstation: this script writes its output
only to the path given, never prints message content, and its summary holds
counts only. Only derived statistics go into Git (AGENTS.md rule 8).

Each output line is one request sequence: a session file split at its
compaction boundaries (after one, the conversation restarts from the summary,
as Claude Code's next request does). Messages are in OpenAI form (system,
user, assistant with tool_calls, tool); thinking blocks are dropped (the
target writes its own reasoning, which templates strip from history), as are
image payloads (replaced by a marker). Every message carries its timestamp in
milliseconds so the cross-request replay can interleave conversations
causally.

Usage: extract_transcripts.py OUT.jsonl [ROOT]   (ROOT: ~/.claude/projects)
"""

import datetime
import glob
import json
import os
import sys


def millis(stamp):
    if not stamp:
        return None
    try:
        return int(datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def result_text(content):
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif block.get("type") == "image":
            parts.append("[image]")
        else:
            parts.append(json.dumps(block, ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def conversations(path):
    """Yields lists of messages, one per compaction segment of a session file."""
    messages = []
    pending = None  # the assistant message being merged (one line per block)
    pending_id = None

    def flush():
        nonlocal pending, pending_id
        if pending is not None and (pending["content"] or pending["tool_calls"]):
            messages.append(pending)
        pending, pending_id = None, None

    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = entry.get("type")
            if kind == "system" and entry.get("subtype") == "compact_boundary":
                flush()
                if messages:
                    yield messages
                messages = []
                continue
            if kind not in ("user", "assistant"):
                continue
            message = entry.get("message")
            if not isinstance(message, dict):
                continue
            stamp = millis(entry.get("timestamp"))
            if kind == "assistant":
                if message.get("model") == "<synthetic>":
                    continue
                if message.get("id") != pending_id:
                    flush()
                    pending_id = message.get("id")
                    pending = {"role": "assistant", "content": "", "tool_calls": [], "ts": stamp}
                content = message.get("content")
                if isinstance(content, str):
                    pending["content"] += content
                    continue
                for block in content or []:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        pending["content"] += block.get("text", "")
                    elif block.get("type") == "tool_use":
                        arguments = block.get("input")
                        pending["tool_calls"].append({
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "arguments": arguments if isinstance(arguments, dict) else {},
                        })
                continue
            flush()
            content = message.get("content")
            if isinstance(content, str):
                messages.append({"role": "user", "content": content, "ts": stamp})
                continue
            texts = []
            for block in content or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    messages.append({"role": "tool", "tool_call_id": block.get("tool_use_id", ""),
                                     "content": result_text(block.get("content")), "ts": stamp})
                elif block.get("type") == "text":
                    texts.append(block.get("text", ""))
                elif block.get("type") == "image":
                    texts.append("[image]")
            if texts:
                messages.append({"role": "user", "content": "\n".join(texts), "ts": stamp})
    flush()
    if messages:
        yield messages


def pair_results(messages, count):
    """Keeps each tool result only right after the assistant message that made
    its call, once (a result whose call was dropped, or a repeat, would not
    be a valid request)."""
    kept, open_calls = [], set()
    for message in messages:
        if message["role"] == "assistant":
            open_calls = {call["id"] for call in message["tool_calls"]}
        elif message["role"] == "tool":
            if message["tool_call_id"] not in open_calls:
                count["unpaired_results"] += 1
                continue
            open_calls.discard(message["tool_call_id"])
        else:
            open_calls = set()
        kept.append(message)
    return kept


def main():
    out = sys.argv[1]
    root = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/.claude/projects")
    files = sorted(glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True))
    count = {"files": 0, "conversations": 0, "messages": 0, "assistant": 0, "subagent_files": 0,
             "unpaired_results": 0}
    # Private from creation: the output holds the transcripts' content.
    with os.fdopen(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w",
                   encoding="utf-8") as sink:
        os.chmod(out, 0o600)
        for path in files:
            relative = os.path.relpath(path, root)
            parts = relative.split(os.sep)
            subagent = "subagents" in parts
            # The session a file belongs to: its own name, or its parent session's directory.
            group = parts[1] if subagent else os.path.splitext(parts[-1])[0]
            count["files"] += 1
            count["subagent_files"] += subagent
            for index, messages in enumerate(conversations(path)):
                # A conversation must open with a user turn and contain an assistant turn.
                while messages and messages[0]["role"] != "user":
                    messages.pop(0)
                messages = pair_results(messages, count)
                if not any(m["role"] == "assistant" for m in messages):
                    continue
                count["conversations"] += 1
                count["messages"] += len(messages)
                count["assistant"] += sum(m["role"] == "assistant" for m in messages)
                sink.write(json.dumps({"id": f"{count['files']}.{index}", "group": group,
                                       "subagent": subagent, "messages": messages},
                                      ensure_ascii=False) + "\n")
    print(json.dumps(count))


if __name__ == "__main__":
    main()
