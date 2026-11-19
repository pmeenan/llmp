#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Byte-checks slice KVB's split against an artifact imported before it.

    verify_split.py OLD_ARTIFACT_DIR NEW_ARTIFACT_DIR

OLD holds each layer's merged kv_b [heads * (nope + v), lora]; NEW must hold
k_b [heads][lora][nope] (each head's K rows transposed) and v_b [heads][v][lora]
(each head's V rows) with the same elements, and every other tensor byte-identical.
Prints one line per check and exits 1 on the first mismatch."""
import json
import struct
import sys

from array import array


def shards(root):
    index = json.load(open(root + "/index.json"))
    out = {}
    for s in range(len(index["shards"])):
        path = f"{root}/data/{s:05d}.safetensors"
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        data = open(path, "rb")
        for name, t in header.items():
            if name != "__metadata__":
                lo, hi = t["data_offsets"]
                out[name] = (t["dtype"], t["shape"], (data, 8 + n + lo, hi - lo))
    return out


def read(extent):
    f, at, n = extent
    f.seek(at)
    return f.read(n)


def main(old_root, new_root):
    old, new = shards(old_root), shards(new_root)
    kv = sorted(k for k in old if k.endswith("attn_kv_b.weight"))
    assert kv, "no merged kv_b in OLD"
    bad = 0
    for name in kv:
        dtype, shape, raw = old[name]
        item = {"F16": 2, "BF16": 2, "F32": 4}[dtype]
        rows, lora = shape  # safetensors order: [heads * (nope + v), lora]
        k_name, v_name = name.replace("attn_kv_b", "attn_k_b"), name.replace("attn_kv_b", "attn_v_b")
        if name in new or k_name not in new or v_name not in new:
            print("MISSING split tensors for", name); bad += 1; continue
        k_dtype, k_shape, k_raw = new[k_name]
        v_dtype, v_shape, v_raw = new[v_name]
        heads, nope, v = k_shape[0], k_shape[2], v_shape[1]
        assert (k_dtype, v_dtype) == (dtype, dtype) and k_shape == [heads, lora, nope] and v_shape == [heads, v, lora], (k_shape, v_shape)
        assert rows == heads * (nope + v)
        code = "H" if item == 2 else "I"
        merged = array(code)
        merged.frombytes(read(raw))
        k_expect = array(code, bytes(len(merged) * item // (nope + v) * nope))
        v_expect = array(code)
        for h in range(heads):
            for n in range(nope):
                row = merged[(h * (nope + v) + n) * lora:(h * (nope + v) + n + 1) * lora]
                k_expect[h * lora * nope + n:(h + 1) * lora * nope:nope] = row
            v_expect.extend(merged[(h * (nope + v) + nope) * lora:(h + 1) * (nope + v) * lora])
        ok = read(k_raw) == k_expect.tobytes() and read(v_raw) == v_expect.tobytes()
        print(("ok" if ok else "MISMATCH"), name, "->", k_name, k_shape, v_name, v_shape)
        bad += not ok
    others = set(old) - set(kv)
    extra = set(new) - set(old) - {n.replace("attn_kv_b", s) for n in kv for s in ("attn_k_b", "attn_v_b")}
    gone = [n for n in others if n not in new]
    diff = [n for n in others & set(new) if old[n][:2] != new[n][:2] or read(old[n][2]) != read(new[n][2])]
    print(f"other tensors: {len(others)}; missing {len(gone)}; extra {len(extra)}; differing {len(diff)}")
    for n in (gone + sorted(extra) + diff)[:10]:
        print("  ", n)
    sys.exit(1 if bad or gone or extra or diff else 0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
