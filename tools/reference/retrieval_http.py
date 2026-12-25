# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the live embedding routes with multimodal_embeddings.py's page."""

import argparse
import base64
import http.client
import json
import math
from pathlib import Path
import struct
import sys
import time
import zlib


def page():
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    white, red = b"\xff\xff\xff", b"\xff\0\0"
    outer = b"\0" + white * 224
    inner = b"\0" + white * 48 + red * 128 + white * 48
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 224, 224, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(outer * 48 + inner * 128 + outer * 48))
            + chunk(b"IEND", b""))


def unit(row):
    length = math.hypot(*row)
    if not math.isfinite(length) or not length:
        raise ValueError("invalid embedding")
    return [x / length for x in row]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("siglip", "colqwen"))
    parser.add_argument("reference", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("--port", type=int, default=18431)
    parser.add_argument("--time", choices=("query", "document"))
    args = parser.parse_args()
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)

    def send(path, body=None, mime="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body)
        client.request("POST" if body else "GET", path, body, {"Content-Type": mime})
        response = client.getresponse()
        data = response.read()
        if response.status != 200:
            raise ValueError((response.status, data[:500]))
        return json.loads(data)

    def embed(inputs):
        result = send("/v1/embeddings", {"model": args.model, "input": inputs})
        return [r["embedding"] for r in result["data"]]

    def reference(path):
        return next(x for x in map(json.loads, path.read_text().splitlines())
                    if x["model"] == args.model)

    models = send("/v1/models")["data"]
    model = next(m for m in models if m["id"] == args.model)
    assert model["capabilities"]["embedding_modalities"] == ["text", "image"]
    image = {"image_url": "data:image/png;base64," + base64.b64encode(page()).decode()}
    text = "a red square"
    if args.time:
        sample = text if args.time == "query" else image
        embed(sample)
        print("READY", flush=True)
        for line in sys.stdin:
            if line.strip() != "run":
                break
            client.close()  # The server can expire keep-alive while the other arm runs.
            start = time.perf_counter()
            for _ in range(20):
                embed(sample)
            print("SECONDS", (time.perf_counter() - start) / 20, flush=True)
        return

    file = send("/v1/files", b'--part\r\nContent-Disposition: form-data; name="purpose"\r\n\r\n'
                b'vision\r\n--part\r\nContent-Disposition: form-data; name="file"; '
                b'filename="page.png"\r\nContent-Type: image/png\r\n\r\n' + page()
                + b'\r\n--part--\r\n', "multipart/form-data; boundary=part")
    if args.model == "siglip":
        tei = send("/embed", {"model": args.model, "inputs": [text, image]})
        cohere = send("/v2/embed", {"model": args.model, "images": [image["image_url"]],
                                    "input_type": "image", "embedding_types": ["float"]})
        assert len(tei) == 2 and len(cohere["embeddings"]["float"]) == 1
        assert dot(unit(tei[1]), unit(cohere["embeddings"]["float"][0])) > 0.999
        mixed = send("/v2/embed", {"model": args.model, "inputs": [
            {"content": [{"type": "text", "text": text}]},
            {"content": [{"type": "file_id", "file_id": file["id"]}]}]})
        assert len(mixed["embeddings"]["float"]) == 2
        batch = embed([text, image, "A RED SQUARE!", image])
        assert len(batch) == 4
        assert all(dot(unit(a), unit(b)) > 0.999 for a, b in zip(batch[:2], batch[2:]))

    ref, truth = reference(args.reference), reference(args.truth)
    for mode, vectors in (("solo", [embed(text)[0], embed(image)[0]]),
                          ("mixed", embed([text, {"file_id": file["id"]}]))):
        rows = []
        for key, values in zip(("query", "document"), vectors, strict=True):
            native = [unit(v) for v in (values if args.model == "colqwen" else [values])]
            rows.append(native)
            pairs = list(zip(native, map(unit, ref[key]), map(unit, truth[key]), strict=True))
            cosine = min(dot(a, b) for a, b, _ in pairs)
            excess = max(dot(b, c) - dot(a, c) for a, b, c in pairs)
            print(mode, key, len(native), "min cosine", cosine, "max excess", excess)
            assert excess <= 0.005
        score = sum(max(dot(q, d) for d in rows[1]) for q in rows[0])
        error = abs(score - truth["score"])
        print(mode, "score", score, "reference error", abs(score - ref["score"]),
              "truth error", error)
        assert error <= abs(ref["score"] - truth["score"]) + 0.005


if __name__ == "__main__":
    main()
