#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepares a v1 Q4_1 selected draft head drafter artifact for Qwen3.8.

Quantizes draft_output.weight from BF16 to Q4_1, adjusts Group 514 offsets,
tensors, chunks and manifest, and writes the resulting v1 artifact.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

EXPECTED_Q4_HEAD_SHA256 = (
    "18a5c8af022b5edd7ef0e13d624aa5c386349a6ea4245e4f313ffdc82990b51b"
)
EXPECTED_Q4_HEAD_BYTES = 75475200

CHUNK_BYTES = 2097152
HEADER_TOTAL_BYTES = 225280
HEADER_JSON_BYTES = 225272


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def manifest_identity(manifest_data: dict) -> str:
    """Computes v1 ManifestIdentity canonical hash matching src/artifact/schema.h."""

    def serialize_val(val):
        if isinstance(val, dict):
            parts = [f"{json.dumps(k)}:{serialize_val(val[k])}" for k in sorted(val.keys())]
            return "{" + ",".join(parts) + "}"
        elif isinstance(val, list):
            return "[" + ",".join(serialize_val(x) for x in val) + "]"
        elif isinstance(val, str):
            return json.dumps(val)
        elif isinstance(val, bool):
            return "true" if val else "false"
        elif isinstance(val, (int, float)):
            return str(val)
        elif val is None:
            return "null"
        raise ValueError(f"Unexpected type: {type(val)}")

    parts = []
    for k in sorted(manifest_data.keys()):
        v = manifest_data[k]
        if k == "importer" and isinstance(v, dict):
            imp_parts = []
            for ik in sorted(v.keys()):
                iv = v[ik]
                if ik == "build":
                    imp_parts.append(f'{json.dumps(ik)}:"unknown"')
                else:
                    imp_parts.append(f"{json.dumps(ik)}:{serialize_val(iv)}")
            parts.append(f"{json.dumps(k)}:{{" + ",".join(imp_parts) + "}")
        else:
            parts.append(f"{json.dumps(k)}:{serialize_val(v)}")

    canonical = "{" + ",".join(parts) + "}\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Prepare v1 Q4_1 Qwen3.8 drafter artifact"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            os.path.expanduser(
                "~/.local/share/llmp/artifacts/bb49b7da7edb78202a64f1f9ab049412a10f2a9f73eb4eef66608e81b011f263"
            )
        ),
        help="Source BF16 drafter artifact directory",
    )
    parser.add_argument(
        "--quantizer",
        type=Path,
        default=Path(
            os.path.expanduser(
                "~/llmp/build/spark-native/benchmarks/llmp_qwen38_quantize_head"
            )
        ),
        help="Path to llmp_qwen38_quantize_head binary",
    )
    parser.add_argument(
        "--out-store",
        type=Path,
        required=True,
        help="Destination artifacts store directory",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(os.path.expanduser("~/.local/share/llmp/artifacts")),
        help="Directory with base artifacts to symlink",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    quantizer = args.quantizer.resolve()
    out_store = args.out_store.resolve()
    artifacts_dir = args.artifacts_dir.resolve()

    if not source.exists():
        sys.exit(f"Source artifact not found: {source}")
    if not quantizer.exists():
        sys.exit(f"Quantizer not found: {quantizer}")

    out_store.mkdir(parents=True, exist_ok=True)

    # 1. Symlink all existing artifacts into out_store if not present
    if artifacts_dir.exists():
        for item in artifacts_dir.iterdir():
            if item.is_dir() and not (out_store / item.name).exists():
                (out_store / item.name).symlink_to(item)

    staging = out_store / f"staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        # 2. Quantize draft_output.weight
        src_shard = source / "data" / "00000.safetensors"
        raw_q4_path = staging / "head.q4_1"
        # offset = 225280 + 1583665152 + 188928 = 1584079360
        cmd = [str(quantizer), str(src_shard), "1584079360", "2560", "47172", str(raw_q4_path)]
        print(f"Running quantizer: {' '.join(cmd)}")
        subprocess.check_call(cmd)

        q4_bytes = raw_q4_path.stat().st_size
        q4_sha256 = sha256_file(raw_q4_path)
        print(f"Quantized head size: {q4_bytes}, SHA-256: {q4_sha256}")
        if q4_bytes != EXPECTED_Q4_HEAD_BYTES or q4_sha256 != EXPECTED_Q4_HEAD_SHA256:
            sys.exit(
                f"Head verification failed: bytes={q4_bytes} (expected {EXPECTED_Q4_HEAD_BYTES}), "
                f"sha256={q4_sha256} (expected {EXPECTED_Q4_HEAD_SHA256})"
            )

        # 3. Construct new data/00000.safetensors
        out_data_dir = staging / "data"
        out_data_dir.mkdir(parents=True)
        dst_shard = out_data_dir / "00000.safetensors"

        with open(src_shard, "rb") as sf_in:
            hdr_len_bytes = sf_in.read(8)
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if hdr_len != HEADER_JSON_BYTES:
                sys.exit(f"Unexpected safetensors header length: {hdr_len}")
            raw_hdr = sf_in.read(hdr_len).decode("utf-8")

        # Find group 514 draft_output.weight in the header
        # The replacement replaces draft_output.weight through ~pad.3
        target_token = ',"draft_output.weight":'
        split_idx = raw_hdr.find(target_token)
        if split_idx == -1:
            sys.exit("Could not find draft_output.weight in safetensors header")

        hdr_prefix = raw_hdr[:split_idx]
        group514_hdr = (
            ',"draft_output.weight":{"dtype":"U8","shape":[75475200],"data_offsets":[1583854080,1659329280]}'
            ',"output_hc_down.weight":{"dtype":"BF16","shape":[320,10240],"data_offsets":[1659329280,1665882880]}'
            ',"output_hc_norm.weight":{"dtype":"F32","shape":[10240],"data_offsets":[1665882880,1665923840]}'
            ',"output_hc_up.weight":{"dtype":"BF16","shape":[10240,320],"data_offsets":[1665923840,1672477440]}'
            ',"~pad.3":{"dtype":"U8","shape":[1280],"data_offsets":[1672477440,1672478720]}'
            "}"
        )
        new_hdr_text = hdr_prefix + group514_hdr
        if len(new_hdr_text) > HEADER_JSON_BYTES:
            sys.exit(f"New header too large: {len(new_hdr_text)} > {HEADER_JSON_BYTES}")
        new_hdr_text = new_hdr_text + (" " * (HEADER_JSON_BYTES - len(new_hdr_text)))
        new_hdr_bytes = struct.pack("<Q", HEADER_JSON_BYTES) + new_hdr_text.encode("utf-8")
        if len(new_hdr_bytes) != HEADER_TOTAL_BYTES:
            sys.exit(f"New header bytes length error: {len(new_hdr_bytes)} != {HEADER_TOTAL_BYTES}")

        header_sha256 = hashlib.sha256(new_hdr_bytes).hexdigest()
        print(f"New shard header_sha256: {header_sha256}")

        # Assemble new shard file
        print(f"Writing {dst_shard}...")
        with open(dst_shard, "wb") as sf_out, open(src_shard, "rb") as sf_in:
            sf_out.write(new_hdr_bytes)
            # Copy prefix data from source: up to draft_output.weight
            # data_offset is 225280, draft_output begins at 1583854080
            prefix_bytes = 1583854080
            sf_in.seek(HEADER_TOTAL_BYTES)
            copied = 0
            while copied < prefix_bytes:
                to_read = min(4 << 20, prefix_bytes - copied)
                buf = sf_in.read(to_read)
                if not buf:
                    sys.exit("Premature EOF reading prefix data")
                sf_out.write(buf)
                copied += len(buf)

            # Write Q4_1 head
            with open(raw_q4_path, "rb") as q4_in:
                while chunk := q4_in.read(4 << 20):
                    sf_out.write(chunk)

            # Copy output_hc_down, norm, up from source
            # Source offsets: 1825374720 to 1838522880 (13,148,160 bytes)
            sf_in.seek(HEADER_TOTAL_BYTES + 1825374720)
            hc_bytes = 1838522880 - 1825374720
            copied = 0
            while copied < hc_bytes:
                to_read = min(4 << 20, hc_bytes - copied)
                buf = sf_in.read(to_read)
                if not buf:
                    sys.exit("Premature EOF reading output_hc data")
                sf_out.write(buf)
                copied += len(buf)

            # Write padding (1280 bytes)
            sf_out.write(b"\0" * 1280)

        dst_shard_size = dst_shard.stat().st_size
        expected_shard_size = HEADER_TOTAL_BYTES + 1672478720
        if dst_shard_size != expected_shard_size:
            sys.exit(f"Shard size error: {dst_shard_size} != {expected_shard_size}")
        shard_sha256 = sha256_file(dst_shard)
        print(f"Written shard size: {dst_shard_size}, sha256: {shard_sha256}")

        # 4. Construct new index.json
        with open(source / "index.json", "r") as f:
            index_data = json.load(f)

        # Update Shard 0
        index_data["shards"][0]["data_bytes"] = 1672478720
        index_data["shards"][0]["header_sha256"] = header_sha256

        # Update Group 514
        g514 = index_data["groups"][514]
        g514["stored_bytes"] = 88813568
        g514["used_bytes"] = 88812288

        # Update Resources in Group 514
        shift = -(241520640 - 75475200)  # -166045440
        for r in index_data["resources"]:
            if r.get("group") == 514:
                name = r.get("name")
                if name == "draft_output.weight":
                    r["bytes"] = 75475200
                    r["readable_bytes"] = 75475200
                    r["format"] = {
                        "encoding": "q4_1",
                        "layout": "ggml_blocks",
                        "ne": [2560, 47172],
                        "params": {},
                        "stacked": 1,
                    }
                elif name in (
                    "output_hc_down.weight",
                    "output_hc_norm.weight",
                    "output_hc_up.weight",
                ):
                    r["offset"] += shift

        # Compute chunks for Group 514
        # Group 514 starts at first_chunk = 1105
        # Total chunks in group: ceil(88813568 / 2097152) = 43 chunks
        chunks = index_data["chunk_sha256"][:1105]
        g514_offset = HEADER_TOTAL_BYTES + g514["offset"]
        with open(dst_shard, "rb") as f:
            for i in range(43):
                at = i * CHUNK_BYTES
                c_bytes = min(CHUNK_BYTES, g514["stored_bytes"] - at)
                f.seek(g514_offset + at)
                chunk_data = f.read(c_bytes)
                if len(chunk_data) != c_bytes:
                    sys.exit(f"Premature EOF reading chunk {i}")
                chunks.append(hashlib.sha256(chunk_data).hexdigest())

        index_data["chunk_sha256"] = chunks
        if len(chunks) != 1148:
            sys.exit(f"Chunk count error: {len(chunks)} != 1148")

        dst_index = staging / "index.json"
        with open(dst_index, "w") as f:
            f.write(json.dumps(index_data, separators=(",", ":"), sort_keys=True) + "\n")

        index_bytes = dst_index.stat().st_size
        index_sha256 = sha256_file(dst_index)
        print(f"Written index size: {index_bytes}, sha256: {index_sha256}")

        # 5. Copy spec.json and meta/* unchanged
        shutil.copy2(source / "spec.json", staging / "spec.json")
        shutil.copytree(source / "meta", staging / "meta")

        # 6. Construct new manifest.json
        with open(source / "manifest.json", "r") as f:
            manifest_data = json.load(f)

        for file_entry in manifest_data["files"]:
            path = file_entry["path"]
            if path == "data/00000.safetensors":
                file_entry["bytes"] = dst_shard_size
                file_entry["sha256"] = shard_sha256
            elif path == "index.json":
                file_entry["bytes"] = index_bytes
                file_entry["sha256"] = index_sha256

        dst_manifest = staging / "manifest.json"
        with open(dst_manifest, "w") as f:
            f.write(json.dumps(manifest_data, separators=(",", ":"), sort_keys=True) + "\n")

        # 7. Compute artifact ID
        new_artifact_id = manifest_identity(manifest_data)
        print(f"Prepared Q4_1 Drafter Artifact ID: {new_artifact_id}")

        # Clean up temporary head.q4_1
        raw_q4_path.unlink()

        final_dest = out_store / new_artifact_id
        if final_dest.exists():
            shutil.rmtree(final_dest)
        staging.rename(final_dest)
        print(f"Artifact published successfully at {final_dest}")
        print(new_artifact_id)
        return new_artifact_id
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


if __name__ == "__main__":
    main()
