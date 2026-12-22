# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for FITQ 1.0 and FITQ 2.0 archive grouping and detection."""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import sys
import tempfile
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import llmp_archive as arc  # noqa: E402
import llmp_archive_detect as detect  # noqa: E402


def _make_fitq1_file(path: pathlib.Path, *, drafter: bool = False) -> None:
    meta: dict = {
        "snapshot": "1.0",
        "names": {
            "embedding": "embed.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "layers.",
        },
        "tensor_sha256": {"t": hashlib.sha256(b"\x00" * 64).hexdigest()},
        "weights_sha256": "0" * 64,
        "signature": "0" * 64,
    }
    if drafter:
        meta["drafter"] = {"target": {"model_type": "qwen4_moe", "config_sha256": "a" * 64}}
    else:
        meta["model"] = {"model_type": "qwen4_moe"}
    doc = {
        "format": "FITQ",
        "version": 1,
        "meta": meta,
        "tensors": {
            "t": {"kind": "exact", "dtype": "F32", "shape": [16], "parts": {"data": [0, 64]}},
        },
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("ascii")
    pad = (64 - ((16 + len(raw)) % 64)) % 64
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQ", b"FITQ", 1, len(raw) + pad))
        f.write(raw)
        f.write(b" " * pad)
        f.write(b"\x00" * 64)


def _make_safetensors(path: pathlib.Path, entries: dict[str, dict]) -> None:
    hdr = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    max_end = max((e["data_offsets"][1] for k, e in entries.items() if k != "__metadata__"), default=0)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(b"\x00" * max_end)


class ArchiveFitqTest(unittest.TestCase):
    def test_fitq1_target_and_drafter_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            t_rel = "Model-FITQ/model.fitq"
            d_rel = "Model-DFlash2/drafter.fitq"
            _make_fitq1_file(root / t_rel, drafter=False)
            _make_fitq1_file(root / d_rel, drafter=True)
            self.assertTrue(arc.is_weight(t_rel))
            self.assertTrue(arc.is_weight(d_rel))
            groups = arc.group_variants([t_rel, d_rel])
            self.assertEqual(set(groups.keys()), {"Model-FITQ", "Model-DFlash2"})
            self.assertEqual(groups["Model-FITQ"]["kind"], "fitq")
            self.assertEqual(groups["Model-DFlash2"]["role"], "drafter")

            files = [
                {"path": t_rel, "present": True, "size": (root / t_rel).stat().st_size},
                {"path": d_rel, "present": True, "size": (root / d_rel).stat().st_size},
            ]
            variants = {v["id"]: v for v in detect.detect(root, files, [], set())}
            self.assertEqual(variants["Model-FITQ"]["detected"]["container"], "fitq")
            self.assertEqual(variants["Model-FITQ"]["detected"]["scheme"], "fitq:1.0")
            self.assertEqual(variants["Model-FITQ"]["detected"]["architecture"], "qwen4_moe")
            self.assertEqual(variants["Model-DFlash2"]["role"], "drafter")
            self.assertEqual(variants["Model-DFlash2"]["detected"]["architecture"], "DFlash2DraftModel")

    def test_fitq2_excludes_reply_ref_and_padding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            shard = "model-00001-of-00001.safetensors"
            reply_ref = "reply-ref-00001-of-00001.safetensors"
            _make_safetensors(
                root / shard,
                {
                    "__fitq_pad_0": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]},
                    "__fitq_shard_pad": {"dtype": "U8", "shape": [128], "data_offsets": [64, 192]},
                    "w.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [192, 224]},
                },
            )
            _make_safetensors(root / reply_ref, {"ref": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}})
            (root / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen4_moe",
                    "quantization_config": {"quant_method": "fitq", "version": "2.0-dev"},
                }),
                "utf-8",
            )
            (root / "fitq_manifest.json").write_text(
                json.dumps({
                    "format": "FITQ",
                    "version": 2,
                    "meta": {"snapshot": "2.0-dev", "model": {"model_type": "qwen4_moe"}},
                    "tensors": {
                        "w.weight": {"kind": "exact", "dtype": "BF16", "shape": [4, 4]},
                    },
                }),
                "utf-8",
            )
            groups = arc.group_variants([shard, reply_ref, "fitq_manifest.json", "config.json"])
            self.assertEqual(groups, {"*": {"files": [shard], "role": "weights", "kind": "safetensors"}})

            files = [
                {"path": shard, "present": True, "size": (root / shard).stat().st_size},
                {"path": reply_ref, "present": True, "size": (root / reply_ref).stat().st_size},
                {"path": "fitq_manifest.json", "present": True, "size": (root / "fitq_manifest.json").stat().st_size},
            ]
            variants = detect.detect(root, files, [], set())
            self.assertEqual(len(variants), 1)
            det = variants[0]["detected"]
            self.assertEqual(det["container"], "fitq")
            self.assertEqual(det["scheme"], "fitq2:2.0-dev")
            self.assertEqual(det["architecture"], "qwen4_moe")
            self.assertEqual(det["encodings"], {"BF16": 32})
            self.assertEqual(det["parameters"], 16)


if __name__ == "__main__":
    unittest.main()
