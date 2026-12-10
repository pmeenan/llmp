# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/reference/logits.py (Q-gate dumps, comparison, the OpenAI driver) and golden.py."""

import contextlib
import http.server
import io
import json
import math
import pathlib
import sys
import tempfile
import threading
import unittest

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS / "reference"))
sys.path.insert(0, str(TOOLS))
import golden  # noqa: E402
import logits  # noqa: E402
import quality_pair  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"
IMAGE = "example/ref@sha256:" + "a" * 64


def write_prompts(directory, documents):
    path = pathlib.Path(directory) / "prompts.json"
    logits.write_prompts(path, documents, "test")
    return path


def softmax_rows(rows):
    return [logits.log_softmax_rows(r) for r in rows]


def dump(directory, name, prompts_path, rows_by_doc, top_k=3):
    """A dump of explicit per-position logits: rows_by_doc[d][p-1] scores ids[p]."""
    prompts, sha = logits.load_prompts(prompts_path)
    path = pathlib.Path(directory) / name
    writer = logits.DumpWriter(path, engine=name, engine_pin="pin", checkpoint="org/m@" + COMMIT,
                               image=IMAGE, top_k=top_k, prompts_sha256=sha)
    for d, doc in enumerate(prompts["documents"]):
        for p in range(1, len(doc["ids"])):
            lp = logits.log_softmax_rows(rows_by_doc[d][p - 1])
            top = sorted(enumerate(lp), key=lambda t: -t[1])[:top_k]
            writer.row(d, p, doc["ids"][p], lp[doc["ids"][p]], top)
    writer.close()
    return str(path)


def bounds(directory, **values):
    path = pathlib.Path(directory) / "bounds.json"
    path.write_text(json.dumps({"format": logits.BOUNDS_FORMAT, "bounds": values}))
    return str(path)


def run_compare(candidate, reference, bounds_path, directory):
    report = pathlib.Path(directory) / "report.json"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rc = logits.main(["compare", "--candidate", candidate, "--reference", reference,
                          "--bounds", bounds_path, "--report", str(report)])
    return rc, (json.loads(report.read_text()) if report.exists() else None)


class Dumps(unittest.TestCase):
    def test_log_softmax_is_normalized(self):
        lp = logits.log_softmax_rows([1.0, 2.0, 3.0, -50.0])
        self.assertAlmostEqual(math.fsum(math.exp(x) for x in lp), 1.0, places=12)

    def test_identical_dumps_agree_and_pass(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("a", [0, 1, 2, 3])])
            rows = [[[3.0, 1.0, 0.5, 0.0], [0.0, 2.0, 1.0, 0.5], [0.1, 0.2, 3.0, 0.0]]]
            a = dump(d, "a.jsonl", prompts, rows)
            b = dump(d, "b.jsonl", prompts, rows)
            rc, report = run_compare(a, b, bounds(d, max_hard_mismatches=0, max_abs_ppl_delta_pct=0.0,
                                                  expected_targets=3, min_topk_overlap=1.0), d)
            self.assertEqual(rc, 0)
            self.assertEqual(report["result"]["top1_agreement"], 1.0)
            self.assertEqual(report["result"]["ppl_delta_pct"], 0.0)

    def test_near_tie_mismatch_is_separated_from_a_hard_one(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("a", [0, 1, 2])])
            reference = [[[2.0, 1.95, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0]]]
            near = [[[1.95, 2.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0]]]   # top-2 swap 0.05 apart
            hard = [[[2.0, 1.95, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]]]   # 5 nats apart
            r = dump(d, "r.jsonl", prompts, reference)
            n = dump(d, "n.jsonl", prompts, near)
            h = dump(d, "h.jsonl", prompts, hard)
            b = bounds(d, near_tie=0.1, max_hard_mismatches=0)
            rc, report = run_compare(n, r, b, d)
            self.assertEqual(rc, 0)
            self.assertEqual(report["result"]["near_tie_mismatches"], 1)
            rc, report = run_compare(h, r, b, d)
            self.assertEqual(rc, 1)
            self.assertEqual(report["result"]["hard_mismatches"], 1)
            self.assertEqual(report["result"]["hard_mismatch_examples"][0]["position"], 2)
            # The reference sees a near tie, the candidate is 3 nats sure: hard.
            confident = [[[0.0, 3.0, -5.0, -5.0], [0.0, 0.0, 5.0, 0.0]]]
            rc, report = run_compare(dump(d, "c.jsonl", prompts, confident), r, b, d)
            self.assertEqual(rc, 1)
            self.assertEqual(report["result"]["hard_mismatches"], 1)

    def test_score_from_counts_only_later_positions(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("a", [0, 1, 2, 3])])
            reference = [[[3.0, 1.0, 0.5, 0.0], [0.0, 2.0, 1.0, 0.5], [0.1, 0.2, 3.0, 0.0]]]
            other = [[[0.0, 3.0, 0.5, 0.0], [0.0, 2.0, 1.0, 0.5], [0.1, 0.2, 3.0, 0.0]]]
            r = dump(d, "r.jsonl", prompts, reference)
            c = dump(d, "c.jsonl", prompts, other)
            full = logits.compare(logits.Dump(c), logits.Dump(r), 0.5)
            tail = logits.compare(logits.Dump(c), logits.Dump(r), 0.5, score_from=2)
            self.assertEqual(full["targets"], 3)
            self.assertGreater(full["mean_abs_nll_diff"], 0.0)
            self.assertEqual(tail["targets"], 2)
            self.assertEqual(tail["mean_abs_nll_diff"], 0.0)

    def test_different_targets_or_prompts_are_refused(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            rows = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
            a = dump(d, "a.jsonl", write_prompts(d, [("a", [0, 1, 2])]), rows)
            b = dump(e, "b.jsonl", write_prompts(e, [("a", [0, 2, 2])]), rows)
            rc, _ = run_compare(a, b, bounds(d, max_hard_mismatches=0), d)
            self.assertEqual(rc, 2)

    def test_bounds_that_check_nothing_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(logits.Refused):
                logits.load_bounds(bounds(d, near_tie=0.5))
            with self.assertRaises(logits.Refused):
                logits.load_bounds(bounds(d, near_tie=0.5, min_topk_overlap=0.9))
            with self.assertRaises(logits.Refused):
                logits.load_bounds(bounds(d, near_tie=-1.0, max_hard_mismatches=0))

    def test_self_comparison_and_an_llmp_reference_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("a", [0, 1, 2])])
            rows = [[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
            a = dump(d, "a.jsonl", prompts, rows)
            b = bounds(d, max_hard_mismatches=0)
            rc, _ = run_compare(a, a, b, d)
            self.assertEqual(rc, 2)
            ours = dump(d, "llmpalooza.jsonl", prompts, rows)
            rc, _ = run_compare(a, ours, b, d)
            self.assertEqual(rc, 2)
            rc, _ = run_compare(ours, a, b, d)
            self.assertEqual(rc, 0)

    def test_bounds_refuse_unknown_keys(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(logits.Refused):
                logits.load_bounds(bounds(d, max_hard_mismatchez=0))

    def test_writer_refuses_a_positive_log_probability(self):
        with tempfile.TemporaryDirectory() as d:
            writer = logits.DumpWriter(pathlib.Path(d) / "x.jsonl", engine="x", engine_pin="p",
                                       checkpoint="c", image=None, top_k=1, prompts_sha256="s")
            with self.assertRaises(logits.Refused):
                writer.row(0, 1, 2, 0.5, [(2, 0.5)])
            writer.close()

    def test_dump_and_report_record_driver_hashes(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            extra = pathlib.Path(d) / "driver_x.cc"
            extra.write_bytes(b"source")
            writer = logits.DumpWriter(pathlib.Path(d) / "x.jsonl", engine="x", engine_pin="p",
                                       checkpoint="c", image=None, top_k=1, prompts_sha256="s",
                                       drivers=[extra])
            writer.close()
            header = json.loads((pathlib.Path(d) / "x.jsonl").read_text().splitlines()[0])
            self.assertEqual(header["driver_sha256"], {
                "logits.py": hashlib.sha256(pathlib.Path(logits.__file__).read_bytes()).hexdigest(),
                "driver_x.cc": hashlib.sha256(b"source").hexdigest()})
            prompts = write_prompts(d, [("a", [0, 1, 2])])
            rows = [[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
            a, b = dump(d, "a.jsonl", prompts, rows), dump(d, "b.jsonl", prompts, rows)
            rc, body = run_compare(a, b, bounds(d, max_hard_mismatches=0), d)
            self.assertIsNotNone(body)
            self.assertIn("logits.py", body["driver_sha256"])
            self.assertIn("logits.py", body["candidate"]["header"]["driver_sha256"])

    def test_dump_without_driver_hash_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "old.jsonl"
            path.write_text(json.dumps({"format": logits.DUMP_FORMAT}) + "\n")
            with self.assertRaises(logits.Refused):
                logits.Dump(str(path))

    def test_quality_pair_reads_a_dump(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("a", [0, 1, 2])])
            path = dump(d, "a.jsonl", prompts, [[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
            losses, _ = quality_pair.load(path)
            self.assertEqual(losses.kind, "logits")
            self.assertEqual(sorted(losses.rows), [(0, 1), (0, 2)])


class OpenAIDriver(unittest.TestCase):
    def test_vllm_style_prompt_logprobs_become_a_dump(self):
        ids = [5, 1, 2]
        table = {1: [(1, -0.1), (0, -2.5), (3, -3.0)], 2: [(0, -0.2), (2, -1.9), (3, -4.0)]}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["prompt"] == ids and body["prompt_logprobs"] == 2
                rows = [None]
                for p in (1, 2):
                    entry = {str(i): {"logprob": v, "rank": r + 1}
                             for r, (i, v) in enumerate(table[p][:2])}
                    target = next((r, v) for r, (i, v) in enumerate(table[p]) if i == ids[p])
                    entry[str(ids[p])] = {"logprob": target[1], "rank": target[0] + 1}
                    rows.append(entry)
                raw = json.dumps({"choices": [{"prompt_logprobs": rows}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                prompts = write_prompts(d, [("a", ids)])
                out = pathlib.Path(d) / "o.jsonl"
                rc = logits.main(["openai", "--base", f"http://127.0.0.1:{server.server_port}",
                                  "--model", "m", "--prompts", str(prompts), "--top-k", "2",
                                  "--engine", "vllm", "--engine-pin", "v", "--checkpoint", "c",
                                  "--out", str(out)])
                self.assertEqual(rc, 0)
                result = logits.Dump(str(out))
                self.assertEqual(result.rows[(0, 1)]["argmax"], 1)
                self.assertAlmostEqual(result.rows[(0, 1)]["nll"], 0.1)
                self.assertEqual(result.rows[(0, 2)]["argmax"], 0)
                self.assertAlmostEqual(result.rows[(0, 2)]["nll"], 1.9)
                self.assertEqual(len(result.rows[(0, 2)]["top"]), 2)
        finally:
            server.shutdown()
            server.server_close()


class Golden(unittest.TestCase):
    def archive(self, root, files):
        directory = pathlib.Path(root) / f"org/model@{COMMIT}"
        directory.mkdir(parents=True)
        entries = []
        for name, data in files.items():
            (directory / name).write_bytes(data)
            import hashlib
            entries.append({"path": name, "size": len(data), "present": True,
                            "sha256": hashlib.sha256(data).hexdigest()})
        (directory / "llmp-archive.json").write_text(json.dumps(
            {"format": "llmp-archive-checkpoint", "repo": "org/model", "commit": COMMIT,
             "files": entries}))
        return directory

    def test_provenance_records_archive_files_and_outputs(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as out:
            self.archive(root, {"w.bin": b"weights", "c.json": b"{}"})
            record = golden.archive_files(root, f"org/model@{COMMIT}", ["w.bin", "c.json"],
                                          verify_bytes=("c.json",))
            (pathlib.Path(out) / "g.json").write_text("{}")
            path = golden.write_provenance(out, generator="tools/reference/x_y.py",
                                           command="x_y.sh OUT", image=IMAGE, source_pin="up@1",
                                           checkpoints=[record], outputs=["g.json"], host="h")
            body = json.loads(path.read_text())
            self.assertEqual(body["format"], "llmp-golden-provenance/1")
            self.assertEqual([f["path"] for f in body["checkpoints"][0]["files"]],
                             ["c.json", "w.bin"])
            self.assertEqual(body["outputs"]["g.json"]["bytes"], 2)

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as out:
            directory = self.archive(root, {"w.bin": b"weights"})
            with self.assertRaises(golden.GoldenError):
                golden.archive_files(root, f"org/model@{COMMIT}", ["absent.bin"])
            (directory / "w.bin").write_bytes(b"short")
            with self.assertRaises(golden.GoldenError):
                golden.archive_files(root, f"org/model@{COMMIT}", ["w.bin"])
            with self.assertRaises(golden.GoldenError):
                golden.split_revision("org/model@main")
            with self.assertRaises(golden.GoldenError):
                golden.write_provenance(out, generator="tools/reference/x.py", command="c",
                                        image="example/ref:latest", source_pin="p",
                                        checkpoints=[], outputs=[])


class KldAndDomains(unittest.TestCase):
    def test_identical_dumps_have_zero_kld_and_domain_slices(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("c0", [0, 1, 2], "code"), ("p0", [2, 1, 0], "prose")])
            rows = [
                [[3.0, 1.0, 0.5, 0.0], [0.0, 2.5, 1.0, 0.5]],
                [[0.1, 2.0, 3.0, 0.0], [2.5, 0.5, 0.2, 0.1]],
            ]
            a = dump(d, "a.jsonl", prompts, rows, top_k=4)
            b = dump(d, "b.jsonl", prompts, rows, top_k=4)
            report_path = pathlib.Path(d) / "report.json"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = logits.main([
                    "compare", "--candidate", a, "--reference", b,
                    "--prompts", str(prompts),
                    "--bounds", bounds(d, max_mean_kld_nats=1e-9, max_domain_kld_nats=1e-9,
                                       max_domain_abs_ppl_delta_pct=0.0,
                                       min_domain_top1_agreement=1.0),
                    "--report", str(report_path),
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(report_path.read_text())
            self.assertAlmostEqual(rep["result"]["mean_kld_nats"], 0.0, places=9)
            self.assertAlmostEqual(rep["result"]["mean_kld_ref_mass"], 1.0, places=9)
            self.assertEqual(sorted(rep["result"]["domains"]), ["code", "prose"])
            self.assertAlmostEqual(rep["result"]["domains"]["code"]["mean_kld_nats"], 0.0, places=9)

    def test_shifted_domain_fails_domain_kld_bound(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("c0", [0, 1, 2], "code"), ("p0", [2, 1, 0], "prose")])
            ref_rows = [
                [[4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]],
                [[0.0, 0.0, 4.0, 0.0], [4.0, 0.0, 0.0, 0.0]],
            ]
            cand_rows = [
                [[4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]],  # code matches exactly
                [[0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0]],  # prose shifted hard
            ]
            a = dump(d, "a.jsonl", prompts, cand_rows, top_k=4)
            b = dump(d, "b.jsonl", prompts, ref_rows, top_k=4)
            report_path = pathlib.Path(d) / "report.json"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = logits.main([
                    "compare", "--candidate", a, "--reference", b,
                    "--prompts", str(prompts),
                    "--bounds", bounds(d, max_domain_kld_nats=0.05),
                    "--report", str(report_path),
                ])
            self.assertEqual(rc, 1)
            rep = json.loads(report_path.read_text())
            self.assertAlmostEqual(rep["result"]["domains"]["code"]["mean_kld_nats"], 0.0, places=9)
            self.assertGreater(rep["result"]["domains"]["prose"]["mean_kld_nats"], 1.0)

    def test_domain_bound_without_prompts_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("c0", [0, 1, 2], "code")])
            rows = [[[3.0, 1.0, 0.5, 0.0], [0.0, 2.5, 1.0, 0.5]]]
            a = dump(d, "a.jsonl", prompts, rows, top_k=4)
            b = dump(d, "b.jsonl", prompts, rows, top_k=4)
            rc, _ = run_compare(a, b, bounds(d, max_domain_kld_nats=0.1), d)
            self.assertEqual(rc, 2)

    def test_position_kld_preserves_tail_mass_when_cand_has_fewer_entries(self):
        # ref has 0.5 + 0.3 = 0.8 (tail 0.2), cand has 0.9 (tail 0.1).
        # Tail bucket must not collapse to 1e-12.
        kld, mass = logits.position_kld(
            [[1, math.log(0.5)], [2, math.log(0.3)]],
            [[1, math.log(0.9)]],
        )
        self.assertAlmostEqual(mass, 0.8, places=9)
        self.assertGreater(kld, 0.0)
        self.assertLess(kld, 1.5)

    def test_partial_domain_tagging_refused_under_domain_bound(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = write_prompts(d, [("c0", [0, 1, 2], "code"), ("u0", [2, 1, 0])])
            rows = [
                [[3.0, 1.0, 0.5, 0.0], [0.0, 2.5, 1.0, 0.5]],
                [[0.1, 2.0, 3.0, 0.0], [2.5, 0.5, 0.2, 0.1]],
            ]
            a = dump(d, "a.jsonl", prompts, rows, top_k=4)
            b = dump(d, "b.jsonl", prompts, rows, top_k=4)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = logits.main([
                    "compare", "--candidate", a, "--reference", b,
                    "--prompts", str(prompts),
                    "--bounds", bounds(d, max_domain_kld_nats=0.1),
                ])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
