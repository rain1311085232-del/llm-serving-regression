import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from regression import Metrics, capture, digest, gate, normalize, p95, read_pairs, report, run_path, workload, write_json


class RegressionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.plan_file = self.root / "study.json"
        self.plan = {
            "schema": 1, "title": "Illustrative fixture", "evidence": "fixture",
            "model": "tiny-model", "revision": "example", "engine": "test",
            "hardware": "fixture", "variants": {"baseline": "A", "candidate": "B"},
            "rates": [2], "requests": 4, "repeats": 2, "seed": 17,
            "short_max_tokens": 96, "long_min_tokens": 128,
            "gates": {"min_short_samples": 2, "short_p95_ms": 100,
                      "error_pct": 0, "min_output_tps_ratio": 0.95},
        }
        write_json(self.plan_file, self.plan)

    def write_run(self, variant, repeat, ttft, fingerprint="fixed"):
        write_json(run_path(self.root, 2, variant, repeat), {
            "study_sha256": digest(self.plan_file), "workload_sha256": fingerprint,
            "variant": variant, "rate": 2, "repeat": repeat, "duration_s": 1,
            "requests": [[32, 16, ttft, False], [300, 16, ttft, False],
                         [36, 16, ttft, False], [34, 16, ttft, False]],
        })

    def test_fixture_report_keeps_disagreement_inconclusive(self):
        for repeat, candidate_ttft in enumerate([95, 130], 1):
            self.write_run("baseline", repeat, 90)
            self.write_run("candidate", repeat, candidate_ttft)
        output = self.root / "report.md"
        self.assertFalse(report(self.plan_file, self.root, output))
        text = output.read_text(encoding="utf-8")
        self.assertIn("ILLUSTRATIVE FIXTURE", text)
        self.assertIn("FAIL (short-request P95 TTFT)", text)
        self.assertIn("2 req/s: INCONCLUSIVE", text)

    def test_workload_hash_mismatch_stops_comparison(self):
        self.write_run("baseline", 1, 90)
        self.write_run("candidate", 1, 95, "different")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            list(read_pairs(self.plan_file, self.root))

    def test_gate_reports_errors_even_when_tail_is_missing(self):
        before = Metrics(85, 3, 0, 100)
        after = Metrics(None, 0, 50, 0)
        self.assertEqual(gate(before, after, self.plan["gates"]), ("FAIL", "error rate"))

    def test_gate_needs_enough_successes_and_checks_relative_throughput(self):
        before = Metrics(85, 3, 0, 100)
        limits = self.plan["gates"]
        self.assertEqual(gate(before, Metrics(85, 1, 0, 100), limits)[0], "INCONCLUSIVE")
        self.assertEqual(gate(before, Metrics(85, 3, 0, 94), limits), ("FAIL", "output throughput"))

    def test_normalize_keeps_failures_and_drops_text(self):
        result = normalize({
            "model_id": "tiny-model", "request_rate": 2, "backend": "openai",
            "max_concurrency": None, "burstiness": 1, "duration": 2, "completed": 3,
            "input_lens": [32, 300, 36, 34], "output_lens": [16, 0, 16, 16],
            "ttfts": [0.09, 0.0, 0.08, 0.07], "errors": ["", "private detail", "", ""],
            "generated_texts": ["private body"],
        }, self.plan, 2)
        self.assertEqual(result["requests"][1], [300, 0, None, True])
        self.assertNotIn("private", json.dumps(result))

    def test_capture_rejects_a_client_default_that_overrides_output_lengths(self):
        self.plan_file.unlink()
        self.plan["evidence"] = "measured"
        write_json(self.plan_file, self.plan)
        dataset = self.root / "workload.jsonl"
        dataset.write_text('{"prompt":"example","output_tokens":16}\n' * 4, encoding="utf-8")

        def fake_client(command, check):
            self.assertTrue(check)
            offset = command.index("--custom-output-len")
            self.assertEqual(command[offset + 1], "-1")
            directory = Path(command[command.index("--result-dir") + 1])
            write_json(directory / "result.json", {
                "model_id": "tiny-model", "request_rate": 2, "backend": "openai",
                "max_concurrency": None, "burstiness": 1, "duration": 2, "completed": 4,
                "input_lens": [32, 300, 36, 34], "output_lens": [256] * 4,
                "ttfts": [0.09] * 4, "errors": [""] * 4,
            })

        with patch("regression.subprocess.run", side_effect=fake_client):
            with self.assertRaisesRegex(ValueError, "requested output-token counts"):
                capture(self.plan_file, dataset, self.root, "baseline", 2, 1,
                        "http://127.0.0.1:8765", "vllm", self.root)
        self.assertFalse(run_path(self.root, 2, "baseline", 1).exists())

    def test_workload_is_reproducible_and_p95_uses_nearest_rank(self):
        first, second = self.root / "a.jsonl", self.root / "b.jsonl"
        workload(first, 16, 17)
        workload(second, 16, 17)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(p95(range(1, 21)), 19)


if __name__ == "__main__":
    unittest.main()
