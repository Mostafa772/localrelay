"""Tests for the job set runner. Run: python -m unittest discover tests"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evals"), str(ROOT / "tests")]

import run as evals  # noqa: E402
from sources import list_inputs  # noqa: E402
from test_relay import FakeLLM  # noqa: E402

GOOD_TESTS = """
import unittest
from pricing import *

class T(unittest.TestCase):
    def test_all(self):
        self.assertEqual([bulk_discount(q) for q in (0, 9, 10, 49, 50)], [0, 0, 0.05, 0.05, 0.12])
        self.assertEqual([shipping(4999), shipping(5000), shipping(4999, True)], [450, 0, 1350])
        self.assertEqual(line_total(100, 10), 950)
        self.assertEqual(order_total([]), 0)
"""


class EvalsTest(unittest.TestCase):
    def setUp(self):
        self.jobs = {j["id"]: j for j in json.loads((ROOT / "evals/jobs.json").read_text(encoding="utf-8"))}

    def test_generated_tests_are_scored(self):
        checks = {c["type"]: c for c in self.jobs["tests"]["checks"]}
        weak = GOOD_TESTS.replace("4999, True", "5000, True").replace("1350", "900")
        wrong = GOOD_TESTS.replace("950", "951")
        empty = "import unittest\n"
        for code, passes, catches in ((GOOD_TESTS, True, True), (weak, True, False), (wrong, False, False), (empty, False, False)):
            files = {"test_pricing.py": code}
            self.assertIs(evals.check(checks["tests_pass"], files, True), passes)
            self.assertIs(evals.check(checks["tests_catch"], files, True), catches)
        self.assertIsNone(evals.check(checks["tests_pass"], {"test_pricing.py": GOOD_TESTS}, False))

    def test_inputs_exist_and_one_file_per_folder_needs_splitting(self):
        for job in self.jobs.values():
            if job.get("input"):
                self.assertTrue(list_inputs(ROOT / "evals" / job["input"]), job["id"])
        for name in ("code/reports.py", "notes/neighbourhood-meeting.md"):
            self.assertGreater(len((ROOT / "evals/inputs" / name).read_text(encoding="utf-8")), 6000)

    def test_full_run_and_rerun(self):
        article = "# Title\n\n" + "word " * 500 + "\n\n- check\n"
        plan = {"tasks": [{"id": "a", "output_file": "article.md", "prompt": "write"}]}
        cloud = FakeLLM(lambda p: json.dumps(plan) if "JSON schema" in p else f"=== FILE: article.md ===\n{article}=== END FILE ===")
        local = FakeLLM(lambda p: "# Title\n\ntoo short")
        self.addCleanup(cloud.close)
        self.addCleanup(local.close)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, str(ROOT / "evals/run.py"), "--only", "writing", "--output", tmp, "--cloud-url", cloud.url,
                   "--cloud-key-env", "TESTKEY", "--local-api", local.url, "--no-keep-awake"]
            env = {**os.environ, "TESTKEY": "x", "no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1", "PYTHONUTF8": "1"}
            for _ in range(2):
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertEqual((len(cloud.prompts), len(local.prompts)), (2, 1))  # the second run repeats nothing
            self.assertIn("| Write an article | relay | 1/3 |", r.stdout)
            self.assertIn("| Write an article | direct | 3/3 |", r.stdout)


if __name__ == "__main__":
    unittest.main()
