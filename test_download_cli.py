import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / "examples" / "download-options.json"


def run_plan(*args):
    return subprocess.run([sys.executable, str(ROOT / "gguf_budget.py"), "plan", *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8")


class DownloadCommandTests(unittest.TestCase):
    def test_example_report_rebuilds_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.html"
            args = ("--metadata", EXAMPLE, "--free-gib", "10", "--reserve-gib", "2", "--html", output)
            result = run_plan(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(plan["usable_bytes"], 8 << 30)
            variants = {choice["name"]: choice for choice in plan["candidates"]}
            self.assertEqual(variants["Trail-7B-Q8_0.gguf"]["remaining_bytes"], 0)
            self.assertEqual(variants["F16/Trail-7B-F16.gguf"]["verdict"], "unknown")
            self.assertEqual(output.read_text(encoding="utf-8"),
                             (ROOT / "examples" / "download-planner.html").read_text(encoding="utf-8"))
            output.write_text("keep", encoding="utf-8")
            self.assertEqual(run_plan(*args).returncode, 2)
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")

    def test_budgets_round_conservatively_to_whole_bytes(self):
        result = run_plan("--metadata", EXAMPLE, "--free-gib", "1.000000001", "--reserve-gib", "0.000000001")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["free_bytes"], (1 << 30) + 1)
        self.assertEqual(plan["reserve_bytes"], 2)
        self.assertEqual(plan["usable_bytes"], (1 << 30) - 1)

    def test_invalid_options_and_broken_metadata_exit_two(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_bytes(b"not json")
            for args in [
                ("--metadata", path, "--free-gib", "1"),
                ("--metadata", EXAMPLE, "--free-gib", "-1"),
                ("--metadata", EXAMPLE, "--free-gib", "NaN"),
                ("--metadata", EXAMPLE, "--free-gib", "1", "--revision", "main"),
            ]:
                with self.subTest(args=args):
                    result = run_plan(*args)
                    self.assertEqual(result.returncode, 2)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertFalse(result.stdout)
