import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import gguf_budget as budget
from demo import create_demo, split_metadata, string, write_gguf
from scripts import verify_public_model


HERE = Path(__file__).resolve().parent


class BudgetTests(unittest.TestCase):
    def setUp(self):
        fixture_dir = tempfile.TemporaryDirectory()
        self.addCleanup(fixture_dir.cleanup)
        self.directory = Path(fixture_dir.name)
        create_demo(self.directory)
        self.baseline = sorted(self.directory.glob("baseline-*.gguf"))
        self.regression = sorted(self.directory.glob("regression-*.gguf"))
        self.inspect_report = self.directory / "baseline.json"

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(HERE / "gguf_budget.py"), *map(str, args)],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )

    def test_actual_file_bytes_and_payload_are_distinct(self):
        report = budget.inspect(self.baseline[::-1])
        self.assertEqual(report["artifact_bytes"], sum(path.stat().st_size for path in self.baseline))
        self.assertEqual(report["tensor_payload_bytes"], 352)
        self.assertEqual(report["tensor_elements"], 528)
        self.assertEqual(report["tensor_payload_bpw"], 5.333333)
        self.assertEqual(report["non_tensor_bytes"], report["artifact_bytes"] - 352)
        self.assertEqual(report["architecture"], "llama")
        self.assertEqual(report["shards"][0]["name"], self.baseline[0].name)
        self.assertEqual(report["payload_bytes_by_type"], {"Q4_K": 288, "F32": 64})

    def test_cli_detects_regression_and_keeps_per_tensor_delta(self):
        result = self.run_cli("inspect", "--output", self.inspect_report, *self.baseline)
        self.assertEqual(result.returncode, 0, result.stderr)
        options = "check", "--policy", HERE / "example-policy.json", "--baseline", self.inspect_report
        good = self.run_cli(*options, *self.baseline)
        bad = self.run_cli(*options, *self.regression)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertTrue(json.loads(good.stdout)["passed"])
        self.assertEqual(bad.returncode, 1, bad.stderr)
        report = json.loads(bad.stdout)
        self.assertEqual({entry["kind"] for entry in report["failures"]}, {"artifact_bytes", "tensor_payload_bpw"})
        self.assertEqual(report["baseline_changes"], [{
            "kind": "type_changed", "tensor": "blk.0.attn_q.weight", "before": "Q4_K", "after": "Q6_K",
        }])

    def test_missing_and_duplicate_shards_are_errors(self):
        with self.assertRaisesRegex(budget.InputError, "missing shard indexes: 1"):
            budget.inspect(self.baseline[:1])
        with self.assertRaisesRegex(budget.InputError, "duplicate shard index"):
            budget.inspect([self.baseline[0]] * 2)

    def test_inconsistent_tensor_count_and_duplicate_tensor_names(self):
        other = self.directory / "other.gguf"
        duplicate_tensor = [("blk.0.attn_q.weight", (16,), 0, 64)]
        write_gguf(other, duplicate_tensor, split_metadata(1, tensors=3))
        with self.assertRaisesRegex(budget.InputError, "split.tensors.count"):
            budget.inspect([self.baseline[0], other])
        write_gguf(other, duplicate_tensor, split_metadata(1))
        with self.assertRaisesRegex(budget.InputError, "duplicate tensor name"):
            budget.inspect([self.baseline[0], other])

    def test_first_shard_aligns_other_shards(self):
        first = self.directory / "aligned-first.gguf"
        second = self.directory / "aligned-second.gguf"
        write_gguf(first, [], [
            ("general.alignment", 4, struct.pack("<I", 128)),
            *split_metadata(0, tensors=1),
        ], alignment=128)
        write_gguf(second, [("weight", (32,), 2, 18)], split_metadata(1, tensors=1), alignment=128)
        self.assertEqual(budget.inspect([second, first])["tensor_payload_bytes"], 18)

    def test_unsupported_type_and_truncation_exit_2(self):
        original = self.baseline[0]
        original.write_bytes(original.read_bytes()[:-1])
        bad = self.run_cli("inspect", *self.baseline)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("payload extends beyond the file", bad.stderr)
        self.assertEqual(bad.stdout, "")
        other = self.directory / "unsupported.gguf"
        write_gguf(other, [("weight", (32,), 99, 1)])
        bad = self.run_cli("inspect", other)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("unsupported GGML tensor type ID 99", bad.stderr)

    def test_quantized_first_dimension_must_fit_a_block(self):
        other = self.directory / "invalid-row.gguf"
        write_gguf(other, [("weight", (16, 2), 2, 18)])
        with self.assertRaisesRegex(budget.InputError, "first dimension"):
            budget.inspect([other])

    def test_payload_limit_is_exact_at_rounded_boundary(self):
        policy_path = self.directory / "policy.json"
        policy_path.write_text('{"schema_version":1,"max_tensor_payload_bpw":5.333333}', encoding="utf-8")
        report = budget.check(budget.inspect(self.baseline), budget.load_policy(policy_path))
        self.assertFalse(report["passed"])
        self.assertEqual(report["failures"][0]["kind"], "tensor_payload_bpw")

    def test_shape_drift_and_missing_type_pin_fail(self):
        other = self.directory / "changed.gguf"
        write_gguf(other, [("blk.0.attn_q.weight", (256,), 12, 144)], [
            ("general.architecture", 8, string("llama")),
        ])
        before, after = budget.inspect(self.baseline), budget.inspect([other])
        report = budget.check(after, {"required_tensor_types": {"output_norm.weight": "F32"}}, before)
        self.assertEqual({entry["kind"] for entry in report["failures"]}, {
            "tensor_type", "shape_changed", "tensor_removed",
        })

    def test_large_array_is_bounded_and_valid_nested_value_is_skipped(self):
        other = self.directory / "with-array.gguf"
        tokens = struct.pack("<IQ", 8, 1) + string("token")
        tensor = [("weight", (32,), 2, 18)]
        write_gguf(other, tensor, [("demo.array", 9, struct.pack("<IQ", 9, 1) + tokens)])
        self.assertEqual(budget.inspect([other])["tensor_payload_bytes"], 18)
        write_gguf(other, tensor, [("demo.array", 9, struct.pack("<IQ", 8, budget.MAX_ARRAY_ITEMS + 1))])
        with self.assertRaisesRegex(budget.InputError, "array item limit"):
            budget.inspect([other])

    def test_invalid_contract_and_preserve_input(self):
        policy_path = self.directory / "policy.json"
        policy_path.write_text('{"schema_version":1,"max_artifact_bytes":123,"max_artifact_bytes":456}', encoding="utf-8")
        with self.assertRaisesRegex(budget.InputError, "duplicate object keys"):
            budget.load_policy(policy_path)
        original = self.baseline[0].read_bytes()
        with contextlib.redirect_stderr(io.StringIO()):
            status = budget.main(["inspect", "--output", str(self.baseline[0]), *map(str, self.baseline)])
        self.assertEqual(status, 2)
        self.assertEqual(self.baseline[0].read_bytes(), original)

    def test_public_model_smoke_checks_cli_budget_boundary_after_verified_hash(self):
        model = self.directory / "smoke-input.gguf"
        write_gguf(model, [("weight", (32,), 2, 18)], [("general.architecture", 8, string("llama"))])
        data = model.read_bytes()
        with patch.object(verify_public_model, "MODEL_BYTES", len(data)):
            with patch.object(verify_public_model, "MODEL_SHA256", hashlib.sha256(data).hexdigest()):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    status = verify_public_model.main(["--model", str(model)])
                self.assertEqual(status, 0)
                report = json.loads(output.getvalue())
                self.assertEqual(report["tensor_count"], 1)
                self.assertEqual(report["at_exact_size_exit"], 0)
                self.assertEqual(report["one_byte_under_exit"], 1)
            with patch.object(verify_public_model, "smoke") as inspector:
                with contextlib.redirect_stderr(io.StringIO()) as output:
                    status = verify_public_model.main(["--model", str(model)])
                self.assertEqual(status, 2)
                self.assertIn("SHA-256 mismatch", output.getvalue())
                inspector.assert_not_called()


if __name__ == "__main__":
    unittest.main()
