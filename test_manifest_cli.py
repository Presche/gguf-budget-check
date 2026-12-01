import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CLI = Path(__file__).resolve().with_name("gguf_budget.py")
PART_ONE = "Q6/Tiny-Q6-00001-of-00002.gguf"
PART_TWO = "Q6/Tiny-Q6-00002-of-00002.gguf"
PROJECTOR = "projectors/mmproj-Tiny.gguf"


def run_cli(*args):
    return subprocess.run([sys.executable, str(CLI), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", timeout=20)


class ManifestCommandTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "download"
        self.metadata = self.root / "metadata.json"
        self.manifest = self.root / "chosen.json"
        self.data = {PART_ONE: b"weight one", PART_TWO: b"weight two", PROJECTOR: b"projector"}
        siblings = []
        for path, data in self.data.items():
            entry = {"rfilename": path, "size": len(data)}
            if path != PROJECTOR:
                entry["lfs"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            siblings.append(entry)
            file = self.directory / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        siblings.append({"rfilename": "Other-Q8.gguf", "size": 10})
        self.metadata.write_text(json.dumps({"id": "test/tiny", "sha": "a" * 40, "siblings": siblings}),
                                 encoding="utf-8")

    def plan(self, *extra):
        return run_cli("plan", "--metadata", self.metadata, "--free-gib", "0", "--manifest", self.manifest,
                       "--choose", PART_ONE, "--include-aux", PROJECTOR, *extra)

    def verify(self):
        return run_cli("verify", "--manifest", self.manifest, "--directory", self.directory)

    def test_round_trip_hashed_shards_and_size_only_projector(self):
        html = self.root / "selection.html"
        result = self.plan("--html", html)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(PART_TWO, html.read_text(encoding="utf-8"))
        plan = json.loads(result.stdout)
        choice = next(row for row in plan["candidates"] if row["kind"] == "sharded")
        self.assertEqual(choice["shortfall_bytes"], len(self.data[PART_ONE]) + len(self.data[PART_TWO]))
        self.assertEqual(json.loads(self.manifest.read_text(encoding="utf-8")), {
            "schema_version": 1, "repo_id": "test/tiny", "revision": "a" * 40,
            "files": [{"path": name, "size_bytes": len(data),
                       "sha256": None if name == PROJECTOR else hashlib.sha256(data).hexdigest()}
                      for name, data in sorted(self.data.items())],
        })
        verified = self.verify()
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertNotIn(str(self.directory), verified.stdout)
        report = json.loads(verified.stdout)
        self.assertEqual({row["path"]: row["status"] for row in report["files"]}, {
            PART_ONE: "match", PART_TWO: "match", PROJECTOR: "size-only",
        })
        self.assertEqual((report["counts"]["match"], report["counts"]["size-only"]), (2, 1))

    def test_same_length_wrong_content_and_missing_part(self):
        self.assertEqual(self.plan().returncode, 0)
        changed = self.directory / PART_ONE
        changed.write_bytes(b"x" * len(self.data[PART_ONE]))
        (self.directory / PART_TWO).unlink()
        verified = self.verify()
        self.assertEqual(verified.returncode, 1, verified.stderr)
        report = json.loads(verified.stdout)
        self.assertEqual({row["path"]: row["status"] for row in report["files"]}, {
            PART_ONE: "digest-mismatch", PART_TWO: "missing", PROJECTOR: "size-only",
        })
        self.assertEqual(changed.read_bytes(), b"x" * len(self.data[PART_ONE]))
        self.assertFalse((self.directory / PART_TWO).exists())

    def test_existing_manifest_is_preserved_and_secondary_output_is_not_left_behind(self):
        self.manifest.write_bytes(b"existing")
        html = self.root / "candidate.html"
        result = self.plan("--html", html)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.manifest.read_bytes(), b"existing")
        self.assertFalse(html.exists())
        self.manifest.unlink()
        html.write_bytes(b"previous report")
        result = self.plan("--html", html)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(html.read_bytes(), b"previous report")
        self.assertFalse(self.manifest.exists())

    def test_invalid_selection_and_untrusted_manifest_exit_two(self):
        invalid = run_cli("plan", "--metadata", self.metadata, "--free-gib", "0",
                          "--manifest", self.manifest, "--choose", PART_TWO)
        self.assertEqual(invalid.returncode, 2)
        self.assertFalse(self.manifest.exists())
        self.assertEqual(self.plan().returncode, 0)
        payload = json.loads(self.manifest.read_text(encoding="utf-8"))
        payload["files"][0]["path"] = "../metadata.json"
        self.manifest.write_text(json.dumps(payload), encoding="utf-8")
        invalid = self.verify()
        self.assertEqual(invalid.returncode, 2, invalid.stderr)
        self.assertNotIn("Traceback", invalid.stderr)
