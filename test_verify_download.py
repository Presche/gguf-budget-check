import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify_download as verifier


def entry(path, data, *, checksum=True):
    return {"path": path, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest() if checksum else None}


def manifest(*files):
    return {"schema_version": 1, "repo_id": "demo/model", "revision": "12" * 20, "files": list(files)}


class VerifyDownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "local"
        self.root.mkdir()

    def put(self, name, blob):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        return path

    def test_checks_selected_files_independently_without_directory_listing(self):
        blob = b"0123456789" * 80000
        self.put("parts/one.gguf", blob)
        self.put("two.gguf", b"abc")
        self.put("extra.gguf", b"unselected")
        expected = manifest(entry("two.gguf", b"xyz", checksum=False), entry("parts/one.gguf", blob))
        with patch.object(os, "scandir", side_effect=AssertionError("unexpected listing")):
            result = verifier.verify_download(expected, self.root)
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual([row["status"] for row in result["files"]], ["match", "size-only"])
        self.assertEqual(result["counts"]["match"], 1)
        self.assertEqual(result["counts"]["size-only"], 1)
        self.assertEqual(result["files"][0]["actual_bytes"], len(blob))
        self.assertNotIn("unselected", json.dumps(result))
        self.assertNotIn(str(self.base), json.dumps(result))
        self.assertEqual((self.root / "parts/one.gguf").read_bytes(), blob)

    def test_same_length_wrong_digest_and_missing_file_report_one(self):
        self.put("a.gguf", b"bar")
        result = verifier.verify_download(manifest(entry("a.gguf", b"foo"), entry("missing/b.gguf", b"x")), self.root)
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual([row["status"] for row in result["files"]], ["digest-mismatch", "missing"])
        self.assertIsNone(result["files"][1]["actual_bytes"])

    def test_does_not_hash_file_of_wrong_size_or_missing_digest(self):
        self.put("a.gguf", b"wrong size")
        self.put("b.gguf", b"b")
        with patch.object(verifier, "_hash", side_effect=AssertionError("unexpected content read")):
            result = verifier.verify_download(manifest(entry("a.gguf", b"a"), entry("b.gguf", b"b", checksum=False)), self.root)
        self.assertEqual([row["status"] for row in result["files"]], ["wrong-size", "size-only"])
        self.assertEqual(result["files"][0]["actual_bytes"], 10)
        self.assertEqual(result["exit_code"], 1)

    def test_rejects_unsafe_manifest_before_opening_a_file(self):
        for bad in ("../escape.gguf", "/private/escape.gguf", "C:/outside.gguf", "a:b.gguf", "NUL.gguf", "a\\b.gguf"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                verifier.verify_download(manifest(entry(bad, b"a")), self.root)
        for paths in [("Foo.gguf", "foo.gguf"), ("Model/a.gguf", "model/b.gguf")]:
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                verifier.verify_download(manifest(*(entry(p, b"a") for p in paths)), self.root)

    def test_invalid_root_and_nonregular_selected_entry(self):
        path = self.put("plain.gguf", b"a")
        data = manifest(entry("directory.gguf", b"a"), entry("missing.gguf", b"x"))
        for invalid in [path, self.base / "absent"]:
            with self.subTest(invalid=invalid.name), self.assertRaises(ValueError) as error:
                verifier.verify_download(data, invalid)
            self.assertNotIn(str(self.base), str(error.exception))
        (self.root / "directory.gguf").mkdir()
        result = verifier.verify_download(data, self.root)
        self.assertEqual(result["counts"]["unsafe-path"], 1)
        self.assertEqual(result["counts"]["missing"], 1)
        self.assertEqual(result["exit_code"], 2)

    def test_modification_during_hash_is_reported_even_if_initial_hash_matched(self):
        path = self.put("file.gguf", b"000")
        original = verifier._hash

        def touch_after_hash(fd, size):
            digest = original(fd, size)
            before = path.stat()
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 4_000_000_000))
            return digest

        with patch.object(verifier, "_hash", side_effect=touch_after_hash):
            result = verifier.verify_download(manifest(entry("file.gguf", b"000")), self.root)
        self.assertEqual(result["counts"]["changed"], 1)
        self.assertEqual(result["exit_code"], 2)

    def test_read_error_is_sanitized_and_other_files_still_contribute(self):
        self.put("a.gguf", b"a")
        self.put("b.gguf", b"b")
        with patch.object(verifier, "_hash", side_effect=PermissionError("private-path-and-error")):
            result = verifier.verify_download(manifest(entry("a.gguf", b"a"), entry("b.gguf", b"b", checksum=False)), self.root)
        self.assertEqual([row["status"] for row in result["files"]], ["unreadable", "size-only"])
        self.assertNotIn("private-path-and-error", json.dumps(result))
        self.assertEqual(result["exit_code"], 2)

    def test_file_that_disappears_after_stat_is_a_changed_input(self):
        self.put("a.gguf", b"a")
        original_open = os.open

        def gone_at_open(path, flags, *args, **kwargs):
            if Path(path).name == "a.gguf":
                raise FileNotFoundError
            return original_open(path, flags, *args, **kwargs)

        with patch.object(os, "open", side_effect=gone_at_open):
            result = verifier.verify_download(manifest(entry("a.gguf", b"a")), self.root)
        self.assertEqual(result["files"][0]["status"], "changed")
        self.assertEqual(result["exit_code"], 2)

    def test_linked_root_parent_and_leaf_are_rejected_without_hashing(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "target.gguf").write_bytes(b"x")
        try:
            (self.root / "linked").symlink_to(outside, target_is_directory=True)
            (self.root / "leaf.gguf").symlink_to(outside / "target.gguf")
        except OSError as error:
            self.skipTest("Cannot create a symbolic link here: " + str(error.errno))
        with patch.object(verifier, "_hash", side_effect=AssertionError("read through link")):
            result = verifier.verify_download(manifest(entry("linked/target.gguf", b"x"), entry("leaf.gguf", b"x")), self.root)
            with self.assertRaises(ValueError):
                verifier.verify_download(manifest(entry("target.gguf", b"x")), self.root / "linked")
        self.assertEqual(result["counts"]["unsafe-path"], 2)
        self.assertEqual(result["exit_code"], 2)


if __name__ == "__main__":
    unittest.main()
