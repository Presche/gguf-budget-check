import copy
import json
import unittest

from download_manifest import build_manifest, validate_manifest
from download_plan import MAX_BYTES, MAX_SIBLINGS, plan_downloads


SHA = "AB" * 32
REV = "EF" * 20


def listing(entries, *, sha=REV):
    return plan_downloads({"id": "org/m", "sha": sha, "siblings": entries}, 1)


def file(path, size=12, digest=None):
    return {"path": path, "size_bytes": size, "sha256": digest}


def manifest(*files):
    return {"schema_version": 1, "repo_id": "org/m", "revision": REV, "files": list(files)}


class DownloadManifestTests(unittest.TestCase):
    def test_selects_exact_file_paths_for_primary_and_optional_auxiliary(self):
        entries = [
            {"rfilename": "M-00002-of-00002.gguf", "lfs": {"size": 3, "sha256": SHA}},
            {"rfilename": "M.gguf", "size": 7, "blobId": "1" * 64},
            {"rfilename": "M-00001-of-00002.gguf", "size": 6},
            {"rfilename": "extras/mmproj-Q8.gguf", "size": 5, "lfs": {"size": 5, "sha256": "F" * 64}},
        ]
        plan = listing(entries)
        single = build_manifest(plan, "M.gguf")
        self.assertEqual(single["files"], [file("M.gguf", 7, None)])
        result = build_manifest(plan, "M-00001-of-00002.gguf", ["extras/mmproj-Q8.gguf"])
        self.assertEqual(result, {"schema_version": 1, "repo_id": "org/m", "revision": REV.lower(), "files": [
            file("M-00001-of-00002.gguf", 6), file("M-00002-of-00002.gguf", 3, SHA.lower()),
            file("extras/mmproj-Q8.gguf", 5, "f" * 64)]})
        self.assertEqual(result, validate_manifest(json.loads(json.dumps(result))))
        for primary, aux in [("M-00002-of-00002.gguf", []), ("missing.gguf", []),
                             ("extras/mmproj-Q8.gguf", []), ("M.gguf", ["M.gguf"]),
                             ("M.gguf", ["extras/mmproj-Q8.gguf"] * 2)]:
            with self.subTest(primary=primary, aux=aux), self.assertRaises(ValueError):
                build_manifest(plan, primary, aux)

    def test_malformed_supplied_hash_cannot_be_downgraded_to_size_only(self):
        for digest in ("", "A" * 63, "X" * 64, "sha256:" + SHA, 42, None):
            result = listing([{"rfilename": "M.gguf", "lfs": {"size": 4, "sha256": digest}}])
            row = result["candidates"][0]
            with self.subTest(digest=digest):
                self.assertIn("invalid_sha256", row["issues"])
                self.assertNotIn("sha256", row["files"][0])
                with self.assertRaises(ValueError):
                    build_manifest(result, "M.gguf")
        entries = [{"rfilename": "M.gguf", "size": 20, "lfs": {"size": 2, "sha256": SHA}},
                   {"rfilename": "N-00001-of-00002.gguf", "size": 5}]
        incomplete = listing(entries)
        self.assertNotIn("sha256", incomplete["candidates"][0]["files"][0])
        for first in ("M.gguf", "N-00001-of-00002.gguf"):
            with self.assertRaises(ValueError):
                build_manifest(incomplete, first)

    def test_schema_normalizes_exact_values_without_changing_input(self):
        data = manifest(file("Z.gguf", MAX_BYTES, SHA), file("d/One.gguf"))
        original = copy.deepcopy(data)
        result = validate_manifest(data)
        self.assertEqual(result["revision"], REV.lower())
        self.assertEqual(result["files"][0], file("Z.gguf", MAX_BYTES, SHA.lower()))
        self.assertEqual(data, original)
        data["revision"] = None
        self.assertIsNone(validate_manifest(data)["revision"])

    def test_rejects_schema_errors_and_untrusted_values(self):
        base = manifest(file("M.gguf"))
        mutations = [
            {"unknown": True}, {"schema_version": True}, {"schema_version": 2}, {"schema_version": 1.0},
            {"repo_id": "org/m/../../../extra"}, {"revision": "main"}, {"files": []},
            {"files": [None] * (MAX_SIBLINGS + 1)}, {"files": [{"path": "M.gguf", "size_bytes": 1}]},
            {"files": [dict(file("M.gguf"), url="https://example.org")]},
            {"files": [file("M.gguf", size=True)]}, {"files": [file("M.gguf", size=0)]},
            {"files": [file("M.gguf", size=MAX_BYTES + 1)]}, {"files": [file("M.gguf", digest="junk")]},
        ]
        for index, mutation in enumerate(mutations):
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_manifest({**base, **mutation})

    def test_files_do_not_escape_alias_or_collide_in_a_portable_directory(self):
        for path in ("../M.gguf", "a//M.gguf", "C:/M.gguf", "/M.gguf", "x\\M.gguf", "x./M.gguf",
                     "x /M.gguf", "M?.gguf", "M|.gguf", "CON.gguf", "aux /M.gguf",
                     "conin$.GGUF", "LPT².foo/M.gguf", "a\u202eb.gguf", "other.data"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_manifest(manifest(file(path)))
        for first, second in (("A.gguf", "A.gguf"), ("a.gguf", "A.gguf"), ("FILE.gguf", "FILE.gguf/M.gguf"),
                              ("A/1.gguf", "a/2.gguf"), ("café.gguf", "cafe\u0301.gguf")):
            with self.subTest(first=first, second=second), self.assertRaises(ValueError):
                validate_manifest(manifest(file(first), file(second)))


if __name__ == "__main__":
    unittest.main()
