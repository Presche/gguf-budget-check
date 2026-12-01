import json
import unittest

from download_plan import MAX_BYTES, MAX_SIBLINGS, plan_downloads


def entry(path, size=12, **fields):
    return {"rfilename": path, "size": size, **fields}


def plan(*entries, free=100, reserve=0):
    return plan_downloads({"id": "org/model-GGUF", "sha": "A" * 40, "siblings": list(entries)},
                          free, reserve)


class DownloadPlanTests(unittest.TestCase):
    def test_separate_choices_are_sorted_and_use_full_relative_paths(self):
        members = [entry("q4/Model-00002-of-00002.gguf", 38),
                   entry("q4/Model-00001-of-00002.gguf", 12),
                   entry("q4/Model.gguf", 40), entry("q5/Model.gguf", 60), entry("README.md")]
        result = plan(*members, free=70, reserve=20)
        self.assertEqual(result, plan(*reversed(members), free=70, reserve=20))
        self.assertEqual(result["revision"], "a" * 40)
        self.assertEqual(result["usable_bytes"], 50)
        sharded, single, short = result["candidates"]
        self.assertEqual((sharded["name"], sharded["kind"]), ("q4/Model.gguf", "sharded"))
        self.assertEqual(sharded["files"], [
            {"path": "q4/Model-00001-of-00002.gguf", "size_bytes": 12},
            {"path": "q4/Model-00002-of-00002.gguf", "size_bytes": 38}])
        self.assertEqual((sharded["total_bytes"], sharded["remaining_bytes"]), (50, 0))
        self.assertEqual((sharded["expected_parts"], sharded["missing_parts"]), (2, 0))
        self.assertEqual(single["remaining_bytes"], 10)
        self.assertEqual((short["verdict"], short["shortfall_bytes"]), ("shortfall", 10))

    def test_partial_or_inconsistent_shards_have_no_byte_verdict(self):
        for paths, issue, missing in [
            (["M-00004-of-99999.gguf"], "missing_shards", 99_998),
            (["M-00001-of-00002.gguf", "M-00002-of-00003.gguf"], "conflicting_shard_counts", None),
            (["M-00001-of-00002.gguf"] * 2, "duplicate_shard", 1),
            (["M-00001-of-00002.gguf", "M-2-of-2.gguf"], "invalid_shard", None),
            (["M-00000-of-00001.gguf"], "invalid_shard", None),
            (["M-00001-of-00000.gguf"], "invalid_shard", None),
            (["M-00002-of-00001.gguf"], "invalid_shard", None),
            (["M-x-of-00002.gguf"], "invalid_shard", None),
            (["M-00001-OF-00001.gguf"], "invalid_shard", None),
        ]:
            with self.subTest(paths=paths):
                candidates = plan(*(entry(path) for path in paths))["candidates"]
                self.assertEqual(len(candidates), 1)
                row = candidates[0]
                self.assertIn(issue, row["issues"])
                self.assertEqual(row["kind"], "sharded")
                self.assertEqual(row["verdict"], "unknown")
                self.assertEqual(row["missing_parts"], missing)
                for field in ("total_bytes", "remaining_bytes", "shortfall_bytes"):
                    self.assertIsNone(row[field])

    def test_duplicate_records_are_not_counted_twice_or_silently_chosen(self):
        files = [entry("M.gguf", n) for n in (12, 14, 12)]
        row = plan(*files)["candidates"][0]
        self.assertEqual(row, plan(*reversed(files))["candidates"][0])
        self.assertEqual(row["issues"], ["conflicting_size", "duplicate_file"])
        self.assertEqual(row["files"], [{"path": "M.gguf", "size_bytes": None}])
        self.assertEqual(row["verdict"], "unknown")

    def test_lfs_content_size_must_be_known_and_consistent(self):
        for fields, size, issue in [
            ({"lfs": {"size": 15, "pointerSize": 130}}, 15, None),
            ({"size": 15, "lfs": {"size": 15}}, 15, None),
            ({"size": 130, "lfs": {"size": 15}}, None, "conflicting_size"),
            ({"size": 130, "lfs": {"pointerSize": 130}}, None, "unknown_size"),
            ({"size": "15", "lfs": {"size": 15}}, None, "invalid_size"),
            ({"size": 0}, None, "invalid_size"),
            ({"size": 1.0}, None, "invalid_size"),
            ({"size": True}, None, "invalid_size"),
            ({"size": MAX_BYTES + 1}, None, "invalid_size"),
            ({}, None, "unknown_size"),
        ]:
            with self.subTest(fields=fields):
                row = plan({"rfilename": "M.gguf", **fields})["candidates"][0]
                self.assertEqual(row["total_bytes"], size)
                self.assertEqual(row["issues"], [issue] if issue else [])
                self.assertEqual(row["verdict"], "unknown" if issue else "fits")

    def test_integer_math_and_reserve_shortfall(self):
        entries = [entry(f"M-{i:05}-of-00002.gguf", MAX_BYTES) for i in (1, 2)]
        result = plan(*entries, free=7, reserve=27)
        row = result["candidates"][0]
        self.assertEqual(row["total_bytes"], 2 * MAX_BYTES)
        self.assertEqual(row["shortfall_bytes"], 2 * MAX_BYTES + 20)
        self.assertEqual(result["usable_bytes"], 0)
        self.assertEqual(result, json.loads(json.dumps(result)))

    def test_auxiliary_candidates_keep_their_own_sizes_and_shards(self):
        result = plan(entry("Q4/M.gguf"), entry("MMProj-BF16.GGUF"), entry("adapters/Q4.gguf"),
                      entry("Q4/adapter_model-00001-of-00001.gguf"), entry("model-mmproj-f16.gguf"))
        self.assertEqual([i["name"] for i in result["candidates"]], ["Q4/M.gguf"])
        self.assertEqual(len(result["auxiliary"]), 4)
        self.assertTrue(all(i["total_bytes"] == 12 for i in result["auxiliary"]))

    def test_input_validation_and_output_allowlist(self):
        for path in (None, "", "a//b.gguf", "../b.gguf", "a/./b.gguf", "/b.gguf",
                     "a\\b.gguf", "C:/b.gguf", "a\x00b.gguf", "a\u202eb.gguf", "a\udc80b.gguf"):
            with self.subTest(path=repr(path)), self.assertRaises(ValueError):
                plan(entry(path))
        for count in (True, -1, "32", 2.5, MAX_BYTES + 1):
            with self.subTest(count=count), self.assertRaises(ValueError):
                plan(free=count)
            with self.subTest(count=count), self.assertRaises(ValueError):
                plan(reserve=count)
        with self.assertRaises(ValueError):
            plan_downloads({"id": "org/../secret", "siblings": []}, 1)
        with self.assertRaises(ValueError):
            plan_downloads({"id": "org/M", "siblings": [None] * (MAX_SIBLINGS + 1)}, 1)
        data = {"id": "M", "sha": "main", "cardData": "PRIVATE_MARKER", "siblings": [
            {"rfilename": "モデル/Model.gguf", "lfs": {"size": 12, "oid": "PRIVATE_MARKER"}}]}
        result = plan_downloads(data, 12)
        self.assertIsNone(result["revision"])
        self.assertNotIn("PRIVATE_MARKER", json.dumps(result))
        self.assertEqual(result["candidates"][0]["files"][0]["path"], "モデル/Model.gguf")


if __name__ == "__main__":
    unittest.main()
