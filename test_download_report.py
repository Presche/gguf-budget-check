"""Exercise the same offline report delivered by the command-line planner."""

import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import unittest

from download_plan import plan_downloads
from download_report import render_download_report


class Document(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.attrs = {}
        self.rows = []
        self.script = []
        self.text = []
        self.in_script = False
        self.csp = None
        self.network_urls = []
        self.pickers = []
        self.members = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.attrs[attrs["id"]] = attrs
        if tag == "details":
            self.rows.append(attrs)
        if tag == "input" and attrs.get("class") == "pick-set":
            self.pickers.append(attrs)
        if tag == "tr" and "data-bytes" in attrs:
            self.members.append(attrs)
        if tag == "script":
            self.in_script = True
            self.script.append("")
        if attrs.get("http-equiv") == "Content-Security-Policy":
            self.csp = attrs["content"]
        for key in ("src", "href", "action"):
            if key in attrs:
                self.network_urls.append(attrs[key])

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False

    def handle_data(self, data):
        if self.in_script:
            self.script[-1] += data
        else:
            self.text.append(data)


def render(siblings, free, reserve=0, **extra):
    metadata = {"id": "publisher/example", "siblings": siblings, **extra}
    return Document(render_download_report(plan_downloads(metadata, free, reserve)))


class TestDownloadReport(unittest.TestCase):
    def test_no_script_view_contains_verdicts_and_individual_shards(self):
        gib = 2**30
        doc = render([
            {"rfilename": "Q4/model-00001-of-00002.gguf", "size": gib},
            {"rfilename": "Q4/model-00002-of-00002.gguf", "size": gib},
            {"rfilename": "Q8.gguf", "size": 2 * gib + 1},
            {"rfilename": "missing-00001-of-00002.gguf", "size": 13},
            {"rfilename": "mmproj.gguf"},
        ], 3 * gib, gib, private={"token": "never-emit-token", "hardware": "never-emit-hardware"})
        text = " ".join(doc.text)
        self.assertCountEqual([row["data-status"] for row in doc.rows], ["fits", "shortfall", "unknown", "unknown"])
        self.assertIn("1 B short", text)
        self.assertIn("0 B left", text)
        self.assertIn("Missing shards: 1", text)
        self.assertIn("Q4/model-00002-of-00002.gguf", text)
        self.assertIn("1,073,741,824", text)
        self.assertIn("auxiliary", doc.attrs)
        self.assertNotIn("never-emit", text)
        self.assertIn("readonly", doc.attrs["free-gib"])
        self.assertIn("hidden", doc.attrs["filters"])

    def test_exact_values_survive_large_totals_and_exhausted_reserve(self):
        huge = 2**63 - 1
        doc = render([
            {"rfilename": "huge-00001-of-00002.gguf", "size": huge},
            {"rfilename": "huge-00002-of-00002.gguf", "size": huge},
        ], huge, 0)
        self.assertEqual(doc.attrs["free-gib"]["data-bytes"], str(huge))
        self.assertEqual(doc.rows[0]["data-size"], str(2 * huge))
        small = render([{"rfilename": "a.gguf", "size": 1}], 2, 4)
        self.assertIn("3 B short", small.text)
        self.assertIn("0 B", small.text)

    def test_csp_matches_only_constant_script_and_paths_remain_text(self):
        name = '<script>alert(3)&"yes".gguf'
        doc = render([{"rfilename": name, "size": 76}], 77)
        self.assertIn(name, doc.text)
        self.assertEqual(doc.network_urls, [])
        self.assertEqual(len(doc.script), 1)
        digest = base64.b64encode(hashlib.sha256(doc.script[0].encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + digest + "'", doc.csp)
        self.assertEqual(doc.script, render([], 0).script)
        self.assertNotIn(name, doc.script[0])
        self.assertIn("No model file sets were found in this inventory.", render([], 0).text)

    def test_source_links_pin_paths_and_escape_reserved_url_characters(self):
        name = "space/4 bit?a#b&c.gguf"
        sha = "ab" * 20
        doc = render([{"rfilename": name, "size": 123}], 1000, sha=sha)
        self.assertEqual(doc.network_urls, [
            f"https://huggingface.co/publisher/example/blob/{sha}/space/4%20bit%3Fa%23b%26c.gguf"
        ])
        unpinned = render([{"rfilename": name, "size": 123}], 1000, sha="main")
        self.assertEqual(unpinned.network_urls, [])

    def test_verification_uses_the_bundled_worker_and_native_local_file_pickers(self):
        doc = render([{"rfilename": "model.gguf", "size": 12}], 20)
        self.assertIn("hidden", doc.attrs["verification"])
        self.assertIn("hidden", doc.attrs["verify-results"])
        self.assertIn("multiple", doc.attrs["verify-files"])
        self.assertIn("webkitdirectory", doc.attrs["verify-folder"])
        self.assertEqual(doc.attrs["verify-files"]["type"], "file")
        self.assertEqual(doc.attrs["verify-folder"]["type"], "file")
        self.assertEqual(doc.attrs["verify-status"]["role"], "status")
        self.assertEqual(doc.network_urls, [])
        self.assertIn("worker-src blob:", doc.csp.split("; "))
        self.assertIn("default-src 'none'", doc.csp.split("; "))
        self.assertNotIn("'unsafe-eval'", doc.csp)
        prefix = "const DOWNLOAD_VERIFIER_WORKER = "
        first_line = doc.script[0].splitlines()[0]
        self.assertTrue(first_line.startswith(prefix))
        worker = json.loads(first_line[len(prefix):-1])
        source = Path(__file__).resolve().parent / "browser" / "download-verifier-worker.js"
        self.assertEqual(worker, source.read_text(encoding="utf-8"))

    def test_manifest_data_preserves_exact_bytes_hashes_and_portable_sort_keys(self):
        huge = 2**53 + 1
        sha = "ab" * 32
        doc = render([
            {"rfilename": "Straße/model.gguf", "size": huge, "lfs": {"size": huge, "sha256": sha.upper()}},
            {"rfilename": "mmproj.gguf", "size": 300},
        ], 1, sha="C7" * 20)
        self.assertEqual(doc.rows[0]["data-status"], "shortfall")
        self.assertEqual([p["type"] for p in doc.pickers], ["radio", "checkbox"])
        self.assertTrue(all("disabled" not in p for p in doc.pickers))
        self.assertEqual([(row["data-order"], row["data-key"], row["data-bytes"], row["data-sha"])
                          for row in doc.members], [
            ("0", "strasse/model.gguf", str(huge), sha), ("1", "mmproj.gguf", "300", "")])
        self.assertEqual(doc.attrs["selection"]["data-revision"], "c7" * 20)
        self.assertIn("hidden", doc.attrs["selection"])
        self.assertIn("disabled", doc.attrs["download-list"])

    def test_incomplete_and_reserved_names_cannot_be_selected(self):
        doc = render([
            {"rfilename": "CON.gguf", "size": 1},
            {"rfilename": "maybe.gguf"},
            {"rfilename": "model-00001-of-00002.gguf", "size": 4},
        ], 100)
        self.assertTrue(all("disabled" in item for item in doc.pickers))
        self.assertEqual(len(doc.pickers), 3)
        self.assertEqual(doc.members, [])
        self.assertIn("A file path contains a reserved character or name.", doc.text)


if __name__ == "__main__":
    unittest.main()
