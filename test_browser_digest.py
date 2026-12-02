"""Check the standalone browser hash worker against Node's native SHA-256."""

from pathlib import Path
import shutil
import subprocess
import unittest


class BrowserDigestTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to test the browser worker")
    def test_native_sha256_vectors(self):
        root = Path(__file__).resolve().parent
        run = subprocess.run(
            [shutil.which("node"), "--test", "browser/download-verifier-worker.test.mjs"],
            cwd=root, capture_output=True, text=True, timeout=45,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
