import io
import json
import unittest
from unittest.mock import patch

from hub_metadata import HubMetadataError, TIMEOUT_SECONDS, fetch_model_metadata


class Response(io.BytesIO):
    def __init__(self, payload=b"{}", status=200, **headers):
        super().__init__(payload)
        self.status = status
        self.headers = {"Content-Type": "application/json; charset=utf-8", **headers}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


class HubMetadataTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("hub_metadata.HTTPSConnection")
        self.addCleanup(patcher.stop)
        self.connect = patcher.start()
        self.client = self.connect.return_value

    def test_returns_full_object_with_sizes_and_requests_only_model_info(self):
        model = {"id": "org/my-model", "sha": "abc", "private": False, "siblings": [
            {"rfilename": "tiny-Q4_0.gguf", "size": 123456, "lfs": {"sha256": "abc"}},
        ]}
        payload = json.dumps(model).encode()
        self.client.getresponse.return_value = Response(payload, **{"Content-Length": str(len(payload))})
        with patch.dict("os.environ", {"HF_TOKEN": "unused-token", "HF_ENDPOINT": "https://example.invalid"}):
            self.assertEqual(fetch_model_metadata("org/my-model"), model)
        self.connect.assert_called_once_with("huggingface.co", timeout=TIMEOUT_SECONDS)
        (method, path), kwargs = self.client.request.call_args
        self.assertEqual((method, path), ("GET", "/api/models/org/my-model?blobs=true"))
        self.assertEqual(set(kwargs["headers"]), {"Accept", "User-Agent"})
        self.client.close.assert_called_once()

    def test_revision_is_one_encoded_path_component(self):
        self.client.getresponse.return_value = Response()
        fetch_model_metadata("gpt2", "refs/pr/17")
        self.assertEqual(self.client.request.call_args.args[1], "/api/models/gpt2/revision/refs%2Fpr%2F17?blobs=true")

    def test_invalid_selectors_fail_before_connecting(self):
        for bad_id in [None, "", "a/b/c", "../x", "a/b..c", "a/b--c", "owner/.git", "a/b?expand=x",
                       "https://example.invalid/repo", "user/model.git", "%2Fresolve%2Fmain", "a\\b", "x" * 97]:
            with self.subTest(bad_id=bad_id), self.assertRaises(HubMetadataError):
                fetch_model_metadata(bad_id)
        for bad_ref in ["", "..", "/main", "a/../b", "x\r\nY:1", object()]:
            with self.subTest(bad_ref=bad_ref), self.assertRaises(HubMetadataError):
                fetch_model_metadata("org/model", bad_ref)
        self.connect.assert_not_called()

    def test_no_redirect_target_is_requested_or_reported(self):
        self.client.getresponse.return_value = Response(status=307, Location="https://filehost.invalid/private-file")
        with self.assertRaisesRegex(HubMetadataError, "canonical") as caught:
            fetch_model_metadata("org/model")
        self.assertNotIn("filehost", str(caught.exception))
        self.client.request.assert_called_once()
        self.client.close.assert_called_once()

    def test_rejects_unusable_or_private_responses(self):
        for resp in [Response(status=401), Response(status=404), Response(status=503), Response(b"[]"),
                     Response(b'{"private": true}'), Response(b"\xff"), Response(b"{"),
                     Response(**{"Content-Type": "application/octet-stream"}),
                     Response(**{"Content-Length": "18"}), Response(**{"Content-Length": "many"})]:
            self.client.getresponse.return_value = resp
            with self.subTest(status=resp.status), self.assertRaises(HubMetadataError):
                fetch_model_metadata("org/model")
            self.assertTrue(resp.closed)

    def test_checks_both_declared_and_actual_response_size(self):
        with patch("hub_metadata.MAX_METADATA_BYTES", 8):
            for response in [Response(b"{}", **{"Content-Length": "9"}), Response(b" " * 8 + b"{}")]:
                self.client.getresponse.return_value = response
                with self.assertRaisesRegex(HubMetadataError, "16 MiB"):
                    fetch_model_metadata("org/model")

    def test_connection_errors_are_reported_without_environment_details(self):
        self.client.getresponse.side_effect = TimeoutError("example-private-details")
        with self.assertRaises(HubMetadataError) as caught:
            fetch_model_metadata("org/model")
        self.assertNotIn("private-details", str(caught.exception))
        self.client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
