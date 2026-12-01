"""Verify the pinned upstream TinyStories GGUF through the CLI."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
REVISION = "7ae2acaf51ef0706af00804d8fdd6ae9e70829ae"
MODEL_NAME = "stories260K.gguf"
MODEL_URL = f"https://huggingface.co/ggml-org/models-moved/resolve/{REVISION}/tinyllamas/{MODEL_NAME}"
MODEL_BYTES = 1_185_376
MODEL_SHA256 = "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b"


class VerificationError(Exception):
    """The pinned model or its smoke result did not match expectations."""


class HuggingFaceRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        host = target.hostname or ""
        official_host = (host == "huggingface.co" or host.endswith(".huggingface.co")
                         or host == "hf.co" or host.endswith(".hf.co"))
        if target.scheme != "https" or not official_host:
            raise VerificationError("model download redirected outside Hugging Face HTTPS hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verified_bytes(local_path):
    if local_path is None:
        request = Request(MODEL_URL, headers={"User-Agent": "gguf-budget-check-smoke/1"})
        opener = build_opener(HuggingFaceRedirects())
        with opener.open(request, timeout=30) as response:
            data = response.read(MODEL_BYTES + 1)
    else:
        with local_path.open("rb") as source:
            data = source.read(MODEL_BYTES + 1)
    if len(data) != MODEL_BYTES:
        raise VerificationError(f"model length mismatch: expected {MODEL_BYTES}, read {len(data)}")
    actual = hashlib.sha256(data).hexdigest()
    if actual != MODEL_SHA256:
        raise VerificationError(f"model SHA-256 mismatch: {actual}")
    return data


def invoke(expected_code, *args):
    result = subprocess.run(
        [sys.executable, str(ROOT / "gguf_budget.py"), *map(str, args)],
        check=False, capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    if result.returncode != expected_code:
        reason = result.stderr.strip() or result.stdout.strip()[:500]
        raise VerificationError(f"{args[0]} expected exit {expected_code}, got {result.returncode}: {reason}")
    return json.loads(result.stdout)


def cross_check_with_gguf(model, inspected):
    try:
        from gguf import GGUFReader
    except ModuleNotFoundError as error:
        raise VerificationError("--cross-check requires an installed upstream gguf reader and NumPy") from error
    tensors = GGUFReader(model, mode="r").tensors
    upstream = {t.name: (t.n_elements, t.n_bytes, t.tensor_type.name) for t in tensors}
    ours = {
        name: (t["elements"], t["payload_bytes"], t["type"])
        for name, t in inspected["tensors"].items()
    }
    if upstream != ours:
        raise VerificationError("tensor names, element counts, serialized sizes or types differ from GGUFReader")
    return len(upstream)


def smoke(data, directory, cross_check):
    model = directory / MODEL_NAME
    model.write_bytes(data)
    inspected = invoke(0, "inspect", model)
    if inspected["artifact_bytes"] != MODEL_BYTES or inspected["tensor_count"] < 1:
        raise VerificationError("inspection did not report the pinned size and a non-empty tensor set")
    payload = inspected["tensor_payload_bytes"]
    if not 0 < payload <= MODEL_BYTES or inspected["tensor_elements"] < 1:
        raise VerificationError("inspection returned inconsistent tensor payload metrics")

    policy_path = directory / "policy.json"
    policy = {"schema_version": 1, "architecture": "llama", "max_artifact_bytes": MODEL_BYTES}
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    accepted = invoke(0, "check", "--policy", policy_path, model)
    policy["max_artifact_bytes"] = MODEL_BYTES - 1
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    rejected = invoke(1, "check", "--policy", policy_path, model)
    expected = [{"kind": "artifact_bytes", "actual": MODEL_BYTES, "maximum": MODEL_BYTES - 1}]
    if accepted["passed"] is not True or accepted["failures"] or rejected["passed"] is not False:
        raise VerificationError("policy pass/fail flags do not match the exit statuses")
    if rejected["failures"] != expected:
        raise VerificationError("the stricter policy did not isolate the one-byte storage violation")

    metrics = ("architecture", "artifact_bytes", "tensor_payload_bytes", "non_tensor_bytes",
               "tensor_count", "tensor_elements", "tensor_payload_bpw")
    report = {key: inspected[key] for key in metrics}
    report["upstream_tensors_compared"] = cross_check_with_gguf(model, inspected) if cross_check else None
    runner = {"inspect_exit": 0, "at_exact_size_exit": 0, "one_byte_under_exit": 1}
    return {"model": MODEL_URL, "sha256": MODEL_SHA256, **report, **runner}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="use a local copy of the exact pinned public model")
    parser.add_argument("--cross-check", action="store_true", help="compare with installed upstream GGUFReader")
    args = parser.parse_args(argv)
    try:
        data = verified_bytes(args.model)
        with tempfile.TemporaryDirectory(prefix="gguf-budget-smoke-") as scratch:
            report = smoke(data, Path(scratch), args.cross_check)
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, subprocess.SubprocessError, ValueError, VerificationError) as error:
        print(f"public-model smoke failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
