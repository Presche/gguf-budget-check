"""Exercise public Hub metadata lookup and compare it with the pinned model smoke."""

import json
from pathlib import Path
import tempfile

from verify_public_model import MODEL_BYTES, MODEL_NAME, MODEL_SHA256, REVISION, invoke, verified_bytes


def main():
    path = "tinyllamas/" + MODEL_NAME
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        manifest = root / "selection.json"
        plan = invoke(0, "plan", "--repo", "ggml-org/models-moved", "--revision", REVISION,
                      "--free-gib", "1", "--choose", path, "--manifest", manifest)
        selected = json.loads(manifest.read_text(encoding="utf-8"))
        expected = [{"path": path, "size_bytes": MODEL_BYTES, "sha256": MODEL_SHA256}]
        if plan["revision"] != REVISION or selected["revision"] != REVISION or selected["files"] != expected:
            raise SystemExit("Hub metadata does not match the pinned model size and digest")
        destination = root / path
        destination.parent.mkdir()
        destination.write_bytes(verified_bytes(None))
        invoke(0, "verify", "--directory", root, "--manifest", manifest)
        with destination.open("r+b") as file:
            first = file.read(1)[0]
            file.seek(0)
            file.write(bytes([first ^ 1]))
        invoke(1, "verify", "--directory", root, "--manifest", manifest)
    print(f"{path}: {MODEL_BYTES:,} bytes at {REVISION}; verified, then detected a one-byte change")


if __name__ == "__main__":
    main()
