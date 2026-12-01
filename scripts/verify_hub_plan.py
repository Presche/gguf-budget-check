"""Exercise public Hub metadata lookup and compare it with the pinned model smoke."""

import json
import subprocess
import sys

from verify_public_model import MODEL_BYTES, MODEL_NAME, REVISION, ROOT


def main():
    path = "tinyllamas/" + MODEL_NAME
    command = [sys.executable, str(ROOT / "gguf_budget.py"), "plan", "--repo", "ggml-org/models-moved",
               "--revision", REVISION, "--free-gib", "1"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise SystemExit(result.stderr.strip() or "Metadata lookup failed")
    plan = json.loads(result.stdout)
    if plan["revision"] != REVISION:
        raise SystemExit("The Hub did not return the pinned revision")
    files = [choice for choice in plan["candidates"] if any(f["path"] == path for f in choice["files"])]
    if len(files) != 1 or files[0]["total_bytes"] != MODEL_BYTES or files[0]["verdict"] != "fits":
        raise SystemExit("Hub metadata does not match the independently verified model size")
    print(f"{path}: {MODEL_BYTES:,} bytes at {REVISION}")


if __name__ == "__main__":
    main()
