"""Regenerate the downloadable offline planners from their pinned inputs."""

import argparse
import json
from pathlib import Path
import sys

from verify_public_model import MODEL_BYTES, MODEL_NAME, MODEL_SHA256, REVISION

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from download_plan import plan_downloads
from download_report import render_download_report


def build_examples():
    examples = ROOT / "examples"
    inventory = json.loads((examples / "download-options.json").read_text(encoding="utf-8"))
    yield examples / "download-planner.html", plan_downloads(inventory, 10 << 30, 2 << 30)
    # A one-file excerpt of the pinned Hub inventory checked by verify_hub_plan.py.
    tiny_model = {
        "id": "ggml-org/models-moved",
        "sha": REVISION,
        "siblings": [{
            "rfilename": "tinyllamas/" + MODEL_NAME,
            "size": MODEL_BYTES,
            "lfs": {"size": MODEL_BYTES, "sha256": MODEL_SHA256},
        }],
    }
    yield examples / "verify-tinystories.html", plan_downloads(tiny_model, 1 << 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report stale HTML instead of updating files")
    args = parser.parse_args()
    for path, plan in build_examples():
        report = render_download_report(plan)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != report:
                raise SystemExit(f"{path.name} is stale. Run python scripts/build_planner_examples.py.")
        else:
            path.write_bytes(report.encode("utf-8"))
