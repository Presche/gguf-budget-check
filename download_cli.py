"""CLI inputs and output for the GGUF download planner."""

from fractions import Fraction
import json
import re
import stat
import sys

from download_plan import plan_downloads
from download_report import render_download_report
from hub_metadata import fetch_model_metadata


def gib_bytes(value, round_up=False):
    if not re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,9})?", value):
        raise ValueError("use nonnegative decimal GiB with at most nine fractional digits")
    scaled = Fraction(value) * (1 << 30)
    amount, remainder = divmod(scaled.numerator, scaled.denominator)
    if round_up and remainder:
        amount += 1
    if amount > (1 << 63) - 1:
        raise ValueError("disk budget is too large")
    return amount


def read_metadata(path):
    limit = 16 * 1024 * 1024
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("select a regular model-info JSON file")
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError("model metadata exceeds 16 MiB")
    try:
        return json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("invalid UTF-8 model-info JSON") from error


def run_download_plan(args):
    try:
        free = gib_bytes(args.free_gib)
        reserve = gib_bytes(args.reserve_gib, round_up=True)
        if args.metadata is not None and args.revision is not None:
            raise ValueError("--revision applies only to --repo")
        metadata = read_metadata(args.metadata) if args.metadata is not None else fetch_model_metadata(args.repo, args.revision)
        plan = plan_downloads(metadata, free, reserve)
        if args.html is not None:
            report = render_download_report(plan)
            with args.html.open("x", encoding="utf-8", newline="\n") as file:
                file.write(report)
        json.dump(plan, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    except FileExistsError:
        print("error: report exists; choose a new output filename", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
    return 2
