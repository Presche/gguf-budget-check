"""CLI inputs and output for the GGUF download planner."""

from fractions import Fraction
from contextlib import ExitStack
import json
import os
import re
import stat
import sys

from download_plan import plan_downloads
from download_report import render_download_report
from download_manifest import build_manifest
from hub_metadata import fetch_model_metadata
from verify_download import verify_download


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


def unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON key")
    return value


def read_document(path, limit, label):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"select a regular {label} JSON file")
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{label} exceeds {limit >> 20} MiB")
    try:
        return json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_fields)
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError(f"invalid UTF-8 {label} JSON") from error


def write_new_outputs(outputs):
    created = []
    try:
        with ExitStack() as stack:
            streams = []
            for path, content in outputs:
                stream = stack.enter_context(path.open("x", encoding="utf-8", newline="\n"))
                created.append((path, os.fstat(stream.fileno())))
                streams.append((stream, content))
            for stream, content in streams:
                stream.write(content)
    except Exception:
        # On a partial failure remove only the files created by this invocation.
        for path, initial in created:
            try:
                if os.path.samestat(initial, path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass
        raise


def run_download_plan(args):
    try:
        free = gib_bytes(args.free_gib)
        reserve = gib_bytes(args.reserve_gib, round_up=True)
        if args.metadata is not None and args.revision is not None:
            raise ValueError("--revision applies only to --repo")
        if (args.manifest is None) != (args.choose is None) or (args.include_aux and args.manifest is None):
            raise ValueError("use --manifest and --choose together when selecting file sets")
        metadata = (read_document(args.metadata, 16 << 20, "model-info") if args.metadata is not None
                    else fetch_model_metadata(args.repo, args.revision))
        plan = plan_downloads(metadata, free, reserve)
        outputs = []
        if args.manifest is not None:
            selection = build_manifest(plan, args.choose, args.include_aux)
            outputs.append((args.manifest, json.dumps(selection, ensure_ascii=False, indent=2) + "\n"))
        if args.html is not None:
            outputs.append((args.html, render_download_report(plan)))
        write_new_outputs(outputs)
        json.dump(plan, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    except FileExistsError:
        print("error: report exists; choose a new output filename", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
    return 2


def run_download_verification(args):
    try:
        manifest = read_document(args.manifest, 64 << 20, "manifest")
        report = verify_download(manifest, args.directory)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except OSError:
        print("error: could not read the manifest or selected directory", file=sys.stderr)
        return 2
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return report["exit_code"]
