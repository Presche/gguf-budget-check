#!/usr/bin/env python3
"""Inspect GGUF v3 storage and enforce a release budget without loading weights."""

import argparse
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile


SCHEMA_VERSION = 1
MAX_HEADER_BYTES = 128 * 1024 * 1024
MAX_METADATA_KEYS = 65_536
MAX_ARRAY_ITEMS = 4_000_000
MAX_ARRAY_DEPTH = 8
MAX_TENSORS = 100_000
MAX_SHARDS = 256
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_ALIGNMENT = 1024 * 1024
DEFAULT_ALIGNMENT = 32

# GGML type ID -> (type name, elements per block, serialized bytes per block).
# Source: llama.cpp v1.1.0, gguf-py/gguf/constants.py (GGML_QUANT_SIZES).
TENSOR_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
}
TENSOR_NAMES = {definition[0] for definition in TENSOR_TYPES.values()}
METADATA_SCALARS = dict(enumerate("BbHhIif?")) | {10: "Q", 11: "q", 12: "d"}
INTEGER_METADATA = {0, 1, 2, 3, 4, 5, 10, 11}
INTEGER_KEYS = {"general.alignment", "split.no", "split.count", "split.tensors.count"}
SPLIT_KEYS = {"split.no", "split.count", "split.tensors.count"}


class InputError(Exception):
    """This artifact or policy cannot produce a trustworthy result."""


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    type: str
    offset: int
    elements: int
    payload_bytes: int


@dataclass(frozen=True)
class Shard:
    name: str
    bytes: int
    header_bytes: int
    metadata: dict
    tensors: list[Tensor]


class Reader:
    def __init__(self, stream, file_size):
        self.stream = stream
        self.limit = min(file_size, MAX_HEADER_BYTES)
        self.remaining_array_items = MAX_ARRAY_ITEMS

    def ensure(self, size):
        if size > self.limit - self.stream.tell():
            raise InputError("header is truncated or exceeds its size limit")

    def read(self, size):
        self.ensure(size)
        data = self.stream.read(size)
        if len(data) != size:
            raise InputError("header is truncated")
        return data

    def skip(self, size):
        self.ensure(size)
        self.stream.seek(size, os.SEEK_CUR)

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self, limit):
        size = self.number("Q")
        if size > limit:
            raise InputError(f"header string exceeds {limit} bytes")
        return self.read(size).decode("utf-8")

    def skip_value(self, type_id, depth=0):
        if type_id in METADATA_SCALARS:
            self.skip(struct.calcsize("<" + METADATA_SCALARS[type_id]))
        elif type_id == 8:
            self.skip(self.number("Q"))
        elif type_id == 9:
            if depth >= MAX_ARRAY_DEPTH:
                raise InputError("metadata array nesting limit exceeded")
            element_type = self.number("I")
            if element_type not in METADATA_SCALARS and element_type not in {8, 9}:
                raise InputError(f"unknown metadata array type {element_type}")
            count = self.number("Q")
            if count > self.remaining_array_items:
                raise InputError("metadata array item limit exceeded")
            self.remaining_array_items -= count
            if element_type in METADATA_SCALARS:
                self.skip(count * struct.calcsize("<" + METADATA_SCALARS[element_type]))
            else:
                for _ in range(count):
                    self.skip_value(element_type, depth + 1)
        else:
            raise InputError(f"unknown metadata type {type_id}")


def parse_metadata(reader, count):
    metadata = {}
    seen = set()
    for _ in range(count):
        name = reader.string(65_535)
        if name in seen:
            raise InputError(f"duplicate metadata key {name!r}")
        seen.add(name)
        type_id = reader.number("I")
        if name in INTEGER_KEYS:
            if type_id not in INTEGER_METADATA:
                raise InputError(f"{name} must be an integer")
            metadata[name] = reader.number(METADATA_SCALARS[type_id])
        elif name == "general.architecture":
            if type_id != 8:
                raise InputError("general.architecture must be a string")
            metadata[name] = reader.string(256)
        else:
            reader.skip_value(type_id)
    return metadata


def parse_tensor(reader):
    name = reader.string(64)
    dimensions = reader.number("I")
    if not name or not 1 <= dimensions <= 4:
        raise InputError("tensor must have a name and one to four dimensions")
    shape = tuple(reader.number("Q") for _ in range(dimensions))
    if any(length < 1 for length in shape):
        raise InputError(f"{name}: all dimensions must be positive")
    type_id = reader.number("I")
    offset = reader.number("Q")
    if type_id not in TENSOR_TYPES:
        raise InputError(f"{name}: unsupported GGML tensor type ID {type_id}")
    type_name, block_size, block_bytes = TENSOR_TYPES[type_id]
    if shape[0] % block_size:
        raise InputError(f"{name}: first dimension must be divisible by {block_size} for {type_name}")
    elements = math.prod(shape)
    return Tensor(name, shape, type_name, offset, elements, elements // block_size * block_bytes)


def read_shard(path, remaining_tensors):
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise InputError("expected a regular file")
        with path.open("rb") as file:
            file_size = os.fstat(file.fileno()).st_size
            reader = Reader(file, file_size)
            if reader.read(4) != b"GGUF":
                raise InputError("missing GGUF magic")
            if reader.number("I") != 3:
                raise InputError("only little-endian GGUF v3 is supported")
            tensor_count, metadata_count = reader.number("Q"), reader.number("Q")
            if tensor_count > remaining_tensors or metadata_count > MAX_METADATA_KEYS:
                raise InputError("tensor or metadata key count exceeds the header limit")
            metadata = parse_metadata(reader, metadata_count)
            tensors = [parse_tensor(reader) for _ in range(tensor_count)]
            return Shard(path.name, file_size, file.tell(), metadata, tensors)
    except (InputError, OSError, UnicodeDecodeError) as error:
        raise InputError(f"{path.name}: {error}") from error


def order_shards(shards):
    if len(shards) == 1 and not SPLIT_KEYS.intersection(shards[0].metadata):
        return shards
    by_index = {}
    expected_tensors = set()
    declared_counts = set()
    for shard in shards:
        if not SPLIT_KEYS.issubset(shard.metadata):
            raise InputError(f"{shard.name}: incomplete split metadata")
        index = shard.metadata["split.no"]
        count = shard.metadata["split.count"]
        if not 1 <= count <= MAX_SHARDS or not 0 <= index < count:
            raise InputError(f"{shard.name}: invalid split.no or split.count")
        if index in by_index:
            raise InputError(f"{shard.name}: duplicate shard index {index}")
        by_index[index] = shard
        declared_counts.add(count)
        expected_tensors.add(shard.metadata["split.tensors.count"])
    if len(declared_counts) != 1:
        raise InputError("shards disagree on split.count")
    declared_count = declared_counts.pop()
    if len(shards) != declared_count:
        missing = sorted(set(range(declared_count)) - by_index.keys())
        raise InputError(f"missing shard indexes: {', '.join(map(str, missing))}")
    if expected_tensors != {sum(len(shard.tensors) for shard in shards)}:
        raise InputError("shards disagree on split.tensors.count or total does not match")
    return [by_index[index] for index in range(declared_count)]


def verify_ranges(shard, alignment):
    if not 8 <= alignment <= MAX_ALIGNMENT or alignment % 8:
        raise InputError(f"{shard.name}: invalid tensor alignment {alignment}")
    data_start = shard.header_bytes + (-shard.header_bytes % alignment)
    end = data_start
    for tensor in sorted(shard.tensors, key=lambda item: item.offset):
        start = data_start + tensor.offset
        if tensor.offset % alignment or start < end:
            raise InputError(f"{shard.name}: {tensor.name} has a misaligned or overlapping range")
        end = start + tensor.payload_bytes
        if end > shard.bytes:
            raise InputError(f"{shard.name}: {tensor.name} payload extends beyond the file")


def inspect(paths):
    if not 1 <= len(paths) <= MAX_SHARDS:
        raise InputError(f"pass between 1 and {MAX_SHARDS} GGUF files")
    shards = []
    remaining_tensors = MAX_TENSORS
    for path in paths:
        shard = read_shard(path, remaining_tensors)
        shards.append(shard)
        remaining_tensors -= len(shard.tensors)
    if remaining_tensors == MAX_TENSORS:
        raise InputError("artifact has no tensors")
    shards = order_shards(shards)
    architecture = {shard.metadata["general.architecture"] for shard in shards
                    if "general.architecture" in shard.metadata}
    if len(architecture) > 1:
        raise InputError("shards disagree on general.architecture")

    default_alignment = shards[0].metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    tensors = {}
    tensor_types = Counter()
    for index, shard in enumerate(shards):
        verify_ranges(shard, shard.metadata.get("general.alignment", default_alignment))
        for tensor in shard.tensors:
            if tensor.name in tensors:
                raise InputError(f"{shard.name}: duplicate tensor name {tensor.name!r}")
            tensors[tensor.name] = {
                "shape": list(tensor.shape), "type": tensor.type, "shard": index,
                "elements": tensor.elements, "payload_bytes": tensor.payload_bytes,
            }
            tensor_types[tensor.type] += tensor.payload_bytes
    payload = sum(tensor["payload_bytes"] for tensor in tensors.values())
    elements = sum(tensor["elements"] for tensor in tensors.values())
    total = sum(shard.bytes for shard in shards)
    return {
        "schema_version": SCHEMA_VERSION,
        "architecture": next(iter(architecture), None),
        "artifact_bytes": total,
        "tensor_payload_bytes": payload,
        "non_tensor_bytes": total - payload,
        "tensor_elements": elements,
        "tensor_payload_bpw": round(8 * payload / elements, 6),
        "tensor_count": len(tensors),
        "shards": [{"name": shard.name, "bytes": shard.bytes} for shard in shards],
        "payload_bytes_by_type": dict(tensor_types),
        "tensors": tensors,
    }


def unique_keys(pairs):
    document = dict(pairs)
    if len(document) != len(pairs):
        raise ValueError("duplicate object keys")
    return document


def load_json(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise InputError(f"{path.name}: expected a regular file")
    with path.open("rb") as file:
        data = file.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise InputError(f"{path.name}: JSON document exceeds the size limit")
    try:
        document = json.loads(data, parse_float=Decimal, object_pairs_hook=unique_keys)
    except (UnicodeError, ValueError, RecursionError, DecimalException) as error:
        raise InputError(f"{path.name}: invalid JSON: {error}") from error
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int:
        raise InputError(f"{path.name}: expected a JSON object with schema_version")
    if document["schema_version"] != SCHEMA_VERSION:
        raise InputError(f"{path.name}: unsupported schema_version")
    return document


def load_policy(path):
    policy = load_json(path)
    fields = {"schema_version", "max_artifact_bytes", "max_tensor_payload_bpw",
              "architecture", "required_tensor_types"}
    if unknown := policy.keys() - fields:
        raise InputError(f"unknown policy fields: {', '.join(sorted(unknown))}")
    if len(policy) == 1:
        raise InputError("specify at least one policy check")
    if "max_artifact_bytes" in policy:
        value = policy["max_artifact_bytes"]
        if type(value) is not int or value < 1:
            raise InputError("max_artifact_bytes must be a positive integer")
    if "max_tensor_payload_bpw" in policy:
        value = policy["max_tensor_payload_bpw"]
        if type(value) not in {int, Decimal}:
            raise InputError("max_tensor_payload_bpw must be a positive number")
        decimal = Decimal(value)
        if (not decimal.is_finite() or not 0 < decimal <= 64
                or len(decimal.as_tuple().digits) > 12 or abs(decimal.as_tuple().exponent) > 12):
            raise InputError("max_tensor_payload_bpw must be greater than 0 and at most 64, with up to 12 digits")
    if "architecture" in policy and not isinstance(policy["architecture"], str):
        raise InputError("architecture must be a string")
    if "required_tensor_types" in policy:
        pins = policy["required_tensor_types"]
        if not isinstance(pins, dict) or not pins or any(
            not isinstance(value, str) or value not in TENSOR_NAMES for value in pins.values()
        ):
            raise InputError("required_tensor_types must map tensor names to supported GGML type names")
    return policy


def baseline_differences(baseline, current):
    previous = baseline.get("tensors")
    previous_architecture = baseline.get("architecture")
    if (not isinstance(previous, dict) or not 1 <= len(previous) <= MAX_TENSORS
            or "architecture" not in baseline
            or previous_architecture is not None and not isinstance(previous_architecture, str)):
        raise InputError("baseline must be an inspect report with architecture and tensors")
    for name, entry in previous.items():
        if (not isinstance(entry, dict) or not isinstance(entry.get("shape"), list)
                or not 1 <= len(entry["shape"]) <= 4
                or any(type(size) is not int or size < 1 for size in entry["shape"])
                or not isinstance(entry.get("type"), str) or entry["type"] not in TENSOR_NAMES):
            raise InputError(f"baseline has an invalid tensor entry for {name!r}")
    actual = current["tensors"]
    changes = []
    if current["architecture"] != previous_architecture:
        changes.append({"kind": "architecture_changed", "before": previous_architecture,
                        "after": current["architecture"]})
    for name in sorted(previous.keys() | actual.keys()):
        before, after = previous.get(name), actual.get(name)
        if before is None or after is None:
            changes.append({"kind": "tensor_added" if before is None else "tensor_removed", "tensor": name})
            continue
        for field in ("shape", "type"):
            if before[field] != after[field]:
                changes.append({"kind": f"{field}_changed", "tensor": name,
                                "before": before[field], "after": after[field]})
    return changes


def check(report, policy, baseline=None):
    failures = []
    if "max_artifact_bytes" in policy and report["artifact_bytes"] > policy["max_artifact_bytes"]:
        failures.append({"kind": "artifact_bytes", "actual": report["artifact_bytes"],
                         "maximum": policy["max_artifact_bytes"]})
    if "max_tensor_payload_bpw" in policy:
        limit = policy["max_tensor_payload_bpw"]
        exact_bpw = Fraction(8 * report["tensor_payload_bytes"], report["tensor_elements"])
        if exact_bpw > Fraction(limit):
            failures.append({"kind": "tensor_payload_bpw", "actual": float(exact_bpw), "maximum": float(limit)})
    if "architecture" in policy and report["architecture"] != policy["architecture"]:
        failures.append({"kind": "architecture", "actual": report["architecture"],
                         "expected": policy["architecture"]})
    for name, type_name in sorted(policy.get("required_tensor_types", {}).items()):
        actual_type = report["tensors"].get(name, {}).get("type")
        if actual_type != type_name:
            failures.append({"kind": "tensor_type", "tensor": name, "actual": actual_type, "expected": type_name})
    if baseline is not None:
        changes = baseline_differences(baseline, report)
        failures.extend(change for change in changes if change["kind"] != "type_changed")
        report["baseline_changes"] = changes
    report["passed"] = not failures
    report["failures"] = failures
    return report


def write_report(report, output):
    if output is None:
        json.dump(report, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
            temp_path = Path(file.name)
            json.dump(report, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temp_path, output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    planner = subcommands.add_parser("plan", help="compare GGUF download choices against free disk space")
    source = planner.add_mutually_exclusive_group(required=True)
    source.add_argument("--metadata", type=Path, help="saved Hugging Face model-info JSON")
    source.add_argument("--repo", help="fetch public Hugging Face model metadata for OWNER/MODEL")
    planner.add_argument("--revision", help="revision for the public metadata lookup")
    planner.add_argument("--free-gib", required=True, help="free disk space in GiB")
    planner.add_argument("--reserve-gib", default="0", help="GiB to leave free after download")
    planner.add_argument("--html", type=Path, help="also create an interactive offline report at a new path")
    planner.add_argument("--manifest", type=Path, help="save the selected files as a portable JSON list")
    planner.add_argument("--choose", metavar="PATH", help="first file of the primary choice in the inventory")
    planner.add_argument("--include-aux", action="append", default=[], metavar="PATH",
                         help="first file of an auxiliary choice; repeat to add another")
    verifier = subcommands.add_parser("verify", help="verify the downloaded files in a selection")
    verifier.add_argument("--manifest", type=Path, required=True, help="selection JSON from the planner")
    verifier.add_argument("--directory", type=Path, required=True, help="root of the downloaded file tree")
    for name in ("inspect", "check"):
        subparser = subcommands.add_parser(name)
        if name == "check":
            subparser.add_argument("--policy", type=Path, required=True)
            subparser.add_argument("--baseline", type=Path, help="JSON report from inspect")
        subparser.add_argument("--output", type=Path, help="write report to this file instead of stdout")
        subparser.add_argument("shards", type=Path, nargs="+", metavar="GGUF")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            from download_cli import run_download_plan
            return run_download_plan(args)
        if args.command == "verify":
            from download_cli import run_download_verification
            return run_download_verification(args)
        inputs = list(args.shards)
        if args.command == "check":
            inputs.append(args.policy)
            if args.baseline is not None:
                inputs.append(args.baseline)
        if args.output is not None and args.output.resolve() in {path.resolve() for path in inputs}:
            raise InputError("output cannot overwrite an input file")
        report = inspect(args.shards)
        if args.command == "check":
            baseline = load_json(args.baseline) if args.baseline is not None else None
            report = check(report, load_policy(args.policy), baseline)
        write_report(report, args.output)
        return 0 if report.get("passed", True) else 1
    except (InputError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
