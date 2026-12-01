"""Generate small artificial GGUF artifacts for the documentation walkthrough."""

import argparse
from pathlib import Path
import struct


def string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def write_gguf(path, tensors, metadata=(), alignment=32):
    # Tensor payload lengths are supplied independently of the inspector.
    prefix = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, type_id, encoded_value in metadata:
        prefix.extend(string(key))
        prefix.extend(struct.pack("<I", type_id))
        prefix.extend(encoded_value)
    payload = bytearray()
    for name, dimensions, type_id, payload_bytes in tensors:
        payload.extend(bytes(-len(payload) % alignment))
        prefix.extend(string(name))
        prefix.extend(struct.pack("<I", len(dimensions)))
        for length in dimensions:
            prefix.extend(struct.pack("<Q", length))
        prefix.extend(struct.pack("<IQ", type_id, len(payload)))
        payload.extend(bytes(payload_bytes))
    prefix.extend(bytes(-len(prefix) % alignment))
    path.write_bytes(prefix + payload)


def split_metadata(index, count=2, tensors=2):
    return [
        ("split.no", 2, struct.pack("<H", index)),
        ("split.count", 2, struct.pack("<H", count)),
        ("split.tensors.count", 5, struct.pack("<i", tensors)),
    ]


def create_demo(directory):
    directory.mkdir(parents=True, exist_ok=True)
    architecture = ("general.architecture", 8, string("llama"))
    for variant, tensor_type, length in (("baseline", 12, 288), ("regression", 14, 420)):
        write_gguf(
            directory / f"{variant}-00001-of-00002.gguf",
            [("blk.0.attn_q.weight", (256, 2), tensor_type, length)],
            [architecture, *split_metadata(0)],
        )
        write_gguf(
            directory / f"{variant}-00002-of-00002.gguf",
            [("output_norm.weight", (16,), 0, 64)],
            split_metadata(1),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create_demo(parser.parse_args().directory)
