#!/usr/bin/env python3
"""
Decode a Chakra ET binary trace (.et) into a human-readable JSON file.

This script is used in the STG → ET validation pipeline to inspect the
generated execution traces (metadata and per-node records).
"""

import sys
from pathlib import Path
import json
from google.protobuf.json_format import MessageToDict


# -----------------------------------------------------------------------------
# Locate et_def_pb2.py
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]

ET_DEF_DIR = (
    REPO_ROOT
    / "symbolic_tensor_graph"
    / "symbolic_tensor_graph"
    / "chakra"
    / "backends"
    / "chakra_00_4_backend"
    / "et_def"
)

if not (ET_DEF_DIR / "et_def_pb2.py").is_file():
    raise RuntimeError(
        f"Cannot locate et_def_pb2.py at expected path:\n  {ET_DEF_DIR}\n"
        "Please verify the symbolic_tensor_graph submodule layout."
    )

sys.path.append(str(ET_DEF_DIR))

import et_def_pb2  # noqa: E402


# -----------------------------------------------------------------------------
# Varint decoding helper
# -----------------------------------------------------------------------------
def read_varint(buf: bytes, offset: int):
    """
    Read a protobuf varint starting at buf[offset:].

    Returns:
        (value, new_offset)
    """
    result = 0
    shift = 0
    while True:
        if offset >= len(buf):
            raise ValueError("Unexpected EOF while reading varint")

        b = buf[offset]
        offset += 1

        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            break

        shift += 7
        if shift > 63:
            raise ValueError("Varint too long")

    return result, offset


# -----------------------------------------------------------------------------
# Main ET decoding logic
# -----------------------------------------------------------------------------
def decode_et_file(et_path: Path):
    """
    Parse a Chakra .et file and convert it into a structured JSON object.

    The output JSON contains:
      - "metadata": GlobalMetadata protobuf
      - "nodes": list of Node protobufs
    """
    if not et_path.is_file():
        print(f"[WARN] File not found: {et_path}")
        return

    data = et_path.read_bytes()

    print(f"\n===== Decoding {et_path} =====")
    print(f"Read {len(data)} bytes")

    offset = 0

    # ---- 1. GlobalMetadata ----
    meta_len, offset = read_varint(data, offset)
    meta_bytes = data[offset : offset + meta_len]
    offset += meta_len

    metadata = et_def_pb2.GlobalMetadata()
    metadata.ParseFromString(meta_bytes)

    print("\n---- GlobalMetadata ----")
    for field, value in metadata.ListFields():
        print(f"{field.name} = {value!r}")
    print(f"(encoded length = {meta_len} bytes)")

    # ---- 2. Node messages ----
    nodes = []
    while offset < len(data):
        msg_len, offset = read_varint(data, offset)
        msg_bytes = data[offset : offset + msg_len]
        offset += msg_len

        node = et_def_pb2.Node()
        node.ParseFromString(msg_bytes)
        nodes.append(node)

    print(f"\nParsed {len(nodes)} Node messages.")

    if nodes:
        print("\n---- First 3 nodes ----")
        for i, n in enumerate(nodes[:3]):
            print(f"[{i}] name={getattr(n, 'name', '')!r}, type={getattr(n, 'type', None)}")

    # ---- 3. Convert to JSON ----
    meta_dict = MessageToDict(metadata, preserving_proto_field_name=True)
    node_dicts = [MessageToDict(n, preserving_proto_field_name=True) for n in nodes]

    out_json = et_path.with_suffix(".decoded.json")
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"metadata": meta_dict, "nodes": node_dicts}, f, indent=2)

    print(f"\nDecoded trace written to: {out_json}")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Decode a Chakra ET binary trace.")
    parser.add_argument("et_file", help="Path to the .et file to decode")
    args = parser.parse_args()

    decode_et_file(Path(args.et_file))


if __name__ == "__main__":
    main()
