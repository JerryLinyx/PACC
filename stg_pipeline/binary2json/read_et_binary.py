import sys
from pathlib import Path
import json

from google.protobuf.json_format import MessageToDict

# 1) Add et_def_pb2 location to sys.path
sys.path.append(
    r"C:\Dev\astra\symbolic_tensor_graph\symbolic_tensor_graph\chakra\backends\chakra_00_4_backend\et_def"
)

import et_def_pb2  # noqa: E402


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


def decode_et_file(et_path: Path):
    """Decode a single .et file into JSON and print a short summary."""
    if not et_path.is_file():
        print(f"[WARN] ET file not found, skip: {et_path}")
        return

    data = et_path.read_bytes()
    print(f"\n===== Decoding {et_path} =====")
    print(f"Read {len(data)} bytes")

    offset = 0

    # 1) Read GlobalMetadata (first message)
    meta_len, offset = read_varint(data, offset)
    meta_bytes = data[offset : offset + meta_len]
    offset += meta_len

    metadata = et_def_pb2.GlobalMetadata()
    metadata.ParseFromString(meta_bytes)

    print("\n---- GlobalMetadata ----")
    for field, value in metadata.ListFields():
        print(f"{field.name} = {value!r}")
    print(f"(encoded length = {meta_len} bytes)")

    # 2) Read all Node messages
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
        print("\n---- First 3 nodes (summary) ----")
        for i, node in enumerate(nodes[:3]):
            name = getattr(node, "name", "")
            node_type = getattr(node, "type", None)
            print(f"[{i}] name={name!r}, type={node_type}")

    # 3) Dump everything to JSON (metadata + all nodes)
    meta_dict = MessageToDict(metadata, preserving_proto_field_name=True)
    node_dicts = [
        MessageToDict(n, preserving_proto_field_name=True) for n in nodes
    ]

    out_path = et_path.with_suffix(".decoded.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"metadata": meta_dict, "nodes": node_dicts},
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nDecoded trace written to: {out_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("et_file", help="Path to .et file to decode")
    args = parser.parse_args()

    et_path = Path(args.et_file)
    decode_et_file(et_path)

if __name__ == "__main__":
    main()
