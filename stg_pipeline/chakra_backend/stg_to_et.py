#!/usr/bin/env python3
"""
Helper script: convert Chakra-style STG JSON to binary .et file (v0.0.4).

This script intentionally reuses the original Chakra backend implementation
under the symbolic_tensor_graph package, so we do not duplicate backend logic
inside stg_pipeline.

Usage (example):

    python3 -m stg_pipeline.chakra_backend.stg_to_et \
        --input-stg stg_pipeline/examples/resnet50_dp1/resnet50_stg.json \
        --output-et stg_pipeline/chakra_backend/examples/resnet50_dp1/workload.%d.et \
        --dp 1 --tp 1 --pp 1 --micro-batch 1 --global-batch 1
"""

import argparse
import json
import os

from symbolic_tensor_graph.symbolic_tensor_graph.chakra.backends.chakra_00_4_backend import (  # type: ignore
    Chakra004Backend,
)
from symbolic_tensor_graph.symbolic_tensor_graph.chakra.backends.chakra_00_4_backend.et_def.et_def_pb2 import (  # type: ignore
    Node as ChakraNode,
    AttributeProto as ChakraAttr,
    NodeType,
)
from symbolic_tensor_graph.symbolic_tensor_graph.chakra.backends.chakra_00_4_backend.protolib import (  # type: ignore
    encodeMessage,
)


def json_node_to_proto(jnode: dict) -> ChakraNode:
    """Convert one JSON node (from STG JSON) into a Chakra Node protobuf."""
    node = ChakraNode()

    # id / name / type
    node.id = int(jnode["id"])
    node.name = jnode["name"]

    # type is like "COMP_NODE" / "MEM_LOAD_NODE" / "COMM_COLL_NODE"
    type_str = jnode["type"]
    try:
        node.type = getattr(NodeType, type_str)
    except AttributeError as exc:
        raise ValueError(f"Unknown NodeType '{type_str}' in JSON") from exc

    # data_deps / ctrl_deps
    for d in jnode.get("data_deps", []):
        node.data_deps.append(int(d))
    for c in jnode.get("ctrl_deps", []):
        node.ctrl_deps.append(int(c))

    # attrs
    for a in jnode.get("attr", []):
        attr = ChakraAttr()
        attr.name = a["name"]

        if "string_val" in a:
            attr.string_val = a["string_val"]
        elif "int64_val" in a:
            attr.int64_val = int(a["int64_val"])
        elif "uint64_val" in a:
            attr.uint64_val = int(a["uint64_val"])
        elif "string_list" in a:
            # a["string_list"] = {"values": [...]}
            attr.string_list.values.extend(a["string_list"]["values"])
        else:
            raise ValueError(f"Unknown attr value type in {a}")

        node.attr.append(attr)

    return node


def stg_json_to_et(input_stg: str, output_et_pattern: str) -> None:
    """Read STG JSON and write a single .et file using Chakra's protobuf schema."""
    out_dir = os.path.dirname(output_et_pattern)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    out_file = output_et_pattern % 0

    with open(input_stg, "r", encoding="utf-8") as f:
        stg = json.load(f)

    nodes_json = stg.get("nodes", [])

    with open(out_file, "wb") as f:
        # First write global metadata using Chakra backend helper
        meta = Chakra004Backend.get_global_metadata_node()
        encodeMessage(f, meta)

        # Then write each node
        for jnode in nodes_json:
            n = json_node_to_proto(jnode)
            encodeMessage(f, n)

    print(f"Loaded STG JSON nodes : {len(nodes_json)}")
    print(f"Wrote ET binary file  : {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Chakra-style STG JSON to binary .et file (v0.0.4)."
    )
    parser.add_argument(
        "--input-stg",
        required=True,
        help="Input STG JSON (e.g., resnet50_stg.json)",
    )
    parser.add_argument(
        "--output-et",
        required=True,
        help='Output ET pattern, e.g. "stg_pipeline/chakra_backend/examples/resnet50_dp1/workload.%d.et"',
    )
    # Parsed for interface compatibility with original scripts; currently unused.
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--global-batch", type=int, default=1)

    args = parser.parse_args()

    if args.dp != 1:
        raise NotImplementedError("This helper script currently only supports dp=1.")

    stg_json_to_et(args.input_stg, args.output_et)


if __name__ == "__main__":
    main()
