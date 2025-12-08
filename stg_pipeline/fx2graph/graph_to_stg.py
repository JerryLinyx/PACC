#!/usr/bin/env python3
"""
Convert a simple FX graph JSON (from fx_ir_to_graph.py) into a
minimal Symbolic Tensor Graph (STG) JSON compatible with Chakra's
"symbolic_tensor_network" schema.

Usage example:

    python graph_to_stg.py \
        --graph-json resnet50_graph.json \
        --out resnet50_stg.json \
        --model-name ResNet50
"""

import argparse
import json
from typing import Any, Dict, List


def _prod(shape):
    p = 1
    for d in shape:
        p *= int(d)
    return p


def infer_tensor_size_bytes(node: Dict[str, Any]) -> int:
    """
    Best-effort tensor size (bytes) from shape + dtype.

    This is only used to fill tensor_size / inputs/outputs size
    so that it looks similar to the LLaMA STG JSON.
    """
    shape = node.get("shape") or []
    if not shape:
        return 0

    num_elems = _prod(shape)
    dtype = node.get("dtype", "torch.float32")

    # Very small mapping is enough here.
    bytes_per_elem = {
        "torch.float32": 4,
        "torch.float": 4,
        "torch.float16": 2,
        "torch.bfloat16": 2,
        "torch.int32": 4,
        "torch.int64": 8,
    }.get(dtype, 4)

    return int(num_elems * bytes_per_elem)


def build_stg_nodes(graph_nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Map fx_ir_to_graph nodes -> STG nodes.

    Each FX node becomes a COMP_NODE with:
        - id: stringified numeric id
        - name: original name
        - data_deps: producer node ids (as strings)
        - attr:
            * inputs  : [ "<name>_in",  "<approx_bytes>" ]
            * outputs : [ "<name>_out", "<approx_bytes>" ]
            * num_ops : approx number of ops (here ~= #elements)
            * tensor_size : tensor size in bytes
            * op_type : just record fx "op" (call_module / call_function / ...)
    """
    stg_nodes: List[Dict[str, Any]] = []

    for n in graph_nodes:
        nid = str(n["id"])
        name = str(n.get("name", f"node{nid}"))
        op_kind = str(n.get("op", "unknown"))
        inputs = n.get("inputs", []) or []

        tensor_bytes = infer_tensor_size_bytes(n)
        # Rough proxy for "num_ops" – easy to tweak later.
        num_ops = tensor_bytes // 4 if tensor_bytes > 0 else 0

        attr: List[Dict[str, Any]] = []

        # "inputs" / "outputs" follow the pattern in the LLaMA STG JSON:
        # a string_list with [symbolic_tensor_name, size_in_bytes].
        attr.append(
            {
                "name": "inputs",
                "string_list": {
                    "values": [
                        f"{name}_in",
                        str(tensor_bytes),
                    ]
                },
            }
        )
        attr.append(
            {
                "name": "outputs",
                "string_list": {
                    "values": [
                        f"{name}_out",
                        str(tensor_bytes),
                    ]
                },
            }
        )

        # Numeric attributes.
        attr.append(
            {
                "name": "num_ops",
                "int64_val": str(num_ops),
            }
        )
        attr.append(
            {
                "name": "tensor_size",
                "uint64_val": str(tensor_bytes),
            }
        )
        attr.append(
            {
                "name": "op_type",
                # Temporarily using FX's op time, ready to be changed for
                # conv / bn / relu
                "string_val": op_kind,
            }
        )

        stg_node = {
            "id": nid,
            "name": name,
            "type": "COMP_NODE",
            "data_deps": [str(i) for i in inputs],
            "attr": attr,
        }
        stg_nodes.append(stg_node)

    return stg_nodes


def graph_to_stg(graph_json_path: str, out_path: str, model_name: str = "model") -> None:
    with open(graph_json_path, "r") as f:
        graph = json.load(f)

    graph_nodes = graph.get("nodes", [])
    stg_nodes = build_stg_nodes(graph_nodes)

    stg = {
        "metadata": {
            "attr": [
                {"name": "schema", "string_val": "symbolic_tensor_network"},
                {"name": "model_name", "string_val": model_name},
                {"name": "source", "string_val": "fx_ir_to_graph"},
            ]
        },
        "nodes": stg_nodes,
    }

    with open(out_path, "w") as f:
        json.dump(stg, f, indent=2)

    print(f"Loaded FX graph nodes : {len(graph_nodes)}")
    print(f"Generated STG nodes   : {len(stg_nodes)}")
    print(f"STG JSON written to   : {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert fx graph JSON -> STG JSON.")
    parser.add_argument(
        "--graph-json",
        type=str,
        required=True,
        help="Input graph JSON from fx_ir_to_graph.py",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output STG JSON path",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="model",
        help="Model name to record in metadata",
    )
    args = parser.parse_args()

    graph_to_stg(args.graph_json, args.out, args.model_name)


if __name__ == "__main__":
    main()
