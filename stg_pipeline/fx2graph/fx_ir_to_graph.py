#!/usr/bin/env python3
"""
fx_ir_to_graph.py

Parse a ResNet50 FX IR JSON file into a simple DAG representation that can be
used as the basis for STG symbolic graphs.

- Input:  FX-style JSON (list of nodes), e.g. ResNet50_fx_ir.json
- Output: Graph JSON with explicit node IDs and input dependencies.

Usage:
    python fx_ir_to_graph.py --fx-json ResNet50_fx_ir.json --out resnet50_graph.json
"""

import argparse
import json
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Set


# --------------------------
# Data structures
# --------------------------


@dataclass
class FxNode:
    """A simplified node representation derived from FX IR."""
    id: int
    name: str
    op: str          # placeholder / call_module / call_function / output / ...
    target: str      # module name or function name
    shape: List[int]
    dtype: str
    inputs: List[int]  # IDs of predecessor nodes


class FxGraph:
    """A directed acyclic graph built from FX JSON."""

    def __init__(self, nodes: List[FxNode]):
        self.nodes: List[FxNode] = nodes
        self.name_to_id: Dict[str, int] = {n.name: n.id for n in nodes}
        self.adj: Dict[int, List[int]] = {n.id: [] for n in nodes}
        self.rev_adj: Dict[int, List[int]] = {n.id: [] for n in nodes}

        # Build adjacency lists from node.inputs
        for node in nodes:
            for pred in node.inputs:
                self.adj[pred].append(node.id)
                self.rev_adj[node.id].append(pred)

    # ------------- basic utilities -------------

    def topo_sort(self) -> List[FxNode]:
        """Return nodes in topological order using Kahn's algorithm."""
        indeg: Dict[int, int] = {n.id: len(n.inputs) for n in self.nodes}
        queue: List[int] = [n.id for n in self.nodes if indeg[n.id] == 0]
        order: List[int] = []

        while queue:
            nid = queue.pop(0)
            order.append(nid)
            for nxt in self.adj[nid]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)

        if len(order) != len(self.nodes):
            raise RuntimeError("Graph is not DAG (cycle detected?)")
        return [self.nodes[i] for i in order]

    def find_inputs(self) -> List[FxNode]:
        """Return placeholder nodes (graph inputs)."""
        return [n for n in self.nodes if n.op == "placeholder"]

    def find_outputs(self) -> List[FxNode]:
        """Return output nodes."""
        return [n for n in self.nodes if n.op == "output"]

    def summary(self) -> str:
        """Return a human-readable summary string."""
        total = len(self.nodes)
        by_op: Dict[str, int] = {}
        for n in self.nodes:
            by_op[n.op] = by_op.get(n.op, 0) + 1

        lines = []
        lines.append(f"Total nodes: {total}")
        lines.append("By op type:")
        for k in sorted(by_op.keys()):
            lines.append(f"  {k:15s}: {by_op[k]:4d}")

        inputs = self.find_inputs()
        outputs = self.find_outputs()
        lines.append(f"Inputs ({len(inputs)}): " + ", ".join(n.name for n in inputs))
        lines.append(f"Outputs({len(outputs)}): " + ", ".join(n.name for n in outputs))
        return "\n".join(lines)

    # ------------- export -------------

    def to_json_dict(self) -> Dict:
        """
        Export to a simple JSON structure:

        {
            "nodes": [
               { "id": 0, "name": "...", "op": "...", "target": "...",
                 "shape": [...], "dtype": "...", "inputs": [1,2,...] },
               ...
            ]
        }

        Later you can map this structure into the exact STG schema.
        """
        return {
            "nodes": [asdict(n) for n in self.topo_sort()]
        }


# --------------------------
# Parsing helpers
# --------------------------


def extract_arg_names(args_str: str, known_names: Set[str]) -> List[str]:
    """
    Extract FX node names that appear in the args string.

    The args in your JSON look like: "(x,)", "(layer1_0_bn3, layer1_0_downsample_1)",
    "(avgpool, 1)" etc.

    We simply regex all identifier-like tokens and keep those that are in
    known_names.
    """
    if not args_str:
        return []

    # Grab all Python identifier-like tokens
    tokens = re.findall(r"[A-Za-z_]\w*", args_str)
    # Keep only those that correspond to other node names
    return [t for t in tokens if t in known_names]


def load_fx_graph(json_path: str) -> FxGraph:
    """Load FX JSON and build an FxGraph object."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw_nodes = json.load(f)

    # raw_nodes is a list of dicts like:
    # { "name": "...", "op": "...", "target": "...",
    #   "args": "(...)", "kwargs": "{}", "shape": [...], "dtype": "..." }

    # First collect all names so we know what can be a dependency
    all_names: Set[str] = {n["name"] for n in raw_nodes}

    fx_nodes: List[FxNode] = []
    for idx, n in enumerate(raw_nodes):
        name = n["name"]
        op = n.get("op", "")
        target = n.get("target", "")
        shape = n.get("shape", [])
        dtype = n.get("dtype", "")

        # Parse args to find predecessors
        args_str = n.get("args", "")
        pred_names = extract_arg_names(args_str, all_names)
        # input IDs will be filled in a second pass when we know name→id mapping
        fx_nodes.append(
            FxNode(
                id=idx,
                name=name,
                op=op,
                target=target,
                shape=shape,
                dtype=dtype,
                inputs=[],  # temporary
            )
        )

    # Build name → id map
    name_to_id: Dict[str, int] = {n.name: n.id for n in fx_nodes}

    # Second pass: resolve input IDs
    for n_raw, node in zip(raw_nodes, fx_nodes):
        args_str = n_raw.get("args", "")
        pred_names = extract_arg_names(args_str, set(name_to_id.keys()))
        node.inputs = [name_to_id[p] for p in pred_names]

    return FxGraph(fx_nodes)


# --------------------------
# CLI
# --------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Convert FX IR JSON into a simple graph JSON."
    )
    parser.add_argument(
        "--fx-json",
        required=True,
        help="Path to FX IR JSON (e.g. ResNet50_fx_ir.json)",
    )
    parser.add_argument(
        "--out",
        required=False,
        default="graph.json",
        help="Output JSON path for the graph (default: graph.json)",
    )
    args = parser.parse_args()

    graph = load_fx_graph(args.fx_json)
    print(graph.summary())
    out_dict = graph.to_json_dict()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=2)

    print(f"\nGraph JSON written to: {args.out}")


if __name__ == "__main__":
    main()
