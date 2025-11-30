#!/usr/bin/env python3
"""
Analyze synthetic ResNet50 ET trace decoded JSON.

Usage:
    python analyze_resnet50_synthetic.py --decoded-json workload.0.decoded.json
"""

import argparse
import json
from collections import defaultdict
from typing import Dict, Any, List


def get_attr(node: Dict[str, Any], name: str, default=None):
    """Helper to fetch an attribute by name from node['attr']."""
    for a in node.get("attr", []):
        if a.get("name") == name:
            # handle different value types
            if "int64_val" in a:
                return int(a["int64_val"])
            if "uint64_val" in a:
                return int(a["uint64_val"])
            if "string_val" in a:
                return a["string_val"]
            if "string_list" in a:
                return a["string_list"]["values"]
    return default


def classify_macro_type(n: Dict[str, Any]) -> str:
    """Rough macro type: compute / comm / memory / other."""
    t = n.get("type", "")
    if t == "COMP_NODE":
        return "compute"
    if t.startswith("COMM_"):
        return "communication"
    if "MEM" in t:
        return "memory"
    return "other"


def classify_op_category(n: Dict[str, Any]) -> str:
    """
    High-level op category for ResNet50.
    We only use name + op_type heuristics,不用太精细，只是给 macro breakdown 用。
    """
    name = n.get("name", "")
    op_type = get_attr(n, "op_type", "")

    # I/O nodes
    if op_type in ("placeholder", "output"):
        return "io"

    lname = name.lower()

    if "conv" in lname:
        return "conv"
    if "bn" in lname:
        return "bn"
    if "relu" in lname:
        return "relu"
    if "pool" in lname:
        return "pool"
    if "add" in lname or "shortcut" in lname or "downsample_1" in lname:
        # residual connections, elementwise add, etc.
        return "residual"
    return "other"


def analyze(decoded_json_path: str):
    with open(decoded_json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    nodes: List[Dict[str, Any]] = obj.get("nodes", [])
    print(f"Total nodes in decoded trace: {len(nodes)}")

    # 1) Node type breakdown (COMP / COMM / MEM ...)
    type_count = defaultdict(int)
    for n in nodes:
        type_count[n.get("type", "UNKNOWN")] += 1

    print("\n=== Node type breakdown ===")
    for t, c in sorted(type_count.items(), key=lambda x: x[0]):
        print(f"{t:20s}: {c:4d}")

    # 2) Macro breakdown by macro_type (compute / comm / memory / other)
    macro_ops = defaultdict(int)
    macro_nodes = defaultdict(int)
    total_ops = 0

    for n in nodes:
        num_ops = get_attr(n, "num_ops", 0)
        macro = classify_macro_type(n)
        macro_ops[macro] += num_ops
        macro_nodes[macro] += 1
        total_ops += num_ops

    print("\n=== Macro breakdown (by num_ops) ===")
    if total_ops == 0:
        print("Warning: total num_ops is 0; check input file.")
    else:
        for macro, ops in sorted(macro_ops.items(), key=lambda x: x[0]):
            pct = 100.0 * ops / total_ops if total_ops > 0 else 0.0
            print(
                f"{macro:15s}: nodes={macro_nodes[macro]:4d}, "
                f"num_ops={ops:12d}, {pct:6.2f}%"
            )

    # 3) Fine-grained breakdown for compute nodes by op category
    cat_ops = defaultdict(int)
    cat_nodes = defaultdict(int)
    total_compute_ops = 0

    for n in nodes:
        if classify_macro_type(n) != "compute":
            continue
        num_ops = get_attr(n, "num_ops", 0)
        cat = classify_op_category(n)
        cat_ops[cat] += num_ops
        cat_nodes[cat] += 1
        total_compute_ops += num_ops

    print("\n=== Compute breakdown by op category (ResNet50 heuristic) ===")
    if total_compute_ops == 0:
        print("Warning: total compute num_ops is 0; check input file.")
    else:
        for cat, ops in sorted(cat_ops.items(), key=lambda x: x[0]):
            pct = 100.0 * ops / total_compute_ops
            print(
                f"{cat:10s}: nodes={cat_nodes[cat]:4d}, "
                f"num_ops={ops:12d}, {pct:6.2f}%"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Analyze decoded synthetic ET for ResNet50."
    )
    parser.add_argument(
        "--decoded-json",
        required=True,
        help="Path to workload.*.decoded.json from read_et_binary.py",
    )
    args = parser.parse_args()

    analyze(args.decoded_json)


if __name__ == "__main__":
    main()
