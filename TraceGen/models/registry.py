# models/registry.py
import os
import json
from enum import Enum, auto
from dataclasses import dataclass
from typing import Callable, Tuple, Dict, Any

import torch

# ===== Model Enum =====
class ModelId(Enum):
    RESNET50 = auto()
    RETINANET = auto()
    BERT_LARGE_QA = auto()
    RNNT = auto()
    GPTJ_6B = auto()
    LLAMA_3P2_3B = auto()
    LLAMA3_FSDP_QLORA = auto()

# ===== ModelSpec =====
@dataclass
class ModelSpec:
    name: str
    loader: Callable[[], Tuple[torch.nn.Module, Callable[[], Tuple[Tuple, Dict[str, Any]]]]]
    steps: int = 20
    notes: str = ""

# ===== Write meta.json =====
def write_meta(trace_dir: str, spec: ModelSpec, extra: Dict[str, Any]):
    os.makedirs(trace_dir, exist_ok=True)
    meta = {
        "model": spec.name,
        "steps": spec.steps,
        "notes": spec.notes,
        **extra,
    }
    with open(os.path.join(trace_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

# ===== FINAL REGISTRY =====
REGISTRY = {}
