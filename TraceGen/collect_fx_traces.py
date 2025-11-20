"""
PyTorch FX Graph Generation for All Models
==========================================
This script generates PyTorch FX traces for all models registered in TraceGen.
It handles FSDP-wrapped models by unwrapping or summoning full params.

Usage:
    torchrun --nproc_per_node=2 TraceGen/collect_fx_traces.py
"""

import os
import sys
import json
import torch
import torch.fx as fx
import torch.distributed as dist
from typing import Dict, Any
from contextlib import nullcontext
import gc

# Add TraceGen to path to ensure imports work
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Also add parent dir to support running from TraceGen dir directly if needed
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from models.registry import REGISTRY, ModelSpec, ModelId
except ImportError:
    # Fallback if running from project root
    from TraceGen.models.registry import REGISTRY, ModelSpec, ModelId

# Output directory for FX traces
OUTPUT_DIR = os.path.join(parent_dir, "mlperf_traces", "fx")

def init_distributed():
    """Initialize distributed training for FSDP."""
    os.environ.setdefault('RANK', '0')
    os.environ.setdefault('WORLD_SIZE', '1')
    os.environ.setdefault('LOCAL_RANK', '0')
    os.environ.setdefault('MASTER_ADDR', 'localhost')
    os.environ.setdefault('MASTER_PORT', '29500')

    if not dist.is_initialized():
        import platform
        backend = 'gloo' if platform.system() == 'Windows' else 'nccl'
        
        # Use file init for robustness
        import tempfile
        temp_dir = tempfile.gettempdir()
        init_file = os.path.join(temp_dir, 'torch_dist_init_fx_collection')
        
        try:
            dist.init_process_group(
                backend=backend,
                init_method=f'file:///{init_file}',
                world_size=int(os.environ.get('WORLD_SIZE', 1)),
                rank=int(os.environ.get('RANK', 0))
            )
            if int(os.environ.get('RANK', 0)) == 0:
                print(f"[OK] Initialized distributed with {backend} backend")
        except Exception as e:
            print(f"[WARNING] Could not initialize distributed: {e}")
            return False
    return True

def extract_node_info(node: fx.Node, example_value=None) -> Dict[str, Any]:
    """Extract information from FX graph node."""
    node_info = {
        "name": node.name,
        "op": node.op,
        "target": str(node.target),
        "args": str(node.args),
        "kwargs": str(node.kwargs),
    }
    if example_value is not None:
        if isinstance(example_value, torch.Tensor):
            node_info["shape"] = list(example_value.shape)
            node_info["dtype"] = str(example_value.dtype)
    return node_info

def save_fx_graph(traced_model, output_path: str):
    """Save FX graph to JSON."""
    graph_nodes = []
    for node in traced_model.graph.nodes:
        example_value = node.meta.get('example_value') if hasattr(node, 'meta') else None
        node_info = extract_node_info(node, example_value)
        graph_nodes.append(node_info)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(graph_nodes, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] Saved {len(graph_nodes)} nodes to {output_path}")
    return len(graph_nodes)

def trace_model(spec: ModelSpec):
    """Trace a single model."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        print(f"\nProcessing Model: {spec.name}")
    
    try:
        fsdp_model = None
        # Load model
        fsdp_model, input_fn = spec.loader()
        
        # Get base model
        if hasattr(fsdp_model, "_fsdp_wrapped_module"):
            base_model = fsdp_model._fsdp_wrapped_module
        elif hasattr(fsdp_model, "module"):
            base_model = fsdp_model.module
        else:
            base_model = fsdp_model
            
        # Handle PEFT/LoRA unwrapping if present
        if hasattr(base_model, "base_model") and hasattr(base_model.base_model, "model"):
             pass

        device = next(base_model.parameters()).device
        if rank == 0:
            print(f"  Model loaded on {device}")

        # Get dummy inputs
        args, batch = input_fn()
        
        # Move inputs to device
        def to_device(item):
            if isinstance(item, torch.Tensor):
                return item.to(device)
            elif isinstance(item, (list, tuple)):
                return type(item)(to_device(x) for x in item)
            elif isinstance(item, dict):
                return {k: to_device(v) for k, v in item.items()}
            return item

        args = to_device(args)
        batch = to_device(batch)

        traced_model = None
        
        # Strategy 1: Symbolic Trace (Fastest, but often fails on complex models)
        try:
            if rank == 0: print("  Attempting symbolic_trace...")
            traced_model = fx.symbolic_trace(base_model)
            if rank == 0: print("  [SUCCESS] symbolic_trace")
        except Exception as e:
            if rank == 0: print(f"  [FAILED] symbolic_trace: {str(e)[:100]}")

        # Strategy 2: make_fx (Concrete execution, robust)
        if traced_model is None:
            if rank == 0: print("  Attempting make_fx (concrete execution)...")
            try:
                from torch.fx.experimental.proxy_tensor import make_fx
                
                # Flatten args and kwargs for make_fx compatibility
                # make_fx sometimes struggles with **kwargs in the top-level wrapper
                flat_args = list(args)
                kwarg_keys = list(batch.keys())
                flat_kwargs = list(batch.values())
                
                all_args = flat_args + flat_kwargs
                
                def forward_wrapper(*all_args_input):
                    # Reconstruct args and kwargs
                    current_args = all_args_input[:len(flat_args)]
                    current_kwargs_values = all_args_input[len(flat_args):]
                    current_kwargs = dict(zip(kwarg_keys, current_kwargs_values))
                    
                    return base_model(*current_args, **current_kwargs)
                
                # We need full params for execution if FSDP sharded them
                ctx = fsdp_model.summon_full_params(fsdp_model) if hasattr(fsdp_model, "summon_full_params") else nullcontext()
                
                with ctx:
                    traced_model = make_fx(forward_wrapper)(*all_args)
                
                if rank == 0: print("  [SUCCESS] make_fx")
            except Exception as e:
                if rank == 0: print(f"  [FAILED] make_fx (real): {str(e)[:100]}")
                
                # Retry with tracing_mode="symbolic"
                if rank == 0: print("  Attempting make_fx (symbolic)...")
                try:
                    from torch._subclasses.fake_tensor import FakeTensorMode
                    
                    # Re-create context manager as the previous one might be exhausted/closed
                    ctx_retry = fsdp_model.summon_full_params(fsdp_model) if hasattr(fsdp_model, "summon_full_params") else nullcontext()
                    
                    with ctx_retry:
                        with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
                            traced_model = make_fx(forward_wrapper, tracing_mode="symbolic")(*all_args)
                            
                    if rank == 0: print("  [SUCCESS] make_fx (symbolic)")
                except Exception as e_sym:
                    if rank == 0: 
                        print(f"  [FAILED] make_fx (symbolic): {str(e_sym)[:100]}")
                        # import traceback
                        # traceback.print_exc()

        if traced_model is not None:
            output_path = os.path.join(OUTPUT_DIR, f"{spec.name}.json")
            if rank == 0:
                save_fx_graph(traced_model, output_path)
            return True
        else:
            if rank == 0: print(f"  [FAILED] Could not trace {spec.name}")
            return False

    except Exception as e:
        if rank == 0: print(f"  [ERROR] Error processing {spec.name}: {e}")
        return False
    finally:
        # Cleanup to free memory
        del fsdp_model
        if 'base_model' in locals(): del base_model
        if 'traced_model' in locals(): del traced_model
        if 'args' in locals(): del args
        if 'batch' in locals(): del batch
        gc.collect()
        torch.cuda.empty_cache()

def main():
    if not init_distributed():
        print("Failed to init distributed")
        return 1

    rank = dist.get_rank()
    
    if rank == 0:
        print("="*70)
        print("PyTorch FX Generation for All Models")
        print("="*70)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    dist.barrier()

    success_count = 0
    total_count = 0

    # List of models to trace. Uncomment the ones you want to run.
    models_to_trace = [
        # ModelId.RESNET50,
        # ModelId.RETINANET,
        # ModelId.BERT_LARGE_QA,
        # ModelId.RNNT,
        # ModelId.GPTJ_6B,
        # ModelId.LLAMA3_FSDP_QLORA,
        # ModelId.LLAMA3_1_8B_FSDP_QLORA,
        # ModelId.MISTRAL_7B_FSDP_QLORA,
        # ModelId.GEMMA2_9B_FSDP_QLORA,
        # ModelId.QWEN2_5_7B_FSDP_QLORA,
        # ModelId.DEEPSEEK_R1_DISTILL_QWEN_7B_FSDP_QLORA,
    ]

    # Iterate over selected models
    for model_id in models_to_trace:
        if model_id not in REGISTRY:
            if rank == 0:
                print(f"[WARNING] Model ID {model_id} not found in registry. Skipping.")
            continue
            
        spec = REGISTRY[model_id]
        total_count += 1
        if trace_model(spec):
            success_count += 1
        
        dist.barrier()

    if rank == 0:
        print("\n" + "="*70)
        print(f"Completed: {success_count}/{total_count} models traced successfully.")
        print("="*70)

if __name__ == "__main__":
    main()
