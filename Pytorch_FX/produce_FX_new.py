"""
PyTorch FX Graph Generation for LLaMA3 FSDP QLoRA (FSDP Multi-GPU Version)
============================================================================
This script attempts to generate a real PyTorch FX trace of the llama3_fsdp_qlora
model with FSDP (Fully Sharded Data Parallel) support.

Strategy:
1. Initialize distributed training with proper backend
2. Load model with FSDP wrapping
3. Attempt FX tracing before FSDP wrapping
4. Export graph to JSON format

Note: This requires proper GPU setup and may need multiple GPUs for full FSDP.
"""

import os
import sys
import json
import torch
import torch.fx as fx
import torch.distributed as dist
from typing import Dict, Any, Tuple

# Add TraceGen to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tracegen_path = os.path.join(project_root, 'TraceGen')
if tracegen_path not in sys.path:
    sys.path.insert(0, tracegen_path)


def init_distributed():
    """Initialize distributed training for FSDP."""
    # Set environment variables for single-GPU distributed mode
    os.environ.setdefault('RANK', '0')
    os.environ.setdefault('WORLD_SIZE', '1')
    os.environ.setdefault('LOCAL_RANK', '0')
    os.environ.setdefault('MASTER_ADDR', 'localhost')
    os.environ.setdefault('MASTER_PORT', '29500')

    if not dist.is_initialized():
        # Use gloo backend on Windows, nccl on Linux
        import platform
        backend = 'gloo' if platform.system() == 'Windows' else 'nccl'

        # For single GPU, use file:// init method to avoid libuv issues
        import tempfile
        temp_dir = tempfile.gettempdir()
        init_file = os.path.join(temp_dir, 'torch_dist_init')

        try:
            dist.init_process_group(
                backend=backend,
                init_method=f'file:///{init_file}',
                world_size=1,
                rank=0
            )
            print(f"[OK] Initialized distributed with {backend} backend")
        except Exception as e:
            print(f"[WARNING] Could not initialize distributed: {e}")
            print("[INFO] Continuing without distributed initialization...")
            return False

    return True


def trace_before_fsdp():
    """
    Strategy 1: Trace the model BEFORE applying FSDP wrapper.
    This is the most promising approach for getting a real FX trace.
    """
    from models.llama3_fsdp_qlora import _build_tokenizer, _build_model

    print("\n" + "="*70)
    print("STRATEGY 1: FX Tracing BEFORE FSDP Wrapping")
    print("="*70)

    # Build model without FSDP
    print("\n[1/4] Loading model components...")
    tokenizer = _build_tokenizer()
    model = _build_model(tokenizer)

    # Move to GPU
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        model = model.to(device)
        print(f"[OK] Model on {device}")
    else:
        device = torch.device("cpu")
        model = model.to(device)
        print(f"[OK] Model on CPU")

    # Unwrap PEFT to get base model
    print("\n[2/4] Unwrapping PEFT/LoRA layers...")
    if hasattr(model, 'base_model'):
        base_model = model.base_model.model
        print(f"[OK] Unwrapped to: {type(base_model).__name__}")
    else:
        base_model = model
        print(f"[OK] Using: {type(base_model).__name__}")

    # Try different tracing methods
    print("\n[3/4] Attempting FX symbolic tracing...")

    # Method 1: Trace with leaf modules
    try:
        print("\n  [Method 1/4] Leaf module tracing...")
        from torch.fx import Tracer
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer

        class FSDPAwareTracer(Tracer):
            """Tracer that treats decoder layers as leaf modules."""
            def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
                # Treat decoder layers as leaves
                if isinstance(m, LlamaDecoderLayer):
                    return True
                # Also treat these as leaves
                leaf_types = (
                    torch.nn.Linear,
                    torch.nn.Embedding,
                    torch.nn.LayerNorm,
                )
                return super().is_leaf_module(m, module_qualified_name) or isinstance(m, leaf_types)

        tracer = FSDPAwareTracer()
        graph = tracer.trace(base_model)
        traced_model = fx.GraphModule(base_model, graph)

        num_nodes = len(list(traced_model.graph.nodes))
        print(f"  [SUCCESS] Traced with {num_nodes} nodes!")
        return traced_model, device

    except Exception as e1:
        print(f"  [FAILED] {type(e1).__name__}: {str(e1)[:100]}")

    # Method 2: Symbolic trace with wraps
    try:
        print("\n  [Method 2/4] Direct symbolic_trace...")
        traced_model = fx.symbolic_trace(base_model)
        num_nodes = len(list(traced_model.graph.nodes))
        print(f"  [SUCCESS] Traced with {num_nodes} nodes!")
        return traced_model, device

    except Exception as e2:
        print(f"  [FAILED] {type(e2).__name__}: {str(e2)[:100]}")

    # Method 3: Trace individual forward pass
    try:
        print("\n  [Method 3/4] Tracing with concrete inputs...")

        # Create dummy inputs
        dummy_input_ids = torch.randint(0, 32000, (1, 64), device=device)
        dummy_attention_mask = torch.ones((1, 64), device=device, dtype=torch.long)

        # Use torch.fx.Tracer with concrete args
        from torch.fx.experimental.proxy_tensor import make_fx

        def forward_wrapper(input_ids, attention_mask):
            return base_model(input_ids=input_ids, attention_mask=attention_mask)

        traced_model = make_fx(forward_wrapper)(dummy_input_ids, dummy_attention_mask)
        num_nodes = len(list(traced_model.graph.nodes))
        print(f"  [SUCCESS] Traced with {num_nodes} nodes!")
        return traced_model, device

    except Exception as e3:
        print(f"  [FAILED] {type(e3).__name__}: {str(e3)[:100]}")

    # Method 4: Use torch.export (PyTorch 2.0+)
    try:
        print("\n  [Method 4/4] Using torch.export...")

        if not hasattr(torch, 'export'):
            raise RuntimeError("torch.export not available")

        # Create dummy inputs
        dummy_input_ids = torch.randint(0, 32000, (1, 64), device=device)
        dummy_attention_mask = torch.ones((1, 64), device=device, dtype=torch.long)

        # Export with dynamic shapes disabled
        exported_program = torch.export.export(
            base_model,
            (dummy_input_ids,),
            kwargs={'attention_mask': dummy_attention_mask},
            strict=False
        )

        traced_model = exported_program.module()
        print(f"  [SUCCESS] Exported successfully!")
        return traced_model, device

    except Exception as e4:
        print(f"  [FAILED] {type(e4).__name__}: {str(e4)[:100]}")

    print("\n[FAILED] All FX tracing methods failed.")
    return None, device


def trace_with_fsdp():
    """
    Strategy 2: Load the full FSDP model and attempt to trace.
    This is less likely to work but worth trying.
    """
    from models.llama3_fsdp_qlora import load_llama3_fsdp_qlora

    print("\n" + "="*70)
    print("STRATEGY 2: FX Tracing WITH FSDP Wrapping")
    print("="*70)

    try:
        print("\n[1/2] Loading FSDP-wrapped model...")
        model, make_io = load_llama3_fsdp_qlora()
        print("[OK] FSDP model loaded")

        # Unwrap FSDP
        print("\n[2/2] Unwrapping FSDP layers...")
        if hasattr(model, '_fsdp_wrapped_module'):
            base_model = model._fsdp_wrapped_module
            print(f"[OK] Unwrapped FSDP: {type(base_model).__name__}")
        elif hasattr(model, 'module'):
            base_model = model.module
            print(f"[OK] Unwrapped: {type(base_model).__name__}")
        else:
            base_model = model
            print(f"[INFO] Using: {type(base_model).__name__}")

        # Try tracing
        print("\n[3/2] Attempting to trace FSDP model...")
        traced_model = fx.symbolic_trace(base_model)
        num_nodes = len(list(traced_model.graph.nodes))
        print(f"[SUCCESS] Traced with {num_nodes} nodes!")

        device = next(model.parameters()).device
        return traced_model, device

    except Exception as e:
        print(f"[FAILED] {type(e).__name__}: {e}")
        return None, None


def extract_node_info(node: fx.Node, example_value=None) -> Dict[str, Any]:
    """Extract information from FX graph node."""
    node_info = {
        "name": node.name,
        "op": node.op,
        "target": str(node.target),
        "args": str(node.args),
        "kwargs": str(node.kwargs),
    }

    # Add shape/dtype info if available
    if example_value is not None:
        if isinstance(example_value, torch.Tensor):
            node_info["shape"] = list(example_value.shape)
            node_info["dtype"] = str(example_value.dtype)

    return node_info


def save_fx_graph(traced_model, output_path: str):
    """Save FX graph to JSON."""
    print("\n" + "="*70)
    print("Extracting and Saving FX Graph")
    print("="*70)

    graph_nodes = []

    print("\nExtracting nodes...")
    for i, node in enumerate(traced_model.graph.nodes):
        example_value = node.meta.get('example_value') if hasattr(node, 'meta') else None
        node_info = extract_node_info(node, example_value)
        graph_nodes.append(node_info)

        # Print first 50 nodes
        if i < 50:
            print(f"  [{i+1:3d}] {node.name:35s} {node.op:15s} {str(node.target)[:30]}")

    if len(graph_nodes) > 50:
        print(f"  ... ({len(graph_nodes) - 50} more nodes)")

    # Save to JSON
    print(f"\nSaving to: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(graph_nodes, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved {len(graph_nodes)} nodes")

    # Statistics
    print("\n" + "="*70)
    print("FX Graph Statistics")
    print("="*70)
    print(f"Total nodes: {len(graph_nodes)}")

    op_counts = {}
    for node in graph_nodes:
        op = node['op']
        op_counts[op] = op_counts.get(op, 0) + 1

    print("\nNode types:")
    for op, count in sorted(op_counts.items()):
        print(f"  {op:20s}: {count:5d}")

    return len(graph_nodes)


def main():
    """Main execution."""
    print("="*70)
    print("PyTorch FX Generation - FSDP Version")
    print("="*70)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Initialize distributed (optional for single GPU)
    print("\n" + "="*70)
    print("Initializing Distributed Environment")
    print("="*70)
    dist_initialized = init_distributed()

    # Try Strategy 1: Trace before FSDP
    traced_model, device = trace_before_fsdp()

    # If that failed, try Strategy 2: Trace with FSDP
    if traced_model is None and dist_initialized:
        traced_model, device = trace_with_fsdp()

    # Save results
    if traced_model is not None:
        output_path = os.path.join(
            os.path.dirname(__file__),
            "llama3_fsdp_qlora_fx_ir_FSDP.json"
        )

        num_nodes = save_fx_graph(traced_model, output_path)

        print("\n" + "="*70)
        print("[SUCCESS] FX Graph Generation Completed!")
        print("="*70)
        print(f"Output: {output_path}")
        print(f"Nodes: {num_nodes}")
        print("\nThis is a REAL PyTorch FX trace (not manually constructed)!")

    else:
        print("\n" + "="*70)
        print("[FAILED] Could not generate FX trace")
        print("="*70)
        print("\nReason: LLaMA 3 architecture is too complex for FX symbolic tracing.")
        print("The model contains dynamic control flow and operations that FX cannot capture.")
        print("\nRecommendations:")
        print("  1. Use the manually constructed graph (produce_FX.py)")
        print("  2. Use torch.compile() with 'reduce-overhead' mode instead")
        print("  3. Use TorchScript or ONNX export for production deployment")
        print("  4. Consider using torch profiler for performance analysis")

        return 1

    # Cleanup
    if dist.is_initialized():
        dist.destroy_process_group()
        print("\n[OK] Cleaned up distributed process group")

    return 0


if __name__ == "__main__":
    exit(main())
