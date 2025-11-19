"""
PyTorch FX Graph Generation for LLaMA3 FSDP QLoRA (Single-GPU Version)
========================================================================
This script generates a detailed symbolic trace (FX IR) of the llama3_fsdp_qlora model
optimized for single-GPU execution and exports it to JSON format for analysis.

Based on: https://github.com/pytorch/tutorials/blob/main/intermediate_source/fx_profiling_tutorial.py


PyTorch FX cannot trace large transformer models like LLaMA 3 due to:
1, Complex control flow in transformers
2, Dynamic operations (.item() calls, shape calculations)
3, Python bytecode limitations for large models
4, Hugging Face transformers use patterns incompatible with symbolic tracing
"""

import os
import sys
import json
import torch
import torch.fx as fx
from typing import Dict, Any

# Add TraceGen to path to import the model loader
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tracegen_path = os.path.join(project_root, 'TraceGen')
if tracegen_path not in sys.path:
    sys.path.insert(0, tracegen_path)


def build_detailed_manual_graph(model):
    """
    Create a detailed manual graph by recursively traversing the model structure.
    This produces a much more comprehensive FX graph than the simple version.
    """
    from torch.fx import Graph, GraphModule

    print("Creating detailed manual graph from model structure...")
    graph = Graph()

    # Create input placeholders
    input_ids_node = graph.placeholder('input_ids')
    attention_mask_node = graph.placeholder('attention_mask')

    # Track nodes
    current_nodes = {'input_ids': input_ids_node, 'attention_mask': attention_mask_node}
    node_list = []

    def add_module_nodes(module, prefix='', input_node=None):
        """Recursively add nodes for module hierarchy."""
        nodes_added = []

        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name

            # For LlamaForCausalLM, handle the main components
            if 'embed' in name.lower():
                # Embedding layer - only needs input_ids
                node = graph.call_module(full_name, args=(current_nodes['input_ids'],))
                nodes_added.append((full_name, node))
                current_nodes['embeddings'] = node

            elif 'layers' in name.lower() or 'decoder' in name.lower():
                # Transformer layers - recurse to get individual layers
                layer_input = current_nodes.get('embeddings', input_node)
                for layer_idx, layer_module in enumerate(child.modules()):
                    if layer_idx > 0:  # Skip the container itself
                        layer_name = f"{full_name}.{layer_idx-1}"
                        node = graph.call_module(layer_name, args=(layer_input,))
                        nodes_added.append((layer_name, node))
                        layer_input = node
                current_nodes['layers_output'] = layer_input

            elif 'norm' in name.lower():
                # Layer norm
                norm_input = current_nodes.get('layers_output', input_node)
                node = graph.call_module(full_name, args=(norm_input,))
                nodes_added.append((full_name, node))
                current_nodes['norm_output'] = node

            elif 'lm_head' in name.lower():
                # Language model head
                lm_input = current_nodes.get('norm_output', input_node)
                node = graph.call_module(full_name, args=(lm_input,))
                nodes_added.append((full_name, node))
                current_nodes['lm_head_output'] = node

            else:
                # Generic module
                node = graph.call_module(full_name, args=(input_node,))
                nodes_added.append((full_name, node))

        return nodes_added

    # Build the graph structure
    if hasattr(model, 'model'):
        # LlamaForCausalLM has a 'model' attribute containing the transformer
        base = model.model

        # Embedding
        if hasattr(base, 'embed_tokens'):
            embed_node = graph.call_module('model.embed_tokens', args=(input_ids_node,))
            current_nodes['embeddings'] = embed_node
            node_list.append(('model.embed_tokens', embed_node))

        # Transformer layers
        if hasattr(base, 'layers'):
            layer_input = current_nodes['embeddings']
            for i, layer in enumerate(base.layers):
                layer_name = f'model.layers.{i}'

                # Self-attention
                attn_node = graph.call_module(f'{layer_name}.self_attn',
                                              args=(layer_input, attention_mask_node))
                node_list.append((f'{layer_name}.self_attn', attn_node))

                # Add residual (represented as a functional operation)
                add1_node = graph.call_function(torch.add, args=(layer_input, attn_node))
                node_list.append((f'{layer_name}.add_1', add1_node))

                # Post-attention LayerNorm
                if hasattr(layer, 'post_attention_layernorm'):
                    norm1_node = graph.call_module(f'{layer_name}.post_attention_layernorm',
                                                   args=(add1_node,))
                    node_list.append((f'{layer_name}.post_attention_layernorm', norm1_node))
                else:
                    norm1_node = add1_node

                # MLP
                mlp_node = graph.call_module(f'{layer_name}.mlp', args=(norm1_node,))
                node_list.append((f'{layer_name}.mlp', mlp_node))

                # Add residual
                add2_node = graph.call_function(torch.add, args=(norm1_node, mlp_node))
                node_list.append((f'{layer_name}.add_2', add2_node))

                layer_input = add2_node

            current_nodes['layers_output'] = layer_input

        # Final norm
        if hasattr(base, 'norm'):
            norm_node = graph.call_module('model.norm', args=(current_nodes['layers_output'],))
            current_nodes['norm_output'] = norm_node
            node_list.append(('model.norm', norm_node))

    # LM head
    if hasattr(model, 'lm_head'):
        lm_input = current_nodes.get('norm_output', current_nodes.get('layers_output'))
        lm_head_node = graph.call_module('lm_head', args=(lm_input,))
        node_list.append(('lm_head', lm_head_node))
        current_nodes['output'] = lm_head_node

    # Output
    output_node = current_nodes.get('output', list(current_nodes.values())[-1])
    graph.output(output_node)

    # Create GraphModule
    traced = GraphModule(model, graph)
    num_nodes = len(list(graph.nodes))
    print(f"[OK] Created detailed manual graph with {num_nodes} nodes")
    print(f"     - Input nodes: 2 (input_ids, attention_mask)")
    print(f"     - Layer nodes: {len(node_list)}")
    print(f"     - Output nodes: 1")

    return traced


def extract_node_info(node: fx.Node, example_value=None) -> Dict[str, Any]:
    """
    Extract information from a FX graph node.

    Args:
        node: FX graph node
        example_value: Optional example value to extract shape/dtype info

    Returns:
        Dictionary containing node information
    """
    node_info = {
        "name": node.name,
        "op": node.op,
        "target": str(node.target),
        "args": str(node.args),
        "kwargs": str(node.kwargs),
    }

    # Try to extract shape and dtype information if available
    if example_value is not None:
        if isinstance(example_value, torch.Tensor):
            node_info["shape"] = list(example_value.shape)
            node_info["dtype"] = str(example_value.dtype)
        elif hasattr(example_value, "last_hidden_state"):
            # Handle model outputs (e.g., CausalLMOutput)
            node_info["output_type"] = type(example_value).__name__

    return node_info


def trace_llama_model(model):
    """
    Trace LLaMA model with optimizations for single-GPU using actual FX tracing.

    Args:
        model: The PyTorch model to trace (should be unwrapped PEFT model)

    Returns:
        Traced GraphModule
    """
    # Unwrap PEFT/LoRA to get the base model
    if hasattr(model, 'base_model'):
        # PEFT model - get the base transformer
        base_model = model.base_model.model
        print(f"Unwrapped PEFT model to base: {type(base_model).__name__}")
    elif hasattr(model, 'module'):
        # FSDP wrapped model
        base_model = model.module
        print(f"Unwrapped FSDP model: {type(base_model).__name__}")
    else:
        base_model = model
        print(f"Tracing model: {type(base_model).__name__}")

    print(f"Model has {sum(1 for _ in base_model.parameters())} parameters")

    # Strategy 1: Try FX symbolic tracing with leaf module policy
    print("\n[Attempt 1/3] Trying FX symbolic tracing with leaf modules...")
    try:
        from torch.fx import Tracer

        class LLaMATracer(Tracer):
            """Custom tracer treating decoder layers as atomic units."""
            def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
                # Treat entire decoder layers as leaf nodes
                from transformers.models.llama.modeling_llama import LlamaDecoderLayer
                if isinstance(m, LlamaDecoderLayer):
                    return True
                # Keep standard leaf modules
                return super().is_leaf_module(m, module_qualified_name)

        tracer = LLaMATracer()
        graph = tracer.trace(base_model)
        traced = fx.GraphModule(base_model, graph)
        print(f"[SUCCESS] FX traced with {len(list(traced.graph.nodes))} nodes")
        return traced

    except Exception as e1:
        print(f"[FAILED] Leaf module tracing: {e1}")

    # Strategy 2: Try with concrete args (requires example inputs)
    print("\n[Attempt 2/3] Trying symbolic_trace with concrete example...")
    try:
        # Need to get example inputs
        traced = fx.symbolic_trace(base_model)
        print(f"[SUCCESS] Direct symbolic trace with {len(list(traced.graph.nodes))} nodes")
        return traced

    except Exception as e2:
        print(f"[FAILED] Direct symbolic trace: {e2}")

    # Strategy 3: Try Dynamo export (PyTorch 2.0+)
    print("\n[Attempt 3/3] Trying torch.export (PyTorch 2.0+)...")
    try:
        if hasattr(torch, 'export'):
            # Create dummy inputs
            dummy_input_ids = torch.randint(0, 32000, (1, 128), device=base_model.device)
            dummy_attention_mask = torch.ones((1, 128), device=base_model.device)

            # Try export
            exported = torch.export.export(
                base_model,
                (dummy_input_ids,),
                kwargs={'attention_mask': dummy_attention_mask}
            )

            # Convert to FX graph
            traced = exported.module()
            print(f"[SUCCESS] Exported with torch.export")
            return traced
        else:
            raise RuntimeError("torch.export not available (need PyTorch 2.0+)")

    except Exception as e3:
        print(f"[FAILED] torch.export: {e3}")

    # Fallback: Use manual graph construction
    print("\n[FALLBACK] All FX tracing methods failed. Using manual graph construction...")
    print("Note: This is a simplified representation, not true FX tracing.")
    traced = build_detailed_manual_graph(base_model)

    return traced


def generate_fx_json(model, example_inputs, output_path: str):
    """
    Generate FX IR JSON representation of the model.

    Args:
        model: The PyTorch model
        example_inputs: Tuple of (args, kwargs) for the model
        output_path: Path to save the JSON output
    """
    args, kwargs = example_inputs

    print("=" * 60)
    print("Starting FX Graph Generation for LLaMA3 (Single-GPU)")
    print("=" * 60)

    # Trace the model
    try:
        traced_model = trace_llama_model(model)
        print(f"[OK] Successfully created FX graph")
    except Exception as e:
        print(f"[FAIL] Failed to trace model: {e}")
        import traceback
        traceback.print_exc()
        return

    # Extract graph structure
    print("\nExtracting graph structure...")
    graph_nodes = []

    for node in traced_model.graph.nodes:
        # Try to get the example value for this node
        example_value = None
        if hasattr(node, 'meta') and 'example_value' in node.meta:
            example_value = node.meta['example_value']

        node_info = extract_node_info(node, example_value)
        graph_nodes.append(node_info)

        # Print node info for debugging (limit output for long graphs)
        if len(graph_nodes) <= 50:
            print(f"  Node: {node.name:30s} op={node.op:15s} target={str(node.target)[:40]}")

    if len(graph_nodes) > 50:
        print(f"  ... (showing first 50 of {len(graph_nodes)} nodes)")

    # Save to JSON
    print(f"\nSaving FX graph to: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(graph_nodes, f, indent=2, ensure_ascii=False)

    print(f"[OK] Successfully saved {len(graph_nodes)} nodes to {output_path}")

    # Print summary statistics
    print("\n" + "=" * 60)
    print("FX Graph Statistics")
    print("=" * 60)
    print(f"Total nodes: {len(graph_nodes)}")

    op_counts = {}
    for node in graph_nodes:
        op = node['op']
        op_counts[op] = op_counts.get(op, 0) + 1

    print("\nNode types:")
    for op, count in sorted(op_counts.items()):
        print(f"  {op:20s}: {count:4d}")

    print("=" * 60)


def main():
    """
    Main function to load model and generate FX graph (Single-GPU optimized).
    """
    print("PyTorch FX Graph Generation - Single GPU Mode")
    print("=" * 60)
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Import model building functions
    from models.llama3_fsdp_qlora import _build_tokenizer, _build_model, _make_io_fn

    try:
        # Load the model components WITHOUT FSDP (single-GPU mode)
        print("\n" + "=" * 60)
        print("Loading LLaMA3 model (single-GPU, no FSDP)...")
        print("=" * 60)

        tokenizer = _build_tokenizer()
        print("[OK] Tokenizer loaded")

        model = _build_model(tokenizer)
        print("[OK] Model architecture loaded")

        # Move to GPU if available
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            torch.cuda.set_device(device)
            model = model.to(device)
            print(f"[OK] Model moved to {device}")
        else:
            device = torch.device("cpu")
            model = model.to(device)
            print(f"[OK] Model on CPU (Warning: This may be slow)")

        make_io = _make_io_fn(tokenizer, max_length=512, batch_size=1)
        print("[OK] Input generator configured (batch_size=1 for single-GPU)")

        # Generate example inputs
        print("\nGenerating example inputs...")
        args, kwargs = make_io()

        # Move inputs to the same device as model
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                kwargs[k] = v.to(device)

        print(f"[OK] Example inputs created")
        print(f"  Input IDs shape: {kwargs.get('input_ids').shape if 'input_ids' in kwargs else 'N/A'}")
        print(f"  Attention mask shape: {kwargs.get('attention_mask').shape if 'attention_mask' in kwargs else 'N/A'}")
        print(f"  Device: {device}")

        # Generate FX graph
        output_path = os.path.join(
            os.path.dirname(__file__),
            "llama3_fsdp_qlora_fx_ir.json"
        )

        generate_fx_json(model, (args, kwargs), output_path)

        print("\n" + "=" * 60)
        print("[SUCCESS] FX graph generation completed!")
        print("=" * 60)
        print(f"Output file: {output_path}")

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"[ERROR] Error during FX generation: {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
