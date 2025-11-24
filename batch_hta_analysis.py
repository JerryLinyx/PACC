#!/usr/bin/env python3
"""
Batch HTA Analysis Script
Perform Holistic Trace Analysis on all models and save results to static/HTA directory
"""

import os
import sys
from pathlib import Path
import plotly.io as pio
import plotly.graph_objects as go
from hta.trace_analysis import TraceAnalysis

# Define model list
MODELS = {
    1: "BERT-Large-QA",
    2: "DeepSeek-R1-Distill-Qwen-7B",
    3: "Gemma-2-9B",
    4: "LLaMA-3.1-8B",
    5: "Llama-3.2-3B-Instruct",
    6: "Mistral-7B-v0.3",
    7: "Qwen2.5-7B",
    8: "ResNet50",
    9: "RetinaNet",
    10: "RNN-T",
}

# Define paths
BASE_DIR = Path(__file__).parent
TRACE_DIR = BASE_DIR / "mlperf_traces" / "Analysis"
OUTPUT_DIR = BASE_DIR / "static" / "HTA"

def ensure_output_dir(model_name):
    """Ensure output directory exists"""
    model_output_dir = OUTPUT_DIR / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)
    return model_output_dir

def save_plotly_figures(output_dir, prefix="figure"):
    """
    Save all currently displayed Plotly figures to PNG files
    
    Args:
        output_dir: Directory to save figures
        prefix: Prefix for figure filenames
    """
    try:
        # Get the current Plotly renderer's figures
        # This is a workaround since HTA generates figures but doesn't return them
        import plotly.io as pio
        
        # Try to capture figures from the default renderer
        # Note: This might not work in all cases
        print(f"📊 Attempting to save Plotly figures to {output_dir}")
        
    except Exception as e:
        print(f"⚠️  Could not save Plotly figures: {e}")

def analyze_model(model_id, model_name):
    """
    Perform HTA analysis on a single model
    
    Args:
        model_id: Model ID
        model_name: Model name
    """
    print(f"\n{'='*80}")
    print(f"Analyzing model [{model_id}]: {model_name}")
    print(f"{'='*80}")
    
    # Check if trace directory exists
    trace_path = TRACE_DIR / model_name
    if not trace_path.exists():
        print(f"⚠️  Warning: Trace directory does not exist: {trace_path}")
        return False
    
    # Create output directory
    output_dir = ensure_output_dir(model_name)
    
    # List to capture figures
    captured_figures = []
    
    # Monkey-patch Plotly's show method to capture figures
    original_show = go.Figure.show
    def capture_show(self, *args, **kwargs):
        captured_figures.append(self)
        return None
    
    try:
        # Apply monkey patch
        go.Figure.show = capture_show
        
        # Initialize TraceAnalysis
        print(f"Loading trace files: {trace_path}")
        analyzer = TraceAnalysis(trace_dir=str(trace_path))
        
        # 1. Temporal Breakdown Analysis
        print(f"📊 Generating temporal breakdown analysis...")
        time_spent_df = analyzer.get_temporal_breakdown(visualize=True)
        
        # Save temporal breakdown data
        time_csv_path = output_dir / "temporal_breakdown.csv"
        time_spent_df.to_csv(time_csv_path)
        print(f"✅ Temporal breakdown data saved: {time_csv_path}")
        
        # Save temporal breakdown chart (HTML and PNG)
        if len(captured_figures) > 0:
            temporal_fig = captured_figures[-1]
            # Save as HTML
            temporal_html_path = output_dir / "temporal_breakdown.html"
            temporal_fig.write_html(str(temporal_html_path))
            print(f"✅ Temporal breakdown HTML saved: {temporal_html_path}")
            # Save as PNG
            try:
                temporal_png_path = output_dir / "temporal_breakdown.png"
                temporal_fig.write_image(str(temporal_png_path), width=1400, height=900, scale=2)
                print(f"✅ Temporal breakdown PNG saved: {temporal_png_path}")
            except Exception as e:
                print(f"⚠️  Could not save PNG (kaleido may not be installed): {e}")
        
        # 2. GPU Kernel Breakdown Analysis
        print(f"🔧 Generating GPU kernel breakdown analysis...")
        num_figs_before_kernel = len(captured_figures)
        
        kernel_type_metrics_df, kernel_metrics_df = analyzer.get_gpu_kernel_breakdown(
            visualize=True,
            duration_ratio=0.8,
            num_kernels=5,
            include_memory_kernels=True
        )
        
        # Save kernel type data
        kernel_type_csv_path = output_dir / "kernel_type_metrics.csv"
        kernel_type_metrics_df.to_csv(kernel_type_csv_path)
        print(f"✅ Kernel type metrics saved: {kernel_type_csv_path}")
        
        # Save kernel detailed data
        kernel_csv_path = output_dir / "kernel_metrics.csv"
        kernel_metrics_df.to_csv(kernel_csv_path)
        print(f"✅ Kernel metrics saved: {kernel_csv_path}")
        
        # Save all kernel breakdown figures
        kernel_figs = captured_figures[num_figs_before_kernel:]
        for idx, fig in enumerate(kernel_figs):
            # Save as HTML
            kernel_html_path = output_dir / f"kernel_breakdown_{idx+1}.html"
            fig.write_html(str(kernel_html_path))
            print(f"✅ Kernel breakdown {idx+1} HTML saved: {kernel_html_path}")
            # Save as PNG
            try:
                kernel_png_path = output_dir / f"kernel_breakdown_{idx+1}.png"
                fig.write_image(str(kernel_png_path), width=1400, height=900, scale=2)
                print(f"✅ Kernel breakdown {idx+1} PNG saved: {kernel_png_path}")
            except Exception as e:
                print(f"⚠️  Could not save PNG for kernel_breakdown_{idx+1}: {e}")
        
        # Restore original show method
        go.Figure.show = original_show
        
        # 3. Generate summary report
        generate_summary_report(model_name, output_dir, time_spent_df, 
                               kernel_type_metrics_df, kernel_metrics_df)
        
        print(f"✅ Model {model_name} analysis completed!")
        return True
        
    except Exception as e:
        # Restore original show method in case of error
        go.Figure.show = original_show
        print(f"❌ Error: Failed to analyze model {model_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def generate_summary_report(model_name, output_dir, time_df, kernel_type_df, kernel_df):
    """Generate analysis summary report"""
    report_path = output_dir / "analysis_summary.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"HTA Analysis Report - {model_name}\n")
        f.write("="*80 + "\n\n")
        
        # Temporal breakdown summary
        f.write("1. Temporal Breakdown Summary\n")
        f.write("-"*80 + "\n")
        f.write(f"{time_df.to_string()}\n\n")
        
        # Kernel type summary
        f.write("2. Kernel Type Summary\n")
        f.write("-"*80 + "\n")
        f.write(f"{kernel_type_df.to_string()}\n\n")
        
        # Top kernels summary
        f.write("3. Top Kernels Summary\n")
        f.write("-"*80 + "\n")
        f.write(f"{kernel_df.head(10).to_string()}\n\n")
    
    print(f"📝 Summary report saved: {report_path}")

def main():
    """Main function"""
    print("🚀 Starting batch HTA analysis")
    print(f"📁 Trace directory: {TRACE_DIR}")
    print(f"📁 Output directory: {OUTPUT_DIR}")
    print(f"📊 Number of models to analyze: {len(MODELS)}")
    
    # Ensure output root directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Statistics
    success_count = 0
    failed_models = []
    
    # Iterate through all models
    for model_id, model_name in MODELS.items():
        success = analyze_model(model_id, model_name)
        if success:
            success_count += 1
        else:
            failed_models.append(model_name)
    
    # Print final statistics
    print(f"\n{'='*80}")
    print("📊 Batch analysis completed!")
    print(f"{'='*80}")
    print(f"✅ Success: {success_count}/{len(MODELS)}")
    print(f"❌ Failed: {len(failed_models)}/{len(MODELS)}")
    
    if failed_models:
        print(f"\nFailed models:")
        for model in failed_models:
            print(f"  - {model}")
    
    print(f"\n📁 All results saved to: {OUTPUT_DIR}")
    
    return 0 if len(failed_models) == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
