# Batch HTA Analysis Script Usage Guide

## Overview

`batch_hta_analysis.py` is an automation script for batch processing HTA (Holistic Trace Analysis) on all models.

## Features

This script analyzes the following 10 models:

1. BERT-Large-QA
2. DeepSeek-R1-Distill-Qwen-7B
3. Gemma-2-9B
4. LLaMA-3.1-8B
5. Llama-3.2-3B-Instruct
6. Mistral-7B-v0.3
7. Qwen2.5-7B
8. ResNet50
9. RetinaNet
10. RNN-T

## Analysis Content

For each model, the script generates:

### 1. Temporal Breakdown Analysis
- **CSV file**: `temporal_breakdown.csv` - Contains metrics like idle_time, compute_time, non_compute_time
- **Image**: `temporal_breakdown.png` - Stacked bar chart of temporal breakdown by rank

### 2. GPU Kernel Breakdown Analysis
- **CSV file**: `kernel_type_metrics.csv` - Kernel type-level statistics
- **CSV file**: `kernel_metrics.csv` - Detailed kernel-level statistics
- **Image**: `kernel_breakdown.png` - Bar chart of top 10 kernels

### 3. Summary Report
- **Text file**: `analysis_summary.txt` - Text summary containing all analysis results

## Usage

### Basic Usage

```bash
# Run the script directly
python batch_hta_analysis.py
```

### Using Virtual Environment (Recommended)

```bash
# If using conda environment
conda activate your_env_name
python batch_hta_analysis.py

# If using venv
source venv/bin/activate
python batch_hta_analysis.py
```

## Output Structure

All analysis results are saved in the `static/HTA/` directory, organized by model name:

```
static/HTA/
├── BERT-Large-QA/
│   ├── temporal_breakdown.csv
│   ├── kernel_type_metrics.csv
│   ├── kernel_metrics.csv
│   └── analysis_summary.txt
├── DeepSeek-R1-Distill-Qwen-7B/
│   └── ...
├── Gemma-2-9B/
│   └── ...
└── ...
```

## Parameter Description

HTA analysis parameters in the script:

- **temporal_breakdown**: 
  - `visualize=False` - Visualization disabled for batch processing

- **gpu_kernel_breakdown**:
  - `visualize=False` - Visualization disabled for batch processing
  - `duration_ratio=0.8` - Show kernels accounting for 80% of total time
  - `num_kernels=5` - Show top 5 kernels
  - `include_memory_kernels=True` - Include memory operation kernels

## Modifying Analysis Parameters

To modify analysis parameters, edit the corresponding function calls in `batch_hta_analysis.py`:

```python
# Modify temporal breakdown parameters
time_spent_df = analyzer.get_temporal_breakdown(visualize=False)

# Modify kernel breakdown parameters
kernel_type_metrics_df, kernel_metrics_df = analyzer.get_gpu_kernel_breakdown(
    visualize=False,
    duration_ratio=0.8,  # Modify here
    num_kernels=5,       # Modify here
    include_memory_kernels=True
)
```

## Troubleshooting

### Issue 1: Trace files not found
**Error**: `⚠️ Warning: Trace directory does not exist`

**Solution**: Ensure the corresponding model's trace files exist in the `mlperf_traces/Analysis/` directory

### Issue 2: Out of memory
**Error**: `MemoryError` or system slowdown

**Solutions**: 
- Analyze only a few models at a time
- Modify the script to comment out some models
- Increase system swap space

## Dependencies

```bash
pip install hta matplotlib pandas
```

## Sample Output

After running the script, you will see output similar to:

```
🚀 Starting batch HTA analysis
📁 Trace directory: /path/to/mlperf_traces/Analysis
📁 Output directory: /path/to/static/HTA
📊 Number of models to analyze: 10

================================================================================
Analyzing model [1]: BERT-Large-QA
================================================================================
📂 Loading trace files: /path/to/mlperf_traces/Analysis/BERT-Large-QA
📊 Generating temporal breakdown analysis...
✅ Temporal breakdown data saved: /path/to/static/HTA/BERT-Large-QA/temporal_breakdown.csv
✅ Temporal breakdown chart saved: /path/to/static/HTA/BERT-Large-QA/temporal_breakdown.png
🔧 Generating GPU kernel breakdown analysis...
✅ Kernel type metrics saved: /path/to/static/HTA/BERT-Large-QA/kernel_type_metrics.csv
✅ Kernel metrics saved: /path/to/static/HTA/BERT-Large-QA/kernel_metrics.csv
✅ Kernel breakdown chart saved: /path/to/static/HTA/BERT-Large-QA/kernel_breakdown.png
📝 Summary report saved: /path/to/static/HTA/BERT-Large-QA/analysis_summary.txt
✅ Model BERT-Large-QA analysis completed!

...

================================================================================
📊 Batch analysis completed!
================================================================================
✅ Success: 10/10
❌ Failed: 0/10

📁 All results saved to: /path/to/static/HTA
```

## Advanced Usage

### Analyze Specific Models Only

Modify the `MODELS` dictionary to keep only the models you want to analyze:

```python
MODELS = {
    8: "ResNet50",
    9: "RetinaNet",
    10: "RNN-T",
}
```

### Add More Analysis

Add more HTA analysis methods in the `analyze_model` function:

```python
# Add communication analysis
comm_comp_df = analyzer.get_comm_comp_overlap(visualize=True)

# Add memory analysis
memory_df = analyzer.get_memory_breakdown(visualize=True)
```

## Related Files

- `HTAnalysis.ipynb` - Original Jupyter notebook analysis example
- `batch_hta_analysis.py` - Batch analysis script
- `static/HTA/` - Analysis results output directory
