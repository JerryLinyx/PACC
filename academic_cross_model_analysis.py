#!/usr/bin/env python3
"""
Academic Cross-Model HTA Analysis
Generates publication-quality visualizations for HTA results.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# --- Configuration ---
# Set academic style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.titlesize'] = 18
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# Define paths
BASE_DIR = Path(__file__).parent
HTA_DIR = BASE_DIR / "static" / "HTA"
OUTPUT_DIR = BASE_DIR / "static" / "HTA" / "academic_analysis"

# Model list
MODELS = [
    "BERT-Large-QA",
    "DeepSeek-R1-Distill-Qwen-7B",
    "Gemma-2-9B",
    "LLaMA-3.1-8B",
    "Llama-3.2-3B-Instruct",
    "Mistral-7B-v0.3",
    "Qwen2.5-7B",
    "ResNet50",
    "RetinaNet",
    "RNN-T",
]

# Shorter names for visualization
MODEL_NAMES = {
    "BERT-Large-QA": "BERT",
    "DeepSeek-R1-Distill-Qwen-7B": "DeepSeek",
    "Gemma-2-9B": "Gemma",
    "LLaMA-3.1-8B": "LLaMA-3.1",
    "Llama-3.2-3B-Instruct": "LLaMA-3.2",
    "Mistral-7B-v0.3": "Mistral",
    "Qwen2.5-7B": "Qwen",
    "ResNet50": "ResNet50",
    "RetinaNet": "RetinaNet",
    "RNN-T": "RNN-T",
}

def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_temporal_data():
    """Load temporal breakdown data (Breakdown 1)"""
    data = []
    for model in MODELS:
        csv_path = HTA_DIR / model / "temporal_breakdown.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, index_col=0)
            # Handle both formats: with and without units
            if 'idle_time(us)' in df.columns:
                df = df.rename(columns={
                    'idle_time(us)': 'idle_time',
                    'compute_time(us)': 'compute_time',
                    'non_compute_time(us)': 'non_compute_time',
                    'kernel_time(us)': 'kernel_time'
                })
            
            # Ensure percentages are calculated if missing
            total_time = df['idle_time'] + df['compute_time'] + df['non_compute_time']
            if 'idle_time_pctg' not in df.columns:
                df['idle_time_pctg'] = (df['idle_time'] / total_time) * 100
                df['compute_time_pctg'] = (df['compute_time'] / total_time) * 100
                df['non_compute_time_pctg'] = (df['non_compute_time'] / total_time) * 100
            
            df['model'] = MODEL_NAMES[model]
            df['model_full'] = model
            data.append(df)
    
    if data:
        return pd.concat(data, ignore_index=True)
    return None

def plot_temporal_breakdown_comparison(df):
    """
    Figure 1: Temporal Breakdown Comparison (Breakdown 1)
    Stacked bar chart sorted by compute efficiency.
    """
    print("📊 Generating Figure 1: Temporal Breakdown Comparison...")
    
    # Aggregate by model (mean across ranks if multiple ranks exist in this file)
    # Note: temporal_breakdown.csv usually has per-rank rows
    agg_df = df.groupby('model')[['compute_time_pctg', 'non_compute_time_pctg', 'idle_time_pctg']].mean()
    
    # Sort by Compute Efficiency (descending)
    agg_df = agg_df.sort_values('compute_time_pctg', ascending=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot stacked bars
    # Colors: Professional academic palette (Compute=Dark Blue, Non-Compute=Light Blue/Grey, Idle=Red/Orange)
    colors = ['#2c7bb6', '#abd9e9', '#d7191c'] # Diverging palette: Blue -> Red
    # Or: Compute (Green), Non-Compute (Yellow), Idle (Red)
    colors = ['#1a9850', '#fee08b', '#d73027'] # Green-Yellow-Red
    
    agg_df.plot(kind='barh', stacked=True, ax=ax, color=colors, width=0.8, edgecolor='black', linewidth=0.5)
    
    # Styling
    ax.set_title('GPU Time Breakdown Across Models', pad=20)
    ax.set_xlabel('Percentage of Total Time (%)')
    ax.set_ylabel('Model')
    ax.set_xlim(0, 100)
    
    # Custom Legend
    handles, labels = ax.get_legend_handles_labels()
    labels = ['Compute', 'Non-Compute', 'Idle']
    ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    
    # Add value labels for Compute Time
    for i, (idx, row) in enumerate(agg_df.iterrows()):
        # Label Compute Time
        if row['compute_time_pctg'] > 5: # Only if visible
            ax.text(row['compute_time_pctg'] / 2, i, f"{row['compute_time_pctg']:.1f}%", 
                    ha='center', va='center', color='white', fontweight='bold', fontsize=10)
        
        # Label Idle Time if it's large
        if row['idle_time_pctg'] > 10:
            x_pos = row['compute_time_pctg'] + row['non_compute_time_pctg'] + row['idle_time_pctg'] / 2
            ax.text(x_pos, i, f"{row['idle_time_pctg']:.1f}%", 
                    ha='center', va='center', color='white', fontweight='bold', fontsize=10)

    plt.tight_layout()
    output_path = OUTPUT_DIR / "Fig1_Temporal_Breakdown.png"
    plt.savefig(output_path)
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_rank_load_balance(df):
    """
    Figure 2: Rank-wise Load Balance (Breakdown 8)
    Compares compute load across ranks for each model.
    """
    print("📊 Generating Figure 2: Rank-wise Load Balance...")
    
    # Check if we have multiple ranks
    if 'rank' not in df.columns or df['rank'].nunique() <= 1:
        print("⚠️  Warning: Not enough rank data for load balance analysis.")
        # Fallback: Just show the distribution if ranks are present but maybe only 0 and 1
    
    # Filter for models that actually have multiple ranks (or at least rank 0 and 1)
    # We'll plot all models, assuming they might have different rank counts
    
    # Prepare data for plotting
    plot_data = df[['model', 'rank', 'compute_time_pctg']].copy()
    plot_data['rank'] = plot_data['rank'].astype(str)
    
    # Sort models by average compute time for consistency with Fig 1
    model_order = df.groupby('model')['compute_time_pctg'].mean().sort_values(ascending=False).index
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Use a grouped bar chart (since ranks are discrete and few)
    sns.barplot(data=plot_data, x='model', y='compute_time_pctg', hue='rank', 
                order=model_order, palette='viridis', ax=ax, edgecolor='black', linewidth=0.5)
    
    # Styling
    ax.set_title('Compute Load Distribution Across Ranks', pad=20)
    ax.set_xlabel('Model')
    ax.set_ylabel('Compute Time (%)')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Legend
    ax.legend(title='Rank', loc='upper right', frameon=True)
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "Fig2_Rank_Load_Balance.png"
    plt.savefig(output_path)
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_kernel_type_distribution():
    """
    Figure 3: Kernel Type Distribution
    """
    print("📊 Generating Figure 3: Kernel Type Distribution...")
    
    data = []
    for model in MODELS:
        csv_path = HTA_DIR / model / "kernel_type_metrics.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            # Expected columns: kernel_type, sum, etc.
            # Check column names
            sum_col = 'sum (us)' if 'sum (us)' in df.columns else 'sum'
            
            # Normalize to percentage
            total_duration = df[sum_col].sum()
            df['percentage'] = (df[sum_col] / total_duration) * 100
            df['model'] = MODEL_NAMES[model]
            data.append(df)
    
    if not data:
        print("⚠️  No kernel type data found.")
        return

    full_df = pd.concat(data, ignore_index=True)
    
    # Pivot for stacked bar chart
    pivot_df = full_df.pivot(index='model', columns='kernel_type', values='percentage').fillna(0)
    
    # Sort by Communication (often the bottleneck) or Computation
    if 'COMPUTATION' in pivot_df.columns:
        pivot_df = pivot_df.sort_values('COMPUTATION', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Academic palette for categories
    # Computation (Blue), Communication (Red), Memory (Green), Other (Grey)
    colors = sns.color_palette("Set2", n_colors=len(pivot_df.columns))
    
    pivot_df.plot(kind='barh', stacked=True, ax=ax, color=colors, width=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_title('Kernel Type Distribution by Duration', pad=20)
    ax.set_xlabel('Percentage of Total Kernel Time (%)')
    ax.set_ylabel('Model')
    ax.set_xlim(0, 100)
    ax.legend(title='Kernel Type', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "Fig3_Kernel_Type_Distribution.png"
    plt.savefig(output_path)
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_comm_comp_ratio(df):
    """
    Figure 4: Communication-to-Computation Ratio
    """
    print("📊 Generating Figure 4: Comm/Comp Ratio...")
    
    # Calculate Ratio
    # Avoid division by zero
    df['comm_comp_ratio'] = df['non_compute_time_pctg'] / df['compute_time_pctg'].replace(0, 1e-6)
    
    # Sort by Ratio
    agg_df = df.groupby('model')['comm_comp_ratio'].mean().sort_values(ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Color map: Red (High Ratio - Bad) to Blue (Low Ratio - Good)
    colors = plt.cm.RdYlBu_r(np.linspace(0, 1, len(agg_df)))
    
    agg_df.plot(kind='bar', ax=ax, color=colors, edgecolor='black', linewidth=0.5)
    
    ax.set_title('Communication-to-Computation Ratio', pad=20)
    ax.set_xlabel('Model')
    ax.set_ylabel('Ratio (Non-Compute / Compute)')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add value labels
    for i, v in enumerate(agg_df):
        ax.text(i, v + 0.05, f"{v:.2f}", ha='center', va='bottom', fontsize=10)
        
    plt.tight_layout()
    output_path = OUTPUT_DIR / "Fig4_Comm_Comp_Ratio.png"
    plt.savefig(output_path)
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_comm_primitive_breakdown():
    """
    Figure 5: Communication Primitive Breakdown
    Parses kernel names to identify primitives (AllReduce, AllGather, etc.)
    """
    print("📊 Generating Figure 5: Communication Primitive Breakdown...")
    
    data = []
    for model in MODELS:
        csv_path = HTA_DIR / model / "kernel_metrics.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            # Filter for COMMUNICATION kernels
            comm_df = df[df['kernel_type'] == 'COMMUNICATION'].copy()
            
            if not comm_df.empty:
                # Identify primitives
                def get_primitive(name):
                    name_lower = name.lower()
                    if 'allreduce' in name_lower: return 'AllReduce'
                    if 'allgather' in name_lower: return 'AllGather'
                    if 'reducescatter' in name_lower: return 'ReduceScatter'
                    if 'broadcast' in name_lower: return 'Broadcast'
                    if 'send' in name_lower or 'recv' in name_lower: return 'P2P'
                    return 'Other'
                
                comm_df['primitive'] = comm_df['name'].apply(get_primitive)
                
                # Sum duration by primitive
                sum_col = 'sum (us)' if 'sum (us)' in comm_df.columns else 'sum'
                primitive_sum = comm_df.groupby('primitive')[sum_col].sum()
                
                # Normalize to percentage of TOTAL COMMUNICATION TIME
                total_comm_time = primitive_sum.sum()
                if total_comm_time > 0:
                    primitive_pct = (primitive_sum / total_comm_time) * 100
                    primitive_pct.name = MODEL_NAMES[model]
                    data.append(primitive_pct)
    
    if not data:
        print("⚠️  No communication kernel data found.")
        return

    # Create DataFrame from list of Series
    pivot_df = pd.DataFrame(data).fillna(0)
    
    # Sort models by AllReduce usage (often the most critical)
    if 'AllReduce' in pivot_df.columns:
        pivot_df = pivot_df.sort_values('AllReduce', ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Palette
    colors = sns.color_palette("Paired", n_colors=len(pivot_df.columns))
    
    pivot_df.plot(kind='bar', stacked=True, ax=ax, color=colors, width=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_title('Communication Primitive Breakdown', pad=20)
    ax.set_xlabel('Model')
    ax.set_ylabel('Percentage of Communication Time (%)')
    ax.set_ylim(0, 100)
    ax.legend(title='Primitive', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "Fig5_Comm_Primitive_Breakdown.png"
    plt.savefig(output_path)
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_rank_comm_load(df):
    """
    Figure 6: Rank-wise Communication Load
    """
    print("📊 Generating Figure 6: Rank-wise Communication Load...")
    
    # Check if we have multiple ranks
    if 'rank' not in df.columns or df['rank'].nunique() <= 1:
        print("⚠️  Warning: Not enough rank data for comm load analysis.")
    
    # Prepare data
    plot_data = df[['model', 'rank', 'non_compute_time_pctg']].copy()
    plot_data['rank'] = plot_data['rank'].astype(str)
    
    # Sort models by avg comm time
    model_order = df.groupby('model')['non_compute_time_pctg'].mean().sort_values(ascending=False).index
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Box plot to show distribution across ranks
    sns.boxplot(data=plot_data, x='model', y='non_compute_time_pctg', 
                order=model_order, palette='Set3', ax=ax, showfliers=False)
    
    # Overlay strip plot for individual points
    sns.stripplot(data=plot_data, x='model', y='non_compute_time_pctg', 
                  order=model_order, color='black', size=4, alpha=0.5, ax=ax)
    
    ax.set_title('Communication Load Distribution Across Ranks', pad=20)
    ax.set_xlabel('Model')
    ax.set_ylabel('Communication Time (%)')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "Fig6_Rank_Comm_Load.png"
    plt.savefig(output_path)
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_macro_workload_characterization():
    """
    Figure 7: Macro Workload Characterization
    Decomposes Total GPU Time into:
    - Computation
    - AllGather
    - ReduceScatter
    - Other Communication
    - Memory/Other
    """
    print("📊 Generating Figure 7: Macro Workload Characterization...")
    
    data = []
    for model in MODELS:
        csv_path = HTA_DIR / model / "kernel_metrics.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            sum_col = 'sum (us)' if 'sum (us)' in df.columns else 'sum'
            
            # Categorize kernels
            def categorize(row):
                ktype = row['kernel_type']
                name = row['name'].lower()
                
                if ktype == 'COMPUTATION':
                    return 'Computation'
                elif ktype == 'COMMUNICATION':
                    if 'allgather' in name: return 'AllGather'
                    if 'reducescatter' in name: return 'ReduceScatter'
                    return 'Other Comm'
                elif ktype == 'MEMORY':
                    return 'Memory'
                else:
                    return 'Other'

            df['category'] = df.apply(categorize, axis=1)
            
            # Sum by category
            cat_sum = df.groupby('category')[sum_col].sum()
            
            # Normalize
            total = cat_sum.sum()
            if total > 0:
                cat_pct = (cat_sum / total) * 100
                cat_pct.name = MODEL_NAMES[model]
                data.append(cat_pct)

    if not data:
        print("⚠️  No data found for macro workload.")
        return

    pivot_df = pd.DataFrame(data).fillna(0)
    
    # Ensure specific order of columns
    desired_order = ['Computation', 'AllGather', 'ReduceScatter', 'Other Comm', 'Memory', 'Other']
    # Filter columns that actually exist
    existing_order = [c for c in desired_order if c in pivot_df.columns]
    # Add any remaining columns
    remaining = [c for c in pivot_df.columns if c not in existing_order]
    final_order = existing_order + remaining
    
    pivot_df = pivot_df[final_order]
    
    # Sort models by Computation %
    if 'Computation' in pivot_df.columns:
        pivot_df = pivot_df.sort_values('Computation', ascending=True)

    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Custom Palette: Premium Low-Saturation (Morandi/Academic Muted)
    color_map = {
        'Computation': '#546E7A',      # Blue Grey (Professional Base)
        'AllGather': '#C44E52',        # Muted Red (Seaborn Muted)
        'ReduceScatter': '#4C72B0',    # Muted Blue (Seaborn Muted)
        'Other Comm': '#8172B3',       # Muted Purple
        'Memory': '#55A868',           # Muted Green
        'Other': '#E0E0E0'             # Light Grey
    }
    colors = [color_map.get(c, '#000000') for c in pivot_df.columns]
    
    pivot_df.plot(kind='barh', stacked=True, ax=ax, color=colors, width=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_title('Macro Workload Characterization', pad=20)
    ax.set_xlabel('Percentage of Total Kernel Time (%)')
    ax.set_ylabel('Model')
    ax.set_xlim(0, 100)
    ax.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "Fig7_Macro_Workload.png"
    plt.savefig(output_path)
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_comm_efficiency_scatter(df):
    """
    Figure 8: Communication Efficiency Scatter
    X-axis: Communication Intensity (Comm/Comp Ratio)
    Y-axis: System Inefficiency (Idle Time %)
    """
    print("📊 Generating Figure 8: Communication Efficiency Scatter...")
    
    # Prepare Data
    # Comm Intensity = Non-Compute / Compute
    df['comm_intensity'] = df['non_compute_time_pctg'] / df['compute_time_pctg'].replace(0, 1e-6)
    
    # Aggregate by model
    agg_df = df.groupby('model')[['comm_intensity', 'idle_time_pctg']].mean()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter plot
    # Size points by something? Maybe constant size for now.
    sns.scatterplot(data=agg_df, x='comm_intensity', y='idle_time_pctg', 
                    s=200, color='#e41a1c', edgecolor='black', ax=ax)
    
    # Add labels
    for model in agg_df.index:
        x = agg_df.loc[model, 'comm_intensity']
        y = agg_df.loc[model, 'idle_time_pctg']
        ax.text(x, y, model, fontsize=11)

    ax.set_title('Communication Intensity vs. System Inefficiency', pad=20)
    ax.set_xlabel('Communication Intensity (Comm / Comp Ratio)')
    ax.set_ylabel('System Inefficiency (Idle Time %)')
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Add trend line?
    # sns.regplot(data=agg_df, x='comm_intensity', y='idle_time_pctg', scatter=False, ax=ax, color='grey', line_kws={'linestyle':'--'})
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "Fig8_Comm_Efficiency_Scatter.png"
    plt.savefig(output_path)
    print(f"✅ Saved: {output_path}")
    plt.close()

def main():
    print("🚀 Starting Academic Cross-Model Analysis...")
    ensure_output_dir()
    
    # Load Data
    temporal_df = load_temporal_data()
    
    if temporal_df is not None:
        # Figure 1
        plot_temporal_breakdown_comparison(temporal_df)
        
        # Figure 2
        plot_rank_load_balance(temporal_df)
        
        # Figure 4
        plot_comm_comp_ratio(temporal_df)
        
        # Figure 6
        plot_rank_comm_load(temporal_df)
        
        # Figure 8 (New)
        plot_comm_efficiency_scatter(temporal_df)
    
    # Figure 3
    plot_kernel_type_distribution()
    
    # Figure 5
    plot_comm_primitive_breakdown()
    
    # Figure 7 (New)
    plot_macro_workload_characterization()
    
    print(f"\n✅ Analysis Completed. Results in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
