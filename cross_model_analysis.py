#!/usr/bin/env python3
"""
Cross-Model HTA Analysis and Visualization
Analyze and compare HTA results across all 10 models
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10

# Define paths
BASE_DIR = Path(__file__).parent
HTA_DIR = BASE_DIR / "static" / "HTA"
OUTPUT_DIR = BASE_DIR / "static" / "HTA" / "cross_model_analysis"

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
    """Create output directory"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_temporal_data():
    """Load temporal breakdown data for all models"""
    data = []
    for model in MODELS:
        csv_path = HTA_DIR / model / "temporal_breakdown.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, index_col=0)
            df['model'] = MODEL_NAMES[model]
            df['model_full'] = model
            data.append(df)
    
    if data:
        return pd.concat(data, ignore_index=True)
    return None

def load_kernel_metrics():
    """Load kernel metrics for all models"""
    data = []
    for model in MODELS:
        csv_path = HTA_DIR / model / "kernel_metrics.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, index_col=0)
            df['model'] = MODEL_NAMES[model]
            df['model_full'] = model
            data.append(df)
    
    if data:
        return pd.concat(data, ignore_index=True)
    return None

def plot_temporal_comparison(df):
    """
    Create comprehensive temporal breakdown comparison
    """
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle('Cross-Model Temporal Breakdown Analysis', fontsize=16, fontweight='bold')
    
    # 1. Stacked bar chart - Average time breakdown
    ax1 = axes[0, 0]
    avg_data = df.groupby('model')[['idle_time_pctg', 'compute_time_pctg', 'non_compute_time_pctg']].mean()
    avg_data.plot(kind='bar', stacked=True, ax=ax1, 
                  color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax1.set_title('Average Time Breakdown by Model', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Percentage (%)', fontsize=12)
    ax1.legend(['Idle Time', 'Compute Time', 'Non-Compute Time'], loc='upper right')
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Compute efficiency comparison
    ax2 = axes[0, 1]
    compute_eff = df.groupby('model')['compute_time_pctg'].mean().sort_values(ascending=False)
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(compute_eff)))
    compute_eff.plot(kind='barh', ax=ax2, color=colors)
    ax2.set_title('Compute Efficiency Ranking', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Compute Time (%)', fontsize=12)
    ax2.set_ylabel('Model', fontsize=12)
    ax2.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(compute_eff):
        ax2.text(v + 1, i, f'{v:.1f}%', va='center')
    
    # 3. Idle time comparison
    ax3 = axes[1, 0]
    idle_data = df.groupby('model')['idle_time_pctg'].mean().sort_values()
    colors_idle = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(idle_data)))
    idle_data.plot(kind='barh', ax=ax3, color=colors_idle)
    ax3.set_title('Idle Time Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Idle Time (%)', fontsize=12)
    ax3.set_ylabel('Model', fontsize=12)
    ax3.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(idle_data):
        ax3.text(v + 0.5, i, f'{v:.1f}%', va='center')
    
    # 4. Scatter plot - Compute vs Non-Compute
    ax4 = axes[1, 1]
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        ax4.scatter(model_data['compute_time_pctg'], 
                   model_data['non_compute_time_pctg'],
                   s=200, alpha=0.6, label=model)
    
    ax4.set_title('Compute vs Non-Compute Time', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Compute Time (%)', fontsize=12)
    ax4.set_ylabel('Non-Compute Time (%)', fontsize=12)
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "temporal_breakdown_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_kernel_analysis(df):
    """
    Analyze kernel breakdown across models
    Focus on breakdown_1 and breakdown_8 with rank separation
    """
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle('Cross-Model Kernel Analysis', fontsize=16, fontweight='bold')
    
    # Get top kernels by total duration
    top_kernels = df.groupby('name')['sum (us)'].sum().sort_values(ascending=False).head(15)
    
    # 1. Top 10 kernels across all models
    ax1 = axes[0, 0]
    top_10 = top_kernels.head(10)
    # Truncate long kernel names
    kernel_names = [name[:40] + '...' if len(name) > 40 else name for name in top_10.index]
    ax1.barh(range(len(top_10)), top_10.values, color=plt.cm.viridis(np.linspace(0, 1, len(top_10))))
    ax1.set_yticks(range(len(top_10)))
    ax1.set_yticklabels(kernel_names, fontsize=9)
    ax1.set_title('Top 10 Kernels by Total Duration', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Total Duration (us)', fontsize=12)
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # 2. Kernel count per model
    ax2 = axes[0, 1]
    kernel_counts = df.groupby('model').size().sort_values(ascending=False)
    colors = plt.cm.plasma(np.linspace(0, 1, len(kernel_counts)))
    kernel_counts.plot(kind='bar', ax=ax2, color=colors)
    ax2.set_title('Number of Unique Kernels per Model', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Kernel Count', fontsize=12)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(kernel_counts):
        ax2.text(i, v + 5, str(v), ha='center', va='bottom')
    
    # 3. Average kernel duration by model
    ax3 = axes[1, 0]
    avg_duration = df.groupby('model')['mean (us)'].mean().sort_values(ascending=False)
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(avg_duration)))
    avg_duration.plot(kind='barh', ax=ax3, color=colors)
    ax3.set_title('Average Kernel Duration by Model', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Average Duration (us)', fontsize=12)
    ax3.set_ylabel('Model', fontsize=12)
    ax3.grid(axis='x', alpha=0.3)
    
    # 4. Kernel duration distribution
    ax4 = axes[1, 1]
    # Sample data for violin plot (limit to avoid overcrowding)
    sample_models = ['BERT', 'ResNet50', 'LLaMA-3.1', 'Mistral', 'RNN-T']
    plot_data = []
    plot_labels = []
    for model in sample_models:
        if model in df['model'].values:
            model_data = df[df['model'] == model]['mean (us)'].values
            if len(model_data) > 0:
                plot_data.append(model_data)
                plot_labels.append(model)
    
    if plot_data:
        parts = ax4.violinplot(plot_data, positions=range(len(plot_data)), 
                               showmeans=True, showmedians=True)
        ax4.set_xticks(range(len(plot_labels)))
        ax4.set_xticklabels(plot_labels, rotation=45, ha='right')
        ax4.set_title('Kernel Duration Distribution (Selected Models)', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Duration (us)', fontsize=12)
        ax4.grid(axis='y', alpha=0.3)
        ax4.set_yscale('log')
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "kernel_analysis_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_model_categories():
    """
    Categorize and compare models by type (LLM vs Vision)
    """
    temporal_df = load_temporal_data()
    if temporal_df is None:
        return
    
    # Categorize models
    llm_models = ['BERT', 'DeepSeek', 'Gemma', 'LLaMA-3.1', 'LLaMA-3.2', 'Mistral', 'Qwen']
    vision_models = ['ResNet50', 'RetinaNet']
    audio_models = ['RNN-T']
    
    temporal_df['category'] = temporal_df['model'].apply(
        lambda x: 'LLM' if x in llm_models else ('Vision' if x in vision_models else 'Audio')
    )
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('Model Category Comparison', fontsize=16, fontweight='bold')
    
    # 1. Category-wise compute efficiency
    ax1 = axes[0]
    category_compute = temporal_df.groupby('category')['compute_time_pctg'].mean().sort_values(ascending=False)
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    category_compute.plot(kind='bar', ax=ax1, color=colors)
    ax1.set_title('Average Compute Efficiency by Category', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Model Category', fontsize=12)
    ax1.set_ylabel('Compute Time (%)', fontsize=12)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(category_compute):
        ax1.text(i, v + 1, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 2. Box plot by category
    ax2 = axes[1]
    temporal_df.boxplot(column='compute_time_pctg', by='category', ax=ax2)
    ax2.set_title('Compute Time Distribution by Category', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Model Category', fontsize=12)
    ax2.set_ylabel('Compute Time (%)', fontsize=12)
    plt.suptitle('')  # Remove default title
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "category_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()

def generate_summary_report():
    """Generate text summary of cross-model analysis"""
    temporal_df = load_temporal_data()
    kernel_df = load_kernel_metrics()
    
    report_path = OUTPUT_DIR / "cross_model_summary.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("CROSS-MODEL HTA ANALYSIS SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        if temporal_df is not None:
            f.write("TEMPORAL BREAKDOWN INSIGHTS\n")
            f.write("-"*80 + "\n")
            
            # Most efficient model
            compute_avg = temporal_df.groupby('model')['compute_time_pctg'].mean()
            best_model = compute_avg.idxmax()
            best_score = compute_avg.max()
            f.write(f"🏆 Most Compute-Efficient: {best_model} ({best_score:.2f}%)\n")
            
            # Least idle time
            idle_avg = temporal_df.groupby('model')['idle_time_pctg'].mean()
            least_idle = idle_avg.idxmin()
            least_idle_score = idle_avg.min()
            f.write(f"⚡ Least Idle Time: {least_idle} ({least_idle_score:.2f}%)\n")
            
            # Most idle time
            most_idle = idle_avg.idxmax()
            most_idle_score = idle_avg.max()
            f.write(f"⏸️  Most Idle Time: {most_idle} ({most_idle_score:.2f}%)\n\n")
            
            f.write("Model Rankings by Compute Efficiency:\n")
            for i, (model, score) in enumerate(compute_avg.sort_values(ascending=False).items(), 1):
                f.write(f"  {i}. {model}: {score:.2f}%\n")
            f.write("\n")
        
        if kernel_df is not None:
            f.write("KERNEL ANALYSIS INSIGHTS\n")
            f.write("-"*80 + "\n")
            
            # Kernel counts
            kernel_counts = kernel_df.groupby('model').size()
            f.write(f"📊 Model with Most Kernels: {kernel_counts.idxmax()} ({kernel_counts.max()} kernels)\n")
            f.write(f"📊 Model with Fewest Kernels: {kernel_counts.idxmin()} ({kernel_counts.min()} kernels)\n\n")
            
            # Average durations
            avg_durations = kernel_df.groupby('model')['mean (us)'].mean()
            f.write(f"⏱️  Longest Avg Kernel Duration: {avg_durations.idxmax()} ({avg_durations.max():.0f} us)\n")
            f.write(f"⏱️  Shortest Avg Kernel Duration: {avg_durations.idxmin()} ({avg_durations.min():.0f} us)\n\n")
    
    print(f"✅ Saved: {report_path}")

def main():
    """Main analysis function"""
    print("🚀 Starting cross-model HTA analysis...")
    
    ensure_output_dir()
    
    # Load data
    print("📊 Loading temporal breakdown data...")
    temporal_df = load_temporal_data()
    
    print("📊 Loading kernel metrics data...")
    kernel_df = load_kernel_metrics()
    
    if temporal_df is not None:
        print("📈 Creating temporal breakdown comparison...")
        plot_temporal_comparison(temporal_df)
        
        print("📈 Creating category comparison...")
        plot_model_categories()
    
    if kernel_df is not None:
        print("📈 Creating kernel analysis comparison...")
        plot_kernel_analysis(kernel_df)
    
    print("📝 Generating summary report...")
    generate_summary_report()
    
    print(f"\n{'='*80}")
    print("✅ Cross-model analysis completed!")
    print(f"📁 Results saved to: {OUTPUT_DIR}")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
