#!/usr/bin/env python3
"""
Convert all HTA HTML charts to PNG images
"""

import os
from pathlib import Path
import plotly.io as pio

# Define paths
BASE_DIR = Path(__file__).parent
HTA_DIR = BASE_DIR / "static" / "HTA"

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

def convert_html_to_png(html_path, png_path, width=1400, height=900):
    """
    Convert HTML Plotly chart to PNG image
    
    Args:
        html_path: Path to HTML file
        png_path: Path to save PNG file
        width: Image width in pixels
        height: Image height in pixels
    """
    try:
        import json
        import re
        from plotly import graph_objects as go
        
        # Read the HTML file
        with open(html_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        # Extract the Plotly JSON data from the HTML
        # Look for the pattern: Plotly.newPlot(..., {...}, ...)
        pattern = r'Plotly\.newPlot\([^,]+,\s*(\{.*?\}),\s*(\{.*?\})'
        match = re.search(pattern, html_content, re.DOTALL)
        
        if not match:
            # Try alternative pattern
            pattern = r'var\s+data\s*=\s*(\[.*?\]);.*?var\s+layout\s*=\s*(\{.*?\});'
            match = re.search(pattern, html_content, re.DOTALL)
        
        if not match:
            print(f"⚠️  Could not extract Plotly data from {html_path.name}")
            return False
        
        # Parse the JSON data
        data_str = match.group(1)
        layout_str = match.group(2) if len(match.groups()) > 1 else '{}'
        
        # Clean up the strings (remove trailing commas, etc.)
        data_str = re.sub(r',\s*}', '}', data_str)
        data_str = re.sub(r',\s*]', ']', data_str)
        
        data = json.loads(data_str)
        layout = json.loads(layout_str) if layout_str != '{}' else {}
        
        # Create figure
        fig = go.Figure(data=data, layout=layout)
        
        # Save as PNG
        fig.write_image(str(png_path), width=width, height=height, scale=2)
        print(f"✅ Converted: {html_path.name} -> {png_path.name}")
        return True
    except Exception as e:
        print(f"❌ Error converting {html_path.name}: {e}")
        return False

def convert_model_charts(model_name):
    """Convert all charts for a single model"""
    model_dir = HTA_DIR / model_name
    
    if not model_dir.exists():
        print(f"⚠️  Model directory not found: {model_dir}")
        return 0
    
    print(f"\n{'='*80}")
    print(f"Converting charts for: {model_name}")
    print(f"{'='*80}")
    
    converted_count = 0
    
    # Find all HTML files
    html_files = sorted(model_dir.glob("*.html"))
    
    for html_file in html_files:
        # Create PNG filename (replace .html with .png)
        png_file = html_file.with_suffix('.png')
        
        # Convert
        if convert_html_to_png(html_file, png_file):
            converted_count += 1
    
    return converted_count

def main():
    """Convert all HTML charts to PNG for all models"""
    print("🚀 Starting HTML to PNG conversion")
    print(f"📁 HTA directory: {HTA_DIR}")
    
    total_converted = 0
    
    for model_name in MODELS:
        count = convert_model_charts(model_name)
        total_converted += count
    
    print(f"\n{'='*80}")
    print(f"✅ Conversion completed!")
    print(f"📊 Total files converted: {total_converted}")
    print(f"{'='*80}")

if __name__ == "__main__":
    print("📦 Checking for kaleido...")
    try:
        import kaleido
        print("✅ kaleido is installed")
    except ImportError:
        print("❌ kaleido is not installed")
        print("Installing kaleido...")
        import subprocess
        subprocess.run(["pip", "install", "kaleido"], check=True)
        print("✅ kaleido installed successfully")
    
    main()
