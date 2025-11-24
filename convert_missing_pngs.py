#!/usr/bin/env python3
"""
Convert remaining HTML files to PNG for a specific model
"""

import sys
from pathlib import Path
import plotly.graph_objects as go

# Paths
BASE_DIR = Path(__file__).parent
HTA_DIR = BASE_DIR / "static" / "HTA"

def convert_html_to_png_from_file(html_path, png_path, width=1400, height=900):
    """Convert HTML file to PNG by loading and re-saving the figure"""
    try:
        # Read HTML content
        with open(html_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        # Use plotly to read the HTML
        import plotly.io as pio
        from bs4 import BeautifulSoup
        import json
        import re
        
        # Parse HTML to find the plotly data
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Find script tag containing plotly data
        scripts = soup.find_all('script')
        for script in scripts:
            if script.string and 'Plotly.newPlot' in script.string:
                # Extract the data using regex
                match = re.search(r'Plotly\.newPlot\([^,]+,\s*(\[.*?\]),\s*(\{.*?\})', script.string, re.DOTALL)
                if match:
                    data_str = match.group(1)
                    layout_str = match.group(2)
                    
                    # Parse JSON
                    data = json.loads(data_str)
                    layout = json.loads(layout_str)
                    
                    # Create figure
                    fig = go.Figure(data=data, layout=layout)
                    
                    # Save as PNG
                    fig.write_image(str(png_path), width=width, height=height, scale=2)
                    print(f"✅ Converted: {html_path.name} -> {png_path.name}")
                    return True
        
        print(f"⚠️  Could not find Plotly data in {html_path.name}")
        return False
        
    except Exception as e:
        print(f"❌ Error converting {html_path.name}: {e}")
        import traceback
        traceback.print_exc()
        return False

def convert_missing_pngs(model_name):
    """Convert missing PNG files for a model"""
    model_dir = HTA_DIR / model_name
    
    if not model_dir.exists():
        print(f"❌ Model directory not found: {model_dir}")
        return
    
    print(f"Converting missing PNGs for {model_name}...")
    
    # Find all HTML files
    html_files = sorted(model_dir.glob("kernel_breakdown_*.html"))
    
    converted = 0
    for html_file in html_files:
        png_file = html_file.with_suffix('.png')
        
        # Skip if PNG already exists
        if png_file.exists():
            print(f"⏭️  Skipping {html_file.name} (PNG already exists)")
            continue
        
        # Convert
        if convert_html_to_png_from_file(html_file, png_file):
            converted += 1
    
    print(f"\n✅ Converted {converted} files for {model_name}")

if __name__ == "__main__":
    # Install dependencies if needed
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        print("Installing beautifulsoup4...")
        import subprocess
        subprocess.run(["pip", "install", "beautifulsoup4"], check=True)
        from bs4 import BeautifulSoup
    
    model_name = sys.argv[1] if len(sys.argv) > 1 else "RNN-T"
    convert_missing_pngs(model_name)
