```bash
git submodule add https://github.com/facebookresearch/HolisticTraceAnalysis.git external/HolisticTraceAnalysis 

```

```bash
cd external/HolisticTraceAnalysis

conda create -n hta python=3.10 -y
conda activate hta
pip install HolisticTraceAnalysis



git submodule update --initgit
pip install -r requirements.txt
pip install -e .

```