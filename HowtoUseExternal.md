# External Dependencies Setup Guide

This repository depends on three external projects:
- [Chakra (MLCommons)](https://github.com/mlcommons/chakra.git): unified execution trace format + merging tools
- [Param (Meta)](https://github.com/facebookresearch/param.git): execution-trace replay + Chakra conversion
- [HolisticTraceAnalysis (HTA) (Meta)](https://github.com/facebookresearch/HolisticTraceAnalysis): timeline analysis + ET visualization

All dependencies are added as Git submodules under external/.

## 1. Clone This Repository (with Submodules)

```bash
cd ~
git clone https://github.com/EECS6894/power-aware-communication.git pacc
cd pacc
git submodule update --init --recursive
```

## 2. Setup Chakra
### 2.1 Add Chakra as Submodule
(Not required)
```bash
git submodule add https://github.com/mlcommons/chakra.git external/chakra
git submodule update --init --recursive
```

### 2.2 Install Chakra

It is recommended to use a dedicated conda environment:

```bash
cd external/chakra

conda create -n chakra python=3.10 -y
conda activate chakra
pip install .
```


## 3. Setup Param (ET Replay / Chakra Converter)
### 3.1 Add Param as Submodule
(Not required)
```bash
cd ~/pacc
git submodule add https://github.com/facebookresearch/param.git external/param
git submodule update --init --recursive
```
### 3.2 Checkout the Verified Version

Param’s ET replay tools rely on a specific stable commit:
```bash
cd external/param/et_replay
git checkout 7b19f586dd8b267333114992833a0d7e0d601630
pip install .
```
## 4. Setup HolisticTraceAnalysis (HTA)
### 4.1 Add HTA as Submodule

```bash
cd ~/pacc
git submodule add https://github.com/facebookresearch/HolisticTraceAnalysis.git external/HolisticTraceAnalysis 
cd external/HolisticTraceAnalysis
```

### 4.2 Install HTA (recommended to use environment hta)

```bash
conda create -n hta python=3.10 -y
conda activate hta
pip install HolisticTraceAnalysis

pip install -r requirements.txt
pip install -e .
```

## 5. Final Submodule Sync Always (Optional)

```bash
cd ~/pacc
git submodule update --init --recursive
```
## Directory Structure
```bash
pacc/
 ├── external/
 │    ├── chakra/                 # MLCommons Chakra
 │    ├── param/                  # Meta Param
 │    └── HolisticTraceAnalysis/  # Meta HTA
 ├── TraceGen/
 ├── ...
```