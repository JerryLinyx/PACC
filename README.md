# ⚡ Power-Aware Collective Communication
## Contributors
- **Yuxuan Lin** · yl6061@columbia.edu  
- **Jiayu Zhou** · jz4019@columbia.edu  
- **Shufeng Chen** · sc5739@columbia.edu  
- **Boxiong Li** · bl3155@columbia.edu  

## Abstract
This artifact provides a comprehensive end-to-end pipeline for profiling, analyzing, and simulating distributed deep learning workloads with a focus on power-aware communication optimization. We support **10 diverse benchmark models** spanning LLMs (LLaMA, Mistral, Gemma, Qwen, DeepSeek), computer vision (ResNet50, RetinaNet), NLP (BERT-Large), and speech recognition (RNN-T).

**Key Components:**
1. **TraceGen**: Multi-platform trace collection framework
   - **Inference traces** via Google Colab (single-GPU, 6 models)
   - **Training traces** via CloudLab (multi-GPU FSDP, all 10 models)
   - **PyTorch FX** graph extraction for simulation

2. **Trace Analysis & Conversion Pipeline** (Git Submodules)
   - **HTA (Meta)**: Automated temporal/kernel analysis with cross-model comparisons
   - **Chakra (MLCommons)**: PyTorch ET → Chakra ET conversion for standardized traces
   - **Param (Meta)**: Execution trace replay and validation

3. **Simulation Framework**: End-to-end FX → STG → ASTRA-Sim pipeline
   - PyTorch FX to Symbolic Tensor Graph (STG) conversion
   - ASTRA-Sim 2.0 analytical backend for distributed training simulation

<p align="center">
  <img src="static/infra.png  " alt="Infrastructure" width="300">
</p>

**Requirements:** Google Colab (inference), CloudLab multi-GPU nodes (training), Docker (simulation).

## Introduction
### Project Goal
Large Language Model (LLM) training at scale requires hundreds to thousands of GPUs, where **collective communication** (e.g., AllReduce, AllGather) dominates both training **performance** and **energy cost**. Our project aims to **reduce communication energy overhead** through **power-aware communication** strategies, focusing on **DVFS (Dynamic Voltage and Frequency Scaling)** during communication phases — without sacrificing performance.


### Our Contribution
We provide a **complete, reproducible workflow** from real hardware profiling to simulation:

1. **Comprehensive Benchmark Suite**: 10 models covering diverse domains and scales (3B-9B parameters for LLMs)
2. **Multi-Platform Trace Collection**: Both inference (Colab) and distributed training (CloudLab FSDP)
3. **Automated Analysis Tools**: HTA-based profiling with academic-grade cross-model comparisons
4. **Standardized Trace Formats**: PyTorch ET → Chakra ET conversion pipeline
5. **Simulation Infrastructure**: FX → STG → ASTRA-Sim for scalable what-if analysis

This infrastructure enables researchers to profile real workloads, analyze communication patterns, and explore power optimization strategies via simulation.

### Description
#### How to access
The artifact is hosted in a GitHub repository with Git submodules for external dependencies:
```bash
git clone https://github.com/EECS6894/power-aware-communication.git
cd power-aware-communication
git submodule update --init --recursive
```

#### Hardware dependencies
- **Inference Traces**: NVIDIA Tesla T4 GPU (15 GB) via Google Colab free tier
- **Training Traces**: CloudLab multi-GPU nodes (R7525: 2× V100S 32GB or C4130: 4× V100 16GB)
- **Simulation**: No specialized hardware required (Docker-based, CPU-only)

#### Software dependencies
- **TraceGen (Inference)**: All dependencies auto-installed in Colab notebooks
- **TraceGen (Training)**: PyTorch 2.x, FSDP, LoRA, Unsloth (see [HowtoUseCloudLab.md](TraceGen/HowtoUseCloudLab.md))
- **Analysis Tools**: Three conda environments (Chakra, Param, HTA) via Git submodules (see [HowtoUseExternal.md](HowtoUseExternal.md))
- **Simulation**: Docker with all dependencies containerized (C++ compiler, Python, ASTRA-Sim, STG)

#### Datasets and Models
All models and datasets are downloaded automatically from HuggingFace Hub:
- **Inference (Colab)**: 6 models including Llama-3.2-3B
- **Training (CloudLab)**: All 10 benchmark models (LLaMA-3.1-8B, Mistral-7B, Gemma-2-9B, Qwen2.5-7B, DeepSeek-R1-Distill-Qwen-7B, BERT-Large-QA, ResNet50, RetinaNet, RNN-T, Llama-3.2-3B)

### Roadmap


| Stage | Task | Contribution|Status |
|-------|------|--------| -------|
| [ASTRA-Sim Setup](#32-astra-sim-analytical-simulation-and-integration) | Analytical backend |All| ✅ Done  |
| [Real Trace Collection Benchmark](#1-real-training-framework) | Inference on 6 models(Colab) + Training on 10 models(CloudLab) |Yuxuan Lin| ✅ Done |
| [Real Chakra ET Generation](#22-pytorch-et--kineto-trace-to-chakra-et-generation) | PyTorch ET & Kineto Trace to Chakra ET Generation Workflow | Yuxuan Lin | ✅ Done |
| [Holistic Trace Analysis](#21-holistic-trace-analysis-hta) | HTA from Meta for 10 models' analysis & visualization | Yuxuan Lin | ✅ Done |
| Fx Trace Collection | PyTorch FX Generation Benchmark | Jiayu Zhou | ✅ Done |
| [STG Chakra ET Generation](#3-simulation-framework)| For ASTRA-Sim input | Shufeng Chen, Boxiong Li | ✅ Done |
| ET Analysis | Real and Simulated ET Comparison | Shufeng Chen, Boxiong Li| ✅ Done |
| FX to STG| FX to STG pipeline |Shufeng Chen| ✅ Done  |
| Power modeling | DVFS-aware communication |All| 🟡 In progress  |

## 1. Real Training Framework

We provide two workflows for real-world trace collection: **Inference** (via Colab) and **Training** (via CloudLab).

### 1.1 Inference Framework (Colab)

We use [**Unsloth**](https://github.com/unslothai/unsloth) as the backend for efficient LLM profiling and trace collection on **single-GPU** setups (e.g., Google Colab).

#### Goals
- Collect **PyTorch Profiler Execution Traces** during actual fine-tuning runs.  
- Record **compute events**, memory usage, shapes, and execution timelines.  
- Generate high-resolution traces to support energy/performance co-analysis.  
- Provide a reproducible **trace-driven workflow** for downstream simulation and optimization.

#### Environment Setup
- **Host:** [Google Colab](https://colab.research.google.com/) (Free tier)
- **GPU:** Tesla T4 (15 GB)
- **Framework:** [PyTorch](https://pytorch.org/) + [Unsloth](https://github.com/unslothai/unsloth)
- **Installation:** No Conda required; all dependencies installed via notebook.  
- **Setup time:** ≤ 5 minutes (from notebook open to first run)  
- **Profiling duration:** ≤ 1 minute per run  
- **Resource usage:** See the table below (measured on Colab T4)

| Resource    | Used         | Total        |
|-------------|-------------:|-------------:|
| System RAM  |  8.3 GB      | 12.7 GB      |
| GPU RAM     | 10.8 GB      | 15.0 GB      |
| Disk        | 46.1 GB      | 235.7 GB     |

#### Why Unsloth
- Memory-efficient fine-tuning, enabling profiling on limited GPU resources.  
- Native support for PyTorch Profiler integration.  
- Compatible with multiple LLM architectures (e.g., LLaMA, Mistral, Gemma).  
- Easy to reproduce in Colab environments.

#### Run Instruction
Please open and run our [Colab Notebook](TraceGen/colab/RealTraceGenerator_of_Llama3.2_3B_Conversational.ipynb) on a **free Tesla T4 Colab instance**:

1. Navigate to **Runtime → Run all**.
2. All dependencies will be installed automatically.
3. Generated traces will include both **PyTorch profiler** and **NVML power** logs.

<div class="align-center">
  <a href="https://unsloth.ai/"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
  <a href="https://docs.unsloth.ai/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a>
</div>

#### Results Sample
On Colab, you can check available trace by:
```bash
%ls /content/gdrive/MyDrive/llama32_profile/trace

<some-random-number>.pt.trace.json
power_log.csv
```
**Example outputs**:
- [some-random-number.pt.trace.json](https://drive.google.com/file/d/13LliOcmkRFrh-EB0DSvBzAP1Fw3UGRa9/view?usp=drive_link) — PyTorch profiler execution trace (Chrome trace format).  

<p align="center">
  <img src="static/top10ops.png" alt=" Top10 Operations" width="800">
</p>

`The figure shows top 10 operations by duration.`

- [power_log.csv](static/power_log.csv) — Raw NVML power log with timestamp, power (W), GPU & memory utilization.

<p align="center">
  <img src="static/GPU%20power.png" alt="GPU Power Trace" width="800">
</p>

`The figure shows the GPU power consumption curve aligned with the profiler timeline.`

For more benchmarks on inference traces, please check [TraceGeneratorBenchmark](TraceGen/colab/TraceGeneratorBenchmark.ipynb) also on Colab. Same requirements apply.

However, if you want to generate traces on a **multi-GPU** setup, please use the **Training Framework** (see Section 1.2).

### 1.2 Training Framework (CloudLab)

For comprehensive **multi-GPU training** traces and **PyTorch FX** graph generation across all 10 benchmark models, we use our [`TraceGen`](TraceGen) framework on CloudLab multi-GPU nodes.

#### Goals
- Collect **distributed training traces** from multi-GPU setups (2× V100S 32GB).
- Generate **PyTorch Execution Traces (ET)** and **Kineto device traces** for all 10 models.
- Extract **PyTorch FX** computational graphs for downstream STG pipeline.
- Provide reproducible workflows for **HTA analysis** and **power profiling**.

#### Environment Setup
- **Host:** [CloudLab](https://www.cloudlab.us/) (R7525 @ Clemson or C4130 @ Wisconsin)
- **Code:** [`TraceGen`](TraceGen) (models registry + utilities)
- **GPUs:** 2× NVIDIA Tesla V100S 32GB (R7525) or 4× V100 16GB (C4130)
- **Framework:** PyTorch 2.x + FSDP + LoRA + Unsloth
- **Setup guide:** See [HowtoUseCloudLab.md](TraceGen/HowtoUseCloudLab.md) for detailed instructions
- **Setup time:** ≈ 30 minutes (driver install + conda env + dependencies)
- **Training duration:** 5-20 minutes per model (varies by model size)

#### Technical Design: Hardware-Aware Parallelism
Our technical choices are carefully matched to CloudLab's GPU constraints:

**Why FSDP (Fully Sharded Data Parallel)?**
- **Memory Efficiency**: FSDP shards model parameters, gradients, and optimizer states across GPUs, enabling 7B-9B LLM training on 2× V100S 32GB
- **Communication Optimization**: FSDP overlaps computation with AllGather/ReduceScatter collectives, critical for our power-aware communication research
- **Scalability**: Works seamlessly with 2-GPU (R7525) or 4-GPU (C4130) setups without code changes

**Why LoRA (Low-Rank Adaptation)?**
- **Parameter Efficiency**: Only trains small low-rank adapter matrices (rank=16), drastically reducing trainable parameters (~0.1% of original model)
- **Communication Reduction**: Smaller gradient updates mean less data transferred during AllReduce/ReduceScatter operations
- **Memory Footprint**: Combined with FP16 mixed precision, fits 7B-9B models on V100 32GB while maintaining training quality

#### TraceGen Code Structure
The framework is organized into modular components:
- **`models/`**: Contains 10 model loaders (ResNet50, BERT-Large-QA, RNN-T, RetinaNet, LLaMA-3.1-8B, Mistral-7B, Gemma-2-9B, Qwen2.5-7B, DeepSeek-R1-Distill-Qwen-7B, Llama-3.2-3B)
- **`utils/`**: Profiling (`profiler.py`), power logging (`power_logger.py`), distributed utilities (`dist_utils.py`), GPU memory tracking (`gpu_mem.py`)
- **`registry.py`**: Centralized model registration with metadata (name, loader function, training steps)

#### Run Instructions
**How to Start:**
```bash
# Followed all setup instructions in HowtoUseCloudLab.md
# Install dependencies
pip install -r TraceGen/requirements.txt

# Then run multi-GPU training with profiling
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 TraceGen/r7525TrainTraceGen.py
```

**Available Models:**
The framework supports 10 models. Edit `r7525TrainTraceGen.py` to select which models to trace.

#### Output Structure
Results are organized in [`mlperf_traces`](mlperf_traces):

```
mlperf_traces/
├── Analysis/              # PyTorch ET + Kineto traces (for HTA)
│   ├── LLaMA-3.1-8B/
│   │   ├── device_0.json  # Kineto GPU trace (rank 0)
│   │   └── device_1.json  # Kineto GPU trace (rank 1)
│   ├── Mistral-7B-v0.3/
│   ├── ResNet50/
│   └── ...
└── fx/                    # PyTorch FX graphs (for STG pipeline)
    ├── ResNet50.json
    └── RNN-T.json
```

**Key Outputs:**
1. **Execution Traces** (`mlperf_traces/Analysis/<model>/`): Used for HTA temporal/kernel analysis
2. **FX Graphs** ([`mlperf_traces/fx`](mlperf_traces/fx)): Input for **FX → STG** pipeline (Section 3)

#### HTA Analysis Results
We provide pre-generated HTA visualizations for all 10 models in [`static/HTA`](static/HTA). Example insights:

**Temporal Breakdown (Compute vs. Communication):**

<p align="center">
  <img src="static/HTA/LLaMA-3.1-8B/temporal_breakdown.png" alt="LLaMA-3.1-8B Temporal Breakdown" width="700">
</p>

*Figure: Temporal breakdown for LLaMA-3.1-8B shows the distribution of idle, compute, and communication time across ranks.*

**Communication Behavior Analysis:**

<p align="center">
  <img src="static/HTA/Qwen2.5-7B/kernel_breakdown_8.png" alt="Qwen2.5-7B Kernel Breakdown" width="700">
</p>

*Figure:  Communication kernel distribution on each rank of Qwen2.5-7B.*

For detailed HTA methodology and cross-model analysis, see [Section 2](#2-holistic-trace-analysis-hta).

### Supported Benchmark Models

We support **10 distinct workloads** covering various domains:

1.  **BERT-Large-QA** (Transformer / NLP)
2.  **DeepSeek-R1-Distill-Qwen-7B** (LLM)
3.  **Gemma-2-9B** (LLM)
4.  **LLaMA-3.1-8B** (LLM)
5.  **Llama-3.2-3B-Instruct** (LLM)
6.  **Mistral-7B-v0.3** (LLM)
7.  **Qwen2.5-7B** (LLM)
8.  **ResNet50** (CV / CNN)
9.  **RetinaNet** (CV / Object Detection)
10. **RNN-T** (ASR / RNN)

## 2. Submodules

This section covers external tools and workflows integrated as **Git submodules** under [`external/`](external). These tools enable advanced trace analysis and format conversion.

### Prerequisites: Environment Setup

Before using these tools, set up the three required environments following [HowtoUseExternal.md](HowtoUseExternal.md):

1. **Chakra** (MLCommons): Unified execution trace format + merging tools

2. **Param** (Meta): Execution-trace replay + Chakra conversion

3. **HTA** (Meta): Holistic Trace Analysis for timeline visualization

---

### 2.1 Holistic Trace Analysis (HTA)

We use [**HolisticTraceAnalysis (HTA)**](https://github.com/facebookresearch/HolisticTraceAnalysis) from Meta to analyze PyTorch execution traces from all 10 benchmark models.

#### Features
- **Temporal Breakdown**: Analyzes time spent in compute, communication, and idle states across ranks.
- **Kernel Breakdown**: Identifies top GPU kernels by duration and occurrence.
- **Batch Processing**: Automatically processes all 10 supported models.

#### Usage

HTAnalysis.ipynb is the most friendly way to analyze traces. Remember to activate the `hta` environment. See [HTAnalysis.ipynb](/HTAnalysis.ipynb) for more details.


Also, if you want explore more, activate the `hta` environment and run the batch analysis script:
```bash
conda activate hta
python batch_hta_analysis.py

# Or use the helper script
./run_batch_hta.sh
```

#### Input & Output
- **Input**: PyTorch traces from [`mlperf_traces/Analysis/<model>/`](mlperf_traces/Analysis) (e.g., `device_0.json`, `device_1.json`)
- **Output**: Results saved in [`static/HTA/`](static/HTA), organized by model name:
  - `temporal_breakdown.png` & `csv`
  - `kernel_breakdown.png` & `csv`
  - `analysis_summary.txt`

#### Example Results

**Per-Model Analysis:**
Individual model results are stored in `static/HTA/<model>/`:

<p align="center">
  <img src="static/HTA/LLaMA-3.1-8B/kernel_breakdown_2.png" alt="LLaMA-3.1-8B Kernel Breakdown" width="700">
</p>

*Figure: Kernel breakdown for LLaMA-3.1-8B.*

**Cross-Model Academic Analysis:**
We also provide comprehensive cross-model analysis in [`static/HTA/academic_analysis/`](static/HTA/academic_analysis):

<p align="center">
  <img src="static/HTA/academic_analysis/Fig7_Macro_Workload.png" alt="Cross-Model Macro Workload" width="700">
</p>

*Figure: Comparative macro workload across all 10 models.*

<p align="center">
  <img src="static/HTA/academic_analysis/Fig8_Comm_Efficiency_Scatter.png" alt="Communication Efficiency Scatter" width="700">
</p>

*Figure: Communication efficiency scatter plot across models.*

For more visualizations, see [`static/HTA/academic_analysis/`](static/HTA/academic_analysis).

---

### 2.2 PyTorch ET & Kineto Trace to Chakra ET Generation

This workflow converts raw PyTorch execution traces into the standardized **Chakra ET** format for ASTRA-Sim compatibility.

<p align="center">
  <img src="static/real2ET.png" alt="PyTorch ET & Kineto Trace to Chakra ET Generation" width="300">
</p>

#### Workflow Overview
1. **Input**: PyTorch traces from training (host + device JSON files)
2. **Merge**: Use `chakra_trace_link` to combine host and device traces
3. **Convert**: Use `chakra_converter` to generate Chakra ET format

#### Step-by-Step Instructions
Please follow the instructions in [Chakra Execution Trace Collection](https://github.com/mlcommons/chakra/wiki/Chakra-Execution-Trace-Collection-%E2%80%90-A-Comprehensive-Guide-on-Merging-PyTorch-and-Kineto-Traces).

**1. Activate Chakra Environment**
```bash
conda activate chakra
```

**2. Link Host and Device Traces**
For each rank, merge the host (`host_<rank>.json`) and device (`device_<rank>.json`) traces:

```bash
cd mlperf_traces/Analysis/LLaMA-3.1-8B/
chakra_trace_link --rank 0 \
  --chakra-host-trace host_0.json \
  --chakra-device-trace device_0.json \
  --output-file chakra_host_device_trace_0.json
```

**3. Convert to Chakra ET**
```bash
chakra_converter PyTorch \
  --input chakra_host_device_trace_0.json \
  --output chakra_trace_0.et
```

Repeat for all ranks as needed.

#### Output
- **Chakra ET files**: Ready for ASTRA-Sim simulation (see Section 3)

## 3. Simulation Framework
We simulate communication and power behavior with:
- [**ASTRA-Sim**](https://github.com/astra-sim): communication and system-level simulator  
- [**Symbolic Tensor Graph**](https://github.com/astra-sim/symbolic_tensor_graph): lightweight ET trace format for scalable simulations

- **Why Simulation**
    - Real hardware measurements are expensive and slow at scale.
    - Simulation allows rapid design-space exploration and power modeling.

- **Features we leverage**
    - Analytical backend support  
    - Multi-dimensional topology modeling  
    - Scheduling and overlap policy tuning  
    - Trace-driven energy/performance estimation

[ASTRA-Sim Docs](https://astra-sim.github.io/)
### 3.1 Chakra ET Generation and ASTRA-Sim Integration (Shufeng Chen)

This component focuses on integrating **Symbolic Tensor Graph (STG)** with **ASTRA-Sim** to generate workload traces for simulation.

#### Goals
- Generate **Chakra Execution Trace (ET)** and **communicator** files for LLM workloads (e.g., LLaMA3, BERT).
- **End-to-End Pipeline (FX → STG)**: Convert PyTorch FX traces (from `mlperf_traces/fx`) into Symbolic Tensor Graphs (STG) for simulation.
- Run ASTRA-Sim analytical simulations using the generated traces.
- Establish a reproducible workflow for trace-driven performance and energy analysis.

#### Environment Setup
- **Host:** Windows 11  
- **Environment:** Ubuntu (via Docker)  
- **Tools:** [ASTRA-Sim](https://github.com/astra-sim/astra-sim) · [Symbolic Tensor Graph](https://github.com/astra-sim/symbolic_tensor_graph)  
- **Installation:** Follow both tools’ official setup guides (no Conda required).
- **Setup time:** ≤ 30 minutes (from environment setup to first successful run)  
- **Run time per simulation:** ~2–3 minutes  
- **Resource usage:** RAM ≈ 0.97 GB, Disk ≈ 5.3 GB used in author's run (within Docker container; ensure ≥ 6 GB free space)

#### Installation
To set up the environment and install the required dependencies, follow these steps:
```bash
# Clone the repository from symbolic_tensor_graph
git clone git@github.com:astra-sim/symbolic_tensor_graph.git

# Navigate to the project directory
cd symbolic_tensor_graph

# Install dependencies via conda
conda create -n <env_name>
conda activate <env_name>
conda install numpy sympy python-graphviz protobuf pandas -c conda-forge
```

#### Generating ET Files
```bash
python3 main.py \
  --output_dir generated/llama3_7b_simple \
  --output_name workload.%d.et \
  --dp 1 --tp 1 --pp 1 --sp 1 \
  --model_type llama \
  --dmodel 4096 --head 32 --kvhead 8 --dff 11008 \
  --seq 2048 --batch 4 --num_stacks 32 \
  --mixed_precision True \
  --chakra_schema_version v0.0.4
```
**Parameters Used**

| Parameter | Value | Description |
|------------|-------|-------------|
| `--output_dir` | `generated/llama3_7b_simple` | Directory to store output traces. |
| `--output_name` | `workload.%d.et` | Output filename pattern (`%d` = shard index). |
| `--dp` / `--tp` / `--pp` / `--sp` | `1` | Data, tensor, pipeline, and sequence parallel degrees (all set to 1 for baseline). |
| `--model_type` | `llama` | Model family for graph generation. |
| `--dmodel` | `4096` | Hidden size per transformer layer. |
| `--head` | `32` | Number of attention heads. |
| `--kvhead` | `8` | Number of key-value heads (for GQA structure). |
| `--dff` | `11008` | Feed-forward hidden dimension. |
| `--seq` | `2048` | Sequence length. |
| `--batch` | `4` | Global batch size. |
| `--num_stacks` | `32` | Transformer depth (number of layers). |
| `--mixed_precision` | `True` | Enables FP16 precision for faster generation and lower memory. |
| `--chakra_schema_version` | `v0.0.4` | Schema version for Astra-Sim compatibility. |

> Note: `--micro_batch` is not set (defaults to `--batch`). MoE parameters are not used in this configuration.

#### FX to STG Pipeline (Advanced)
For models not covered by the standard generator, we provide a pipeline to convert **PyTorch FX** traces to **STG**:

**1. Collect FX Traces**
Use `TraceGen/collect_fx_traces.py` to generate `*_fx_ir.json` from PyTorch models.
```bash
python TraceGen/collect_fx_traces.py
```

**2. Run the Pipeline**
We provide example scripts (e.g., `stg_pipeline/run_resnet50_dp1.sh`) that automate the conversion:
1.  **FX to Graph**: `fx_ir_to_graph.py`
2.  **Graph to STG**: `graph_to_stg.py`
3.  **STG to ET**: `stg_to_et`

Example usage:
```bash
bash stg_pipeline/run_resnet50_dp1.sh
```

### 3.2 ASTRA-Sim Analytical Simulation and Integration

We run **ASTRA-Sim** with STG-generated traces to evaluate distributed training behavior.

- **Simulator:** [ASTRA-Sim](https://github.com/astra-sim/astra-sim)
- **Backend:** Analytical (congestion-aware)
- **Cluster preset:** `hgx_h100_2gpu`
- **Input:** STG-generated **Chakra ET** + **communicator**


#### Setup ASTRA-Sim — Installation

```bash
# Clone Repository from Astra-sim
git clone git@github.com:astra-sim/astra-sim.git  
ASTRA_SIM=$(realpath ./astra-sim)  
cd ${ASTRA_SIM}  
git submodule update --init --recursive  
```
Use Docker
```bash
# Build Docker Image
docker build -t astra-sim:latest -f Dockerfile .
# Run Docker Container
docker run -it --name astra-sim-latest  --shm-size=8g astra-sim:latest bash
```
#### Build ASTRA-sim
```bash
# Compile Program

# Analytical Network Backend
./build/astra_analytical/build.sh

# Once built, the executable ${ASTRA_SIM_BIN} is located at:
ASTRA_SIM_BIN=${ASTRA_SIM}/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware
```

#### Run ASTRA-sim
Run simulations by passing the required aruguments:

```bash
${ASTRA_SIM_BIN} \
  --workload-configuration=${WORKLOAD_CONFIG} \
  --system-configuration=${SYSTEM_CONFIG} \
  --network-configuration=${NETWORK_CONFIG} \
  --remote-memory-configuration=${REMOTE_MEMORY_CONFIG} \
  --comm-group-configuration=${COMM_GROUP_CONFIG}
```

**Configs**
- Workload: `symbolic_tensor_graph/generated/llama3_7b_dp2/workload`
- System: `inputs/system/analytical/hgx_h100_2gpu.json`
- Network: `inputs/network/hgx_h100_2gpu.yml`
- Remote Memory: `examples/remote_memory/analytical/no_memory_expansion.json`
- Communicator: `symbolic_tensor_graph/generated/llama3_7b_dp2/comm_group.json`

**Run Command Example**
```bash
build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
  --workload-configuration=/app/tools/symbolic_tensor_graph/generated/llama3_7b_dp2/workload \
  --comm-group-configuration=/app/tools/symbolic_tensor_graph/generated/llama3_7b_dp2/comm_group.json \
  --system-configuration=inputs/system/analytical/hgx_h100_2gpu.json \
  --network-configuration=inputs/network/hgx_h100_2gpu.yml \
  --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json
```







## References
- **PCCL: Power-Aware Collective Communication** ([IEEE Paper](https://ieeexplore.ieee.org/document/10818209))
- **MLPerf Training**: Industry-standard benchmarks ([MLPerf](https://mlcommons.org/benchmarks/training/))
- **MLPerf Power**: Energy efficiency metrics ([IEEE Paper](https://ieeexplore.ieee.org/abstract/document/10946778))
- **HTA (Meta)**: Holistic trace analysis framework ([GitHub](https://github.com/facebookresearch/HolisticTraceAnalysis))
- **ASTRA-Sim**: Distributed training simulator ([GitHub](https://github.com/astra-sim/astra-sim))
- **Symbolic Tensor Graph (STG)** ([GitHub](https://github.com/astra-sim/symbolic_tensor_graph))
- **Unsloth**: Optimized LLM training ([GitHub](https://github.com/unslothai/unsloth))

## Licenses

- **ASTRA-Sim** — [BSD 3-Clause License](https://github.com/astra-sim/astra-sim/blob/master/LICENSE)
- **Symbolic Tensor Graph (STG)** — [MIT License](https://github.com/astra-sim/symbolic_tensor_graph/blob/main/LICENSE)  
- **HolisticTraceAnalysis (HTA)** — [MIT License](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/LICENSE)
- **Chakra** — [MIT License](https://github.com/mlcommons/chakra/blob/main/LICENSE)
- **Param** — [MIT License](https://github.com/facebookresearch/param/blob/main/LICENSE)


All external tools except ASTRA-Sim(modified) are integrated as Git submodules and used without core modifications, ensuring reproducibility and alignment with upstream implementations.