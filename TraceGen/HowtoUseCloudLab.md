
# CloudLab GPU Node Setup Guide

This guide explains how to configure multi-GPU-accelerated [CloudLab](https://www.cloudlab.us/) nodes such as:

- C4130 (Wisc)
- R7525 (Clemson)

---

### c4130 – Wisconsin

| Component | Specification |
|----------|---------------|
| **Nodes** | 4 nodes (Intel Broadwell, 16 total CPU cores) |
| **CPU** | 2× Intel Xeon E5-2667 (8 cores each, 3.2 GHz) |
| **RAM** | 128GB ECC |
| **Disk** | 2× 960GB 6G SATA SSD |
| **GPU** | 4× NVIDIA Tesla V100 **16GB** SMX2 |
| **Network** | Dual-port **100Gb** NIC (both ports available for experiment use) |

---

### r7525 – Clemson

| Component | Specification |
|----------|---------------|
| **Nodes** | 15 nodes (AMD EPYC Rome, 64 total CPU cores) |
| **CPU** | 2× AMD 32-core EPYC 7542 @ 2.9 GHz |
| **RAM** | 512GB ECC (16× 32GB 3200MHz DDR4) |
| **Disk** | 1× 2TB 7200 RPM 6G SATA HDD |
| **NIC 1** | Dual-port Mellanox ConnectX-5 **25Gb** NIC (PCIe v4.0) |
| **NIC 2** | Dual-port Mellanox **BlueField2 100Gb SmartNIC** |
| **GPU** | 2× NVIDIA GV100GL (Tesla **V100S 32GB** PCIe) |
| **Network Types** | 1Gb control, 25Gb experiment, 2×100Gb via BlueField2 |

---

For available node, see [Available Hardware](https://www.cloudlab.us/portal-hardware.php).
Next section will use R7525 as an example, but steps are identical for C4130 with minor differences.

## Use R7525@Clemson

### 1. Update System & Install NVIDIA Driver
CloudLab images do not ship with GPU drivers.
Install the recommended NVIDIA Driver 535 (CUDA 12.x compatible):
```bash
sudo apt update
sudo apt install -y nvidia-driver-535 nvidia-utils-535
```
Reboot the node and wait until status shows ready on the CloudLab dashboard:
```bash
sudo reboot
```

Verify GPU visibility:
```bash
nvidia-smi
```

You should see 2 Tesla V100S-PCIE-32GB
```bash
+---------------------------------------------------------------------------------------+
| NVIDIA-SMI 535.274.02             Driver Version: 535.274.02   CUDA Version: 12.2     |
|-----------------------------------------+----------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |         Memory-Usage | GPU-Util  Compute M. |
|                                         |                      |               MIG M. |
|=========================================+======================+======================|
|   0  Tesla V100S-PCIE-32GB          Off | 00000000:21:00.0 Off |                    0 |
| N/A   23C    P0              25W / 250W |      0MiB / 32768MiB |      0%      Default |
|                                         |                      |                  N/A |
+-----------------------------------------+----------------------+----------------------+
|   1  Tesla V100S-PCIE-32GB          Off | 00000000:E2:00.0 Off |                    0 |
| N/A   22C    P0              23W / 250W |      0MiB / 32768MiB |      0%      Default |
|                                         |                      |                  N/A |
+-----------------------------------------+----------------------+----------------------+
                                                                                         
+---------------------------------------------------------------------------------------+
| Processes:                                                                            |
|  GPU   GI   CI        PID   Type   Process name                            GPU Memory |
|        ID   ID                                                             Usage      |
|=======================================================================================|
|  No running processes found                                                           |
+---------------------------------------------------------------------------------------+
```


### 2. Install Miniconda

Download and install Miniconda:
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

Enable Conda:
```bash
echo ". ~/miniconda3/etc/profile.d/conda.sh" >> ~/.bashrc
source ~/.bashrc
```


Verify installation:
```bash
conda --version
```

Accept TOS (required on CloudLab):
```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```

### 3. Create Training Environment

```bash
conda create -n train python=3.10 -y
conda activate train
```

For R7525’s V100 GPUs, install PyTorch with cu121 wheels
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

(Optional) Install CUDA Toolkit
```bash
conda install -c nvidia cuda-toolkit
nvcc --version     
``` 

Verify PyTorch/CUDA functionality

```bash
python - <<'PY'
import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0))
PY
```


Setup git repo
```bash
conda install git
git config --global user.name "Yuxuan Lin"
git config --global user.email "yl6061@columbia.edu"
git clone https://github.com/EECS6894/power-aware-communication.git pacc
cd pacc
git pull
```

Install necessary packages

**Option 1: Using requirements.txt (Recommended)**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Option 2: Manual installation**
```bash
conda install jupyter matplotlib numpy pandas scikit-learn tqdm -y
pip install --upgrade pip
pip install transformers datasets accelerate bitsandbytes monai nibabel pynvml seaborn peft unsloth
```

Run
```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 r7525TrainTraceGen.py
```

In pacc
```bash
cd ~/pacc
```

Install the Chakra and Param.
```bash
$ git clone --recurse-submodules git@github.com:mlcommons/chakra.git
$ cd chakra
$ pip3 install .

$ git clone git@github.com:facebookresearch/param.git
$ cd param/et_replay
$ git checkout 7b19f586dd8b267333114992833a0d7e0d601630
$ pip install .

$ chakra_trace_link --chakra-host-trace /path/to/chakra_host_trace --chakra-device-trace /path/to/chakra_device_trace --output-file /path/to/chakra_host_device_trace.json
$ chakra_converter PyTorch --input /path/to/chakra_host_device_trace.json --output /path/to/chakra_trace
```

```bash
cd TraceGen/mlperf_traces/LLaMA3-3B-FSDP-QLoRA/rank0
chakra_trace_link --rank 0 --chakra-host-trace host_0.json --chakra-device-trace device_0.json --output-file chakra_host_device_trace_0.json
chakra_converter PyTorch --input chakra_host_device_trace_0.json --output chakra_trace_0


cd TraceGen/mlperf_traces/LLaMA3-3B-FSDP-QLoRA/rank1
chakra_trace_link --rank 1 --chakra-host-trace host_1.json --chakra-device-trace device_1.json --output-file chakra_host_device_trace_1.json
chakra_converter PyTorch --input chakra_host_device_trace_1.json --output chakra_trace_1
```

## Appendix

See disk use
```bash
df -h
```
Clean
```bash
rm -rf ~/.cache
```

Use Huggingface
```bash
huggingface-cli login
huggingface-cli whoami
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
```
