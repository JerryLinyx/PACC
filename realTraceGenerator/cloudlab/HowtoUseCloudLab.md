
# How to set up CloudLab

## C4130
```bash
sudo apt update
sudo apt install -y nvidia-driver-535 nvidia-utils-535
sudo reboot
```

```bash
nvidia-smi

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
echo ". ~/miniconda3/etc/profile.d/conda.sh" >> ~/.bashrc
source ~/.bashrc
conda --version
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r


conda create -n train python=3.10 -y
conda activate train
conda install git
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

python - <<'PY'
import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0))
PY

conda install -c nvidia cuda-toolkit
nvcc --version                                                                                                                                                                


conda install jupyter matplotlib numpy pandas scikit-learn tqdm -y
```

```bash
git config --global user.name "Yuxuan Lin"
git config --global user.email "yl6061@columbia.edu"
```