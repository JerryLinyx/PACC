lspci | grep -i nvidia

git config --global user.name "Yuxuan Lin"
git config --global user.email "yl6061@columbia.edu"

sudo apt update
sudo apt install python3-pip
pip3 --version

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
chmod +x Miniconda3-latest-Linux-x86_64.sh
./Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
conda --version
conda info


conda create -n pccl python=3.12
conda activate pccl
python --version
pip --version
pip install ipykernel


sudo apt install python3-pip nvidia-utils-535 nvidia-driver-535 -y
nvidia-smi

pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
