# models/resnet.py
import os
import torch
import torch.nn as nn
import torchvision
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

class ResNetWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, x, labels=None):
        return self.model(x)

def load_resnet50():
    # 1. Load Model (Training Mode)
    model = torchvision.models.resnet50(
        weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    )
    # Ensure training mode
    model.train()
    
    # Wrap to accept 'labels' arg
    model = ResNetWrapper(model)

    # 2. Wrap in FSDP
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        model = model.to(device)
        device_id = device
    else:
        device = torch.device("cpu")
        device_id = None

    fsdp_model = FSDP(
        model,
        device_id=device_id,
        use_orig_params=True,
    )

    # 3. Input Generator
    def input_fn():
        # Batch size 32 for ResNet
        batch_size = 32
        x = torch.randn(batch_size, 3, 224, 224)
        # Random labels [0, 1000)
        y = torch.randint(0, 1000, (batch_size,))
        
        # Return args=(x,), batch={"labels": y}
        # model(*args, **batch) -> model(x, labels=y)
        return ((x,), {"labels": y})

    return fsdp_model, input_fn
