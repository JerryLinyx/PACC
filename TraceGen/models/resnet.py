# models/resnet.py
import os
import torch
import torchvision
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

def load_resnet50():
    # 1. Load Model (Training Mode)
    model = torchvision.models.resnet50(
        weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    )
    # Ensure training mode
    model.train()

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

    # ResNet is simple enough that default wrapping usually works, 
    # or we can just wrap the whole thing if it fits in GPU (ResNet50 fits easily).
    # But for consistency with other models, let's wrap it.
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
        # r7525TrainTraceGen calls model(*args, **batch) -> model(x, labels=y)??
        # No, ResNet forward is model(x).
        # So we pass x as arg, and labels in batch for the loss calculation logic we just added.
        return ((x,), {"labels": y})

    return fsdp_model, input_fn
