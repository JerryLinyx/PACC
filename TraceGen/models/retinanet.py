# models/retinanet.py
import os
import torch
from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

def load_retinanet():
    # 1. Load Model (Training Mode)
    model = retinanet_resnet50_fpn_v2(
        weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
    )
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

    fsdp_model = FSDP(
        model,
        device_id=device_id,
        use_orig_params=True,
    )

    # 3. Input Generator
    def input_fn():
        # RetinaNet expects list of images and list of targets
        batch_size = 2
        images = [torch.randn(3, 640, 640) for _ in range(batch_size)]
        
        targets = []
        for _ in range(batch_size):
            d = {}
            d["boxes"] = torch.tensor([[100.0, 100.0, 200.0, 200.0], [50.0, 50.0, 100.0, 100.0]])
            d["labels"] = torch.tensor([1, 2], dtype=torch.int64)
            targets.append(d)
            
        # r7525TrainTraceGen calls model(*args, **batch)
        # RetinaNet forward(images, targets=None)
        # So we pass images as args[0], targets as args[1] or kwarg 'targets'
        # Let's put targets in batch dict.
        
        # Note: RetinaNet forward signature is forward(images, targets=None)
        return ((images,), {"targets": targets})

    return fsdp_model, input_fn
