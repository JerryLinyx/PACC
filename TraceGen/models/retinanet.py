# models/retinanet.py
import torch
from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights

def load_retinanet():
    model = retinanet_resnet50_fpn_v2(
        weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
    ).eval()

    if torch.cuda.is_available():
        model = model.cuda()

    device = next(model.parameters()).device

    def input_fn():
        images = [torch.randn(3, 640, 640, device=device) for _ in range(2)]
        return ((images,), {})

    return model, input_fn
