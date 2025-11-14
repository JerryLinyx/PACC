# models/resnet.py
import torch
import torchvision

def load_resnet50():
    model = torchvision.models.resnet50(
        weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    ).eval()

    if torch.cuda.is_available():
        model = model.cuda()

    device = next(model.parameters()).device

    def input_fn():
        x = torch.randn(8, 3, 224, 224, device=device)
        return ((x,), {})

    return model, input_fn
