from dataclasses import dataclass, field
from typing import Any, Callable, Literal
import torch
from einops import rearrange
from torch import nn
from functools import partial
import torchvision.models as models
from torch.nn import functional as F


def imagenet(img: torch.Tensor) -> torch.Tensor:
    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=img.device)
    imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=img.device)
    return (img - imagenet_mean[None, :, None, None]) / imagenet_std[
        None, :, None, None
    ]

class VGG(nn.Module):
    def forward(self, x):
        x = imagenet(x)
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            feats = {}
            scale = 1
            for layer in self.layers:
                if isinstance(layer, nn.MaxPool2d):
                    feats[scale] = x.permute(0, 2, 3, 1)
                    scale = scale * 2
                x = layer(x)
            return feats


class VGG19(VGG):
    def __init__(self, patch_size: int) -> None:
        super().__init__()
        if patch_size not in [8]:
            raise NotImplementedError(
                f"VGG19 is not supported for patch size {patch_size}"
            )
        last_layer = {8: 28}[patch_size]
        self.layers = nn.ModuleList(
            models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[
                :last_layer
            ]
        )


class VGG19BN(VGG):
    def __init__(self, patch_size: int, pretrained: bool) -> None:
        super().__init__()
        last_layer = {1: 7, 2: 14, 4: 27, 8: 40, 16: 52}[patch_size]
        self.layers = nn.ModuleList(
            models.vgg19_bn(weights=models.VGG19_BN_Weights.IMAGENET1K_V1 if pretrained else None).features[
                :last_layer
            ]
        )


class FineFeatures(nn.Module):
    @dataclass(frozen=True)
    class Cfg:
        type: Literal["vgg19", "vgg19bn"] = "vgg19bn"
        patch_size: int = 4
        pretrained: bool = False

    def __new__(cls, cfg: Cfg):
        match cfg.type:
            case "vgg19":
                return VGG19(cfg.patch_size, cfg.pretrained)
            case "vgg19bn":
                return VGG19BN(cfg.patch_size, cfg.pretrained)
            case _:
                raise ValueError(f"Unknown refiner features type: {cfg.type}")


if __name__ == "__main__":
    refiner_features: FineFeatures.Cfg = FineFeatures.Cfg()
    refiner_features = FineFeatures(refiner_features)