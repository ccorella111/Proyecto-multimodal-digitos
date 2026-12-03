"""Modelos preentrenados (ImageNet) para transfer learning y transformaciones."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCHS = {
    # nombre: (constructor, pesos, módulos que se descongelan en la fase 2)
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, ["layer4", "fc"]),
    "mobilenet_v3_large": (models.mobilenet_v3_large,
                           models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
                           ["features.13", "features.14", "features.15", "features.16",
                            "classifier"]),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1,
                        ["features.6", "features.7", "features.8", "classifier"]),
}


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    ctor, weights, _ = ARCHS[arch]
    m = ctor(weights=weights if pretrained else None)
    if arch == "resnet18":
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:  # mobilenet / efficientnet: la última capa del clasificador
        last = m.classifier[-1]
        m.classifier[-1] = nn.Linear(last.in_features, num_classes)
    return m


def head_names(arch: str) -> list[str]:
    return ["fc"] if arch == "resnet18" else ["classifier"]


def set_trainable(model: nn.Module, prefixes: list[str] | None) -> int:
    """Congela todo salvo los parámetros cuyo nombre empieza por algún prefijo.

    prefixes=None descongela todo. Devuelve el número de parámetros entrenables.
    """
    n = 0
    for name, p in model.named_parameters():
        p.requires_grad = prefixes is None or any(name.startswith(x + ".") or name == x
                                                  for x in prefixes)
        n += p.numel() if p.requires_grad else 0
    return n


def freeze_bn_of_frozen(model: nn.Module) -> None:
    """Pone en modo eval las BatchNorm cuyos parámetros están congelados, para que
    sus estadísticas de ImageNet no se alteren con lotes pequeños."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters(recurse=False)):
                m.eval()


def train_transform(size: int = 224):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),          # simula mano izquierda/derecha
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size: int = 224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(model(x), dim=1)
