"""WeatherNet: compact multi-label encoder with 4 independent logits [benign, rain, fog, snow] (BCEWithLogits)."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_encoder(backbone: str = "mobilenet_v3_small", num_labels: int = 4, pretrained: bool = True,
                  dropout: float = 0.2) -> nn.Module:
    if backbone == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[2] = nn.Dropout(dropout)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_labels)
    elif backbone == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[2] = nn.Dropout(dropout)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_labels)
    elif backbone == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_labels))
    else:
        raise ValueError(f"unknown backbone {backbone!r}")
    return m


def masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
               pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    """BCEWithLogits over known labels (mask=1).  data-v4 labels are hard, so the mask is all ones for every
    trainable row; it only guards against an unknown (-1) entry."""
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def save_encoder(path, model: nn.Module, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_encoder(path, map_location="cpu") -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    meta = ck["meta"]
    m = build_encoder(meta["backbone"], len(meta["weather_labels"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), meta
