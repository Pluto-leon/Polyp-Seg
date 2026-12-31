"""ResNet34-Encoder UNet for binary gastrointestinal polyp segmentation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

from polyp_seg.config import ModelConfig


class ConvBnRelu(nn.Module):
    """3x3 Convolution + BatchNorm2d + ReLU block."""

    def __init__(self, in_channels: int, out_channels: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """2x bilinear upsample, optional skip concatenation, and double 3x3 conv block."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        *,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = ConvBnRelu(in_channels + skip_channels, out_channels, dropout=dropout)
        self.conv2 = ConvBnRelu(out_channels, out_channels, dropout=0.0)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            if up.shape[-2:] != skip.shape[-2:]:
                up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            up = torch.cat([up, skip], dim=1)
        return self.conv2(self.conv1(up))


class ResNet34UNet(nn.Module):
    """U-Net with ImageNet-pretrained ResNet34 encoder and symmetric skip decoder."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        weights = ResNet34_Weights.DEFAULT if config.pretrained else None
        backbone = resnet34(weights=weights)

        self.enc_stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.enc_pool = backbone.maxpool
        self.enc_layer1 = backbone.layer1
        self.enc_layer2 = backbone.layer2
        self.enc_layer3 = backbone.layer3
        self.enc_layer4 = backbone.layer4

        self.dec4 = DecoderBlock(512, 256, out_channels=256, dropout=config.dropout)
        self.dec3 = DecoderBlock(256, 128, out_channels=128, dropout=config.dropout)
        self.dec2 = DecoderBlock(128, 64, out_channels=64, dropout=config.dropout)
        self.dec1 = DecoderBlock(64, 64, out_channels=64, dropout=0.0)
        self.dec0 = DecoderBlock(64, 0, out_channels=32, dropout=0.0)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict per-pixel foreground logits of shape (B, 1, H, W)."""
        x0 = self.enc_stem(x)
        x1 = self.enc_layer1(self.enc_pool(x0))
        x2 = self.enc_layer2(x1)
        x3 = self.enc_layer3(x2)
        x4 = self.enc_layer4(x3)

        d4 = self.dec4(x4, x3)
        d3 = self.dec3(d4, x2)
        d2 = self.dec2(d3, x1)
        d1 = self.dec1(d2, x0)
        d0 = self.dec0(d1)
        return self.head(d0)


def count_trainable_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def resolve_torch_dtype(mixed_precision: str) -> Any:
    """Map mixed_precision config string to torch dtype."""
    if mixed_precision == "bf16":
        return torch.bfloat16
    if mixed_precision == "fp16":
        return torch.float16
    return torch.float32
