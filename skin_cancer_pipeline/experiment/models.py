"""Unified neural architectures, CBAM attention modules, losses, and model factory."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from skin_cancer_pipeline.exceptions import ConfigurationError


SUPPORTED_ARCHITECTURES: Tuple[str, ...] = (
    "custom_cnn",
    "mobilenet_v3_large",
    "mobilenet_v3_large_256",
    "resnet18",
    "resnet50",
    "densenet121",
    "densenet201",
    "efficientnet_b0",
    "resnet18_cbam",
    "resnet50_cbam",
    "vit_base_patch16_224",
    "vit_small_patch16_224",
    "vit_tiny_patch16_224",
    "vit_tiny_cbam_tokens",
    "vit_base_cbam_tokens",
    "swin_tiny_patch4_window7_224",
    "swin_base_patch4_window7_224",
)


class CustomCNN(nn.Module):
    """Compact 4-block convolutional network matching the repository's custom CNN design."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ChannelAttention(nn.Module):
    """2D CBAM channel attention module."""

    def __init__(self, in_planes: int, ratio: int = 16) -> None:
        super().__init__()
        mid = max(in_planes // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    """2D CBAM spatial attention module."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size not in (3, 7):
            raise ConfigurationError(f"SpatialAttention kernel_size must be 3 or 7, got {kernel_size}")
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    """Combined 2D Convolutional Block Attention Module."""

    def __init__(self, channels: int, ratio: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, ratio=ratio)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x)
        return x * self.sa(x)


class ResNetCBAM(nn.Module):
    """ResNet18/ResNet50 backbone with CBAM attention after layer3 and layer4."""

    def __init__(
        self,
        variant: str = "resnet50",
        num_classes: int = 2,
        pretrained: bool = False,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if variant == "resnet50":
            weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = tv_models.resnet50(weights=weights)
            c3, c4 = 1024, 2048
        elif variant == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = tv_models.resnet18(weights=weights)
            c3, c4 = 256, 512
        else:
            raise ConfigurationError(f"Unsupported ResNetCBAM variant: {variant!r}")

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.cbam3 = CBAM(c3)
        self.cbam4 = CBAM(c4)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(c4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        x = torch.flatten(self.avgpool(x), 1)
        return self.classifier(self.dropout(x))


class ChannelAttentionToken(nn.Module):
    """Token-sequence channel attention for Vision Transformers (B x N x C)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(channels // reduction, 1)
        self.fc1 = nn.Linear(channels, mid, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(mid, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pool = x.mean(dim=1)
        attn = self.sigmoid(self.fc2(self.relu(self.fc1(x_pool)))).unsqueeze(1)
        return x * attn


class SpatialAttentionToken(nn.Module):
    """1D convolutional token attention across patch tokens (B x N x C)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=2, keepdim=True)
        max_out, _ = x.max(dim=2, keepdim=True)
        cat = torch.cat([avg_out, max_out], dim=2).permute(0, 2, 1)
        attn = self.sigmoid(self.conv(cat)).permute(0, 2, 1)
        return x * attn


class CBAMTokens(nn.Module):
    """Combined channel + spatial token attention block for Vision Transformers."""

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7) -> None:
        super().__init__()
        self.ca = ChannelAttentionToken(channels, reduction=reduction)
        self.sa = SpatialAttentionToken(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


class ViTWithTokenCBAM(nn.Module):
    """Vision Transformer backbone augmented with token-level CBAM before classification."""

    def __init__(
        self,
        timm_name: str = "vit_base_patch16_224",
        num_classes: int = 2,
        pretrained: bool = False,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        import timm

        base = timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=num_classes,
            img_size=img_size,
        )
        self.model = base
        embed_dim = int(getattr(base, "embed_dim", getattr(base, "num_features", 768)))
        self.cbam = CBAMTokens(channels=embed_dim, reduction=8, kernel_size=7)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.model.forward_features(x)
        if feats.ndim == 3:
            feats = self.cbam(feats)
            cls_rep = feats[:, 0]
        else:
            cls_rep = feats
        return self.head(cls_rep)


class FocalLoss(nn.Module):
    """Multi-class focal loss matching Swin/ViT attention experiments."""

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def _replace_timm_or_tv_head(model: nn.Module, num_classes: int) -> nn.Module:
    return model


def build_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = False,
    dropout: float = 0.3,
    image_size: int = 224,
) -> nn.Module:
    """Construct a PyTorch model from an explicit supported architecture name."""
    arch = architecture.strip().lower()
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ConfigurationError(
            f"Unsupported architecture={architecture!r}. Supported: {SUPPORTED_ARCHITECTURES}"
        )

    if arch == "custom_cnn":
        return CustomCNN(num_classes=num_classes, dropout=dropout)

    if arch == "mobilenet_v3_large_256":
        weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        backbone = tv_models.mobilenet_v3_large(weights=weights)
        in_features = backbone.classifier[0].in_features
        backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(),
            nn.Dropout(p=dropout if dropout > 0 else 0.2),
            nn.Linear(256, num_classes),
        )
        return backbone

    if arch == "mobilenet_v3_large":
        weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        backbone = tv_models.mobilenet_v3_large(weights=weights)
        in_features = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Linear(in_features, num_classes)
        return backbone

    if arch == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet18(weights=weights)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        return backbone

    if arch == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet50(weights=weights)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        return backbone

    if arch == "densenet121":
        weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = tv_models.densenet121(weights=weights)
        backbone.classifier = nn.Linear(backbone.classifier.in_features, num_classes)
        return backbone

    if arch == "densenet201":
        weights = tv_models.DenseNet201_Weights.DEFAULT if pretrained else None
        backbone = tv_models.densenet201(weights=weights)
        backbone.classifier = nn.Linear(backbone.classifier.in_features, num_classes)
        return backbone

    if arch == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = tv_models.efficientnet_b0(weights=weights)
        backbone.classifier[1] = nn.Linear(backbone.classifier[1].in_features, num_classes)
        return backbone

    if arch in {"resnet18_cbam", "resnet50_cbam"}:
        variant = "resnet18" if arch == "resnet18_cbam" else "resnet50"
        return ResNetCBAM(variant=variant, num_classes=num_classes, pretrained=pretrained, dropout=dropout)

    if arch == "vit_tiny_cbam_tokens":
        return ViTWithTokenCBAM(
            timm_name="vit_tiny_patch16_224",
            num_classes=num_classes,
            pretrained=pretrained,
            img_size=image_size,
        )

    if arch == "vit_base_cbam_tokens":
        return ViTWithTokenCBAM(
            timm_name="vit_base_patch16_224",
            num_classes=num_classes,
            pretrained=pretrained,
            img_size=image_size,
        )

    import timm

    create_kwargs: Dict[str, Any] = {
        "pretrained": pretrained,
        "num_classes": num_classes,
    }
    if arch.startswith("vit_") or arch.startswith("swin_"):
        create_kwargs["img_size"] = image_size
    return timm.create_model(arch, **create_kwargs)


def build_param_groups(
    model: nn.Module,
    head_lr: float,
    backbone_lr: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Separate classifier head parameters from backbone parameters for differential LR."""
    if backbone_lr is None or abs(head_lr - backbone_lr) < 1e-12:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": head_lr}]

    head_params: List[torch.nn.Parameter] = []
    backbone_params: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(token in name for token in ("classifier", "head", ".fc.")):
            head_params.append(param)
        else:
            backbone_params.append(param)

    groups: List[Dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups or [{"params": [p for p in model.parameters() if p.requires_grad], "lr": head_lr}]
