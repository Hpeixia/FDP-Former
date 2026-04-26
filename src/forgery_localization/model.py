from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from .losses import build_detection_targets, dice_loss, sigmoid_focal_loss, stabilize_logits


def _make_divisible(value: int, divisor: int = 8) -> int:
    return int((value + divisor - 1) // divisor * divisor)


def masks_to_boxes(masks: torch.Tensor) -> torch.Tensor:
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)
    boxes = []
    for mask in masks:
        ys, xs = torch.where(mask > 0)
        if ys.numel() == 0 or xs.numel() == 0:
            boxes.append(torch.zeros((4,), device=masks.device))
            continue
        x1 = xs.min().float()
        y1 = ys.min().float()
        x2 = (xs.max() + 1).float()
        y2 = (ys.max() + 1).float()
        boxes.append(torch.stack([x1, y1, x2, y2]))
    return torch.stack(boxes, dim=0)


def box_iou_tensor(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), device=boxes1.device)

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    intersection = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / union.clamp(min=1.0e-6)


def batched_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)
    order = torch.argsort(scores, descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        current = int(order[0].item())
        keep.append(current)
        if order.numel() == 1:
            break
        current_box = boxes[current].unsqueeze(0)
        rest = order[1:]
        overlaps = box_iou_tensor(current_box, boxes[rest]).squeeze(0)
        order = rest[overlaps < iou_threshold]
    return torch.tensor(keep, device=boxes.device, dtype=torch.long)


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, kernel_size=3, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = x + residual
        return self.relu(x)


class TinyBackbone(nn.Module):
    def __init__(self, in_channels: int, base_channels: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvNormAct(in_channels, base_channels, kernel_size=7, stride=2),
            ConvNormAct(base_channels, base_channels, kernel_size=3, stride=1),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(base_channels, base_channels * 2, stride=2),
            ResidualBlock(base_channels * 2, base_channels * 2),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(base_channels * 2, base_channels * 4, stride=2),
            ResidualBlock(base_channels * 4, base_channels * 4),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(base_channels * 4, base_channels * 8, stride=2),
            ResidualBlock(base_channels * 8, base_channels * 8),
        )
        self.stage5 = nn.Sequential(
            ResidualBlock(base_channels * 8, base_channels * 8, stride=2),
            ResidualBlock(base_channels * 8, base_channels * 8),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)
        return [c2, c3, c4, c5]


class ResNetBackbone(nn.Module):
    def __init__(self, variant: str = "resnet50", pretrained: bool = False) -> None:
        super().__init__()
        builders = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
            "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
            "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
        }
        if variant not in builders:
            raise ValueError(f"Unsupported ResNet variant: {variant}")

        builder, default_weights = builders[variant]
        weights = default_weights if pretrained else None
        backbone = builder(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        if variant in {"resnet18", "resnet34"}:
            self.out_channels = [64, 128, 256, 512]
        else:
            self.out_channels = [256, 512, 1024, 2048]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]


class SwinTBackbone(nn.Module):
    def __init__(self, pretrained: bool = False, freeze_stages: int = 0) -> None:
        super().__init__()
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        backbone = models.swin_t(weights=weights)
        self.features = backbone.features
        self.out_channels = [96, 192, 384, 768]
        self.freeze_stages = freeze_stages
        if freeze_stages > 0:
            self._freeze_early_stages(freeze_stages)

    def _freeze_early_stages(self, freeze_stages: int) -> None:
        stage_groups = [(0, 1), (2, 3), (4, 5), (6, 7)]
        for stage_index, indices in enumerate(stage_groups):
            if stage_index >= freeze_stages:
                break
            for feature_index in indices:
                for parameter in self.features[feature_index].parameters():
                    parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        out = x
        for index, layer in enumerate(self.features):
            out = layer(out)
            if index in {1, 3, 5, 7}:
                outputs.append(out.permute(0, 3, 1, 2).contiguous())
        return outputs


class EfficientNetB4Backbone(nn.Module):
    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b4(weights=weights)
        self.features = backbone.features
        self.out_channels = [56, 160, 448, 1792]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        captured: dict[str, torch.Tensor] = {}
        out = x
        for index, layer in enumerate(self.features):
            out = layer(out)
            if index == 3:
                captured["c3"] = out
            elif index == 5:
                captured["c4"] = out
            elif index == 7:
                captured["c5"] = out
            elif index == 8:
                captured["c6"] = out

        return [captured["c3"], captured["c4"], captured["c5"], captured["c6"]]


class LAAInceptionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        branch_channels = out_channels // 4
        self.branch1 = ConvNormAct(in_channels, branch_channels, kernel_size=1)
        self.branch2 = nn.Sequential(
            ConvNormAct(in_channels, branch_channels, kernel_size=1),
            ConvNormAct(branch_channels, branch_channels, kernel_size=3),
        )
        self.branch3 = nn.Sequential(
            ConvNormAct(in_channels, branch_channels, kernel_size=1),
            ConvNormAct(branch_channels, branch_channels, kernel_size=5),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            ConvNormAct(in_channels, branch_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                self.branch1(x),
                self.branch2(x),
                self.branch3(x),
                self.branch4(x),
            ],
            dim=1,
        )


class LAAHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LAAClsHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_channels, out_channels, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LAAEFPNDecoder(nn.Module):
    def __init__(
        self,
        use_c3: bool = True,
        use_c4: bool = True,
        use_c51: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_c3 = use_c3
        self.use_c4 = use_c4
        self.use_c51 = use_c51
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        deconv2_in = 896 if use_c51 else 448
        deconv3_in = 320 if use_c4 else 160
        inception_in = 112 if use_c3 else 56

        self.deconv1 = ConvNormAct(1792, 448, kernel_size=3)
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(deconv2_in, 160, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
        )
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(deconv3_in, 56, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(56),
            nn.ReLU(inplace=True),
        )
        self.inception = LAAInceptionBlock(inception_in, inception_in)
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(inception_in, inception_in, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(inception_in),
            nn.ReLU(inplace=True),
        )
        self.out_channels = inception_in

    def _gated_fuse(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        gate = 1.0 - torch.sigmoid(x)
        return torch.cat([x, gate * skip], dim=1)

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor, c6: torch.Tensor) -> torch.Tensor:
        x = self.deconv1(self.dropout(c6))
        if self.use_c51:
            x = self._gated_fuse(x, self.dropout(c5))

        x = self.deconv2(x)
        if self.use_c4:
            x = self._gated_fuse(x, self.dropout(c4))

        x = self.deconv3(x)
        if self.use_c3:
            x = self._gated_fuse(x, self.dropout(c3))

        x = self.inception(x)
        x = self.deconv4(x)
        return x


class FixedHighPass(nn.Module):
    def __init__(self, channels: int = 3) -> None:
        super().__init__()
        self.filter = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        kernel = torch.tensor(
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        weight = kernel.repeat(channels, 1, 1, 1)
        with torch.no_grad():
            self.filter.weight.copy_(weight)
        self.filter.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.filter(x)


class DetailPyramidStem(nn.Module):
    def __init__(self, half_channels: int, quarter_channels: int) -> None:
        super().__init__()
        self.half_tower = nn.Sequential(
            ConvNormAct(3, half_channels, kernel_size=3, stride=2),
            ConvNormAct(half_channels, half_channels, kernel_size=3, stride=1),
        )
        self.quarter_tower = nn.Sequential(
            ConvNormAct(half_channels, quarter_channels, kernel_size=3, stride=2),
            ConvNormAct(quarter_channels, quarter_channels, kernel_size=3, stride=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.half_tower(x)
        quarter = self.quarter_tower(half)
        return half, quarter


class FaceXRayBackbone(nn.Module):
    def __init__(self, variant: str = "resnet18", pretrained: bool = False) -> None:
        super().__init__()
        self.high_pass = FixedHighPass(channels=3)
        self.input_fuse = ConvNormAct(6, 3, kernel_size=3, stride=1)
        self.backbone = ResNetBackbone(variant=variant, pretrained=pretrained)
        self.out_channels = self.backbone.out_channels

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        residual = self.high_pass(x)
        fused = self.input_fuse(torch.cat([x, residual], dim=1))
        features = self.backbone(fused)
        return features, residual


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, stride: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        height, width = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, height, width


class EfficientSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int) -> None:
        super().__init__()
        self.sr_ratio = sr_ratio
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio, bias=False)
            self.norm = nn.LayerNorm(dim)
        else:
            self.sr = None
            self.norm = None

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        if self.sr is not None:
            reduced = x.transpose(1, 2).reshape(x.shape[0], x.shape[2], height, width)
            reduced = self.sr(reduced).flatten(2).transpose(1, 2)
            reduced = self.norm(reduced)
        else:
            reduced = x
        attended, _ = self.attn(x, reduced, reduced, need_weights=False)
        return attended


class MixFFN(nn.Module):
    def __init__(self, dim: int, expansion: int = 4) -> None:
        super().__init__()
        hidden_dim = dim * expansion
        self.fc1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch_size, _, channels = x.shape
        x = x.transpose(1, 2).reshape(batch_size, channels, height, width)
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.fc2(x)
        return x.flatten(2).transpose(1, 2)


class MixTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim=dim, num_heads=num_heads, sr_ratio=sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim=dim, expansion=mlp_ratio)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), height, width)
        x = x + self.ffn(self.norm2(x), height, width)
        return x


class MixVisionTransformerBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dims = [64, 128, 320, 512]
        depths = [3, 4, 6, 3]
        heads = [1, 2, 5, 8]
        sr_ratios = [8, 4, 2, 1]

        self.patch_embeds = nn.ModuleList(
            [
                OverlapPatchEmbed(3, dims[0], patch_size=7, stride=4),
                OverlapPatchEmbed(dims[0], dims[1], patch_size=3, stride=2),
                OverlapPatchEmbed(dims[1], dims[2], patch_size=3, stride=2),
                OverlapPatchEmbed(dims[2], dims[3], patch_size=3, stride=2),
            ]
        )
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [MixTransformerBlock(dim=dims[index], num_heads=heads[index], sr_ratio=sr_ratios[index]) for _ in range(depths[index])]
                )
                for index in range(4)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for dim in dims])
        self.out_channels = dims

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        current = x
        for patch_embed, blocks, norm in zip(self.patch_embeds, self.blocks, self.norms):
            tokens, height, width = patch_embed(current)
            for block in blocks:
                tokens = block(tokens, height, width)
            tokens = norm(tokens)
            current = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], height, width)
            features.append(current)
        return features


class FPN(nn.Module):
    def __init__(self, in_channels_list: list[int], out_channels: int) -> None:
        super().__init__()
        self.laterals = nn.ModuleList(
            [nn.Conv2d(channels, out_channels, kernel_size=1) for channels in in_channels_list]
        )
        self.smooth = nn.ModuleList(
            [ConvNormAct(out_channels, out_channels, kernel_size=3) for _ in in_channels_list]
        )

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        laterals = [lateral(feature) for lateral, feature in zip(self.laterals, features)]
        for index in range(len(laterals) - 2, -1, -1):
            upsampled = F.interpolate(laterals[index + 1], size=laterals[index].shape[-2:], mode="nearest")
            laterals[index] = laterals[index] + upsampled
        return [smooth(feature) for smooth, feature in zip(self.smooth, laterals)]


def upsample_and_concat(features: list[torch.Tensor]) -> torch.Tensor:
    target_size = features[0].shape[-2:]
    return torch.cat(
        [
            feature if feature.shape[-2:] == target_size else F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            for feature in features
        ],
        dim=1,
    )


class FPNFuseSegHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            ConvNormAct(in_channels, hidden_channels, kernel_size=3),
            ConvNormAct(hidden_channels, hidden_channels, kernel_size=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        logits = self.head(x)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class BasisBlendSegHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, num_bases: int = 4) -> None:
        super().__init__()
        self.tower = nn.Sequential(
            ConvNormAct(in_channels, hidden_channels, kernel_size=3),
            ConvNormAct(hidden_channels, hidden_channels, kernel_size=3),
        )
        self.basis = nn.Conv2d(hidden_channels, num_bases, kernel_size=1)
        self.coefficients = nn.Conv2d(hidden_channels, num_bases, kernel_size=1)

    def forward(self, x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        features = self.tower(x)
        basis = self.basis(features)
        coefficients = torch.sigmoid(self.coefficients(features))
        logits = (basis * coefficients).sum(dim=1, keepdim=True)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class QueryDecoderLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        residual = queries
        queries = self.norm1(queries)
        queries = residual + self.self_attn(queries, queries, queries, need_weights=False)[0]

        residual = queries
        queries = self.norm2(queries)
        queries = residual + self.cross_attn(queries, memory, memory, need_weights=False)[0]

        residual = queries
        queries = self.norm3(queries)
        queries = residual + self.ffn(queries)
        return queries


class QueryMaskSegHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, num_queries: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        # Project fused pixel features into the query decoding space.
        self.mask_feature = ConvNormAct(in_channels, hidden_channels, kernel_size=3)
        self.query_embed = nn.Embedding(num_queries, hidden_channels)
        self.layers = nn.ModuleList([QueryDecoderLayer(dim=hidden_channels, num_heads=4) for _ in range(num_layers)])
        self.mask_embed = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.score_head = nn.Linear(hidden_channels, 1)

    def forward(self, x: torch.Tensor, output_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pixel_features = self.mask_feature(x)
        # Flatten spatial features into token-like memory for cross-attention.
        memory = pixel_features.flatten(2).transpose(1, 2)
        queries = self.query_embed.weight.unsqueeze(0).expand(pixel_features.shape[0], -1, -1)
        for layer in self.layers:
            queries = layer(queries, memory)
        mask_embeddings = self.mask_embed(queries)
        # Each query predicts one candidate instance mask through a linear mask embedding.
        instance_logits = torch.einsum("bqc,bchw->bqhw", mask_embeddings, pixel_features)
        query_logits = self.score_head(queries).squeeze(-1)
        instance_logits = F.interpolate(instance_logits, size=output_size, mode="bilinear", align_corners=False)
        seg_logits = instance_logits.amax(dim=1, keepdim=True)
        seg_logits = F.interpolate(seg_logits, size=output_size, mode="bilinear", align_corners=False)
        return seg_logits, instance_logits, query_logits


class DetectionAndImageHeads(nn.Module):
    def __init__(self, feature_channels: int, image_channels: int) -> None:
        super().__init__()
        self.det_tower = nn.Sequential(
            ConvNormAct(feature_channels, feature_channels, kernel_size=3),
            ConvNormAct(feature_channels, feature_channels, kernel_size=3),
        )
        self.center_head = nn.Conv2d(feature_channels, 1, kernel_size=1)
        self.size_head = nn.Conv2d(feature_channels, 2, kernel_size=1)
        self.offset_head = nn.Conv2d(feature_channels, 2, kernel_size=1)
        hidden = _make_divisible(max(feature_channels // 2, 64), 8)
        self.image_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(image_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, det_features: torch.Tensor, image_features: torch.Tensor) -> dict[str, torch.Tensor]:
        det = self.det_tower(det_features)
        return {
            "center_logits": self.center_head(det),
            "size_map": F.relu(self.size_head(det)),
            "offset_map": self.offset_head(det),
            "image_logits": self.image_head(image_features),
        }


class DetectionDecodeMixin:
    center_threshold: float
    mask_threshold: float
    max_detections: int
    query_threshold: float

    def decode(
        self,
        outputs: dict[str, torch.Tensor],
        score_threshold: float | None = None,
        mask_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        score_threshold = self.center_threshold if score_threshold is None else score_threshold
        mask_threshold = self.mask_threshold if mask_threshold is None else mask_threshold
        max_detections = self.max_detections if max_detections is None else max_detections

        if "instance_logits" in outputs and "query_logits" in outputs:
            query_threshold = getattr(self, "query_threshold", score_threshold)
            return self._decode_queries(
                outputs,
                score_threshold=query_threshold,
                mask_threshold=mask_threshold,
                max_detections=max_detections,
            )

        center_prob = torch.sigmoid(outputs["center_logits"])
        seg_prob = torch.sigmoid(outputs["seg_logits"])
        size_map = outputs["size_map"]
        offset_map = outputs["offset_map"]

        pooled = F.max_pool2d(center_prob, kernel_size=3, stride=1, padding=1)
        peaks = (center_prob == pooled) & (center_prob >= score_threshold)

        batch_size = center_prob.shape[0]
        output_h, output_w = center_prob.shape[-2:]
        input_h, input_w = seg_prob.shape[-2:]
        stride_y = input_h / max(output_h, 1)
        stride_x = input_w / max(output_w, 1)

        predictions: list[dict[str, torch.Tensor]] = []
        for batch_index in range(batch_size):
            ys, xs = torch.where(peaks[batch_index, 0])
            scores = center_prob[batch_index, 0, ys, xs]
            if scores.numel() == 0:
                predictions.append(
                    {
                        "boxes": torch.zeros((0, 4), device=center_prob.device),
                        "scores": torch.zeros((0,), device=center_prob.device),
                        "masks": torch.zeros((0, input_h, input_w), device=center_prob.device),
                        "image_score": torch.sigmoid(outputs["image_logits"][batch_index]).view(1),
                    }
                )
                continue

            scores, order = torch.sort(scores, descending=True)
            order = order[:max_detections]
            ys = ys[order]
            xs = xs[order]
            scores = scores[:max_detections]

            boxes = []
            masks = []
            global_mask = (seg_prob[batch_index, 0] >= mask_threshold).float()
            for y_index, x_index in zip(ys, xs):
                width = torch.clamp(size_map[batch_index, 0, y_index, x_index] * stride_x, min=2.0)
                height = torch.clamp(size_map[batch_index, 1, y_index, x_index] * stride_y, min=2.0)
                center_x = (x_index.float() + offset_map[batch_index, 0, y_index, x_index]) * stride_x
                center_y = (y_index.float() + offset_map[batch_index, 1, y_index, x_index]) * stride_y

                x1 = torch.clamp(center_x - width / 2.0, min=0.0, max=float(input_w - 1))
                y1 = torch.clamp(center_y - height / 2.0, min=0.0, max=float(input_h - 1))
                x2 = torch.clamp(center_x + width / 2.0, min=0.0, max=float(input_w))
                y2 = torch.clamp(center_y + height / 2.0, min=0.0, max=float(input_h))

                instance_mask = global_mask.clone()
                instance_mask[: int(torch.floor(y1).item()), :] = 0
                instance_mask[int(torch.ceil(y2).item()) :, :] = 0
                instance_mask[:, : int(torch.floor(x1).item())] = 0
                instance_mask[:, int(torch.ceil(x2).item()) :] = 0

                boxes.append(torch.stack([x1, y1, x2, y2]))
                masks.append(instance_mask)

            predictions.append(
                {
                    "boxes": torch.stack(boxes, dim=0),
                    "scores": scores,
                    "masks": torch.stack(masks, dim=0),
                    "image_score": torch.sigmoid(outputs["image_logits"][batch_index]).view(1),
                }
            )

        return predictions

    def _decode_queries(
        self,
        outputs: dict[str, torch.Tensor],
        score_threshold: float,
        mask_threshold: float,
        max_detections: int,
    ) -> list[dict[str, torch.Tensor]]:
        mask_probs = torch.sigmoid(outputs["instance_logits"])
        query_scores = torch.sigmoid(outputs["query_logits"])
        predictions: list[dict[str, torch.Tensor]] = []
        for batch_index in range(mask_probs.shape[0]):
            masks = mask_probs[batch_index]
            scores = query_scores[batch_index]
            binary_masks = masks >= mask_threshold
            valid_mask = binary_masks.flatten(1).sum(dim=1) >= 32
            score_mask = scores >= score_threshold
            keep = valid_mask & score_mask

            if keep.sum() == 0:
                predictions.append(
                    {
                        "boxes": torch.zeros((0, 4), device=masks.device),
                        "scores": torch.zeros((0,), device=masks.device),
                        "masks": torch.zeros((0, masks.shape[-2], masks.shape[-1]), device=masks.device),
                        "image_score": torch.sigmoid(outputs["image_logits"][batch_index]).view(1),
                    }
                )
                continue

            kept_masks = binary_masks[keep].float()
            kept_scores = scores[keep]
            kept_boxes = masks_to_boxes(kept_masks)
            non_empty = ((kept_boxes[:, 2] - kept_boxes[:, 0]) > 1) & ((kept_boxes[:, 3] - kept_boxes[:, 1]) > 1)
            kept_masks = kept_masks[non_empty]
            kept_scores = kept_scores[non_empty]
            kept_boxes = kept_boxes[non_empty]

            if kept_boxes.numel() == 0:
                predictions.append(
                    {
                        "boxes": torch.zeros((0, 4), device=masks.device),
                        "scores": torch.zeros((0,), device=masks.device),
                        "masks": torch.zeros((0, masks.shape[-2], masks.shape[-1]), device=masks.device),
                        "image_score": torch.sigmoid(outputs["image_logits"][batch_index]).view(1),
                    }
                )
                continue

            keep_indices = batched_nms(kept_boxes, kept_scores, iou_threshold=0.5)[:max_detections]
            predictions.append(
                {
                    "boxes": kept_boxes[keep_indices],
                    "scores": kept_scores[keep_indices],
                    "masks": kept_masks[keep_indices],
                    "image_score": torch.sigmoid(outputs["image_logits"][batch_index]).view(1),
                }
            )
        return predictions


def prob_to_logits(probabilities: torch.Tensor, eps: float = 1.0e-4) -> torch.Tensor:
    return torch.logit(probabilities.clamp(min=eps, max=1.0 - eps))


class TorchvisionMaskRCNNNet(nn.Module):
    uses_internal_loss = True

    def __init__(
        self,
        pretrained: bool = False,
        pretrained_backbone: bool = True,
        trainable_backbone_layers: int | None = 3,
        image_min_size: int = 512,
        image_max_size: int = 512,
        center_threshold: float = 0.25,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
        box_score_threshold: float = 0.25,
        box_nms_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections
        weights = models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        weights_backbone = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None
        self.detector = models.detection.maskrcnn_resnet50_fpn(
            weights=weights,
            num_classes=2,
            weights_backbone=weights_backbone,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=image_min_size,
            max_size=image_max_size,
            box_score_thresh=box_score_threshold,
            box_nms_thresh=box_nms_threshold,
            box_detections_per_img=max_detections,
        )

    def _build_targets(self, batch: dict[str, torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        targets: list[dict[str, torch.Tensor]] = []
        for sample_index, (boxes, instance_masks) in enumerate(zip(batch["boxes"], batch["instance_masks"])):
            image_h, image_w = batch["images"][sample_index].shape[-2:]
            target_masks = instance_masks.float()
            if target_masks.ndim == 4:
                target_masks = target_masks.squeeze(1)
            if target_masks.numel() > 0:
                binary_masks = target_masks > 0.5
                non_empty = binary_masks.flatten(1).sum(dim=1) > 0
                target_masks = target_masks[non_empty]
            if target_masks.numel() == 0:
                target_masks = torch.zeros((0, image_h, image_w), device=batch["images"].device, dtype=torch.float32)
                target_boxes = torch.zeros((0, 4), device=batch["images"].device, dtype=torch.float32)
            else:
                target_boxes = masks_to_boxes(target_masks > 0.5)
                valid_boxes = ((target_boxes[:, 2] - target_boxes[:, 0]) > 1.0) & ((target_boxes[:, 3] - target_boxes[:, 1]) > 1.0)
                target_masks = target_masks[valid_boxes]
                target_boxes = target_boxes[valid_boxes]
                if target_boxes.numel() == 0:
                    target_masks = torch.zeros((0, image_h, image_w), device=batch["images"].device, dtype=torch.float32)
                    target_boxes = torch.zeros((0, 4), device=batch["images"].device, dtype=torch.float32)

            labels = torch.ones((target_boxes.shape[0],), device=target_boxes.device, dtype=torch.int64)
            areas = (
                (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0.0)
                * (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0.0)
            )
            targets.append(
                {
                    "boxes": target_boxes,
                    "labels": labels,
                    "masks": target_masks,
                    "image_id": torch.tensor([sample_index], device=target_boxes.device, dtype=torch.int64),
                    "area": areas,
                    "iscrowd": torch.zeros((target_boxes.shape[0],), device=target_boxes.device, dtype=torch.int64),
                }
            )
        return targets

    def compute_training_output_and_loss(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, float]]:
        images = [image for image in batch["images"]]
        targets = self._build_targets(batch)
        loss_dict = self.detector(images, targets)
        total_loss = sum(loss_dict.values())
        metrics = {"loss_total": float(total_loss.detach().cpu())}
        metrics.update({f"loss_{key}": float(value.detach().cpu()) for key, value in loss_dict.items()})
        return {}, total_loss, metrics

    def _format_outputs(
        self,
        predictions: list[dict[str, torch.Tensor]],
        image_size: tuple[int, int],
    ) -> dict[str, torch.Tensor | list[dict[str, torch.Tensor]]]:
        batch_size = len(predictions)
        image_h, image_w = image_size
        device = predictions[0]["boxes"].device if predictions else torch.device("cpu")
        seg_probs = torch.zeros((batch_size, 1, image_h, image_w), device=device)
        image_probs = torch.zeros((batch_size, 1), device=device)
        raw_predictions: list[dict[str, torch.Tensor]] = []

        for batch_index, prediction in enumerate(predictions):
            boxes = prediction["boxes"][: self.max_detections]
            scores = prediction["scores"][: self.max_detections]
            masks = prediction["masks"][: self.max_detections, 0] if prediction["masks"].numel() > 0 else torch.zeros(
                (0, image_h, image_w),
                device=device,
            )
            if masks.shape[-2:] != (image_h, image_w):
                masks = F.interpolate(
                    masks.unsqueeze(1),
                    size=(image_h, image_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)

            raw_predictions.append(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "masks": masks,
                }
            )

            if masks.numel() > 0:
                seg_probs[batch_index, 0] = masks.max(dim=0).values
                image_probs[batch_index, 0] = scores.max()

        return {
            "seg_logits": prob_to_logits(seg_probs),
            "image_logits": prob_to_logits(image_probs),
            "raw_predictions": raw_predictions,
        }

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor | list[dict[str, torch.Tensor]]]:
        image_list = [image for image in images]
        predictions = self.detector(image_list)
        return self._format_outputs(predictions, image_size=tuple(images.shape[-2:]))

    def decode(
        self,
        outputs: dict[str, torch.Tensor | list[dict[str, torch.Tensor]]],
        score_threshold: float | None = None,
        mask_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        score_threshold = self.center_threshold if score_threshold is None else score_threshold
        mask_threshold = self.mask_threshold if mask_threshold is None else mask_threshold
        max_detections = self.max_detections if max_detections is None else max_detections

        decoded: list[dict[str, torch.Tensor]] = []
        raw_predictions = outputs.get("raw_predictions", [])
        image_scores = torch.sigmoid(outputs["image_logits"])
        for batch_index, prediction in enumerate(raw_predictions):
            boxes = prediction["boxes"]
            scores = prediction["scores"]
            masks = prediction["masks"]

            keep = scores >= score_threshold
            boxes = boxes[keep][:max_detections]
            scores = scores[keep][:max_detections]
            masks = masks[keep][:max_detections]
            binary_masks = (masks >= mask_threshold).float()

            valid = binary_masks.flatten(1).sum(dim=1) >= 16 if binary_masks.numel() > 0 else torch.zeros((0,), dtype=torch.bool, device=boxes.device)
            boxes = boxes[valid]
            scores = scores[valid]
            binary_masks = binary_masks[valid]

            if boxes.numel() == 0:
                decoded.append(
                    {
                        "boxes": torch.zeros((0, 4), device=image_scores.device),
                        "scores": torch.zeros((0,), device=image_scores.device),
                        "masks": torch.zeros(
                            (0, outputs["seg_logits"].shape[-2], outputs["seg_logits"].shape[-1]),
                            device=image_scores.device,
                        ),
                        "image_score": image_scores[batch_index].view(1),
                    }
                )
                continue

            decoded.append(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "masks": binary_masks,
                    "image_score": image_scores[batch_index].view(1),
                }
            )
        return decoded


class HybridForgeryNet(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        fpn_channels: int = 96,
        center_threshold: float = 0.03,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        self.backbone = TinyBackbone(in_channels=in_channels, base_channels=base_channels)
        self.fpn = FPN(
            in_channels_list=[base_channels * 2, base_channels * 4, base_channels * 8, base_channels * 8],
            out_channels=fpn_channels,
        )
        self.seg_head = FPNFuseSegHead(in_channels=fpn_channels * 4, hidden_channels=fpn_channels)
        self.prediction_heads = DetectionAndImageHeads(feature_channels=fpn_channels, image_channels=fpn_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        pyramids = self.fpn(self.backbone(images))
        fused = upsample_and_concat(pyramids)
        seg_logits = self.seg_head(fused, output_size=images.shape[-2:])
        outputs = self.prediction_heads(det_features=pyramids[0], image_features=pyramids[-1])
        outputs["seg_logits"] = seg_logits
        return outputs


class FaceXRayNet(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        variant: str = "resnet18",
        fpn_channels: int = 128,
        center_threshold: float = 0.03,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
        pretrained_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        self.backbone = FaceXRayBackbone(variant=variant, pretrained=pretrained_backbone)
        self.edge_proj = ConvNormAct(3, max(fpn_channels // 4, 16), kernel_size=3)
        self.fpn = FPN(self.backbone.out_channels, fpn_channels)
        self.seg_head = FPNFuseSegHead(
            in_channels=fpn_channels * 4 + max(fpn_channels // 4, 16),
            hidden_channels=fpn_channels,
        )
        self.prediction_heads = DetectionAndImageHeads(feature_channels=fpn_channels, image_channels=fpn_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features, residual = self.backbone(images)
        pyramids = self.fpn(features)
        edge = self.edge_proj(F.interpolate(residual, size=pyramids[0].shape[-2:], mode="bilinear", align_corners=False))
        fused = upsample_and_concat(pyramids + [edge])
        seg_logits = self.seg_head(fused, output_size=images.shape[-2:])
        outputs = self.prediction_heads(det_features=pyramids[0], image_features=pyramids[-1])
        outputs["seg_logits"] = seg_logits
        return outputs


class BlendMaskNet(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        variant: str = "resnet50",
        fpn_channels: int = 128,
        num_bases: int = 8,
        center_threshold: float = 0.03,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
        pretrained_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        self.backbone = ResNetBackbone(variant=variant, pretrained=pretrained_backbone)
        self.fpn = FPN(self.backbone.out_channels, fpn_channels)
        self.seg_head = BasisBlendSegHead(in_channels=fpn_channels * 4, hidden_channels=fpn_channels, num_bases=num_bases)
        self.prediction_heads = DetectionAndImageHeads(feature_channels=fpn_channels, image_channels=fpn_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        pyramids = self.fpn(self.backbone(images))
        fused = upsample_and_concat(pyramids)
        seg_logits = self.seg_head(fused, output_size=images.shape[-2:])
        outputs = self.prediction_heads(det_features=pyramids[0], image_features=pyramids[-1])
        outputs["seg_logits"] = seg_logits
        return outputs


class RetinaMaskNet(BlendMaskNet):
    """
    A lightweight RetinaMask-style baseline built on the same one-stage
    ResNet-FPN detection + basis-mask formulation as BlendMask.
    Keeping the module layout aligned lets us warm-start from existing
    BlendMask checkpoints for faster convergence on new datasets.
    """

    pass


class LAANet(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        head_conv: int = 64,
        cstency_channels: int = 256,
        center_threshold: float = 0.05,
        mask_threshold: float = 0.35,
        max_detections: int = 20,
        pretrained_backbone: bool = False,
        use_c3: bool = True,
        use_c4: bool = True,
        use_c51: bool = True,
        decoder_dropout: float = 0.1,
        loss_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        loss_config = loss_config or {}
        self.loss_weights = {
            "laa_heatmap": float(loss_config.get("laa_heatmap", 1.0)),
            "laa_cls": float(loss_config.get("laa_cls", 0.5)),
            "laa_consistency": float(loss_config.get("laa_consistency", 0.1)),
            "seg_bce": float(loss_config.get("seg_bce", 0.25)),
            "seg_dice": float(loss_config.get("seg_dice", 0.25)),
            "det_heatmap": float(loss_config.get("det_heatmap", 0.75)),
            "det_size": float(loss_config.get("det_size", 0.15)),
            "det_offset": float(loss_config.get("det_offset", 0.08)),
        }
        self.hm_epsilon = float(loss_config.get("laa_hm_epsilon", 0.35))
        self.hm_noise_distribution = float(loss_config.get("laa_hm_noise_distribution", 0.2))

        self.backbone = EfficientNetB4Backbone(pretrained=pretrained_backbone)
        self.decoder = LAAEFPNDecoder(
            use_c3=use_c3,
            use_c4=use_c4,
            use_c51=use_c51,
            dropout=decoder_dropout,
        )
        decoder_channels = self.decoder.out_channels

        self.hm_head = LAAHead(decoder_channels, head_conv, 1)
        self.cstency_head = LAAHead(decoder_channels, head_conv, cstency_channels)
        self.cls_head = LAAClsHead(decoder_channels, head_conv, 1)

        det_channels = _make_divisible(max(decoder_channels, 64), 8)
        self.det_tower = nn.Sequential(
            ConvNormAct(decoder_channels, det_channels, kernel_size=3),
            ConvNormAct(det_channels, det_channels, kernel_size=3),
        )
        self.center_head = nn.Conv2d(det_channels, 1, kernel_size=1)
        self.size_head = nn.Conv2d(det_channels, 2, kernel_size=1)
        self.offset_head = nn.Conv2d(det_channels, 2, kernel_size=1)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        c3, c4, c5, c6 = self.backbone(images)
        decoder_features = self.decoder(c3, c4, c5, c6)

        hm_logits = self.hm_head(decoder_features)
        cstency_logits = self.cstency_head(decoder_features)
        image_logits = self.cls_head(decoder_features)

        det_features = self.det_tower(decoder_features)
        seg_logits = F.interpolate(hm_logits, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return {
            "seg_logits": seg_logits,
            "hm_logits": hm_logits,
            "cstency_logits": cstency_logits,
            "center_logits": self.center_head(det_features),
            "size_map": F.relu(self.size_head(det_features)),
            "offset_map": self.offset_head(det_features),
            "image_logits": image_logits,
        }

    def _laa_heatmap_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = stabilize_logits(logits)
        probs = torch.sigmoid(logits).clamp(min=1.0e-4, max=1.0 - 1.0e-4)
        pos_inds = targets.eq(1.0).float()
        neg_inds = targets.lt(1.0).float()
        neg_weights = torch.pow(1.0 - targets, 4)

        pos_loss = (1.0 - self.hm_epsilon) * torch.log(probs) * torch.pow(1.0 - probs, 2) * pos_inds
        pos_loss = pos_loss + (
            self.hm_epsilon
            * self.hm_noise_distribution
            * torch.log(probs)
            * torch.pow(1.0 - probs, 2)
            * pos_inds
        )
        neg_loss = torch.log(1.0 - probs) * torch.pow(probs, 2) * neg_inds * neg_weights
        num_pos = pos_inds.sum()

        if num_pos > 0:
            return -(pos_loss.sum() + neg_loss.sum()) / num_pos
        return -neg_loss.sum()

    def _consistency_loss(self, embeddings: torch.Tensor, heatmap_targets: torch.Tensor) -> torch.Tensor:
        valid = heatmap_targets.flatten(1).amax(dim=1) > 0
        if not valid.any():
            return embeddings.sum() * 0.0

        embeddings = embeddings[valid]
        heatmap_targets = heatmap_targets[valid]
        batch_size, channels, height, width = embeddings.shape
        flat_embeddings = embeddings.flatten(2)
        flat_targets = heatmap_targets.flatten(1)
        anchor_indices = flat_targets.argmax(dim=1)
        anchor_features = flat_embeddings.gather(
            2,
            anchor_indices.view(batch_size, 1, 1).expand(-1, channels, 1),
        ).squeeze(-1)
        similarity_logits = torch.einsum("bc,bcn->bn", anchor_features, flat_embeddings) / math.sqrt(float(channels))
        similarity_logits = similarity_logits.view(batch_size, 1, height, width)
        return F.binary_cross_entropy_with_logits(similarity_logits, heatmap_targets)

    def compute_training_output_and_loss(self, batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, float]]:
        outputs = self(batch["images"])
        seg_targets = batch["seg_masks"]
        image_targets = batch["image_labels"]
        heatmap_targets = F.interpolate(seg_targets, size=outputs["hm_logits"].shape[-2:], mode="nearest")

        laa_heatmap = self._laa_heatmap_loss(outputs["hm_logits"], heatmap_targets)
        laa_cls = F.binary_cross_entropy_with_logits(stabilize_logits(outputs["image_logits"]), image_targets)
        laa_consistency = self._consistency_loss(outputs["cstency_logits"], heatmap_targets)

        seg_bce = F.binary_cross_entropy_with_logits(stabilize_logits(outputs["seg_logits"]), seg_targets)
        seg_dice = dice_loss(outputs["seg_logits"], seg_targets)

        det_targets = build_detection_targets(
            boxes_list=batch["boxes"],
            output_size=outputs["center_logits"].shape[-2:],
            image_size=batch["images"].shape[-2:],
            device=outputs["center_logits"].device,
        )
        det_heatmap = sigmoid_focal_loss(outputs["center_logits"], det_targets["heatmap"])
        positive_mask = det_targets["positive_mask"].expand_as(outputs["size_map"])
        if positive_mask.any():
            det_size = F.l1_loss(outputs["size_map"][positive_mask], det_targets["size"][positive_mask])
            det_offset = F.l1_loss(outputs["offset_map"][positive_mask], det_targets["offset"][positive_mask])
        else:
            det_size = outputs["size_map"].sum() * 0.0
            det_offset = outputs["offset_map"].sum() * 0.0

        total = (
            self.loss_weights["laa_heatmap"] * laa_heatmap
            + self.loss_weights["laa_cls"] * laa_cls
            + self.loss_weights["laa_consistency"] * laa_consistency
            + self.loss_weights["seg_bce"] * seg_bce
            + self.loss_weights["seg_dice"] * seg_dice
            + self.loss_weights["det_heatmap"] * det_heatmap
            + self.loss_weights["det_size"] * det_size
            + self.loss_weights["det_offset"] * det_offset
        )

        metrics = {
            "loss_total": float(total.detach().cpu()),
            "loss_laa_heatmap": float(laa_heatmap.detach().cpu()),
            "loss_laa_cls": float(laa_cls.detach().cpu()),
            "loss_laa_consistency": float(laa_consistency.detach().cpu()),
            "loss_seg_bce": float(seg_bce.detach().cpu()),
            "loss_seg_dice": float(seg_dice.detach().cpu()),
            "loss_det_heatmap": float(det_heatmap.detach().cpu()),
            "loss_det_size": float(det_size.detach().cpu()),
            "loss_det_offset": float(det_offset.detach().cpu()),
        }
        return outputs, total, metrics


class SegFormerB2Net(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        decoder_channels: int = 128,
        center_threshold: float = 0.03,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        self.backbone = MixVisionTransformerBackbone()
        self.projections = nn.ModuleList(
            [nn.Conv2d(channels, decoder_channels, kernel_size=1) for channels in self.backbone.out_channels]
        )
        self.fuse = nn.Sequential(
            ConvNormAct(decoder_channels * 4, decoder_channels, kernel_size=1),
            ConvNormAct(decoder_channels, decoder_channels, kernel_size=3),
        )
        self.segmentation = nn.Conv2d(decoder_channels, 1, kernel_size=1)
        self.prediction_heads = DetectionAndImageHeads(feature_channels=decoder_channels, image_channels=self.backbone.out_channels[-1])

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        projected = [projection(feature) for projection, feature in zip(self.projections, features)]
        fused = upsample_and_concat(projected)
        fused = self.fuse(fused)
        seg_logits = self.segmentation(fused)
        seg_logits = F.interpolate(seg_logits, size=images.shape[-2:], mode="bilinear", align_corners=False)
        outputs = self.prediction_heads(det_features=fused, image_features=features[-1])
        outputs["seg_logits"] = seg_logits
        return outputs


class Mask2FormerNet(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        backbone: str = "resnet50",
        fpn_channels: int = 128,
        num_queries: int = 20,
        center_threshold: float = 0.03,
        query_threshold: float = 0.25,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
        pretrained_backbone: bool = False,
        freeze_stages: int = 0,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.query_threshold = query_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        if backbone == "swin_t":
            self.backbone = SwinTBackbone(pretrained=pretrained_backbone, freeze_stages=freeze_stages)
        elif backbone in {"resnet18", "resnet34", "resnet50"}:
            self.backbone = ResNetBackbone(variant=backbone, pretrained=pretrained_backbone)
        else:
            raise ValueError(f"Unsupported Mask2Former backbone: {backbone}")

        self.fpn = FPN(self.backbone.out_channels, fpn_channels)
        self.mask_feature = ConvNormAct(fpn_channels * 4, fpn_channels, kernel_size=3)
        self.query_head = QueryMaskSegHead(
            in_channels=fpn_channels,
            hidden_channels=fpn_channels,
            num_queries=num_queries,
        )
        self.prediction_heads = DetectionAndImageHeads(feature_channels=fpn_channels, image_channels=fpn_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        pyramids = self.fpn(self.backbone(images))
        fused = upsample_and_concat(pyramids)
        mask_features = self.mask_feature(fused)
        seg_logits, instance_logits, query_logits = self.query_head(mask_features, output_size=images.shape[-2:])
        outputs = self.prediction_heads(det_features=pyramids[0], image_features=pyramids[-1])
        outputs["seg_logits"] = seg_logits
        outputs["instance_logits"] = instance_logits
        outputs["query_logits"] = query_logits
        return outputs


class Mask2FormerSwinTNet(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        fpn_channels: int = 128,
        num_queries: int = 20,
        center_threshold: float = 0.03,
        query_threshold: float = 0.25,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
        pretrained_backbone: bool = False,
        freeze_stages: int = 0,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.query_threshold = query_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        self.backbone = SwinTBackbone(pretrained=pretrained_backbone, freeze_stages=freeze_stages)
        self.fpn = FPN(self.backbone.out_channels, fpn_channels)
        self.mask_feature = ConvNormAct(fpn_channels * 4, fpn_channels, kernel_size=3)
        self.query_head = QueryMaskSegHead(in_channels=fpn_channels, hidden_channels=fpn_channels, num_queries=num_queries)
        self.prediction_heads = DetectionAndImageHeads(feature_channels=fpn_channels, image_channels=fpn_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        pyramids = self.fpn(self.backbone(images))
        fused = upsample_and_concat(pyramids)
        mask_features = self.mask_feature(fused)
        seg_logits, instance_logits, query_logits = self.query_head(mask_features, output_size=images.shape[-2:])
        outputs = self.prediction_heads(det_features=pyramids[0], image_features=pyramids[-1])
        outputs["seg_logits"] = seg_logits
        outputs["instance_logits"] = instance_logits
        outputs["query_logits"] = query_logits
        return outputs


class ForensicMask2FormerSwinTNet(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        fpn_channels: int = 128,
        num_queries: int = 20,
        center_threshold: float = 0.03,
        query_threshold: float = 0.25,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
        pretrained_backbone: bool = False,
        freeze_stages: int = 0,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.query_threshold = query_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        prior_channels = max(fpn_channels // 4, 32)
        self.backbone = SwinTBackbone(pretrained=pretrained_backbone, freeze_stages=freeze_stages)
        self.high_pass = FixedHighPass(channels=3)
        self.fpn = FPN(self.backbone.out_channels, fpn_channels)
        self.prior_proj = ConvNormAct(3, prior_channels, kernel_size=3)
        self.mask_feature = ConvNormAct(fpn_channels * 4 + prior_channels, fpn_channels, kernel_size=3)
        self.query_head = QueryMaskSegHead(
            in_channels=fpn_channels,
            hidden_channels=fpn_channels,
            num_queries=num_queries,
        )
        self.boundary_head = nn.Sequential(
            ConvNormAct(fpn_channels, max(fpn_channels // 2, 32), kernel_size=3),
            nn.Conv2d(max(fpn_channels // 2, 32), 1, kernel_size=1),
        )
        self.det_input_proj = ConvNormAct(fpn_channels + prior_channels, fpn_channels, kernel_size=3)
        self.prediction_heads = DetectionAndImageHeads(feature_channels=fpn_channels, image_channels=fpn_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        pyramids = self.fpn(self.backbone(images))
        prior = self.high_pass(images)
        prior_p2 = self.prior_proj(
            F.interpolate(prior, size=pyramids[0].shape[-2:], mode="bilinear", align_corners=False)
        )

        fused = upsample_and_concat(pyramids + [prior_p2])
        mask_features = self.mask_feature(fused)
        seg_logits, instance_logits, query_logits = self.query_head(mask_features, output_size=images.shape[-2:])
        boundary_logits = self.boundary_head(mask_features)
        boundary_logits = F.interpolate(boundary_logits, size=images.shape[-2:], mode="bilinear", align_corners=False)

        det_features = self.det_input_proj(torch.cat([pyramids[0], prior_p2], dim=1))
        outputs = self.prediction_heads(det_features=det_features, image_features=pyramids[-1])
        outputs["seg_logits"] = seg_logits
        outputs["instance_logits"] = instance_logits
        outputs["query_logits"] = query_logits
        outputs["boundary_logits"] = boundary_logits
        return outputs


class ForensicMask2FormerSwinTDetailNet(DetectionDecodeMixin, nn.Module):
    def __init__(
        self,
        fpn_channels: int = 128,
        num_queries: int = 20,
        center_threshold: float = 0.03,
        query_threshold: float = 0.25,
        mask_threshold: float = 0.5,
        max_detections: int = 20,
        pretrained_backbone: bool = False,
        freeze_stages: int = 0,
    ) -> None:
        super().__init__()
        self.center_threshold = center_threshold
        self.query_threshold = query_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

        prior_channels = max(fpn_channels // 4, 32)
        detail_half_channels = max(fpn_channels // 2, 64)
        detail_quarter_channels = max(fpn_channels // 3, 48)

        # The backbone extracts semantic features, while the two auxiliary paths
        # preserve high-pass and shallow-detail cues for localization.
        self.backbone = SwinTBackbone(pretrained=pretrained_backbone, freeze_stages=freeze_stages)
        self.high_pass = FixedHighPass(channels=3)
        self.detail_stem = DetailPyramidStem(
            half_channels=detail_half_channels,
            quarter_channels=detail_quarter_channels,
        )
        self.fpn = FPN(self.backbone.out_channels, fpn_channels)
        self.prior_proj = ConvNormAct(3, prior_channels, kernel_size=3)

        self.quarter_context = ConvNormAct(
            fpn_channels * 4 + prior_channels + detail_quarter_channels,
            fpn_channels,
            kernel_size=3,
        )
        self.mask_feature = ConvNormAct(
            fpn_channels + detail_half_channels + prior_channels,
            fpn_channels,
            kernel_size=3,
        )
        self.query_head = QueryMaskSegHead(
            in_channels=fpn_channels,
            hidden_channels=fpn_channels,
            num_queries=num_queries,
        )
        self.boundary_head = nn.Sequential(
            ConvNormAct(fpn_channels, max(fpn_channels // 2, 32), kernel_size=3),
            nn.Conv2d(max(fpn_channels // 2, 32), 1, kernel_size=1),
        )
        self.det_input_proj = ConvNormAct(
            fpn_channels + detail_half_channels + prior_channels,
            fpn_channels,
            kernel_size=3,
        )
        self.prediction_heads = DetectionAndImageHeads(feature_channels=fpn_channels, image_channels=fpn_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        pyramids = self.fpn(self.backbone(images))
        prior = self.high_pass(images)
        detail_half, detail_quarter = self.detail_stem(images)

        # First fuse quarter-scale semantic, prior, and detail features.
        prior_quarter = self.prior_proj(
            F.interpolate(prior, size=pyramids[0].shape[-2:], mode="bilinear", align_corners=False)
        )
        quarter_fused = upsample_and_concat(pyramids + [prior_quarter, detail_quarter])
        quarter_context = self.quarter_context(quarter_fused)

        # Then refine at half scale before feeding the mask and detection heads.
        half_size = detail_half.shape[-2:]
        prior_half = self.prior_proj(F.interpolate(prior, size=half_size, mode="bilinear", align_corners=False))
        half_context = F.interpolate(quarter_context, size=half_size, mode="bilinear", align_corners=False)
        half_fused = torch.cat([half_context, detail_half, prior_half], dim=1)
        mask_features = self.mask_feature(half_fused)
        seg_logits, instance_logits, query_logits = self.query_head(mask_features, output_size=images.shape[-2:])

        boundary_logits = self.boundary_head(mask_features)
        boundary_logits = F.interpolate(boundary_logits, size=images.shape[-2:], mode="bilinear", align_corners=False)

        det_features = self.det_input_proj(half_fused)
        outputs = self.prediction_heads(det_features=det_features, image_features=pyramids[-1])
        outputs["seg_logits"] = seg_logits
        outputs["instance_logits"] = instance_logits
        outputs["query_logits"] = query_logits
        outputs["boundary_logits"] = boundary_logits
        return outputs


def build_model(model_config: dict[str, Any], loss_config: dict[str, Any] | None = None) -> nn.Module:
    model_name = model_config.get("name", "hybrid_fpn")

    if model_name == "hybrid_fpn":
        return HybridForgeryNet(
            in_channels=int(model_config.get("in_channels", 3)),
            base_channels=int(model_config.get("base_channels", 32)),
            fpn_channels=int(model_config.get("fpn_channels", 96)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
        )

    if model_name == "face_xray":
        return FaceXRayNet(
            variant=str(model_config.get("backbone", "resnet18")),
            fpn_channels=int(model_config.get("fpn_channels", 128)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", False)),
        )

    if model_name == "blendmask":
        return BlendMaskNet(
            variant=str(model_config.get("backbone", "resnet50")),
            fpn_channels=int(model_config.get("fpn_channels", 128)),
            num_bases=int(model_config.get("num_bases", 8)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", False)),
        )

    if model_name == "retinamask":
        return RetinaMaskNet(
            variant=str(model_config.get("backbone", "resnet50")),
            fpn_channels=int(model_config.get("fpn_channels", 128)),
            num_bases=int(model_config.get("num_bases", 8)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", False)),
        )

    if model_name == "laanet":
        return LAANet(
            head_conv=int(model_config.get("head_conv", 64)),
            cstency_channels=int(model_config.get("cstency_channels", 256)),
            center_threshold=float(model_config.get("center_threshold", 0.05)),
            mask_threshold=float(model_config.get("mask_threshold", 0.35)),
            max_detections=int(model_config.get("max_detections", 20)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", False)),
            use_c3=bool(model_config.get("use_c3", True)),
            use_c4=bool(model_config.get("use_c4", True)),
            use_c51=bool(model_config.get("use_c51", True)),
            decoder_dropout=float(model_config.get("decoder_dropout", 0.1)),
            loss_config=loss_config,
        )

    if model_name == "segformer_b2":
        return SegFormerB2Net(
            decoder_channels=int(model_config.get("decoder_channels", 128)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
        )

    if model_name == "mask2former_swin_t":
        return Mask2FormerSwinTNet(
            fpn_channels=int(model_config.get("fpn_channels", 128)),
            num_queries=int(model_config.get("num_queries", 20)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            query_threshold=float(model_config.get("query_threshold", 0.25)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", False)),
            freeze_stages=int(model_config.get("freeze_stages", 0)),
        )

    if model_name == "mask2former":
        return Mask2FormerNet(
            backbone=str(model_config.get("backbone", "resnet50")),
            fpn_channels=int(model_config.get("fpn_channels", 128)),
            num_queries=int(model_config.get("num_queries", 20)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            query_threshold=float(model_config.get("query_threshold", 0.25)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", False)),
            freeze_stages=int(model_config.get("freeze_stages", 0)),
        )

    if model_name == "forensic_mask2former_swin_t":
        return ForensicMask2FormerSwinTNet(
            fpn_channels=int(model_config.get("fpn_channels", 128)),
            num_queries=int(model_config.get("num_queries", 20)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            query_threshold=float(model_config.get("query_threshold", 0.25)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", False)),
            freeze_stages=int(model_config.get("freeze_stages", 0)),
        )

    if model_name == "forensic_mask2former_swin_t_detail":
        return ForensicMask2FormerSwinTDetailNet(
            fpn_channels=int(model_config.get("fpn_channels", 128)),
            num_queries=int(model_config.get("num_queries", 20)),
            center_threshold=float(model_config.get("center_threshold", 0.03)),
            query_threshold=float(model_config.get("query_threshold", 0.25)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", False)),
            freeze_stages=int(model_config.get("freeze_stages", 0)),
        )

    if model_name == "mask_rcnn":
        return TorchvisionMaskRCNNNet(
            pretrained=bool(model_config.get("pretrained", False)),
            pretrained_backbone=bool(model_config.get("pretrained_backbone", True)),
            trainable_backbone_layers=model_config.get("trainable_backbone_layers", 3),
            image_min_size=int(model_config.get("image_min_size", 512)),
            image_max_size=int(model_config.get("image_max_size", 512)),
            center_threshold=float(model_config.get("center_threshold", 0.25)),
            mask_threshold=float(model_config.get("mask_threshold", 0.50)),
            max_detections=int(model_config.get("max_detections", 20)),
            box_score_threshold=float(model_config.get("box_score_threshold", 0.25)),
            box_nms_threshold=float(model_config.get("box_nms_threshold", 0.5)),
        )

    raise ValueError(f"Unsupported model name: {model_name}")
