from __future__ import annotations

import torch
import torch.nn as nn


def group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(channels, maximum), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2)),
            nn.Dropout3d(dropout),
        )

    def forward(self, x):
        return self.block(x)


class DepthAttention(nn.Module):
    def __init__(self, centers, reference_depth: int, sigma: float, peak_factor: float):
        super().__init__()
        self.register_buffer("centers", torch.tensor(centers, dtype=torch.float32))
        self.reference_depth = int(reference_depth)
        self.sigma = float(sigma)
        self.peak_factor = float(peak_factor)
        self.center_logits = nn.Parameter(torch.ones(len(centers), dtype=torch.float32))

    def forward(self, x):
        depth = x.shape[2]
        scale = depth / max(self.reference_depth, 1)
        centers = self.centers.to(x) * scale
        sigma = max(self.sigma * scale, 1e-6)
        positions = torch.arange(depth, device=x.device, dtype=x.dtype)
        profiles = torch.exp(-0.5 * ((positions[None] - centers[:, None]) / sigma) ** 2)
        weights = torch.softmax(self.center_logits.to(x.dtype), dim=0)
        attention = (weights[:, None] * profiles).sum(0)
        attention = attention / attention.mean().clamp_min(1e-6)
        attention = 1 + (self.peak_factor - 1) * (attention - 1)
        return x * attention.clamp_min(1e-3).view(1, 1, depth, 1, 1)


class PETCNN(nn.Module):
    """The V8/V8.1 architecture; attention is the only model switch."""

    def __init__(self, config: dict):
        super().__init__()
        model = config["model"]
        mode = config["data_mode"]
        depth = config["data"]["whole_shape_dhw"][0] if mode == "whole" else config["data"]["roi_shape_dhw"][0]
        centers = model[f"attention_centers_{mode}"]
        sigma = model[f"attention_sigma_{mode}"]
        self.depth_attention = (
            DepthAttention(centers, depth, sigma, model["attention_peak_factor"])
            if config["use_attention"]
            else nn.Identity()
        )
        c1, c2, c3, c4 = model["channels"]
        d1, d2, d3 = model["block_dropout"]
        self.features = nn.Sequential(
            ConvBlock(1, c1, d1), ConvBlock(c1, c2, d2), ConvBlock(c2, c3, d3),
            nn.Conv3d(c3, c4, 3, padding=1, bias=False),
            nn.GroupNorm(group_count(c4), c4), nn.ReLU(inplace=True),
        )
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        pooled = c4 * 2
        hidden = model["classifier_hidden"]
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.GroupNorm(group_count(pooled), pooled),
            nn.Dropout(model["classifier_dropout"][0]), nn.Linear(pooled, hidden),
            nn.ReLU(inplace=True), nn.Dropout(model["classifier_dropout"][1]),
            nn.Linear(hidden, model["output_classes"]),
        )

    def forward(self, x):
        x = self.depth_attention(x)
        features = self.features(x)
        pooled = torch.cat((self.avg_pool(features), self.max_pool(features)), dim=1)
        return self.classifier(pooled)


def parameter_counts(model: PETCNN) -> dict:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cnn = sum(p.numel() for p in model.features.parameters() if p.requires_grad)
    ann = sum(p.numel() for p in model.classifier.parameters() if p.requires_grad)
    return {
        "total_trainable": total,
        "cnn_features_trainable": cnn,
        "ann_classifier_trainable": ann,
        "attention_trainable": total - cnn - ann,
        "cnn_to_ann_ratio": cnn / max(ann, 1),
    }
