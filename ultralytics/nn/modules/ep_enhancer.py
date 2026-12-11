"""EP-Enhancer for joint underwater image enhancement and object detection."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class NormalizedConv(nn.Module):
    """Convolution with eight-group normalization and an optional ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel: int,
                 stride: int = 1, groups: int = 1, activate: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                              padding=kernel // 2, groups=groups, bias=False)
        self.norm = nn.GroupNorm(8, out_channels)
        self.act = nn.ReLU(inplace=True) if activate else nn.Identity()

    def forward(self, features: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(features)))


class HybridDepthwiseConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.dw_large = NormalizedConv(32, 32, 5, groups=32, activate=False)
        self.dw_small = NormalizedConv(32, 32, 3, groups=32, activate=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, features: Tensor) -> Tensor:
        return self.act(self.dw_large(features) + self.dw_small(features))


class HybridKernelResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.pw1 = NormalizedConv(32, 32, 1)
        self.dw = HybridDepthwiseConv()
        self.pw2 = NormalizedConv(32, 32, 1, activate=False)
        self.norm = nn.GroupNorm(8, 32)

    def forward(self, features: Tensor) -> Tensor:
        residual = self.pw2(self.dw(self.pw1(features)))
        return self.norm(features + residual)


class FeatureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem1 = NormalizedConv(3, 16, 3, stride=2)
        self.stem2 = NormalizedConv(16, 32, 3, stride=2)
        self.layers = nn.Sequential(HybridKernelResidualBlock(), HybridKernelResidualBlock())

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        half = self.stem1(images)
        quarter = self.stem2(half)
        return half, quarter, self.layers(quarter)


class FeatureFusion(nn.Module):
    def __init__(self, skip_channels: int):
        super().__init__()
        self.low_proj = NormalizedConv(skip_channels, 32, 1, activate=False)
        self.high_proj = NormalizedConv(32, 32, 1, activate=False)
        self.refine = NormalizedConv(32, 32, 3)

    def forward(self, skip: Tensor, features: Tensor) -> Tensor:
        return self.refine(self.low_proj(skip) + self.high_proj(features))


class TransmissionDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fuse_14 = FeatureFusion(32)
        self.fuse_12 = FeatureFusion(16)
        self.refine_12 = NormalizedConv(32, 32, 3)
        self.refine_full = NormalizedConv(32, 16, 3)
        self.out_conv = nn.Conv2d(16, 3, 3, padding=1)

    def forward(self, half: Tensor, quarter: Tensor, guided: Tensor,
                image_size: tuple[int, int]) -> Tensor:
        features = self.fuse_14(quarter, guided)
        features = F.interpolate(features, size=half.shape[-2:], mode="bilinear", align_corners=False)
        features = self.refine_12(self.fuse_12(half, features))
        features = F.interpolate(features, size=image_size, mode="bilinear", align_corners=False)
        return self.out_conv(self.refine_full(features))


class BackgroundLightEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat_proj = NormalizedConv(32, 32, 1)
        self.img_proj = NormalizedConv(3, 32, 3, stride=2)
        self.fc = nn.Sequential(
            nn.Conv2d(64, 32, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1), nn.Sigmoid(),
        )

    def forward(self, images: Tensor, features: Tensor) -> Tensor:
        image_context = self.img_proj(images).mean(dim=(-2, -1), keepdim=True)
        feature_context = self.feat_proj(features).mean(dim=(-2, -1), keepdim=True)
        learned = self.fc(torch.cat([image_context, feature_context], dim=1))
        prior = images.mean(dim=(-2, -1), keepdim=True)
        return (0.7 * learned + 0.3 * prior).clamp(0.0, 1.0)


class EpEnhancer(nn.Module):
    """Physics-guided front-end for floating-point RGB batches in [0, 1]."""

    def __init__(self):
        super().__init__()
        self.backbone = FeatureEncoder()
        self.t_head = TransmissionDecoder()
        self.a_head = BackgroundLightEstimator()
        self.edge_encoder = NormalizedConv(3, 32, 3, stride=4)
        kx = torch.tensor([[-3., 0., 3.], [-10., 0., 10.], [-3., 0., 3.]])
        self.register_buffer("edge_kx", kx.reshape(1, 1, 3, 3), persistent=False)
        self.register_buffer("edge_ky", kx.T.contiguous().reshape(1, 1, 3, 3), persistent=False)

    def _scharr(self, images: Tensor) -> Tensor:
        padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
        kx = self.edge_kx.to(images).repeat(3, 1, 1, 1)
        ky = self.edge_ky.to(images).repeat(3, 1, 1, 1)
        horizontal = F.conv2d(padded, kx, groups=3)
        vertical = F.conv2d(padded, ky, groups=3)
        magnitude = torch.sqrt(horizontal * horizontal + vertical * vertical + 1e-6)
        mean = magnitude.mean(dim=(-2, -1), keepdim=True)
        std = magnitude.std(dim=(-2, -1), keepdim=True)
        return (magnitude - mean) / (std + 1e-6)

    def _estimate_transmission(self, images: Tensor) -> tuple[Tensor, Tensor]:
        half, quarter, features = self.backbone(images)
        guided = features + 0.1 * self.edge_encoder(self._scharr(images))
        logits = self.t_head(half, quarter, guided, images.shape[-2:])
        return 0.001 + 0.999 * logits.sigmoid(), features

    def _enhance(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if images.ndim != 4 or images.shape[1] != 3 or min(images.shape[-2:]) < 2:
            raise ValueError("Expected an RGB batch with shape (N, 3, H, W) and H, W >= 2.")
        transmission, features = self._estimate_transmission(images)
        light = self.a_head(images, features)
        restored = ((images - (1 - transmission) * light) / transmission).clamp(0.0, 1.0)
        detector_input = images * 0.5 + restored * 0.5
        return detector_input, restored, transmission, light, features

    def forward(self, images: Tensor) -> Tensor:
        """Return the enhanced RGB tensor to pass to a detector."""
        detector_input, _, _, _, _ = self._enhance(images)
        return detector_input

    @staticmethod
    def _normalized_vector(features: Tensor) -> Tensor:
        pooled = features.mean(dim=(-2, -1))
        return pooled / (pooled.norm(dim=1, keepdim=True) + 1e-6)

    def forward_with_losses(self, images: Tensor, step: int) -> tuple[Tensor, dict[str, Tensor]]:
        """Return detector input and weighted auxiliary losses for this 1-based batch index."""
        if type(step) is not int or step < 1:
            raise ValueError("step must be a positive, 1-based integer batch index.")
        detector_input, restored, transmission, light, features = self._enhance(images)
        losses = {}
        if step % 8 == 0:
            reference = self._normalized_vector(features.detach())
            _, _, restored_features = self.backbone(restored)
            losses["loss_fa"] = 0.05 * F.mse_loss(self._normalized_vector(restored_features), reference)
        if step % 4 == 0:
            alpha = 0.8
            degraded = images * alpha + (1 - alpha) * light
            second_transmission, _ = self._estimate_transmission(degraded)
            losses["loss_t"] = 0.2 * F.mse_loss(alpha * transmission, second_transmission)
        return detector_input, losses
