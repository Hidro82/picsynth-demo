"""VGG perceptual loss and reconstruction/adversarial objectives used by model.training."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_LAYER_INDICES = (4, 9, 16, 23)


class VGGPerceptual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        try:
            import torchvision.models as tv_models
        except ImportError as exc:
            raise ImportError(
                "torchvision is required for perceptual loss. Install it with: pip install torchvision"
            ) from exc
        weights = tv_models.VGG16_Weights.IMAGENET1K_V1
        vgg = tv_models.vgg16(weights=weights)
        features = vgg.features
        self.slices: nn.ModuleList = nn.ModuleList()
        prev = 0
        for idx in _LAYER_INDICES:
            self.slices.append(
                nn.Sequential(*list(features.children())[prev : idx + 1])
            )
            prev = idx + 1
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()
        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x + 1.0) / 2.0
        return (x - self.mean) / self.std

    def forward(self, generated: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        gen_n = self._normalize(generated)
        real_n = self._normalize(real)
        loss = torch.zeros(1, device=generated.device, dtype=generated.dtype)
        gen_feat = gen_n
        real_feat = real_n
        for slice_net in self.slices:
            gen_feat = slice_net(gen_feat)
            with torch.no_grad():
                real_feat_next = slice_net(real_feat)
            loss = loss + F.l1_loss(gen_feat, real_feat_next.detach())
            real_feat = real_feat_next
        return loss


def discriminator_hinge_loss(
    real_outputs: list[list[torch.Tensor]], fake_outputs: list[list[torch.Tensor]]
) -> torch.Tensor:
    losses = [
        F.relu(1.0 - real[-1]).mean() + F.relu(1.0 + fake[-1]).mean()
        for real, fake in zip(real_outputs, fake_outputs, strict=True)
    ]
    return torch.stack(losses).mean()


def generator_hinge_loss(fake_outputs: list[list[torch.Tensor]]) -> torch.Tensor:
    return torch.stack([-features[-1].mean() for features in fake_outputs]).mean()


def feature_matching_loss(
    real_outputs: list[list[torch.Tensor]], fake_outputs: list[list[torch.Tensor]]
) -> torch.Tensor:
    losses = [
        F.l1_loss(fake_feature, real_feature.detach())
        for real_scale, fake_scale in zip(real_outputs, fake_outputs, strict=True)
        for real_feature, fake_feature in zip(
            real_scale[:-1], fake_scale[:-1], strict=True
        )
    ]
    return torch.stack(losses).mean()


def low_frequency_l1(
    generated: torch.Tensor, real: torch.Tensor, kernel_size: int = 17
) -> torch.Tensor:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Blur kernel size must be a positive odd integer")
    padding = kernel_size // 2
    generated_blur = F.avg_pool2d(
        generated, kernel_size, stride=1, padding=padding, count_include_pad=False
    )
    real_blur = F.avg_pool2d(
        real, kernel_size, stride=1, padding=padding, count_include_pad=False
    )
    return F.l1_loss(generated_blur, real_blur)


def high_frequency_l1(
    generated: torch.Tensor, real: torch.Tensor, kernel_size: int = 17
) -> torch.Tensor:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Blur kernel size must be a positive odd integer")
    padding = kernel_size // 2
    generated_high = generated - F.avg_pool2d(
        generated, kernel_size, stride=1, padding=padding, count_include_pad=False
    )
    real_high = real - F.avg_pool2d(
        real, kernel_size, stride=1, padding=padding, count_include_pad=False
    )
    return F.l1_loss(generated_high, real_high)


def discriminator_logits(outputs: list[list[torch.Tensor]]) -> torch.Tensor:
    return torch.stack([scale[-1].mean() for scale in outputs]).mean()
