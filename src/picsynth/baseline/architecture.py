"""Style-conditioned pix2pix U-Net and conditional PatchGAN baseline."""

import torch
from torch import nn
from picsynth.model.architecture import (
    StyleConfig,
    StyleConditioner,
    SEMANTIC_LAYOUT_CHANNELS,
)


def validate_pix2pix_size(height, width):
    if min(height, width) < 256 or height % 256 or width % 256:
        raise ValueError("pix2pix requires dimensions >=256 and divisible by 256")


class Pix2PixGenerator(nn.Module):
    def __init__(self, channel_names, style_config, base=64):
        super().__init__()
        self.indices = tuple((channel_names.index(n) for n in SEMANTIC_LAYOUT_CHANNELS))
        self.style = StyleConditioner(StyleConfig(**style_config))
        widths = [
            base,
            base * 2,
            base * 4,
            base * 8,
            base * 8,
            base * 8,
            base * 8,
            base * 8,
        ]
        self.down = nn.ModuleList()
        inc = 8 + style_config.get("style_dim", 64)
        for i, w in enumerate(widths):
            layers = [] if i == 0 else [nn.LeakyReLU(0.2)]
            layers += [nn.Conv2d(inc, w, 4, 2, 1, bias=i in (0, 7))]
            if i not in (0, 7):
                layers += [nn.BatchNorm2d(w)]
            self.down.append(nn.Sequential(*layers))
            inc = w
        self.up = nn.ModuleList()
        for i, w in enumerate(reversed(widths[:-1])):
            layers = [
                nn.ReLU(),
                nn.ConvTranspose2d(inc, w, 4, 2, 1, bias=False),
                nn.BatchNorm2d(w),
            ]
            if i < 3:
                layers.append(nn.Dropout(0.5))
            self.up.append(nn.Sequential(*layers))
            inc = w * 2
        self.output = nn.Sequential(
            nn.ReLU(), nn.ConvTranspose2d(inc, 3, 4, 2, 1), nn.Tanh()
        )

    def conditioning(self, layout, *style):
        vector = self.style(*style)
        return torch.cat(
            [
                layout[:, self.indices],
                vector[:, :, None, None].expand(-1, -1, *layout.shape[-2:]),
            ],
            1,
        )

    def forward(self, layout, *style):
        validate_pix2pix_size(*layout.shape[-2:])
        x = self.conditioning(layout, *style)
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
        for layer, skip in zip(self.up, reversed(skips[:-1])):
            x = torch.cat([layer(x), skip], 1)
        return self.output(x)


class ConditionalPatchGAN(nn.Module):
    def __init__(self, condition_channels=72, base=64):
        super().__init__()
        layers = []
        inc = condition_channels + 3
        for i, (w, stride) in enumerate(
            [(base, 2), (base * 2, 2), (base * 4, 2), (base * 8, 1)]
        ):
            layers.append(nn.Conv2d(inc, w, 4, stride, 1, bias=i == 0))
            if i:
                layers.append(nn.BatchNorm2d(w))
            layers.append(nn.LeakyReLU(0.2))
            inc = w
        layers.append(nn.Conv2d(inc, 1, 4, 1, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, condition, image):
        return self.network(torch.cat([condition, image], 1))


def initialize(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)
